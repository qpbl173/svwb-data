# -*- coding: utf-8 -*-
"""SVWB v8 主网络：AsymmetricEntityNetV8（跨版本 / 零样本优先）

与 `net_v6` / `net_v7` 的关系：只新增，不改。推理接口保持
`forward_actor(obs_u8) -> (logits[112], v_pub, trunk_feat)`。

四处升级：

1. **双通道卡牌编码**：
      `card_emb_of(id) = static_proj(card_static_feats[id]) + card_res_emb(id)`
   - 静态通道：40 维「印刷属性 + 规则 AST」向量（`card_features.py` 从当前
     `bundle.json` 实时推导，随 bundle 换版本自动适配，不绑定旧行号）；
   - 残差通道：按 slot 的可学习表，checkpoint 里附带 `card_id_table`，
     换 bundle 时按 `card_id` 精确重排、新卡残差置零（静态语义仍然生效）。
2. **结构盲区修复**：纹章 / 信仰按主客分池；接入 `obs_v3[984, 1005)` 的融合与
   额外 PP 特征；换牌 4-bit 显式位掩码进入 choice 槽位编码。
3. **去形态锁死 + 职业条件化**：去掉写死 16 类的 `aux_arch_head`（保留
   `aux_threat` / `aux_turns`），trunk 输出加 16 维（我 / 对手职业 one-hot）
   FiLM 调制，初始化为恒等（gamma = beta = 0）。
4. **无损迁移**：`transfer_v7_to_v8()` 把 v7 的 Transformer / 各头 / 卡牌嵌入按
   `card_id` 搬过来，维度变化处按前缀补齐、新增通道零初始化，使第 0 步输出与
   v7 高度接近。

不修改 `src/engine/`；不覆盖 `net_v6.py` / `net_v7.py`。
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from net_v6 import (
    ACTION_SIZE,
    OBS_V2_SIZE,
    OBS_V3_SIZE,
    ORACLE_SIZE,
    MaskedSetPool,
    select_action_anti_loop,
)

try:
    import card_features as CF
except ImportError:  # 允许从其他目录 import
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import card_features as CF

THREAT_DIM = 12
F_STATIC = CF.F_STATIC
CARD_CAP = CF.CARD_CAP
V8_ARCH = {
    "type": "v8",
    "d_model": 224,
    "n_heads": 7,
    "n_layers": 4,
    "ff_dim": 768,
    "card_cap": CARD_CAP,
    "static_dim": F_STATIC,
}


# ---------------------------------------------------------------- obs 解码扩展
def _u16_le_v8(x: torch.Tensor, off: int, slots: int, stride: int, cap: int = CARD_CAP) -> torch.Tensor:
    """LE u16 解码，钳到 [0, cap-1]（cap=4096 → 支持槽位 0..4095，不再 1024 截断）。"""
    lo = x[:, off: off + slots * stride: stride].long()
    hi = x[:, off + 1: off + slots * stride: stride].long()
    return (lo | (hi << 8)).clamp(max=cap - 1)


def _bits_v8(byte_t: torch.Tensor, n_bits: int) -> torch.Tensor:
    shifts = torch.arange(n_bits, device=byte_t.device, dtype=torch.long)
    return ((byte_t.long().unsqueeze(-1) >> shifts) & 1).float()


def decode_obs_v8(obs_u8: torch.Tensor) -> dict:
    """完整 obs_v3（1024B）解码 + v8 扩展通道（自包含，不走 net_v6 的 1024 clamp）。"""
    if obs_u8.dtype != torch.float32:
        obs_u8 = obs_u8.float()
    B = obs_u8.shape[0]

    g0 = obs_u8[:, 0:32]
    g0_norm = torch.cat([
        g0[:, 0:1] / 20.0,                                      # turn
        F.one_hot(g0[:, 1].long().clamp(max=3), 4).float(),     # phase
        g0[:, 2:4],                                             # active==me, first==me
        g0[:, 4:6] / 25.0,                                      # hp
        g0[:, 6:9] / 10.0,                                      # mana
        g0[:, 9:13] / 2.0,                                      # ep / sep
        g0[:, 13:15] / 40.0,                                    # deck counts
        g0[:, 15:17] / 9.0,                                     # hand counts
        g0[:, 17:21] / 15.0,                                    # shadows / coop / combo
        g0[:, 21:23] / 15.0,                                    # turns started
        _bits_v8(g0[:, 23], 3),
        _bits_v8(g0[:, 24], 3),
        g0[:, 25:27] / 6.0,                                     # earth sigils
        F.one_hot(g0[:, 27].long().clamp(max=8), 9).float(),    # pending choice kind
        g0[:, 28:32] / 10.0,
    ], dim=-1)

    ldr = obs_u8[:, 288:296] / 6.0
    hdr_f = obs_u8[:, 297:303] / 32.0

    g2 = obs_u8[:, 816:832]
    g2_f = torch.cat([
        F.one_hot(g2[:, 0].long().clamp(max=7), 8).float(),     # me.class_id
        F.one_hot(g2[:, 1].long().clamp(max=7), 8).float(),     # op.class_id
        g2[:, 2:4] / 25.0,                                      # max_health
        g2[:, 4:9] / 10.0,                                      # evo_match / coop / destroyed / amulets
        g2[:, 9:11],                                            # empty_deck_outcome（原口径不缩放）
    ], dim=-1)

    cm = obs_u8[:, 976:984]
    cm_f = torch.cat([
        _bits_v8(cm[:, 2], 8),
        cm[:, 3:4] / 8.0,
        _bits_v8(cm[:, 4], 4),
        cm[:, 5:7] / 10.0,
        cm[:, 7:8] / 40.0,
    ], dim=-1)

    extra_pp = obs_u8[:, 1003:1005] / 2.0                       # 双方 extra_pp_uses
    globals_vec = torch.cat([g0_norm, ldr, hdr_f, g2_f, cm_f, extra_pp], dim=-1)  # 104

    # 手牌 9 x 8B
    hand_ids = _u16_le_v8(obs_u8, 32, 9, 8)
    h_raw = obs_u8[:, 32:104].view(B, 9, 8)
    hand_feats = torch.cat([
        (hand_ids > 0).float().unsqueeze(-1),
        h_raw[:, :, 2:3] / 10.0,
        h_raw[:, :, 3:5] / 10.0,
        _bits_v8(h_raw[:, :, 5], 5),
        h_raw[:, :, 6:8] / 10.0,
    ], dim=-1)
    hand_fuse = obs_u8[:, 984:993].view(B, 9)
    hand_feats = torch.cat([
        hand_feats,
        (hand_fuse.long() & 0x0F).float().unsqueeze(-1) / 5.0,
        ((hand_fuse.long() >> 4) & 1).float().unsqueeze(-1),
    ], dim=-1)                                                  # 13

    # 场面 10 x 12B
    board_ids = _u16_le_v8(obs_u8, 104, 10, 12)
    b_raw = obs_u8[:, 104:224].view(B, 10, 12)
    rt_mask = b_raw[:, :, 5].long() | (b_raw[:, :, 6].long() << 8)
    is_unit = ((b_raw[:, :, 3] > 0) | (b_raw[:, :, 4] > 0)).float().unsqueeze(-1)
    is_amulet = ((board_ids > 0) & (b_raw[:, :, 3] == 0) & (b_raw[:, :, 4] == 0)).float().unsqueeze(-1)
    board_feats = torch.cat([
        (board_ids > 0).float().unsqueeze(-1),
        is_unit, is_amulet,
        b_raw[:, :, 2:5] / 10.0,
        _bits_v8(rt_mask, 12),
        _bits_v8(b_raw[:, :, 7], 8),
        b_raw[:, :, 8:9] / 3.0,
        _bits_v8(b_raw[:, :, 9], 2),
        b_raw[:, :, 10:11] / 6.0,
        b_raw[:, :, 11:12] / 6.0,
    ], dim=-1)
    board_feats = torch.cat([board_feats, obs_u8[:, 993:1003].view(B, 10, 1) / 5.0], dim=-1)  # 32

    # 抉择 16 x 4B
    ch_raw = obs_u8[:, 224:288].view(B, 16, 4)
    ch_ids = _u16_le_v8(obs_u8, 226, 16, 4)
    ch_valid = (ch_raw[:, :, 0] > 0) | (ch_ids > 0)
    ch_feats = torch.cat([
        F.one_hot(ch_raw[:, :, 0].long().clamp(max=4), 5).float(),
        ch_raw[:, :, 1:2] / 16.0,
    ], dim=-1)
    ch_phase_feat = torch.cat([
        F.one_hot(g0[:, 1].long().clamp(max=3), 4).float(),
        F.one_hot(g0[:, 27].long().clamp(max=8), 9).float(),
    ], dim=-1)
    ch_src_id = _u16_le_v8(obs_u8, 976, 1, 2).squeeze(-1)

    # 墓地 32 x 3B ×2
    gy_own_ids = _u16_le_v8(obs_u8, 304, 32, 3)
    gy_opp_ids = _u16_le_v8(obs_u8, 400, 32, 3)
    gy_own_flags = _bits_v8(obs_u8[:, 306:400:3], 8)
    gy_opp_flags = _bits_v8(obs_u8[:, 402:496:3], 8)

    # 公开历史 40 x 4B ×2
    log_own_ids = _u16_le_v8(obs_u8, 496, 40, 4)
    log_opp_ids = _u16_le_v8(obs_u8, 656, 40, 4)
    log_own_raw = obs_u8[:, 496:656].view(B, 40, 4)
    log_opp_raw = obs_u8[:, 656:816].view(B, 40, 4)
    log_own_feats = torch.cat([
        F.one_hot(log_own_raw[:, :, 2].long().clamp(max=5), 6).float(),
        log_own_raw[:, :, 3:4] / 20.0,
    ], dim=-1)
    log_opp_feats = torch.cat([
        F.one_hot(log_opp_raw[:, :, 2].long().clamp(max=5), 6).float(),
        log_opp_raw[:, :, 3:4] / 20.0,
    ], dim=-1)

    # 纹章 / 信仰
    emb_ids = _u16_le_v8(obs_u8, 832, 10, 3)
    emb_cd = obs_u8[:, 834:862:3] / 6.0
    faith_ids = _u16_le_v8(obs_u8, 862, 8, 3)
    faith_val = obs_u8[:, 864:886:3] / 10.0

    own_deck_ids = _u16_le_v8(obs_u8, 896, 40, 2)

    # 换牌 4-bit 显式掩码 + 职业条件化
    idx = torch.arange(16, device=obs_u8.device, dtype=torch.long)
    bits = ((idx.unsqueeze(-1) >> torch.arange(4, device=obs_u8.device, dtype=torch.long)) & 1).float()
    mulligan = (obs_u8[:, 1] == 0).float()                      # phase 0 = Mulligan
    ch_mull_mask = bits.unsqueeze(0) * mulligan.view(B, 1, 1)    # (B, 16, 4)

    return {
        "globals": globals_vec,
        "hand_ids": hand_ids,
        "hand_feats": hand_feats,
        "board_ids": board_ids,
        "board_feats": board_feats,
        "ch_ids": ch_ids,
        "ch_valid": ch_valid,
        "ch_feats": ch_feats,
        "ch_phase_feat": ch_phase_feat,
        "ch_src_id": ch_src_id,
        "ch_mull_mask": ch_mull_mask,
        "is_mulligan": mulligan,
        "gy_own_ids": gy_own_ids,
        "gy_own_flags": gy_own_flags,
        "gy_opp_ids": gy_opp_ids,
        "gy_opp_flags": gy_opp_flags,
        "log_own_ids": log_own_ids,
        "log_own_feats": log_own_feats,
        "log_opp_ids": log_opp_ids,
        "log_opp_feats": log_opp_feats,
        "emb_ids": emb_ids,
        "emb_cd": emb_cd,
        "faith_ids": faith_ids,
        "faith_val": faith_val,
        "own_deck_ids": own_deck_ids,
        "class_feat": torch.cat([
            F.one_hot(g2[:, 0].long().clamp(max=7), 8).float(),
            F.one_hot(g2[:, 1].long().clamp(max=7), 8).float(),
        ], dim=-1),
    }


def threat_from_bytes_v8(oracle_u8: torch.Tensor) -> torch.Tensor:
    """`oracle[164..176)` → 12 维归一化威胁特征（Stage 2 修订口径）。"""
    if oracle_u8.dtype != torch.float32:
        oracle_u8 = oracle_u8.float()
    o = oracle_u8
    return torch.stack([
        o[:, 164] / 9.0,      # 费用内可用手牌
        o[:, 165] / 20.0,     # 疾驰总攻
        o[:, 166] / 5.0,      # 守护数
        o[:, 167],            # 已解锁进化（0/1）
        o[:, 168],            # 已解锁超进化（0/1）
        o[:, 169] / 9.0,      # 解牌张数
        o[:, 170] / 9.0,      # 回复张数
        o[:, 171] / 9.0,      # 爆发张数
        o[:, 172] / 9.0,      # 费用 >= 6 核心张数
        o[:, 173] / 100.0,    # 平均费用 × 10 → 0..1
        o[:, 174] / 9.0,      # 灵活牌
        o[:, 175] / 10.0,     # 两回合内最大可用费
    ], dim=-1)


def decode_oracle_v8(oracle_u8: torch.Tensor) -> dict:
    if oracle_u8.dtype != torch.float32:
        oracle_u8 = oracle_u8.float()
    B = oracle_u8.shape[0]
    opp_hand_ids = _u16_le_v8(oracle_u8, 0, 9, 8)
    oh = oracle_u8[:, 0:72].view(B, 9, 8)
    opp_hand_feats = torch.cat([
        (opp_hand_ids > 0).float().unsqueeze(-1),
        oh[:, :, 2:3] / 10.0,
        oh[:, :, 3:5] / 10.0,
        _bits_v8(oh[:, :, 5], 5),
        oh[:, :, 6:8] / 10.0,
    ], dim=-1)
    return {
        "opp_hand_ids": opp_hand_ids,
        "opp_hand_feats": opp_hand_feats,
        "opp_deck_ids": _u16_le_v8(oracle_u8, 72, 40, 2),
        "top3_own": _u16_le_v8(oracle_u8, 152, 3, 2),
        "top3_opp": _u16_le_v8(oracle_u8, 158, 3, 2),
        "threat": threat_from_bytes_v8(oracle_u8),
    }


def _masked_pool_tokens(tok: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    valid = (ids > 0).unsqueeze(-1).to(tok.dtype)
    return (tok * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)


class StaticSemantic(nn.Module):
    """AST 40 维 → 64 维卡牌语义：线性主通道 + 零初始化非线性残差支路。

    线性主通道由 `_ast_align` 的闭式岭回归求解（181 张训练卡、5 折 CV 选 λ），
    避免高容量 MLP 硬背训练卡导致 OOD 外推崩坏；非线性支路零初始化，
    留给 Stage 3 RL 自行学习特征交互。
    """

    def __init__(self, static_dim: int, emb_dim: int):
        super().__init__()
        self.lin = nn.Linear(static_dim, emb_dim)
        nn.init.normal_(self.lin.weight, std=0.02)
        nn.init.zeros_(self.lin.bias)
        self.mlp = nn.Sequential(nn.Linear(static_dim, 64), nn.GELU(), nn.Linear(64, emb_dim))
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.lin(feats) + self.mlp(feats)


class AsymmetricEntityNetV8(nn.Module):
    """v8：静态语义 + 可迁移残差卡牌编码，去形态锁死，职业 FiLM 调制。"""

    def __init__(
        self,
        d_model: int = 224,
        n_heads: int = 7,
        n_layers: int = 4,
        ff_dim: int = 768,
        card_cap: int = CARD_CAP,
        static_dim: int = F_STATIC,
        card_blob: dict = None,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.ff_dim = ff_dim
        self.card_cap = card_cap
        self.static_dim = static_dim
        self.emb_dim = 64
        # 训练期单卡残差失活概率（推理默认 0.0，关闭）
        self.res_drop_p: float = 0.0
        # 迭代内冻结的卡牌残差掩码 (card_cap,) 0/1；非 None 时 eval/train 一致生效
        self.active_res_mask: torch.Tensor | None = None
        # 评估用：这些槽位的最终卡牌编码（static + res）严格置零，用于「真零嵌入」对照
        self.zero_card_slots: torch.Tensor | None = None
        self._emb_table_cache: torch.Tensor | None = None

        # ---- 双通道卡牌编码 ----
        blob = card_blob if card_blob is not None else CF.build()
        feats = blob["feats"]
        if feats.shape[0] != card_cap:
            pad = torch.zeros(card_cap, static_dim)
            pad[: min(card_cap, feats.shape[0])] = feats[: min(card_cap, feats.shape[0])]
            feats = pad
        self.register_buffer("static_feats", feats.clone(), persistent=False)
        self.card_id_table = list(blob["card_ids"][:card_cap])
        if len(self.card_id_table) < card_cap:
            self.card_id_table += [0] * (card_cap - len(self.card_id_table))

        # 静态通道：线性主通道（闭式岭回归对齐 v7 语义、零外推过拟合）
        # + 零初始化非线性残差支路（Stage 3 RL 再学习交互），静态输出 = lin + mlp。
        self.static_proj = StaticSemantic(static_dim, self.emb_dim)
        self.card_res_emb = nn.Embedding(card_cap, self.emb_dim, padding_idx=0)
        nn.init.zeros_(self.card_res_emb.weight)

        self.slot_pos_emb = nn.Parameter(torch.randn(1, 19, d_model) * 0.02)
        self.opp_leader_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.hand_enc = nn.Sequential(nn.Linear(self.emb_dim + 13, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.board_enc = nn.Sequential(nn.Linear(self.emb_dim + 32, d_model), nn.LayerNorm(d_model), nn.GELU())

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)

        self.globals_mlp = nn.Sequential(nn.Linear(104, 192), nn.LayerNorm(192), nn.GELU())
        self.deck_pool = MaskedSetPool(self.emb_dim, 128)
        self.gy_pool = MaskedSetPool(self.emb_dim + 8, 128)
        self.log_pool = MaskedSetPool(self.emb_dim + 7, 128)
        # 纹章 / 信仰：主客分池（原来是一个 96 / 64 的混池）
        self.emb_own_pool = MaskedSetPool(self.emb_dim + 1, 64)
        self.emb_opp_pool = MaskedSetPool(self.emb_dim + 1, 64)
        self.faith_own_pool = MaskedSetPool(self.emb_dim + 1, 48)
        self.faith_opp_pool = MaskedSetPool(self.emb_dim + 1, 48)

        self.choice_slot_enc = nn.Sequential(nn.Linear(self.emb_dim + 6 + 4, 128), nn.LayerNorm(128), nn.GELU())
        self.choice_pool_out = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU())
        self.choice_src_proj = nn.Linear(self.emb_dim, 64)

        self.ch_cross_q = nn.Linear(128, d_model)
        self.ch_cross = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.ch_cross_out = nn.Linear(d_model, 128)
        self.ch_cross_norm = nn.LayerNorm(128)

        trunk_in = d_model * 3 + 192 + 128 * 6 + 64 + 64 + 48 + 48 + 64
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )

        # 职业条件化 FiLM（我 / 对手职业 16 维 one-hot -> 缩放 + 偏置），恒等初始化
        self.cond_mlp = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 512))
        nn.init.zeros_(self.cond_mlp[-1].weight)
        nn.init.zeros_(self.cond_mlp[-1].bias)

        self.global_act_head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 4))
        self.hand_act_head = nn.Sequential(nn.Linear(d_model + 256, 160), nn.GELU(), nn.Linear(160, 4))
        self.board_act_head = nn.Sequential(nn.Linear(d_model + 256, 160), nn.GELU(), nn.Linear(160, 2))
        self.attack_pair_head = nn.Sequential(nn.Linear(d_model * 2 + 256, 160), nn.GELU(), nn.Linear(160, 1))
        self.choice_act_head = nn.Sequential(nn.Linear(128 + 256 + 13, 128), nn.GELU(), nn.Linear(128, 2))
        # 换牌 4 槽分解残差头：逐卡「换掉倾向」，只在换牌阶段通过 4-bit 掩码累加进 choice_logits
        self.mull_card_head = nn.Sequential(nn.Linear(d_model + 256, 128), nn.GELU(), nn.Linear(128, 1))
        nn.init.zeros_(self.mull_card_head[-1].weight)
        nn.init.zeros_(self.mull_card_head[-1].bias)

        self.v_pub_head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

        # 特权 Oracle Critic（训练期）
        self.ora_hand_pool = MaskedSetPool(self.emb_dim + 11, 128)
        self.ora_deck_pool = MaskedSetPool(self.emb_dim, 128)
        self.ora_top_proj = nn.Sequential(nn.Linear(self.emb_dim * 6 + 12, 128), nn.LayerNorm(128), nn.GELU())
        self.v_oracle_head = nn.Sequential(
            nn.Linear(256 + 128 + 128 + 128, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, 192),
            nn.GELU(),
            nn.Linear(192, 1),
        )

        # 训练期辅助头（推理零开销）；形态头已移除
        self.aux_threat_head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, THREAT_DIM))
        self.aux_turns_head = nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

    # ------------------------------------------------------------ 卡牌编码
    def _build_card_emb_table(self, device=None, dtype=None) -> torch.Tensor:
        """一次性算出 (card_cap, emb_dim) 整表：static_proj(feats) + 残差（含 mask / 置零规则）。

        与 `card_emb_of` 逐槽计算结果严格等价；仅当不存在 token 级随机 dropout 时可用。
        优化：只对 0..max_active_slot 里真有 static 特征的槽位跑 static_proj，
        全零填充槽（bundle 之外的 3000+ 行）统一用 static_proj(0) 的同一向量补齐
        （这些行特征严格为 0，所以与原逐槽计算逐元素相等）。
        """
        dev = device if device is not None else self.static_feats.device
        n = self.card_cap
        feats = self.static_feats[:n].to(dev)
        if dtype is not None:
            feats = feats.to(dtype)
        nz = feats.abs().sum(dim=-1) > 0
        n_act = int(nz.nonzero().flatten().max().item()) + 1 if bool(nz.any()) else 1
        # 安全护栏：n_act 之后必须严格全零，否则退回整表计算（保证数学等价）
        if n_act < n and float(feats[n_act:].abs().max().item()) > 0.0:
            n_act = n
        res = self.card_res_emb.weight.to(dev)
        if dtype is not None:
            res = res.to(dtype)
        if self.active_res_mask is not None:
            m = self.active_res_mask.to(device=dev, dtype=res.dtype)
            res = res * m.unsqueeze(-1)
        out = res.clone()
        if n_act >= n:
            out += self.static_proj(feats)
        else:
            out[:n_act] += self.static_proj(feats[:n_act])
            # 全零行：static_proj(0) 对所有空槽完全相同
            out[n_act:] += self.static_proj(torch.zeros(1, feats.shape[-1], device=dev, dtype=feats.dtype))
        ids = torch.arange(n, device=dev)
        keep0 = (ids > 0).to(out.dtype).unsqueeze(-1)
        out = out * keep0
        if self.zero_card_slots is not None:
            z = self.zero_card_slots.to(device=dev).bool()
            out = out * (~z).to(out.dtype).unsqueeze(-1)
        return out

    def _emb_lookup(self, ids: torch.Tensor, table: torch.Tensor | None) -> torch.Tensor:
        """整表查表；`table is None`（随机 token dropout 生效时）回退逐槽计算。"""
        if table is None:
            return self.card_emb_of(ids)
        return F.embedding(ids.clamp(0, self.card_cap - 1), table)

    def _emb_table_for_forward(self) -> torch.Tensor | None:
        if self._emb_table_cache is not None:
            return self._emb_table_cache
        if self.training and self.res_drop_p > 0.0:
            return None            # 保留 token 级随机 dropout 的逐槽路径
        return self._build_card_emb_table()

    def cache_card_emb_table(self):
        """rollout 期间权重不变：缓存只读整表，循环结束务必 clear。"""
        self._emb_table_cache = None if (self.training and self.res_drop_p > 0.0) \
            else self._build_card_emb_table().detach()

    def clear_card_emb_table(self):
        self._emb_table_cache = None

    def card_emb_of(self, ids: torch.Tensor) -> torch.Tensor:
        """(…, ) long ids → (…, 64)：静态语义 + 可迁移残差（训练期残差可失活）。"""
        ids = ids.clamp(0, self.card_cap - 1)
        static = self.static_proj(self.static_feats[ids])
        res = self.card_res_emb(ids)
        if self.active_res_mask is not None:
            # 迭代内冻结掩码：eval/train 一致应用，保证 rollout 与 update 的 logp 口径相同
            m = self.active_res_mask.to(device=ids.device, dtype=res.dtype)[ids]
            res = res * m.unsqueeze(-1)
        elif self.training and self.res_drop_p > 0.0:
            keep = (torch.rand(ids.shape, device=ids.device) >= self.res_drop_p).to(res.dtype)
            res = res * keep.unsqueeze(-1)
        # padding 槽（id==0）强制全零，与 v7 的 padding_idx=0 语义严格一致（避免 LN 尺度漂移）
        keep0 = (ids > 0).to(static.dtype).unsqueeze(-1)
        out = (static + res) * keep0
        if self.zero_card_slots is not None:
            # 真零嵌入对照：连 static 的偏置均值先验也一起抹掉
            z = self.zero_card_slots.to(device=ids.device).bool()[ids]
            out = out * (~z).to(out.dtype).unsqueeze(-1)
        return out

    def mount_card_table(self, card_ids, feats: torch.Tensor = None):
        """Mount another bundle's slot order (keeps the residual table as-is)."""
        self.card_id_table = list(card_ids[: self.card_cap])
        if len(self.card_id_table) < self.card_cap:
            self.card_id_table += [0] * (self.card_cap - len(self.card_id_table))
        if feats is not None:
            self.static_feats = feats[: self.card_cap].detach().clone().to(self.static_feats.device)

    def remap_residual(self, old_weight: torch.Tensor, old_table):
        """按 `card_id` 把旧 checkpoint 的残差表重排到当前 bundle 槽位，新卡置零。"""
        cur = {cid: slot for slot, cid in enumerate(self.card_id_table) if cid > 0}
        new_w = torch.zeros_like(self.card_res_emb.weight.data)
        moved = 0
        for slot, cid in enumerate(old_table):
            if slot >= old_weight.shape[0]:
                break
            if cid is None or cid <= 0:
                continue
            dst = cur.get(int(cid))
            if dst is None:
                continue
            new_w[dst] = old_weight[slot]
            moved += 1
        self.card_res_emb.weight.data.copy_(new_w.to(new_w.dtype))
        return moved

    # ------------------------------------------------------------ 前向
    def _forward_core(self, obs_u8: torch.Tensor):
        return self._forward_core_decoded(decode_obs_v8(obs_u8))

    def _trunk_decoded(self, d: dict, tbl: torch.Tensor | None = None):
        """解码后的观测 → trunk_feat（含职业 FiLM），不碰任何策略头。

        供 `_forward_core_decoded`（全头）与 `forward_value_only`（只算 v_pub）共用，
        保证两边的 trunk 前向完全同一条路径。
        """
        B = d["globals"].shape[0]
        tbl = self._emb_table_for_forward() if tbl is None else tbl
        E = lambda ids: self._emb_lookup(ids, tbl)          # noqa: E731  整表查表（梯度回传参数）

        h_emb = E(d["hand_ids"])
        b_emb = E(d["board_ids"])
        h_tok = self.hand_enc(torch.cat([h_emb, d["hand_feats"]], dim=-1))
        b_tok = self.board_enc(torch.cat([b_emb, d["board_feats"]], dim=-1))

        tokens = torch.cat([h_tok, b_tok], dim=1) + self.slot_pos_emb
        all_ids = torch.cat([d["hand_ids"], d["board_ids"]], dim=1)
        pad_mask = all_ids == 0
        all_empty = pad_mask.all(dim=1)
        pad_mask[:, 0] = pad_mask[:, 0] & (~all_empty)

        z_tok = self.transformer(tokens, src_key_padding_mask=pad_mask)
        z_h = z_tok[:, :9, :]
        z_my = z_tok[:, 9:14, :]
        z_op = z_tok[:, 14:19, :]

        z_hand = _masked_pool_tokens(z_h, d["hand_ids"])
        z_own_b = _masked_pool_tokens(z_my, d["board_ids"][:, :5])
        z_opp_b = _masked_pool_tokens(z_op, d["board_ids"][:, 5:10])

        z_glob = self.globals_mlp(d["globals"])
        z_deck = self.deck_pool(E(d["own_deck_ids"]), d["own_deck_ids"])
        z_gy_own = self.gy_pool(torch.cat([E(d["gy_own_ids"]), d["gy_own_flags"]], dim=-1), d["gy_own_ids"])
        z_gy_opp = self.gy_pool(torch.cat([E(d["gy_opp_ids"]), d["gy_opp_flags"]], dim=-1), d["gy_opp_ids"])
        z_log_own = self.log_pool(torch.cat([E(d["log_own_ids"]), d["log_own_feats"]], dim=-1), d["log_own_ids"])
        z_log_opp = self.log_pool(torch.cat([E(d["log_opp_ids"]), d["log_opp_feats"]], dim=-1), d["log_opp_ids"])

        emb_all = E(d["emb_ids"])
        emb_cd = d["emb_cd"].unsqueeze(-1)
        z_emb_own = self.emb_own_pool(torch.cat([emb_all[:, :5], emb_cd[:, :5]], dim=-1), d["emb_ids"][:, :5])
        z_emb_opp = self.emb_opp_pool(torch.cat([emb_all[:, 5:10], emb_cd[:, 5:10]], dim=-1), d["emb_ids"][:, 5:10])

        faith_all = E(d["faith_ids"])
        faith_val = d["faith_val"].unsqueeze(-1)
        z_faith_own = self.faith_own_pool(torch.cat([faith_all[:, :4], faith_val[:, :4]], dim=-1), d["faith_ids"][:, :4])
        z_faith_opp = self.faith_opp_pool(torch.cat([faith_all[:, 4:8], faith_val[:, 4:8]], dim=-1), d["faith_ids"][:, 4:8])

        ch_in = torch.cat([E(d["ch_ids"]), d["ch_feats"], d["ch_mull_mask"]], dim=-1)
        z_ch_slots = self.choice_slot_enc(ch_in)

        q = self.ch_cross_q(z_ch_slots)
        attn_out, _ = self.ch_cross(q, z_tok, z_tok, key_padding_mask=pad_mask, need_weights=False)
        z_ch_slots = self.ch_cross_norm(z_ch_slots + self.ch_cross_out(attn_out))

        ch_mask = d["ch_valid"].unsqueeze(-1).to(z_ch_slots.dtype)
        ch_masked = z_ch_slots * ch_mask
        ch_mean = ch_masked.sum(dim=1) / ch_mask.sum(dim=1).clamp(min=1.0)
        ch_max = ch_masked.masked_fill(ch_mask == 0, -1e4).max(dim=1).values * (ch_mask.sum(dim=1) > 0).to(z_ch_slots.dtype)
        z_choice = self.choice_pool_out(torch.cat([ch_mean, ch_max], dim=-1))
        z_csrc = F.gelu(self.choice_src_proj(E(d["ch_src_id"])))

        cat = torch.cat([
            z_hand, z_own_b, z_opp_b, z_glob, z_deck,
            z_gy_own, z_gy_opp, z_log_own, z_log_opp,
            z_emb_own, z_emb_opp, z_faith_own, z_faith_opp, z_choice, z_csrc,
        ], dim=-1)
        trunk_feat = self.trunk(cat)

        # 职业条件化 FiLM（恒等初始化：gamma = beta = 0）
        gb = self.cond_mlp(d["class_feat"]).view(B, 2, 256)
        trunk_feat = trunk_feat * (1.0 + gb[:, 0]) + gb[:, 1]
        return trunk_feat, (z_tok, z_h, z_my, z_op, z_ch_slots, pad_mask)

    def _forward_core_decoded(self, d: dict, tbl: torch.Tensor | None = None):
        B = d["globals"].shape[0]
        trunk_feat, (z_tok, z_h, z_my, z_op, z_ch_slots, pad_mask) = self._trunk_decoded(d, tbl)
        g_logits = self.global_act_head(trunk_feat)

        h_in = torch.cat([z_h, trunk_feat.unsqueeze(1).expand(-1, 9, -1)], dim=-1)
        h_out = self.hand_act_head(h_in)
        play_logits = h_out[:, :, 0]
        mode_logits = h_out[:, :, 1:4].reshape(B, 27)

        b_in = torch.cat([z_my, trunk_feat.unsqueeze(1).expand(-1, 5, -1)], dim=-1)
        b_out = self.board_act_head(b_in)
        evo_logits = b_out[:, :, 0]
        sevo_logits = b_out[:, :, 1]

        tgt_tok = torch.cat([self.opp_leader_tok.expand(B, 1, -1), z_op], dim=1)
        atk_pair_in = torch.cat([
            z_my.unsqueeze(2).expand(-1, 5, 6, -1),
            tgt_tok.unsqueeze(1).expand(-1, 5, 6, -1),
            trunk_feat[:, None, None, :].expand(-1, 5, 6, -1),
        ], dim=-1)
        atk_logits = self.attack_pair_head(atk_pair_in).squeeze(-1).reshape(B, 30)

        ch_act_in = torch.cat([
            z_ch_slots,
            trunk_feat.unsqueeze(1).expand(-1, 16, -1),
            d["ch_phase_feat"].unsqueeze(1).expand(-1, 16, -1),
        ], dim=-1)
        ch_act_out = self.choice_act_head(ch_act_in)
        choice_logits = ch_act_out[:, :, 0]
        gy_slot_logits = ch_act_out[:, :, 1]

        # 换牌 4 槽分解残差：swap_score (B,4) 逐卡打分，用 4-bit 掩码加权求和后加到 16 路 choice logits
        mull_in = torch.cat([
            z_h[:, :4, :],
            trunk_feat.unsqueeze(1).expand(-1, 4, -1),
        ], dim=-1)
        swap_score = self.mull_card_head(mull_in).squeeze(-1)                    # (B, 4)
        mull_res = (d["ch_mull_mask"] * swap_score.unsqueeze(1)).sum(-1)         # (B, 16)
        choice_logits = choice_logits + mull_res

        logits = torch.cat([
            g_logits[:, 0:1],     # 0: END_TURN
            play_logits,          # 1..9
            atk_logits,           # 10..39
            evo_logits,           # 40..44
            choice_logits,        # 45..60
            g_logits[:, 1:2],     # 61
            g_logits[:, 2:3],     # 62
            gy_slot_logits,       # 63..78
            mode_logits,          # 79..105
            sevo_logits,          # 106..110
            g_logits[:, 3:4],     # 111
        ], dim=-1)

        v_pub = torch.tanh(self.v_pub_head(trunk_feat).squeeze(-1))
        return logits, v_pub, trunk_feat

    def forward_value_only(self, obs_u8: torch.Tensor):
        """只算 v_pub：跳过全部策略头（搜索叶子评估用）。

        与 forward_actor 的 v_pub 必须逐位一致（同一 trunk 路径、同一 v_pub_head）。
        """
        trunk_feat, _ = self._trunk_decoded(decode_obs_v8(obs_u8))
        return torch.tanh(self.v_pub_head(trunk_feat).squeeze(-1))

    def forward_actor(self, obs_u8: torch.Tensor):
        return self._forward_core(obs_u8)

    def forward_actor_decoded(self, d: dict):
        return self._forward_core_decoded(d)

    def _oracle_value_decoded(self, trunk_feat: torch.Tensor, od: dict,
                              tbl: torch.Tensor | None = None) -> torch.Tensor:
        tbl = self._emb_table_for_forward() if tbl is None else tbl
        E = lambda ids: self._emb_lookup(ids, tbl)          # noqa: E731
        oh_z = self.ora_hand_pool(
            torch.cat([E(od["opp_hand_ids"]), od["opp_hand_feats"]], dim=-1),
            od["opp_hand_ids"],
        )
        od_z = self.ora_deck_pool(E(od["opp_deck_ids"]), od["opp_deck_ids"])
        top_embs = torch.cat([
            E(od["top3_own"]).flatten(1),
            E(od["top3_opp"]).flatten(1),
            od["threat"],
        ], dim=-1)
        ot_z = self.ora_top_proj(top_embs)
        return torch.tanh(self.v_oracle_head(torch.cat([trunk_feat, oh_z, od_z, ot_z], dim=-1)).squeeze(-1))

    def forward(self, obs_u8: torch.Tensor, oracle_u8=None):
        logits, v_pub, trunk_feat = self._forward_core(obs_u8)
        v_oracle = self._oracle_value_decoded(trunk_feat, decode_oracle_v8(oracle_u8)) if oracle_u8 is not None else None
        return logits, v_pub, v_oracle

    def forward_train(self, obs_u8: torch.Tensor, oracle_u8: torch.Tensor):
        return self.forward_train_decoded(decode_obs_v8(obs_u8), decode_oracle_v8(oracle_u8))

    def forward_train_decoded(self, d: dict, od: dict):
        tbl = self._emb_table_for_forward()      # 每步只建一次，两条支路共用
        logits, v_pub, trunk_feat = self._forward_core_decoded(d, tbl)
        v_oracle = self._oracle_value_decoded(trunk_feat, od, tbl)
        aux = {
            "threat": self.aux_threat_head(trunk_feat),
            "turns": self.aux_turns_head(trunk_feat).squeeze(-1),
        }
        return logits, v_pub, v_oracle, aux, trunk_feat

    # ------------------------------------------------------------ 工具
    def n_params(self) -> tuple:
        total = sum(p.numel() for p in self.parameters())
        oracle = sum(p.numel() for m in (self.ora_hand_pool, self.ora_deck_pool, self.ora_top_proj, self.v_oracle_head)
                     for p in m.parameters())
        return total, total - oracle


# ---------------------------------------------------------------- 迁移 v7 -> v8
def _copy_prefix(dst: torch.Tensor, src: torch.Tensor) -> None:
    """把 src 的重叠前缀块复制进 dst；dst 其余位置（新增输入列 / 新输出行）显式置零。"""
    dst.zero_()
    if dst.shape == src.shape:
        dst.copy_(src)
        return
    slices = tuple(slice(0, min(a, b)) for a, b in zip(dst.shape, src.shape))
    dst[slices] = src[slices]


# v7 trunk.0 输入分块 → v8 trunk.0 输入分块（v7 的混池在 v8 拆成主/客两池）
TRUNK_BLOCK_MAP = [
    ((0, 1504), (0, 1504)),        # z_hand / z_own_b / z_opp_b / z_glob / z_deck / gy×2 / log×2
    ((1504, 1600), (1504, 1568)),  # v7 emb 混池(96) → v8 emb_own(64)
    ((1600, 1664), (1632, 1680)),  # v7 faith 混池(64) → v8 faith_own(48)
    ((1664, 1792), (1728, 1856)),  # z_choice
    ((1792, 1856), (1856, 1920)),  # z_csrc
]
# v8 新增通道（v7 没有对应权重）必须保持零列
TRUNK_ZERO_BLOCKS = [(1568, 1632), (1680, 1728)]   # emb_opp / faith_opp
# 输入维度变宽的层：前缀复制 + 新增列零
WIDENED_KEYS = ("hand_enc.0.weight", "board_enc.0.weight", "globals_mlp.0.weight", "choice_slot_enc.0.weight")


def _r2(pred: torch.Tensor, tgt: torch.Tensor) -> float:
    ss_res = float(((pred - tgt) ** 2).sum())
    ss_tot = float(((tgt - tgt.mean(0, keepdim=True)) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _ridge_fit(x: torch.Tensor, y: torch.Tensor, lam: float):
    """闭式岭回归（中心化）：W = (XᵀX + λI)⁻¹ XᵀY，返回 (W, b)。"""
    mx, my = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
    xc, yc = x - mx, y - my
    d = xc.shape[1]
    a = xc.t() @ xc + lam * torch.eye(d, device=x.device, dtype=x.dtype)
    w = torch.linalg.solve(a, xc.t() @ yc)
    b = (my - mx @ w).squeeze(0)
    return w, b


def _ast_align(net: "AsymmetricEntityNetV8", v7_emb: torch.Tensor, splits_path: str = None,
               folds: int = 5, lambdas=(0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
               verbose: bool = True) -> dict:
    """用**训练集卡牌**做 AST → v7 语义空间的闭式岭回归对齐，然后重算全部老卡残差。

    - 只拟合 `splits_v8.json::train_card_ids` 的槽位（OOD 卡牌严格不参与，也不用于选 λ）；
    - 5 折 CV 网格搜索 λ，取验证 R² 最高者，再在全量训练卡上闭式求解 `static_lin`；
    - `static_mlp`（零初始化残差支路）保持接近零，避免高容量外推过拟合；
    - `card_res_emb = v7_emb - static`，训练集老卡 `static + res` 与 v7 逐位相等；
    - OOD 独有卡残差置零，完全由 AST 静态通道预测。
    """
    import json as _json

    splits_path = splits_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits_v8.json")
    train_ids, ood_ids = set(), set()
    if os.path.exists(splits_path):
        sp = _json.load(open(splits_path, encoding="utf-8"))
        train_ids = {int(c) for c in sp.get("train_card_ids", [])}
        ood_ids = {int(c) for c in sp.get("ood_unique_card_ids", [])}

    table = net.card_id_table
    slots = min(len(table), v7_emb.shape[0])
    slot_ids = [(s, int(table[s])) for s in range(1, slots) if int(table[s]) > 0]
    train_slots = [s for s, c in slot_ids if not train_ids or c in train_ids]
    ood_slots = [s for s, c in slot_ids if c in ood_ids]
    ood_set = set(ood_slots)
    other_slots = [s for s, _ in slot_ids if s not in set(train_slots) and s not in ood_set]

    feats = net.static_feats
    tgt = v7_emb.detach().float()
    ts = torch.tensor(train_slots, dtype=torch.long)
    x_all, y_all = feats[ts].clone(), tgt[ts].clone()

    # ---------------- 5 折 CV 选 λ
    n = x_all.shape[0]
    g = torch.Generator(device="cpu").manual_seed(1234)
    perm = torch.randperm(n, generator=g).to(x_all.device)
    fold_id = torch.arange(n, device=x_all.device) % folds
    cv = {}
    for lam in lambdas:
        r2s = []
        for k in range(folds):
            va = perm[fold_id == k]
            tr = perm[fold_id != k]
            w, b = _ridge_fit(x_all[tr], y_all[tr], lam)
            pred = x_all[va] @ w + b
            r2s.append(_r2(pred, y_all[va]))
        cv[float(lam)] = round(sum(r2s) / folds, 5)
    lam_star = max(cv, key=cv.get)

    # ---------------- 全量训练卡闭式求解 → static_lin
    w, b = _ridge_fit(x_all, y_all, lam_star)
    with torch.no_grad():
        net.static_proj.lin.weight.data.copy_(w.t().to(net.static_proj.lin.weight.dtype))
        net.static_proj.lin.bias.data.copy_(b.to(net.static_proj.lin.bias.dtype))
        net.static_proj.mlp[2].weight.data.zero_()     # 非线性支路保持零（留给 Stage 3）
        net.static_proj.mlp[2].bias.data.zero_()
    net.static_proj.eval()
    for p in net.static_proj.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        pred_all = net.static_proj(feats)
        stats = {
            "lambda_star": lam_star,
            "cv_r2": cv,
            "cv_r2_star": cv[lam_star],
            "train_slots": len(train_slots),
            "ood_slots": len(ood_slots),
            "other_slots": len(other_slots),
            "r2_train": round(_r2(pred_all[ts], tgt[ts]), 4),
            "mse_train": round(float(F.mse_loss(pred_all[ts], tgt[ts])), 6),
            "norm_pred_train": round(float(pred_all[ts].norm(dim=-1).mean()), 3),
            "norm_v7_train": round(float(tgt[ts].norm(dim=-1).mean()), 3),
        }
        if ood_slots:
            os_t = torch.tensor(ood_slots, dtype=torch.long)
            stats["r2_ood"] = round(_r2(pred_all[os_t], tgt[os_t]), 4)
            stats["norm_pred_ood"] = round(float(pred_all[os_t].norm(dim=-1).mean()), 3)
            stats["norm_v7_ood"] = round(float(tgt[os_t].norm(dim=-1).mean()), 3)

        # 残差重算：老卡 res = v7 - static；OOD 独有卡 res = 0（纯 AST 预测）
        res = torch.zeros_like(net.card_res_emb.weight.data)
        for s, _ in slot_ids:
            if s in ood_set:
                continue
            res[s] = tgt[s] - pred_all[s]
        # padding 槽（0）与 UNK 槽（4095）保持与 v7 相同的语义：row0 全零、UNK 取 v7 的 1024 行
        res[0] = -pred_all[0]
        unk = net.card_cap - 1
        if v7_emb.shape[0] > 1024 and unk > 0:
            res[unk] = tgt[1024] - pred_all[unk]
        net.card_res_emb.weight.data.copy_(res.to(res.dtype))
        recon = (pred_all[ts] + res[ts])
        stats["recon_max_abs"] = round(float((recon - tgt[ts]).abs().max()), 8)

    if verbose:
        print(f"  [ast-align] ridge folds={folds} | train={stats['train_slots']} ood={stats['ood_slots']} "
              f"other={stats['other_slots']}")
        print(f"  [ast-align] λ*={lam_star:g} 5折CV R²={cv[lam_star]}（" +
              " ".join(f"{k:g}:{v}" for k, v in cv.items()) + "）")
        print(f"  [ast-align] R² train={stats['r2_train']} mse={stats['mse_train']} | "
              f"‖pred‖={stats['norm_pred_train']} vs ‖v7‖={stats['norm_v7_train']}"
              + (f" | R² ood={stats.get('r2_ood')} ‖pred‖={stats.get('norm_pred_ood')} "
                 f"vs ‖v7‖={stats.get('norm_v7_ood')}" if ood_slots else ""))
        print(f"  [ast-align] 训练集老卡 static+res 还原误差 max={stats['recon_max_abs']}")
    return stats


def transfer_v7_to_v8(v7_path: str, out_path: str, bundle_path: str = None, verbose: bool = True) -> dict:
    """把 v7 checkpoint 迁移成 v8 初始化（显式分块配对 + 新增列零初始化）。

    - `card_emb`（dense slot）→ `card_res_emb`（同槽位，前提：同一卡表）；
    - Transformer / 策略头 / 价值头 / 辅助头 / 未变形池：形状一致则逐一复制；
    - `hand_enc` / `board_enc` / `globals_mlp` / `choice_slot_enc`：前缀复制、新增输入列置零；
    - 纹章 / 信仰：v7 混池 → v8「我方」池；「对手」池输出层零初始化；
    - `trunk.0`：按 TRUNK_BLOCK_MAP 显式配对；`emb_opp` / `faith_opp` 段置零；
    - FiLM：恒等初始化（gamma = beta = 0）。
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from net_v7 import build_net as build_v7

    blob = CF.build(bundle_path or CF.BUNDLE_PATH)
    ck7 = torch.load(v7_path, map_location="cpu", weights_only=True)
    assert (ck7.get("arch") or {}).get("type", "v6") in ("v6", "v7"), "expected a v6/v7 checkpoint"
    net7 = build_v7(ck7.get("arch"))
    net7.load_state_dict(ck7["model"])
    net7.eval()

    arch = dict(V8_ARCH)
    net8 = AsymmetricEntityNetV8(
        d_model=arch["d_model"], n_heads=arch["n_heads"], n_layers=arch["n_layers"],
        ff_dim=arch["ff_dim"], card_cap=arch["card_cap"], static_dim=arch["static_dim"], card_blob=blob,
    )

    src = net7.state_dict()
    dst = net8.state_dict()
    exact, block = [], []

    # 1) 形状一致的层直接搬
    for k, v in list(dst.items()):
        if k in ("static_feats", "card_res_emb.weight", "trunk.0.weight"):
            continue
        if k in src and src[k].shape == v.shape:
            dst[k] = src[k].clone()
            exact.append(k)

    # 2) 输入变宽的层：前缀 + 新增列零
    for k in WIDENED_KEYS:
        if k in src and k in dst:
            buf = dst[k].clone()
            _copy_prefix(buf, src[k])
            dst[k] = buf
            block.append(k)

    # 3) 纹章 / 信仰：混池 → 我方池；对手池输出层零
    for v7_prefix, v8_prefix in (("emb_pool.", "emb_own_pool."), ("faith_pool.", "faith_own_pool.")):
        for k, v in src.items():
            if not k.startswith(v7_prefix):
                continue
            dk = v8_prefix + k[len(v7_prefix):]
            if dk not in dst:
                continue
            buf = dst[dk].clone()
            _copy_prefix(buf, v)
            dst[dk] = buf
            block.append(dk)
    for pool in ("emb_opp_pool", "faith_opp_pool"):
        for suffix in ("out_proj.1.weight", "out_proj.1.bias"):
            key = f"{pool}.{suffix}"
            if key in dst:
                dst[key] = torch.zeros_like(dst[key])

    # 4) trunk.0：显式分块配对
    w8 = dst["trunk.0.weight"].clone()
    w8.zero_()
    for (a0, a1), (b0, b1) in TRUNK_BLOCK_MAP:
        take = min(a1 - a0, b1 - b0)
        w8[:, b0:b0 + take] = src["trunk.0.weight"][:, a0:a0 + take]
    for b0, b1 in TRUNK_ZERO_BLOCKS:
        w8[:, b0:b1] = 0.0
    dst["trunk.0.weight"] = w8
    dst["trunk.0.bias"] = src["trunk.0.bias"].clone()
    block.append("trunk.0.weight")

    # 5) FiLM 恒等初始化
    dst["cond_mlp.2.weight"] = torch.zeros_like(dst["cond_mlp.2.weight"])
    dst["cond_mlp.2.bias"] = torch.zeros_like(dst["cond_mlp.2.bias"])

    # 先落盘再对齐：`_ast_align` 直接改 `net8` 的参数，之前依赖 dst 里存的
    # 是同一批 tensor 引用（load_state_dict 会原地拷贝）才侥幸没被覆盖。
    net8.load_state_dict(dst, strict=False)

    # 6) AST 语义对齐 + 残差重算（训练集卡牌上 static+res 严格等于 v7 嵌入）
    align = _ast_align(net8, src["card_emb.weight"], verbose=verbose)

    out = {
        "model": net8.state_dict(),
        "arch": arch,
        "card_id_table": net8.card_id_table,
        "transfer": {"from": os.path.basename(v7_path), "exact": len(exact),
                     "block": sorted(set(block)), "ast_align": align},
    }
    torch.save(out, out_path)
    if verbose:
        total, actor = net8.n_params()
        print(f"[transfer] {os.path.basename(v7_path)} -> {os.path.basename(out_path)}")
        print(f"  exact={len(exact)} block={len(set(block))}")
        print(f"  params total={total:,} actor={actor:,}")
    return out


def _smoke_alignment(v7_path: str = None, bundle_path: str = None, device: str = "cuda"):
    """迁移后数值平滑性检查：同一 obs 上 v7 与 v8 的 logits / v_pub 差异。"""
    import json
    import numpy as np

    v6_dir = os.path.dirname(os.path.abspath(__file__))
    if v6_dir not in sys.path:
        sys.path.insert(0, v6_dir)
    import swb_core
    from net_v7 import load_net_any

    bundle = bundle_path or os.path.join(os.path.dirname(v6_dir), "社区项目", "swb-core-main", "data", "bundle.json")
    swb_core.load_bundle(bundle)
    with open(os.path.join(v6_dir, "decks_v6.json"), "r", encoding="utf-8") as f:
        decks = json.load(f)["decks"]
    g = swb_core.new_game(decks[1]["card_ids"], decks[1]["class_id"], decks[0]["card_ids"], decks[0]["class_id"], 99, 0)
    g.step(45)
    g.step(45)
    obs = np.frombuffer(g.observation_v3(0), dtype=np.uint8).copy()
    t = torch.from_numpy(obs).unsqueeze(0).to(device)

    net7 = load_net_any(v7_path, torch.device(device))
    net8 = load_net_any(os.path.join(v6_dir, "models", "v8_init_from_v7.pt"), torch.device(device))
    with torch.no_grad():
        lg7, vp7, _ = net7.forward_actor(t)
        lg8, vp8, _ = net8.forward_actor(t)
    print(f"  max|Δlogits| = {(lg7 - lg8).abs().max().item():.4f}, "
          f"mean|Δlogits| = {(lg7 - lg8).abs().mean().item():.4f}")
    print(f"  v7 v_pub = {vp7.item():.4f}, v8 v_pub = {vp8.item():.4f}, |Δ| = {(vp7 - vp8).abs().item():.4f}")
    return (lg7 - lg8).abs().max().item()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--transfer", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                       "models", "v7_s3c_rnad_clean_20m.pt"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "models", "v8_init_from_v7.pt"))
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    transfer_v7_to_v8(args.transfer, args.out)
    if not args.no_smoke:
        _smoke_alignment(args.transfer, device=args.device)
