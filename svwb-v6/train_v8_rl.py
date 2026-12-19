# -*- coding: utf-8 -*-
"""SVWB v8 Stage 3 长程 RL 训练器（全通用，零卡 ID / 零形态名硬编码）

相对 `train_v7_ppo.py` 的 6 项升级：

  1. 外部卡池 + 严格 OOD 隔离：`--splits splits_v8.json --pool-key train_deck_ids`，
     训练与 PFSP 对局池只从该 key 读取；`ood_deck_ids` 进池直接报错退出。
  2. 在线自动难度课程：按每套卡组对 PFSP 池的滑动胜率 `w = clamp(1 + 2*(0.55 - wr), 0.5, 2.5)`
     动态调权（先验 2.5/5.0），保留 `--selfplay-frac` 镜像槽位。
  3. 长程资源交换信用分配：`--turn-gae 1`，同回合 g=1.0/l=0.99，换回合 g=0.998/l=0.97；
     `--n-steps` 默认 64；`--value-ret raw`（策略 adv 走 R-NaD 整形奖励，价值 ret 走原始终局回报）。
  4. AST 零样本语义共训：PPO 更新段 `learner.train()` + `res_drop_p=args.res_drop`，
     rollout 段 `learner.eval()` + `res_drop_p=0`；解码统一 `net_v8` 接口，无 aux_arch。
  5. 留出集双口径监控（新带标签缓存：全量 / 非 OOD 切片 + pred_std + 与 v7 argmax 一致率 + logits std）。
  6. PFSP 对手池：可混装 v6 / v7 / v8（`build_net` + `card_id_table` 重排），对手同样走 `forward_actor`。
"""
import argparse
import json
import os
import random
import sys
import time
from collections import deque
from typing import List

import numpy as np
import torch
import torch.nn.functional as F

V6_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(V6_DIR)
if V6_DIR not in sys.path:
    sys.path.insert(0, V6_DIR)

import card_features as CF  # noqa: E402
import swb_core  # noqa: E402
from net_v6 import ACTION_SIZE, OBS_V3_SIZE, ORACLE_SIZE, masked_policy_stats  # noqa: E402
from net_v7 import build_net, load_net_any  # noqa: E402
from net_v8 import (  # noqa: E402
    CARD_CAP,
    V8_ARCH,
    decode_obs_v8,
    decode_oracle_v8,
    threat_from_bytes_v8,
)

BUNDLE_PATH = os.path.join(ROOT_DIR, "社区项目", "swb-core-main", "data", "bundle.json")
DECKS_PATH = os.path.join(V6_DIR, "decks_v6.json")

W_LOW, W_MID, W_HIGH = 0.85, 1.35, 1.15
TURNS_NORM = 100.0
CUR_PRIOR_W, CUR_PRIOR_G = 2.5, 5.0


# --------------------------------------------------------------------- 网络装载
def _load_state_any(arch, state, card_table, dev):
    """把 CPU state_dict 装成可前向网络（v8 需要按 card_id_table 重排残差表）。"""
    net = build_net(arch or {})
    sd = dict(state)
    if (arch or {}).get("type") == "v8":
        w = sd.pop("card_res_emb.weight", None)
        net.load_state_dict(sd, strict=False)
        if w is not None:
            if card_table:
                net.remap_residual(w.to(net.card_res_emb.weight.dtype), card_table)
            else:
                n = min(w.shape[0], net.card_res_emb.weight.shape[0])
                net.card_res_emb.weight.data[:n] = w[:n].to(net.card_res_emb.weight.dtype)
    else:
        net.load_state_dict(sd)
    net.res_drop_p = 0.0
    return net.to(dev).eval()


def _cpu_state(m):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


# --------------------------------------------------------------------- 环境配对环境
def make_env_pairs(decks_w, n_envs, rng, mirror_frac=0.25):
    """按外部卡组权重抽样（含镜像槽位）。decks_w = [(deck_dict, weight)]。"""
    cards = [(list(d["card_ids"]), int(d["class_id"])) for d, _ in decks_w]
    w = np.asarray([max(1e-3, float(x)) for _, x in decks_w], dtype=np.float64)
    w = w / w.sum()
    n_mirror = int(n_envs * mirror_frac)
    pairs, seeds, idx_a, idx_b = [], [], [], []
    for i in range(n_envs):
        if i < n_mirror:
            j = int(rng.choices(range(len(cards)), weights=w, k=1)[0])
            k = j
        else:
            j = int(rng.choices(range(len(cards)), weights=w, k=1)[0])
            k = int(rng.choices(range(len(cards)), weights=w, k=1)[0])
        ca, cla = cards[j]
        cb, clb = cards[k]
        pairs.append((ca, cla, cb, clb))
        seeds.append(rng.randrange(1 << 30))
        idx_a.append(j)
        idx_b.append(k)
    return pairs, seeds, idx_a, idx_b


def _build_rotation_tech_ctx(bundle_path):
    """构建指定环境（基础包 + 最近 6 个可扩展包）合法科技卡替换表。"""
    bundle = json.load(open(bundle_path, encoding="utf-8"))
    cards = bundle.get("cards") or []
    exp_sets = sorted({
        int(c["card_set_id"])
        for c in cards
        if int(c.get("card_set_id", 0)) not in (10000, 90000) and c.get("is_collectible", True)
    })
    rot_sets = {10000} | set(exp_sets[-6:])
    by_id = {int(c["card_id"]): c for c in cards}
    rot_cards = [
        c for c in cards
        if int(c.get("card_set_id", 0)) in rot_sets and c.get("is_collectible", True)
    ]
    by_cls = {}
    for cls_id in range(8):
        by_cls[cls_id] = [c for c in rot_cards if int(c.get("class_id", -1)) in (cls_id, 0)]
    return {"by_id": by_id, "by_cls": by_cls}


def _apply_tech_swap(card_ids, cls_id, max_swaps, tech_ctx, rng):
    """不修改原列表，确定性替换 1..max_swaps 张同职业/相近费用（±1）且不超 3 张的指定合法卡。"""
    out = list(card_ids)
    if max_swaps <= 0 or tech_ctx is None:
        return out
    cands = tech_ctx["by_cls"].get(int(cls_id))
    if not cands:
        return out
    by_id = tech_ctx["by_id"]
    from collections import Counter
    cnt = Counter(int(x) for x in out)
    k_swaps = rng.randint(1, max_swaps)
    idxs = list(range(len(out)))
    rng.shuffle(idxs)
    swapped = 0
    for pos in idxs:
        if swapped >= k_swaps:
            break
        old_cid = int(out[pos])
        meta = by_id.get(old_cid)
        if not meta:
            continue
        r_cost = int(meta.get("cost", 0))
        r_type = meta.get("card_type")
        start = rng.randrange(len(cands))
        picked = None
        for tier in (0, 1, 2):
            for j in range(len(cands)):
                cand = cands[(start + j) % len(cands)]
                ncid = int(cand["card_id"])
                if ncid == old_cid or cnt.get(ncid, 0) >= 3:
                    continue
                if abs(int(cand.get("cost", 0)) - r_cost) > 1:
                    continue
                cc = int(cand.get("class_id", -1))
                if tier == 0 and (cc != int(cls_id) or cand.get("card_type") != r_type):
                    continue
                if tier == 1 and cc != int(cls_id):
                    continue
                picked = ncid
                break
            if picked is not None:
                break
        if picked is not None:
            cnt[old_cid] -= 1
            if cnt[old_cid] <= 0:
                cnt.pop(old_cid, None)
            cnt[picked] = cnt.get(picked, 0) + 1
            out[pos] = picked
            swapped += 1
    return out


def make_hero_env_pairs(
    hero_decks,
    opp_decks,
    opp_weights,
    n_envs,
    n_self,
    rng,
    mirror_prob=0.10,
    self_opp_weights=None,
    tech_swap_ctx=None,
    opp_tech_swap=0,
    opp_swap_prob=0.25,
):
    """主角锚定共训配对：每局必有一侧执 hero_decks，另一侧执 opp_decks（保留 mirror_prob 内战镜像）。
    - 自博弈槽位 e < n_self：主角严格 50% 先手 / 50% 后手，learner 同时执双座位。
    - PFSP 槽位 e >= n_self：强制 hero 在 learner 座位 lseat = e % 2，opp 在 1 - lseat。
    """
    hw = np.asarray([max(1e-6, float(d.get("weight", 1.0))) for d in hero_decks], dtype=np.float64)
    hw /= hw.sum()
    ow = np.asarray([max(1e-3, float(x)) for x in opp_weights], dtype=np.float64)
    ow /= ow.sum()
    if self_opp_weights is not None:
        sow = np.asarray([max(1e-3, float(x)) for x in self_opp_weights], dtype=np.float64)
        sow /= sow.sum()
    else:
        sow = ow

    self_seats = [0] * (n_self // 2) + [1] * (n_self - n_self // 2)
    rng.shuffle(self_seats)

    pairs, seeds, opp_idx = [], [], []
    for e in range(n_envs):
        hi = int(rng.choices(range(len(hero_decks)), weights=hw, k=1)[0])
        hd = hero_decks[hi]
        if rng.random() < mirror_prob:
            oi = -1
            od = hero_decks[int(rng.choices(range(len(hero_decks)), weights=hw, k=1)[0])]
        else:
            w_pick = sow if e < n_self else ow
            oi = int(rng.choices(range(len(opp_decks)), weights=w_pick, k=1)[0])
            od = opp_decks[oi]

        opp_cards = list(od["card_ids"])
        opp_cls = int(od["class_id"])
        if oi >= 0 and opp_tech_swap > 0 and tech_swap_ctx is not None and rng.random() < opp_swap_prob:
            opp_cards = _apply_tech_swap(opp_cards, opp_cls, opp_tech_swap, tech_swap_ctx, rng)

        hseat = self_seats[e] if e < n_self else (e % 2)
        if hseat == 0:
            ca, cla = list(hd["card_ids"]), int(hd["class_id"])
            cb, clb = opp_cards, opp_cls
        else:
            ca, cla = opp_cards, opp_cls
            cb, clb = list(hd["card_ids"]), int(hd["class_id"])
        pairs.append((ca, cla, cb, clb))
        seeds.append(rng.randrange(1 << 30))
        opp_idx.append(oi)
    return pairs, seeds, opp_idx


@torch.no_grad()
def sample_legal_actions(logits, mask_u8):
    legal = mask_u8 > 0
    safe = logits.float().masked_fill(~legal, -1e9)
    probs = F.softmax(safe, dim=-1)
    act = torch.multinomial(probs, num_samples=1).squeeze(-1)
    logp = F.log_softmax(safe, dim=-1).gather(1, act.unsqueeze(-1)).squeeze(-1)
    return act, logp


def compute_zero_sum_gae(rews, dones, dps, vals, next_dp, next_val, gamma, lam,
                         turn_gae=False, g_same=1.0, l_same=0.99, g_switch=0.998, l_switch=0.97,
                         rews_val=None):
    """零和视角 GAE；turn_gae 时按「玩家回合边界」折现（同回合几乎不折现）。"""
    T, N = rews.shape
    adv = torch.zeros_like(rews)
    last = torch.zeros(N, dtype=rews.dtype, device=rews.device)
    adv_v = torch.zeros_like(rews) if rews_val is not None else None
    last_v = torch.zeros(N, dtype=rews.dtype, device=rews.device) if rews_val is not None else None
    for t in range(T - 1, -1, -1):
        non_term = 1.0 - dones[t]
        ndp = dps[t + 1] if t < T - 1 else next_dp
        nv = vals[t + 1] if t < T - 1 else next_val
        same = ndp == dps[t]
        sign = torch.where(same, 1.0, -1.0)
        if turn_gae:
            g = torch.where(same, torch.full_like(rews[t], g_same), torch.full_like(rews[t], g_switch))
            l = torch.where(same, torch.full_like(rews[t], l_same), torch.full_like(rews[t], l_switch))
        else:
            g = gamma
            l = lam
        gns = g * non_term * sign
        delta = rews[t] + gns * nv - vals[t]
        last = delta + gns * l * last
        adv[t] = last
        if rews_val is not None:
            delta_v = rews_val[t] + gns * nv - vals[t]
            last_v = delta_v + gns * l * last_v
            adv_v[t] = last_v
    if rews_val is not None:
        return adv, adv + vals, adv_v + vals
    return adv, adv + vals


def turn_weight(turns: torch.Tensor, w_low: float = W_LOW, w_mid: float = W_MID,
                w_high: float = W_HIGH) -> torch.Tensor:
    w = torch.full(turns.shape, float(w_high), dtype=torch.float32, device=turns.device)
    w = torch.where(turns <= 10, torch.full_like(w, float(w_mid)), w)
    w = torch.where(turns <= 4, torch.full_like(w, float(w_low)), w)
    return w


class RolloutBuf:
    """一套完整的 rollout 缓冲（`--async-rollout cross` 的双缓冲单元）。

    每套自带 GPU 轨迹张量、turn 目标与「当前帧」obs/oracle/mask/dp 副本，
    以及绑定的迭代冻结残差掩码 —— 保证 Update 用到的 mask 与采集该 buf 时严格一致。
    注意：ep_len（对局长度计数）**不在这里**，双缓冲共用绑定到 env 的唯一一份，
    否则跨迭代接续的对局会被两套计数器各算一半，aux_turns 标签直接错位。
    """

    def __init__(self, T, N, dev):
        self.r_obs = torch.empty((T, N, OBS_V3_SIZE), dtype=torch.uint8, device=dev)
        self.r_ora = torch.empty((T, N, ORACLE_SIZE), dtype=torch.uint8, device=dev)
        self.r_mask = torch.empty((T, N, ACTION_SIZE), dtype=torch.uint8, device=dev)
        self.r_act = torch.empty((T, N), dtype=torch.long, device=dev)
        self.r_logp = torch.empty((T, N), dtype=torch.float32, device=dev)
        self.r_val = torch.empty((T, N), dtype=torch.float32, device=dev)
        self.r_rew = torch.empty((T, N), dtype=torch.float32, device=dev)
        self.r_done = torch.empty((T, N), dtype=torch.float32, device=dev)
        self.r_dp = torch.empty((T, N), dtype=torch.uint8, device=dev)
        self.r_train = torch.empty((T, N), dtype=torch.bool, device=dev)
        self.turns_tgt = np.zeros((T, N), dtype=np.float32)
        self.turns_ok = np.zeros((T, N), dtype=np.float32)
        self.cur_obs = torch.empty((N, OBS_V3_SIZE), dtype=torch.uint8, device=dev)
        self.cur_ora = torch.empty((N, ORACLE_SIZE), dtype=torch.uint8, device=dev)
        self.cur_mask = torch.empty((N, ACTION_SIZE), dtype=torch.uint8, device=dev)
        self.cur_dp = torch.empty(N, dtype=torch.uint8, device=dev)
        self.mask = None        # 采集时冻结的残差掩码
        self.ast_only = False   # 该 buf 是否为 AST-Only 轮
        self.self_np = None     # 该 buf 的镜像槽位口径
        self.loc = None         # 后台采集得到的局部统计（完赛课程等）


@torch.no_grad()
def monitor_heldout(net, obs_np, out_np, ood_np, dev, use_bf16, chunk=4096):
    """在新带标签留出集上算 全量 / 非 OOD 切片 MSE 与 pred_std。"""
    was_training = net.training
    net.eval()
    preds = []
    for s in range(0, obs_np.shape[0], chunk):
        x = torch.from_numpy(obs_np[s:s + chunk]).float().to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, vp, _ = net.forward_actor(x)
        preds.append(vp.float().cpu().numpy())
    if was_training:
        net.train()
    p = np.concatenate(preds)
    clean = ~ood_np
    return (float(np.mean((p - out_np) ** 2)), float(np.mean((p[clean] - out_np[clean]) ** 2)),
            float(p.std()))


@torch.no_grad()
def policy_health(net, ref, obs_np, dev, use_bf16, n=4096, chunk=2048, mask_np=None):
    """与参照网络（v7）的 argmax 一致率 + 两侧 logits std。

    `mask_np` 给定时只在**合法动作**上取 argmax（与 eval_v8_gate 同口径）；
    缺省时退回全 112 维 argmax，调用方需在日志里注明口径。
    """
    net.eval()
    idx = np.arange(min(n, obs_np.shape[0]))
    agree = tot = 0.0
    std_l = []
    std_r = []
    for s in range(0, len(idx), chunk):
        b = idx[s:s + chunk]
        x = torch.from_numpy(obs_np[b]).float().to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lg_l, _, _ = net.forward_actor(x)
            lg_r, _, _ = ref.forward_actor(x)
        lg_l = lg_l.float()
        lg_r = lg_r.float()
        if mask_np is not None:
            m = torch.from_numpy(mask_np[b]).to(dev).float()
            legal = m > 0
            lg_l = lg_l.masked_fill(~legal, float("-inf"))
            lg_r = lg_r.masked_fill(~legal, float("-inf"))
            agree += float((lg_l.argmax(-1) == lg_r.argmax(-1)).sum())
            std_l.append(float(lg_l[legal].std()))
            std_r.append(float(lg_r[legal].std()))
        else:
            agree += float((lg_l.argmax(-1) == lg_r.argmax(-1)).sum())
            std_l.append(float(lg_l.std()))
            std_r.append(float(lg_r.std()))
        tot += lg_l.shape[0]
    return agree / max(tot, 1.0), float(np.mean(std_l)), float(np.mean(std_r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=str, default=os.path.join(V6_DIR, "models", "v8_warmstart.pt"))
    ap.add_argument("--out", type=str, default=os.path.join(V6_DIR, "models", "v8_probe_2m.pt"))
    ap.add_argument("--out-dir", type=str, default=os.path.join(V6_DIR, "league_v8"))
    ap.add_argument("--splits", type=str, default=os.path.join(V6_DIR, "splits_v8.json"))
    ap.add_argument("--pool-key", type=str, default="train_deck_ids",
                    help="从 --splits 读取的训练卡池 key（换版本/快适应只切这个）")
    ap.add_argument("--deck-pool-json", type=str, default="",
                    help="外部主角/对手专精卡池 JSON（含 hero_decks 与 opp_decks；启用后跳过 splits OOD 拦截）")
    ap.add_argument("--turn-weights", type=str, default="0.85,1.35,1.15",
                    help="T<=4, T5..10, T>10 的回合损失权重（逗号分隔 3 个浮点数）")
    ap.add_argument("--mirror-prob", type=float, default=0.10,
                    help="hero_mode 下主角内战镜像概率（>=1.0 时全量主角内部镜像）")
    ap.add_argument("--selfplay-arch-uniform", action="store_true",
                    help="hero_mode 自博弈槽位(e < n_self)按对手 archetype 均权采样")
    ap.add_argument("--cur-cap-games", type=float, default=0.0,
                    help=">0 时在每次 reconfig 前对难度课程统计做等效局数封顶衰减")
    ap.add_argument("--sticky-snaps", type=str, default="",
                    help="逗号分隔的常驻强敌 PFSP 权重（永不从 pool 淘汰）")
    ap.add_argument("--sticky-frac", type=float, default=0.35,
                    help="PFSP 抽样时命中小池常驻 sticky 强敌的概率")
    ap.add_argument("--frozen-opp", type=str, default="",
                    help="单一冻结对手权重路径（Exploiter 模式：锁死 opp_net，不追加不切换快照）")
    ap.add_argument("--opp-tech-swap", type=int, default=0,
                    help=">0 时以 --opp-swap-prob 概率对对手卡组做 1..N 张指定合法科技卡替换")
    ap.add_argument("--opp-swap-prob", type=float, default=0.25,
                    help="--opp-tech-swap 触发概率")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--n-steps", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--total-steps", type=int, default=2_000_000)
    ap.add_argument("--bench-steps", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.97)
    ap.add_argument("--turn-gae", type=int, default=1)
    ap.add_argument("--g-same", type=float, default=1.0)
    ap.add_argument("--l-same", type=float, default=0.99)
    ap.add_argument("--g-switch", type=float, default=0.998)
    ap.add_argument("--l-switch", type=float, default=0.97)
    ap.add_argument("--clip-range", type=float, default=0.15)
    ap.add_argument("--lr-start", type=float, default=3e-5)
    ap.add_argument("--lr-end", type=float, default=2e-5)
    ap.add_argument("--ent-start", type=float, default=0.008)
    ap.add_argument("--ent-end", type=float, default=0.006)
    ap.add_argument("--kl-anchor-start", type=float, default=0.0)
    ap.add_argument("--kl-anchor-end", type=float, default=0.0)
    ap.add_argument("--teacher", type=str, nargs="?", const="", default=os.path.join(V6_DIR, "models", "v8_warmstart.pt"),
                    help="R-NaD 正则锚 / KL 锚参照（留空则关闭）")
    ap.add_argument("--selfplay-frac", type=float, default=0.25)
    ap.add_argument("--w-oracle", type=float, default=0.5)
    ap.add_argument("--w-pub", type=float, default=0.4)
    ap.add_argument("--w-threat", type=float, default=0.10)
    ap.add_argument("--w-turns", type=float, default=0.05)
    ap.add_argument("--res-drop", type=float, default=0.15,
                    help="PPO 更新段单卡残差失活概率（rollout 恒 0）")
    ap.add_argument("--res-wd", type=float, default=0.8,
                    help="card_res_emb 参数组 weight_decay（长程冲强度可调回 1e-4）")
    ap.add_argument("--static-lr-scale", type=float, default=3.0,
                    help="static_proj 参数组 lr 倍率（长程可调回 1.0）")
    ap.add_argument("--cur-prior-w", type=float, default=CUR_PRIOR_W)
    ap.add_argument("--cur-prior-g", type=float, default=CUR_PRIOR_G)
    ap.add_argument("--cur-strength", type=float, default=2.0)
    ap.add_argument("--cur-center", type=float, default=0.55)
    ap.add_argument("--cur-lo", type=float, default=0.5)
    ap.add_argument("--cur-hi", type=float, default=2.5)
    ap.add_argument("--snap-every", type=int, default=500_000)
    ap.add_argument("--pfsp-every", type=int, default=200_000)
    ap.add_argument("--reconfig-every", type=int, default=1_000_000)
    ap.add_argument("--save-every", type=int, default=3_000_000)
    ap.add_argument("--init-snaps", type=str, default="",
                    help="逗号分隔的 PFSP 预装权重（v6/v7/v8 混装）")
    ap.add_argument("--max-sec", type=float, default=0.0)
    ap.add_argument("--compile-update", action="store_true")
    ap.add_argument("--compile-update-mode", type=str, default="default")
    ap.add_argument("--drop-tail", type=int, default=1)
    ap.add_argument("--rnad-eta", type=float, default=0.05)
    ap.add_argument("--rnad-sync-every", type=int, default=1_000_000)
    ap.add_argument("--value-ret", type=str, default="raw", choices=["raw", "shaped"])
    ap.add_argument("--monitor-heldout", type=str, default=os.path.join(V6_DIR, "v8_heldout_labelled.npz"),
                    help="新带标签留出集缓存（obs/out/ood）")
    ap.add_argument("--monitor-old", type=str, default=os.path.join(V6_DIR, "v7_heldout_cache.npz"),
                    help="旧留出集缓存（obs/out），仅算全量 MSE 做跨版本对照")
    ap.add_argument("--monitor-mse", type=float, default=0.86, help="熔断：新留出集全量 MSE 上限")
    ap.add_argument("--monitor-std", type=float, default=0.40, help="熔断：pred_std 下限")
    ap.add_argument("--monitor-every", type=int, default=2_000_000,
                    help="留出集监控间隔（独立于 --rnad-sync-every）；0 关闭")
    ap.add_argument("--ast-only-every", type=int, default=6,
                    help="每 N 个迭代跑一轮「残差全零 + 100%% 对称自博弈」；0 关闭")
    ap.add_argument("--async-rollout", type=str, default="off", choices=["off", "half", "cross"],
                    help="rollout 异步化：off=旧同步（默认，行为完全不变）；"
                         "half=批内两半流水线（零策略滞后）；cross=跨迭代双缓冲（1 迭代策略滞后）")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    snaps_dir = os.path.join(args.out_dir, "snaps")
    os.makedirs(snaps_dir, exist_ok=True)

    # ---------------------------------------------------------------- 留出集
    held = None
    held_mask = None
    if args.monitor_heldout and os.path.exists(args.monitor_heldout):
        z = np.load(args.monitor_heldout)
        held = (np.ascontiguousarray(z["obs"], dtype=np.uint8),
                np.ascontiguousarray(z["out"], dtype=np.float32),
                np.ascontiguousarray(z["ood"], dtype=bool))
        if "mask" in z.files:
            held_mask = np.ascontiguousarray(z["mask"], dtype=np.float32)
        print(f"[monitor] 新留出集 n={held[0].shape[0]} OOD 切片 {int(held[2].sum())} "
              f"(gate mse<={args.monitor_mse:.3f} std>={args.monitor_std:.2f}) "
              f"| 一致率口径={'合法动作' if held_mask is not None else '全112维参考（缓存无 mask）'}",
              flush=True)
    held_old = None
    if args.monitor_old and os.path.exists(args.monitor_old):
        z = np.load(args.monitor_old)
        held_old = (np.ascontiguousarray(z["obs"], dtype=np.uint8),
                    np.ascontiguousarray(z["out"], dtype=np.float32))

    # ---------------------------------------------------------------- 卡池（外部）
    swb_core.load_bundle(BUNDLE_PATH)
    hero_mode = bool(args.deck_pool_json)
    hero_decks = []
    opp_decks = []
    splits = {}
    if hero_mode:
        pool_blob = json.loads(open(args.deck_pool_json, encoding="utf-8").read())
        hero_decks = list(pool_blob.get("hero_decks") or [])
        opp_decks = list(pool_blob.get("opp_decks") or [])
        if not hero_decks or not opp_decks:
            raise RuntimeError(f"--deck-pool-json 缺少 hero_decks 或 opp_decks: {args.deck_pool_json}")
        decks = hero_decks + opp_decks
        print(f"[rl-v8] hero-pool={os.path.basename(args.deck_pool_json)} "
              f"hero_decks={len(hero_decks)} opp_decks={len(opp_decks)} "
              f"opp_arch={len({d.get('archetype', d['id']) for d in opp_decks})}", flush=True)
    else:
        splits = json.load(open(args.splits, encoding="utf-8"))
        if args.pool_key not in splits:
            raise RuntimeError(f"--pool-key {args.pool_key} 不在 {os.path.basename(args.splits)}：{list(splits.keys())}")
        pool_ids = [str(x) for x in splits[args.pool_key]]
        ood_ids = {str(x) for x in splits.get("ood_deck_ids", [])}
        leak = sorted(set(pool_ids) & ood_ids)
        if leak:
            raise RuntimeError(f"OOD 泄漏：{args.pool_key} 里含 ood_deck_ids {leak}")

        all_decks = json.load(open(DECKS_PATH, encoding="utf-8"))["decks"]
        by_id = {d["id"]: d for d in all_decks}
        decks = [by_id[i] for i in pool_ids if i in by_id]
        if not decks:
            raise RuntimeError("训练卡池为空")
        print(f"[rl-v8] decks={len(decks)} pool_key={args.pool_key} "
              f"archetypes={len({d.get('archetype', d['id']) for d in decks})} "
              f"ood_excluded={len(ood_ids)}", flush=True)

    tw_parts = [float(x.strip()) for x in args.turn_weights.split(",") if x.strip()]
    if len(tw_parts) != 3:
        raise RuntimeError(f"--turn-weights 需要 3 个逗号分隔浮点数，收到: {args.turn_weights}")
    w_low, w_mid, w_high = tw_parts
    print(f"[rl-v8] turn_weights=({w_low}, {w_mid}, {w_high})", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    N, T = args.envs, args.n_steps
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.set_float32_matmul_precision("high")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    learner = load_net_any(args.init, dev)
    for p in learner.parameters():
        p.requires_grad_(True)
    learner.res_drop_p = 0.0
    total_p, actor_p = learner.n_params()
    print(f"[rl-v8] init={os.path.basename(args.init)} params total={total_p:,} actor={actor_p:,}", flush=True)
    print(f"[rl-v8] 全参数 requires_grad: {all(p.requires_grad for p in learner.parameters())} | "
          f"static_lin ‖W‖={float(learner.static_proj.lin.weight.detach().norm()):.3f} "
          f"static_mlp ‖W2‖={float(learner.static_proj.mlp[2].weight.detach().norm()):.5f}", flush=True)

    fwd_train = learner.forward_train_decoded
    if args.compile_update:
        try:
            fwd_train = torch.compile(learner.forward_train_decoded, mode=args.compile_update_mode)
            print("[rl-v8] update-only torch.compile enabled", flush=True)
        except Exception as e:
            fwd_train = learner.forward_train_decoded
            print(f"[rl-v8] update compile unavailable, fallback eager: {e}", flush=True)

    # ---------------------------------------------------------------- 参照网络 / PFSP 池
    teacher = None
    if args.teacher and args.teacher.lower() != "none" and os.path.exists(args.teacher) and (args.kl_anchor_start > 0 or args.rnad_eta > 0):
        teacher = load_net_any(args.teacher, dev)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.res_drop_p = 0.0
        teacher.eval()
        print(f"[rl-v8] R-NaD/ KL 锚 -> {os.path.basename(args.teacher)} eta={args.rnad_eta}", flush=True)

    ref_v7 = None
    v7_path = os.path.join(V6_DIR, "models", "v7_s3c_rnad_clean_20m.pt")
    if os.path.exists(v7_path):
        ref_v7 = load_net_any(v7_path, dev)   # 仅用于策略一致率诊断

    frozen_mode = bool(args.frozen_opp)
    if frozen_mode:
        if not os.path.exists(args.frozen_opp):
            raise RuntimeError(f"--frozen-opp 不存在: {args.frozen_opp}")
        ck = torch.load(args.frozen_opp, map_location="cpu", weights_only=True)
        pool: List[dict] = [{
            "name": os.path.splitext(os.path.basename(args.frozen_opp))[0],
            "state": ck["model"],
            "arch": ck.get("arch") or {"type": "v6"},
            "table": ck.get("card_id_table"),
            "wins": 1.0,
            "games": 2.0,
            "sticky": True,
        }]
        active_snap_idx = 0
        opp_net = _load_state_any(pool[0]["arch"], pool[0]["state"], pool[0]["table"], dev)
        print(f"[rl-v8] frozen_opp locked -> {os.path.basename(args.frozen_opp)}", flush=True)
    else:
        pool = [{"name": "init", "state": _cpu_state(learner), "arch": dict(V8_ARCH),
                 "table": list(learner.card_id_table), "wins": 1.0, "games": 2.0, "sticky": False}]
        preload = [s.strip() for s in args.init_snaps.split(",") if s.strip()] or [v7_path]
        for spath in preload:
            if not os.path.exists(spath):
                print(f"[rl-v8] skip missing PFSP snap {spath}", flush=True)
                continue
            ck = torch.load(spath, map_location="cpu", weights_only=True)
            pool.append({"name": os.path.splitext(os.path.basename(spath))[0], "state": ck["model"],
                         "arch": ck.get("arch") or {"type": "v6"}, "table": ck.get("card_id_table"),
                         "wins": 1.0, "games": 2.0, "sticky": False})
            print(f"[rl-v8] preloaded PFSP {(ck.get('arch') or {}).get('type', 'v6')} "
                  f"{os.path.basename(spath)}", flush=True)
        for spath in [s.strip() for s in args.sticky_snaps.split(",") if s.strip()]:
            if not os.path.exists(spath):
                print(f"[rl-v8] skip missing sticky PFSP snap {spath}", flush=True)
                continue
            ck = torch.load(spath, map_location="cpu", weights_only=True)
            pool.append({"name": os.path.splitext(os.path.basename(spath))[0], "state": ck["model"],
                         "arch": ck.get("arch") or {"type": "v6"}, "table": ck.get("card_id_table"),
                         "wins": 1.0, "games": 2.0, "sticky": True})
            print(f"[rl-v8] preloaded sticky PFSP {(ck.get('arch') or {}).get('type', 'v6')} "
                  f"{os.path.basename(spath)} (frac={args.sticky_frac})", flush=True)
        active_snap_idx = len(pool) - 1
        opp_net = _load_state_any(pool[active_snap_idx]["arch"], pool[active_snap_idx]["state"],
                                  pool[active_snap_idx]["table"], dev)

    # ---------------------------------------------------------------- 参数组差异化 lr / wd
    g_static, g_res, g_rest = [], [], []
    for name, p in learner.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("static_proj"):
            g_static.append(p)
        elif name.startswith("card_res_emb"):
            g_res.append(p)
        else:
            g_rest.append(p)
    groups = [
        {"params": g_static, "lr_scale": args.static_lr_scale, "weight_decay": 1e-4, "name": "static"},
        {"params": g_res, "lr_scale": 1.0, "weight_decay": args.res_wd, "name": "res_emb"},
        {"params": g_rest, "lr_scale": 1.0, "weight_decay": 1e-4, "name": "rest"},
    ]
    print(f"[rl-v8] 参数组 static={sum(p.numel() for p in g_static):,}(×{args.static_lr_scale} lr, wd 1e-4) "
          f"res_emb={sum(p.numel() for p in g_res):,}(×1.0 lr, wd {args.res_wd}) "
          f"rest={sum(p.numel() for p in g_rest):,}(×1.0 lr, wd 1e-4)", flush=True)
    adamw_kw = dict(lr=args.lr_start, eps=1e-5)
    try:
        opt = torch.optim.AdamW(groups, fused=(dev.type == "cuda"), **adamw_kw)
        print(f"[rl-v8] AdamW fused={dev.type == 'cuda'}", flush=True)
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(groups, **adamw_kw)

    # ---------------------------------------------------------------- 自动难度课程状态
    n_self = int(N * args.selfplay_frac)
    deck_stats = {d["id"]: {"wins": args.cur_prior_w, "games": args.cur_prior_g} for d in decks}
    opp_stats = {d["id"]: {"wins": args.cur_prior_w, "games": args.cur_prior_g} for d in opp_decks}
    hero_seat_stats = [{"wins": 0.0, "games": 0.0}, {"wins": 0.0, "games": 0.0}]

    def deck_weights():
        if hero_mode:
            out = []
            for d in opp_decks:
                s = opp_stats[d["id"]]
                wr = s["wins"] / max(s["games"], 1e-6)
                out.append(float(np.clip(1.0 + 2.5 * (0.55 - wr), 0.5, 3.0)))
            return out
        out = []
        for d in decks:
            s = deck_stats[d["id"]]
            wr = s["wins"] / max(s["games"], 1e-6)
            out.append(float(np.clip(1.0 + args.cur_strength * (args.cur_center - wr),
                                     args.cur_lo, args.cur_hi)))
        return out

    def report_curriculum(tag):
        ws = deck_weights()
        if hero_mode:
            wrs = [opp_stats[d["id"]]["wins"] / max(opp_stats[d["id"]]["games"], 1e-6) for d in opp_decks]
            g_cnt = [int(max(0, round(opp_stats[d["id"]]["games"] - args.cur_prior_g))) for d in opp_decks]
            order = np.argsort(wrs)
            hard = [(opp_decks[i]["id"], opp_decks[i].get("archetype", "?"), round(ws[i], 2),
                     round(wrs[i], 3), g_cnt[i]) for i in order[:5]]
            fwr = (hero_seat_stats[0]["wins"] / hero_seat_stats[0]["games"] * 100.0) if hero_seat_stats[0]["games"] else 0.0
            swr = (hero_seat_stats[1]["wins"] / hero_seat_stats[1]["games"] * 100.0) if hero_seat_stats[1]["games"] else 0.0
            print(f"[curriculum{tag}] 难打对手Top5 {hard} | 主角先手={fwr:.1f}%({int(hero_seat_stats[0]['games'])}) "
                  f"后手={swr:.1f}%({int(hero_seat_stats[1]['games'])})", flush=True)
            return
        wrs = [deck_stats[d["id"]]["wins"] / max(deck_stats[d["id"]]["games"], 1e-6) for d in decks]
        order = np.argsort(ws)
        hi = [(decks[i]["id"], round(ws[i], 2), round(wrs[i], 3)) for i in order[::-1][:3]]
        lo = [(decks[i]["id"], round(ws[i], 2), round(wrs[i], 3)) for i in order[:3]]
        print(f"[curriculum{tag}] 权重最高 {hi} | 最低 {lo}", flush=True)

    self_opp_weights = None
    if hero_mode and args.selfplay_arch_uniform:
        arch_cnt = {}
        for d in opp_decks:
            a = str(d.get("archetype") or d["id"])
            arch_cnt[a] = arch_cnt.get(a, 0) + 1
        self_opp_weights = [1.0 / arch_cnt[str(d.get("archetype") or d["id"])] for d in opp_decks]
        print(f"[rl-v8] selfplay_arch_uniform=True (unique_opp_arch={len(arch_cnt)})", flush=True)

    tech_swap_ctx = _build_rotation_tech_ctx(BUNDLE_PATH) if (hero_mode and args.opp_tech_swap > 0) else None
    if tech_swap_ctx is not None:
        print(f"[rl-v8] opp_tech_swap=1..{args.opp_tech_swap} prob={args.opp_swap_prob}", flush=True)

    if hero_mode:
        pairs, seeds, opp_idx = make_hero_env_pairs(
            hero_decks, opp_decks, deck_weights(), N, n_self, rng,
            mirror_prob=args.mirror_prob,
            self_opp_weights=self_opp_weights,
            tech_swap_ctx=tech_swap_ctx,
            opp_tech_swap=args.opp_tech_swap,
            opp_swap_prob=args.opp_swap_prob,
        )
        idx_a = [0] * N
        idx_b = [0] * N
    else:
        pairs, seeds, idx_a, idx_b = make_env_pairs(
            [(d, w) for d, w in zip(decks, deck_weights())], N, rng, args.selfplay_frac)
        opp_idx = [-1] * N
    env = swb_core.BatchEnv(pairs, seeds, threads=args.threads)
    deck_ids = [d["id"] for d in decks]
    opp_ids = [d["id"] for d in opp_decks]
    idx_a_np = np.asarray(idx_a, dtype=np.int64)
    idx_b_np = np.asarray(idx_b, dtype=np.int64)
    opp_idx_np = np.asarray(opp_idx, dtype=np.int64)
    report_curriculum("")

    pin = dev.type == "cuda"
    obs_pin = torch.empty((N, OBS_V3_SIZE), dtype=torch.uint8, pin_memory=pin)
    ora_pin = torch.empty((N, ORACLE_SIZE), dtype=torch.uint8, pin_memory=pin)
    mask_pin = torch.empty((N, ACTION_SIZE), dtype=torch.uint8, pin_memory=pin)
    rew_pin = torch.empty(N, dtype=torch.float32, pin_memory=pin)
    done_pin = torch.empty(N, dtype=torch.uint8, pin_memory=pin)
    dp_pin = torch.empty(N, dtype=torch.uint8, pin_memory=pin)
    act_pin = torch.empty(N, dtype=torch.int64, pin_memory=pin)

    obs_flat, ora_flat = obs_pin.numpy().reshape(-1), ora_pin.numpy().reshape(-1)
    mask_flat, act_flat = mask_pin.numpy().reshape(-1), act_pin.numpy()
    rew_flat, done_flat, dp_flat = rew_pin.numpy(), done_pin.numpy(), dp_pin.numpy()
    env.reset_rl_into(obs_flat, ora_flat, mask_flat, dp_flat, anti_loop=True)

    if args.async_rollout == "cross":
        # cross 的轨迹只存在 Ring 的两个 RolloutBuf 里，外层这套同步版缓冲一律不分配
        r_obs = r_ora = r_mask = r_act = r_logp = r_val = None
        r_rew = r_done = r_dp = r_train = None
        r_turns_tgt = r_turns_ok = None
    else:
        r_obs = torch.empty((T, N, OBS_V3_SIZE), dtype=torch.uint8, device=dev)
        r_ora = torch.empty((T, N, ORACLE_SIZE), dtype=torch.uint8, device=dev)
        r_mask = torch.empty((T, N, ACTION_SIZE), dtype=torch.uint8, device=dev)
        r_act = torch.empty((T, N), dtype=torch.long, device=dev)
        r_logp = torch.empty((T, N), dtype=torch.float32, device=dev)
        r_val = torch.empty((T, N), dtype=torch.float32, device=dev)
        r_rew = torch.empty((T, N), dtype=torch.float32, device=dev)
        r_done = torch.empty((T, N), dtype=torch.float32, device=dev)
        r_dp = torch.empty((T, N), dtype=torch.uint8, device=dev)
        r_train = torch.empty((T, N), dtype=torch.bool, device=dev)
        r_turns_tgt = np.zeros((T, N), dtype=np.float32)
        r_turns_ok = np.zeros((T, N), dtype=np.float32)
    ep_len = np.zeros(N, dtype=np.int32)

    is_self_np = np.zeros(N, dtype=bool)
    is_self_np[:n_self] = True
    lseat_np = np.asarray([i % 2 for i in range(N)], dtype=np.uint8)

    # 活跃训练槽（外部 --splits 的 train_card_ids 或 hero/opp 池全部卡牌）——监控 res_norm 用
    if hero_mode:
        train_cards = {int(c) for d in decks for c in d["card_ids"]}
    else:
        train_cards = {int(x) for x in splits.get("train_card_ids", [])}
    train_slots = [i for i, c in enumerate(learner.card_id_table) if int(c) in train_cards]
    if not train_slots:
        train_slots = [i for i, c in enumerate(learner.card_id_table) if int(c) > 0]
    print(f"[rl-v8] 活跃训练卡槽 {len(train_slots)} 个（res_norm 统计口径）", flush=True)

    target_steps = args.bench_steps if args.bench_steps > 0 else args.total_steps
    total_steps = 0
    next_snap, next_pfsp = args.snap_every, args.pfsp_every
    next_reconfig, next_save = args.reconfig_every, args.save_every
    next_rnad_sync = args.rnad_sync_every if args.rnad_sync_every > 0 else (1 << 62)
    next_monitor = args.monitor_every if args.monitor_every > 0 else (1 << 62)
    t_start = time.perf_counter()
    roll_sec = upd_sec = 0.0
    episodes = 0
    vs_wins = vs_games = 0.0
    recent = deque(maxlen=20)
    recent_wr = deque(maxlen=200)
    n_ast_iters = 0

    if args.async_rollout == "cross":
        cur_obs_g = cur_ora_g = cur_mask_g = cur_dp_g = None
    else:
        cur_obs_g = torch.empty((N, OBS_V3_SIZE), dtype=torch.uint8, device=dev)
        cur_ora_g = torch.empty((N, ORACLE_SIZE), dtype=torch.uint8, device=dev)
        cur_mask_g = torch.empty((N, ACTION_SIZE), dtype=torch.uint8, device=dev)
        cur_dp_g = torch.empty(N, dtype=torch.uint8, device=dev)
        cur_obs_g.copy_(obs_pin, non_blocking=True)
        cur_ora_g.copy_(ora_pin, non_blocking=True)
        cur_mask_g.copy_(mask_pin, non_blocking=True)
        cur_dp_g.copy_(dp_pin, non_blocking=True)

    # ---------------------------------------------------------------- 异步 rollout 装置
    wait_roll_sec = 0.0
    roll_ex = None
    if args.async_rollout in ("half", "cross"):
        from concurrent.futures import ThreadPoolExecutor
        roll_ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="roll")
    if args.async_rollout == "half" and N % 2 != 0:
        raise RuntimeError(f"--async-rollout half 要求 --envs 为偶数（当前 {N}）")

    if args.async_rollout == "cross":
        actor_net = _load_state_any(dict(V8_ARCH), _cpu_state(learner), list(learner.card_id_table), dev)
        for _p in actor_net.parameters():
            _p.requires_grad_(False)
        actor_net.eval()
        actor_net.res_drop_p = 0.0
        xbufs = [RolloutBuf(T, N, dev), RolloutBuf(T, N, dev)]
        roll_stream = torch.cuda.Stream()
        upd_event = torch.cuda.Event()
        xcur, x_fut, x_event = 0, None, None

        def _sync_actor():
            with torch.no_grad():
                for pa, pl in zip(actor_net.parameters(), learner.parameters()):
                    pa.data.copy_(pl.data)

        def _merge_cross_stats(loc):
            nonlocal episodes, vs_wins, vs_games
            if not loc:
                return
            episodes += loc["episodes"]
            for k, v in loc["deck"].items():
                deck_stats[k]["wins"] += v[0]
                deck_stats[k]["games"] += v[1]
            for k, v in loc["opp"].items():
                opp_stats[k]["wins"] += v[0]
                opp_stats[k]["games"] += v[1]
            for s_i in (0, 1):
                hero_seat_stats[s_i]["wins"] += loc["hseat"][s_i][0]
                hero_seat_stats[s_i]["games"] += loc["hseat"][s_i][1]
            pool[active_snap_idx]["wins"] += loc["snap_w"]
            pool[active_snap_idx]["games"] += loc["snap_g"]
            vs_wins += loc["snap_w"]
            vs_games += loc["snap_g"]
            for x in loc["wr"]:
                recent_wr.append(x)

        def _cross_collect(buf, net, opp, self_np, ast_only, ev_done, ev_wait, idx_a_s, idx_b_s, opp_idx_s):
            """在 roll_stream 上采满一个 buf：只写该 buf 自己的张量，共享统计走局部字典。"""
            nonlocal ep_len      # 双缓冲共用外层唯一一份对局长度计数（跨迭代接续的对局不分家）
            loc = {"episodes": 0, "deck": {}, "opp": {}, "hseat": [[0.0, 0.0], [0.0, 0.0]],
                   "snap_w": 0.0, "snap_g": 0.0, "wr": []}
            with torch.cuda.stream(roll_stream):
                if ev_wait is not None:
                    roll_stream.wait_event(ev_wait)
                buf.turns_tgt.fill(0.0)
                buf.turns_ok.fill(0.0)
                buf.cur_obs.copy_(obs_pin, non_blocking=True)
                buf.cur_ora.copy_(ora_pin, non_blocking=True)
                buf.cur_mask.copy_(mask_pin, non_blocking=True)
                buf.cur_dp.copy_(dp_pin, non_blocking=True)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    for t in range(T):
                        is_l_np = self_np | (dp_flat == lseat_np)
                        is_l = torch.from_numpy(is_l_np).to(dev, non_blocking=True)
                        logits_l, _, v_ora_l = net(buf.cur_obs, buf.cur_ora)
                        act_t, logp_t = sample_legal_actions(logits_l, buf.cur_mask)
                        om_np = ~is_l_np
                        if om_np.any():
                            sel_idx = torch.from_numpy(np.flatnonzero(om_np).astype(np.int64)).to(dev, non_blocking=True)
                            logits_o, _, _ = opp.forward_actor(buf.cur_obs.index_select(0, sel_idx))
                            act_o, _ = sample_legal_actions(logits_o, buf.cur_mask.index_select(0, sel_idx))
                            act_t = act_t.index_copy(0, sel_idx, act_o)

                        buf.r_obs[t].copy_(buf.cur_obs)
                        buf.r_ora[t].copy_(buf.cur_ora)
                        buf.r_mask[t].copy_(buf.cur_mask)
                        buf.r_act[t].copy_(act_t)
                        buf.r_logp[t].copy_(logp_t)
                        buf.r_val[t].copy_(v_ora_l)
                        buf.r_dp[t].copy_(buf.cur_dp)
                        buf.r_train[t].copy_(is_l)

                        act_pin.copy_(act_t)
                        ep_len += 1
                        prev_dp = dp_flat.copy()
                        prev_first = obs_flat[3::OBS_V3_SIZE].copy()
                        env.step_rl_into(act_flat, obs_flat, ora_flat, mask_flat, rew_flat, done_flat,
                                         dp_flat, anti_loop=True)
                        buf.r_rew[t].copy_(rew_pin)
                        buf.r_done[t].copy_(done_pin)

                        done_idx = np.nonzero(done_flat)[0]
                        if done_idx.size > 0:
                            loc["episodes"] += int(done_idx.size)
                            for e in done_idx:
                                lseat = lseat_np[e]
                                s = rew_flat[e] if prev_dp[e] == lseat else -rew_flat[e]
                                sc = 1.0 if s > 0 else (0.5 if s == 0 else 0.0)
                                my_deck = deck_ids[idx_a_s[e] if lseat == 0 else idx_b_s[e]]
                                if e >= n_self and not ast_only:
                                    if hero_mode:
                                        oi = int(opp_idx_s[e])
                                        if oi >= 0:
                                            od_id = opp_ids[oi]
                                            if od_id in loc["opp"]:
                                                loc["opp"][od_id][0] += sc
                                                loc["opp"][od_id][1] += 1.0
                                            else:
                                                loc["opp"][od_id] = [sc, 1.0]
                                        loc["hseat"][0 if ((int(prev_first[e]) == 1) if (prev_dp[e] == lseat) else (int(prev_first[e]) == 0)) else 1][0] += sc
                                        loc["hseat"][0 if ((int(prev_first[e]) == 1) if (prev_dp[e] == lseat) else (int(prev_first[e]) == 0)) else 1][1] += 1.0
                                    else:
                                        if my_deck in loc["deck"]:
                                            loc["deck"][my_deck][0] += sc
                                            loc["deck"][my_deck][1] += 1.0
                                        else:
                                            loc["deck"][my_deck] = [sc, 1.0]
                                    loc["snap_w"] += sc
                                    loc["snap_g"] += 1.0
                                    loc["wr"].append(sc)
                            L = ep_len[done_idx]
                            start = np.maximum(0, t - L + 1)
                            offs = np.arange(min(int(L.max()), t + 1))
                            tt_idx = np.broadcast_to((t - offs)[None, :], (done_idx.size, offs.size))
                            valid = tt_idx >= start[:, None]
                            ee = np.broadcast_to(done_idx[:, None], tt_idx.shape)
                            buf.turns_tgt[tt_idx[valid], ee[valid]] = np.minimum(150, (t - tt_idx)[valid]) / TURNS_NORM
                            buf.turns_ok[tt_idx[valid], ee[valid]] = 1.0
                            ep_len[done_idx] = 0

                        buf.cur_obs.copy_(obs_pin, non_blocking=True)
                        buf.cur_ora.copy_(ora_pin, non_blocking=True)
                        buf.cur_mask.copy_(mask_pin, non_blocking=True)
                        buf.cur_dp.copy_(dp_pin, non_blocking=True)
                ev_done.record()
            for _n in (net, opp):
                if _n is not None and hasattr(_n, "clear_card_emb_table"):
                    _n.clear_card_emb_table()
            buf.loc = loc          # 供主线程在屏障处合并（返回值只用于首轮同步采集）
            return loc

        def _launch_cross(next_it):
            """在屏障处准备并启动下一轮后台采集（1 迭代策略滞后）。"""
            nonlocal xcur, x_fut, x_event
            nx = 1 - xcur
            nbuf = xbufs[nx]
            n_ast = args.ast_only_every > 0 and next_it % args.ast_only_every == 0
            n_self_np = np.ones(N, dtype=bool) if n_ast else is_self_np
            if n_ast or args.res_drop > 0.0:
                cap_m = int(getattr(learner, "card_cap", CARD_CAP))
                nmask = torch.zeros(cap_m, device=dev) if n_ast \
                    else (torch.rand(cap_m, device=dev) >= args.res_drop).float()
                nmask[0] = 0.0
            else:
                nmask = None
            nbuf.mask, nbuf.ast_only, nbuf.self_np = nmask, n_ast, n_self_np
            actor_net.active_res_mask = nmask
            actor_net.res_drop_p = 0.0
            _sync_actor()
            # 权重与 mask 都已定稿：整表缓存必须在启动采集前重建（否则每步 rollout 空算 static_proj）
            for _n in (actor_net, opp_net):
                if _n is not None and hasattr(_n, "cache_card_emb_table"):
                    _n.clear_card_emb_table()
                    _n.cache_card_emb_table()
            upd_event.record()
            x_event = torch.cuda.Event()
            x_fut = roll_ex.submit(_cross_collect, nbuf, actor_net, opp_net, n_self_np, n_ast,
                                   x_event, upd_event, idx_a_np, idx_b_np, opp_idx_np)
            xcur = nx

        # 首轮同步采满 buf[0]：口径与 off 完全一致，只是写进另一套缓冲
        _ast1 = args.ast_only_every > 0 and 1 % args.ast_only_every == 0
        if _ast1 or args.res_drop > 0.0:
            _cap1 = int(getattr(learner, "card_cap", CARD_CAP))
            _mask1 = torch.zeros(_cap1, device=dev) if _ast1 \
                else (torch.rand(_cap1, device=dev) >= args.res_drop).float()
            _mask1[0] = 0.0
        else:
            _mask1 = None
        xbufs[0].mask = _mask1
        xbufs[0].ast_only = _ast1
        xbufs[0].self_np = np.ones(N, dtype=bool) if _ast1 else is_self_np
        actor_net.active_res_mask = _mask1
        _sync_actor()
        if hasattr(actor_net, "cache_card_emb_table"):
            actor_net.cache_card_emb_table()
        if opp_net is not None and hasattr(opp_net, "cache_card_emb_table"):
            opp_net.cache_card_emb_table()
        _ev0 = torch.cuda.Event()
        _t_fill = time.perf_counter()
        xbufs[0].loc = _cross_collect(xbufs[0], actor_net, opp_net, xbufs[0].self_np, _ast1,
                                     _ev0, None, idx_a_np, idx_b_np, opp_idx_np)
        torch.cuda.current_stream().wait_event(_ev0)
        roll_sec += time.perf_counter() - _t_fill   # 首轮同步采集单列进 rollout，不混进 wait_roll
        print(f"[async] cross 双缓冲就绪（首轮同步采满 buf0，{T} 步，{time.perf_counter()-_t_fill:.1f}s）", flush=True)

    def _tail_bookkeeping():
        nonlocal next_snap, next_pfsp, next_save, next_reconfig, active_snap_idx, opp_net, pool, idx_a_np, idx_b_np, opp_idx_np
        if total_steps >= next_snap and args.bench_steps == 0 and not frozen_mode:
            sname = f"snap_{total_steps // 1000}k"
            sd = _cpu_state(learner)
            pool.append({"name": sname, "state": sd, "arch": dict(V8_ARCH),
                         "table": list(learner.card_id_table), "wins": 1.0, "games": 2.0, "sticky": False})
            if len(pool) > 16:
                cur_obj = pool[active_snap_idx]
                pinned = [p for i, p in enumerate(pool) if i == 0 or p.get("sticky")]
                others = [p for i, p in enumerate(pool) if i > 0 and not p.get("sticky")]
                keep_n = max(0, 16 - len(pinned))
                pool = pinned + (others[-keep_n:] if keep_n > 0 else [])
                active_snap_idx = next((i for i, p in enumerate(pool) if p is cur_obj), len(pool) - 1)
            torch.save({"model": sd, "arch": V8_ARCH, "card_id_table": learner.card_id_table,
                        "step": total_steps}, os.path.join(snaps_dir, f"{sname}.pt"))
            next_snap += args.snap_every

        if total_steps >= next_pfsp and len(pool) > 1 and args.bench_steps == 0 and not frozen_mode:
            active_snap_idx = min(active_snap_idx, len(pool) - 1)
            sticky_idxs = [i for i, p in enumerate(pool) if p.get("sticky")]
            other_idxs = [i for i, p in enumerate(pool) if not p.get("sticky")]
            if sticky_idxs and args.sticky_frac > 0 and (not other_idxs or rng.random() < args.sticky_frac):
                cand_idxs = sticky_idxs
            else:
                cand_idxs = other_idxs if other_idxs else sticky_idxs
            weights = []
            for idx_p in cand_idxs:
                p = pool[idx_p]
                wr = p["wins"] / max(p["games"], 1.0)
                weights.append(max(0.05, (1.0 - wr) * wr + 0.15))
            active_snap_idx = rng.choices(cand_idxs, weights=weights, k=1)[0]
            opp_net = _load_state_any(pool[active_snap_idx]["arch"], pool[active_snap_idx]["state"],
                                      pool[active_snap_idx]["table"], dev)
            next_pfsp += args.pfsp_every

        if total_steps >= next_save and args.bench_steps == 0:
            torch.save({"model": learner.state_dict(), "arch": V8_ARCH,
                        "card_id_table": learner.card_id_table, "step": total_steps},
                       os.path.join(args.out_dir, f"v8_rl_{total_steps // 1_000_000}m.pt"))
            next_save += args.save_every

        if total_steps >= next_reconfig and args.bench_steps == 0 and total_steps < target_steps:
            if args.cur_cap_games > 0:
                for st_map in (opp_stats, deck_stats):
                    for st in st_map.values():
                        if st["games"] > args.cur_cap_games:
                            sc_cap = args.cur_cap_games / st["games"]
                            st["wins"] *= sc_cap
                            st["games"] *= sc_cap
            if hero_mode:
                new_pairs, new_seeds, new_opp = make_hero_env_pairs(
                    hero_decks, opp_decks, deck_weights(), N, n_self, rng,
                    mirror_prob=args.mirror_prob,
                    self_opp_weights=self_opp_weights,
                    tech_swap_ctx=tech_swap_ctx,
                    opp_tech_swap=args.opp_tech_swap,
                    opp_swap_prob=args.opp_swap_prob,
                )
                new_a = [0] * N
                new_b = [0] * N
            else:
                new_pairs, new_seeds, new_a, new_b = make_env_pairs(
                    [(d, w) for d, w in zip(decks, deck_weights())], N, rng, args.selfplay_frac)
                new_opp = [-1] * N
            env.reconfigure_slots(list(range(N)), new_pairs, new_seeds)
            env.reset_rl_into(obs_flat, ora_flat, mask_flat, dp_flat, anti_loop=True)
            idx_a_np = np.asarray(new_a, dtype=np.int64)
            idx_b_np = np.asarray(new_b, dtype=np.int64)
            opp_idx_np = np.asarray(new_opp, dtype=np.int64)
            ep_len[:] = 0
            if args.async_rollout != "cross":
                # cross：外层这套「当前帧」缓冲不存在，下一轮采集会在自己的 buf 里重拷
                cur_obs_g.copy_(obs_pin, non_blocking=True)
                cur_ora_g.copy_(ora_pin, non_blocking=True)
                cur_mask_g.copy_(mask_pin, non_blocking=True)
                cur_dp_g.copy_(dp_pin, non_blocking=True)
            next_reconfig += args.reconfig_every
            report_curriculum("")

    it = 0
    while total_steps < target_steps:
        if args.max_sec > 0 and total_steps > 0 and (time.perf_counter() - t_start) >= args.max_sec:
            print(f"[rl-v8] reached --max-sec at {total_steps:,}", flush=True)
            break
        it += 1
        ast_only_iter = args.ast_only_every > 0 and it % args.ast_only_every == 0
        if ast_only_iter:
            n_ast_iters += 1
            print(f"[ast-only] it={it} 残差全零 + 100% 对称自博弈", flush=True)
        frac = min(1.0, total_steps / max(1, target_steps))
        lr_now = args.lr_start + (args.lr_end - args.lr_start) * frac
        ent_now = args.ent_start + (args.ent_end - args.ent_start) * frac
        kl_now = args.kl_anchor_start + (args.kl_anchor_end - args.kl_anchor_start) * frac
        for pg in opt.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))

        # ---- 1. Rollout（eval；迭代内冻结残差掩码，rollout 与 update 共用）----
        t_r0 = time.perf_counter()
        learner.eval()
        learner.res_drop_p = 0.0
        if args.async_rollout == "cross":
            # 上一迭代末尾启动的后台采集：join → 跨流同步 → 合并统计（安全屏障）
            if it > 1:
                t_w0 = time.perf_counter()
                x_fut.result()
                wait_roll_sec += time.perf_counter() - t_w0
                x_fut = None
                torch.cuda.current_stream().wait_event(x_event)
                t_r0 = time.perf_counter()   # 等待时间已单列进 wait_roll_sec，roll_sec 只记非等待开销
            # it=1 时该 buf 的 loc 由循环前那次同步采集写入；此后由后台线程写入
            _merge_cross_stats(xbufs[xcur].loc)
            # 本迭代的快照/PFSP/存档/reconfig 必须在启动下一轮采集之前完成
            _tail_bookkeeping()
            cbuf = xbufs[xcur]
            r_obs, r_ora, r_mask = cbuf.r_obs, cbuf.r_ora, cbuf.r_mask
            r_act, r_logp, r_val = cbuf.r_act, cbuf.r_logp, cbuf.r_val
            r_rew, r_done, r_dp, r_train = cbuf.r_rew, cbuf.r_done, cbuf.r_dp, cbuf.r_train
            r_turns_tgt, r_turns_ok = cbuf.turns_tgt, cbuf.turns_ok
            cur_obs_g, cur_ora_g = cbuf.cur_obs, cbuf.cur_ora
            cur_mask_g, cur_dp_g = cbuf.cur_mask, cbuf.cur_dp
            iter_mask = cbuf.mask
            iter_self_np = cbuf.self_np
            if iter_mask is not None:
                learner.active_res_mask = iter_mask
                if teacher is not None:
                    teacher.active_res_mask = iter_mask
            if opp_net is not None:
                opp_net.active_res_mask = None
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, _, next_v = learner(cur_obs_g, cur_ora_g)
            # Update 与下一轮采集并行：此刻共享状态已全部落定
            if total_steps + T * N < target_steps:
                _launch_cross(it + 1)
        else:
            r_turns_tgt.fill(0.0)
            r_turns_ok.fill(0.0)
            learner.eval()
            learner.res_drop_p = 0.0
            iter_mask = None
            if args.res_drop > 0.0 or ast_only_iter:
                cap = int(getattr(learner, "card_cap", CARD_CAP))
                if ast_only_iter:
                    # 整轮 AST-Only：残差全零，语义完全由 static_lin/static_mlp 承担
                    iter_mask = torch.zeros(cap, device=dev)
                else:
                    iter_mask = (torch.rand(cap, device=dev) >= args.res_drop).float()
                iter_mask[0] = 0.0
                learner.active_res_mask = iter_mask
                if teacher is not None:
                    teacher.active_res_mask = iter_mask
            if opp_net is not None:
                opp_net.active_res_mask = None
            # AST-Only 轮次 100% 对称自博弈：两侧都是 learner，严格 50/50 零和
            iter_self_np = np.ones(N, dtype=bool) if ast_only_iter else is_self_np
            # 本迭代权重不变：把卡牌整表缓存成只读表，避免 64 步 rollout 每步重算 static_proj
            # （teacher 只在 update 段的 R-NaD 正则里用，缓存挪到那一段，避免白建白清）
            for _n in (learner, opp_net):
                if _n is not None and hasattr(_n, "cache_card_emb_table"):
                    _n.cache_card_emb_table()
            if args.async_rollout == "half":
                H = N // 2

                def _half_predict(lo, hi, t_idx):
                    o_ = cur_obs_g[lo:hi]
                    r_o = cur_ora_g[lo:hi]
                    m_ = cur_mask_g[lo:hi]
                    is_l_np_h = iter_self_np[lo:hi] | (dp_flat[lo:hi] == lseat_np[lo:hi])
                    is_l_h = torch.from_numpy(is_l_np_h).to(dev, non_blocking=True)
                    logits_l, _, v_ora_l = learner(o_, r_o)
                    act_t, logp_t = sample_legal_actions(logits_l, m_)
                    om_np_h = ~is_l_np_h
                    if om_np_h.any():
                        idx_h = torch.from_numpy(np.flatnonzero(om_np_h).astype(np.int64)).to(dev, non_blocking=True)
                        logits_o, _, _ = opp_net.forward_actor(o_.index_select(0, idx_h))
                        act_o, _ = sample_legal_actions(logits_o, m_.index_select(0, idx_h))
                        act_t = act_t.index_copy(0, idx_h, act_o)
                    r_obs[t_idx, lo:hi].copy_(o_)
                    r_ora[t_idx, lo:hi].copy_(r_o)
                    r_mask[t_idx, lo:hi].copy_(m_)
                    r_act[t_idx, lo:hi].copy_(act_t)
                    r_logp[t_idx, lo:hi].copy_(logp_t)
                    r_val[t_idx, lo:hi].copy_(v_ora_l)
                    r_dp[t_idx, lo:hi].copy_(cur_dp_g[lo:hi])
                    r_train[t_idx, lo:hi].copy_(is_l_h)
                    return act_t

                def _half_step(lo, hi, act_t, t_idx):
                    nonlocal episodes, vs_wins, vs_games
                    act_pin[lo:hi].copy_(act_t)
                    ep_len[lo:hi] += 1
                    prev_dp_h = dp_flat[lo:hi].copy()
                    prev_first_h = obs_flat[lo * OBS_V3_SIZE + 3:hi * OBS_V3_SIZE:OBS_V3_SIZE].copy()
                    env.step_rl_into(act_flat[lo:hi],
                                     obs_flat[lo * OBS_V3_SIZE:hi * OBS_V3_SIZE],
                                     ora_flat[lo * ORACLE_SIZE:hi * ORACLE_SIZE],
                                     mask_flat[lo * ACTION_SIZE:hi * ACTION_SIZE],
                                     rew_flat[lo:hi], done_flat[lo:hi], dp_flat[lo:hi],
                                     start=lo, end=hi, anti_loop=True)
                    r_rew[t_idx, lo:hi].copy_(rew_pin[lo:hi])
                    r_done[t_idx, lo:hi].copy_(done_pin[lo:hi])
                    done_idx_h = np.nonzero(done_flat[lo:hi])[0]
                    if done_idx_h.size > 0:
                        gdone = done_idx_h + lo
                        episodes += int(gdone.size)
                        for e in gdone:
                            lseat = lseat_np[e]
                            s = rew_flat[e] if prev_dp_h[e - lo] == lseat else -rew_flat[e]
                            sc = 1.0 if s > 0 else (0.5 if s == 0 else 0.0)
                            my_deck = deck_ids[idx_a_np[e] if lseat == 0 else idx_b_np[e]]
                            if e >= n_self and not ast_only_iter:
                                if hero_mode:
                                    oi = int(opp_idx_np[e])
                                    if oi >= 0:
                                        od_id = opp_ids[oi]
                                        opp_stats[od_id]['wins'] += sc
                                        opp_stats[od_id]['games'] += 1.0
                                    hero_is_first = (int(prev_first_h[e - lo]) == 1) if (prev_dp_h[e - lo] == lseat) else (int(prev_first_h[e - lo]) == 0)
                                    hero_seat_stats[0 if hero_is_first else 1]['wins'] += sc
                                    hero_seat_stats[0 if hero_is_first else 1]['games'] += 1.0
                                else:
                                    deck_stats[my_deck]['wins'] += sc
                                    deck_stats[my_deck]['games'] += 1.0
                                pool[active_snap_idx]['wins'] += sc
                                pool[active_snap_idx]['games'] += 1.0
                                vs_wins += sc
                                vs_games += 1.0
                                recent_wr.append(sc)
                        L = ep_len[gdone]
                        start_t = np.maximum(0, t_idx - L + 1)
                        offs = np.arange(min(int(L.max()), t_idx + 1))
                        tt_idx = np.broadcast_to((t_idx - offs)[None, :], (gdone.size, offs.size))
                        valid = tt_idx >= start_t[:, None]
                        ee = np.broadcast_to(gdone[:, None], tt_idx.shape)
                        r_turns_tgt[tt_idx[valid], ee[valid]] = np.minimum(150, (t_idx - tt_idx)[valid]) / TURNS_NORM
                        r_turns_ok[tt_idx[valid], ee[valid]] = 1.0
                        ep_len[gdone] = 0
                    cur_obs_g[lo:hi].copy_(obs_pin[lo:hi], non_blocking=True)
                    cur_ora_g[lo:hi].copy_(ora_pin[lo:hi], non_blocking=True)
                    cur_mask_g[lo:hi].copy_(mask_pin[lo:hi], non_blocking=True)
                    cur_dp_g[lo:hi].copy_(dp_pin[lo:hi], non_blocking=True)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    act0 = _half_predict(0, H, 0)
                    for t in range(T):
                        fut = roll_ex.submit(_half_step, 0, H, act0, t)
                        act1 = _half_predict(H, N, t)        # 与半批 0 的落子重叠
                        fut.result()
                        fut = roll_ex.submit(_half_step, H, N, act1, t)
                        if t + 1 < T:
                            act0 = _half_predict(0, H, t + 1)   # 与半批 1 的落子重叠
                        fut.result()
                    _, _, next_v = learner(cur_obs_g, cur_ora_g)
            else:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    for t in range(T):
                        is_l_np = iter_self_np | (dp_flat == lseat_np)
                        is_l = torch.from_numpy(is_l_np).to(dev, non_blocking=True)
                        logits_l, _, v_ora_l = learner(cur_obs_g, cur_ora_g)
                        act_t, logp_t = sample_legal_actions(logits_l, cur_mask_g)
                        om_np = ~is_l_np
                        if om_np.any():
                            idx = torch.from_numpy(np.flatnonzero(om_np).astype(np.int64)).to(dev, non_blocking=True)
                            logits_o, _, _ = opp_net.forward_actor(cur_obs_g.index_select(0, idx))
                            act_o, _ = sample_legal_actions(logits_o, cur_mask_g.index_select(0, idx))
                            act_t = act_t.index_copy(0, idx, act_o)

                        r_obs[t].copy_(cur_obs_g)
                        r_ora[t].copy_(cur_ora_g)
                        r_mask[t].copy_(cur_mask_g)
                        r_act[t].copy_(act_t)
                        r_logp[t].copy_(logp_t)
                        r_val[t].copy_(v_ora_l)
                        r_dp[t].copy_(cur_dp_g)
                        r_train[t].copy_(is_l)

                        act_pin.copy_(act_t)
                        ep_len += 1
                        prev_dp = dp_flat.copy()
                        prev_first = obs_flat[3::OBS_V3_SIZE].copy()
                        env.step_rl_into(act_flat, obs_flat, ora_flat, mask_flat, rew_flat, done_flat, dp_flat,
                                         anti_loop=True)
                        r_rew[t].copy_(rew_pin)
                        r_done[t].copy_(done_pin)

                        done_idx = np.nonzero(done_flat)[0]
                        if done_idx.size > 0:
                            episodes += int(done_idx.size)
                            for e in done_idx:
                                lseat = lseat_np[e]
                                s = rew_flat[e] if prev_dp[e] == lseat else -rew_flat[e]
                                sc = 1.0 if s > 0 else (0.5 if s == 0 else 0.0)
                                my_deck = deck_ids[idx_a_np[e] if lseat == 0 else idx_b_np[e]]
                                if e >= n_self and not ast_only_iter:
                                    # 仅非镜像局进课程统计（避免 25% 镜像把胜率稀释回 50%）
                                    if hero_mode:
                                        oi = int(opp_idx_np[e])
                                        if oi >= 0:
                                            od_id = opp_ids[oi]
                                            opp_stats[od_id]["wins"] += sc
                                            opp_stats[od_id]["games"] += 1.0
                                        hero_is_first = (int(prev_first[e]) == 1) if (prev_dp[e] == lseat) else (int(prev_first[e]) == 0)
                                        hero_seat_stats[0 if hero_is_first else 1]["wins"] += sc
                                        hero_seat_stats[0 if hero_is_first else 1]["games"] += 1.0
                                    else:
                                        deck_stats[my_deck]["wins"] += sc
                                        deck_stats[my_deck]["games"] += 1.0
                                    pool[active_snap_idx]["wins"] += sc
                                    pool[active_snap_idx]["games"] += 1.0
                                    vs_wins += sc
                                    vs_games += 1.0
                                    recent_wr.append(sc)
                            L = ep_len[done_idx]
                            start = np.maximum(0, t - L + 1)
                            offs = np.arange(min(int(L.max()), t + 1))
                            tt_idx = np.broadcast_to((t - offs)[None, :], (done_idx.size, offs.size))
                            valid = tt_idx >= start[:, None]
                            ee = np.broadcast_to(done_idx[:, None], tt_idx.shape)
                            r_turns_tgt[tt_idx[valid], ee[valid]] = np.minimum(150, (t - tt_idx)[valid]) / TURNS_NORM
                            r_turns_ok[tt_idx[valid], ee[valid]] = 1.0
                            ep_len[done_idx] = 0

                        cur_obs_g.copy_(obs_pin, non_blocking=True)
                        cur_ora_g.copy_(ora_pin, non_blocking=True)
                        cur_mask_g.copy_(mask_pin, non_blocking=True)
                        cur_dp_g.copy_(dp_pin, non_blocking=True)
                    _, _, next_v = learner(cur_obs_g, cur_ora_g)

        # ---- 计时边界：rollout 到此结束；预处理 / GAE / 更新都算 update ----
        roll_sec += time.perf_counter() - t_r0
        for _n in (learner, opp_net):
            if _n is not None and hasattr(_n, "clear_card_emb_table"):
                if args.async_rollout == "cross" and _n is opp_net:
                    continue      # cross：opp_net 的缓存由后台采集线程自己在收尾时清
                _n.clear_card_emb_table()
        # ---- 2. 扁平化（不再全量预解码，改在 minibatch 内现解，省显存与带宽）----
        t_u0 = time.perf_counter()
        learner.train()
        learner.res_drop_p = 0.0  # 掩码口径：始终用迭代内冻结 mask，不用随机 token dropout
        sel = r_train.reshape(-1)
        b_obs = r_obs.reshape(-1, OBS_V3_SIZE)[sel]
        b_ora = r_ora.reshape(-1, ORACLE_SIZE)[sel]
        b_mask = r_mask.reshape(-1, ACTION_SIZE)[sel]
        b_act = r_act.reshape(-1)[sel]
        b_old_logp = r_logp.reshape(-1)[sel]
        b_vora = r_val.reshape(-1)[sel]

        rnad_kl_val = 0.0
        r_rew_gae = r_rew
        if args.rnad_eta > 0.0 and teacher is not None and b_obs.shape[0] > 0:
            if hasattr(teacher, "cache_card_emb_table"):
                teacher.cache_card_emb_table()     # 只包住 R-NaD 段：这段权重不变
            with torch.no_grad():
                reg_parts = []
                for s0 in range(0, b_obs.shape[0], 8192):
                    d_c = decode_obs_v8(b_obs[s0:s0 + 8192])
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        tl, _, _ = teacher.forward_actor_decoded(d_c)
                    lp, _ = masked_policy_stats(tl, b_mask[s0:s0 + 8192])
                    reg_parts.append(lp.gather(1, b_act[s0:s0 + 8192].unsqueeze(-1)).squeeze(-1))
                reg_logp = torch.cat(reg_parts, dim=0).float()
                kl_step = (b_old_logp.float() - reg_logp).clamp(-5.0, 5.0)
                rnad_kl_val = float(kl_step.mean())
                reg_full = torch.zeros(r_rew.numel(), device=dev, dtype=r_rew.dtype)
                reg_full[sel] = kl_step.to(r_rew.dtype)
                r_rew_gae = r_rew - args.rnad_eta * reg_full.reshape(r_rew.shape)
            if hasattr(teacher, "clear_card_emb_table"):
                teacher.clear_card_emb_table()

        adv, _, ret_raw = compute_zero_sum_gae(
            r_rew_gae, r_done, r_dp, r_val, cur_dp_g, next_v, args.gamma, args.gae_lambda,
            turn_gae=bool(args.turn_gae), g_same=args.g_same, l_same=args.l_same,
            g_switch=args.g_switch, l_switch=args.l_switch,
            rews_val=(r_rew if args.value_ret == "raw" else r_rew_gae))
        if os.environ.get("V7_DEBUG_RET") == "1" and it < 3:
            with torch.no_grad():
                rr = ret_raw.reshape(-1)[sel]
                aa = adv.reshape(-1)[sel]
                print(f"[dbg-ret] it={it} turn_gae={args.turn_gae} g_sw={args.g_switch} "
                      f"ret mean={rr.mean():.3f} std={rr.std():.3f} min={rr.min():.2f} max={rr.max():.2f} "
                      f"|ret|>1.5: {(rr.abs() > 1.5).float().mean()*100:.1f}% "
                      f"adv std={aa.std():.3f} v_ora std={b_vora.std():.3f}", flush=True)

        # ---- 3. PPO 更新 ----
        b_adv = adv.reshape(-1)[sel]
        b_ret = ret_raw.reshape(-1)[sel]
        b_turn = r_obs[:, :, 0].reshape(-1)[sel].long()
        b_w = turn_weight(b_turn, w_low, w_mid, w_high)
        b_w = b_w / b_w.mean().clamp(min=1e-6)
        b_threat = threat_from_bytes_v8(b_ora)
        b_ttgt = torch.from_numpy(r_turns_tgt.reshape(-1)).to(dev)[sel]
        b_tok = torch.from_numpy(r_turns_ok.reshape(-1)).to(dev)[sel]
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

        M = b_obs.shape[0]
        stats = {k: torch.zeros((), device=dev) for k in ("pg", "vo", "vp", "ent", "kl", "threat", "turns")}

        nb = 0
        stop = (M - M % args.batch_size) if args.drop_tail else M
        for _ in range(args.epochs):
            perm = torch.randperm(M, device=dev)
            for s in range(0, stop, args.batch_size):
                mb = perm[s: s + args.batch_size]
                if mb.numel() < 16:
                    continue
                d_mb = decode_obs_v8(b_obs[mb])
                od_mb = decode_oracle_v8(b_ora[mb])
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits, v_pub, v_ora, aux, _ = fwd_train(d_mb, od_mb)
                logp_all, ent = masked_policy_stats(logits, b_mask[mb])
                new_logp = logp_all.gather(1, b_act[mb].unsqueeze(-1)).squeeze(-1)
                log_ratio = new_logp - b_old_logp[mb]
                ratio = log_ratio.exp()
                w = b_w[mb]

                pg1 = ratio * b_adv[mb]
                pg2 = torch.clamp(ratio, 1.0 - args.clip_range, 1.0 + args.clip_range) * b_adv[mb]
                pg_loss = -((torch.min(pg1, pg2) * w).sum() / w.sum())

                ret_mb = b_ret[mb]
                v_ora_t = b_vora[mb].detach().clamp(-1.0, 1.0)
                v_pub_tgt = 0.5 * ret_mb + 0.5 * v_ora_t
                vo_elem = (v_ora.float() - ret_mb) ** 2
                vp_elem = (v_pub.float() - v_pub_tgt) ** 2
                vo_loss = (vo_elem * w).sum() / w.sum()
                vp_loss = (vp_elem * w).sum() / w.sum()

                threat_loss = F.smooth_l1_loss(aux["threat"].float(), b_threat[mb])
                tok = b_tok[mb]
                turns_loss = ((F.smooth_l1_loss(aux["turns"].float(), b_ttgt[mb], reduction="none"))
                              * tok).sum() / tok.sum().clamp(min=1.0)
                ent_loss = -ent_now * ent.mean()

                loss = (pg_loss + args.w_oracle * vo_loss + args.w_pub * vp_loss + ent_loss
                        + args.w_threat * threat_loss + args.w_turns * turns_loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(learner.parameters(), 1.0)
                opt.step()

                with torch.no_grad():
                    stats["pg"] += pg_loss.detach()
                    stats["vo"] += vo_loss.detach()
                    stats["vp"] += vp_loss.detach()
                    stats["ent"] += ent.mean().detach()
                    stats["kl"] += ((ratio - 1.0) - log_ratio).mean().detach()
                    stats["threat"] += threat_loss.detach()
                    stats["turns"] += turns_loss.detach()
                    nb += 1

        upd_sec += time.perf_counter() - t_u0
        # ---- 2.5 清除迭代冻结掩码（严禁泄漏到评估 / 锚刷新 / 快照 / 存档）----
        if iter_mask is not None:
            learner.active_res_mask = None
            if teacher is not None:
                teacher.active_res_mask = None
        total_steps += T * N
        rec = {k: float(v) / max(nb, 1) for k, v in stats.items()}
        rec["step"] = total_steps
        rec["rnad"] = rnad_kl_val
        recent.append(rec)

        # ---- R-NaD 锚刷新（只换锚，不触发留出集评估）----
        if args.rnad_sync_every > 0 and total_steps >= next_rnad_sync:
            if teacher is not None:
                teacher.load_state_dict(learner.state_dict())
                teacher.res_drop_p = 0.0
                teacher.eval()
                for p in teacher.parameters():
                    p.requires_grad_(False)
                print(f"[rnad-sync] reg anchor refreshed at {total_steps:,}", flush=True)
            next_rnad_sync += args.rnad_sync_every

        # ---- 留出集监控 / 熔断（独立节奏，默认每 2M）----
        if args.monitor_every > 0 and total_steps >= next_monitor and held is not None:
            next_monitor += args.monitor_every
            h_full, h_clean, h_std = monitor_heldout(learner, held[0], held[1], held[2], dev, use_bf16)
            msg = (f"[heldout] step={total_steps:,} 新留出 全量MSE={h_full:.4f} "
                   f"非OOD={h_clean:.4f} pred_std={h_std:.4f}")
            if held_old is not None:
                o_mse, _, _ = monitor_heldout(learner, held_old[0], held_old[1],
                                              np.zeros(len(held_old[1]), dtype=bool), dev, use_bf16)
                msg += f" | 旧留出MSE={o_mse:.4f}"
            if ref_v7 is not None:
                ag, sl, sr = policy_health(learner, ref_v7, held[0], dev, use_bf16,
                                           mask_np=held_mask)
                tag = "合法动作" if held_mask is not None else "全112维"
                msg += f" | 与v7一致率[{tag}]={ag:.4f} logits std={sl:.3f} (v7 {sr:.3f})"
            with torch.no_grad():
                w_lin = float(learner.static_proj.lin.weight.detach().norm())
                w_mlp = float(learner.static_proj.mlp[2].weight.detach().norm())
                res_all = learner.card_res_emb.weight.detach()
                res_norm = float(res_all[train_slots].norm(dim=-1).mean()) if train_slots else 0.0
            msg += (f" | static_lin‖W‖={w_lin:.4f} static_mlp‖W2‖={w_mlp:.5f} "
                    f"res_norm={res_norm:.4f}")
            ok = (h_full <= args.monitor_mse and h_std >= args.monitor_std)
            print(msg + (" OK" if ok else " ABORT"), flush=True)
            if not ok:
                # 退出前先把在途后台采集收干净，避免解释器带着活动 CUDA 线程析构导致挂起
                if args.async_rollout == "cross" and x_fut is not None:
                    t_w0 = time.perf_counter()
                    x_fut.result()
                    wait_roll_sec += time.perf_counter() - t_w0
                    x_fut = None
                    torch.cuda.current_stream().wait_event(x_event)
                if roll_ex is not None:
                    roll_ex.shutdown(wait=True)
                abort = args.out.replace(".pt", f"_abort{total_steps // 1_000_000}m.pt")
                torch.save({"model": _cpu_state(learner), "arch": V8_ARCH,
                            "card_id_table": learner.card_id_table, "step": total_steps}, abort)
                print(f"[heldout-ABORT] {abort}", flush=True)
                sys.exit(2)

        if it % 5 == 0 or total_steps >= target_steps:
            el = time.perf_counter() - t_start
            wr_recent = (sum(recent_wr) / len(recent_wr) * 100) if recent_wr else float("nan")
            print(f"[step {total_steps:,}/{target_steps:,}] {total_steps/max(el,1e-6):,.0f} steps/s "
                  f"| ep={episodes:,} | wr_pool={vs_wins/max(vs_games,1.0)*100:.1f}% "
                  f"wr_recent200={wr_recent:.1f}% | ast_iter={n_ast_iters} "
                  f"({pool[active_snap_idx]['name']}) | pg={rec['pg']:.4f} v_ora={rec['vo']:.4f} "
                  f"v_pub={rec['vp']:.4f} | aux(th={rec['threat']:.4f} tu={rec['turns']:.4f}) "
                  f"| ent={rec['ent']:.3f} kl={rec['kl']:.4f} rnad={rnad_kl_val:.4f} lr={lr_now:.1e}",
                  flush=True)

        if args.async_rollout != "cross":
            _tail_bookkeeping()

    # 收尾：等在途后台采集结束（预取缓冲不计入 total_steps），关掉常驻线程
    if args.async_rollout == "cross" and x_fut is not None:
        t_w0 = time.perf_counter()
        x_fut.result()
        wait_roll_sec += time.perf_counter() - t_w0
        x_fut = None
        torch.cuda.current_stream().wait_event(x_event)
    if roll_ex is not None:
        roll_ex.shutdown(wait=True)

    tot = time.perf_counter() - t_start
    print(f"[rl-v8] done steps={total_steps:,} in {tot:.1f}s ({total_steps/max(tot,1e-6):,.0f} steps/s) "
          f"rollout={roll_sec:.1f}s update={upd_sec:.1f}s "
          f"(rollout {roll_sec/max(tot,1e-6)*100:.0f}% / update {upd_sec/max(tot,1e-6)*100:.0f}%)"
          f" | async={args.async_rollout} wait_roll={wait_roll_sec:.1f}s"
          f" ({wait_roll_sec/max(tot,1e-6)*100:.0f}%)", flush=True)
    if dev.type == "cuda":
        print(f"[rl-v8] peak mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB "
              f"(reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB)", flush=True)
    if args.bench_steps == 0:
        tail = list(recent)
        mean_tail = {k: sum(r[k] for r in tail) / max(len(tail), 1) for k in tail[0]} if tail else {}
        torch.save({
            "model": learner.state_dict(),
            "arch": V8_ARCH,
            "card_id_table": learner.card_id_table,
            "train_stats": {
                "total_steps": total_steps,
                "elapsed_sec": round(tot, 2),
                "steps_per_sec": round(total_steps / max(tot, 1e-6), 1),
                "episodes": episodes,
                "rollout_sec": round(roll_sec, 2),
                "update_sec": round(upd_sec, 2),
                "v_pub_mse_tail": round(mean_tail.get("vp", -1), 4),
                "v_oracle_mse_tail": round(mean_tail.get("vo", -1), 4),
                "ent_tail": round(mean_tail.get("ent", -1), 4),
                "aux_threat_tail": round(mean_tail.get("threat", -1), 4),
                "aux_turns_tail": round(mean_tail.get("turns", -1), 4),
                "rnad_tail": round(mean_tail.get("rnad", -1), 4),
                "kl_anchor": [args.kl_anchor_start, args.kl_anchor_end],
                "rnad_eta": args.rnad_eta,
                "teacher": os.path.basename(args.teacher) if teacher is not None else None,
                "envs": N, "n_steps": T,
                "turn_gae": [args.turn_gae, args.g_same, args.l_same, args.g_switch, args.l_switch],
                "value_ret": args.value_ret,
                "res_drop": args.res_drop,
                "lr": [args.lr_start, args.lr_end],
                "init": os.path.basename(args.init),
                "pool_key": args.pool_key if not hero_mode else None,
                "deck_pool_json": os.path.basename(args.deck_pool_json) if hero_mode else None,
                "turn_weights": [w_low, w_mid, w_high],
                "decks": len(decks),
            },
        }, args.out)
        print(f"[rl-v8] saved {args.out} | v_pub_mse_tail={mean_tail.get('vp', -1):.4f}", flush=True)


if __name__ == "__main__":
    main()
