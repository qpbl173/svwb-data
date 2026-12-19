# -*- coding: utf-8 -*-
"""v8 槽位扩容单测：1100 张卡的虚拟 bundle，验证槽位 1050–1099 不被截断。

旧 `net_v6._u16_le` 钳在 1023，v8 必须完整保留 4095 以内的槽位（卡池已扩到 4096）。
另验证 AST 静态通道在该槽位上前向/反向无 NaN。
"""
import json
import os
import random
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import card_features as CF
from net_v6 import decode_obs_v3
from net_v8 import CARD_CAP, V8_ARCH, AsymmetricEntityNetV8, decode_obs_v8, decode_oracle_v8

REAL_BUNDLE = os.path.join(os.path.dirname(HERE), "社区项目", "swb-core-main", "data", "bundle.json")
N_CARDS = 1100


def make_big_bundle(tmpdir):
    with open(REAL_BUNDLE, "r", encoding="utf-8") as f:
        b = json.load(f)
    cards = list(b["cards"])
    rules = b.get("rules") or []
    rnd = random.Random(777)
    rnd.shuffle(cards)
    ruled = [c for c in cards if any(r["card_id"] == c["card_id"] for r in rules)]
    # 补到 1100 张：复制带 rules 的模板并给新 card_id
    nid = 98000001
    rules_add = []
    while len(cards) < N_CARDS:
        src = ruled[len(cards) % len(ruled)]
        c = json.loads(json.dumps(src))
        c["card_id"] = nid
        c["name"] = f"扩池卡{nid}"
        cards.append(c)
        for r in [x for x in rules if x["card_id"] == src["card_id"]]:
            rr = json.loads(json.dumps(r))
            rr["card_id"] = nid
            rules_add.append(rr)
        nid += 1
    b["cards"] = cards
    b["rules"] = rules + rules_add
    p = os.path.join(tmpdir, "bundle_1100.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(b, f, ensure_ascii=False)
    return p


def main():
    tmpdir = tempfile.mkdtemp(prefix="v8slot_")
    try:
        bp = make_big_bundle(tmpdir)
        blob = CF.build(bp, os.path.join(tmpdir, "cache.pt"), refresh=True)
        feats = blob["feats"]
        print(f"[bundle] cards={len(json.load(open(bp, encoding='utf-8'))['cards'])} "
              f"feats={tuple(feats.shape)} CARD_CAP={CARD_CAP}")

        probes = list(range(1050, 1060))
        nz = [round(float(feats[p].abs().sum()), 3) for p in probes]
        print(f"[static] 槽位 1050–1059 静态语义绝对值和 = {nz}")
        assert all(v > 0 for v in nz), "扩展槽位静态语义不应全零"

        # 构造 obs：hand slot 0..4 = 槽位 1050..1054（u16 LE），board slot 0 = 1099
        obs = np.zeros(1024, dtype=np.uint8)
        obs[0] = 5          # turn
        obs[1] = 1          # phase = Main（非换牌）
        obs[816], obs[817] = 5, 2
        for i, slot in enumerate([1050, 1051, 1052, 1053, 1054]):
            off = 32 + i * 8
            obs[off] = slot & 0xFF
            obs[off + 1] = (slot >> 8) & 0xFF
        obs[104] = 1099 & 0xFF
        obs[105] = (1099 >> 8) & 0xFF
        obs[976] = 0xFF     # ch_src = 0xFFFF → UNK（4095）
        obs[977] = 0xFF

        t = torch.from_numpy(obs).unsqueeze(0)
        d = decode_obs_v8(t)
        got_hand = d["hand_ids"][0, :5].tolist()
        got_board = int(d["board_ids"][0, 0])
        got_src = int(d["ch_src_id"][0])
        old_hand = decode_obs_v3(t)["hand_ids"][0, :5].tolist()
        print(f"[decode] v8 hand_ids = {got_hand}；board = {got_board}；ch_src = {got_src}")
        print(f"[decode] v6 同位置（旧 1024 clamp）= {old_hand}")
        assert got_hand == [1050, 1051, 1052, 1053, 1054], "v8 槽位未保留"
        assert got_board == 1099
        assert got_src == CARD_CAP - 1, "0xFFFF 应映射到 UNK 4095"

        # 前向 / 反向
        net = AsymmetricEntityNetV8(card_blob=blob)
        net.res_drop_p = 0.20
        net.train()
        ora = np.zeros(256, dtype=np.uint8)
        ora[164:176] = [3, 8, 1, 1, 0, 2, 1, 2, 1, 45, 3, 7]
        ot = torch.from_numpy(ora).unsqueeze(0)
        od = decode_oracle_v8(ot)
        print(f"[oracle] threat[0] = {[round(v, 3) for v in od['threat'][0].tolist()]}")

        logits, v_pub, v_oracle, aux, trunk = net.forward_train(t, ot)
        loss = logits.pow(2).mean() + v_pub.pow(2).mean() + v_oracle.pow(2).mean() + aux["threat"].pow(2).mean()
        loss.backward()
        g_ok = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        print(f"[fwd/bwd] logits{tuple(logits.shape)} finite={bool(torch.isfinite(logits).all())} "
              f"grads_finite={g_ok} loss={float(loss.detach()):.4f}")
        assert torch.isfinite(logits).all() and g_ok

        # 残差失活确实生效（残差需非零才可观测：先随机化残差表）
        torch.nn.init.normal_(net.card_res_emb.weight.data, std=0.05)
        net.train()
        with torch.no_grad():
            e1 = net.card_emb_of(torch.tensor([probes]))
            e2 = net.card_emb_of(torch.tensor([probes]))
        net.eval()
        with torch.no_grad():
            e3 = net.card_emb_of(torch.tensor([probes]))
            e4 = net.card_emb_of(torch.tensor([probes]))
        print(f"[res_drop] train 两次差={float((e1 - e2).abs().max()):.5f}（应>0）；"
              f"eval 两次差={float((e3 - e4).abs().max()):.5f}（应=0）")
        assert not torch.equal(e1, e2) and torch.equal(e3, e4)

        total, actor = net.n_params()
        print(f"[params] total={total:,} actor={actor:,} arch={V8_ARCH}")
        print("SLOT-1050 TEST PASSED")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
