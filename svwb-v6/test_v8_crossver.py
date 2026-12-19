# -*- coding: utf-8 -*-
"""跨版本迁移单测：打乱卡序 + 末尾追加 5 张虚拟新卡，验证 v8 加载/对齐/新卡语义。

单独进程运行（`swb_core.load_bundle` 是单例）：
    python test_v8_crossver.py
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
import swb_core
from net_v7 import load_net_any
from net_v8 import AsymmetricEntityNetV8, V8_ARCH, decode_obs_v8

REAL_BUNDLE = os.path.join(os.path.dirname(HERE), "社区项目", "swb-core-main", "data", "bundle.json")
CKPT = os.path.join(HERE, "models", "v8_init_from_v7.pt")


def make_shuffled_bundle(tmpdir: str):
    with open(REAL_BUNDLE, "r", encoding="utf-8") as f:
        b = json.load(f)
    cards = list(b["cards"])
    rules = b.get("rules") or []
    rnd = random.Random(20261213)
    rnd.shuffle(cards)
    # 选 5 张带 rules（有 AST 效果）的模板，保证新卡静态语义非零
    ruled = {r["card_id"] for r in rules}
    tmpl = [c for c in cards if c.get("card_id") in ruled][:5]
    new_ids = [99000001, 99000002, 99000003, 99000004, 99000005]
    for i, cid in enumerate(new_ids):
        src = tmpl[i]
        c = json.loads(json.dumps(src))
        c["card_id"] = cid
        c["name"] = f"虚拟新卡{i}"
        c["cost"] = 3 + i
        c["is_collectible"] = True
        cards.append(c)
        for r in [x for x in rules if x["card_id"] == src["card_id"]]:
            rr = json.loads(json.dumps(r))
            rr["card_id"] = cid
            rules.append(rr)
    b["cards"] = cards
    b["rules"] = rules
    p = os.path.join(tmpdir, "bundle_shuffled.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(b, f, ensure_ascii=False)
    return p, new_ids


def main():
    tmpdir = tempfile.mkdtemp(prefix="v8xver_")
    try:
        bundle2, new_ids = make_shuffled_bundle(tmpdir)
        print(f"[1] 临时 bundle：{len(json.load(open(bundle2, encoding='utf-8'))['cards'])} 张卡"
              f"（打乱 + 追加 {len(new_ids)} 张虚拟卡）")

        blob = CF.build(bundle2, os.path.join(tmpdir, "cache.pt"), refresh=True)
        ids, feats = blob["card_ids"], blob["feats"]
        slot_of = blob["id_to_slot"]
        print(f"[2] card_features 重建：slots={feats.shape}，新卡槽位 = "
              f"{[slot_of[c] for c in new_ids]}")

        new_rows = [feats[slot_of[c]] for c in new_ids]
        nonzero_new = [float(r.abs().sum()) for r in new_rows]
        print(f"[3] 新卡静态语义非零和 = {[round(v, 3) for v in nonzero_new]}；"
              f"cost 维 = {[round(float(r[0]) * 10, 1) for r in new_rows]}")

        # ---- 构建 v8 并按 card_id 迁移残差 ----
        net = AsymmetricEntityNetV8(card_blob=blob)
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
        sd = dict(ck["model"])
        w = sd.pop("card_res_emb.weight")
        old_table = ck["card_id_table"]
        net.load_state_dict(sd, strict=False)
        moved = net.remap_residual(w, old_table)
        print(f"[4] load + remap 成功：旧 checkpoint {len(old_table)} 槽 → 命中当前表 {moved} 槽")

        # 老卡残差是否精确对齐
        old_by_id = {cid: w[i] for i, cid in enumerate(old_table) if cid and cid > 0}
        ok = bad = 0
        for cid in random.Random(7).sample(sorted(old_by_id), 200):
            slot = slot_of.get(cid)
            if slot is None:
                continue
            if torch.allclose(net.card_res_emb.weight.data[slot], old_by_id[cid], atol=0):
                ok += 1
            else:
                bad += 1
        print(f"[5] 旧卡残差按 card_id 精确对齐：ok={ok} bad={bad}")

        # 新卡残差应为 0，但静态通道给出非零 embedding
        e_new = net.card_emb_of(torch.tensor([slot_of[c] for c in new_ids]))
        e_old = net.card_emb_of(torch.tensor([slot_of[10221110] if 10221110 in slot_of else 1]))
        print(f"[6] 新卡 card_emb 绝对值和 = {[round(float(v), 4) for v in e_new.abs().sum(-1)]}"
              f"（残差=0，全部来自静态 AST 通道）；老卡示例 {float(e_old.abs().sum()):.3f}")

        # ---- 前向 / 反向（obs 里塞入一张新卡）----
        swb_core.load_bundle(REAL_BUNDLE)
        with open(os.path.join(HERE, "decks_v6.json"), "r", encoding="utf-8") as f:
            decks = json.load(f)["decks"]
        g = swb_core.new_game(decks[0]["card_ids"], decks[0]["class_id"],
                              decks[1]["card_ids"], decks[1]["class_id"], 5, 0)
        g.step(45)
        g.step(45)
        obs = np.frombuffer(g.observation_v3(0), dtype=np.uint8).copy()
        obs[32] = slot_of[new_ids[0]] & 0xFF          # hand slot 0 id（u16 低字节，offset 32）
        obs[33] = (slot_of[new_ids[0]] >> 8) & 0xFF
        obs[993] = 3                                    # 顺带验证融合字节通路
        t = torch.from_numpy(obs).unsqueeze(0).to(torch.float32)
        ora = torch.zeros(1, 256, dtype=torch.uint8)

        logits, v_pub, v_oracle, aux, trunk = net.forward_train(t, ora)
        loss = logits.float().pow(2).mean() + v_pub.pow(2).mean() + v_oracle.pow(2).mean()
        loss.backward()
        grads_ok = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        print(f"[7] 前向/反向：logits{tuple(logits.shape)} finite={bool(torch.isfinite(logits).all())} "
              f"v_pub={float(v_pub):.4f} aux_keys={sorted(aux)} grads_finite={grads_ok}")

        net8b = net.eval()
        with torch.no_grad():
            l8, v8, _ = net8b.forward_actor(t)
            l0, _, _ = net8b.forward_actor(torch.zeros_like(t))
        print(f"[8] 全零输入不出 NaN：{bool(torch.isfinite(l0).all()) and bool(torch.isfinite(v8).all())}；"
              f"actor logits {tuple(l8.shape)}")

        # ---- load_net_any 走真实 bundle 也能加载 v8 ----
        net_loaded = load_net_any(CKPT, torch.device("cpu"))
        d = decode_obs_v8(t)
        print(f"[9] load_net_any(v8) 成功：type={type(net_loaded).__name__}，"
              f"hand_feats={tuple(d['hand_feats'].shape)} board_feats={tuple(d['board_feats'].shape)} "
              f"globals={tuple(d['globals'].shape)} mull_mask={tuple(d['ch_mull_mask'].shape)}")
        total, actor = net.n_params()
        print(f"[10] 参数量：total={total:,} actor={actor:,}  arch={V8_ARCH}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
