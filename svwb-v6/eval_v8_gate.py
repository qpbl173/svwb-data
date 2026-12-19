# -*- coding: utf-8 -*-
"""Stage 2 验收（v8_distill）

子命令：
  mirror   --n 200        训练集 13 形态纯策略真对称镜像：v8_distill vs v7_s3c
  ood      --n 100        OOD 3 形态零样本：AST-only vs 纯零嵌入对照
  mulligan --n 6          换牌自检（Top-3 掩码 + 手牌）
  calib                   留出集校准（调 eval_heldout.py 口径）

纯策略 = argmax(actor logits) + 合法掩码 + anti-loop（与旧门控同口径）。
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch

V6 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(V6)
if V6 not in sys.path:
    sys.path.insert(0, V6)

import swb_core
from net_v6 import OBS_V3_SIZE, select_action_anti_loop
from net_v7 import load_net_any
from net_v8 import decode_obs_v8

BUNDLE = os.path.join(ROOT, "社区项目", "swb-core-main", "data", "bundle.json")
DECKS = os.path.join(V6, "decks_v6.json")
SPLITS = os.path.join(V6, "splits_v8.json")
MODELS = os.path.join(V6, "models")
V8_CKPT = os.path.join(MODELS, "v8_distill.pt")
V7_CKPT = os.path.join(MODELS, "v7_s3c_rnad_clean_20m.pt")
CHOICE_OFFSET = 45
N_MULL_MASK = 16


def load_all():
    swb_core.load_bundle(BUNDLE)
    decks = {d["id"]: d for d in json.load(open(DECKS, encoding="utf-8"))["decks"]}
    sp = json.load(open(SPLITS, encoding="utf-8"))
    return sp, [decks[i] for i in sp["train_deck_ids"]], [decks[i] for i in sp["ood_deck_ids"]]


def build_specs(decks, n_games, seed):
    """真对称镜像：每组 spec 打两局（同卡组同洗牌同先后手，座位互换）。"""
    rng = random.Random(seed)
    pairs = []
    for i in range(n_games // 2):
        a = rng.choice(decks)
        b = rng.choice(decks)
        pairs.append((list(a["card_ids"]), int(a["class_id"]), list(b["card_ids"]), int(b["class_id"]),
                      seed + i * 97 + 1, i % 2))
    return pairs


def _batch_pick(nets, games, seats, trackers, dev):
    """按网络分组批量前向并推进一步。nets: {key: net}"""
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    groups = {}
    for gi, g in enumerate(games):
        if g.terminated or g.truncated:
            continue
        key = seats[gi]
        groups.setdefault(key, []).append(gi)
    for key, idxs in groups.items():
        net = nets[key]
        obs = torch.from_numpy(np.stack([np.frombuffer(games[gi].observation_v3(), dtype=np.uint8) for gi in idxs])).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, _, _ = net.forward_actor(obs)
        lc = logits.float().cpu()
        for r, gi in enumerate(idxs):
            g = games[gi]
            g.step(int(select_action_anti_loop(g, lc[r], g.legal_actions(), trackers[gi], temperature=0.0)))


def pure_mirror(net_a, net_b, specs, dev, label="", threads=8, a_mull_keep=False):
    """真镜像：每组 spec 两局，a_seat 在 0/1 互换。"""
    from concurrent.futures import ThreadPoolExecutor

    pairs = [(s[0], s[1], s[2], s[3], s[4], s[5], a_seat) for s in specs for a_seat in (0, 1)]
    t0 = time.time()

    def _play(p):
        da, ca, db, cb, s, first, a_seat = p
        g = swb_core.new_game(da, ca, db, cb, s, first)
        trk = {}
        while not (g.terminated or g.truncated):
            my = int(g.decision_player) == a_seat
            if a_mull_keep and my and int(np.frombuffer(g.observation_v3(), dtype=np.uint8, count=2)[1]) == 0:
                g.step(CHOICE_OFFSET)     # 诊断：强制全留
                continue
            net = net_a if my else net_b
            obs = torch.from_numpy(np.frombuffer(g.observation_v3(), dtype=np.uint8).copy()).unsqueeze(0).to(dev)
            with torch.no_grad():
                logits, _, _ = net.forward_actor(obs)
            g.step(int(select_action_anti_loop(g, logits[0].float().cpu(), g.legal_actions(), trk, temperature=0.0)))
        return g.winner, a_seat, first, int(g.turn)

    with ThreadPoolExecutor(max_workers=threads) as ex:
        rows = list(ex.map(_play, pairs))
    dt = time.time() - t0
    n = len(rows)
    wins = sum(1 for w, a, _, _ in rows if w == a)
    losses = sum(1 for w, a, _, _ in rows if w is not None and w != a)
    draws = n - wins - losses
    fw = sum(1 for w, a, f, _ in rows if f == a and w == a)
    fg = sum(1 for w, a, f, _ in rows if f == a)
    sw = sum(1 for w, a, f, _ in rows if f != a and w == a)
    sg = sum(1 for w, a, f, _ in rows if f != a)
    out = {"label": label, "games": n, "a_wins": wins, "b_wins": losses, "draws": draws,
           "a_win_rate": round(wins / n * 100, 2),
           "a_first_win_rate": round(fw / max(fg, 1) * 100, 2),
           "a_second_win_rate": round(sw / max(sg, 1) * 100, 2),
           "avg_turns": round(sum(t for *_, t in rows) / n, 2),
           "sec": round(dt, 1), "sec_per_game": round(dt / n, 2)}
    print(f"[{label}] {wins}W-{losses}L-{draws}D = {out['a_win_rate']}% "
          f"(先手 {out['a_first_win_rate']}% / 后手 {out['a_second_win_rate']}%) | "
          f"{out['avg_turns']} 回合 | {out['sec_per_game']}s/局 | {dt:.1f}s", flush=True)
    return out


def cmd_mirror(args):
    sp, train, _ = load_all()
    pool_key = getattr(args, "pool_key", "train_deck_ids") or "train_deck_ids"
    if pool_key != "train_deck_ids":
        all_decks = {d["id"]: d for d in json.load(open(DECKS, encoding="utf-8"))["decks"]}
        train = [all_decks[i] for i in sp[pool_key]]
        print(f"[mirror] 对手池 = {pool_key}（{len(train)} 套，"
              f"{len({d['archetype'] for d in train})} 形态）", flush=True)
    dev = torch.device(args.device)
    a = load_net_any(args.ckpt or V8_CKPT, dev)
    opp_path = args.opp or V7_CKPT
    b = load_net_any(opp_path, dev)
    specs = build_specs(train, args.n, args.seed)
    label = (f"{pool_key}-mirror {os.path.splitext(os.path.basename(args.ckpt or V8_CKPT))[0]} vs "
             f"{os.path.splitext(os.path.basename(opp_path))[0]} ({len(specs) * 2} 局)")
    res = pure_mirror(a, b, specs, dev, label=label)
    res["opp"] = os.path.basename(opp_path)
    json.dump(res, open(os.path.join(V6, "stage2_mirror.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if args.diag_mull_keep:
        res2 = pure_mirror(a, b, specs, dev,
                           label=f"诊断：v8 强制全留 vs v7_s3c ({len(specs) * 2} 局)",
                           a_mull_keep=True)
        res["diag_keep_all_mulligan"] = res2
        json.dump(res, open(os.path.join(V6, "stage2_mirror.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)


def cmd_ood(args):
    sp, _, ood = load_all()
    dev = torch.device(args.device)
    base = load_net_any(args.ckpt or V8_CKPT, dev)
    uniq = [int(c) for c in sp["ood_unique_card_ids"]]
    slots = [i for i, c in enumerate(base.card_id_table) if c in set(uniq)]
    print(f"[ood] OOD 独有卡 {len(uniq)} 张 → 槽位 {len(slots)} 个：{slots[:12]}{'...' if len(slots) > 12 else ''}")

    ast_only = copy.deepcopy(base)
    with torch.no_grad():
        ast_only.card_res_emb.weight.data[slots] = 0.0       # OOD 新卡没有残差可学 → 纯 AST

    # 对照 A（主指标）：真零嵌入 —— 最终卡牌编码 (static + res) 严格置零
    zero_true = copy.deepcopy(ast_only)
    zmask = torch.zeros(zero_true.card_cap, dtype=torch.bool)
    zmask[slots] = True
    zero_true.zero_card_slots = zmask.to(dev)

    # 对照 B（参考）：均值先验 —— 只把静态特征置零，保留 static_proj 的 bias
    zero_mean = copy.deepcopy(ast_only)
    with torch.no_grad():
        zero_mean.static_feats[slots] = 0.0

    specs = build_specs(ood, args.n, args.seed + 7)
    res_true = pure_mirror(ast_only, zero_true, specs, dev,
                           label=f"OOD 零样本 AST-only vs 真零嵌入 ({len(specs) * 2} 局)")
    res_mean = pure_mirror(ast_only, zero_mean, specs, dev,
                           label=f"OOD 参考 AST-only vs 均值先验 ({len(specs) * 2} 局)")
    res = {"primary_true_zero": res_true, "reference_mean_prior": res_mean,
           "ood_unique_cards": len(uniq), "ood_slots": slots}
    json.dump(res, open(os.path.join(V6, "stage2_ood.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"[ood] 主指标 真零嵌入 {res_true['a_win_rate']}% | 参考 均值先验 {res_mean['a_win_rate']}%", flush=True)


def cmd_mulligan(args):
    sp, train, _ = load_all()
    dev = torch.device(args.device)
    net = load_net_any(args.ckpt or V8_CKPT, dev)
    bundle = json.load(open(BUNDLE, encoding="utf-8"))
    names = {int(c["card_id"]): c["name"] for c in bundle["cards"]}
    costs = {int(c["card_id"]): c["cost"] for c in bundle["cards"]}
    decks = {d["id"]: d for d in json.load(open(DECKS, encoding="utf-8"))["decks"]}
    ids = [d["id"] for d in train]

    rng = random.Random(args.seed)
    seen_arch = set()
    picked = []
    for did in ids:
        d = decks[did]
        if d["archetype"] in seen_arch:
            continue
        seen_arch.add(d["archetype"])
        picked.append(d)
    picked = picked[: max(1, args.n // 2)]

    rows = []
    for d in picked:
        opp = rng.choice(train)
        for first in (0, 1):                      # 0=seat0 先手，1=seat0 后手
            base_seed = rng.randrange(1 << 30)
            # 每组只建 1 局：16 个掩码共用同一观测（换牌头一次前向就给出 16 个 logit）
            g = swb_core.new_game(list(d["card_ids"]), int(d["class_id"]),
                                  list(opp["card_ids"]), int(opp["class_id"]), base_seed, first)
            # 后手局：先推进对手换牌，直到回到 seat 0 的换牌决策，否则
            # observation_v3(0) 在 active!=0 时看不到自己的手牌。
            for _ in range(8):
                if int(g.decision_player) == 0 or g.terminated:
                    break
                legal = [int(a) for a in g.legal_actions()]
                keep_all = CHOICE_OFFSET if CHOICE_OFFSET in legal else min(legal)
                g.step(keep_all)
            assert int(g.decision_player) == 0, "seat 0 换牌决策未就绪"
            hand = [int(c) for c in list(g.both_hands()[0])][:5]
            obs = np.frombuffer(g.observation_v3(0), dtype=np.uint8).copy()
            x = torch.from_numpy(obs).unsqueeze(0).float().to(dev)
            with torch.no_grad():
                logits, v_pub, _ = net.forward_actor(x)
            probs = torch.softmax(logits[:, CHOICE_OFFSET: CHOICE_OFFSET + N_MULL_MASK].float(), dim=-1)[0]
            order = probs.argsort(descending=True).tolist()[:3]
            rows.append({
                "deck": d["id"], "archetype": d["archetype"], "class": d["class_name"],
                "first": "先手" if first == 0 else "后手",
                "hand": [f"{names.get(c, c)}({costs.get(c, '?')}费)" for c in hand],
                "avg_cost": round(sum(costs.get(c, 0) for c in hand) / max(len(hand), 1), 2),
                "top3": [(m, round(float(probs[m]), 4), [i for i in range(4) if (m >> i) & 1]) for m in order],
                "q_range": round(float(probs.max() - probs.min()), 4),
            })
    print(f"[mulligan] 抽样 {len(rows)} 组起手（{len(picked)} 形态 × 先/后手）Top-3 换牌掩码")
    for r in rows:
        print(f"\n  {r['archetype']}（{r['class']}，{r['deck']}，{r['first']}）平均费 {r['avg_cost']}")
        print(f"    手牌: {', '.join(r['hand'])}")
        for m, p, bits in r["top3"]:
            keep = [i for i in range(4) if i not in bits]
            print(f"    掩码 {m:2d} p={p:.4f} → 换掉槽位 {bits or '无'}（保留 {keep}）")
    json.dump(rows, open(os.path.join(V6, "stage2_mulligan.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["mirror", "ood", "mulligan"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--diag-mull-keep", action="store_true", help="附跑诊断：v8 侧强制全留换牌")
    ap.add_argument("--ckpt", default="", help="镜像用的 v8 权重（默认 models/v8_distill.pt）")
    ap.add_argument("--opp", default="", help="mirror 的对手权重（默认 v7_s3c）")
    ap.add_argument("--pool-key", default="train_deck_ids",
                    help="mirror 对手池：splits_v8.json 里的 key（如 arena_meta_deck_ids）")
    args = ap.parse_args()
    {"mirror": cmd_mirror, "ood": cmd_ood, "mulligan": cmd_mulligan}[args.cmd](args)


if __name__ == "__main__":
    main()
