# -*- coding: utf-8 -*-
"""本地纯策略联赛：单一 v8 权重（BEST_CKPT）驾驶 63 套 ladder_eligible 社区卡组互相对战。

口径与 arena_bot 一期一致：只走 forward_actor 的 argmax，配合法掩码 + anti-loop，无搜索、无温度。

用法：
  python league_v8.py --ckpt models/v8_master_20m.pt --games-per-deck 40 --threads 1
输出：logs\league_v8_<tag>.json + 控制台两张表（形态 / 具体卡组）
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch

V6 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(V6)
if V6 not in sys.path:
    sys.path.insert(0, V6)

import swb_core
from net_v6 import select_action_anti_loop
from net_v7 import load_net_any

BUNDLE = os.path.join(ROOT, "社区项目", "swb-core-main", "data", "bundle.json")
DECKS = os.path.join(V6, "decks_v6.json")


def build_specs(decks, games_per_deck, seed, opp_pool=None, per_form=None, forms=None):
    """每套卡组 games_per_deck 局，先/后手严格各半，对手从 opp_pool（默认其余全部）随机抽。
    per_form 非空时改为分层：每个形态各 per_form 局（先/后手各半）。"""
    rng = random.Random(seed)
    specs = []
    for d in decks:
        pool = [x for x in (opp_pool or decks) if x["id"] != d["id"]]
        if not pool:
            raise SystemExit(f"{d['id']} 没有可用对手")
        if per_form:
            plan = []
            for f in forms:
                sub = [x for x in pool if x["archetype"] == f]
                if not sub:
                    continue
                plan.append((sub, per_form))
        else:
            plan = [(pool, games_per_deck)]
        for sub, cnt in plan:
            half = cnt // 2
            for k in range(cnt):
                first = 0 if k < half else 1          # 0 = 我方先手
                opp = rng.choice(sub)
                seed_i = rng.randrange(1, 2_000_000_000)
                specs.append({
                    "pilot": d["id"], "pilot_c": int(d["class_id"]), "pilot_cards": list(d["card_ids"]),
                    "opp": opp["id"], "opp_c": int(opp["class_id"]), "opp_cards": list(opp["card_ids"]),
                    "opp_arch": opp["archetype"], "first": first, "seed": seed_i,
                })
    return specs


def run_league(net, specs, dev, chunk=512, verbose=True):
    """双方都由 net 执子；每步把所有活跃局拼批前向，再逐局 anti-loop 落子。"""
    games, trks, meta = [], [], []
    for s in specs:
        # 先手座位放 pilot（first=0）或 opp（first=1）
        if s["first"] == 0:
            da, ca, db, cb = s["pilot_cards"], s["pilot_c"], s["opp_cards"], s["opp_c"]
            pilot_seat = 0
        else:
            da, ca, db, cb = s["opp_cards"], s["opp_c"], s["pilot_cards"], s["pilot_c"]
            pilot_seat = 1
        g = swb_core.new_game(da, ca, db, cb, s["seed"], 0)
        games.append(g)
        trks.append({})
        meta.append({"pilot": s["pilot"], "opp": s["opp"], "opp_arch": s.get("opp_arch", "?"),
                     "pilot_seat": pilot_seat, "first": s["first"]})

    n = len(games)
    t0 = time.time()
    steps = 0
    while True:
        act = [i for i in range(n) if not (games[i].terminated or games[i].truncated)]
        if not act:
            break
        for c0 in range(0, len(act), chunk):
            idxs = act[c0:c0 + chunk]
            obs = torch.from_numpy(
                np.stack([np.frombuffer(games[i].observation_v3(), dtype=np.uint8).copy() for i in idxs])
            ).to(dev)
            with torch.no_grad():
                logits, _, _ = net.forward_actor(obs)
            lc = logits.float().cpu()
            for r, i in enumerate(idxs):
                g = games[i]
                a = select_action_anti_loop(g, lc[r], g.legal_actions(), trks[i], temperature=0.0)
                g.step(int(a))
                steps += 1
        if verbose and steps % 50000 < chunk:
            done = sum(1 for g in games if g.terminated or g.truncated)
            print(f"  [league] {done}/{n} 局结束 | {steps} decisions | {time.time() - t0:.0f}s", flush=True)

    rows = []
    for i, g in enumerate(games):
        w = g.winner
        rows.append({"pilot": meta[i]["pilot"], "opp": meta[i]["opp"], "opp_arch": meta[i]["opp_arch"],
                     "first": meta[i]["first"],
                     "win": None if w is None else int(w == meta[i]["pilot_seat"]),
                     "turns": int(g.turn)})
    return rows, time.time() - t0, steps


def aggregate(rows, deck_meta):
    per_deck = defaultdict(lambda: {"n": 0, "w": 0, "d": 0, "f_n": 0, "f_w": 0, "s_n": 0, "s_w": 0, "turns": 0})
    for r in rows:
        e = per_deck[r["pilot"]]
        e["n"] += 1
        e["turns"] += r["turns"]
        if r["win"] is None:
            e["d"] += 1
        elif r["win"] == 1:
            e["w"] += 1
        if r["first"] == 0:
            e["f_n"] += 1
            if r["win"] == 1:
                e["f_w"] += 1
        else:
            e["s_n"] += 1
            if r["win"] == 1:
                e["s_w"] += 1

    deck_rows = []
    for did, e in per_deck.items():
        m = deck_meta[did]
        deck_rows.append({
            "deck_id": did, "name": m["name"], "archetype": m["archetype"], "class_name": m["class_name"],
            "n": e["n"], "win_rate": round(e["w"] / e["n"] * 100, 1),
            "first_win_rate": round(e["f_w"] / max(e["f_n"], 1) * 100, 1),
            "second_win_rate": round(e["s_w"] / max(e["s_n"], 1) * 100, 1),
            "draw_rate": round(e["d"] / e["n"] * 100, 1),
            "avg_turns": round(e["turns"] / e["n"], 2),
        })
    deck_rows.sort(key=lambda x: (-x["win_rate"], -x["n"]))

    per_arch = defaultdict(lambda: {"n": 0, "w": 0, "d": 0, "f_n": 0, "f_w": 0, "s_n": 0, "s_w": 0, "turns": 0, "decks": 0})
    for r in rows:
        a = per_arch[deck_meta[r["pilot"]]["archetype"]]
        a["n"] += 1
        a["turns"] += r["turns"]
        if r["win"] is None:
            a["d"] += 1
        elif r["win"] == 1:
            a["w"] += 1
        if r["first"] == 0:
            a["f_n"] += 1
            a["f_w"] += 1 if r["win"] == 1 else 0
        else:
            a["s_n"] += 1
            a["s_w"] += 1 if r["win"] == 1 else 0
    for d in deck_rows:
        per_arch[d["archetype"]]["decks"] += 1

    arch_rows = []
    for name, a in per_arch.items():
        arch_rows.append({
            "archetype": name, "decks": a["decks"], "n": a["n"],
            "win_rate": round(a["w"] / a["n"] * 100, 1),
            "first_win_rate": round(a["f_w"] / max(a["f_n"], 1) * 100, 1),
            "second_win_rate": round(a["s_w"] / max(a["s_n"], 1) * 100, 1),
            "draw_rate": round(a["d"] / a["n"] * 100, 1),
            "avg_turns": round(a["turns"] / a["n"], 2),
        })
    arch_rows.sort(key=lambda x: (-x["win_rate"], -x["n"]))
    return deck_rows, arch_rows


def matrix_by_opp(rows, deck_rows):
    """pilot deck × 对手形态 的胜率矩阵。"""
    cell = defaultdict(lambda: {"n": 0, "w": 0})
    for r in rows:
        c = cell[(r["pilot"], r["opp_arch"])]
        c["n"] += 1
        if r["win"] == 1:
            c["w"] += 1
    archs = sorted({r["opp_arch"] for r in rows})
    out = {}
    for d in deck_rows:
        out[d["deck_id"]] = {
            a: ({"n": cell[(d["deck_id"], a)]["n"],
                 "win_rate": round(cell[(d["deck_id"], a)]["w"] / max(cell[(d["deck_id"], a)]["n"], 1) * 100, 1)}
                if cell[(d["deck_id"], a)]["n"] else {"n": 0, "win_rate": None})
            for a in archs
        }
    return archs, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--games-per-deck", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--tag", default="")
    ap.add_argument("--decks", default="", help="逗号分隔的 pilot deck_id 白名单（默认全部 ladder_eligible）")
    ap.add_argument("--opp-arch", default="", help="逗号分隔的对手形态白名单（默认不限）")
    ap.add_argument("--per-form", type=int, default=0, help="每个对手形态各打的局数（分层抽样，>0 时覆盖 games-per-deck）")
    args = ap.parse_args()

    swb_core.load_bundle(BUNDLE)
    all_decks = json.load(open(DECKS, encoding="utf-8"))["decks"]
    decks = [d for d in all_decks if d.get("ladder_eligible")]
    if args.decks:
        want = [x.strip() for x in args.decks.split(",") if x.strip()]
        by_id = {d["id"]: d for d in all_decks}
        decks = [by_id[x] for x in want]
    opp_pool = None
    forms = []
    if args.opp_arch:
        forms = [x.strip() for x in args.opp_arch.split(",") if x.strip()]
        opp_pool = [d for d in all_decks if d["archetype"] in set(forms)]
    deck_meta = {d["id"]: d for d in all_decks}
    dev = torch.device(args.device)
    net = load_net_any(args.ckpt, dev)
    net.eval()

    specs = build_specs(decks, args.games_per_deck, args.seed, opp_pool,
                        per_form=(args.per_form or None), forms=forms)
    print(f"[league] ckpt={args.ckpt} | {len(decks)} 卡组 × {len(specs) // len(decks)} 局 = {len(specs)} 局 (先/后手各半)"
          f" | 对手池 {len(opp_pool) if opp_pool else '全部'}"
          f"{' | 分层 per_form=' + str(args.per_form) if args.per_form else ''}", flush=True)
    rows, dt, steps = run_league(net, specs, dev, chunk=args.chunk)

    deck_rows, arch_rows = aggregate(rows, deck_meta)
    mat_archs, mat = matrix_by_opp(rows, deck_rows)
    tag = args.tag or os.path.splitext(os.path.basename(args.ckpt))[0]
    out = {"ckpt": args.ckpt, "games": len(rows), "decisions": steps, "seconds": round(dt, 1),
           "games_per_deck": args.games_per_deck, "seed": args.seed,
           "overall_win_rate": round(sum(1 for r in rows if r["win"] == 1) / len(rows) * 100, 2),
           "overall_draw_rate": round(sum(1 for r in rows if r["win"] is None) / len(rows) * 100, 2),
           "avg_turns": round(sum(r["turns"] for r in rows) / len(rows), 2),
           "arch": arch_rows, "decks": deck_rows, "matrix_opp_arch": mat_archs,
           "matrix": mat, "rows": rows}
    os.makedirs(os.path.join(V6, "logs"), exist_ok=True)
    path = os.path.join(V6, "logs", f"league_v8_{tag}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"\n[league] {len(rows)} 局 / {steps} decisions / {dt:.0f}s | 全局胜率 {out['overall_win_rate']}% | 平均 {out['avg_turns']} 回合")
    print(f"\n== 形态 Top-10（按胜率） ==")
    print(f"{'形态':<12}{'套数':>4}{'局数':>6}{'胜率':>8}{'先手':>8}{'后手':>8}{'回合':>7}{'平局':>7}")
    for a in arch_rows[:10]:
        print(f"{a['archetype']:<12}{a['decks']:>4}{a['n']:>6}{a['win_rate']:>7.1f}%{a['first_win_rate']:>7.1f}%"
              f"{a['second_win_rate']:>7.1f}%{a['avg_turns']:>7.2f}{a['draw_rate']:>6.1f}%")
    print(f"\n== 具体卡组 Top-10 ==")
    print(f"{'deck_id':<14}{'名称':<22}{'形态':<10}{'职业':<7}{'局数':>5}{'胜率':>8}{'先手':>8}{'后手':>8}{'回合':>7}")
    for d in deck_rows[:10]:
        print(f"{d['deck_id']:<14}{d['name'][:20]:<22}{d['archetype']:<10}{d['class_name']:<7}{d['n']:>5}"
              f"{d['win_rate']:>7.1f}%{d['first_win_rate']:>7.1f}%{d['second_win_rate']:>7.1f}%{d['avg_turns']:>7.2f}")

    if args.opp_arch:
        print(f"\n== 对阵矩阵（行=pilot 卡组，列=对手形态，胜率/n） ==")
        head = "".join(f"{a:>14}" for a in mat_archs)
        print(f"{'deck_id':<14}{'总胜率':>8}{'先/后均衡':>4}{head}")
        for d in deck_rows:
            cells = "".join(
                f"{(str(mat[d['deck_id']][a]['win_rate'])+'%' if mat[d['deck_id']][a]['win_rate'] is not None else '-'):>9}"
                f"/{mat[d['deck_id']][a]['n']:<4}" for a in mat_archs)
            bal = round(min(d["first_win_rate"], d["second_win_rate"]), 1)
            print(f"{d['deck_id']:<14}{d['win_rate']:>7.1f}%{bal:>8.1f}{cells}")
        print("\n[league] 选套建议：总胜率最高 + 先/后手更均衡（min(先,后) 越大越稳）")
    print(f"\n[league] 明细已存 {path}")


if __name__ == "__main__":
    main()
