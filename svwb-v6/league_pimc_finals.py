"""阶段 1b：PIMC 决赛圈。6 套候选卡组 × 22 套主流池，每套 60 局（先 30 / 后 30）。

两侧均为 v8_long_6h.pt + Stage 0 EXP，单 NetServer(cap=4096, min_rows=512, wait_us=3500)，
原生 swb_core.play_match(threads=24)。候选卡组恒坐 0 号座位，用 spec 的 `first` 字段切先/后手。
"""
import argparse
import json
import os
import time

import torch

import swb_core
from net_v6 import ACTION_SIZE, OBS_V3_SIZE
from bench_pimc_v8 import (BUNDLE, EXP, build_burst, load_pool, make_serve_fn,
                           make_teacher, prep_net)

V6 = os.path.dirname(os.path.abspath(__file__))
CKPT = "models/v8_long_6h.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", required=True, help="逗号分隔候选 deck_id")
    ap.add_argument("--games-per-deck", type=int, default=60)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--tag", default="l6h_pimc_finals")
    args = ap.parse_args()

    dev = torch.device("cuda")
    swb_core.load_bundle(BUNDLE)
    net = prep_net(CKPT, dev, cache_emb=True)
    obs_buf = torch.empty(4096 * OBS_V3_SIZE, dtype=torch.uint8, pin_memory=True).numpy()
    val_buf = torch.empty(4096, dtype=torch.float32, pin_memory=True).numpy()
    logits_buf = torch.empty(4096 * ACTION_SIZE, dtype=torch.float32, pin_memory=True).numpy()
    srv = swb_core.NetServer(make_serve_fn(net, dev, obs_buf, val_buf, logits_buf),
                             obs_buf, val_buf, logits_buf,
                             min_rows=512, max_wait_us=3500, obs_size=OBS_V3_SIZE)

    burst = sorted(int(x) for x in build_burst()) if EXP.get("burst") else None
    t0 = make_teacher(args.seed + 1, srv, burst, 0, cfg=EXP)
    t1 = make_teacher(args.seed + 2, srv, burst, 0, cfg=EXP)

    pool = load_pool("arena_meta_deck_ids")
    all_decks = json.load(open(os.path.join(V6, "decks.json"), encoding="utf-8"))["decks"] \
        if os.path.exists(os.path.join(V6, "decks.json")) else None
    cand_ids = [x.strip() for x in args.decks.split(",") if x.strip()]
    # candidates come from the same pool (arena_meta_deck_ids)
    by_id = {d["id"]: d for d in pool}
    missing = [c for c in cand_ids if c not in by_id]
    if missing:
        raise SystemExit(f"候选不在 arena_meta 池内: {missing}")
    cands = [by_id[c] for c in cand_ids]

    specs, meta = [], []
    for d in cands:
        for i in range(args.games_per_deck):
            opp = pool[i % len(pool)]
            first = 0 if i < args.games_per_deck // 2 else 1
            specs.append((d["card_ids"], d["class_id"], opp["card_ids"], opp["class_id"],
                          args.seed + i * 131 + 7, first))
            meta.append(d["id"])

    print(f"[finals] {len(cands)} 候选 × {args.games_per_deck} 局 = {len(specs)} 局 "
          f"| threads={args.threads} | 两侧 v8_long_6h + EXP", flush=True)
    t_start = time.perf_counter()
    res = swb_core.play_match(specs, t0, t1, args.threads)
    wall = time.perf_counter() - t_start
    st = srv.stats()

    agg = {c: {"deck_id": c, "games": 0, "wins": 0, "losses": 0, "draws": 0,
               "first_g": 0, "first_w": 0, "second_g": 0, "second_w": 0, "turns": 0,
               "arch": by_id[c]["archetype"], "name": by_id[c].get("name", "")}
           for c in cand_ids}
    errors = 0
    for i, r in enumerate(res):
        c = meta[i]
        a = agg[c]
        a["games"] += 1
        a["turns"] += r["turns"]
        if r.get("error"):
            errors += 1
        w = r["winner"]
        if w is None:
            a["draws"] += 1
        elif int(w) == 0:
            a["wins"] += 1
        else:
            a["losses"] += 1
        first = int(specs[i][5])
        if first == 0:   # 候选先手
            a["first_g"] += 1
            a["first_w"] += int(w is not None and int(w) == 0)
        else:
            a["second_g"] += 1
            a["second_w"] += int(w is not None and int(w) == 0)

    rows = []
    for c, a in agg.items():
        n = max(a["games"], 1)
        rows.append({
            "deck_id": c, "archetype": a["arch"], "name": a["name"], "games": a["games"],
            "win_rate": round(a["wins"] / n * 100, 2),
            "first_win_rate": round(a["first_w"] / max(a["first_g"], 1) * 100, 2),
            "second_win_rate": round(a["second_w"] / max(a["second_g"], 1) * 100, 2),
            "avg_turns": round(a["turns"] / n, 2),
        })
    rows.sort(key=lambda r: -r["win_rate"])

    out = {"ckpt": CKPT, "exp": EXP, "threads": args.threads, "seed": args.seed,
           "games": len(specs), "games_per_deck": args.games_per_deck,
           "wall_sec": round(wall, 1), "sec_per_game": round(wall / len(specs), 2),
           "errors": errors, "server_stats": {k: (round(v, 3) if isinstance(v, float) else v)
                                              for k, v in dict(st).items()},
           "rows": rows}
    path = os.path.join(V6, "logs", f"league_v8_{args.tag}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"[finals] 墙钟 {wall:.0f}s | {wall / len(specs):.2f} s/局 | errors={errors}")
    print(f"{'deck_id':<14}{'形态':<8}{'胜率':>7}{'先手':>7}{'后手':>7}{'回合':>7}")
    for r in rows:
        print(f"{r['deck_id']:<14}{r['archetype']:<8}{r['win_rate']:>6.1f}%"
              f"{r['first_win_rate']:>6.1f}%{r['second_win_rate']:>6.1f}%{r['avg_turns']:>7.2f}")
    print(f"[finals] 明细 → {path}")


if __name__ == "__main__":
    main()