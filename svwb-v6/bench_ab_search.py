# -*- coding: utf-8 -*-
"""Stage 0 验收 3：真对称镜像 A/B —— 旧搜索配置 vs 新搜索配置。

同一权重（models/v7_s3c_rnad_clean_20m.pt）、同一 NetServer、同一卡组/洗牌种子/先后手，
只改 Teacher 搜索配置；每个 spec 打两局，A/B 座位互换 → 卡组克制与先后手完全抵消。

跑法：
  python bench_ab_search.py                # 50 组 → 100 局
  python bench_ab_search.py --pairs 20     # 小样本试跑
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

V6 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(V6)
if V6 not in sys.path:
    sys.path.insert(0, V6)

import swb_core
from belief_v6 import attach_arch_belief
from burst_cards import build_burst
from eval_v6 import build_eval_specs
from net_v6 import ACTION_SIZE, OBS_V3_SIZE
from net_v7 import load_net_any

BUNDLE = os.path.join(ROOT, "社区项目", "swb-core-main", "data", "bundle.json")
DECKS = os.path.join(V6, "decks_v6.json")
MODEL = os.path.join(V6, "models", "v7_s3c_rnad_clean_20m.pt")
OUT = os.path.join(V6, "bench_ab_search.json")

# 对照组：旧搜索配置
CTRL = dict(worlds=4, beam=16, node_cap=600, reply_firsts=3, reply_cap=3,
            reply_prior_k=0, reply_lethal_budget=0, lethal_budget=400, prior_beam=0,
            step_prior_k=6, alpha=0.95, heur=None, burst=False)
# 实验组：新搜索配置 + 自动 burst + 进化点启发式小幅保护
EXP = dict(worlds=4, beam=16, node_cap=600, reply_firsts=5, reply_cap=5,
           reply_prior_k=6, reply_lethal_budget=300, lethal_budget=3000, prior_beam=6,
           step_prior_k=6, alpha=0.95, heur=(1.2, 1.8), burst=True)


def make_net_server(net, dev, cap=1024, min_rows=1, max_wait_us=800):
    obs_buf = np.empty(cap * OBS_V3_SIZE, dtype=np.uint8)
    val_buf = np.empty(cap, dtype=np.float32)
    logits_buf = np.empty(cap * ACTION_SIZE, dtype=np.float32)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    def serve_fn(n):
        x = torch.from_numpy(obs_buf[: n * OBS_V3_SIZE].reshape(n, OBS_V3_SIZE)).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, v_pub, _ = net.forward_actor(x)
        val_buf[:n] = (0.85 * v_pub.float()).clamp(-0.85, 0.85).cpu().numpy()
        logits_buf[: n * ACTION_SIZE] = logits.float().cpu().numpy().reshape(-1)

    return swb_core.NetServer(serve_fn, obs_buf, val_buf, logits_buf,
                              min_rows=min_rows, max_wait_us=max_wait_us, obs_size=OBS_V3_SIZE)


def make_teacher(cfg, seed, srv, burst_ids):
    t = swb_core.Teacher(
        worlds=cfg["worlds"], beam=cfg["beam"], per_root=1, max_depth=16,
        node_cap=cfg["node_cap"], reply=True, reply_beam=3, reply_depth=10,
        reply_node_cap=200, reply_firsts=cfg["reply_firsts"], reply_per_first=1,
        reply_cap=cfg["reply_cap"], lethal_budget=cfg["lethal_budget"],
        threads=1, seed=seed, reply_lethal_budget=cfg["reply_lethal_budget"],
    )
    attach_arch_belief(t)
    if cfg.get("heur"):
        # 注意：set_heuristic 末尾会 use_heuristic() 重置评估器，必须在 set_net 之前调用
        t.set_heuristic(None, None, None, None, float(cfg["heur"][0]), float(cfg["heur"][1]))
    t.set_net(srv, alpha=float(cfg["alpha"]), prior_k=0, leaf_top=0, reply_leaf_top=0,
              win_value=1.0, step_prior_k=int(cfg["step_prior_k"]),
              reply_prior_k=int(cfg["reply_prior_k"]), neural_beam=False,
              prior_beam=int(cfg["prior_beam"]))
    if cfg.get("burst") and burst_ids:
        t.set_burst_cards(burst_ids)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=50, help="镜像对数（总局数 = 2×pairs）")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    swb_core.load_bundle(BUNDLE)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_net_any(MODEL, dev)
    net.eval()
    srv = make_net_server(net, dev)

    burst_ids = sorted(int(x) for x in build_burst()) if EXP.get("burst") else None

    with open(DECKS, "r", encoding="utf-8") as f:
        decks = [d for d in json.load(f)["decks"] if d.get("ladder_eligible")]
    specs = build_eval_specs(decks, args.pairs, args.seed)

    # 每个 spec 两局：第一局 exp 坐 0、第二局 exp 坐 1（new_game 参数完全一致）
    pairs = [(s, exp_seat) for s in specs for exp_seat in (0, 1)]

    def _play(gi):
        (da, ca, db, cb, s, first), exp_seat = pairs[gi]
        t0 = time.perf_counter()
        g = swb_core.new_game(da, ca, db, cb, s, first)
        t_exp = make_teacher(EXP, args.seed + gi * 37 + 1, srv, burst_ids)
        t_ctl = make_teacher(CTRL, args.seed + gi * 37 + 2, srv, None)
        while not (g.terminated or g.truncated):
            t = t_exp if int(g.decision_player) == exp_seat else t_ctl
            g.step(int(t.act(g)))
        return gi, g.winner, int(g.turn), exp_seat, first, time.perf_counter() - t0

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        rows = list(ex.map(_play, range(len(pairs))))
    elapsed = time.perf_counter() - t_start

    wins = losses = draws = 0
    fw = fg = sw = sg = 0
    turns = 0
    game_secs = []
    for gi, w, tr, exp_seat, first, sec in rows:
        turns += tr
        game_secs.append(sec)
        if w is None:
            draws += 1
        elif w == exp_seat:
            wins += 1
        else:
            losses += 1
        if exp_seat == first:
            fg += 1
            fw += 1 if w == exp_seat else 0
        else:
            sg += 1
            sw += 1 if w == exp_seat else 0

    n = len(rows)
    out = {
        "model": os.path.basename(MODEL), "games": n, "pairs": args.pairs,
        "exp_wins": wins, "ctl_wins": losses, "draws": draws,
        "exp_win_rate": round(wins / n * 100, 2),
        "exp_first_win_rate": round(fw / max(fg, 1) * 100, 2),
        "exp_second_win_rate": round(sw / max(sg, 1) * 100, 2),
        "first_games": fg, "second_games": sg,
        "avg_turns": round(turns / n, 2),
        "avg_sec_per_game": round(sum(game_secs) / n, 2),
        "wall_sec": round(elapsed, 1),
        "ctrl": CTRL, "exp": EXP,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[AB] 实验组 {wins}W-{losses}L-{draws}D = {out['exp_win_rate']}% "
          f"(先手 {out['exp_first_win_rate']}% [{fg}局] / 后手 {out['exp_second_win_rate']}% [{sg}局])")
    print(f"[AB] 平均 {out['avg_turns']} 回合/局，{out['avg_sec_per_game']} 秒/局，"
          f"墙钟 {out['wall_sec']}s，{n} 局")
    print(f"[AB] 结果写入 {OUT}")


if __name__ == "__main__":
    main()
