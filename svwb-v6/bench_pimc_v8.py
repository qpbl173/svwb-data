# -*- coding: utf-8 -*-
"""Stage 0 PIMC 双对照（原生跨局批处理版）。

关键升级（A 项）：
  * 单个 `NetServer(cap=2048, min_rows=64, max_wait_us=2000)` 同时服务两套权重：
    `--pimc` 用 `model_id=0`，`--opp` 用 `NetServer.register_model()` 注册成 `model_id=1`；
  * 对手可以是纯神经（Rust `Teacher.set_pure_policy(True)`：一次 policy 前向 argmax，
    跳过 lethal 搜索与束搜索），也可以是对手 PIMC；
  * 全部对局交给原生 `swb_core.play_match(specs, t_a, t_b, threads)`，Python 侧不再
    用 ThreadPoolExecutor 逐决策调 `t.act()`；跑完打印 `srv.stats()`（GPU 调用数 / 总行数 /
    均值与峰值 batch）。

等价性自检（`--equiv N`）：同一批 N 局、同 seed，`threads=1` 与 `threads=14` 各跑一次，
逐局比对 winner / turns / decisions[2] / truncated —— 单线程与多线程走的是同一条
server 批处理路径（`s.serve`），因此这一比对同时验证「多模型分组批处理没有串行/串台」。

跑法：
  python bench_pimc_v8.py --pimc models/v8_long_6h.pt --opp models/v8_long_6h.pt \
      --opp-mode pure --pairs 50 --pool-key arena_meta_deck_ids --tag l6h_pimc_vs_l6h_pure
  python bench_pimc_v8.py --pimc models/v8_long_6h.pt --opp models/v8_master_20m.pt \
      --opp-mode pimc --pairs 50 --pool-key arena_meta_deck_ids --tag l6h_pimc_vs_20m_pimc
  python bench_pimc_v8.py --pimc models/v8_long_6h.pt --opp models/v8_master_20m.pt \
      --opp-mode pimc --equiv 10
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

V6 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(V6)
if V6 not in sys.path:
    sys.path.insert(0, V6)

import swb_core
from belief_v6 import attach_arch_belief
from bench_ab_search import EXP
from burst_cards import build_burst
from eval_v6 import build_eval_specs
from net_v6 import ACTION_SIZE, OBS_V3_SIZE
from net_v7 import load_net_any

BUNDLE = os.path.join(ROOT, "社区项目", "swb-core-main", "data", "bundle.json")
DECKS = os.path.join(V6, "decks_v6.json")
SPLITS = os.path.join(V6, "splits_v8.json")


def load_pool(pool_key):
    all_decks = json.load(open(DECKS, encoding="utf-8"))["decks"]
    by_id = {d["id"]: d for d in all_decks}
    if pool_key == "ladder_eligible":
        return [d for d in all_decks if d.get("ladder_eligible")]
    ids = json.load(open(SPLITS, encoding="utf-8"))[pool_key]
    missing = [x for x in ids if x not in by_id]
    if missing:
        raise SystemExit(f"卡池缺卡组: {missing}")
    return [by_id[x] for x in ids]


def prep_net(ckpt, dev, cache_emb=True):
    net = load_net_any(ckpt, dev)
    net.eval()
    if cache_emb and hasattr(net, "cache_card_emb_table"):
        net.cache_card_emb_table()   # 权重不变：整表缓存，避免叶子批重复算 static_proj
    return net


def make_serve_fn(net, dev, obs_buf, val_buf, logits_buf):
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    def f(n):
        x = torch.from_numpy(obs_buf[: n * OBS_V3_SIZE].reshape(n, OBS_V3_SIZE)).to(dev)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, v_pub, _ = net.forward_actor(x)
        val_buf[:n] = (0.85 * v_pub.float()).clamp(-0.85, 0.85).cpu().numpy()
        logits_buf[: n * ACTION_SIZE] = logits.float().cpu().numpy().reshape(-1)

    return f


def make_value_fn(net, dev, obs_buf, val_buf):
    """ValueOnly 回调：只跑 trunk + v_pub，跳过全部策略头与 logits 搬运。"""
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    def f(n):
        x = torch.from_numpy(obs_buf[: n * OBS_V3_SIZE].reshape(n, OBS_V3_SIZE)).to(dev)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            v_pub = net.forward_value_only(x)
        val_buf[:n] = (0.85 * v_pub.float()).clamp(-0.85, 0.85).cpu().numpy()

    return f


def make_teacher(seed, srv, burst_ids, model_id=0, pure=False, cfg=None, belief=None):
    cfg = dict(EXP if cfg is None else cfg)
    t = swb_core.Teacher(
        worlds=cfg["worlds"], beam=cfg["beam"], per_root=1, max_depth=16,
        node_cap=cfg["node_cap"], reply=True, reply_beam=3, reply_depth=10,
        reply_node_cap=200, reply_firsts=cfg["reply_firsts"],
        reply_per_first=int(cfg.get("reply_per_first", 1)),
        reply_cap=cfg["reply_cap"], lethal_budget=cfg["lethal_budget"],
        threads=1, seed=seed, reply_lethal_budget=cfg["reply_lethal_budget"],
    )
    attach_arch_belief(t)
    if belief and belief != "arch":
        # arch = 63 池贝叶斯读牌（默认）；oracle = 精确对手卡表；cheat = 连牌序都看穿
        t.set_belief(belief)
    if cfg.get("heur") or cfg.get("ephemeral") or cfg.get("extra_pp"):
        # set_heuristic 末尾会 use_heuristic() 重置评估器，必须在 set_net 之前
        h = cfg.get("heur") or (1.2, 1.8)
        t.set_heuristic(ephemeral=cfg.get("ephemeral"), extra_pp=cfg.get("extra_pp"),
                        evo_point=float(h[0]), super_evo_point=float(h[1]))
    t.set_net(srv, alpha=float(cfg["alpha"]), prior_k=0, leaf_top=0, reply_leaf_top=0,
              win_value=1.0, step_prior_k=int(cfg["step_prior_k"]),
              reply_prior_k=int(cfg["reply_prior_k"]), neural_beam=False,
              prior_beam=int(cfg["prior_beam"]), model_id=model_id)
    if cfg.get("burst") and burst_ids:
        t.set_burst_cards(burst_ids)
    if float(cfg.get("risk_lambda", 0.0)) > 0.0:
        t.set_risk_lambda(float(cfg["risk_lambda"]))
    if bool(cfg.get("reuse_consensus", False)):
        t.set_reuse_consensus(True)
    if pure:
        t.set_pure_policy(True)
    return t


def tally(results, exp_seat):
    """results: play_match 返回的 dict 列表，exp_seat 为搜索侧座位。"""
    w = l = d = 0
    turns = 0
    think = 0
    reused = 0
    decided = 0
    for r in results:
        turns += r["turns"]
        think += r["think_us"][exp_seat]
        reused += int(r["reused"][exp_seat])
        decided += int(r["decisions"][exp_seat])
        if r["winner"] is None:
            d += 1
        elif int(r["winner"]) == exp_seat:
            w += 1
        else:
            l += 1
    return w, l, d, turns, think, reused, decided


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pimc", required=True, help="搜索侧权重（model_id 0）")
    ap.add_argument("--opp", required=True, help="对手侧权重")
    ap.add_argument("--opp-mode", choices=["pure", "pimc"], default="pure")
    ap.add_argument("--pairs", type=int, default=50, help="镜像对数（总局数 = 2×pairs）")
    ap.add_argument("--pool-key", default="arena_meta_deck_ids")
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--tag", default="pimc")
    ap.add_argument("--cap", type=int, default=2048)
    ap.add_argument("--min-rows", type=int, default=64)
    ap.add_argument("--wait-us", type=int, default=2000)
    ap.add_argument("--equiv", type=int, default=0, help=">0 时只做等价性自检（N 局，1 vs 14 线程）")
    ap.add_argument("--no-cache-emb", action="store_true")
    ap.add_argument("--value-only", action="store_true",
                    help="启用 ValueOnly 专用回调（实测在 PIMC 下更慢，默认关）")
    ap.add_argument("--no-value-only", action="store_true", help="兼容旧命令行（默认已关）")
    ap.add_argument("--belief-a", choices=["arch", "oracle", "cheat"], default="arch")
    ap.add_argument("--belief-b", choices=["arch", "oracle", "cheat"], default="arch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cfg-a", default="", help="JSON 覆盖 EXP，只作用于搜索侧 A（座位 0/1 都算 A）")
    ap.add_argument("--cfg-b", default="", help="JSON 覆盖 EXP，只作用于对手侧 B")
    ap.add_argument("--decide-both", action="store_true",
                    help="A vs B 双方都搜索（默认按 --opp-mode 决定 B 是 pure 还是 pimc）")
    args = ap.parse_args()

    swb_core.load_bundle(BUNDLE)
    dev = torch.device(args.device)
    cache_emb = not args.no_cache_emb

    net0 = prep_net(args.pimc, dev, cache_emb)
    obs_buf = torch.empty(args.cap * OBS_V3_SIZE, dtype=torch.uint8, pin_memory=True).numpy()
    val_buf = torch.empty(args.cap, dtype=torch.float32, pin_memory=True).numpy()
    logits_buf = torch.empty(args.cap * ACTION_SIZE, dtype=torch.float32, pin_memory=True).numpy()
    srv = swb_core.NetServer(make_serve_fn(net0, dev, obs_buf, val_buf, logits_buf),
                            obs_buf, val_buf, logits_buf,
                            min_rows=args.min_rows, max_wait_us=args.wait_us,
                            obs_size=OBS_V3_SIZE)
    vo = bool(args.value_only) and hasattr(srv, "set_value_func")
    if vo:
        srv.set_value_func(0, make_value_fn(net0, dev, obs_buf, val_buf))
    same = os.path.abspath(args.opp) == os.path.abspath(args.pimc)
    if same:
        mid1 = 0
        net1 = net0
    else:
        net1 = prep_net(args.opp, dev, cache_emb)
        mid1 = srv.register_model(make_serve_fn(net1, dev, obs_buf, val_buf, logits_buf))
        if vo:
            srv.set_value_func(mid1, make_value_fn(net1, dev, obs_buf, val_buf))
    print(f"[pimc] server cap={args.cap} min_rows={args.min_rows} wait_us={args.wait_us} "
          f"| pimc=model{0} opp=model{mid1}"
          f" ({os.path.basename(args.opp)}, {args.opp_mode}{', 同权重' if same else ''})", flush=True)

    burst_ids = sorted(int(x) for x in build_burst()) if EXP.get("burst") else None
    pool = load_pool(args.pool_key)
    forms = sorted({d["archetype"] for d in pool})

    if args.equiv > 0:
        specs = build_eval_specs(pool, max(1, args.equiv), args.seed)
        specs = specs[: args.equiv]
        t_a = make_teacher(args.seed + 1, srv, burst_ids, 0, pure=False)          # 搜索侧 model0
        t_b = make_teacher(args.seed + 2, srv, burst_ids, mid1, pure=(args.opp_mode == "pure"))
        t0 = time.perf_counter()
        r1 = swb_core.play_match(specs, t_a, t_b, 1)
        s1 = srv.stats()
        r14 = swb_core.play_match(specs, t_a, t_b, 14)
        s14 = srv.stats()
        dt = time.perf_counter() - t0
        bad = []
        for i, (x, y) in enumerate(zip(r1, r14)):
            if (x["winner"], x["turns"], list(x["decisions"]), x["truncated"]) != \
               (y["winner"], y["turns"], list(y["decisions"]), y["truncated"]):
                bad.append({"game": i, "t1": [x["winner"], x["turns"], list(x["decisions"])],
                            "t14": [y["winner"], y["turns"], list(y["decisions"])]})
        print(f"[equiv] {len(specs)} 局 ×2（threads=1 vs threads=14）| 不一致 {len(bad)} 局 | {dt:.1f}s")
        print(f"[equiv] stats t1={dict(s1)} t14={dict(s14)}")
        for b in bad[:5]:
            print("  MISMATCH", b)
        out = {"mode": "equiv", "games": len(specs), "mismatch": bad,
               "stats_t1": dict(s1), "stats_t14": dict(s14), "seconds": round(dt, 1)}
        os.makedirs(os.path.join(V6, "logs"), exist_ok=True)
        json.dump(out, open(os.path.join(V6, "logs", "bench_pimc_equiv.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
        return

    specs = build_eval_specs(pool, args.pairs, args.seed)
    cfg_a = dict(EXP)
    cfg_b = dict(EXP)
    if args.cfg_a:
        cfg_a.update(json.loads(args.cfg_a))
    if args.cfg_b:
        cfg_b.update(json.loads(args.cfg_b))
    diff = {k: [cfg_b.get(k), cfg_a.get(k)] for k in set(cfg_a) | set(cfg_b)
            if cfg_a.get(k) != cfg_b.get(k)}
    print(f"[pimc] cfg A={json.dumps({k: cfg_a.get(k) for k in diff}, ensure_ascii=False)} "
          f"B={json.dumps({k: cfg_b.get(k) for k in diff}, ensure_ascii=False)}", flush=True)
    t_a = make_teacher(args.seed + 1, srv, burst_ids, 0, pure=False, cfg=cfg_a,
                       belief=args.belief_a)   # A，座位 0
    t_b = make_teacher(args.seed + 2, srv, burst_ids, mid1, pure=(args.opp_mode == "pure"),
                       cfg=cfg_b, belief=args.belief_b)
    print(f"[pimc] 搜索侧 {os.path.basename(args.pimc)} | 对手 {os.path.basename(args.opp)} "
          f"({args.opp_mode}) | 卡池 {args.pool_key} {len(pool)} 套/{len(forms)} 形态 | "
          f"{len(specs) * 2} 局 / threads={args.threads}", flush=True)

    t0 = time.perf_counter()
    r_seat0 = swb_core.play_match(specs, t_a, t_b, args.threads)   # 搜索侧坐 0
    r_seat1 = swb_core.play_match(specs, t_b, t_a, args.threads)   # 搜索侧坐 1（同卡组同 seed）
    wall = time.perf_counter() - t0
    st = srv.stats()

    w0, l0, d0, t0_sum, think0, re0, de0 = tally(r_seat0, 0)
    w1, l1, d1, t1_sum, think1, re1, de1 = tally(r_seat1, 1)
    _, _, _, _, _, rb0, db0 = tally(r_seat0, 1)
    _, _, _, _, _, rb1, db1 = tally(r_seat1, 0)
    n = len(r_seat0) + len(r_seat1)
    wins, losses, draws = w0 + w1, l0 + l1, d0 + d1
    fg, fw = 0, 0
    sg, sw = 0, 0
    for res, seat in ((r_seat0, 0), (r_seat1, 1)):
        for i, r in enumerate(res):
            first = int(specs[i][5])
            win = (r["winner"] is not None) and int(r["winner"]) == seat
            if first == seat:
                fg += 1
                fw += int(win)
            else:
                sg += 1
                sw += int(win)
    turns = t0_sum + t1_sum
    # 形态 × 先/后手切片：搜索侧每局实际使用的卡组 = 座位0局取 deck_a、座位1局取 deck_b
    arch_of = {tuple(d["card_ids"]): d.get("archetype", d["id"]) for d in pool}
    slices = {}
    for res, seat, di in ((r_seat0, 0, 0), (r_seat1, 1, 2)):
        for i, r in enumerate(res):
            arch = arch_of.get(tuple(specs[i][di]), "?")
            first = int(specs[i][5])
            win = (r["winner"] is not None) and int(r["winner"]) == seat
            e = slices.setdefault(arch, [0, 0, 0, 0, 0, 0])
            e[0] += int(win)
            e[1] += 1
            if first == seat:
                e[2] += int(win)
                e[3] += 1
            else:
                e[4] += int(win)
                e[5] += 1
    pairs_dist = {"2-0": 0, "1-1": 0, "0-2": 0, "draw": 0}
    for i in range(len(specs)):
        got, draw = 0, False
        for res, seat in ((r_seat0, 0), (r_seat1, 1)):
            r = res[i]
            if r["winner"] is None:
                draw = True
            elif int(r["winner"]) == seat:
                got += 1
        pairs_dist["draw" if draw else f"{got}-{2 - got}"] += 1
    slice_out = {k: {"win_rate": round(v[0] / max(v[1], 1) * 100, 1), "games": v[1],
                     "first": [v[2], v[3]], "second": [v[4], v[5]]}
                 for k, v in sorted(slices.items())}
    out = {
        "pimc": os.path.basename(args.pimc), "opp": os.path.basename(args.opp),
        "opp_mode": args.opp_mode, "same_weights": same,
        "pool_key": args.pool_key, "pool_decks": len(pool), "pool_forms": forms,
        "games": n, "pairs": args.pairs, "threads": args.threads, "seed": args.seed,
        "wins": wins, "losses": losses, "draws": draws,
        "win_rate": round(wins / n * 100, 2),
        "first_win_rate": round(fw / max(fg, 1) * 100, 2),
        "second_win_rate": round(sw / max(sg, 1) * 100, 2),
        "first_games": fg, "second_games": sg,
        "avg_turns": round(turns / n, 2),
        "avg_sec_per_game": round(wall / n, 2),
        "games_per_sec": round(n / wall, 4),
        "wall_sec": round(wall, 1),
        "think_sec_total": round((think0 + think1) / 1e6, 1),
        "reuse_a": int(re0 + re1), "decisions_a": int(de0 + de1),
        "reuse_rate_a": round((re0 + re1) / max(de0 + de1, 1) * 100, 2),
        "reuse_b": int(rb0 + rb1), "decisions_b": int(db0 + db1),
        "reuse_rate_b": round((rb0 + rb1) / max(db0 + db1, 1) * 100, 2),
        "cfg_a": cfg_a, "cfg_b": cfg_b, "cfg_diff": diff,
        "belief_a": args.belief_a, "belief_b": args.belief_b,
        "slices": slice_out, "pairs_dist": pairs_dist,
        "server_stats": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dict(st).items()},
        "exp": EXP,
    }
    os.makedirs(os.path.join(V6, "logs"), exist_ok=True)
    path = os.path.join(V6, "logs", f"bench_pimc_{args.tag}.json")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"[pimc] {out['pimc']}+PIMC vs {out['opp']}({out['opp_mode']}): "
          f"{wins}W-{losses}L-{draws}D = {out['win_rate']}% "
          f"(先手 {out['first_win_rate']}% [{fg}] / 后手 {out['second_win_rate']}% [{sg}])")
    print(f"[pimc] 平均 {out['avg_turns']} 回合 | 墙钟 {out['wall_sec']}s | "
          f"{out['games_per_sec']} 局/s（{out['avg_sec_per_game']} s/局 摊薄）")
    print(f"[pimc] server stats: {out['server_stats']}")
    print(f"[pimc] 复用 A {out['reuse_a']}/{out['decisions_a']} ({out['reuse_rate_a']}%) | "
          f"B {out['reuse_b']}/{out['decisions_b']} ({out['reuse_rate_b']}%)")
    print(f"[pimc] 配对分布 2-0 {pairs_dist['2-0']} / 1-1 {pairs_dist['1-1']} / "
          f"0-2 {pairs_dist['0-2']} / 和棋 {pairs_dist['draw']}")
    print("[pimc] 形态切片（胜率/局数 | 先手 胜/局 | 后手 胜/局）")
    for k, v in slice_out.items():
        print(f"[pimc]   {k:<8} {v['win_rate']:>5}% [{v['games']:>3}]  "
              f"先 {v['first'][0]:>3}/{v['first'][1]:<3} 后 {v['second'][0]:>3}/{v['second'][1]:<3}")
    print(f"[pimc] 结果写入 {path}")


if __name__ == "__main__":
    main()