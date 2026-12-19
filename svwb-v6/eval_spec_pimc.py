# -*- coding: utf-8 -*-
"""v8_lapin_s1 训后强制 PIMC 门控与三套兔子教终极选秀（输出 logs/v8_lapin_s1_gate.md）。"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch

V6 = pathlib.Path(__file__).resolve().parent
if str(V6) not in sys.path:
    sys.path.insert(0, str(V6))

import swb_core
from bench_ab_search import EXP
from bench_pimc_v8 import BUNDLE, make_serve_fn, make_teacher, prep_net
from burst_cards import build_burst
from eval_heldout import get_heldout
from eval_v7_gate import value_calibration
from net_v6 import ACTION_SIZE, OBS_V3_SIZE


def wilson_ci95(wins: float, n: int) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = 1.96
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-ckpt", default="models/v8_lapin_s1.pt")
    ap.add_argument("--base-ckpt", default="models/v8_long_6h.pt")
    ap.add_argument("--pool-json", default="data/arena_spec_pool.json")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out-md", default="logs/v8_lapin_s1_gate.md")
    ap.add_argument("--skip-gate2", action="store_true")
    args = ap.parse_args()

    swb_core.load_bundle(BUNDLE)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pool = json.loads((V6 / args.pool_json).read_text(encoding="utf-8"))
    hero_decks = pool["hero_decks"]
    opp_decks = pool["opp_decks"]
    hero_by_id = {d["id"]: d for d in hero_decks}

    new_path = str((V6 / args.new_ckpt) if not os.path.isabs(args.new_ckpt) else args.new_ckpt)
    base_path = str((V6 / args.base_ckpt) if not os.path.isabs(args.base_ckpt) else args.base_ckpt)
    new_label = os.path.basename(new_path)
    base_label = os.path.basename(base_path)
    new_short = os.path.splitext(new_label)[0]
    base_short = os.path.splitext(base_label)[0]
    net_new = prep_net(new_path, dev, cache_emb=True)
    net_base = prep_net(base_path, dev, cache_emb=True)

    cap = 4096
    obs_buf = torch.empty(cap * OBS_V3_SIZE, dtype=torch.uint8, pin_memory=True).numpy()
    val_buf = torch.empty(cap, dtype=torch.float32, pin_memory=True).numpy()
    logits_buf = torch.empty(cap * ACTION_SIZE, dtype=torch.float32, pin_memory=True).numpy()
    srv = swb_core.NetServer(
        make_serve_fn(net_new, dev, obs_buf, val_buf, logits_buf),
        obs_buf, val_buf, logits_buf, min_rows=512, max_wait_us=3500, obs_size=OBS_V3_SIZE,
    )
    mid_base = srv.register_model(make_serve_fn(net_base, dev, obs_buf, val_buf, logits_buf))
    burst_ids = sorted(int(x) for x in build_burst()) if EXP.get("burst") else None

    t_new = make_teacher(args.seed + 1, srv, burst_ids, model_id=0, pure=False)
    t_base = make_teacher(args.seed + 2, srv, burst_ids, model_id=mid_base, pure=False)
    t_new_pure = make_teacher(args.seed + 3, srv, burst_ids, model_id=0, pure=True)
    t_base_pure = make_teacher(args.seed + 4, srv, burst_ids, model_id=mid_base, pure=True)

    # ---- 构造门控 1 的 100 对 (hero vs opp) 配对 ----
    # 按 0.40 / 0.40 / 0.20 配比分配 100 对主角卡组，对手 25 套各 4 场
    hw = [float(d.get("weight", 1.0)) for d in hero_decks]
    hw_s = sum(hw)
    counts = [round(100 * w / hw_s) for w in hw]
    counts[0] += 100 - sum(counts)
    hero_seq = []
    for d, n_c in zip(hero_decks, counts):
        hero_seq.extend([d] * n_c)
    rng = random.Random(args.seed)
    rng.shuffle(hero_seq)

    opp_seq = (opp_decks * ((100 // len(opp_decks)) + 1))[:100]
    specs_g1 = []
    pair_arch = []
    for i in range(100):
        hd = hero_seq[i]
        od = opp_seq[i]
        specs_g1.append((
            list(hd["card_ids"]), int(hd["class_id"]),
            list(od["card_ids"]), int(od["class_id"]),
            args.seed + 1000 + i, i % 2,
        ))
        pair_arch.append(str(od.get("archetype") or od["id"]))

    # ================================================================ 门控 1
    print(f"[gate1] Running 200-game symmetric PIMC mirror: {new_short} vs {base_short} ...", flush=True)
    t0 = time.perf_counter()
    r0 = swb_core.play_match(specs_g1, t_new, t_base, args.threads)   # new 执 seat 0 (hero)
    r1 = swb_core.play_match(specs_g1, t_base, t_new, args.threads)   # new 执 seat 1 (opp)
    dt_g1 = time.perf_counter() - t0

    g1_w = g1_l = g1_d = 0
    g1_fw = g1_fg = g1_sw = g1_sg = 0
    base_fw = base_fg = base_sw = base_sg = 0
    p20 = p11 = p02 = 0
    arch_slice = defaultdict(lambda: [0, 0, 0, 0])  # [new_w, games, base_w, games]

    for i in range(100):
        first = int(specs_g1[i][5])
        w_a = r0[i]["winner"]
        w_b = r1[i]["winner"]
        nw_a = 1 if w_a == 0 else (0.5 if w_a is None else 0)
        nw_b = 1 if w_b == 1 else (0.5 if w_b is None else 0)
        bw_a = 1 - nw_a
        bw_b = 1 - nw_b

        for win_flag, draw_flag in ((w_a == 0, w_a is None), (w_b == 1, w_b is None)):
            if draw_flag:
                g1_d += 1
            elif win_flag:
                g1_w += 1
            else:
                g1_l += 1

        # A 局：new 坐 seat 0 (hero)，first==0 时 new 先手
        if first == 0:
            g1_fg += 1; g1_fw += nw_a
            base_sg += 1; base_sw += bw_a
        else:
            g1_sg += 1; g1_sw += nw_a
            base_fg += 1; base_fw += bw_a
        # B 局：new 坐 seat 1 (opp)，first==1 时 new 先手
        if first == 1:
            g1_fg += 1; g1_fw += nw_b
            base_sg += 1; base_sw += bw_b
        else:
            g1_sg += 1; g1_sw += nw_b
            base_fg += 1; base_fw += bw_b

        s_pair = nw_a + nw_b
        if s_pair == 2:
            p20 += 1
        elif s_pair == 0:
            p02 += 1
        else:
            p11 += 1

        # 主角对阵切片（完全对称：A 局 new 执主角 vs opp_a，B 局 base 执主角 vs opp_a）
        opp_a = pair_arch[i]
        arch_slice[opp_a][0] += nw_a; arch_slice[opp_a][1] += 1
        arch_slice[opp_a][2] += bw_b; arch_slice[opp_a][3] += 1

    g1_wr = (g1_w + 0.5 * g1_d) / 200.0 * 100.0
    ci_lo, ci_hi = wilson_ci95(g1_w + 0.5 * g1_d, 200)
    g1_fwr = g1_fw / max(g1_fg, 1) * 100.0
    g1_swr = g1_sw / max(g1_sg, 1) * 100.0
    b_fwr = base_fw / max(base_fg, 1) * 100.0
    b_swr = base_sw / max(base_sg, 1) * 100.0
    gate1_pass = (g1_wr >= 55.0) and (g1_swr >= b_swr)
    print(f"[gate1] {g1_w}-{g1_l}-{g1_d} ({g1_wr:.1f}%, 95% CI [{ci_lo:.1f}%, {ci_hi:.1f}%]) | "
          f"new先={g1_fwr:.1f}% 后={g1_swr:.1f}% vs base先={b_fwr:.1f}% 后={b_swr:.1f}% | "
          f"pairs 2-0={p20} 1-1={p11} 0-2={p02} | pass={gate1_pass} ({dt_g1:.1f}s)", flush=True)

    # ================================================================ 门控 2
    n_opp = len(opp_decks)
    final_ids = ["community_50", "arena_bishop_13", "arena_bishop_15"]
    g2_rows = []
    dt_g2 = 0.0
    if args.skip_gate2:
        print("[gate2] Skipped (--skip-gate2).", flush=True)
    else:
        print(f"[gate2] Running {len(final_ids) * 2 * n_opp}-game 3-hero PIMC final ({new_short} vs {n_opp} opp_decks, {n_opp}F+{n_opp}S each) ...", flush=True)
        t1 = time.perf_counter()
        for hi, hid in enumerate(final_ids):
            hd = hero_by_id[hid]
            specs_f, specs_s = [], []
            for oi, od in enumerate(opp_decks):
                seed = args.seed + 5000 + oi
                specs_f.append((list(hd["card_ids"]), int(hd["class_id"]), list(od["card_ids"]), int(od["class_id"]), seed, 0))
                specs_s.append((list(hd["card_ids"]), int(hd["class_id"]), list(od["card_ids"]), int(od["class_id"]), seed, 1))
            rf = swb_core.play_match(specs_f, t_new, t_new, args.threads)
            rs = swb_core.play_match(specs_s, t_new, t_new, args.threads)
            fw = sum(1 for r in rf if r["winner"] == 0)
            sw = sum(1 for r in rs if r["winner"] == 0)
            tot_w = fw + sw
            n = len(rf) + len(rs)
            by_arch = defaultdict(lambda: [0, 0])
            for oi, od in enumerate(opp_decks):
                a = str(od.get("archetype") or "?")
                by_arch[a][0] += int(rf[oi]["winner"] == 0) + int(rs[oi]["winner"] == 0)
                by_arch[a][1] += 2
            row = {
                "id": hid, "name": hd["name"],
                "wins": tot_w, "games": n, "wr": round(tot_w / n * 100.0, 1),
                "f_wr": round(fw / float(n_opp) * 100.0, 1), "s_wr": round(sw / float(n_opp) * 100.0, 1),
                "fw": fw, "sw": sw, "fn": n_opp, "sn": n_opp,
                "by_arch": {k: list(v) for k, v in sorted(by_arch.items())},
            }
            g2_rows.append(row)
            print(f"  {hid:<16} ({hd['name']}) -> {tot_w}/{n} ({row['wr']}%) | 先 {fw}/{n_opp} ({row['f_wr']}%) 后 {sw}/{n_opp} ({row['s_wr']}%)", flush=True)
        dt_g2 = time.perf_counter() - t1

    # ================================================================ 门控 3
    print("[gate3] Running 200-game pure-policy mirror & heldout calibration ...", flush=True)
    t2 = time.perf_counter()
    p0 = swb_core.play_match(specs_g1, t_new_pure, t_base_pure, args.threads)
    p1 = swb_core.play_match(specs_g1, t_base_pure, t_new_pure, args.threads)
    pw = sum(1 for r in p0 if r["winner"] == 0) + sum(1 for r in p1 if r["winner"] == 1)
    pl = sum(1 for r in p0 if r["winner"] == 1) + sum(1 for r in p1 if r["winner"] == 0)
    pd = 200 - pw - pl
    pfw = sum(1 for i, r in enumerate(p0) if specs_g1[i][5] == 0 and r["winner"] == 0) + \
          sum(1 for i, r in enumerate(p1) if specs_g1[i][5] == 1 and r["winner"] == 1)
    pfg = sum(1 for s in specs_g1 if s[5] == 0) + sum(1 for s in specs_g1 if s[5] == 1)
    psw = sum(1 for i, r in enumerate(p0) if specs_g1[i][5] == 1 and r["winner"] == 0) + \
          sum(1 for i, r in enumerate(p1) if specs_g1[i][5] == 0 and r["winner"] == 1)
    psg = 200 - pfg
    p_wr = (pw + 0.5 * pd) / 200.0 * 100.0

    # Heldout v_pub calibration
    h_obs, h_out = get_heldout(dev)
    held_rows = []
    for lbl, nobj in ((new_label, net_new), (base_label, net_base)):
        mse, mae = value_calibration(nobj, dev, h_obs, h_out)
        preds = []
        with torch.no_grad():
            for s0 in range(0, h_obs.shape[0], 4096):
                x = torch.from_numpy(h_obs[s0:s0 + 4096]).to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    _, vp, _ = nobj.forward_actor(x)
                preds.append(vp.float().cpu().numpy())
        p_arr = np.concatenate(preds)
        held_rows.append({"name": lbl, "mse": round(mse, 4), "mae": round(mae, 4), "pred_std": round(float(p_arr.std()), 4)})
        print(f"  [heldout] {lbl}: mse={mse:.4f} mae={mae:.4f} pred_std={p_arr.std():.4f}", flush=True)
    dt_g3 = time.perf_counter() - t2

    # ================================================================ 写报告
    lines = [
        f"# {new_short} vs {base_short} PIMC 严门控报告",
        "",
        f"- **新权重**：`{new_label}`",
        f"- **基线权重**：`{base_label}`",
        f"- **测试卡池**：`{args.pool_json}`（{len(hero_decks)} 套主角兔子教 × {n_opp} 套前排对手）",
        f"- **搜索口径**：`Stage 0 EXP`（`worlds=4, beam=16, alpha=0.95, heur=(1.2,1.8), burst=True`）",
        "",
        f"## 一、门控 1：200 局真对称 PIMC 镜像（`{new_short}` vs `{base_short}`）",
        "",
        f"| 指标 | 新权重 `{new_short}` | 基线 `{base_short}` | 门控要求 |",
        "|---|---:|---:|---|",
        f"| 总胜负平 / 胜率 | **{g1_w}-{g1_l}-{g1_d} ({g1_wr:.1f}%)** | {g1_l}-{g1_w}-{g1_d} ({100.0 - g1_wr:.1f}%) | ≥ 55.0% |",
        f"| 95% Wilson CI | **[{ci_lo:.1f}%, {ci_hi:.1f}%]** | — | — |",
        f"| 先手胜率 | **{g1_fwr:.1f}%** ({g1_fw:.0f}/{g1_fg}) | {b_fwr:.1f}% ({base_fw:.0f}/{base_fg}) | — |",
        f"| 后手胜率 | **{g1_swr:.1f}%** ({g1_sw:.0f}/{g1_sg}) | {b_swr:.1f}% ({base_sw:.0f}/{base_sg}) | 不低于基线后手 |",
        f"| 对局配对（2-0 / 1-1 / 0-2） | **{p20} / {p11} / {p02}** | {p02} / {p11} / {p20} | 耗时 {dt_g1:.1f}s |",
        f"| **门控结论** | **{'通过 PASS' if gate1_pass else '未通过 FAIL'}** | — | — |",
        "",
        "### 主角（兔子教）对阵各对手形态切片（A 局新权重执主角 vs B 局基线执主角，同卡组同先手）",
        "",
        "| 对手形态 | 新权重胜率（胜/局） | 基线胜率（胜/局） | 差值 |",
        "|---|---:|---:|---:|",
    ]
    for a in sorted(arch_slice, key=lambda k: -arch_slice[k][1]):
        nw, ng, bw, bg = arch_slice[a]
        nwr = nw / max(ng, 1) * 100.0
        bwr = bw / max(bg, 1) * 100.0
        lines.append(f"| {a} | {nwr:.1f}% ({nw:.1f}/{ng}) | {bwr:.1f}% ({bw:.1f}/{bg}) | {nwr - bwr:+.1f}% |")

    if args.skip_gate2:
        lines += [
            "",
            "## 二、门控 2：三套兔子教构筑公平决赛",
            "",
            "- 已按 `--skip-gate2` 跳过。",
        ]
    else:
        lines += [
            "",
            f"## 二、门控 2：三套兔子教构筑公平决赛（{2 * n_opp * len(final_ids)} 局 PIMC，均用 `{new_short}` 对全部 {n_opp} 套对手各先1后1）",
            "",
            f"耗时：{dt_g2:.1f}s",
            "",
            "| 排名 | 构筑 ID（名称） | 总胜率（胜/局） | 先手胜率 | 后手胜率 | vs 节奏妖 | vs 中速梦 | vs 疾驰龙 | vs 人灭鱼 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        g2_sorted = sorted(g2_rows, key=lambda r: -r["wr"])
        for rk, r in enumerate(g2_sorted, 1):
            ba = r["by_arch"]
            def _sl(k):
                v = ba.get(k, [0, 0])
                return f"{v[0]}/{v[1]} ({v[0]/max(v[1],1)*100:.0f}%)" if v[1] else "-"
            lines.append(
                f"| {rk} | `{r['id']}` ({r['name']}) | **{r['wr']:.1f}% ({r['wins']}/{r['games']})** | "
                f"{r['f_wr']:.1f}% ({r['fw']}/{r['fn']}) | {r['s_wr']:.1f}% ({r['sw']}/{r['sn']}) | "
                f"{_sl('节奏妖')} | {_sl('中速梦')} | {_sl('疾驰龙')} | {_sl('人灭鱼')} |"
            )

        lines += [
            "",
            "### 门控 2 全形态明细",
            "",
            "| 构筑 ID | 全形态胜/局明细 |",
            "|---|---|",
        ]
        for r in g2_sorted:
            detail = ", ".join(f"{k}:{v[0]}/{v[1]}" for k, v in r["by_arch"].items())
            lines.append(f"| `{r['id']}` | {detail} |")

    lines += [
        "",
        "## 三、门控 3：纯神经对照（200 局）与旧留出集 `v_pub` 健康度",
        "",
        f"- **纯神经 200 局镜像（`{new_short}` vs `{base_short}`）**：`{pw}-{pl}-{pd}`（**{p_wr:.1f}%**，先手 `{pfw/max(pfg,1)*100:.1f}%`，后手 `{psw/max(psg,1)*100:.1f}%`，耗时 {dt_g3:.1f}s）",
        "",
        "| 模型 | `v7_heldout_cache` MSE | MAE | `pred_std` |",
        "|---|---:|---:|---:|",
    ]
    for hr in held_rows:
        lines.append(f"| `{hr['name']}` | {hr['mse']:.4f} | {hr['mae']:.4f} | {hr['pred_std']:.4f} |")

    out_path = V6 / args.out_md
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[gate] Saved report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
