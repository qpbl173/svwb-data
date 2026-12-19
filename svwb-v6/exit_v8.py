# -*- coding: utf-8 -*-
"""ExIt 产谱（gen）与双方案精调（train）。

与旧 `distill_v8.py` 完全独立：那里是 v7→v8 蒸馏 + 换牌专项，这里只做
「v8_long_6h + Stage 0 EXP 搜索」自产谱 → 价值校准 / 完整 ExIt 两条线。

用法：
  python exit_v8.py gen --target 140000 --max-gen-sec 5400 --chunk 64 --threads 20
  python exit_v8.py train --val-only-out models/v8_exit_r1_val.pt \
                          --full-out models/v8_exit_r1_full.pt
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

V6 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(V6)
if V6 not in sys.path:
    sys.path.insert(0, V6)

import swb_core
from net_v6 import ACTION_SIZE, OBS_V3_SIZE
from net_v7 import load_net_any
from net_v8 import ORACLE_SIZE, decode_obs_v8, decode_oracle_v8, threat_from_bytes_v8, V8_ARCH
from bench_pimc_v8 import (BUNDLE, EXP, SPLITS, build_burst, load_pool, make_serve_fn, make_value_fn,
                           make_teacher, prep_net)

DATA_DIR = os.path.join(ROOT, "data")
NPZ = os.path.join(DATA_DIR, "v8_exit_r1.npz")
TEACHER = "models/v8_long_6h.pt"
INIT = "models/v8_long_6h.pt"

KEYS = ("obs_v3", "oracle", "mask", "q", "q_mask", "action", "outcome", "value", "turn", "seat", "game")


def _save(acc, partial=False):
    data = {k: np.concatenate(v) for k, v in acc.items() if v}
    if not data:
        return None
    n = data["action"].shape[0]
    data["obs_v3"] = data["obs_v3"].reshape(n, OBS_V3_SIZE)
    data["oracle"] = data["oracle"].reshape(n, ORACLE_SIZE)
    for k in ("mask", "q", "q_mask"):
        data[k] = data[k].reshape(n, ACTION_SIZE)
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez_compressed(NPZ, **data)
    if partial:
        print(f"[gen] 检查点 {n} 样本 → {os.path.basename(NPZ)}", flush=True)
    return data


def cmd_gen(args):
    dev = torch.device(args.device)
    swb_core.load_bundle(BUNDLE)
    pool = load_pool(args.pool_key)
    rng = random.Random(args.seed)
    net = prep_net(TEACHER, dev, cache_emb=True)

    obs_buf = torch.empty(args.cap * OBS_V3_SIZE, dtype=torch.uint8, pin_memory=True).numpy()
    val_buf = torch.empty(args.cap, dtype=torch.float32, pin_memory=True).numpy()
    logits_buf = torch.empty(args.cap * ACTION_SIZE, dtype=torch.float32, pin_memory=True).numpy()
    srv = swb_core.NetServer(make_serve_fn(net, dev, obs_buf, val_buf, logits_buf),
                             obs_buf, val_buf, logits_buf,
                             min_rows=args.min_rows, max_wait_us=args.wait_us, obs_size=OBS_V3_SIZE)
    srv.set_value_func(0, make_value_fn(net, dev, obs_buf, val_buf))
    burst_ids = sorted(int(x) for x in build_burst()) if EXP.get("burst") else None
    teachers = [make_teacher(args.seed + 1, srv, burst_ids, 0), make_teacher(args.seed + 2, srv, burst_ids, 0)]
    print(f"[gen] 教师 {os.path.basename(TEACHER)} | 卡池 {args.pool_key} {len(pool)} 套 | "
          f"threads={args.threads} cap={args.cap} min_rows={args.min_rows} wait_us={args.wait_us}", flush=True)

    acc = {k: [] for k in KEYS}
    got = 0
    games = 0
    rounds = 0
    t0 = time.time()
    while got < args.target:
        if args.max_gen_sec and (time.time() - t0) > args.max_gen_sec:
            print(f"[gen] 触达时间上限 {args.max_gen_sec}s，收尾")
            break
        rounds += 1
        specs = []
        for _ in range(args.chunk):
            a, b = rng.choice(pool), rng.choice(pool)
            specs.append((list(a["card_ids"]), int(a["class_id"]), list(b["card_ids"]), int(b["class_id"]),
                          rng.randrange(1 << 30), rng.randrange(2)))
        t1 = time.time()
        b = swb_core.generate(specs, teachers, args.threads, args.seed + rounds, False)
        dt = time.time() - t1
        n = int(b["n"])
        for k in acc:
            acc[k].append(np.asarray(b[k]))
        got += n
        games += len(specs)
        errs = sum(1 for r in b["results"] if r[3] is not None)
        trunc = sum(1 for r in b["results"] if r[1])
        print(f"[gen] round {rounds}: {len(specs)} 局 → {n} 样本 | {dt:.1f}s "
              f"({n / max(dt, 1e-6):.1f} samp/s, {len(specs) / max(dt, 1e-6):.2f} 局/s) | "
              f"累计 {got} / {games} 局 | err={errs} trunc={trunc}", flush=True)
        if n == 0:
            print("[gen] 本轮零样本，终止")
            break
        if rounds % 5 == 0:
            _save(acc, partial=True)

    if got == 0:
        raise SystemExit("没有采到样本")
    data = _save(acc)
    dt = time.time() - t0
    st = dict(srv.stats())
    outs = data["outcome"]
    print(f"[gen] 保存 {NPZ}: {got} 样本 | {games} 局 | 总耗时 {dt / 60:.1f} min | "
          f"{got / dt:.2f} samp/s | {games / dt:.2f} 局/s", flush=True)
    print(f"[gen] server: calls={st['calls']} rows={st['rows']} unique={st['unique_rows']} "
          f"去重率={st['dedup_rate'] * 100:.1f}% mean_rows={st['mean_rows']:.1f} "
          f"mean_unique={st['mean_unique_rows']:.1f} max_rows={st['max_rows']}", flush=True)
    print(f"[gen] outcome: +1 {int((outs > 0).sum())} / -1 {int((outs < 0).sum())} / 0 {int((outs == 0).sum())}"
          f" | best_q mean={float(data['value'].mean()):.4f} std={float(data['value'].std()):.4f}"
          f" | 平均回合 {float(data['turn'].mean()):.1f}", flush=True)
    return data


# ------------------------------------------------------------------ train
def _masked_logits(logits, mask):
    return logits + (1.0 - mask) * -1e4


def _global_game_ids(games):
    """datagen 的 `game` 是批内编号（每轮 0..chunk-1），这里按「编号回绕」还原全局局号，
    否则跨轮的同号局会被当成同一局，train/val 切分会漏数据。"""
    g = games.astype(np.int64)
    gid = np.empty_like(g)
    base, rnd, prev = 0, 0, -1
    for i in range(g.shape[0]):
        v = int(g[i])
        if v < prev:
            rnd += 1
            base = rnd * 1000
        gid[i] = base + v
        prev = v
    return gid


def _load_npz(path=None):
    z = np.load(path or NPZ)
    return {k: z[k] for k in z.files}


def _v_targets(d):
    best = d["value"].astype(np.float32)
    v_q = np.clip(best / 0.85, -1.0, 1.0)
    v_tgt = 0.65 * d["outcome"].astype(np.float32) + 0.35 * v_q
    return v_q.astype(np.float32), v_tgt.astype(np.float32)


@torch.no_grad()
def _eval_split(net, d, idx, dev, use_bf16, bs=2048):
    net.eval()
    v_q, v_tgt = _v_targets(d)
    se, n, top1, n_pol, pstd = 0.0, 0, 0.0, 0, []
    for s in range(0, len(idx), bs):
        ii = idx[s:s + bs]
        obs = torch.from_numpy(d["obs_v3"][ii]).float().to(dev)
        mask = torch.from_numpy(d["mask"][ii]).float().to(dev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, v_pub, _ = net.forward_actor(obs)
        v = v_pub.float()
        se += float(((v - torch.from_numpy(v_tgt[ii]).to(dev)) ** 2).sum())
        n += len(ii)
        pstd.append(v.cpu())
        arg = _masked_logits(logits.float(), mask).argmax(-1)
        top1 += int((arg == torch.from_numpy(d["action"][ii].astype(np.int64)).to(dev)).sum())
        n_pol += len(ii)
    pstd = torch.cat(pstd)
    return se / max(n, 1), top1 / max(n_pol, 1), float(pstd.std()), float(pstd.mean())


def _freeze_except(net, keep):
    for name, p in net.named_parameters():
        p.requires_grad_(any(name.startswith(k) for k in keep))


def _ckpt(net, path, step, extra=None):
    payload = {"model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
               "arch": V8_ARCH, "card_id_table": net.card_id_table, "step": step}
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    print(f"[train] 保存 {path}", flush=True)


def cmd_train(args):
    dev = torch.device(args.device)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    d = _load_npz(args.npz)
    n = int(d["action"].shape[0])
    games = _global_game_ids(d["game"])
    ug = np.unique(games)
    rs = np.random.RandomState(args.seed)
    rs.shuffle(ug)
    n_val_g = max(1, int(round(len(ug) * 0.10)))
    val_g = set(ug[:n_val_g].tolist())
    mask_val = np.isin(games, list(val_g))
    idx_val = np.flatnonzero(mask_val)
    idx_tr = np.flatnonzero(~mask_val)
    print(f"[train] 样本 {n}（{len(ug)} 局）| 验 {len(idx_val)} 样本 / {n_val_g} 局 | 训 {len(idx_tr)}", flush=True)

    v_q, v_tgt = _v_targets(d)
    print(f"[train] v_tgt: mean={v_tgt.mean():.4f} std={v_tgt.std():.4f} | best_q mean={d['value'].mean():.4f} "
          f"| outcome 均值 {d['outcome'].mean():.3f}", flush=True)

    net = load_net_any(INIT, dev)
    net.res_drop_p = 0.0
    base = _eval_split(net, d, idx_val, dev, use_bf16)
    print(f"[train] 基线 v8_long_6h: 验 MSE={base[0]:.5f} Top1={base[1] * 100:.2f}% "
          f"pred_std={base[2]:.4f} pred_mean={base[3]:.4f}", flush=True)

    # ---------------- 方案 1：只训 v_pub_head
    val = load_net_any(INIT, dev)
    val.res_drop_p = 0.0
    _freeze_except(val, ("v_pub_head.",))
    params = [p for p in val.parameters() if p.requires_grad]
    print(f"[val] 可训练参数 {sum(p.numel() for p in params):,}（仅 v_pub_head）", flush=True)
    bs, ep = args.bs, args.ep_val
    steps = max(1, len(idx_tr) // bs)
    opt = torch.optim.AdamW(params, lr=args.lr_val, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * ep, eta_min=args.lr_val / 10)
    best = (1e9, None)
    for e in range(ep):
        val.train()
        perm = np.random.RandomState(args.seed + e).permutation(len(idx_tr))
        order = idx_tr[perm]
        agg = 0.0
        nb = 0
        for s in range(0, len(order) - bs + 1, bs):
            ii = order[s:s + bs]
            obs = torch.from_numpy(d["obs_v3"][ii]).float().to(dev)
            tgt = torch.from_numpy(v_tgt[ii]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, v_pub, _ = val.forward_actor(obs)
            loss = F.mse_loss(v_pub.float(), tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            agg += float(loss.detach())
            nb += 1
        m = _eval_split(val, d, idx_val, dev, use_bf16)
        print(f"[val] ep{e}: train_mse={agg / max(nb, 1):.5f} | 验 MSE={m[0]:.5f} std={m[2]:.4f} "
              f"mean={m[3]:.4f} | lr={sched.get_last_lr()[0]:.2e}", flush=True)
        if m[0] < best[0]:
            best = (m[0], {k: v.detach().cpu().clone() for k, v in val.state_dict().items()})
    if best[1] is not None:
        val.load_state_dict(best[1])
    m = _eval_split(val, d, idx_val, dev, use_bf16)
    print(f"[val] 最优: 验 MSE={m[0]:.5f}（基线 {base[0]:.5f}，Δ={m[0] - base[0]:+.5f}） "
          f"pred_std={m[2]:.4f} | 策略 Top1 应保持不变={m[1] * 100:.2f}%", flush=True)
    _ckpt(val, args.val_only_out, step=int(d["turn"].shape[0]),
          extra={"exit": "val_only", "val_mse": m[0], "base_mse": base[0]})

    # ---------------- 方案 2：完整 ExIt
    full = load_net_any(INIT, dev)
    full.res_drop_p = 0.0
    ref = load_net_any(INIT, dev)          # v8_long_6h 自身作轻 KL 锚
    ref.res_drop_p = 0.0
    ref.eval()
    print("[full] 预计算 lg_ref（v8_long_6h）...", flush=True)
    t0 = time.time()
    lg_ref = np.empty((n, ACTION_SIZE), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n, 4096):
            ii = np.arange(s, min(s + 4096, n))
            obs = torch.from_numpy(d["obs_v3"][ii]).float().to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, _, _ = ref.forward_actor(obs)
            lg_ref[ii] = logits.float().cpu().numpy()
    del ref
    torch.cuda.empty_cache()
    print(f"[full] lg_ref 完成 {time.time() - t0:.1f}s", flush=True)

    full.train()
    for p in full.parameters():
        p.requires_grad_(True)
    steps = max(1, len(idx_tr) // bs)
    opt = torch.optim.AdamW(full.parameters(), lr=args.lr_full, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * args.ep_full, eta_min=args.lr_full / 6)
    best = (1e9, None)
    q_temp = args.q_temp
    for e in range(args.ep_full):
        perm = np.random.RandomState(args.seed + 31 + e).permutation(len(idx_tr))
        order = idx_tr[perm]
        agg = {k: 0.0 for k in ("loss", "mse", "klq", "ce", "klref", "thr")}
        nb = 0
        t0 = time.time()
        for s in range(0, len(order) - bs + 1, bs):
            ii = order[s:s + bs]
            obs = torch.from_numpy(d["obs_v3"][ii]).float().to(dev)
            ora = torch.from_numpy(d["oracle"][ii]).float().to(dev)
            mask = torch.from_numpy(d["mask"][ii]).float().to(dev)
            q = torch.from_numpy(d["q"][ii]).float().to(dev)
            qm = torch.from_numpy(d["q_mask"][ii]).float().to(dev)
            act = torch.from_numpy(d["action"][ii].astype(np.int64)).to(dev)
            tgt = torch.from_numpy(v_tgt[ii]).to(dev)
            lgr = torch.from_numpy(lg_ref[ii]).to(dev)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                dd = decode_obs_v8(obs)
                od = decode_oracle_v8(ora)
                logits, v_pub, _vo, aux, _ = full.forward_train_decoded(dd, od)
            logits = logits.float()
            v_pub = v_pub.float()
            ml = _masked_logits(logits, mask)
            logp = torch.log_softmax(ml, dim=-1)

            mse = F.mse_loss(v_pub, tgt)
            q_eff = q.masked_fill(qm <= 0.5, -1e4)
            p_t = torch.softmax(q_eff / q_temp, dim=-1) * qm
            p_t = p_t / p_t.sum(-1, keepdim=True).clamp(min=1e-8)
            klq = -(p_t * logp).sum(-1).mean()
            ce = F.cross_entropy(ml, act)
            mlr = _masked_logits(lgr, mask)
            pref = torch.softmax(mlr, dim=-1)
            klref = (pref * (torch.log_softmax(mlr, dim=-1) - logp)).sum(-1).mean()
            thr = F.smooth_l1_loss(aux["threat"].float(), threat_from_bytes_v8(ora))

            loss = 1.0 * mse + 0.35 * klq + 0.15 * ce + 0.25 * klref + 0.05 * thr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(full.parameters(), 1.0)
            opt.step()
            sched.step()
            nb += 1
            for k, v in (("loss", loss), ("mse", mse), ("klq", klq), ("ce", ce), ("klref", klref), ("thr", thr)):
                agg[k] += float(v.detach())
            if nb % 40 == 0:
                print(f"[full] ep{e} {nb}/{steps} " + " ".join(f"{k}={agg[k] / nb:.4f}" for k in agg)
                      + f" lr={sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        m = _eval_split(full, d, idx_val, dev, use_bf16)
        print(f"[full] ep{e}: " + " ".join(f"{k}={agg[k] / max(nb, 1):.4f}" for k in agg)
              + f" | 验 MSE={m[0]:.5f} Top1={m[1] * 100:.2f}%", flush=True)
        score = m[0] + m[1] * 0.0 + 0.0    # 价值为主，Top1 只记录
        if score < best[0]:
            best = (score, {k: v.detach().cpu().clone() for k, v in full.state_dict().items()})
    if best[1] is not None:
        full.load_state_dict(best[1])
    m = _eval_split(full, d, idx_val, dev, use_bf16)
    print(f"[full] 最优: 验 MSE={m[0]:.5f}（基线 {base[0]:.5f}，Δ={m[0] - base[0]:+.5f}） "
          f"Top1={m[1] * 100:.2f}%（基线 {base[1] * 100:.2f}%）pred_std={m[2]:.4f}", flush=True)
    _ckpt(full, args.full_out, step=int(d["turn"].shape[0]),
          extra={"exit": "full", "val_mse": m[0], "base_mse": base[0], "val_top1": m[1]})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen")
    g.add_argument("--target", type=int, default=140000)
    g.add_argument("--max-gen-sec", type=int, default=5400)
    g.add_argument("--chunk", type=int, default=64)
    g.add_argument("--threads", type=int, default=20)
    g.add_argument("--seed", type=int, default=20261215)
    g.add_argument("--pool-key", default="arena_meta_deck_ids")
    g.add_argument("--cap", type=int, default=4096)
    g.add_argument("--min-rows", type=int, default=256)
    g.add_argument("--wait-us", type=int, default=3000)
    g.add_argument("--device", default="cuda")

    t = sub.add_parser("train")
    t.add_argument("--seed", type=int, default=20261215)
    t.add_argument("--bs", type=int, default=1024)
    t.add_argument("--wd", type=float, default=1e-4)
    t.add_argument("--ep-val", type=int, default=6)
    t.add_argument("--ep-full", type=int, default=3)
    t.add_argument("--lr-val", type=float, default=3e-4)
    t.add_argument("--lr-full", type=float, default=3e-5)
    t.add_argument("--q-temp", type=float, default=0.08)
    t.add_argument("--npz", default=NPZ)
    t.add_argument("--val-only-out", default="models/v8_exit_r1_val.pt")
    t.add_argument("--full-out", default="models/v8_exit_r1_full.pt")
    t.add_argument("--device", default="cuda")

    args = ap.parse_args()
    if args.cmd == "gen":
        cmd_gen(args)
    else:
        cmd_train(args)


if __name__ == "__main__":
    main()