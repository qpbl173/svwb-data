# -*- coding: utf-8 -*-
"""Stage 2 · 强搜索 Expert Iteration 蒸馏 + 通用换牌（v8）

三个子命令：

    python distill_v8.py gen-main --games 128          # 只测速
    python distill_v8.py gen-main --target 100000 --max-gen-sec 2700
    python distill_v8.py gen-mull --openings 2500 --k 4
    python distill_v8.py train --epochs 5

全部数据口径来自外部 JSON：
  * 卡组拆分：`splits_v8.json`（OOD 3 形态全程不进训练）
  * 搜索配置：本文件顶部 `SEARCH_CFG`（可被 `--cfg` 覆盖）
零卡 ID / 零形态名硬编码：卡组与卡牌一律从 splits/json 读。
"""
import argparse
import json
import math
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
from belief_v6 import attach_arch_belief
from burst_cards import apply_burst
from net_v6 import ACTION_SIZE, OBS_V3_SIZE, ORACLE_SIZE
from net_v8 import V8_ARCH, AsymmetricEntityNetV8, decode_obs_v8, decode_oracle_v8, threat_from_bytes_v8
from net_v7 import load_net_any

BUNDLE = os.path.join(ROOT, "社区项目", "swb-core-main", "data", "bundle.json")
DECKS = os.path.join(V6, "decks_v6.json")
SPLITS = os.path.join(V6, "splits_v8.json")
DATA_DIR = os.path.join(V6, "data")
MODELS = os.path.join(V6, "models")
INIT_CKPT = os.path.join(MODELS, "v8_init_from_v7.pt")
TEACHER_NET = os.path.join(MODELS, "v7_s3c_rnad_clean_20m.pt")
OUT_CKPT = os.path.join(MODELS, "v8_distill.pt")
MAIN_NPZ = os.path.join(DATA_DIR, "v8_distill_main.npz")
MULL_NPZ = os.path.join(DATA_DIR, "v8_distill_mulligan.npz")

CHOICE_OFFSET = 45          # env.rs: EVOLVE_OFFSET + MAX_BOARD
N_MULL_MASK = 16

SEARCH_CFG = {
    "worlds": 4, "beam": 16, "per_root": 1, "max_depth": 16, "node_cap": 600,
    "reply": True, "reply_beam": 3, "reply_depth": 10, "reply_node_cap": 200,
    "reply_firsts": 5, "reply_per_first": 1, "reply_cap": 5,
    "lethal_budget": 1000, "reply_lethal_budget": 150,
    "alpha": 0.95, "step_prior_k": 6, "reply_prior_k": 6, "prior_beam": 6,
    "neural_beam": False,
    "evo_point": 1.2, "super_evo_point": 1.8,
}


# ------------------------------------------------------------------ 基础设施
def load_splits():
    s = json.load(open(SPLITS, encoding="utf-8"))
    decks = {d["id"]: d for d in json.load(open(DECKS, encoding="utf-8"))["decks"]}
    train = [decks[i] for i in s["train_deck_ids"]]
    ood = [decks[i] for i in s["ood_deck_ids"]]
    return s, train, ood


def make_server(net, dev, cap=1024, min_rows=64, max_wait_us=1500):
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


def make_teacher(seed, srv=None, cfg=None):
    cfg = cfg or SEARCH_CFG
    t = swb_core.Teacher(
        worlds=cfg["worlds"], beam=cfg["beam"], per_root=cfg["per_root"],
        max_depth=cfg["max_depth"], node_cap=cfg["node_cap"],
        reply=cfg["reply"], reply_beam=cfg["reply_beam"], reply_depth=cfg["reply_depth"],
        reply_node_cap=cfg["reply_node_cap"], reply_firsts=cfg["reply_firsts"],
        reply_per_first=cfg["reply_per_first"], reply_cap=cfg["reply_cap"],
        lethal_budget=cfg["lethal_budget"], threads=1, seed=seed,
        reply_lethal_budget=cfg["reply_lethal_budget"],
    )
    attach_arch_belief(t, use_meta_prior=True)
    apply_burst(t)
    # py.rs 要求先 set_heuristic 再 set_net
    t.set_heuristic(evo_point=cfg["evo_point"], super_evo_point=cfg["super_evo_point"])
    if srv is not None:
        t.set_net(srv, alpha=cfg["alpha"], prior_k=0, leaf_top=0, reply_leaf_top=0, win_value=1.0,
                  step_prior_k=cfg["step_prior_k"], reply_prior_k=cfg["reply_prior_k"],
                  neural_beam=cfg["neural_beam"], prior_beam=cfg["prior_beam"])
    return t


def sample_specs(decks, n, rng: random.Random):
    specs = []
    for _ in range(n):
        a = rng.choice(decks)
        b = rng.choice(decks)
        specs.append((list(a["card_ids"]), int(a["class_id"]), list(b["card_ids"]), int(b["class_id"]),
                      rng.randrange(1 << 30), rng.randrange(2)))
    return specs


# ------------------------------------------------------------------ A. 主对局
def _save_main(acc, partial=False):
    data = {k: np.concatenate(v) for k, v in acc.items() if v}
    if not data:
        return
    n = data["action"].shape[0]
    data["obs_v3"] = data["obs_v3"].reshape(n, OBS_V3_SIZE)
    data["oracle"] = data["oracle"].reshape(n, ORACLE_SIZE)
    for k in ("mask", "q", "q_mask"):
        data[k] = data[k].reshape(n, ACTION_SIZE)
    data["search_cfg"] = np.array(json.dumps(SEARCH_CFG))
    np.savez_compressed(MAIN_NPZ, **data)
    if partial:
        print(f"[gen-main] 检查点已存 {n} 样本 → {os.path.basename(MAIN_NPZ)}", flush=True)
    return data


def cmd_gen_main(args):
    os.makedirs(DATA_DIR, exist_ok=True)
    splits, train_decks, _ = load_splits()
    swb_core.load_bundle(BUNDLE)
    rng = random.Random(args.seed)

    net = load_net_any(TEACHER_NET, torch.device(args.device))
    srv = make_server(net, torch.device(args.device), cap=512, min_rows=8, max_wait_us=1200)
    teachers = [make_teacher(args.seed + 1, srv), make_teacher(args.seed + 2, srv)]

    acc = {k: [] for k in ("obs_v3", "oracle", "mask", "q", "q_mask", "action", "outcome", "value", "turn", "seat")}
    got = 0
    games_done = 0
    t0 = time.time()
    rounds = 0
    while got < args.target:
        if args.max_gen_sec and (time.time() - t0) > args.max_gen_sec:
            print(f"[gen-main] 触达时间上限 {args.max_gen_sec}s，提前收尾")
            break
        rounds += 1
        specs = sample_specs(train_decks, args.chunk, rng)
        t1 = time.time()
        b = swb_core.generate(specs, teachers, args.threads, args.seed + rounds, False)
        dt = time.time() - t1
        n = int(b["n"])
        for k in acc:
            acc[k].append(np.array(b[k]))
        got += n
        games_done += len(specs)
        errs = sum(1 for r in b["results"] if r[3] is not None)
        trunc = sum(1 for r in b["results"] if r[1])
        print(f"[gen-main] round {rounds}: {len(specs)} 局 → {n} 样本 | {dt:.1f}s "
              f"({n / max(dt, 1e-6):.1f} samp/s) | 累计 {got} 样本 / {games_done} 局 | "
              f"err={errs} trunc={trunc}", flush=True)
        if n == 0:
            print("[gen-main] 本轮零样本，终止")
            break
        if rounds % 5 == 0:      # 落盘检查点，防中断丢全部产出
            _save_main(acc, partial=True)

    if got == 0:
        raise SystemExit("没有采到任何样本")

    data = _save_main(acc)
    dt = time.time() - t0
    print(f"[gen-main] 保存 {MAIN_NPZ}：{got} 样本（obs_v3={data['obs_v3'].shape}, q={data['q'].shape}），"
          f"总耗时 {dt / 60:.1f} min，{got / dt:.2f} samp/s")
    outs = data["outcome"]
    print(f"[gen-main] 样本 outcome 分布: +1 {int((outs > 0).sum())} / -1 {int((outs < 0).sum())} / "
          f"0 {int((outs == 0).sum())}；q_mask 有效动作均值 {float(data['q_mask'].sum(1).mean()):.2f}")
    return data


# ------------------------------------------------------------------ B. 换牌
def _phase_code(g) -> int:
    return int(np.frombuffer(g.observation_v3(0), dtype=np.uint8, count=2)[1])


def _drive_mulligan(g, my_mask: int, my_seat: int = 0, opp_mask: int = 0):
    """把一局推进到双方换牌结束（用指定掩码），返回是否成功。"""
    for _ in range(8):
        if g.terminated or g.truncated:
            return False
        if _phase_code(g) != 0:      # 0 = Mulligan（obs.rs phase 码）
            return True
        dp = int(g.decision_player)
        mask = my_mask if dp == my_seat else opp_mask
        acts = list(g.legal_actions())
        a = CHOICE_OFFSET + mask
        if a not in acts:
            a = CHOICE_OFFSET if CHOICE_OFFSET in acts else acts[0]
        g.step(a)
    return _phase_code(g) != 0


def cmd_gen_mull(args):
    os.makedirs(DATA_DIR, exist_ok=True)
    splits, train_decks, _ = load_splits()
    swb_core.load_bundle(BUNDLE)
    dev = torch.device(args.device)
    net = load_net_any(TEACHER_NET, dev)
    rng = random.Random(args.seed)

    obs_list, legal_list, q_list, best_list, meta = [], [], [], [], []
    obs_buf = np.empty((0, OBS_V3_SIZE), dtype=np.uint8)
    t0 = time.time()
    pending_obs, pending_meta, pending_q = [], [], []
    pending_sign = []

    def flush():
        nonlocal obs_buf
        if not pending_obs:
            return
        x = torch.from_numpy(np.concatenate(pending_obs)).float().to(dev)
        vals = []
        with torch.no_grad():
            for s in range(0, x.shape[0], 4096):
                _, v, _ = net.forward_actor(x[s: s + 4096])
                vals.append(v.float().cpu().numpy())
        v = np.concatenate(vals) * np.concatenate(pending_sign)   # 统一到 seat0 视角
        i = 0
        for n_obs in pending_meta:
            q = v[i: i + n_obs].reshape(N_MULL_MASK, args.k).mean(axis=1)
            i += n_obs
            pending_q.append(q)
        pending_obs.clear()
        pending_meta.clear()
        pending_sign.clear()

    def _greedy_batch(games):
        """批量贪心推进（我方视角之外的回合），一次前向多条局面。"""
        obs = np.stack([np.frombuffer(g.observation_v3(int(g.decision_player)), dtype=np.uint8)
                        for g in games])
        mks = np.stack([np.frombuffer(g.mask(), dtype=np.uint8) for g in games])
        x = torch.from_numpy(obs).float().to(dev)
        with torch.no_grad():
            logits, _, _ = net.forward_actor(x)
        lg = logits.float().cpu().numpy()
        lg[mks <= 0] = -1e9
        acts = lg.argmax(axis=1)
        for g, a in zip(games, acts):
            g.step(int(a))

    attempts = 0
    done = 0
    while done < args.openings and attempts < args.openings * 3:
        attempts += 1
        a = rng.choice(train_decks)
        b = rng.choice(train_decks)
        base_seed = rng.randrange(1 << 30)
        first = rng.randrange(2)
        games = []
        pre_obs = pre_legal = None
        ok = True
        for mask in range(N_MULL_MASK):
            for k in range(args.k):
                g = swb_core.new_game(list(a["card_ids"]), int(a["class_id"]),
                                      list(b["card_ids"]), int(b["class_id"]),
                                      base_seed * 131 + k, first)   # 同一 opening 内所有掩码吃同一副牌序
                if mask == 0 and k == 0:
                    # 后手局（seat1 先换牌）：先让对手以「全留」推进到 seat0 决策，再采 seat0 的观测/掩码
                    guard = 0
                    while (not g.terminated and not g.truncated and _phase_code(g) == 0
                           and int(g.decision_player) != 0 and guard < 4):
                        g.step(CHOICE_OFFSET if CHOICE_OFFSET in list(g.legal_actions())
                               else list(g.legal_actions())[0])
                        guard += 1
                    pre_obs = np.frombuffer(g.observation_v3(0), dtype=np.uint8).copy()
                    pre_legal = np.frombuffer(g.mask(), dtype=np.uint8).copy()
                if not _drive_mulligan(g, mask, 0, 0):
                    ok = False
                    break
                games.append(g)
            if not ok:
                break
        if not ok or len(games) != N_MULL_MASK * args.k:
            continue

        # 双方换牌结束后若仍是对手回合（后手局对手 T1），用冻结 v7 贪心批量推进到 seat0 的 T1
        for _ in range(16):
            pend = [g for g in games
                    if not g.terminated and not g.truncated and int(g.decision_player) != 0]
            if not pend:
                break
            _greedy_batch(pend)
        if any(g.terminated or g.truncated or int(g.decision_player) != 0 for g in games):
            continue       # 对手 T1 内已终局（斩杀）或步数超限，丢弃该 opening

        o_list = [np.frombuffer(g.observation_v3(0), dtype=np.uint8).copy() for g in games]
        # 统一 seat0 视角（active==0），sign 恒为 +1，且完整看到我方换牌后手牌 + 对手 T1 动作
        s_list = [1.0] * len(o_list)
        arr = np.stack(o_list)
        pending_obs.append(arr)
        pending_meta.append(len(arr))
        pending_sign.append(np.asarray(s_list, dtype=np.float32))
        obs_list.append(pre_obs)          # 每 opening 一行（决策前）
        legal_list.append(pre_legal)
        meta.append((a["archetype"], b["archetype"], first, base_seed))
        done += 1
        if done % 40 == 0:
            flush()
            print(f"[gen-mull] {done}/{args.openings} 起手 | {time.time() - t0:.1f}s", flush=True)
    flush()

    obs = np.stack(obs_list)
    legal = np.stack(legal_list)
    q_mull = np.stack(pending_q).astype(np.float32)
    best_mask = q_mull.argmax(axis=1).astype(np.uint8)
    np.savez_compressed(MULL_NPZ, obs_v3=obs, legal=legal, q_mull=q_mull, best_mask=best_mask,
                        k=np.array(args.k), choice_offset=np.array(CHOICE_OFFSET),
                        meta=np.array([f"{m[0]}|{m[1]}|{m[2]}|{m[3]}" for m in meta]))
    dt = time.time() - t0
    print(f"[gen-mull] 保存 {MULL_NPZ}：{len(obs_list)} 起手 × {N_MULL_MASK} 掩码 × K={args.k} "
          f"（决策前观测每起手一行，共 {obs.shape[0]} 行；模拟局面 {len(obs_list) * N_MULL_MASK * args.k} 个），"
          f"{dt:.1f}s")
    print(f"[gen-mull] q_mull 范围 [{q_mull.min():.3f}, {q_mull.max():.3f}]，"
          f"单局掩码极差均值 {float((q_mull.max(1) - q_mull.min(1)).mean()):.3f}，"
          f"best_mask 分布 {np.bincount(best_mask, minlength=N_MULL_MASK).tolist()}")
    is_first = np.array([m[2] == 0 for m in meta])
    for tag, sel in (("先手", is_first), ("后手", ~is_first)):
        if sel.sum():
            print(f"[gen-mull] {tag} n={int(sel.sum())}："
                  f"极差均值 {float((q_mull[sel].max(1) - q_mull[sel].min(1)).mean()):.3f}，"
                  f"best_mask {np.bincount(best_mask[sel], minlength=N_MULL_MASK).tolist()}")
    n_first = int(is_first.sum())
    print(f"[gen-mull] 先手 {n_first} / 后手 {len(meta) - n_first}（{n_first / max(len(meta), 1):.0%}），"
          f"耗时 {dt:.1f}s，吞吐 {len(meta) / max(dt, 1e-6) * N_MULL_MASK * args.k:.0f} 局/s")
    return obs, q_mull


# ------------------------------------------------------------------ C. 训练
def _masked_logits(logits, mask):
    neg = torch.finfo(logits.dtype).min
    return logits.masked_fill(mask <= 0.5, neg)


def _freeze_except(net, keep_prefixes):
    for name, p in net.named_parameters():
        p.requires_grad_(any(name.startswith(k) for k in keep_prefixes))


def _teacher_pv(net_v7, main, dev, use_bf16, bs=1024):
    """冻结教师 v7 在蒸馏样本上的一次性前向（logits / v_pub）。"""
    n = main["obs_v3"].shape[0]
    logits = np.empty((n, ACTION_SIZE), dtype=np.float32)
    vp = np.empty(n, dtype=np.float32)
    net_v7.eval()
    with torch.no_grad():
        for s in range(0, n, bs):
            x = torch.from_numpy(main["obs_v3"][s: s + bs]).float().to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                lg, v, _ = net_v7.forward_actor(x)
            logits[s: s + bs] = lg.float().cpu().numpy()
            vp[s: s + bs] = v.float().cpu().numpy()
    return logits, vp


def _pol_diag(net, dev, use_bf16, n=4096):
    """阶段 A 收尾诊断：与 v7 的 argmax 一致率 / 两侧 logits std（确认策略没被压平）。"""
    cache = os.path.join(V6, "v7_heldout_cache.npz")
    if not os.path.exists(cache):
        print("[A] 缺少 v7_heldout_cache.npz，跳过一致率诊断", flush=True)
        return None
    z = np.load(cache)
    obs = z["obs"][:n]
    t = load_net_any(TEACHER_NET, dev)
    t.eval()
    x = torch.from_numpy(obs).float().to(dev)
    with torch.no_grad():
        l8, _, _ = net.forward_actor(x)
        l7, _, _ = t.forward_actor(x)
    del t
    torch.cuda.empty_cache()
    agree = float((l8.float().argmax(-1) == l7.float().argmax(-1)).float().mean())
    print(f"[A] 收尾诊断 n={obs.shape[0]}：与 v7 argmax 一致率 {agree:.4f}，"
          f"logits std v8={float(l8.float().std()):.3f} vs v7={float(l7.float().std()):.3f}", flush=True)
    return {"agree_v7": round(agree, 4), "logit_std_v8": round(float(l8.float().std()), 3),
            "logit_std_v7": round(float(l7.float().std()), 3)}


def _mull_eval(net, mull, idx, dev):
    """验证集换牌指标：Top-1 / Top-3 / regret，并给出先手 / 后手拆分。"""
    net.eval()
    x = torch.from_numpy(mull["obs_v3"][idx]).float().to(dev)
    lg = torch.from_numpy(mull["legal"][idx]).float().to(dev)
    q = torch.from_numpy(mull["q_mull"][idx]).float().to(dev)
    with torch.no_grad():
        logits, _, _ = net.forward_actor(x)
    sl = logits.float()[:, CHOICE_OFFSET: CHOICE_OFFSET + N_MULL_MASK]
    sl = _masked_logits(sl, lg[:, CHOICE_OFFSET: CHOICE_OFFSET + N_MULL_MASK])
    top = sl.argsort(dim=-1, descending=True)
    best = q.argmax(-1)
    hit1 = (top[:, 0] == best).float()
    hit3 = (top[:, :3] == best.unsqueeze(-1)).any(-1).float()
    q_best = q.gather(1, best.unsqueeze(-1)).squeeze(-1)
    q_pick = q.gather(1, top[:, 0].unsqueeze(-1)).squeeze(-1)
    regret = q_best - q_pick
    first = np.array([int(str(m).split("|")[2]) for m in mull["meta"][idx]])
    out = {}
    for tag, sel in (("all", np.ones(len(idx), dtype=bool)),
                     ("first", first == 0), ("second", first == 1)):
        m = torch.from_numpy(sel).to(dev)
        if int(m.sum()) == 0:
            continue
        out[tag] = (float(hit1[m].mean()), float(hit3[m].mean()), float(regret[m].mean()), int(m.sum()))
    net.train()
    return out


def cmd_train(args):
    dev = torch.device(args.device)
    swb_core.load_bundle(BUNDLE)
    main = np.load(MAIN_NPZ)
    n_main = int(main["action"].shape[0])
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    # ---------------------------------------------------------------- 阶段 A
    net = load_net_any(INIT_CKPT, dev)
    net.res_drop_p = 0.0
    teacher = load_net_any(TEACHER_NET, dev)
    print(f"[A] 热启 {os.path.basename(INIT_CKPT)}，主样本 {n_main}，预计算 v7 教师前向 ...", flush=True)
    t0 = time.time()
    t_lg, t_vp = _teacher_pv(teacher, main, dev, use_bf16)
    print(f"[A] 教师前向完成 {time.time() - t0:.1f}s", flush=True)
    del teacher
    torch.cuda.empty_cache()

    net.train()
    ep_a, bs_a, lr_a, lr_amin = 2, 1024, 6e-5, 1e-5
    opt = torch.optim.AdamW(net.parameters(), lr=lr_a, weight_decay=args.wd)
    steps_per_epoch = max(1, n_main // bs_a)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_epoch * ep_a, eta_min=lr_amin)
    q_temp = args.q_temp

    for ep in range(ep_a):
        perm = np.random.RandomState(args.seed + ep).permutation(n_main)
        agg = {k: 0.0 for k in ("loss", "ce", "kl_q", "kl_v7", "v_out", "v_anchor", "thr")}
        nb = 0
        t0 = time.time()
        for s in range(0, n_main - bs_a + 1, bs_a):
            idx = perm[s: s + bs_a]
            obs = torch.from_numpy(main["obs_v3"][idx]).float().to(dev)
            ora = torch.from_numpy(main["oracle"][idx]).float().to(dev)
            mask = torch.from_numpy(main["mask"][idx]).float().to(dev)
            q = torch.from_numpy(main["q"][idx]).float().to(dev)
            qm = torch.from_numpy(main["q_mask"][idx]).float().to(dev)
            act = torch.from_numpy(main["action"][idx].astype(np.int64)).to(dev)
            outc = torch.from_numpy(main["outcome"][idx]).float().to(dev)
            best_q = torch.from_numpy(main["value"][idx]).float().to(dev)
            lg7 = torch.from_numpy(t_lg[idx]).float().to(dev)
            vp7 = torch.from_numpy(t_vp[idx]).float().to(dev)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                d = decode_obs_v8(obs)
                od = decode_oracle_v8(ora)
                logits, v_pub, _v_oracle, aux, _ = net.forward_train_decoded(d, od)
            logits = logits.float()
            v_pub = v_pub.float()

            ml = _masked_logits(logits, mask)
            logp = torch.log_softmax(ml, dim=-1)
            ce = F.cross_entropy(ml, act)

            q_eff = q.masked_fill(qm <= 0.5, -1e4)
            p_t = torch.softmax(q_eff / q_temp, dim=-1) * qm
            p_t = p_t / p_t.sum(-1, keepdim=True).clamp(min=1e-8)
            kl_q = -(p_t * logp).sum(-1).mean()

            ml7 = _masked_logits(lg7, mask)
            p7 = torch.softmax(ml7, dim=-1)
            kl_v7 = (p7 * (torch.log_softmax(ml7, dim=-1) - logp)).sum(-1).mean()

            v_out = F.mse_loss(v_pub, 0.85 * outc + 0.15 * best_q)
            v_anchor = F.mse_loss(v_pub, vp7)
            thr = F.smooth_l1_loss(aux["threat"].float(), threat_from_bytes_v8(ora))

            loss = (0.30 * ce + 0.30 * kl_q + 0.25 * kl_v7
                    + 0.15 * v_out + 0.50 * v_anchor + 0.10 * thr)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()

            nb += 1
            for k, v in (("loss", loss), ("ce", ce), ("kl_q", kl_q), ("kl_v7", kl_v7),
                         ("v_out", v_out), ("v_anchor", v_anchor), ("thr", thr)):
                agg[k] += float(v.detach())
            if nb % 20 == 0:
                print(f"[A] ep{ep} {nb}/{steps_per_epoch} "
                      + " ".join(f"{k}={agg[k] / nb:.4f}" for k in agg)
                      + f" lr={sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        print(f"[A] ep{ep} 完成 {nb} step，均值 "
              + " ".join(f"{k}={agg[k] / max(nb, 1):.4f}" for k in agg)
              + f" | {time.time() - t0:.1f}s", flush=True)

    # ---------------------------------------------------------------- 阶段 B
    pol_diag = _pol_diag(net, dev, use_bf16)
    mull = np.load(MULL_NPZ)
    n_m = int(mull["obs_v3"].shape[0])
    perm = np.random.RandomState(args.seed + 99).permutation(n_m)
    n_val = max(1, min(max(800, n_m // 10), n_m // 4))
    idx_val, idx_tr = perm[:n_val], perm[n_val:]

    net.res_drop_p = 0.0
    net.train()
    keep = ("mull_card_head.",)
    _freeze_except(net, keep)
    params = [p for p in net.parameters() if p.requires_grad]
    n_par = sum(p.numel() for p in params)
    print(f"[B] 冻结主干（只解冻 {keep}）：可训练参数 {n_par:,}；"
          f"换牌数据 {n_m}（训 {len(idx_tr)} / 验 {len(idx_val)}）", flush=True)

    ep_b, bs_b, lr_b, lr_bmin = 10, 256, 1e-3, 1e-4
    opt = torch.optim.AdamW(params, lr=lr_b, weight_decay=args.wd)
    steps = max(1, len(idx_tr) // bs_b)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * ep_b, eta_min=lr_bmin)

    for ep in range(ep_b):
        order = np.random.RandomState(args.seed + 7 + ep).permutation(len(idx_tr))
        order = idx_tr[order]
        agg = {k: 0.0 for k in ("loss", "kl", "ce")}
        nb = 0
        t0 = time.time()
        for s in range(0, len(order) - bs_b + 1, bs_b):
            idx = order[s: s + bs_b]
            mo = torch.from_numpy(mull["obs_v3"][idx]).float().to(dev)
            mlg = torch.from_numpy(mull["legal"][idx]).float().to(dev)
            mq = torch.from_numpy(mull["q_mull"][idx]).float().to(dev)
            mb = torch.from_numpy(mull["best_mask"][idx].astype(np.int64)).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                mlogits, _, _ = net.forward_actor(mo)
            sl = mlogits.float()[:, CHOICE_OFFSET: CHOICE_OFFSET + N_MULL_MASK]
            sl = _masked_logits(sl, mlg[:, CHOICE_OFFSET: CHOICE_OFFSET + N_MULL_MASK])
            mt = torch.softmax(mq / 0.04, dim=-1)
            mkl = -(mt * torch.log_softmax(sl, dim=-1)).sum(-1).mean()
            mce = F.cross_entropy(sl, mb)
            loss = mkl + 0.3 * mce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            nb += 1
            for k, v in (("loss", loss), ("kl", mkl), ("ce", mce)):
                agg[k] += float(v.detach())
            if nb % 10 == 0:
                print(f"[B] ep{ep} {nb}/{steps} "
                      + " ".join(f"{k}={agg[k] / nb:.4f}" for k in agg)
                      + f" lr={sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        res_ev = _mull_eval(net, mull, idx_val, dev)
        r = res_ev["all"]
        print(f"[B] ep{ep} 完成 {nb} step，均值 "
              + " ".join(f"{k}={agg[k] / max(nb, 1):.4f}" for k in agg)
              + f" | 验证 Top-1 {r[0]:.3f} Top-3 {r[1]:.3f} regret {r[2]:.4f}"
              + f" | {time.time() - t0:.1f}s", flush=True)

    res_ev = _mull_eval(net, mull, idx_val, dev)
    r = res_ev["all"]
    for tag in ("first", "second"):
        if tag in res_ev:
            t1, t3, rg, nn = res_ev[tag]
            print(f"[B] 验证拆分 {'先手' if tag == 'first' else '后手'}（n={nn}）："
                  f"Top-1 {t1:.3f} / Top-3 {t3:.3f} / regret {rg:.4f}", flush=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(True)
    torch.save({"model": net.state_dict(), "arch": V8_ARCH,
                "card_id_table": net.card_id_table,
                "train": {"phaseA": {"samples": n_main, "epochs": 2, "batch": 1024,
                                     "lr": "6e-5->1e-5", "res_drop_p": 0.0, "q_temp": args.q_temp,
                                     "v_out_w": 0.15, "v_anchor_w": 0.50,
                                     "v_oracle_w": 0.0, "aux_turns_w": 0.0,
                                     "diag": pol_diag},
                          "phaseB": {"openings": n_m, "train": int(len(idx_tr)), "val": int(len(idx_val)),
                                     "epochs": ep_b, "batch": bs_b, "lr": "1e-3->1e-4",
                                     "keep": ["mull_card_head."],
                                     "top1": round(r[0], 4), "top3": round(r[1], 4),
                                     "regret": round(r[2], 4),
                                     "split": {k: [round(v[0], 4), round(v[1], 4), round(v[2], 4), v[3]]
                                               for k, v in res_ev.items()},
                                     "trainable": int(n_par)}}},
               OUT_CKPT)
    print(f"[train] 保存 {OUT_CKPT}（换牌验证 Top-1 {r[0]:.3f} / Top-3 {r[1]:.3f} / regret {r[2]:.4f}）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen-main", "gen-mull", "train"])
    ap.add_argument("--games", type=int, default=0, help="gen-main 只跑这么多局（测速用）")
    ap.add_argument("--target", type=int, default=100000)
    ap.add_argument("--max-gen-sec", type=float, default=0.0)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--openings", type=int, default=8000)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--lr-min", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--q-temp", type=float, default=0.05)
    ap.add_argument("--res-drop", type=float, default=0.20)
    args = ap.parse_args()

    if args.cmd == "gen-main":
        if args.games:
            args.target = args.games
            args.max_gen_sec = 0.0
        cmd_gen_main(args)
    elif args.cmd == "gen-mull":
        cmd_gen_mull(args)
    else:
        cmd_train(args)


if __name__ == "__main__":
    main()

