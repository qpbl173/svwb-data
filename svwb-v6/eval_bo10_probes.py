# -*- coding: utf-8 -*-
"""Task 2b/c: Evaluate v6_2_master (0-ply) and v6_2_master + NetServer + Rust
PIMC on the 10 BO10 world-class probes, plus a 100-game 实验法 vs 中速梦
PIMC master match (community_18 vs community_43, 50 first + 50 second).

All evaluation runs keep the 63-deck ArchPosterior belief and the new
obs_v3 anti-loop guard active.
"""
import argparse, json, os, sys, time
from collections import Counter
import numpy as np
import torch

V6 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(V6)
if V6 not in sys.path:
    sys.path.insert(0, V6)

import swb_core
from belief_v6 import attach_arch_belief
from net_v6 import AsymmetricEntityNet, ACTION_SIZE, OBS_V3_SIZE, select_action_anti_loop

BUNDLE_PATH = os.path.join(ROOT, "社区项目", "swb-core-main", "data", "bundle.json")
DECKS_PATH = os.path.join(V6, "decks_v6.json")
PROBES_PATH = os.path.join(V6, "bo10_probes.json")
MASTER_PATH = os.path.join(V6, "models", "v6_2_master.pt")


def load_net(dev):
    net = AsymmetricEntityNet().to(dev)
    ck = torch.load(MASTER_PATH, map_location=dev, weights_only=True)
    net.load_state_dict(ck["model"])
    net.eval()
    return net


def make_teacher(seed, net_srv=None, alpha=0.7):
    t = swb_core.Teacher(
        worlds=4, beam=16, per_root=1, max_depth=16, node_cap=600,
        reply=True, reply_beam=3, reply_depth=10, reply_node_cap=200,
        reply_firsts=3, reply_per_first=1, reply_cap=3,
        lethal_budget=400, threads=8, seed=seed,
    )
    attach_arch_belief(t)
    if net_srv is not None:
        t.set_net(net_srv, alpha=alpha, prior_k=0, leaf_top=0, reply_leaf_top=0, win_value=1.0)
    return t


def make_net_server(net, dev):
    cap = 64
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
                              min_rows=1, max_wait_us=1000, obs_size=OBS_V3_SIZE)


CARD_NAMES = {}


def load_card_names():
    global CARD_NAMES
    b = json.load(open(BUNDLE_PATH, encoding="utf-8"))
    CARD_NAMES = {int(c["card_id"]): c["name"] for c in b["cards"]}


def cn(cid):
    return CARD_NAMES.get(int(cid), str(cid)) if cid is not None else ""


def raw_to_zh(raw, action_id):
    atype = raw.get("type", "unknown")
    m = {
        "end_turn": "结束回合", "use_extra_pp": "使用额外PP(+1)",
        "play": "打出", "play_special": "打出", "begin_fusion": "发动融合",
        "attack": "攻击", "evolve": "进化", "super_evolve": "超进化",
        "activate_amulet": "启动护符", "选择": "选择", "choose": "选择",
    }
    base = m.get(atype, atype)
    name = cn(raw.get("card") or raw.get("attacker"))
    tgt = raw.get("target")
    tgt_txt = ""
    if tgt == "leader" or (isinstance(tgt, dict) and tgt.get("zone") == "leader"):
        tgt_txt = " 敌方主战者"
    elif isinstance(tgt, dict) and tgt.get("card"):
        tgt_txt = " " + cn(tgt.get("card"))
    if atype in ("play", "play_special"):
        mode = raw.get("mode", "normal")
        prefix = ""
        if mode and mode != "normal":
            mtype = {"enhance": "强化", "accelerate": "激奏", "crystallize": "结晶",
                     "earth_rite": "土之秘术", "fusion": "融合"}.get(str(raw.get("mode_type") or mode), mode)
            prefix = f"[{mtype}]"
        return f"{prefix}{base} {name}".strip()
    if atype == "begin_fusion":
        return f"发动融合：{name}"
    if atype == "attack":
        return f"{name} 攻击{tgt_txt if tgt_txt else '目标'}".strip()
    if atype in ("evolve", "super_evolve"):
        return f"{base} {name}".strip()
    if name:
        return f"{base} {name}".strip()
    return f"{base} (#{action_id})"


def describe_line(game, line, viewer=0):
    """Sequentially simulate the recommended line and produce Chinese descriptions."""
    g = game.clone_game()
    out = []
    for a in line[:16]:
        a = int(a)
        if g.terminated or g.truncated or a not in g.legal_actions():
            break
        try:
            raw = json.loads(swb_core.describe_action(g, a))
        except Exception:
            raw = {}
        out.append({"action": a, "desc_zh": raw_to_zh(raw, a), "raw": raw})
        g.step(a)
    return out


def eval_probes(net, dev, args):
    data = json.load(open(PROBES_PATH, encoding="utf-8"))
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    results = []

    # 0-ply teacher (ArchPosterior attached) for PIMC mode
    srv = make_net_server(net, dev)
    pimc_teacher = make_teacher(9001, srv, alpha=args.alpha)

    for p in data["probes"]:
        rec = {
            "id": p["id"], "title": p["title"], "source_game": p["source_game"],
            "turn": p["turn"], "situation_zh": p["situation_zh"],
            "pro_answer_zh": p["pro_answer_zh"], "focus": p["focus"],
        }
        spec_json = json.dumps(p["spec"])

        # ---- Mode A: 0-ply pure neural (Top-3 candidates + v_pub) ----
        g = swb_core.scenario(spec_json)
        obs = np.frombuffer(g.observation_v3(), dtype=np.uint8)[None, :]
        leg = g.legal_actions()
        ot = torch.from_numpy(obs).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, v_pub, _ = net.forward_actor(ot)
        lg = logits.float()[0].cpu()
        safe = lg.masked_fill(~torch.tensor(leg, dtype=torch.bool) if False else torch.ones_like(lg, dtype=torch.bool), 0)
        # build masked logits manually
        mask = torch.full_like(lg, -1e9)
        mask[leg] = lg[leg]
        probs = torch.softmax(mask, dim=-1)
        top = torch.topk(mask, min(3, len(leg))).indices.tolist()
        top3 = []
        for a in top:
            raw = json.loads(swb_core.describe_action(g.clone_game(), int(a)))
            top3.append({"action": int(a), "prob": round(float(probs[a]), 4),
                         "desc_zh": raw_to_zh(raw, int(a)), "raw": raw})
        rec["neural"] = {
            "v_pub": round(float(v_pub.float()[0].cpu()), 4),
            "top3": top3,
        }

        # ---- Mode B: NetServer + Rust PIMC ----
        g2 = swb_core.scenario(spec_json)
        t0 = time.perf_counter()
        ana = pimc_teacher.analyze(g2)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        q_pairs = sorted(ana.get("q", []), key=lambda x: x[1], reverse=True)[:5]
        rec["pimc"] = {
            "best_action": int(ana.get("action", -1)),
            "all_lethal": bool(ana.get("all_lethal", False)),
            "lethal_worlds": int(ana.get("lethal_worlds", 0)),
            "worlds": int(ana.get("worlds", 0)),
            "micros": int(ana.get("micros", 0)),
            "elapsed_ms": dt_ms,
            "q_top5": [{"action": int(a), "q": round(float(q), 4),
                        "win_pct": round(max(0.0, min(100.0, 50 + 50 * float(q))), 1)} for a, q in q_pairs],
            "line": [int(a) for a in ana.get("line", [])[:16]],
            "line_desc_zh": describe_line(g2, ana.get("line", []))[:16],
        }
        results.append(rec)
        print(f"[probe] {p['id']} neural_best={top[0]} pimc_best={rec['pimc']['best_action']} "
              f"lethal={rec['pimc']['all_lethal']} {dt_ms}ms", flush=True)

    return results


def eval_pimc_match(decks, net, dev, args):
    """100-game symmetric PIMC MASTER-vs-MASTER match: community_18 (实验法) vs
    community_43 (中速梦), both sides v6_2_master+NetServer+Rust PIMC,
    50 first + 50 second. Uses one shared NetServer (both teachers must share it)."""
    from concurrent.futures import ThreadPoolExecutor
    d18 = next(d for d in decks if d["id"] == "community_18")
    d43 = next(d for d in decks if d["id"] == "community_43")
    srv = make_net_server(net, dev)

    def _play_one(gi):
        # even: rune seat0 first; odd: nightmare seat0 first, rune seat1 second
        rune_seat = gi % 2
        rune_first = (gi < args.match_games // 2)
        if rune_seat == 0:
            da, ca, db, cb = d18["card_ids"], d18["class_id"], d43["card_ids"], d43["class_id"]
        else:
            da, ca, db, cb = d43["card_ids"], d43["class_id"], d18["card_ids"], d18["class_id"]
        first = 0 if rune_first else 1  # seat that starts
        g = swb_core.new_game(da, ca, db, cb, 777000 + gi, first)
        ta = make_teacher(7001 + gi * 37, srv, alpha=args.alpha)
        tb = make_teacher(7002 + gi * 37, srv, alpha=args.alpha)
        while not g.terminated and not g.truncated:
            t = ta if int(g.decision_player) == 0 else tb
            g.step(int(t.act(g)))
        return gi, g.winner, int(g.turn), rune_seat, rune_first

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        outcomes = list(ex.map(_play_one, range(args.match_games)))

    rune_wins = rune_losses = draws = 0
    first_w = first_n = second_w = second_n = 0
    turn_sum = 0
    for gi, w, turns, rune_seat, rune_first in outcomes:
        turn_sum += turns
        if w is None:
            draws += 1
        elif w == rune_seat:
            rune_wins += 1
            if rune_first:
                first_w += 1
            else:
                second_w += 1
        else:
            rune_losses += 1
        if rune_first:
            first_n += 1
        else:
            second_n += 1

    out = {
        "note": "Symmetric PIMC MASTER vs MASTER (both v6_2_master+NetServer+Rust, alpha=0.7, worlds=4, beam=16, reply, ArchPosterior, anti-loop)",
        "deck_a": "community_18 (实验法)", "deck_b": "community_43 (中速梦)",
        "games": len(outcomes), "rune_wins": rune_wins, "rune_losses": rune_losses, "draws": draws,
        "rune_win_rate_pct": round(rune_wins / max(1, len(outcomes)) * 100, 2),
        "rune_first_win_rate": round(first_w / max(1, first_n) * 100, 2),
        "rune_second_win_rate": round(second_w / max(1, second_n) * 100, 2),
        "avg_turns": round(turn_sum / max(1, len(outcomes)), 2),
        "pro_baseline": "BO10 实验法 40% : 60% 中速梦",
        "server_stats": srv.stats(),
    }
    print(f"[pimc-match] symmetric master: 实验法 {rune_wins}W-{rune_losses}L-{draws}D = {out['rune_win_rate_pct']}% "
          f"(1st {out['rune_first_win_rate']}% / 2nd {out['rune_second_win_rate']}%)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--match-games", type=int, default=100)
    ap.add_argument("--skip-match", action="store_true")
    ap.add_argument("--out", type=str, default=os.path.join(V6, "bo10_eval_results.json"))
    args = ap.parse_args()

    swb_core.load_bundle(BUNDLE_PATH)
    load_card_names()
    decks = json.load(open(DECKS_PATH, encoding="utf-8"))["decks"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bo10] device={dev} torch={torch.__version__}", flush=True)
    net = load_net(dev)

    t0 = time.perf_counter()
    probe_results = eval_probes(net, dev, args)
    out = {
        "model": os.path.basename(MASTER_PATH),
        "pimc_config": {"alpha": args.alpha, "worlds": 4, "beam": 16, "reply": True,
                        "arch_posterior": True, "obs_v3_anti_loop": True},
        "probes": probe_results,
        "pimc_match": None,
        "total_sec": 0,
    }
    # save probe results immediately so a long match never loses probe work
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[bo10] saved probes to {args.out}", flush=True)
    if not args.skip_match:
        out["pimc_match"] = eval_pimc_match(decks, net, dev, args)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    out["total_sec"] = round(time.perf_counter() - t0, 2)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[bo10] saved {args.out} in {out['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
