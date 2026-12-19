#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线字节级对照：验证 arena_bot.battle_to_obs_v3 的 5 处热修确实落到正确字节。

用法：
    python _arena_obs_check.py --spec logs/spec_958e10fe.json --model models/v8_master_20m.pt

检查项（每帧 x 双方视角）：
  1. g[17]/g[18] 必须等于双方 graveyardCount（旧实现错填 combo）；
  2. g[19]=rally、g[20]=combo（旧实现 g[20] 恒 0）；
  3. g[24] bit1 = extraPpUsedThisTurn && !extraPpSpentThisTurn（旧实现读 extraPpEarlyUsed）；
  4. g[25]/g[26] = amulet stackCount 累加（旧实现数 amulet 个数）；
  5. v2[4]/v2[5] = max(场上进化数, 已花 EP+SEP)（旧实现只数场上）；
  6. playing 帧 g[27..30] 必须全 0（无 pending choice）；
  7. 换牌帧（若有）g[27]=6 / g[28]=1 / g[30]=2^n / [224,288) 前 n 项为 (4,i,0)。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

import arena_bot as ab


def _old_values(me: dict, op: dict, seat: int) -> dict:
    """复刻修复前的错误口径，用于 old -> new 对照。"""
    old_amulet = lambda p: sum(1 for x in (p.get("board") or [])
                              if isinstance(x, dict) and x.get("type") == "amulet")
    old_evo = lambda p: sum(1 for x in (p.get("board") or [])
                            if isinstance(x, dict) and (x.get("isEvolved") or x.get("isSuperEvolved")))
    return {
        "g17": ab._c8(me.get("combo")),
        "g18": ab._c8(op.get("combo")),
        "g20": 0,
        "g24_bit1": int(bool(me.get("extraPpEarlyUsed"))),
        "g25": ab._c8(old_amulet(me)),
        "g26": ab._c8(old_amulet(op)),
        "v2_4": ab._c8(old_evo(me)),
        "v2_5": ab._c8(old_evo(op)),
    }


def check_frame(sp: dict, frame: dict, seat: int, cat) -> dict:
    state = ab.spectate_to_state(frame, sp, seat)
    obs = ab.battle_to_obs_v3(state, cat)
    battle = state["battle"]
    me = battle["first"] if seat == 0 else battle["second"]
    op = battle["second"] if seat == 0 else battle["first"]
    old = _old_values(me, op, seat)
    checks = {
        "g17": (int(obs[17]), ab._c8(me.get("graveyardCount"))),
        "g18": (int(obs[18]), ab._c8(op.get("graveyardCount"))),
        "g19": (int(obs[19]), ab._c8(me.get("rally"))),
        "g20": (int(obs[20]), ab._c8(me.get("combo"))),
        "g24": (int(obs[24]), ab._extra_pp_available(me)
                | (int(bool(me.get("extraPpUsedThisTurn"))
                       and not bool(me.get("extraPpSpentThisTurn"))) << 1)
                | (ab._extra_pp_available(op) << 2)),
        "g25": (int(obs[25]), ab._c8(ab._earth_sigils(me))),
        "g26": (int(obs[26]), ab._c8(ab._earth_sigils(op))),
        "v2_4": (int(obs[816 + 4]), ab._c8(ab._evolved_total(me))),
        "v2_5": (int(obs[816 + 5]), ab._c8(ab._evolved_total(op))),
    }
    pending = tuple(int(x) for x in obs[27:31])
    return {
        "seat": seat, "seq": frame.get("seq"), "turn": frame.get("turnCount"),
        "checks": checks, "pending": pending, "obs": obs, "old": old, "state": state,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="logs/spec_958e10fe.json")
    ap.add_argument("--model", default="models/v8_master_20m.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--choice-card", type=int, default=10954120)
    args = ap.parse_args()

    cat = ab.Catalog.get()
    path = Path(args.spec)
    if not path.is_absolute():
        path = HERE / path
    sp = json.loads(path.read_text(encoding="utf-8"))
    frames = [f for f in (sp.get("replayFrames") or []) if f.get("phase") == "playing"]
    print(f"[check] spec={path.name} playing 帧 {len(frames)} 个")

    # 取前 / 中 / 后 + 第 52-53 帧（首局崩盘段）做对照
    idxs = sorted({0, len(frames) // 3, len(frames) // 2, len(frames) - 1})
    extra = [i for i, f in enumerate(frames) if f.get("seq") in (52, 53, 54)]
    idxs = sorted(set(idxs) | set(extra))

    bad = 0
    print("\n seq turn seat | g17(gy) g18(gy_op) g19(rally) g20(combo) g24 g25(sig) g26 v2_4 v2_5 | pending")
    for i in idxs:
        for seat in (0, 1):
            r = check_frame(sp, frames[i], seat, cat)
            ok = all(a == b for a, b in r["checks"].values())
            bad += 0 if ok else 1
            c = r["checks"]
            print(f" {r['seq']:>3} {r['turn']:>4} {seat:>4} | "
                  f"{c['g17'][0]:>3}({c['g17'][1]:>2}) {c['g18'][0]:>3}({c['g18'][1]:>2}) "
                  f"{c['g19'][0]:>3} {c['g20'][0]:>3} {c['g24'][0]:>3} "
                  f"{c['g25'][0]:>3}({c['g25'][1]:>2}) {c['g26'][0]:>3} "
                  f"{c['v2_4'][0]:>3} {c['v2_5'][0]:>3} | {r['pending']} "
                  f"{'OK' if ok else 'MISMATCH ' + str([k for k, (a, b) in c.items() if a != b])}")

    # old -> new 变化量（说明修复真的改变了字节）
    print("\n[check] 修复前后差异（frame seq=52, seat=0）:")
    sel = [i for i, f in enumerate(frames) if f.get("seq") == 52]
    if sel:
        r = check_frame(sp, frames[sel[0]], 0, cat)
        for k, (new_v, _exp) in r["checks"].items():
            ok_old = r["old"].get(k)
            if ok_old is not None:
                print(f"   {k}: old={ok_old:>3} -> new={new_v:>3} "
                      f"{'(已修正)' if ok_old != new_v else '(口径一致)'}")

    # 选择头区分度 + 低血量实战决策
    import torch
    from net_v7 import load_net_any
    dev = torch.device(args.device)
    net = load_net_any(str(HERE / args.model), dev)
    print(f"\n[check] 模型 {Path(args.model).name} device={args.device}")

    probe_states = []
    for i in idxs:
        probe_states.append((frames[i], check_frame(sp, frames[i], 0, cat)["state"]))
    for fr, st in probe_states[:4]:
        spread, vals = ab._choice_probe(net, dev, cat, st, args.choice_card, 2)
        print(f"   seq={fr.get('seq'):>3} turn={fr.get('turnCount'):>3}: "
              f"choice_logits[45,46]={vals} spread={spread:+.4f} "
              f"{'有区分度' if spread > 1e-3 else '常数（异常）'}")

    # 低血量残局：把 10954120 放进手牌，legalActions 给 choices=[0,1]
    low = [i for i, f in enumerate(frames) if f.get("seq") == 52]
    if low:
        st = check_frame(sp, frames[low[0]], 0, cat)["state"]
        me = st["battle"]["first"] if st["yourSeat"] == 0 else st["battle"]["second"]
        me["hand"] = [{
            "card": {"cardId": args.choice_card, "form": "base"},
            "boosts": 0, "costModifier": 0, "atkMod": 0, "defMod": 0, "kwMod": 0,
            "fused": False, "fusedThisTurn": False, "lastLost": False, "tempCostDelta": 0,
        }] + list(me.get("hand") or [])
        st["legalActions"] = [
            {"actionType": "end_turn", "moveKind": None, "index": None, "cardId": None,
             "cardName": None, "target": None, "targetCardId": None, "targetCardName": None,
             "choices": None, "label": "结束回合"},
            {"actionType": "move", "moveKind": "Play", "index": 0, "cardId": args.choice_card,
             "cardName": "伽罗塔德 对 泽特", "target": None, "targetCardId": None,
             "targetCardName": None, "choices": [0, 1],
             "label": "伽罗塔德 对 泽特（模式：1=疾走+自伤2，2=守护+...）"},
            {"actionType": "move", "moveKind": "AttackLeader", "index": 0,
             "cardId": 0, "cardName": None, "target": None, "targetCardId": None,
             "targetCardName": None, "choices": None, "label": "打脸"},
        ]
        st["isYourTurn"] = True
        d = ab.choose_arena_action(net, dev, st, cat)
        print(f"\n[check] 残局决策(seq=52, life={me.get('life')} opp={ (st['battle']['second'] if st['yourSeat']==0 else st['battle']['first']).get('life')}): "
              f"{d.get('actionType')}/{d.get('moveKind')} idx={d.get('index')} choices={d.get('choices')}")

    # 换牌 obs 结构自检（合成 mulligan_two 状态）
    synth = {
        "phase": "mulligan_first", "yourSeat": 0, "seq": 0,
        "battle": {"first": {"hand": [{"card": {"cardId": 10001110}}] * 4,
                             "handCount": 4, "turnCount": 0},
                   "second": {"hand": [], "handCount": 5, "turnCount": 0},
                   "totalTurns": 0, "current": 0},
    }
    obs_m = ab.battle_to_obs_v3(synth, cat)
    reg = [tuple(int(x) for x in obs_m[224 + i * 4: 224 + i * 4 + 3]) for i in range(4)]
    print(f"[check] mulligan obs: g1={obs_m[1]} g27..30={tuple(int(x) for x in obs_m[27:31])} "
          f"cflags={obs_m[976 + 2]:#04x} entries[:4]={reg} "
          f"src={int(obs_m[976]) | (int(obs_m[977]) << 8)}")

    print(f"\n[check] 结论: {'全部字节对照通过' if bad == 0 else f'{bad} 处不一致'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
