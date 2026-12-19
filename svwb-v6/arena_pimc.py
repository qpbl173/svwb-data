"""SV AiRENA ↔ 本地 Rust PIMC 桥接（二期）。

把竞技场的 `GameStateResponse` 转成 `LiveSpec` JSON → `swb_core.live_position` →
`Teacher.analyze`（Stage 0 EXP）→ 用 `describe_action` 把引擎动作反查回竞技场的
`legalActions`，返回可直接 POST 的 payload。任何一步失败都返回 None，由调用方
无缝回退纯神经 `choose_arena_action`。

约定：本模块只依赖 `swb_core` / `torch` / `bench_pimc_v8` 的公有函数，
不读写任何密钥，也不打印密钥。
"""
from __future__ import annotations

import json
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import swb_core
from net_v6 import ACTION_SIZE, OBS_V3_SIZE

# 与 bench_pimc_v8 相同的 bundle（引擎侧卡表/纹章定义来源）
from bench_pimc_v8 import BUNDLE

# Stage 0 EXP（bench_ab_search 导出的同一份配置）
EXP = dict(
    worlds=4, beam=16, node_cap=600,
    reply_firsts=5, reply_per_first=1, reply_cap=5,
    reply_prior_k=6, reply_lethal_budget=300, lethal_budget=3000,
    prior_beam=6, step_prior_k=6, alpha=0.95,
    heur=(1.2, 1.8), burst=True,
)

# live.rs 的 Rt 名称（normalize_name 会把繁体映射到简体），未知关键词直接丢弃
_KW_OK = {
    "疾驰", "疾馳", "突进", "突進", "守护", "守護", "必杀", "必殺",
    "潜行", "潛行", "吸血", "屏障", "威慑", "威懾", "灵气", "靈氣",
}

_MODE_TYPE_TO_MOVEKIND = {
    "enhance": "PlayEnhanced",
    "accelerate": "PlayAsAccelerate",
    "crystallize": "PlayAsAmulet",
    "fusion": "Fuse",
    "": "Play",
}


def _i(x: Any, d: int = 0) -> int:
    try:
        if x is None or x == "":
            return d
        return int(x)
    except (TypeError, ValueError):
        return d


def _cid(x: Any) -> int:
    """卡 id：兼容 {"card": {"cardId": N}} / {"cardId": N} / N。"""
    if isinstance(x, dict):
        if "card" in x:
            return _cid(x.get("card"))
        return _i(x.get("cardId"))
    return _i(x)


def _ids(seq: Any) -> List[int]:
    out: List[int] = []
    for x in seq or []:
        c = _cid(x)
        if c:
            out.append(c)
    return out


def _kw_list(raw: Any) -> List[str]:
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.replace("，", ",").split(",")]
    elif isinstance(raw, (list, tuple)):
        parts = [str(p).strip() for p in raw]
    else:
        parts = []
    return [p for p in parts if p and p in _KW_OK]


def _emblem_key(cat: Any, crest: dict) -> Optional[str]:
    """竞技场纹章 -> bundle.emblem_defs 的 key（支持日文名/前缀/crest_info/source_card_id 反查）。"""
    raw = str(crest.get("definition") or crest.get("name") or "").strip()
    if not raw:
        return None
    defs = getattr(cat, "emblem_defs", {}) or {}
    by_src = getattr(cat, "emblem_id_by_source", {}) or {}
    crest_info = getattr(cat, "crest_info", {}) or {}

    cands: List[str] = [raw]
    for sep in (":", "：", "#", "/", "_", "「", "」"):
        if sep in raw:
            tail = raw.split(sep)[-1].strip("「」 ")
            if tail and tail not in cands:
                cands.append(tail)

    def _from_info(info: Any) -> Optional[str]:
        if not isinstance(info, dict):
            return None
        for k in ("emblem_id", "id", "key"):
            v = str(info.get(k) or "")
            if v and v in defs:
                return v
        sid = _i(info.get("source_card_id"))
        if sid and sid in by_src and by_src[sid] in defs:
            return by_src[sid]
        return None

    for c in cands:
        if c in defs:
            return c
        hit = _from_info(crest_info.get(c))
        if hit:
            return hit
        if c.isdigit():
            eid = by_src.get(_i(c))
            if eid and eid in defs:
                return eid

    low = raw.lower()
    for name, info in sorted(crest_info.items(), key=lambda kv: -len(kv[0])):
        if name and (name in raw or low in name.lower()):
            hit = _from_info(info)
            if hit:
                return hit

    if hasattr(cat, "crest_slot") and hasattr(cat, "cards"):
        slot = _i(cat.crest_slot(raw))
        if 0 < slot <= len(cat.cards):
            sid = _i(cat.cards[slot - 1].get("card_id"))
            eid = by_src.get(sid)
            if eid and eid in defs:
                return eid
    return None


def _board(units: Any, cat: Any, notes: List[str]) -> List[dict]:
    from arena_bot import (
        _api_kw_to_rt, _kw_names_to_api,
        RT_STORM, RT_RUSH, RT_WARD, RT_BANE, RT_AMBUSH,
        RT_DRAIN, RT_BARRIER, RT_INTIMIDATE, RT_AURA,
    )
    rt_names = (
        (RT_STORM, "疾驰"),
        (RT_RUSH, "突进"),
        (RT_WARD, "守护"),
        (RT_BANE, "必杀"),
        (RT_AMBUSH, "潜行"),
        (RT_DRAIN, "吸血"),
        (RT_BARRIER, "屏障"),
        (RT_INTIMIDATE, "威慑"),
        (RT_AURA, "灵气"),
    )
    out: List[dict] = []
    for b in units or []:
        if not isinstance(b, dict):
            continue
        cid = _cid(b)
        if not cid:
            continue
        if str(b.get("type") or "follower") == "amulet":
            stacks = max(0, _i(b.get("stackCount")))
            is_sigil = bool(cat and hasattr(cat, "is_earth_sigil") and cat.is_earth_sigil(cid))
            is_clue = bool(cat and hasattr(cat, "is_clue_amulet") and cat.is_clue_amulet(cid))
            out.append({
                "kind": "amulet", "card": cid,
                "countdown": b.get("countdown"),
                "activated": bool(b.get("actedThisTurn") or b.get("usedThisTurn")),
                "clue_count": stacks if is_clue else 0,
                "earth_sigil_count": stacks if is_sigil else 0,
            })
            continue
        max_def = _i(b.get("maxDefense")) or max(1, _i(b.get("defense")))
        dmg = _i(b.get("damage"))
        if not dmg and "defense" in b:
            dmg = max(0, max_def - _i(b.get("defense")))
        hp = max(1, max_def - dmg)
        abilities_lost = bool(b.get("abilitiesLost"))
        raw_kw = b.get("keywords")
        has_int_kw = (not isinstance(raw_kw, bool)) and (
            isinstance(raw_kw, int) or hasattr(raw_kw, "__index__")
            or (isinstance(raw_kw, str) and raw_kw.strip().isdigit())
        )
        base_kw = 0 if abilities_lost else (cat.base_kw_api(cid) if cat else 0)
        if has_int_kw:
            api_kw = _kw_names_to_api(raw_kw)
        else:
            api_kw = _kw_names_to_api(raw_kw) | base_kw
        rt_kw = _api_kw_to_rt(api_kw)
        kw = [name for bit, name in rt_names if rt_kw & (1 << bit)]
        base_rt = _api_kw_to_rt(base_kw)
        removed_mask = base_rt & (~rt_kw)
        kw_removed = [name for bit, name in rt_names if removed_mask & (1 << bit)]
        allowed = 3 if (api_kw & (1 << 12)) else (
            2 if ((api_kw & (1 << 11)) or bool(b.get("tempAttack2"))) else 1
        )
        attacks = _i(b.get("attacksThisTurn"))
        exhausted = attacks >= allowed
        cant = bool(b.get("cantAttack")) or bool(api_kw & (1 << 13))
        played = bool(b.get("playedThisTurn"))
        storm = bool(api_kw & (1 << 1))
        rush = bool(api_kw & (1 << 2))
        evolved = bool(b.get("isEvolved")) or bool(b.get("isSuperEvolved"))
        can_attack = (not cant) and (not exhausted) and ((not played) or storm or rush or evolved)
        leader_attack = (not cant) and (not exhausted) and ((not played) or storm)
        remaining = 0 if (cant or exhausted) else max(0, allowed - attacks)
        out.append({
            "kind": "unit", "card": cid,
            "atk": max(0, _i(b.get("attack")) + _i(b.get("tempAtk"))),
            "hp": hp, "max_hp": max_def,
            "summoned_this_turn": played,
            "attacked": exhausted,
            "can_attack": can_attack,
            "evolved": evolved,
            "super_evolved": bool(b.get("isSuperEvolved")),
            "kw": kw,
            "kw_removed": kw_removed,
            "barrier": 1 if ((api_kw & (1 << 5)) or b.get("barrier")) else 0,
            "leader_attack": leader_attack,
            "ambush": True if ((api_kw & (1 << 9)) or bool(b.get("tempStealth"))) else None,
            "attacks_remaining": remaining,
            "abilities_removed": abilities_lost,
        })
    return out


def _side(p: dict, cat: Any, *, viewer: bool, notes: List[str]) -> dict:
    from arena_bot import _extra_pp_available
    crests = [c for c in (p.get("crests") or []) if isinstance(c, dict)]
    emblems = []
    for c in crests:
        if _i(c.get("faith")) > 0:
            continue
        key = _emblem_key(cat, c)
        if not key:
            notes.append("emblem_skip:" + str(c.get("definition") or c.get("name") or "?")[:24])
            continue
        emblems.append({"id": key, "countdown": c.get("countdown")})

    gy_followers = [
        cid for cid in _ids(p.get("destroyedFollowers"))
        if (cat is None or cat.card(cid) is not None)
    ]
    board_followers = [
        cid for cid in (
            _cid(b) for b in (p.get("board") or [])
            if isinstance(b, dict) and str(b.get("type") or "follower") != "amulet"
        )
        if cid and (cat is None or cat.card(cid) is not None)
    ]
    entered = gy_followers + board_followers
    seen_entered = set(entered)
    for ak in dict.fromkeys(_ids(p.get("artifactKinds"))):
        if ak not in seen_entered and (cat is None or cat.card(ak) is not None):
            entered.append(ak)
            seen_entered.add(ak)

    side = {
        "class_id": 0,  # 调用方补（infer_class_id 需要 Catalog）
        "hp": _i(p.get("life"), 20),
        "max_hp": _i(p.get("maxLife")) or None,
        "pp": _i(p.get("pp")),
        "max_pp": _i(p.get("maxPp")),
        "evo": _i(p.get("ep")),
        "super_evo": _i(p.get("sep")),
        "turns_started": _i(p.get("turnCount")),
        "evolved_this_turn": bool(p.get("evolvedThisTurn")),
        "super_evolved_this_turn": bool(p.get("evolvedThisTurn")),
        "cards_played_this_turn": _i(p.get("combo")),
        "cooperation": _i(p.get("rally")),
        "shadows": _i(p.get("graveyardCount")),
        "extra_pp_available": bool(_extra_pp_available(p)),
        "extra_pp_uses": (int(bool(p.get("extraPpEarlyUsed"))) + int(bool(p.get("extraPpLateUsed")))),
        "hand": [], "hand_info": [],
        "deck": [], "deck_list": [],
        "graveyard": _ids(p.get("destroyedFollowers")),
        "played": _ids(p.get("publicSpent")),
        "entered": entered,
        "emblems": emblems,
        "board": _board(p.get("board"), cat, notes),
    }
    if viewer:
        hand = [h for h in (p.get("hand") or []) if isinstance(h, dict)]
        ids, info = [], []
        for h in hand:
            cid = _cid(h)
            if cid:
                ids.append(cid)
                mod = _i(h.get("costModifier")) + _i(h.get("tempCostDelta"))
                has_mod = bool(_i(h.get("costModifier")) or _i(h.get("tempCostDelta")))
                cost = max(0, cat.base_cost(cid) + mod) if (has_mod and cat is not None) else None
                info.append({
                    "cost": cost,
                    "spellboost": _i(h.get("boosts")),
                    "fusion_used": bool(h.get("fusedThisTurn")),
                })
        side["hand"] = ids
        side["hand_info"] = info
        side["deck"] = _ids(p.get("deck"))
        side["deck_list"] = _ids(p.get("initialDeck"))
        if not side["deck"]:
            notes.append("deck_empty")
    else:
        side["hand"] = _ids(p.get("publicHand"))
        side["hand_hidden"] = max(0, _i(p.get("handCount")) - len(side["hand"]))
        side["deck_count"] = _i(p.get("deckCount"))

        def _is_collectible(cid: int) -> bool:
            if cat is None:
                return True
            c = cat.card(cid)
            return bool(c and c.get("is_collectible", True))

        spent_cnt = Counter(cid for cid in _ids(p.get("publicSpent")) if _is_collectible(cid))
        gy_cnt = Counter(cid for cid in _ids(p.get("destroyedFollowers")) if _is_collectible(cid))
        board_cnt = Counter(
            cid for cid in (_cid(b) for b in (p.get("board") or []) if isinstance(b, dict))
            if cid and _is_collectible(cid)
        )
        merged: Counter = Counter(spent_cnt)
        for cid, cnt in gy_cnt.items():
            if cnt > merged[cid]:
                merged[cid] = cnt
        for cid, cnt in board_cnt.items():
            if cnt > merged[cid]:
                merged[cid] = cnt
        revealed: List[int] = []
        for cid in sorted(merged):
            revealed.extend([cid] * merged[cid])
        side["revealed"] = revealed
    return side


def build_live_spec(state_resp: dict, cat: Any, notes: Optional[List[str]] = None) -> dict:
    """GameStateResponse -> LiveSpec dict（viewer = yourSeat）。"""
    notes = notes if notes is not None else []
    seat = _i(state_resp.get("yourSeat"))
    battle = state_resp.get("battle") or {}
    me = (battle.get("first") if seat == 0 else battle.get("second")) or {}
    op = (battle.get("second") if seat == 0 else battle.get("first")) or {}
    me_side = _side(me, cat, viewer=True, notes=notes)
    op_side = _side(op, cat, viewer=False, notes=notes)
    from arena_bot import infer_class_id  # 延迟导入，避免循环依赖
    me_side["class_id"] = infer_class_id(me, cat)
    op_side["class_id"] = infer_class_id(op, cat)
    if not me_side["class_id"] or not op_side["class_id"]:
        notes.append("class_unknown")
    spec = {
        "seed": _i(state_resp.get("seq")) or 1,
        # turn 留空：让引擎按 me/opp 的 turns_started 之和推导，与 bench_pimc_v8 完全同口径
        "turn": None,
        "first": 0 if seat == 0 else 1,
        "me": me_side,
        "opp": op_side,
    }
    return spec


def match_legal(desc: dict, legal: List[dict]) -> Optional[dict]:
    """把 describe_action 的结果匹配到竞技场 legalActions 的某一项。"""
    typ = str(desc.get("type") or "")

    def f(mk: str, idx: Optional[int] = None, target: Optional[int] = None,
          card: Optional[int] = None) -> Optional[dict]:
        for a in legal:
            if not isinstance(a, dict):
                continue
            if str(a.get("actionType")) != "move":
                continue
            if str(a.get("moveKind") or "") != mk:
                continue
            if idx is not None and _i(a.get("index"), -1) != idx:
                continue
            if target is not None and _i(a.get("target"), -1) != target:
                continue
            if card is not None and _cid(a) and _cid(a) != card:
                continue
            return a
        return None

    if typ == "end_turn":
        for a in legal:
            if isinstance(a, dict) and str(a.get("actionType")) == "end_turn":
                return a
        return None
    if typ == "play":
        return f("Play", _i(desc.get("hand_slot")), None, _i(desc.get("card")) or None)
    if typ == "play_special":
        mt = str(desc.get("mode_type") or desc.get("mode") or "")
        mk = _MODE_TYPE_TO_MOVEKIND.get(mt)
        if mk:
            hit = f(mk, _i(desc.get("hand_slot")))
            if hit:
                return hit
        # 退一步：同一手牌槽位的任意特殊打出
        hs = _i(desc.get("hand_slot"))
        for a in legal:
            if str(a.get("actionType")) == "move" and _i(a.get("index"), -1) == hs \
                    and str(a.get("moveKind")) in ("PlayEnhanced", "PlayAsAccelerate",
                                                   "PlayAsAmulet", "Fuse"):
                return a
        return None
    if typ == "begin_fusion":
        return f("Fuse", _i(desc.get("hand_slot")))
    if typ == "attack":
        tgt = desc.get("target") or {}
        ai = _i(desc.get("attacker_slot"))
        if isinstance(tgt, dict) and str(tgt.get("zone")) == "leader":
            return f("AttackLeader", ai)
        slot = _i(tgt.get("slot")) if isinstance(tgt, dict) else None
        return f("Attack", ai, slot)
    if typ == "evolve":
        return f("Evolve", _i(desc.get("board_slot")))
    if typ == "activate":
        return f("Act", _i(desc.get("board_slot")))
    if typ == "super_evolve":
        return f("SuperEvolve", _i(desc.get("board_slot")))
    return None


class PimcBridge:
    """单局在线 PIMC：一个 NetServer + 一个 Teacher，每局 reset_game 重建 Teacher 隔离记忆。"""

    def __init__(self, model_path: str, dev: Any, threads: int = 4, cap: int = 2048,
                 seed: int = 20261215):
        import torch
        from net_v7 import load_net_any
        from bench_pimc_v8 import build_burst, make_serve_fn

        if not getattr(PimcBridge, "_bundle_loaded", False):
            swb_core.load_bundle(BUNDLE)
            PimcBridge._bundle_loaded = True

        self.dev = dev
        self.cat = None
        self.threads = max(1, int(threads))
        self._base_seed = int(seed)
        self._game_seq = 0
        net = load_net_any(str(model_path), dev)
        net.eval()
        if hasattr(net, "cache_card_emb_table"):
            net.cache_card_emb_table()
        self.net = net
        obs = torch.empty(cap * OBS_V3_SIZE, dtype=torch.uint8, pin_memory=True).numpy()
        val = torch.empty(cap, dtype=torch.float32, pin_memory=True).numpy()
        logits = torch.empty(cap * ACTION_SIZE, dtype=torch.float32, pin_memory=True).numpy()
        self.obs_buf, self.val_buf, self.logits_buf = obs, val, logits
        self.srv = swb_core.NetServer(make_serve_fn(net, dev, obs, val, logits),
                                      obs, val, logits, min_rows=64,
                                      max_wait_us=2000, obs_size=OBS_V3_SIZE)
        self._burst_ids: List[int] = (
            sorted(int(x) for x in build_burst()) if EXP.get("burst") else []
        )
        self.teacher = self._make_teacher(self._base_seed, threads=self.threads)
        self.hits = 0
        self.misses = 0
        self.idle = 0
        self.fallbacks: Dict[str, int] = {}
        self.ms: List[float] = []
        self._g_hits = 0
        self._g_misses = 0
        self._g_idle = 0
        self._g_fallbacks: Dict[str, int] = {}
        self._g_notes: Dict[str, int] = {}
        self._g_ms: List[float] = []

    def _make_teacher(self, seed: int, threads: Optional[int] = None) -> swb_core.Teacher:
        from bench_pimc_v8 import attach_arch_belief
        e = EXP
        t = swb_core.Teacher(
            worlds=e["worlds"], beam=e["beam"], per_root=1, max_depth=16,
            node_cap=e["node_cap"], reply=True, reply_beam=3, reply_depth=10,
            reply_node_cap=200, reply_firsts=e["reply_firsts"],
            reply_per_first=e["reply_per_first"], reply_cap=e["reply_cap"],
            lethal_budget=e["lethal_budget"],
            threads=max(1, int(threads if threads is not None else self.threads)),
            seed=int(seed),
            reply_lethal_budget=e["reply_lethal_budget"],
        )
        attach_arch_belief(t)
        t.set_heuristic(evo_point=float(e["heur"][0]), super_evo_point=float(e["heur"][1]))
        t.set_net(self.srv, alpha=float(e["alpha"]), prior_k=0, leaf_top=0, reply_leaf_top=0,
                  win_value=1.0, step_prior_k=int(e["step_prior_k"]),
                  reply_prior_k=int(e["reply_prior_k"]), neural_beam=False,
                  prior_beam=int(e["prior_beam"]), model_id=0)
        if self._burst_ids:
            t.set_burst_cards(self._burst_ids)
        return t

    def reset_game(self, seed: Optional[int] = None) -> None:
        """每局开始时重建 Teacher（复用 NetServer 与 net），隔离 TurnMemory 与本局统计。"""
        self._game_seq += 1
        use_seed = int(seed) if seed is not None else (self._base_seed + self._game_seq)
        self.teacher = self._make_teacher(use_seed, threads=self.threads)
        self._g_hits = 0
        self._g_misses = 0
        self._g_idle = 0
        self._g_fallbacks = {}
        self._g_notes = {}
        self._g_ms = []

    # ---------------- 统计 ----------------
    def _miss(self, why: str) -> None:
        self.misses += 1
        self.fallbacks[why] = self.fallbacks.get(why, 0) + 1
        self._g_misses += 1
        self._g_fallbacks[why] = self._g_fallbacks.get(why, 0) + 1

    def _record_idle(self, elapsed_ms: float) -> None:
        self.idle += 1
        self._g_idle += 1
        self.ms.append(elapsed_ms)
        self._g_ms.append(elapsed_ms)

    def _record_hit(self, elapsed_ms: float) -> None:
        self.hits += 1
        self._g_hits += 1
        self.ms.append(elapsed_ms)
        self._g_ms.append(elapsed_ms)

    @staticmethod
    def _fmt_stats(hits: int, misses: int, idle: int, fallbacks: Dict[str, int],
                   ms_list: List[float], notes: Optional[Dict[str, int]] = None) -> dict:
        n = hits + misses
        ms = sorted(ms_list)
        out = {
            "hits": hits, "misses": misses, "idle": idle,
            "hit_rate": round(hits / n * 100, 1) if n else 0.0,
            "fallbacks": dict(sorted(fallbacks.items(), key=lambda kv: -kv[1])),
            "ms_mean": round(sum(ms) / len(ms), 1) if ms else 0.0,
            "ms_p95": round(ms[int(len(ms) * 0.95)] if ms else 0.0, 1),
            "ms_max": round(ms[-1], 1) if ms else 0.0,
        }
        if notes is not None:
            out["notes"] = dict(sorted(notes.items(), key=lambda kv: -kv[1]))
            out["ms_total"] = round(sum(ms), 1)
        return out

    def stats(self) -> dict:
        return self._fmt_stats(self.hits, self.misses, self.idle, self.fallbacks, self.ms)

    def game_stats(self) -> dict:
        return self._fmt_stats(self._g_hits, self._g_misses, self._g_idle,
                               self._g_fallbacks, self._g_ms, self._g_notes)

    def _resolve_extra_pp(self, g: Any, aid: int, an: dict, legal: List[dict]) -> Optional[Tuple[dict, Any, dict, int]]:
        """当 PIMC 首选 use_extra_pp 时，在克隆局面上 step 后取紧随动作映射回 SV AiRENA legalActions。"""
        g_tmp = g.clone_game()
        g_tmp.step(int(aid))
        line = [int(x) for x in (an.get("line") or [])]
        if len(line) >= 2 and line[0] == int(aid):
            next_aid = line[1]
            raw2 = swb_core.describe_action(g_tmp, next_aid)
            if raw2:
                try:
                    d2 = json.loads(raw2)
                except Exception:
                    d2 = {}
                if str(d2.get("type") or "") not in ("use_extra_pp", "end_turn"):
                    hit2 = match_legal(d2, legal)
                    if hit2:
                        return hit2, g_tmp, {"line": line[1:]}, next_aid

        # an["line"] 首位不是该 aid、无后续、或未命中 legal：用干净临时 Teacher 对 g_tmp 再分析一步
        tmp_t = self._make_teacher(self._base_seed + self._game_seq + 1000003, threads=1)
        an2 = tmp_t.analyze(g_tmp)
        pairs2 = sorted(((int(a), float(s)) for a, s in (an2.get("q") or [])), key=lambda kv: -kv[1])
        for next_aid, _ in pairs2:
            raw2 = swb_core.describe_action(g_tmp, int(next_aid))
            if not raw2:
                continue
            try:
                d2 = json.loads(raw2)
            except Exception:
                continue
            if str(d2.get("type") or "") in ("use_extra_pp", "end_turn"):
                continue
            hit2 = match_legal(d2, legal)
            if hit2:
                return hit2, g_tmp, an2, int(next_aid)
        return None

    def _build_payload(self, seq: int, hit: dict, an: dict, g: Any, net: Any,
                       dev: Any, state_resp: dict, cat: Any, aid: int) -> dict:
        payload = {
            "expectedSeq": seq,
            "actionType": str(hit.get("actionType")),
            "moveKind": hit.get("moveKind"),
        }
        for k in ("index", "cardId", "target", "targetCardId"):
            if hit.get(k) is not None:
                payload[k] = _i(hit.get(k))
        ch = hit.get("choices")
        if ch and len(ch) > 1:
            try:
                c0 = self._pick(an, g, hit, ch, net, dev, state_resp, cat, aid=aid)
            except Exception:
                c0 = _i(ch[0])
            payload["choices"] = [c0]
        elif ch:
            payload["choices"] = [_i(ch[0])]
        return payload

    # ---------------- 决策 ----------------
    def choose(self, state_resp: dict, cat: Any, net: Any, dev: Any) -> Optional[dict]:
        t0 = time.perf_counter()
        use_net = net or self.net
        try:
            notes: List[str] = []
            spec = build_live_spec(state_resp, cat, notes)
            for n in set(notes):
                self._g_notes[n] = self._g_notes.get(n, 0) + 1
            if any(n.startswith(("class_unknown",)) for n in notes):
                self._miss("class_unknown")
                dt = (time.perf_counter() - t0) * 1000.0
                self.ms.append(dt)
                self._g_ms.append(dt)
                return None
            g = swb_core.live_position(json.dumps(spec))
            an = self.teacher.analyze(g)
            legal = [a for a in (state_resp.get("legalActions") or []) if isinstance(a, dict)]
            q = list(an.get("q") or [])
            # q 是 [(action_id, score), ...]
            pairs = [(int(a), float(s)) for a, s in q]
            pairs.sort(key=lambda kv: -kv[1])
            order = [a for a, _ in pairs]
            if not order:
                self._record_idle((time.perf_counter() - t0) * 1000.0)
                return None
            descs: Dict[int, dict] = {}
            for aid in order:
                raw = swb_core.describe_action(g, int(aid))
                if not raw:
                    continue
                try:
                    descs[int(aid)] = json.loads(raw)
                except Exception:
                    continue
            seq = _i(state_resp.get("seq"))
            for aid in order:
                desc = descs.get(int(aid))
                if not desc:
                    continue
                if str(desc.get("type")) == "use_extra_pp":
                    resolved = self._resolve_extra_pp(g, int(aid), an, legal)
                    if not resolved:
                        continue
                    hit2, g_pick, an_pick, aid_pick = resolved
                    payload = self._build_payload(
                        seq, hit2, an_pick, g_pick, use_net, dev, state_resp, cat, aid_pick
                    )
                    self._record_hit((time.perf_counter() - t0) * 1000.0)
                    return payload
                hit = match_legal(desc, legal)
                if not hit:
                    continue
                payload = self._build_payload(
                    seq, hit, an, g, use_net, dev, state_resp, cat, int(aid)
                )
                self._record_hit((time.perf_counter() - t0) * 1000.0)
                return payload
            self._miss("no_legal_match")
            lethal_flag = 1 if (an.get("all_lethal") or an.get("lethal_worlds")) else 0
            for aid in order[:2]:
                d_top = descs.get(int(aid)) or {}
                slot = (d_top.get("hand_slot") if "hand_slot" in d_top else
                        (d_top.get("board_slot") if "board_slot" in d_top else d_top.get("attacker_slot")))
                card_id = d_top.get("card") or d_top.get("attacker") or ""
                tag = f"nlm:seq={seq}:lethal={lethal_flag}:{d_top.get('type')}/{slot}/{card_id}"
                self._g_notes[tag] = self._g_notes.get(tag, 0) + 1
        except Exception as exc:  # 任何异常都不允许打断对局
            self._miss(f"exc:{type(exc).__name__}")
        dt = (time.perf_counter() - t0) * 1000.0
        self.ms.append(dt)
        self._g_ms.append(dt)
        return None

    def _pick(self, an: dict, g: Any, hit: dict, choices: List[Any], net: Any,
              dev: Any, state_resp: dict, cat: Any, aid: Optional[int] = None) -> int:
        from arena_bot import _pick_choice, battle_to_obs_v3
        vals = [_i(c) for c in choices]
        use_net = net or self.net
        try:
            # 1) 从首动开始沿共识线逐步 step，命中 choose 时提取 option / option_index
            line = [int(x) for x in (an.get("line") or [])[:10]]
            if line and (aid is None or line[0] == int(aid)):
                g_sim = g.clone_game()
                for step_aid in line:
                    d = json.loads(swb_core.describe_action(g_sim, step_aid))
                    if str(d.get("type")) == "choose":
                        opt = d.get("option") or {}
                        tgt = opt.get("target") if isinstance(opt, dict) else {}
                        card = _i(tgt.get("card")) if isinstance(tgt, dict) else 0
                        if card and card in vals:
                            return card
                        oi = _i(d.get("option_index"), -1)
                        if oi in vals:
                            return oi
                        break
                    g_sim.step(step_aid)
        except Exception:
            pass
        # 2) 回退：现有选择头
        obs = battle_to_obs_v3(state_resp, cat)
        c0, _ = _pick_choice(use_net, dev, obs, state_resp, cat, hit, choices)
        return _i(c0, vals[0] if vals else 0)