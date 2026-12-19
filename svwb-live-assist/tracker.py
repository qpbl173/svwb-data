# -*- coding: utf-8 -*-
"""对局状态追踪器：维护我方卡组初始表、剩余牌库/抽牌概率、对手已公开牌集合与手动覆盖合并。"""
from __future__ import annotations

import copy
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import advisor
from advisor import CARD_META, CLASS_CN, COLLECTIBLE_IDS, VALID_CLASS_IDS, AdvisorError

LIVE_DIR = advisor.LIVE_DIR


def _clamp_int(v: Any, lo: int, hi: int, default: int) -> int:
    try:
        n = int(round(float(v)))
    except Exception:
        n = default
    return max(lo, min(hi, n))


def _fmt_now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _blank_side(class_id: int) -> dict:
    return {
        "class_id": int(class_id),
        "hp": 20,
        "max_hp": 20,
        "pp": 0,
        "max_pp": 0,
        "evo": 2,
        "super_evo": 2,
        "turns_started": 0,
        "evolved_this_turn": False,
        "super_evolved_this_turn": False,
        "cards_played_this_turn": 0,
        "shadows": 0,
        "extra_pp_available": False,
        "extra_pp_uses": 0,
        "hand": [],
        "hand_count": 0,
        "hand_confidence": [],
        "hand_alternatives": [],
        "deck": [],
        "deck_count": 0,
        "deck_list": [],
        "graveyard": [],
        "graveyard_count": 0,
        "played": [],
        "entered": [],
        "board": [],
        "emblems": [],
    }


class LiveTracker:
    def __init__(self):
        self._lock = threading.RLock()
        self.revision = 0
        self.session_started_at = ""
        self.deck: Optional[dict] = None
        # 对手已公开牌多重集：每张可收集卡最多计 3 张
        self.opp_public_counts: Dict[int, int] = {}
        self.opp_public: List[int] = []
        self.opp_public_set = set()
        self.last_source = "未开局"
        self.has_parsed = False
        self.opp_class_confirmed = False
        self._hand_lock: List[dict] = []
        self.state = {}
        self.session_started_at = ""
        # 对局事件日志状态机（最近 60 条；snapshot 只暴露最近 30 条）
        self.event_log: List[dict] = []
        self._evt_seq = 0
        # 场面实体 uid 轨道：{"me": [...], "opp": [...]}，每条含 uid/card_id/kind/slot/entered_turn/
        # attacked_this_turn/attacks_used/evolved_this_turn/... 用于跨帧实体匹配与日志仲裁
        self._unit_tracks: Dict[str, List[dict]] = {"me": [], "opp": []}
        self._uid_seq: Dict[str, int] = {"me": 0, "opp": 0}
        self._last_turn_key: Optional[tuple] = None

    # ------------------------------------------------------------------
    def reset(self, deck_id: Optional[str] = None, class_id: Optional[int] = None,
              opp_class_id: int = 1, first: int = 0, model_id: str = advisor.DEFAULT_MODEL_ID,
              search_depth: Optional[str] = None, deck_obj: Optional[dict] = None,
              opp_class_confirmed: bool = False) -> dict:
        with self._lock:
            deck = copy.deepcopy(deck_obj) if (isinstance(deck_obj, dict) and deck_obj.get("card_ids")) else None
            if deck is None and deck_id:
                deck = advisor.get_deck_by_id(str(deck_id))
            if deck is None:
                decks = advisor.load_decks()
                if class_id in VALID_CLASS_IDS:
                    cands = [d for d in decks if d["class_id"] == class_id]
                    deck = cands[0] if cands else None
                elif deck_id and not decks:
                    deck = None
            if deck is None and deck_id:
                raise AdvisorError(f"找不到卡组：{deck_id}")
            if deck is None:
                raise AdvisorError("请先选择我方卡组（卡组列表为空或卡组无效）")
            opp_class_id = int(opp_class_id) if int(opp_class_id) in VALID_CLASS_IDS else 1
            first = 1 if int(first) == 1 else 0
            model_id = model_id if model_id in advisor.MODEL_SPECS else advisor.DEFAULT_MODEL_ID
            self.deck = copy.deepcopy(deck)
            self.opp_public_counts = {}
            self.opp_public = []
            self.opp_public_set = set()
            self.last_source = "新开一局"
            self.has_parsed = False
            self.opp_class_confirmed = bool(opp_class_confirmed)
            self._hand_lock = []
            self.event_log = []
            self._evt_seq = 0
            self._unit_tracks = {"me": [], "opp": []}
            self._uid_seq = {"me": 0, "opp": 0}
            self._last_turn_key = None
            me = _blank_side(deck["class_id"])
            opp = _blank_side(opp_class_id)
            ids = [int(x) for x in deck["card_ids"]]
            me["hand"] = []
            me["hand_count"] = 0
            me["deck_list"] = list(ids)
            me["deck"] = list(ids)
            me["deck_count"] = len(ids)
            me["graveyard_count"] = 0
            # 后手（first=1 表示对手先手）默认拥有额外 PP
            me["extra_pp_available"] = bool(first == 1)
            me["extra_pp_uses"] = 0
            opp["hand_count"] = 4
            opp["deck_count"] = 36
            sd = search_depth if search_depth in advisor.SEARCH_PROFILES else advisor.DEFAULT_SEARCH_DEPTH
            st = {
                "session_started_at": _fmt_now(),
                "deck_id": deck["id"],
                "deck_name": deck["name"],
                "archetype": deck.get("archetype", ""),
                "model_id": model_id,
                "search_depth": sd,
                "turn": 1,
                "first": first,
                "my_turn": True,
                "me": me,
                "opp": opp,
                "recognition": {"source": "新开一局", "confidence": 1.0, "updated_at": _fmt_now()},
            }
            self.state = st
            self._sync_turns_started()
            self._derive_deck()
            self._collect_opp_public()
            self.session_started_at = _fmt_now()
            self.revision += 1
            return self.snapshot()

    # ------------------------------------------------------------------
    def _sync_turns_started(self):
        st = self.state
        turn = _clamp_int(st.get("turn"), 1, 60, 1)
        st["turn"] = turn
        first = 1 if int(st.get("first", 0)) == 1 else 0
        st["first"] = first
        if first == 0:
            me_ts, opp_ts = (turn + 1) // 2, turn // 2
        else:
            me_ts, opp_ts = turn // 2, (turn + 1) // 2
        st["me"]["turns_started"] = me_ts
        st["opp"]["turns_started"] = opp_ts

    def _derive_deck(self):
        """根据初始 40 张表与当前可见区域（手牌/场面/墓地）推导剩余牌库与抽牌概率。"""
        st = self.state
        me = st["me"]
        initial = [int(x) for x in (me.get("deck_list") or []) if int(x) in COLLECTIBLE_IDS]
        if len(initial) < 40 and self.deck:
            initial = [int(x) for x in self.deck.get("card_ids") or [] if int(x) in COLLECTIBLE_IDS]
            me["deck_list"] = list(initial)
        if not initial:
            me["deck"] = []
            me["deck_count"] = 0
            return
        init_counts = Counter(initial)
        remain = Counter(init_counts)
        # 可见的已离开牌库的卡：手牌、场面、墓地
        seen: List[int] = []
        for c in me.get("hand") or []:
            if int(c) in init_counts:
                seen.append(int(c))
        for b in me.get("board") or []:
            cid = int(b.get("card", 0))
            if cid in init_counts:
                seen.append(cid)
        for c in me.get("graveyard") or []:
            if int(c) in init_counts:
                seen.append(int(c))
        for cid in seen:
            if remain[cid] > 0:
                remain[cid] -= 1
        target = _clamp_int(me.get("deck_count"), 0, 40, sum(remain.values()))
        cur = sum(remain.values())
        # 与 OCR/手动牌库数对齐：多退少补（保持总张数严格等于 deck_count）
        if cur < target:
            need = target - cur
            for cid in initial:
                can = init_counts[cid] - remain[cid]
                if can <= 0:
                    continue
                add = min(can, need)
                remain[cid] += add
                need -= add
                if need <= 0:
                    break
        elif cur > target:
            excess = cur - target
            for cid in sorted(remain.keys(), key=lambda c: (-CARD_META.get(c, {}).get("cost", 0), c)):
                if excess <= 0:
                    break
                take = min(remain[cid], excess)
                remain[cid] -= take
                excess -= take
        deck: List[int] = []
        for cid in sorted(remain.keys(), key=lambda c: (CARD_META.get(c, {}).get("cost", 0), c)):
            deck.extend([cid] * int(remain[cid]))
        me["deck"] = deck
        me["deck_count"] = len(deck)
        for side in ("me", "opp"):
            s = st[side]
            s["graveyard_count"] = len(s.get("graveyard") or [])
        if len(me.get("board") or []) > 7:
            me["board"] = me["board"][:7]
        if len(st["opp"].get("board") or []) > 7:
            st["opp"]["board"] = st["opp"]["board"][:7]

    def _collect_opp_public(self):
        """对手公开牌按多重集累积：取 max(历史计数, 当前对手场面数 + 墓地数)，单卡上限 3。"""
        opp = self.state["opp"]
        cur: Counter = Counter()
        for b in opp.get("board") or []:
            try:
                cid = int(b.get("card", 0))
            except Exception:
                continue
            if cid in COLLECTIBLE_IDS:
                cur[cid] += 1
        for x in opp.get("graveyard") or []:
            try:
                cid = int(x)
            except Exception:
                continue
            if cid in COLLECTIBLE_IDS:
                cur[cid] += 1
        for cid, n in cur.items():
            old = int(self.opp_public_counts.get(cid, 0))
            self.opp_public_counts[cid] = min(3, max(old, int(n)))
        expanded: List[int] = []
        for cid, n in self.opp_public_counts.items():
            expanded.extend([cid] * max(1, min(3, int(n))))
        self.opp_public = expanded
        self.opp_public_set = set(self.opp_public_counts.keys())
        # revealed 保留重复张数供 LiveSpec / 形态推断使用
        opp["revealed"] = list(expanded)

    # ------------------------------------------------------------------
    @staticmethod
    def _default_countdown(meta: Optional[dict]) -> Optional[int]:
        """卡表默认倒数：countdown 缺失时回落 play_modes 中结晶模式的 countdown（如 奇迹独角兔 默认 3）。"""
        if not isinstance(meta, dict):
            return None
        cd = meta.get("countdown")
        if cd is not None:
            return cd
        for pm in (meta.get("play_modes") or []):
            if not isinstance(pm, dict):
                continue
            if str(pm.get("mode_type") or "").lower() == "crystallize" or str(pm.get("resulting_card_type") or "") == "护符":
                if pm.get("countdown") is not None:
                    return pm.get("countdown")
        return None

    def _add_event(self, turn: int, side: str, etype: str, text: str) -> dict:
        self._evt_seq += 1
        ev = {
            "id": int(self._evt_seq), "turn": int(turn or 0), "side": str(side),
            "type": str(etype), "text": str(text), "at": time.strftime("%H:%M:%S"),
        }
        self.event_log.append(ev)
        if len(self.event_log) > 60:
            self.event_log = self.event_log[-60:]
        return ev

    # ------------------------------------------------------------------
    def apply_parsed(self, parsed: Dict, source: str = "画面识别") -> dict:
        """合并单帧稳定识别结果（缺项/None 不覆盖上一帧）。"""
        with self._lock:
            if not isinstance(parsed, dict) or not self.state:
                return self.snapshot()
            st = self.state
            # 事件日志状态机所需的「合并前基线」
            _me0, _opp0 = st.get("me") or {}, st.get("opp") or {}
            prev_base = {
                "my_turn": bool(st.get("my_turn")),
                "me_max_pp": int(_me0.get("max_pp") or 0),
                "pp": int(_me0.get("pp") or 0),
                "hand_len": len(_me0.get("hand") or []),
                "me_evo": int(_me0.get("evo") or 0),
                "me_sep": int(_me0.get("super_evo") or 0),
                "opp_hp": _opp0.get("hp"),
                "me_board": copy.deepcopy(_me0.get("board") or []),
                "opp_board": copy.deepcopy(_opp0.get("board") or []),
                "has_parsed": bool(self.has_parsed),
            }
            if parsed.get("turn") is not None:
                st["turn"] = _clamp_int(parsed["turn"], 1, 60, st.get("turn", 1))
            if parsed.get("first") is not None:
                st["first"] = 1 if int(parsed["first"]) == 1 else 0
            if parsed.get("my_turn") is not None:
                st["my_turn"] = bool(parsed["my_turn"])
            for side in ("me", "opp"):
                src = parsed.get(side)
                if not isinstance(src, dict):
                    continue
                dst = st[side]
                for key, lo, hi in (
                    ("hp", 0, 99), ("max_hp", 1, 99), ("pp", 0, 10), ("max_pp", 0, 10),
                    ("evo", 0, 9), ("super_evo", 0, 9), ("shadows", 0, 99),
                    ("cards_played_this_turn", 0, 20), ("extra_pp_uses", 0, 5),
                    ("hand_count", 0, 10), ("deck_count", 0, 60), ("graveyard_count", 0, 60),
                ):
                    val = src.get(key)
                    if val is not None:
                        clamped = _clamp_int(val, lo, hi, dst.get(key, lo))
                        if key == "deck_count" and self.has_parsed:
                            prev_deck = dst.get("deck_count")
                            if prev_deck is not None and int(prev_deck) >= 15 and (int(prev_deck) - clamped) > 12:
                                continue
                        dst[key] = clamped
                for bk in ("evolved_this_turn", "super_evolved_this_turn", "extra_pp_available"):
                    if bk in src and src.get(bk) is not None:
                        dst[bk] = bool(src[bk])
                if side == "opp" and src.get("class_id") is not None:
                    oc = _clamp_int(src["class_id"], 0, 7, dst.get("class_id", 1))
                    if oc in VALID_CLASS_IDS:
                        self.opp_class_confirmed = True
                    if oc in VALID_CLASS_IDS and oc != dst.get("class_id"):
                        dst["class_id"] = oc
                        # 职业改变时清空旧职业的公开牌累积
                        self.opp_public_counts = {}
                        self.opp_public = []
                        self.opp_public_set = set()
                # 场面：识别结果为空列表也代表「确认空场」；None 则保留上一帧
                if "board" in src and src["board"] is not None:
                    dst["board"] = self._merge_board_from_parsed(dst.get("board") or [], src["board"])
                # 手牌：跨帧左牌锁定 + 40 张卡组携带上限约束
                if side == "me" and "hand" in src and src["hand"] is not None:
                    raw_hand = []
                    for c in src["hand"]:
                        vc = advisor._valid_cid(c)
                        if vc is not None:
                            raw_hand.append(vc)
                    raw_hand = raw_hand[:10]
                    conf_in = list(src.get("hand_confidence") or [])
                    alt_in = list(src.get("hand_alternatives") or [])
                    cost_in = list(src.get("hand_costs") or [])
                    confs = [float(conf_in[i]) if i < len(conf_in) else 0.5 for i in range(len(raw_hand))]
                    alts = [list(alt_in[i]) if i < len(alt_in) and isinstance(alt_in[i], list) else [] for i in range(len(raw_hand))]
                    scosts = [cost_in[i] if i < len(cost_in) else None for i in range(len(raw_hand))]

                    # 1) 跨帧手牌序列锁定：左侧老牌重叠导致低置信 (<0.58) 时沿用上一帧高置信 (>=0.72) 锁定牌
                    #    收起态（卡宽明显偏小/仅露极窄左缘）且数量未减少时，低置信新识别优先保留展开态高置信锁定
                    prev_lock = self._hand_lock
                    compact_hand = bool(src.get("hand_compact"))
                    count_not_decreased = bool(prev_lock) and len(raw_hand) >= len(prev_lock)
                    if prev_lock and (len(raw_hand) in (len(prev_lock), len(prev_lock) + 1) or (compact_hand and count_not_decreased)):
                        for i in range(min(len(raw_hand), len(prev_lock))):
                            pl = prev_lock[i]
                            pl_conf = float(pl.get("confidence", 0.0))
                            if pl_conf < 0.72:
                                continue
                            if compact_hand and count_not_decreased:
                                if confs[i] >= 0.72:
                                    continue
                            elif confs[i] >= 0.58:
                                continue
                            pl_cost = pl.get("cost")
                            cur_cost = scosts[i]
                            if (not compact_hand) and cur_cost is not None and pl_cost is not None and int(cur_cost) != int(pl_cost):
                                continue
                            old_cid = int(pl["card_id"])
                            if old_cid in CARD_META:
                                raw_hand[i] = old_cid
                                confs[i] = max(confs[i], pl_conf)

                    # 2) 40 张卡组张数上限约束
                    deck_ref = st["me"].get("deck_list") or []
                    if deck_ref and raw_hand:
                        from vision.hud_reader import enforce_hand_deck_limits
                        h_items = [{
                            "card_id": raw_hand[i],
                            "name": CARD_META[raw_hand[i]]["name"],
                            "confidence": confs[i],
                            "score": confs[i],
                            "alternatives": alts[i],
                        } for i in range(len(raw_hand))]
                        enforce_hand_deck_limits(h_items, deck_ref, meta_map=CARD_META)
                        raw_hand = [int(x["card_id"]) for x in h_items]
                        confs = [float(x.get("confidence", confs[i])) for i, x in enumerate(h_items)]

                    dst["hand"] = raw_hand
                    dst["hand_confidence"] = [round(c, 3) for c in confs]
                    dst["hand_alternatives"] = alts
                    # 实时手牌费用（减费/增费）写入 hand_info，供 advisor.build_live_spec() 的 PIMC 决策读取；
                    # 缺失、非法或在低置信收起态下回落卡表基础费用，避免叠卡误读污染费用。
                    hand_info = []
                    for i, cid in enumerate(raw_hand):
                        meta_c = CARD_META.get(cid) or {}
                        base_cost = _clamp_int(meta_c.get("cost"), 0, 99, 0)
                        eff_cost = base_cost
                        cur_cost = scosts[i] if i < len(scosts) else None
                        conf_i = conf_in[i] if i < len(conf_in) else None
                        low_conf = False
                        if conf_i is not None:
                            try:
                                cf = float(conf_i)
                                low_conf = cf < 0.58 or (compact_hand and cf < 0.72)
                            except Exception:  # noqa: BLE001
                                low_conf = True
                        elif compact_hand:
                            low_conf = True
                        if cur_cost is not None and not low_conf:
                            try:
                                cval = int(round(float(cur_cost)))
                            except Exception:  # noqa: BLE001
                                cval = None
                            if cval is not None and 0 <= cval <= 12:
                                eff_cost = cval
                        hand_info.append({"cost": int(eff_cost)})
                    dst["hand_info"] = hand_info
                    new_lock = []
                    for i, cid in enumerate(raw_hand):
                        entry = {
                            "card_id": cid,
                            "cost": (CARD_META.get(cid) or {}).get("cost"),
                            "confidence": confs[i],
                        }
                        if compact_hand and i < len(prev_lock):
                            pl = prev_lock[i]
                            if float(pl.get("confidence", 0.0)) >= 0.72 and confs[i] < 0.72:
                                # 收起态低置信帧不覆盖此前展开态高置信锁定
                                entry = dict(pl)
                        new_lock.append(entry)
                    self._hand_lock = new_lock
                    if src.get("hand_count") is None and not dst.get("hand_count"):
                        dst["hand_count"] = len(dst["hand"])
                # 最近一帧的 OCR 数字 / 置信度供前端调试
                if isinstance(src.get("ocr"), dict):
                    dst["last_ocr"] = src["ocr"]
            st["recognition"] = {
                "source": source,
                "updated_at": _fmt_now(),
                "confidence": parsed.get("confidence", 0.9),
            }
            self.last_source = source
            self.has_parsed = True
            self._sync_turns_started()
            try:
                self._process_events(prev_base)
            except Exception:  # noqa: BLE001
                pass
            self._collect_opp_public()
            # 战斗帧额外保险：对手场面出现高置信(>=0.45)非中立职业卡且指向统一新职业时，自动单向纠偏 opp.class_id
            opp_st = st["opp"]
            board_classes = {
                int(CARD_META[b["card"]]["class_id"])
                for b in (opp_st.get("board") or [])
                if float(b.get("confidence", 0.0) or 0.0) >= 0.45
                and (CARD_META.get(int(b.get("card") or 0)) or {}).get("class_id") in VALID_CLASS_IDS
            }
            if len(board_classes) == 1:
                new_opp_cls = next(iter(board_classes))
                if new_opp_cls != opp_st.get("class_id"):
                    pub_classes = {
                        int(CARD_META[c]["class_id"])
                        for c in self.opp_public
                        if (CARD_META.get(int(c)) or {}).get("class_id") in VALID_CLASS_IDS
                    }
                    if (not self.opp_class_confirmed) or (pub_classes == {new_opp_cls}):
                        opp_st["class_id"] = new_opp_cls
                        self.opp_class_confirmed = True
                        self.opp_public_counts = {}
                        self.opp_public = []
                        self.opp_public_set = set()
                        self._collect_opp_public()
            self._derive_deck()
            self.revision += 1
            return self.snapshot()

    @staticmethod
    def _merge_board_from_parsed(prev: List[dict], raw_board: List[Any]) -> List[dict]:
        """把 pipeline 返回的槽位列表（长度 5，空槽为 None）合并为紧凑或带 slot 的场面列表。"""
        out: List[dict] = []
        if not isinstance(raw_board, list):
            return prev
        for item in raw_board:
            if not isinstance(item, dict):
                continue
            cid = advisor._valid_cid(item.get("card") if item.get("card") is not None else item.get("card_id"))
            if cid is None:
                continue
            meta = CARD_META[cid]
            slot = item.get("slot")
            # 护符判定：尊重 pipeline 给出的 kind=="amulet"（结晶随从护符如 奇迹独角兔 也走护符分支，不再被打回随从）
            is_amulet = (str(item.get("kind") or "").lower() == "amulet") or (meta["card_type"] == "护符")
            if is_amulet:
                cd_in = item.get("countdown")
                cd = cd_in if cd_in is not None else LiveTracker._default_countdown(meta)
                b = {
                    "kind": "amulet", "card": cid, "slot": slot,
                    "countdown": cd,
                    "countdown_src": item.get("countdown_src") or ("ocr" if cd_in is not None else "meta"),
                    "activated": bool(item.get("activated", False)),
                    "confidence": round(float(item.get("confidence", 0.0) or 0.0), 3),
                    "score": round(float(item.get("score", 0.0) or 0.0), 3),
                }
            else:
                b = {
                    "kind": "unit", "card": cid, "slot": slot,
                    "atk": _clamp_int(item.get("atk"), 0, 99, meta.get("attack") or 0),
                    "hp": _clamp_int(item.get("hp"), 1, 99, meta.get("health") or 1),
                    "max_hp": _clamp_int(item.get("max_hp"), 1, 99, meta.get("health") or 1),
                    "summoned_this_turn": bool(item.get("summoned_this_turn", False)),
                    "attacked": bool(item.get("attacked", False)),
                    "evolved": bool(item.get("evolved", False)),
                    "super_evolved": bool(item.get("super_evolved", False)),
                    "guarded": bool(item.get("guarded", False)),
                    "kw": list(item.get("kw") or []),
                    "confidence": round(float(item.get("confidence", 0.0) or 0.0), 3),
                    "score": round(float(item.get("score", 0.0) or 0.0), 3),
                }
                # vision_v2 攻击态透传（can_attack / leader_attack / attacks_remaining）
                if item.get("can_attack") is not None:
                    b["can_attack"] = bool(item.get("can_attack"))
                    b["leader_attack"] = bool(item.get("leader_attack", b["can_attack"]))
                    b["attacks_remaining"] = 0 if b["can_attack"] is False else int(item.get("attacks_remaining", 1) if item.get("attacks_remaining") is not None else 1)
                elif item.get("leader_attack") is not None:
                    b["leader_attack"] = bool(item.get("leader_attack"))
                # 视觉原始信号留档（三层仲裁后写入最终的 can_attack/leader_attack）
                b["vis_can_attack"] = bool(item.get("can_attack", False))
                b["vis_leader_attack"] = bool(item.get("leader_attack", False))
                b["vis_rush_only"] = bool(item.get("vis_rush_only", False))
            # 物理槽位追踪锚点（归一化横坐标）：用于跨帧按物理位置匹配实体 uid
            _ctr = item.get("center")
            if isinstance(_ctr, (list, tuple)) and len(_ctr) >= 2:
                try:
                    b["center"] = [float(_ctr[0]), float(_ctr[1])]
                    b["cx_n"] = float(_ctr[0])
                except Exception:  # noqa: BLE001
                    pass
            elif item.get("cx_n") is not None:
                try:
                    b["cx_n"] = float(item.get("cx_n"))
                    b["center"] = [b["cx_n"], float(item.get("cy_n") or 0.0)]
                except Exception:  # noqa: BLE001
                    pass
            out.append(b)
        out.sort(key=lambda x: (x.get("slot") if x.get("slot") is not None else 99))
        return out[:7]

    # ------------------------------------------------------------------
    def _process_events(self, prev: dict) -> None:
        """对局事件日志状态机 + 可攻击态三层仲裁（日志规则/卡牌词条 为主，视觉外环为强信号纠偏）。"""
        st = self.state
        me = st.get("me") or {}
        opp = st.get("opp") or {}
        turn = int(st.get("turn") or 1)
        my_turn = bool(st.get("my_turn"))
        me_board: List[dict] = list(me.get("board") or [])
        opp_board: List[dict] = list(opp.get("board") or [])
        prev_has_parsed = bool(prev.get("has_parsed", True))

        # ---------- 1) TURN_START ----------
        cur_max_pp = int(me.get("max_pp") or 0)
        prev_max_pp = int(prev.get("me_max_pp") or 0)
        cur_pp0 = int(me.get("pp") or 0)
        prev_pp0 = int(prev.get("pp") or 0)
        # 满费（10 PP）时 pp 由低恢复至 max_pp 也视为新回合开始（回合数识别滞后/未变化的兜底）
        pp_refilled = bool(cur_max_pp >= 10 and cur_pp0 >= cur_max_pp and prev_pp0 < cur_max_pp)
        tkey = (turn, cur_max_pp, bool(my_turn))
        if prev_has_parsed and my_turn and ((not prev.get("my_turn")) or cur_max_pp > prev_max_pp or pp_refilled) \
                and (tkey != self._last_turn_key or pp_refilled):
            self._last_turn_key = tkey
            for tr in self._unit_tracks.get("me", []):
                if int(tr.get("entered_turn", 0)) >= turn:
                    tr["entered_turn"] = max(1, turn - 1)
                tr["attacked_this_turn"] = False
                tr["attacks_used"] = 0
                tr["evolved_this_turn"] = False
                tr["super_evolved_this_turn"] = False
                tr["cold_start"] = False
            for b in me_board:
                if b.get("kind") == "unit":
                    b["summoned_this_turn"] = False
                    b["attacked"] = False
            me["evolved_this_turn"] = False
            me["super_evolved_this_turn"] = False
            me["cards_played_this_turn"] = 0
            self._add_event(turn, "me", "TURN_START", f"T{turn} 我方回合开始")

        # ---------- 2) 实体 uid 跨帧匹配：SUMMON / DESTROY / EVOLVE / SUPER_EVOLVE ----------
        def _kw_list(cid: int) -> List[str]:
            return [str(k) for k in ((CARD_META.get(cid) or {}).get("keywords") or [])]

        def _summon_suffix(cid: int, kind: str) -> str:
            if kind != "unit":
                return ""
            kw = _kw_list(cid)
            if any("疾驰" in k for k in kw):
                return "（疾驰·可打脸）"
            if any("突进" in k for k in kw):
                return "（突进·仅解场）"
            return "（本回合不可攻）"

        evo_evt_this_frame = False
        sep_evt_this_frame = False
        track_by_uid: Dict[str, dict] = {}
        HIGH_CONF = 0.62
        LOCK_CONFIRM_FRAMES = 3
        PHYS_CX_TOL = 0.08

        def _cx_norm(item: dict) -> Optional[float]:
            c = item.get("center")
            if isinstance(c, (list, tuple)) and len(c) >= 2:
                try:
                    return float(c[0])
                except Exception:  # noqa: BLE001
                    pass
            v = item.get("cx_n")
            if v is not None:
                try:
                    return float(v)
                except Exception:  # noqa: BLE001
                    pass
            v = item.get("center_x")
            if v is not None:
                try:
                    return float(v)
                except Exception:  # noqa: BLE001
                    pass
            return None

        def _is_high_conf(item: dict) -> bool:
            for k in ("confidence", "score"):
                v = item.get(k)
                if v is not None:
                    try:
                        return float(v) >= HIGH_CONF
                    except Exception:  # noqa: BLE001
                        pass
            return False

        for side, board in (("me", me_board), ("opp", opp_board)):
            old_tracks = self._unit_tracks.get(side) or []
            used = [False] * len(old_tracks)
            next_tracks: List[dict] = []
            for b in board:
                kind = str(b.get("kind") or "unit")
                observed_cid = int(b.get("card") or 0)
                cid = observed_cid
                slot_v = b.get("slot")
                slot_i = int(slot_v) if isinstance(slot_v, (int, float)) else 0
                cx_now = _cx_norm(b)
                # 1) 优先按物理横向位置近邻匹配（同侧/同 kind、|Δcx| <= 0.08）：
                #    单帧 card_id 波动不再把同一实体误判为 DESTROY + SUMMON。
                best_i, best_d = -1, 999.0
                matched_by_phys = False
                if cx_now is not None:
                    for ti, tr in enumerate(old_tracks):
                        if used[ti] or tr.get("kind") != kind:
                            continue
                        ocx = _cx_norm(tr)
                        if ocx is None:
                            continue
                        d_cx = abs(cx_now - ocx)
                        if d_cx <= PHYS_CX_TOL and d_cx < best_d:
                            best_d, best_i, matched_by_phys = d_cx, ti, True
                # 2) 回退：无物理锚点的旧数据按 card_id + 槽位近邻匹配
                if best_i < 0:
                    for ti, tr in enumerate(old_tracks):
                        if used[ti]:
                            continue
                        if int(tr.get("card_id") or 0) != cid or tr.get("kind") != kind:
                            continue
                        d_slot = abs(int(tr.get("slot", 0)) - slot_i)
                        if d_slot < best_d:
                            best_d, best_i = d_slot, ti
                is_new = False
                if best_i >= 0 and (matched_by_phys or best_d <= 2):
                    tr = old_tracks[best_i]
                    used[best_i] = True
                    # 同一物理槽位身份锁：高置信识别/手动编辑后锁定 card_id；
                    # 单帧低/高置信波动都不改锁定，只有连续 3 帧高置信同向变更才更新身份。
                    obs_high = _is_high_conf(b)
                    locked_raw = tr.get("locked_cid")
                    if locked_raw is not None:
                        try:
                            locked = int(locked_raw)
                        except Exception:  # noqa: BLE001
                            locked = None
                    else:
                        locked = None
                    if locked is not None:
                        if cid != locked:
                            if obs_high:
                                if tr.get("pending_cid") == cid and int(tr.get("pending_count", 0)) > 0:
                                    tr["pending_count"] = int(tr.get("pending_count", 0)) + 1
                                else:
                                    tr["pending_cid"] = cid
                                    tr["pending_count"] = 1
                                if int(tr.get("pending_count", 0)) >= LOCK_CONFIRM_FRAMES:
                                    locked = cid
                                    tr["locked_cid"] = cid
                                    tr["pending_cid"] = None
                                    tr["pending_count"] = 0
                                    tr["identity_updates"] = int(tr.get("identity_updates", 0)) + 1
                            else:
                                tr["pending_cid"] = None
                                tr["pending_count"] = 0
                            if locked != cid:
                                # 保持锁定身份；原始读数留档供调试
                                b["observed_card"] = observed_cid
                                b["card_locked"] = True
                                b["card"] = locked
                                cid = locked
                        else:
                            tr["pending_cid"] = None
                            tr["pending_count"] = 0
                    else:
                        if obs_high:
                            tr["locked_cid"] = cid
                            locked = cid
                        tr["card_id"] = cid
                    if cx_now is not None:
                        tr["center_x"] = cx_now
                    tr["slot"] = slot_i
                    tr["kind"] = kind
                else:
                    # 冷启动（会话首帧就已在场的随从）：无法判断是否本回合刚登场，先按「上回合已在场」建档并保留视觉原值，
                    # 待下一次 TURN_START 后清除 cold_start 标记再走完整仲裁（避免把开局前就在场的随从误锁成刚登场不可攻）。
                    cold_start = not prev_has_parsed
                    self._uid_seq[side] = int(self._uid_seq.get(side, 0)) + 1
                    tr = {
                        "uid": f"{side}-{self._uid_seq[side]}", "card_id": cid, "kind": kind, "slot": slot_i,
                        "center_x": cx_now,
                        "locked_cid": (cid if _is_high_conf(b) else None),
                        "pending_cid": None, "pending_count": 0,
                        "entered_turn": (turn if prev_has_parsed else max(1, turn - 1)),
                        "attacked_this_turn": False, "attacks_used": 0,
                        "evolved": False, "super_evolved": False, "evolved_this_turn": False,
                        "super_evolved_this_turn": False, "vis_can_attack": False, "vis_leader_attack": False,
                        "can_attack": False, "leader_attack": False, "cold_start": bool(cold_start),
                    }
                    is_new = True
                    nm = (CARD_META.get(cid) or {}).get("name", cid)
                    who = "我方" if side == "me" else "对手"
                    if kind == "amulet":
                        cm = CARD_META.get(cid) or {}
                        is_cryst = bool(cm.get("play_modes")) and cm.get("card_type") != "护符"
                        se = self._add_event(turn, side, "SUMMON", f"T{turn} {who}{'结晶护符' if is_cryst else '护符'}「{nm}」登场")
                    else:
                        se = self._add_event(turn, side, "SUMMON", f"T{turn} {who}召唤「{nm}」{_summon_suffix(cid, kind)}")
                    self.event_log[-1]["uid"] = tr["uid"]
                    self.event_log[-1]["card"] = cid
                tr["slot"] = slot_i
                tr["card_id"] = cid
                tr["kind"] = kind
                # 进化态变化（EVOLVE / SUPER_EVOLVE）
                cur_evo = bool(b.get("evolved", False))
                cur_sup = bool(b.get("super_evolved", False))
                if cur_sup:
                    cur_evo = True
                if not is_new:
                    if cur_sup and not tr.get("super_evolved", False):
                        tr["super_evolved"] = True
                        tr["evolved"] = True
                        tr["evolved_this_turn"] = True
                        tr["super_evolved_this_turn"] = True
                        nm = (CARD_META.get(cid) or {}).get("name", cid)
                        self._add_event(turn, side, "SUPER_EVOLVE", f"T{turn} {'我方' if side == 'me' else '对手'}「{nm}」超进化")
                        if side == "me":
                            me["evolved_this_turn"] = True
                            me["super_evolved_this_turn"] = True
                            evo_evt_this_frame = True
                            sep_evt_this_frame = True
                    elif cur_evo and not tr.get("evolved", False):
                        tr["evolved"] = True
                        tr["evolved_this_turn"] = True
                        nm = (CARD_META.get(cid) or {}).get("name", cid)
                        self._add_event(turn, side, "EVOLVE", f"T{turn} {'我方' if side == 'me' else '对手'}「{nm}」进化")
                        if side == "me":
                            me["evolved_this_turn"] = True
                            evo_evt_this_frame = True
                    else:
                        tr["evolved"] = bool(cur_evo or tr.get("evolved", False))
                        tr["super_evolved"] = bool(cur_sup or tr.get("super_evolved", False))
                else:
                    tr["evolved"] = bool(cur_evo)
                    tr["super_evolved"] = bool(cur_sup)
                    # 新建档即带进化态（例如视觉掉帧后重新出现）：我方回合内视为本回合进化，可执行解场
                    if side == "me" and my_turn and not tr.get("cold_start") and (cur_evo or cur_sup):
                        tr["evolved_this_turn"] = True
                        if cur_sup:
                            tr["super_evolved_this_turn"] = True
                b["uid"] = tr["uid"]
                b["entered_turn"] = int(tr.get("entered_turn", turn))
                track_by_uid[tr["uid"]] = tr
                next_tracks.append(tr)

            # 离场 / 破符（DESTROY）
            for ti, tr in enumerate(old_tracks):
                if used[ti]:
                    continue
                cid = int(tr.get("card_id") or 0)
                nm = (CARD_META.get(cid) or {}).get("name", cid)
                who = "我方" if side == "me" else "对手"
                kind_lbl = "结晶护符" if (tr.get("kind") == "amulet" and (CARD_META.get(cid) or {}).get("card_type") != "护符"
                                       and bool((CARD_META.get(cid) or {}).get("play_modes"))) else ("护符" if tr.get("kind") == "amulet" else "随从")
                tail = "离场（破符/消失）" if tr.get("kind") == "amulet" else "离场（阵亡/消失）"
                self._add_event(turn, side, "DESTROY", f"T{turn} {who}{kind_lbl}「{nm}」{tail}")
                if side == "opp" and cid in COLLECTIBLE_IDS:
                    # 同步对手公开牌：即使同帧生成又离场也留档
                    self.opp_public_counts[cid] = min(3, max(1, int(self.opp_public_counts.get(cid, 0))))
            self._unit_tracks[side] = next_tracks

        # 进化点/超进化点减少（兜底：随从进化态没被视觉捕捉到，用资源下降兜底标记）
        cur_evo_cnt = int(me.get("evo") or 0)
        cur_sep_cnt = int(me.get("super_evo") or 0)

        def _mark_me_evo_tracks(is_super: bool) -> None:
            tracks = [t for t in self._unit_tracks.get("me", [])
                      if t.get("kind") == "unit" and not t.get("evolved_this_turn")]
            picked = [t for t in tracks if (t.get("super_evolved") if is_super else t.get("evolved"))]
            if not picked:
                picked = [t for t in tracks if t.get("evolved")]
            if not picked and len(tracks) == 1:
                picked = tracks
            for t in picked:
                t["evolved_this_turn"] = True
                if is_super:
                    t["super_evolved_this_turn"] = True

        if prev_has_parsed and cur_evo_cnt < int(prev.get("me_evo") or 0):
            me["evolved_this_turn"] = True
            if not evo_evt_this_frame:
                _mark_me_evo_tracks(False)
                self._add_event(turn, "me", "EVOLVE", f"T{turn} 我方消耗进化点（剩余 {cur_evo_cnt}）")
        if prev_has_parsed and cur_sep_cnt < int(prev.get("me_sep") or 0):
            me["super_evolved_this_turn"] = True
            me["evolved_this_turn"] = True
            if not sep_evt_this_frame:
                _mark_me_evo_tracks(True)
                self._add_event(turn, "me", "SUPER_EVOLVE", f"T{turn} 我方消耗超进化点（剩余 {cur_sep_cnt}）")

        # ---------- 3) PLAY_CARD ----------
        hand_now = len(me.get("hand") or [])
        prev_hand = int(prev.get("hand_len") or 0)
        cur_pp = int(me.get("pp") or 0)
        prev_pp = int(prev.get("pp") or 0)
        prev_board_n = len(prev.get("me_board") or [])
        if prev_hand > hand_now and (cur_pp < prev_pp or len(me_board) > prev_board_n):
            n_play = prev_hand - hand_now
            me["cards_played_this_turn"] = int(me.get("cards_played_this_turn") or 0) + n_play
            self._add_event(turn, "me", "PLAY_CARD",
                            f"T{turn} 使用卡牌 {n_play} 张（手牌 {prev_hand}→{hand_now}，PP {prev_pp}→{cur_pp}）")

        # ---------- 4) ATTACK：对手掉血/对撞 + 我方可攻随从视觉外环「由亮变暗」 ----------
        opp_hp_now = opp.get("hp")
        opp_hp_prev = prev.get("opp_hp")
        hp_drop = False
        try:
            if opp_hp_now is not None and opp_hp_prev is not None and int(opp_hp_now) < int(opp_hp_prev):
                hp_drop = True
        except Exception:  # noqa: BLE001
            hp_drop = False
        prev_opp_units = [b for b in (prev.get("opp_board") or []) if b.get("kind") == "unit"]
        cur_opp_units = [b for b in opp_board if b.get("kind") == "unit"]
        opp_unit_hurt = len(cur_opp_units) < len(prev_opp_units)
        if not opp_unit_hurt:
            for pb in prev_opp_units:
                for cb in cur_opp_units:
                    if cb.get("card") == pb.get("card") and cb.get("slot") == pb.get("slot"):
                        try:
                            if int(cb.get("hp") or 0) < int(pb.get("hp") or 0):
                                opp_unit_hurt = True
                        except Exception:  # noqa: BLE001
                            pass
                        break
        opp_count_hurt = len(opp_board) < len(prev.get("opp_board") or [])
        enemy_damaged = bool(hp_drop or opp_unit_hurt or opp_count_hurt)

        def _attack_detail() -> str:
            if hp_drop:
                return f"对手主战者 HP {opp_hp_prev}→{opp_hp_now}"
            if opp_unit_hurt:
                return "对手场面受创"
            if opp_count_hurt:
                return "对手场面实体减少"
            return "造成伤害"

        inc_uids = set()
        if my_turn and enemy_damaged:
            # 执行前（视觉信号可能已在本帧消失）：记录本帧开始时仍可执行的唯一实体
            eligible_before = []
            for b in me_board:
                if b.get("kind") != "unit":
                    continue
                tr = track_by_uid.get(b.get("uid"))
                if tr is None:
                    continue
                cid0 = int(b.get("card") or 0)
                kw0 = _kw_list(cid0)
                max_cnt0 = 2 if any(("2次攻击" in k or "两次攻击" in k) for k in kw0) else 1
                if int(tr.get("attacks_used", 0)) >= max_cnt0:
                    continue
                executable = (bool(b.get("vis_can_attack", False)) or bool(tr.get("vis_can_attack", False))
                              or bool(tr.get("can_attack", False)) or bool(b.get("can_attack", False)))
                if executable:
                    eligible_before.append((b, tr, max_cnt0))
            for b in me_board:
                if b.get("kind") != "unit":
                    continue
                tr = track_by_uid.get(b.get("uid"))
                if tr is None:
                    continue
                vis_now = bool(b.get("vis_can_attack", False))
                vis_prev = bool(tr.get("vis_can_attack", False))
                cid = int(b.get("card") or 0)
                kw = _kw_list(cid)
                max_cnt = 2 if any(("2次攻击" in k or "两次攻击" in k) for k in kw) else 1
                if vis_prev and (not vis_now) and int(tr.get("attacks_used", 0)) < max_cnt:
                    tr["attacks_used"] = int(tr.get("attacks_used", 0)) + 1
                    tr["attacked_this_turn"] = True
                    inc_uids.add(tr.get("uid"))
                    nm = (CARD_META.get(cid) or {}).get("name", cid)
                    self._add_event(turn, "me", "ATTACK", f"T{turn} 我方「{nm}」攻击（{_attack_detail()}）")
            # 兜底：视觉未捕捉到光环变化，但对手已受伤且我方仅余唯一可执行实体 → 递增其 attacks_used
            if not inc_uids and len(eligible_before) == 1:
                b, tr, max_cnt = eligible_before[0]
                if tr.get("uid") not in inc_uids and int(tr.get("attacks_used", 0)) < max_cnt:
                    tr["attacks_used"] = int(tr.get("attacks_used", 0)) + 1
                    tr["attacked_this_turn"] = True
                    cid = int(b.get("card") or 0)
                    nm = (CARD_META.get(cid) or {}).get("name", cid)
                    self._add_event(turn, "me", "ATTACK", f"T{turn} 我方「{nm}」攻击（{_attack_detail()}）")

        # ---------- 5) 三层仲裁：日志规则基准 + 词条 + 视觉强信号纠偏（仅我方回合） ----------
        for b in me_board:
            if b.get("kind") != "unit":
                continue
            cid = int(b.get("card") or 0)
            kw = _kw_list(cid)
            has_storm = any("疾驰" in k for k in kw)
            has_rush = any("突进" in k for k in kw)
            max_cnt = 2 if any(("2次攻击" in k or "两次攻击" in k) for k in kw) else 1
            vis_rush = bool(b.get("vis_rush_only", False))
            tr = track_by_uid.get(b.get("uid")) or {}
            if tr.get("cold_start"):
                # 会话首帧就在场的随从：无法判断是否本回合刚登场，保留视觉原值；
                # 但自身顶拱强亮黄环（仅解场）是明确信号，cold_start 下也要压住 leader 并允许解场。
                if vis_rush and my_turn and int(b.get("atk") or 0) > 0 and int(tr.get("attacks_used", 0)) < max_cnt:
                    used0 = int(tr.get("attacks_used", 0))
                    b["can_attack"] = True
                    b["leader_attack"] = False
                    b["attacks_remaining"] = int(max(0, max_cnt - used0))
                    b["attack_reason"] = "vision_rush_only"
                    tr["can_attack"] = True
                    tr["leader_attack"] = False
                    tr["vis_rush_only"] = True
                continue
            vis_can = bool(b.get("vis_can_attack", False))
            vis_leader = bool(b.get("vis_leader_attack", False))
            tr["vis_rush_only"] = vis_rush
            entered = int(tr.get("entered_turn", b.get("entered_turn", turn)))
            used = int(tr.get("attacks_used", 0))
            evo_turn = bool(tr.get("evolved_this_turn", False))
            atk_now = int(b.get("atk") or 0)
            if atk_now <= 0:
                can, leader, reason = False, False, "atk_zero"
            elif not my_turn:
                can, leader, reason = False, False, "enemy_turn"
            elif used >= max_cnt:
                can, leader, reason = False, False, "used_up"
            elif entered < turn:
                can, leader, reason = True, True, "old_unit"
            elif has_storm:
                can, leader, reason = True, True, "storm"
            elif has_rush or evo_turn:
                can, leader, reason = True, False, "rush_or_evo"
            else:
                can, leader, reason = False, False, "summon_sick"
            # 视觉强信号纠偏：自身顶拱强亮黄环（仅解场）不得被 vision_leader 升权，
# 在召唤病 / 规则不确定态下保持 can_attack=True, leader_attack=False；其余情况才允许 vision_leader 升权。
            if vis_rush and my_turn and atk_now > 0 and used < max_cnt:
                can, leader, reason = True, False, "vision_rush_only"
            elif my_turn and vis_leader and not leader and atk_now > 0 and used < max_cnt:
                can, leader, reason = True, True, "vision_leader"
            b["can_attack"] = bool(can)
            b["leader_attack"] = bool(leader)
            b["attacks_remaining"] = int(max(0, max_cnt - used)) if can else 0
            b["attacked"] = bool(used > 0)
            b["attacked_this_turn"] = bool(used > 0)
            b["summoned_this_turn"] = bool(entered == turn)
            b["entered_turn"] = entered
            b["uid"] = tr.get("uid", b.get("uid"))
            b["attack_limit"] = int(max_cnt)
            b["attack_reason"] = reason
            b["has_storm"] = bool(has_storm)
            b["has_rush"] = bool(has_rush)
            b["evolved_this_turn"] = bool(evo_turn)
            tr["can_attack"] = bool(can)
            tr["leader_attack"] = bool(leader)
            tr["vis_can_attack"] = vis_can
            tr["vis_leader_attack"] = vis_leader
            tr["attacked"] = bool(used > 0)
            tr["attacked_this_turn"] = bool(used > 0)
        st["me"]["board"] = me_board
        st["opp"]["board"] = opp_board

    def _sync_tracks_after_override(self) -> None:
        """手动修正场面后，把日志追踪基线对齐到用户给定状态（不补发 SUMMON/DESTROY 事件）。"""
        st = self.state
        if not st:
            return
        turn = int(st.get("turn") or 1)
        for side in ("me", "opp"):
            board = list(((st.get(side) or {}).get("board")) or [])
            old_tracks = self._unit_tracks.get(side) or []
            used = [False] * len(old_tracks)
            next_tracks: List[dict] = []
            for b in board:
                kind = str(b.get("kind") or "unit")
                cid = int(b.get("card") or 0)
                slot_i = int(b.get("slot") or 0)
                best_i, best_d = -1, 999
                b_cx = None
                _c = b.get("center")
                if isinstance(_c, (list, tuple)) and len(_c) >= 2:
                    try:
                        b_cx = float(_c[0])
                    except Exception:  # noqa: BLE001
                        b_cx = None
                elif b.get("cx_n") is not None:
                    try:
                        b_cx = float(b.get("cx_n"))
                    except Exception:  # noqa: BLE001
                        b_cx = None
                if b_cx is not None:
                    for ti, tr in enumerate(old_tracks):
                        if used[ti] or tr.get("kind") != kind:
                            continue
                        tr_cx = tr.get("center_x")
                        if tr_cx is not None:
                            d = abs(b_cx - float(tr_cx))
                            if d <= 0.08 and d < best_d:
                                best_d, best_i = d, ti
                if best_i < 0:
                    for ti, tr in enumerate(old_tracks):
                        if used[ti] or int(tr.get("card_id") or 0) != cid or tr.get("kind") != kind:
                            continue
                        d_slot = abs(int(tr.get("slot", 0)) - slot_i)
                        if d_slot < best_d:
                            best_d, best_i = d_slot, ti
                if best_i >= 0 and best_d <= 2:
                    tr = old_tracks[best_i]
                    used[best_i] = True
                else:
                    self._uid_seq[side] = int(self._uid_seq.get(side, 0)) + 1
                    tr = {
                        "uid": f"{side}-{self._uid_seq[side]}", "card_id": cid, "kind": kind, "slot": slot_i,
                        "center_x": b_cx, "locked_cid": cid, "pending_cid": None, "pending_count": 0,
                        "entered_turn": turn if b.get("summoned_this_turn") else max(1, turn - 1 if turn > 1 else turn),
                        "attacked_this_turn": False, "attacks_used": 0,
                        "evolved": False, "super_evolved": False, "evolved_this_turn": False,
                        "super_evolved_this_turn": False, "vis_can_attack": False, "vis_leader_attack": False,
                        "can_attack": False, "leader_attack": False,
                    }
                tr["slot"] = slot_i
                tr["card_id"] = cid
                tr["kind"] = kind
                # 手动编辑即权威身份：锁定该物理槽位的 card_id
                tr["locked_cid"] = cid
                tr["pending_cid"] = None
                tr["pending_count"] = 0
                if b_cx is not None:
                    tr["center_x"] = b_cx
                elif b.get("center") is None and tr.get("center_x") is not None:
                    b["center"] = [float(tr["center_x"]), 0.0]
                    b["cx_n"] = float(tr["center_x"])
                if kind == "unit":
                    kw = [str(k) for k in ((CARD_META.get(cid) or {}).get("keywords") or [])]
                    max_cnt = 2 if any(("2次攻击" in k or "两次攻击" in k) for k in kw) else 1
                    tr["evolved"] = bool(b.get("evolved", False))
                    tr["super_evolved"] = bool(b.get("super_evolved", False))
                    tr["attacked"] = bool(b.get("attacked", False))
                    tr["attacked_this_turn"] = bool(b.get("attacked", False))
                    tr["attacks_used"] = max_cnt if b.get("attacked") else 0
                    tr["entered_turn"] = turn if b.get("summoned_this_turn") else max(1, (turn - 1) if turn > 1 else turn)
                    if b.get("can_attack") is True:
                        tr["can_attack"] = True
                        tr["leader_attack"] = bool(b.get("leader_attack", True))
                        tr["vis_can_attack"] = True
                        tr["vis_leader_attack"] = bool(b.get("leader_attack", True))
                    elif b.get("can_attack") is False:
                        tr["can_attack"] = False
                        tr["leader_attack"] = False
                        tr["vis_can_attack"] = False
                        tr["vis_leader_attack"] = False
                    b["uid"] = tr["uid"]
                    b["entered_turn"] = int(tr["entered_turn"])
                    b["attacked"] = bool(b.get("attacked", False))
                else:
                    b["uid"] = tr["uid"]
                next_tracks.append(tr)
            self._unit_tracks[side] = next_tracks

    # ------------------------------------------------------------------
    def apply_override(self, patch: Dict) -> dict:
        """手动修正：只修改显式给出的字段，立即同步追踪器并返回快照。"""
        with self._lock:
            if not self.state:
                raise AdvisorError("尚未开始对局，请先选择卡组并新开一局")
            if not isinstance(patch, dict):
                raise AdvisorError("修正内容格式错误")
            st = self.state
            if patch.get("model_id") in advisor.MODEL_SPECS:
                st["model_id"] = patch["model_id"]
            if patch.get("search_depth") in advisor.SEARCH_PROFILES:
                st["search_depth"] = patch["search_depth"]
            if patch.get("turn") is not None:
                st["turn"] = _clamp_int(patch["turn"], 1, 60, st.get("turn", 1))
            if patch.get("first") is not None:
                st["first"] = 1 if _clamp_int(patch["first"], 0, 1, 0) == 1 else 0
            if patch.get("my_turn") is not None:
                st["my_turn"] = bool(patch["my_turn"])
            # 允许通过补丁切换我方卡组（一般由 /api/session/setup 处理）
            if patch.get("deck_id") and str(patch["deck_id"]) != str(st.get("deck_id")):
                deck = advisor.get_deck_by_id(str(patch["deck_id"]))
                if deck:
                    return self.reset(deck["id"], opp_class_id=st["opp"].get("class_id", 1),
                                      first=st.get("first", 0), model_id=st.get("model_id", advisor.DEFAULT_MODEL_ID),
                                      search_depth=st.get("search_depth"))
            for side in ("me", "opp"):
                src = patch.get(side)
                if not isinstance(src, dict):
                    continue
                dst = st[side]
                if side == "opp" and src.get("class_id") is not None:
                    oc = _clamp_int(src["class_id"], 0, 7, dst.get("class_id", 1))
                    if oc in VALID_CLASS_IDS:
                        self.opp_class_confirmed = True
                    if oc in VALID_CLASS_IDS and oc != dst.get("class_id"):
                        dst["class_id"] = oc
                        self.opp_public_counts = {}
                        self.opp_public = []
                        self.opp_public_set = set()
                        dst["revealed"] = []
                        dst["graveyard"] = []
                        dst["played"] = []
                if side == "me" and src.get("class_id") is not None:
                    mc = _clamp_int(src["class_id"], 1, 7, dst.get("class_id", 1))
                    # 我方职业以所选卡组为准，不随意改职业，除非显式强制
                    if bool(src.get("force_class")):
                        dst["class_id"] = mc
                for key, lo, hi in (
                    ("hp", 0, 99), ("max_hp", 1, 99), ("pp", 0, 10), ("max_pp", 0, 10),
                    ("evo", 0, 9), ("super_evo", 0, 9), ("shadows", 0, 99),
                    ("cards_played_this_turn", 0, 20), ("extra_pp_uses", 0, 5),
                    ("hand_count", 0, 10), ("deck_count", 0, 40), ("graveyard_count", 0, 60),
                ):
                    val = src.get(key)
                    if val is not None:
                        dst[key] = _clamp_int(val, lo, hi, dst.get(key, lo))
                for bk in ("evolved_this_turn", "super_evolved_this_turn", "extra_pp_available"):
                    if bk in src and src.get(bk) is not None:
                        dst[bk] = bool(src[bk])
                if "hand" in src and src["hand"] is not None:
                    hand = []
                    for c in src["hand"]:
                        v = advisor._valid_cid(c)
                        if v is not None:
                            hand.append(v)
                    if len(hand) > 10:
                        raise AdvisorError("手牌数量不能超过 10 张")
                    dst["hand"] = hand
                    dst["hand_confidence"] = [1.0] * len(hand)
                    dst["hand_alternatives"] = [[] for _ in hand]
                    self._hand_lock = [{
                        "card_id": int(cid),
                        "cost": (CARD_META.get(int(cid)) or {}).get("cost"),
                        "confidence": 1.0,
                    } for cid in hand]
                    if src.get("hand_count") is None:
                        dst["hand_count"] = len(hand)
                if "board" in src and src["board"] is not None:
                    dst["board"] = self._override_board(dst.get("board") or [], src["board"])
                if "emblems" in src and src["emblems"] is not None:
                    embs = []
                    for item in list(src["emblems"])[:8]:
                        eid = item.strip() if isinstance(item, str) else str((item or {}).get("id") or (item or {}).get("emblem_id") or "").strip() if isinstance(item, dict) else ""
                        meta = advisor.EMBLEMS.get(eid)
                        if not meta:
                            continue
                        cd = item.get("countdown") if isinstance(item, dict) and item.get("countdown") is not None else meta.get("countdown")
                        embs.append({"id": eid, "countdown": _clamp_int(cd, 0, 99, 0) if cd is not None else None})
                    dst["emblems"] = embs
                if "graveyard" in src and src["graveyard"] is not None:
                    gy = [advisor._valid_cid(c) for c in src["graveyard"]]
                    dst["graveyard"] = [c for c in gy if c is not None][:60]
                if "revealed" in src and src["revealed"] is not None and side == "opp":
                    rv = [advisor._valid_collectible(c) for c in src["revealed"]]
                    rv = [c for c in rv if c is not None]
                    dst["revealed"] = rv
                    # 显式 revealed 作为多重集基线（保留重复张数）
                    counts: Dict[int, int] = {}
                    for c in rv:
                        counts[c] = min(3, counts.get(c, 0) + 1)
                    self.opp_public_counts = counts
                    self.opp_public = list(rv)
                    self.opp_public_set = set(counts.keys())
            st["recognition"] = {"source": "手动修正", "confidence": 1.0, "updated_at": _fmt_now()}
            self.last_source = "手动修正"
            self._sync_turns_started()
            try:
                self._sync_tracks_after_override()
            except Exception:  # noqa: BLE001
                pass
            self._collect_opp_public()
            self._derive_deck()
            self.revision += 1
            return self.snapshot()

    @staticmethod
    def _override_board(prev: List[dict], raw: Any) -> List[dict]:
        """接受紧凑列表或带 slot 的列表；空位用 None / {"empty": true} 表示。"""
        if not isinstance(raw, list):
            return prev
        prev_guard: Dict[tuple, bool] = {}
        for pb in prev or []:
            if isinstance(pb, dict) and "guarded" in pb:
                prev_guard[(pb.get("slot"), pb.get("card"))] = bool(pb.get("guarded"))
        out: List[dict] = []
        for idx, item in enumerate(raw):
            if item is None or item == {} or (isinstance(item, dict) and (item.get("empty") or item.get("card") is None)):
                continue
            if not isinstance(item, dict):
                continue
            cid = advisor._valid_cid(item.get("card") if item.get("card") is not None else item.get("card_id"))
            if cid is None:
                continue
            meta = CARD_META[cid]
            slot = item.get("slot") if item.get("slot") is not None else idx
            slot = _clamp_int(slot, 0, 6, idx)
            ctr_extra = {}
            _ctr = item.get("center")
            if isinstance(_ctr, (list, tuple)) and len(_ctr) >= 2:
                try:
                    ctr_extra = {"center": [float(_ctr[0]), float(_ctr[1])], "cx_n": float(_ctr[0])}
                except Exception:  # noqa: BLE001
                    ctr_extra = {}
            elif item.get("cx_n") is not None:
                try:
                    ctr_extra = {"cx_n": float(item.get("cx_n")), "center": [float(item.get("cx_n")), 0.0]}
                except Exception:  # noqa: BLE001
                    ctr_extra = {}
            is_amulet = (str(item.get("kind") or "").lower() == "amulet") or (meta["card_type"] == "护符")
            if is_amulet:
                cd_in = item.get("countdown")
                cd = cd_in if cd_in is not None else LiveTracker._default_countdown(meta)
                out.append({
                    "kind": "amulet", "card": cid, "slot": slot,
                    # 仅当存在倒数时才 clamp；永久护符保持 None
                    "countdown": _clamp_int(cd, 0, 99, 0) if cd is not None else None,
                    "countdown_src": "override" if cd_in is not None else "meta",
                    "activated": bool(item.get("activated", False)),
                    "confidence": 1.0, "score": 1.0,
                    **ctr_extra,
                })
            else:
                atk = _clamp_int(item.get("atk") if item.get("atk") is not None else meta.get("attack"), 0, 99, meta.get("attack") or 0)
                hp = _clamp_int(item.get("hp") if item.get("hp") is not None else meta.get("health"), 1, 99, meta.get("health") or 1)
                mhp = _clamp_int(item.get("max_hp") if item.get("max_hp") is not None else hp, hp, 99, hp)
                if "guarded" in item:
                    guarded = bool(item.get("guarded"))
                else:
                    guarded = prev_guard.get((slot, cid), False)
                out_item = {
                    "kind": "unit", "card": cid, "slot": slot,
                    "atk": atk, "hp": hp, "max_hp": mhp,
                    "summoned_this_turn": bool(item.get("summoned_this_turn", False)),
                    "attacked": bool(item.get("attacked", False)),
                    "evolved": bool(item.get("evolved", False)),
                    "super_evolved": bool(item.get("super_evolved", False)),
                    "guarded": bool(guarded),
                    "kw": list(item.get("kw") or []),
                    "confidence": 1.0, "score": 1.0,
                    **ctr_extra,
                }
                # 手动修正若显式给出攻击态则原样保留（供事件日志基线同步 _sync_tracks_after_override 使用）
                if item.get("can_attack") is not None:
                    ca = bool(item.get("can_attack"))
                    out_item["can_attack"] = ca
                    out_item["leader_attack"] = bool(item.get("leader_attack", ca))
                    out_item["attacks_remaining"] = _clamp_int(
                        item.get("attacks_remaining", 1 if ca else 0), 0, 9, 1 if ca else 0)
                elif item.get("leader_attack") is not None:
                    out_item["leader_attack"] = bool(item.get("leader_attack"))
                out.append(out_item)
        out.sort(key=lambda x: x.get("slot", 0))
        return out[:7]

    # ------------------------------------------------------------------
    def draw_probabilities(self, top_n: int = 8) -> List[dict]:
        with self._lock:
            if not self.state:
                return []
            me = self.state["me"]
            deck = me.get("deck") or []
            counts = Counter(int(c) for c in deck)
            total = len(deck)
            if total <= 0:
                return []
            rows = []
            for cid, n in counts.items():
                meta = CARD_META.get(cid)
                if not meta:
                    continue
                rows.append({
                    "card_id": cid,
                    "name": meta["name"],
                    "cost": meta["cost"],
                    "type": meta["card_type"],
                    "class_name": meta["class_name"],
                    "copies": int(n),
                    "deck_remaining": total,
                    "prob": round(min(100.0, 100.0 * n / total), 1),
                    "image_url": meta["image_url"],
                })
            rows.sort(key=lambda r: (-r["cost"], -r["copies"], r["card_id"]))
            return rows[:top_n]

    def tracker_info(self) -> dict:
        with self._lock:
            if not self.state:
                return {}
            st = self.state
            me, opp = st["me"], st["opp"]
            pub_cards = []
            for cid, cnt in self.opp_public_counts.items():
                meta = CARD_META.get(cid)
                if meta:
                    pub_cards.append({
                        "card_id": cid, "name": meta["name"], "cost": meta["cost"],
                        "type": meta["card_type"], "image_url": meta["image_url"],
                        "effect_zh": meta.get("effect_zh", ""),
                        "count": int(max(1, min(3, cnt))),
                    })
            belief = []
            try:
                belief = advisor._belief_for(int(opp.get("class_id", 0)), self.opp_public) if self.opp_public else []
            except Exception:
                belief = []
            return {
                "deck_id": st.get("deck_id"),
                "deck_name": st.get("deck_name"),
                "archetype": st.get("archetype"),
                "class_id": me.get("class_id"),
                "class_name": CLASS_CN.get(int(me.get("class_id", 0)), "未知"),
                "model_id": st.get("model_id"),
                "search_depth": st.get("search_depth", advisor.DEFAULT_SEARCH_DEPTH),
                "deck_remaining": len(me.get("deck") or []),
                "deck_total": 40,
                "hand_count": len(me.get("hand") or []),
                "draw_probs": self.draw_probabilities(8),
                "opp_class_id": opp.get("class_id"),
                "opp_class_name": CLASS_CN.get(int(opp.get("class_id", 0)), "未知"),
                "opp_public": list(self.opp_public),
                "opp_public_cards": pub_cards,
                "opp_public_total": sum(c["count"] for c in pub_cards),
                "opp_archetypes": belief,
                "source": self.last_source,
                "revision": self.revision,
                "event_log": [dict(e) for e in self.event_log[-30:]],
            }

    def snapshot(self) -> dict:
        with self._lock:
            st = copy.deepcopy(self.state)
            ev = [dict(e) for e in self.event_log[-30:]]
            return {
                "state": st,
                "tracker": self.tracker_info(),
                "event_log": ev,
                "revision": self.revision,
            }
