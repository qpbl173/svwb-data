import copy
import json
import os
import random
import re
import sys
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

V6_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(V6_DIR)
STATIC_DIR = os.path.join(V6_DIR, "static")
LOGS_DIR = os.path.join(V6_DIR, "logs")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

if V6_DIR not in sys.path:
    sys.path.insert(0, V6_DIR)

import swb_core

BUNDLE_PATH = os.path.join(ROOT_DIR, "社区项目", "swb-core-main", "data", "bundle.json")
DECKS_V6_PATH = os.path.join(V6_DIR, "decks_v6.json")
SIM_CARDS_PATH = os.path.join(ROOT_DIR, "sim_cards.json")
TRANSLATION_MD_PATH = os.path.join(ROOT_DIR, "卡组效果翻译.md")
OFFICIAL_CARDS_ZH_PATH = os.path.join(V6_DIR, "data", "official_cards_chs.json")
CREST_EFFECTS_PATH = os.path.join(ROOT_DIR, "crest_effects.json")
ASSETS_DIR = os.path.join(ROOT_DIR, "模拟前端素材")
# 当前最强权重（v7 健康主力）。默认指向 v7_s3c_rnad_clean_20m.pt，可用环境变量 SVWB_V7_MODEL 覆盖。
PPO_V7_MASTER_PATH = os.environ.get(
    "SVWB_V7_MODEL",
    os.path.join(V6_DIR, "models", "v7_s3c_rnad_clean_20m.pt"),
)
PPO_V7_BEST_PATH = PPO_V7_MASTER_PATH  # 旧名兼容
PPO_V62_PATH = os.path.join(V6_DIR, "models", "v6_2_master.pt")
PPO_V61_PATH = os.path.join(V6_DIR, "models", "v6_1_ppo.pt")
PPO_V8_LONG_PATH = os.environ.get(
    "SVWB_V8_LONG_MODEL",
    os.path.join(V6_DIR, "models", "v8_long_6h.pt"),
)
PPO_V8_LAPIN_S2_PATH = os.environ.get(
    "SVWB_V8_LAPIN_S2_MODEL",
    os.path.join(V6_DIR, "models", "v8_lapin_s2.pt"),
)
PPO_V8_LAPIN_S1_PATH = os.environ.get(
    "SVWB_V8_LAPIN_S1_MODEL",
    os.path.join(V6_DIR, "models", "v8_lapin_s1.pt"),
)
CUSTOM_DECKS_PATH = os.path.join(V6_DIR, "data", "custom_decks.json")
SPEC_POOL_PATH = os.path.join(V6_DIR, "data", "arena_spec_pool.json")
CLASS_CN = {
    0: "中立",
    1: "精灵",
    2: "皇家护卫",
    3: "巫师",
    4: "龙族",
    5: "梦魇",
    6: "主教",
    7: "超越者",
}
# 赛制卡包口径：基础包 + 最近 6 个可收集扩展弹 = 指定环境；基础包 + 全部扩展弹 = 无限环境
BASIC_SET_ID = 10000
TOKEN_SET_ID = 90000
ROTATION_EXPANSION_COUNT = 6
VALID_DECK_FORMATS = ("rotation", "unlimited")
FORMAT_LABEL_CN = {"rotation": "指定", "unlimited": "无限"}
PPO_10M_PATH = os.path.join(V6_DIR, "models", "v6_ppo_10m.pt")
DISTILL_PATH = os.path.join(V6_DIR, "models", "v6_distill.pt")
LADDER_PATH = os.path.join(V6_DIR, "ladder_results.json")
V62_PRIOR_K = int(os.environ.get("SVWB_V62_PRIOR_K", "0"))

from belief_v6 import attach_arch_belief, infer_opponent_archetypes
from burst_cards import apply_burst

BUNDLE_INFO = swb_core.load_bundle(BUNDLE_PATH)


def _parse_translation_md(path: str) -> Dict[int, str]:
    out: Dict[int, str] = {}
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    cur_cid: Optional[int] = None
    for line in text.splitlines():
        m = re.match(r"^####\s+(\d{8})\s+", line.strip())
        if m:
            cur_cid = int(m.group(1))
            continue
        if cur_cid is not None:
            m2 = re.match(r"^-\s*\*\*中文\*\*[：:]\s*(.+)$", line.strip())
            if m2:
                out[cur_cid] = m2.group(1).strip()
                cur_cid = None
    return out


def _scan_images(assets_dir: str) -> Dict[int, str]:
    idx: Dict[int, str] = {}
    for sub in ("cards", "tokens"):
        d = os.path.join(assets_dir, sub)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            m = re.search(r"_(\d{6,9})\.[a-zA-Z0-9]+$", fn)
            if m:
                cid = int(m.group(1))
                idx.setdefault(cid, os.path.join(d, fn))
    return idx


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf" for ch in text)


def _spec_display_name(raw_name: Any, deck_id: str, archetype: str, class_name: str) -> str:
    raw = str(raw_name or "").strip()
    if not raw or raw == deck_id or not _has_cjk(raw):
        prefix = str(archetype or class_name or "").strip()
        if prefix and prefix not in raw:
            return f"{prefix} · {raw or deck_id}"
    return raw or deck_id


def _merge_spec_pool_decks(base_decks: List[dict], cards: Dict[int, dict], rotation_set_ids: set) -> List[dict]:
    """读取最新 v8 专精训练卡池并合并进旧预设（按 id 去重，hero 优先于同构筑 opp）。"""
    base_copies = [dict(d) for d in base_decks]
    if not os.path.exists(SPEC_POOL_PATH):
        return base_copies
    try:
        with open(SPEC_POOL_PATH, "r", encoding="utf-8") as f:
            pool = json.load(f)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] failed to load arena_spec_pool.json: {exc}")
        return base_copies
    if not isinstance(pool, dict):
        return base_copies

    base_by_id = {str(d.get("id")): d for d in base_copies if d.get("id")}

    def _valid_cards(raw: Any) -> Optional[List[int]]:
        if not isinstance(raw, dict) or not raw.get("id"):
            return None
        cids = raw.get("card_ids")
        if not isinstance(cids, list) or len(cids) != 40:
            return None
        try:
            cid_list = [int(x) for x in cids]
        except (TypeError, ValueError):
            return None
        if any(cid not in cards for cid in cid_list):
            return None
        return cid_list

    def _normalize(raw: dict, role: str, cid_list: List[int]) -> dict:
        did = str(raw["id"])
        cls_id = int(raw.get("class_id", 0))
        archetype = str(raw.get("archetype") or "").strip()
        raw_name = str(raw.get("name") or "").strip()
        cls_name = CLASS_CN.get(cls_id, "")
        name = _spec_display_name(raw_name, did, archetype, cls_name)
        existing = base_by_id.get(did)
        if existing:
            # 与 decks_v6 同 ID：沿用旧预设中文友好名与职业信息，继承训练池标记
            name = str(existing.get("name") or name)
            if not archetype:
                archetype = str(existing.get("archetype") or "")
            cls_id = int(existing.get("class_id", cls_id))
            cls_name = str(existing.get("class_name") or CLASS_CN.get(cls_id, cls_name))
        rating_val = None
        if raw.get("rating") is not None:
            try:
                rating_val = int(raw["rating"])
            except (TypeError, ValueError):
                rating_val = None
        is_rot = all(int(cards[cid].get("card_set_id", 0)) in rotation_set_ids for cid in cid_list)
        entry = {
            "id": did,
            "name": name,
            "archetype": archetype or (str(existing.get("archetype") or "") if existing else "") or cls_name,
            "class_id": cls_id,
            "class_name": cls_name or CLASS_CN.get(cls_id, ""),
            "source": "v8_spec_hero" if role == "hero" else "v8_spec_opp",
            "is_v8_spec": True,
            "spec_role": role,
            "ladder_eligible": True,
            "rating": rating_val,
            "format": "rotation" if is_rot else "unlimited",
            "card_ids": cid_list,
            "is_custom": False,
        }
        if raw.get("weight") is not None:
            entry["weight"] = raw.get("weight")
        return entry

    hero_entries: List[dict] = []
    seen_ids: set = set()
    hero_multisets: set = set()
    for raw in pool.get("hero_decks") or []:
        cid_list = _valid_cards(raw)
        if cid_list is None:
            continue
        did = str(raw["id"])
        ms = tuple(sorted(cid_list))
        if did in seen_ids or ms in hero_multisets:
            continue
        seen_ids.add(did)
        hero_multisets.add(ms)
        hero_entries.append(_normalize(raw, "hero", cid_list))

    opp_entries: List[dict] = []
    for raw in pool.get("opp_decks") or []:
        cid_list = _valid_cards(raw)
        if cid_list is None:
            continue
        did = str(raw["id"])
        ms = tuple(sorted(cid_list))
        # 同 ID 或与 hero 完全同构筑（40 张 multiset 相同）时优先保留 hero 版本
        if did in seen_ids or ms in hero_multisets:
            continue
        seen_ids.add(did)
        opp_entries.append(_normalize(raw, "opp", cid_list))
    opp_entries.sort(key=lambda d: (d.get("rating") is None, -(d.get("rating") or 0)))

    merged_spec = hero_entries + opp_entries
    spec_ids = {d["id"] for d in merged_spec}
    rest = [dict(d) for d in base_decks if str(d.get("id")) not in spec_ids]
    return merged_spec + rest


def _load_catalog():
    with open(BUNDLE_PATH, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    # 动态计算赛制卡包集合（未来新弹自动滚动进入指定环境）
    expansion_set_ids = sorted({
        int(c["card_set_id"])
        for c in bundle["cards"]
        if int(c.get("card_set_id", 0)) not in (BASIC_SET_ID, TOKEN_SET_ID)
        and c.get("is_collectible", True)
    })
    rotation_set_ids = {BASIC_SET_ID} | set(expansion_set_ids[-ROTATION_EXPANSION_COUNT:])
    unlimited_set_ids = {BASIC_SET_ID} | set(expansion_set_ids)

    sim_cards: Dict[str, dict] = {}
    if os.path.exists(SIM_CARDS_PATH):
        with open(SIM_CARDS_PATH, "r", encoding="utf-8") as f:
            sim_cards = json.load(f).get("cards", {})
    md_zh = _parse_translation_md(TRANSLATION_MD_PATH)

    # 官网中文卡牌效果（含衍生物），来自 svwb-v6/scripts/sync_official_cards.py
    official_zh: Dict[int, str] = {}
    if os.path.exists(OFFICIAL_CARDS_ZH_PATH):
        try:
            with open(OFFICIAL_CARDS_ZH_PATH, "r", encoding="utf-8") as f:
                raw_official = json.load(f)
            off_cards = raw_official.get("cards", raw_official) if isinstance(raw_official, dict) else {}
            if isinstance(off_cards, dict):
                for cid_s, entry in off_cards.items():
                    txt = (entry.get("effect_zh") or "").strip() if isinstance(entry, dict) else ""
                    if txt:
                        official_zh[int(cid_s)] = txt
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] failed to load official_cards_chs.json: {exc}")

    crest_by_id: Dict[str, dict] = {}
    crest_by_src: Dict[int, dict] = {}
    if os.path.exists(CREST_EFFECTS_PATH):
        with open(CREST_EFFECTS_PATH, "r", encoding="utf-8") as f:
            for item in json.load(f):
                cid_s = str(item.get("crest_id") or "")
                src_s = item.get("source_card_id")
                if cid_s:
                    crest_by_id[cid_s] = item
                if src_s is not None and str(src_s).isdigit():
                    crest_by_src[int(src_s)] = item

    play_modes: Dict[int, list] = {}
    for cid, modes in bundle.get("play_modes", []):
        play_modes[int(cid)] = modes

    countdowns: Dict[int, int] = {int(cid): int(cd) for cid, cd in bundle.get("countdowns", [])}
    fusion_cids = {int(cid) for cid, _ in bundle.get("fusion_defs", [])}
    activation_cids = {int(cid) for cid, _ in bundle.get("activation_defs", [])}

    cards: Dict[int, dict] = {}
    for c in bundle["cards"]:
        cid = int(c["card_id"])
        sc = sim_cards.get(str(cid), {})
        zh_text = official_zh.get(cid) or md_zh.get(cid) or sc.get("cn") or ""
        if not zh_text and c.get("keywords"):
            zh_text = "关键词：" + "、".join(c["keywords"])
        crest = crest_by_src.get(cid)
        if not zh_text and crest:
            zh_text = crest.get("text_zh") or ""
        set_id = int(c.get("card_set_id", 0))
        cards[cid] = {
            "card_id": cid,
            "name": c["name"],
            "class_id": int(c["class_id"]),
            "class_name": c["class_name"],
            "cost": int(c["cost"]),
            "card_type": c["card_type"],
            "attack": c.get("attack"),
            "health": c.get("life"),
            "keywords": c.get("keywords") or [],
            "tribe_name": c.get("tribe_name") or "",
            "card_set_id": set_id,
            "in_rotation": set_id in rotation_set_ids,
            "is_token": set_id == TOKEN_SET_ID or not c.get("is_collectible", True),
            "effect_zh": zh_text,
            "countdown": countdowns.get(cid),
            "has_fusion": cid in fusion_cids,
            "has_activation": cid in activation_cids,
            "play_modes": [
                {"mode_id": m.get("mode_id"), "label": m.get("label"), "cost": m.get("cost"), "kind": m.get("kind")}
                for m in play_modes.get(cid, [])
            ],
        }

    emblems: Dict[str, dict] = {}
    for eid, edef in bundle.get("emblem_defs", []):
        src_cid = int(edef.get("source_card_id", 0))
        src_card = cards.get(src_cid, {})
        cinfo = crest_by_id.get(str(eid)) or crest_by_src.get(src_cid) or {}
        emblems[str(eid)] = {
            "emblem_id": str(eid),
            "source_card_id": src_cid,
            "name": cinfo.get("crest_name") or src_card.get("name") or str(eid),
            "text_zh": cinfo.get("text_zh") or src_card.get("effect_zh") or "纹章效果",
            "timing": cinfo.get("timing") or "",
            "countdown": edef.get("countdown"),
        }

    with open(DECKS_V6_PATH, "r", encoding="utf-8") as f:
        raw_decks = json.load(f)["decks"]
    decks = _merge_spec_pool_decks(raw_decks, cards, rotation_set_ids)
    decks_by_id = {d["id"]: d for d in decks}
    images = _scan_images(ASSETS_DIR)
    dense_to_cid: Dict[int, int] = {idx + 1: int(c["card_id"]) for idx, c in enumerate(bundle["cards"])}
    return cards, emblems, decks, decks_by_id, images, dense_to_cid, rotation_set_ids, unlimited_set_ids


CARD_CATALOG, EMBLEM_CATALOG, DECKS_LIST, DECKS_BY_ID, IMAGE_INDEX, DENSE_TO_CID, ROTATION_SET_IDS, UNLIMITED_SET_IDS = _load_catalog()
EXPANSION_SET_IDS = sorted(UNLIMITED_SET_IDS - {BASIC_SET_ID})


def _deck_cost_curve(card_ids: List[int]) -> List[int]:
    curve = [0] * 9  # 0..7, 8+
    for cid in card_ids:
        c = CARD_CATALOG.get(int(cid))
        cost = int(c["cost"]) if c else 0
        curve[min(8, max(0, cost))] += 1
    return curve


def _load_custom_decks() -> List[dict]:
    if not os.path.exists(CUSTOM_DECKS_PATH):
        return []
    try:
        with open(CUSTOM_DECKS_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        items = raw.get("decks", raw) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []
        out = []
        for d in items:
            if not isinstance(d, dict) or not d.get("id") or not isinstance(d.get("card_ids"), list):
                continue
            cid_list = [int(x) for x in d["card_ids"]]
            cls_id = int(d.get("class_id", 0))
            fmt = str(d.get("format") or "").strip().lower()
            if fmt not in VALID_DECK_FORMATS:
                fmt = ""
            out.append({
                "id": str(d["id"]),
                "name": str(d.get("name") or d["id"]),
                "archetype": str(d.get("archetype") or "自组卡组"),
                "class_id": cls_id,
                "class_name": CLASS_CN.get(cls_id, str(d.get("class_name") or "")),
                "source": "custom",
                "ladder_eligible": False,
                "is_custom": True,
                "format": fmt,
                "updated_at": str(d.get("updated_at") or ""),
                "card_ids": cid_list,
            })
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] failed to load custom_decks.json: {exc}")
        return []


def _save_custom_decks(decks: List[dict]) -> None:
    os.makedirs(os.path.dirname(CUSTOM_DECKS_PATH), exist_ok=True)
    tmp_path = CUSTOM_DECKS_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump({"decks": decks}, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, CUSTOM_DECKS_PATH)


def _all_decks() -> List[dict]:
    return _load_custom_decks() + DECKS_LIST


def _find_deck(deck_id: str) -> Optional[dict]:
    for d in _load_custom_decks():
        if d["id"] == deck_id:
            return d
    return DECKS_BY_ID.get(deck_id)


def _deck_is_rotation(card_ids: List[int]) -> bool:
    """所有卡牌均属于指定环境卡包时返回 True。"""
    for cid in card_ids:
        meta = CARD_CATALOG.get(int(cid))
        if not meta:
            return False
        if int(meta.get("card_set_id", 0)) not in ROTATION_SET_IDS:
            return False
    return True


def _deck_summary(d: dict) -> dict:
    cids = [int(x) for x in (d.get("card_ids") or [])]
    is_custom = bool(d.get("is_custom") or d.get("source") == "custom")
    is_rotation = _deck_is_rotation(cids)
    fmt = str(d.get("format") or "").strip().lower()
    if not is_custom or fmt not in VALID_DECK_FORMATS:
        fmt = "rotation" if is_rotation else "unlimited"
    return {
        "id": d["id"],
        "name": d["name"],
        "archetype": d.get("archetype", d["name"]),
        "class_id": int(d["class_id"]),
        "class_name": d.get("class_name") or CLASS_CN.get(int(d["class_id"]), ""),
        "source": d.get("source", "community"),
        "ladder_eligible": bool(d.get("ladder_eligible", False)),
        "is_v8_spec": bool(d.get("is_v8_spec", False)),
        "spec_role": d.get("spec_role") or "",
        "rating": d.get("rating"),
        "is_custom": is_custom,
        "is_rotation": is_rotation,
        "format": fmt,
        "updated_at": d.get("updated_at", ""),
        "card_count": len(cids),
        "cost_curve": _deck_cost_curve(cids),
    }

EVENT_KIND_CN = {
    "turn_started": "回合开始",
    "turn_ended": "回合结束",
    "card_drawn": "抽牌",
    "card_played": "打出卡牌",
    "follower_summoned": "随从登场",
    "amulet_entered": "护符置场",
    "spell_resolved": "法术结算",
    "follower_evolved": "进化",
    "follower_super_evolved": "超进化",
    "attack_declared": "攻击宣言",
    "damage_applied": "造成伤害",
    "leader_healed": "主战者回复",
    "drain_healed": "吸血回复",
    "barrier_consumed": "消耗屏障",
    "follower_destroyed": "随从破坏",
    "amulet_destroyed": "护符破坏",
    "card_banished": "消失",
    "card_discarded": "弃牌",
    "card_returned_to_hand": "回手",
    "card_added_to_hand": "加入手牌",
    "card_fused": "融合",
    "card_burned": "爆牌",
    "amulet_activated": "启动护符",
    "extra_pp_used": "使用额外PP",
    "game_ended": "对局结束",
}


def card_name(cid: Optional[int]) -> str:
    if cid is None:
        return "未知卡牌"
    c = CARD_CATALOG.get(int(cid))
    return c["name"] if c else f"卡牌#{cid}"


def sanitize_state(st: dict, viewer: int) -> dict:
    """Attach Chinese card/emblem metadata without leaking hidden opponent info."""
    for p in st.get("players", []):
        seat = p["seat"]
        is_owner = viewer < 0 or seat == viewer
        for h in p.get("hand", []):
            if h.get("visible") and "card_id" in h:
                meta = CARD_CATALOG.get(int(h["card_id"]), {})
                h["effect_zh"] = meta.get("effect_zh", "")
                h["has_fusion"] = meta.get("has_fusion", False)
                h["tribe_name"] = meta.get("tribe_name", "")
            elif not is_owner:
                h.pop("card_id", None)
                h.pop("name", None)
        for b in p.get("board", []):
            meta = CARD_CATALOG.get(int(b["card_id"]), {})
            b["effect_zh"] = meta.get("effect_zh", "")
            b["has_activation"] = meta.get("has_activation", False)
            b["card_type"] = meta.get("card_type", b.get("kind"))
        for g in p.get("graveyard", []):
            meta = CARD_CATALOG.get(int(g["card_id"]), {})
            g["effect_zh"] = meta.get("effect_zh", "")
        for em in p.get("emblems", []):
            em_meta = EMBLEM_CATALOG.get(str(em["emblem_id"]), {})
            em["name"] = em_meta.get("name") or card_name(em.get("source_card_id"))
            em["text_zh"] = em_meta.get("text_zh") or "纹章效果"
            em["timing"] = em_meta.get("timing") or ""
        for fa in p.get("faiths", []):
            fa["name"] = card_name(fa.get("source_card_id"))
            fa["text_zh"] = CARD_CATALOG.get(int(fa.get("source_card_id") or 0), {}).get("effect_zh", "")
    pc = st.get("pending_choice")
    if pc:
        if viewer >= 0 and pc.get("player_index") != viewer and pc.get("choice_kind") == "hand":
            pc["options"] = []
        for opt in pc.get("options", []):
            cid = opt.get("card_id")
            if cid is not None:
                opt["effect_zh"] = CARD_CATALOG.get(int(cid), {}).get("effect_zh", "")
    return st


def sanitize_events(events: List[dict], viewer: int) -> List[dict]:
    out = []
    for ev in events:
        item = dict(ev)
        seat = item.get("seat")
        is_public = item.get("card_public", True)
        if viewer >= 0 and seat != viewer and not is_public:
            item["card_id"] = None
            item["card_name"] = "未知卡牌"
        else:
            if item.get("card_id") is not None:
                item["card_name"] = card_name(item["card_id"])
        if item.get("target_card_id") is not None:
            item["target_card_name"] = card_name(item["target_card_id"])
        item["kind_zh"] = EVENT_KIND_CN.get(item.get("kind", ""), item.get("kind", ""))
        out.append(item)
    return out


def describe_action_rich(game: swb_core.Game, action_id: int, state_before: dict, actor: int, viewer: int) -> dict:
    raw = json.loads(swb_core.describe_action(game, action_id))
    atype = raw.get("type", "unknown")
    is_hidden_actor = viewer >= 0 and actor != viewer
    source_card: Optional[dict] = None
    target_info: Optional[dict] = None
    desc_zh = f"动作 #{action_id}"

    if atype == "end_turn":
        desc_zh = "结束回合"
    elif atype == "use_extra_pp":
        desc_zh = "使用额外 PP (+1)"
    elif atype in ("play", "play_special"):
        cid = raw.get("card")
        mode = raw.get("mode", "normal")
        cname = card_name(cid)
        source_card = {"card_id": cid, "name": cname, "hand_slot": raw.get("hand_slot"), "mode": mode}
        if mode and mode != "normal":
            mode_lbl = ""
            for pm in CARD_CATALOG.get(int(cid or 0), {}).get("play_modes", []):
                if pm.get("mode_id") == mode:
                    mode_lbl = pm.get("label") or ""
                    break
            if not mode_lbl:
                mtype = str(raw.get("mode_type") or "")
                mcost = raw.get("mode_cost")
                mtype_zh = {"enhance": "强化", "accelerate": "激奏", "crystallize": "结晶", "earth_rite": "土之秘术"}.get(mtype, mtype or mode)
                mode_lbl = f"{mtype_zh} {mcost}" if mcost is not None else mtype_zh
            desc_zh = f"以[{mode_lbl}]打出 {cname}"
        else:
            desc_zh = f"打出 {cname}"
    elif atype == "begin_fusion":
        cid = raw.get("card")
        cname = card_name(cid)
        source_card = {"card_id": cid, "name": cname, "hand_slot": raw.get("hand_slot")}
        desc_zh = f"发动融合：{cname}"
    elif atype == "attack":
        atk_cid = raw.get("attacker") if raw.get("attacker") is not None else raw.get("card")
        atk_name = card_name(atk_cid)
        atk_slot = raw.get("attacker_slot")
        source_card = {"card_id": atk_cid, "name": atk_name, "board_slot": atk_slot}
        tgt_raw = raw.get("target")
        if tgt_raw == "leader" or (isinstance(tgt_raw, dict) and tgt_raw.get("zone") == "leader"):
            target_info = {"kind": "leader", "seat": 1 - actor, "name": "敌方主战者" if actor == viewer else "我方主战者"}
            desc_zh = f"{atk_name} 攻击 主战者"
        elif isinstance(tgt_raw, dict):
            tcid = tgt_raw.get("card")
            tslot = tgt_raw.get("slot") if tgt_raw.get("slot") is not None else tgt_raw.get("board_slot")
            tname = card_name(tcid)
            target_info = {"kind": "board", "seat": 1 - actor, "board_slot": tslot, "card_id": tcid, "name": tname}
            desc_zh = f"{atk_name} 攻击 {tname}"
    elif atype == "evolve":
        cid = raw.get("card")
        cname = card_name(cid)
        source_card = {"card_id": cid, "name": cname, "board_slot": raw.get("board_slot")}
        desc_zh = f"进化 {cname}"
    elif atype == "super_evolve":
        cid = raw.get("card")
        cname = card_name(cid)
        source_card = {"card_id": cid, "name": cname, "board_slot": raw.get("board_slot")}
        desc_zh = f"超进化 {cname}"
    elif atype == "activate_amulet":
        cid = raw.get("card")
        cname = card_name(cid)
        source_card = {"card_id": cid, "name": cname, "board_slot": raw.get("board_slot")}
        desc_zh = f"启动护符 {cname}"
    elif atype in ("choose", "choose_graveyard"):
        opt = raw.get("option") or {}
        ckind = raw.get("choice_kind", "")
        opt_id = str(opt.get("option_id") or "")
        if is_hidden_actor and opt_id.startswith("mulligan:"):
            mask_val = int(opt_id.split(":", 1)[1]) if opt_id.split(":", 1)[1].isdigit() else 0
            swap_n = bin(mask_val).count("1")
            desc_zh = "保留全部起手牌" if swap_n == 0 else f"起手换牌（更换 {swap_n} 张）"
            raw = {"type": atype, "choice_kind": "mulligan", "swap_count": swap_n}
        elif is_hidden_actor and ckind == "hand":
            desc_zh = "从手牌中选择1张卡牌"
            raw = {"type": atype, "choice_kind": "hand"}
        else:
            lbl = opt.get("label") or "选项"
            tgt = opt.get("target")
            if isinstance(tgt, dict):
                tcid = tgt.get("card")
                tname = card_name(tcid)
                target_info = {"kind": tgt.get("zone", "unknown"), "card_id": tcid, "name": tname, "seat": tgt.get("seat")}
                desc_zh = f"选择：{tname}"
            elif tgt == "leader":
                target_info = {"kind": "leader"}
                desc_zh = f"选择：{lbl}"
            else:
                desc_zh = f"选择：{lbl}"
    elif atype == "graveyard_page":
        is_next = raw.get("next", True)
        desc_zh = "墓地下一页" if is_next else "墓地上一页"

    return {
        "action_id": action_id,
        "type": atype,
        "desc_zh": desc_zh,
        "source_card": source_card,
        "target_info": target_info,
        "raw": raw,
    }


_NEURAL_CACHE: Dict[str, Any] = {}


def _get_neural_bundle(model_path: str):
    if model_path in _NEURAL_CACHE:
        return _NEURAL_CACHE[model_path]
    import numpy as np
    import torch
    from net_v6 import ACTION_SIZE, OBS_V3_SIZE
    from net_v7 import load_net_any

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    net = load_net_any(model_path, dev)
    # 推理期权重不变：若模型支持则整表缓存卡牌嵌入，避免叶子批反复算 static_proj
    if hasattr(net, "cache_card_emb_table"):
        try:
            net.cache_card_emb_table()
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] cache_card_emb_table failed: {exc}")

    cap = 2048
    obs_buf = np.empty(cap * OBS_V3_SIZE, dtype=np.uint8)
    val_buf = np.empty(cap, dtype=np.float32)
    logits_buf = np.empty(cap * ACTION_SIZE, dtype=np.float32)

    def serve_fn(n: int):
        x = torch.from_numpy(obs_buf[: n * OBS_V3_SIZE].reshape(n, OBS_V3_SIZE)).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, v_pub, _ = net.forward_actor(x)
        val_buf[:n] = (0.85 * v_pub.float()).clamp(-0.85, 0.85).cpu().numpy()
        logits_buf[: n * ACTION_SIZE] = logits.float().cpu().numpy().reshape(-1)

    srv = swb_core.NetServer(serve_fn, obs_buf, val_buf, logits_buf, min_rows=1, max_wait_us=1000, obs_size=OBS_V3_SIZE)
    bundle_obj = {"net": net, "dev": dev, "bf16": use_bf16, "srv": srv, "obs_buf": obs_buf, "val_buf": val_buf, "logits_buf": logits_buf}
    _NEURAL_CACHE[model_path] = bundle_obj
    return bundle_obj


def _active_ppo_path() -> Optional[str]:
    # 优先 v8 长程续训主力（v8_long_6h.pt），其次 v7 健康主力，再退回 v6.2 / v6.1
    if os.path.exists(PPO_V8_LONG_PATH):
        return PPO_V8_LONG_PATH
    if os.path.exists(PPO_V7_MASTER_PATH):
        return PPO_V7_MASTER_PATH
    if os.path.exists(PPO_V62_PATH):
        return PPO_V62_PATH
    if os.path.exists(PPO_V61_PATH):
        return PPO_V61_PATH
    return None


def _eval_win_pct(game: swb_core.Game, perspective_seat: int) -> Optional[float]:
    if perspective_seat not in (0, 1):
        return None
    # 终局直接用胜者判定，避免网络对已结束局面的外推失真
    if game.terminated:
        if game.winner is None:
            return 50.0
        return 100.0 if int(game.winner) == perspective_seat else 0.0
    ppo_path = _active_ppo_path()
    if not ppo_path:
        return None
    import numpy as np
    import torch

    nb = _get_neural_bundle(ppo_path)
    # 对齐 serve.rs::view_of 视角：网络只该吃「当前行动方」的观测（my_turn=1）。
    # 若当前行动方不是我方，则用行动方观测推理并取反，避免喂 my_turn=0 的 OOD 观测。
    actor = int(game.decision_player)
    flip = actor != perspective_seat
    obs_seat = actor if flip else perspective_seat
    obs_np = np.frombuffer(game.observation_v3(obs_seat), dtype=np.uint8).copy()
    obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(nb["dev"])
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=nb["bf16"]):
        _, v_pub, _ = nb["net"].forward_actor(obs_t)
    val = float(v_pub.float().item())
    if flip:
        val = -val
    return round(max(0.0, min(100.0, 50.0 + 50.0 * val)), 1)


def own_remaining_deck(game: swb_core.Game, seat: int) -> List[dict]:
    import numpy as np

    obs = bytes(game.observation_v3(seat))
    bag = np.frombuffer(obs[896:976], dtype="<u2")
    counts: Dict[int, int] = {}
    for v in bag:
        iv = int(v)
        if iv <= 0:
            continue
        cid = DENSE_TO_CID.get(iv)
        if cid:
            counts[cid] = counts.get(cid, 0) + 1
    out = []
    for cid, cnt in counts.items():
        meta = CARD_CATALOG.get(cid, {})
        out.append({
            "card_id": cid,
            "name": meta.get("name", f"#{cid}"),
            "cost": int(meta.get("cost", 0)),
            "card_type": meta.get("card_type", ""),
            "effect_zh": meta.get("effect_zh", ""),
            "count": cnt,
        })
    out.sort(key=lambda c: (c["cost"], c["card_id"]))
    return out


def extract_opp_revealed_cards(pub_st: dict, opp_seat: int) -> List[int]:
    p = pub_st.get("players", [])[opp_seat]
    revealed: List[int] = []
    for b in p.get("board", []):
        cid = b.get("card_id")
        if cid and not CARD_CATALOG.get(int(cid), {}).get("is_token", False):
            revealed.append(int(cid))
    for g in p.get("graveyard", []):
        cid = g.get("card_id")
        if cid and not g.get("token", False) and not CARD_CATALOG.get(int(cid), {}).get("is_token", False):
            revealed.append(int(cid))
    for x in p.get("banished", []):
        cid = x.get("card_id")
        if cid and not CARD_CATALOG.get(int(cid), {}).get("is_token", False):
            revealed.append(int(cid))
    for h in p.get("hand", []):
        if h.get("visible") and h.get("card_id") and not CARD_CATALOG.get(int(h["card_id"]), {}).get("is_token", False):
            revealed.append(int(h["card_id"]))
    return revealed


def _make_exp_pimc_teacher(nb: dict, seed: int) -> swb_core.Teacher:
    """Stage 0 EXP 搜索配置（v8_long_6h_pimc / v7_master_pimc 共用）。

    worlds=4, beam=16, node_cap=600, reply_firsts=5, reply_cap=5,
    lethal_budget=3000, reply_lethal_budget=300, prior_beam=6,
    step_prior_k=6, reply_prior_k=6, alpha=0.95, threads=4,
    进化点启发式 (1.2, 1.8) + 自动 burst 斩杀剪枝。
    """
    t = swb_core.Teacher(
        worlds=4, beam=16, per_root=1, max_depth=16, node_cap=600,
        reply=True, reply_beam=3, reply_depth=10, reply_node_cap=200,
        reply_firsts=5, reply_per_first=1, reply_cap=5,
        lethal_budget=3000, threads=4, seed=seed, reply_lethal_budget=300,
    )
    attach_arch_belief(t)
    # 注意：set_heuristic 末尾会 use_heuristic() 重置评估器，必须在 set_net 之前调用
    t.set_heuristic(None, None, None, None, 1.2, 1.8)
    t.set_net(
        nb["srv"], alpha=0.95, prior_k=0, leaf_top=0, reply_leaf_top=0,
        win_value=1.0, step_prior_k=6, reply_prior_k=6,
        neural_beam=False, prior_beam=6,
    )
    apply_burst(t)
    return t


def make_teacher(kind: str, seed: int) -> Optional[swb_core.Teacher]:
    if kind == "pimc_std":
        t = swb_core.Teacher(worlds=6, beam=16, reply=True, threads=4, seed=seed)
        attach_arch_belief(t)
        return t
    if kind == "pimc_fast":
        t = swb_core.Teacher(worlds=2, beam=12, reply=False, threads=2, seed=seed)
        attach_arch_belief(t)
        return t
    if kind == "v8_lapin_s2_pimc" and os.path.exists(PPO_V8_LAPIN_S2_PATH):
        nb = _get_neural_bundle(PPO_V8_LAPIN_S2_PATH)
        return _make_exp_pimc_teacher(nb, seed)
    if kind == "v8_lapin_s1_pimc" and os.path.exists(PPO_V8_LAPIN_S1_PATH):
        nb = _get_neural_bundle(PPO_V8_LAPIN_S1_PATH)
        return _make_exp_pimc_teacher(nb, seed)
    if kind == "v8_long_6h_pimc" and os.path.exists(PPO_V8_LONG_PATH):
        # v8 长程续训（6h / 260M steps）+ Stage 0 EXP 强搜（贝叶斯读牌）
        nb = _get_neural_bundle(PPO_V8_LONG_PATH)
        return _make_exp_pimc_teacher(nb, seed)
    if kind in ("v7_master_pimc", "v7_best_pimc") and os.path.exists(PPO_V7_MASTER_PATH):
        # v7 健康主力 + Stage 0 EXP 强搜（与 v8_long_6h_pimc 参数对齐）
        nb = _get_neural_bundle(PPO_V7_MASTER_PATH)
        return _make_exp_pimc_teacher(nb, seed)
    if kind == "v6_2_master_pimc" and os.path.exists(PPO_V62_PATH):
        nb = _get_neural_bundle(PPO_V62_PATH)
        t = swb_core.Teacher(
            worlds=4, beam=16, per_root=1, max_depth=16, node_cap=600,
            reply=True, reply_beam=3, reply_depth=10, reply_node_cap=200,
            reply_firsts=3, reply_per_first=1, reply_cap=3, lethal_budget=400,
            threads=1, seed=seed,
        )
        attach_arch_belief(t)
        t.set_net(nb["srv"], alpha=0.7, prior_k=V62_PRIOR_K, leaf_top=0, reply_leaf_top=0, win_value=1.0)
        return t
    if kind in ("v6_1_ppo_pimc", "v6_ppo_pimc") and os.path.exists(PPO_V61_PATH):
        nb = _get_neural_bundle(PPO_V61_PATH)
        t = swb_core.Teacher(
            worlds=4, beam=16, per_root=1, max_depth=16, node_cap=600,
            reply=True, reply_beam=3, reply_depth=10, reply_node_cap=200,
            reply_firsts=3, reply_per_first=1, reply_cap=3, lethal_budget=400,
            threads=1, seed=seed,
        )
        attach_arch_belief(t)
        t.set_net(nb["srv"], alpha=0.7, prior_k=0, leaf_top=0, reply_leaf_top=0, win_value=1.0)
        return t
    return None


def opp_label_zh(kind: str) -> str:
    return {
        "v8_lapin_s2_pimc": "v8_lapin_s2 兔子专精二期 + PIMC 强搜（worlds=4, 贝叶斯读牌）",
        "v8_lapin_s2": "v8_lapin_s2 兔子专精二期（纯神经秒出）",
        "v8_lapin_s1_pimc": "v8_lapin_s1 兔子专精一期 + PIMC 强搜（worlds=4, 贝叶斯读牌）",
        "v8_lapin_s1": "v8_lapin_s1 兔子专精一期（纯神经秒出）",
        "v8_long_6h_pimc": "v8_long_6h 260M 长程续训 + PIMC 强搜（worlds=4, 贝叶斯读牌）",
        "v8_long_6h": "v8_long_6h 260M 长程续训（纯神经秒出）",
        "v7_master_pimc": "v7_s3c_rnad_clean_20m + PIMC 强搜（worlds=4, 贝叶斯读牌）",
        "v7_master": "v7_s3c_rnad_clean_20m（纯神经秒出）",
        "v7_best_pimc": "v7_s3c_rnad_clean_20m + PIMC 强搜（worlds=4, 贝叶斯读牌）",
        "v7_best": "v7_s3c_rnad_clean_20m（纯神经秒出）",
        "pimc_std": "PIMC 搜索教师（标准 worlds=6, beam=16, reply=True）",
        "pimc_fast": "PIMC 快速教师（worlds=2, beam=12, reply=False）",
        "v6_2_master": "v6.2_master（纯神经秒出）",
        "v6_2_master_pimc": "v6.2_master + PIMC 大师（贝叶斯读牌）",
        "v6_1_ppo": "v6.1_ppo（纯神经秒出）",
        "v6_1_ppo_pimc": "v6.1_ppo + PIMC 搜索（大师）",
        "v6_ppo_10m": "v6.1_ppo（纯神经秒出）",
        "v6_ppo_pimc": "v6.1_ppo + PIMC 搜索（大师）",
        "random": "随机策略",
    }.get(kind, kind)


class GameSession:
    def __init__(
        self,
        session_id: str,
        mode: str,
        deck_a: dict,
        deck_b: dict,
        human_seat: int,
        opp_type: str,
        ai_a_type: str,
        ai_b_type: str,
        mulligan_mode: str,
        seed: int,
        first_seat: int,
    ):
        self.session_id = session_id
        self.mode = mode  # "human" | "watch"
        self.deck_a = deck_a
        self.deck_b = deck_b
        self.human_seat = human_seat  # 0 or 1 in human mode, -1 or 0 in watch mode
        self.opp_type = opp_type
        self.ai_a_type = ai_a_type
        self.ai_b_type = ai_b_type
        self.mulligan_mode = mulligan_mode
        self.seed = seed
        self.first_seat = first_seat
        self.rng = random.Random(seed)
        self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.saved_log_path: Optional[str] = None

        self.game = swb_core.new_game(
            deck_a["card_ids"], deck_a["class_id"],
            deck_b["card_ids"], deck_b["class_id"],
            seed, first_seat,
        )
        self.game.set_record_events(True)

        self.teachers: Dict[int, Optional[swb_core.Teacher]] = {}
        if mode == "human":
            self.teachers[human_seat] = None
            self.teachers[1 - human_seat] = make_teacher(opp_type, seed + 101)
            self.opponent_label = f"{opp_label_zh(opp_type)} ({deck_b['name'] if human_seat == 0 else deck_a['name']})"
        else:
            self.teachers[0] = make_teacher(ai_a_type, seed + 101)
            self.teachers[1] = make_teacher(ai_b_type, seed + 202)
            self.opponent_label = f"观战：{opp_label_zh(ai_a_type)} vs {opp_label_zh(ai_b_type)}"

        self.coach_teacher: Optional[swb_core.Teacher] = None
        self.turn_hands: Dict[int, Tuple[List[int], List[int]]] = {}
        self.replay_entries: List[str] = []
        self.loop_trackers: List[dict] = [{}, {}]
        self.undo_stack: List[dict] = []
        self.win_history: List[dict] = []
        self.blunders: List[dict] = []
        # 我方当前回合开局时的胜率（整回合伏笔判定用）
        self.turn_start_pct: Optional[float] = None
        # 整局只读逐帧记录（供前端无损回看，不随悔棋消耗/回滚）
        self.replay_frames: List[dict] = []
        self._record_turn_hands()

    def push_undo(self):
        snap = {
            "game": self.game.clone_game(),
            "turn_hands": copy.deepcopy(self.turn_hands),
            "replay_entries": list(self.replay_entries),
            "loop_trackers": copy.deepcopy(self.loop_trackers),
            "win_history": copy.deepcopy(self.win_history),
            "blunders": copy.deepcopy(self.blunders),
            "turn_start_pct": self.turn_start_pct,
            "saved_log_path": self.saved_log_path,
        }
        self.undo_stack.append(snap)
        if len(self.undo_stack) > 300:
            self.undo_stack.pop(0)

    def undo_last(self) -> bool:
        if not self.undo_stack:
            return False
        snap = self.undo_stack.pop()
        self.game = snap["game"]
        self.game.set_record_events(True)
        self.game.drain_events()
        self.turn_hands = snap["turn_hands"]
        self.replay_entries = snap["replay_entries"]
        self.loop_trackers = snap["loop_trackers"]
        self.win_history = snap["win_history"]
        self.blunders = snap["blunders"]
        self.turn_start_pct = snap.get("turn_start_pct")
        self.saved_log_path = snap["saved_log_path"]
        return True

    def viewer_seat(self) -> int:
        return self.human_seat if self.mode == "human" else -1

    def _record_turn_hands(self):
        t = int(self.game.turn)
        st = json.loads(self.game.ui_state(-1))
        if st.get("phase") != "mulligan" and t not in self.turn_hands:
            self.turn_hands[t] = self.game.both_hands()

    def _choose_ai_action(self, seat: int) -> int:
        legal = self.game.legal_actions()
        if not legal:
            raise RuntimeError("No legal actions available")
        if len(legal) == 1:
            return int(legal[0])
        ai_kind = self.opp_type if self.mode == "human" else (self.ai_a_type if seat == 0 else self.ai_b_type)
        model_path = None
        if ai_kind == "v8_lapin_s2" and os.path.exists(PPO_V8_LAPIN_S2_PATH):
            model_path = PPO_V8_LAPIN_S2_PATH
        elif ai_kind == "v8_lapin_s1" and os.path.exists(PPO_V8_LAPIN_S1_PATH):
            model_path = PPO_V8_LAPIN_S1_PATH
        elif ai_kind == "v8_long_6h" and os.path.exists(PPO_V8_LONG_PATH):
            model_path = PPO_V8_LONG_PATH
        elif ai_kind in ("v7_master", "v7_best") and os.path.exists(PPO_V7_MASTER_PATH):
            model_path = PPO_V7_MASTER_PATH
        elif ai_kind == "v6_2_master" and os.path.exists(PPO_V62_PATH):
            model_path = PPO_V62_PATH
        elif ai_kind in ("v6_1_ppo", "v6_ppo_10m") and os.path.exists(PPO_V61_PATH):
            model_path = PPO_V61_PATH
        if model_path:
            import numpy as np
            import torch
            from net_v6 import select_action_anti_loop
            nb = _get_neural_bundle(model_path)
            obs_np = np.frombuffer(self.game.observation_v3(seat), dtype=np.uint8).copy()
            obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(nb["dev"])
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=nb["bf16"]):
                logits, _, _ = nb["net"].forward_actor(obs_t)
            return select_action_anti_loop(self.game, logits[0], legal, self.loop_trackers[seat], temperature=0.0)
        teacher = self.teachers.get(seat)
        if teacher is None:
            return int(self.rng.choice(legal))
        return int(teacher.act(self.game))

    def _step_one(self, action_id: int) -> dict:
        actor = int(self.game.decision_player)
        viewer = self.viewer_seat()
        before_raw = json.loads(self.game.ui_state(viewer))
        rich = describe_action_rich(self.game, action_id, before_raw, actor, viewer)
        # Replay text (always full info for post-game log)
        full_rich = describe_action_rich(self.game, action_id, json.loads(self.game.ui_state(-1)), actor, -1)
        seat_lbl = "先手" if actor == self.first_seat else "后手"
        self.replay_entries.append(f"- [T{self.game.turn} P{actor}({seat_lbl})] {full_rich['desc_zh']}")

        self.game.step(action_id)
        evs = json.loads(self.game.drain_events())
        term_viewer = -1 if (self.game.terminated or self.game.truncated) else viewer
        after_raw = sanitize_state(json.loads(self.game.ui_state(term_viewer)), term_viewer)
        self._record_turn_hands()

        if (self.game.terminated or self.game.truncated) and self.saved_log_path is None:
            self._save_replay_log()

        frame = {
            "actor": actor,
            "action_id": action_id,
            "action_desc_zh": rich["desc_zh"],
            "action_kind": rich["type"],
            "source_card": rich["source_card"],
            "target_info": rich["target_info"],
            "events": sanitize_events(evs, term_viewer),
            "state_after": after_raw,
        }
        # 只读整局帧序列（独立于悔棋栈，不消耗/不回滚）
        self.replay_frames.append(frame)
        return frame

    def run_auto_mulligan_if_needed(self) -> List[dict]:
        frames: List[dict] = []
        if self.mode == "human" and self.mulligan_mode == "auto":
            while not self.game.terminated and not self.game.truncated:
                st = json.loads(self.game.ui_state(self.viewer_seat()))
                if st["phase"] != "mulligan":
                    break
                dp = int(self.game.decision_player)
                if dp == self.human_seat:
                    legal = self.game.legal_actions()
                    act = 45 if 45 in legal else legal[0]
                else:
                    act = self._choose_ai_action(dp)
                frames.append(self._step_one(act))
        frames.extend(self.advance_ai())
        return frames

    def advance_ai(self, max_steps: int = 120) -> List[dict]:
        frames: List[dict] = []
        if self.mode != "human":
            return frames
        steps = 0
        while not self.game.terminated and not self.game.truncated and int(self.game.decision_player) != self.human_seat:
            act = self._choose_ai_action(int(self.game.decision_player))
            frames.append(self._step_one(act))
            steps += 1
            if steps >= max_steps:
                break
        return frames

    def advance_watch(self, steps_limit: int = 1) -> List[dict]:
        frames: List[dict] = []
        if self.game.terminated or self.game.truncated:
            return frames
        for i in range(max(1, min(60, steps_limit))):
            if self.game.terminated or self.game.truncated:
                break
            act = self._choose_ai_action(int(self.game.decision_player))
            frames.append(self._step_one(act))
            # 观战模式为「胜率曲线」补充采样（每 2 步一次单次前向，代价极低）
            if i % 2 == 0 and len(self.win_history) < 600:
                pct = _eval_win_pct(self.game, 0)
                if pct is not None:
                    self.win_history.append({
                        "step": len(self.win_history),
                        "turn": int(self.game.turn),
                        "actor": int(frames[-1]["actor"]),
                        "desc": frames[-1]["action_desc_zh"],
                        "win_pct": pct,
                    })
        return frames

    def current_payload(self, frames: Optional[List[dict]] = None) -> dict:
        viewer = self.viewer_seat()
        is_ended = bool(self.game.terminated or self.game.truncated)
        state_viewer = -1 if is_ended else viewer
        st = sanitize_state(json.loads(self.game.ui_state(state_viewer)), state_viewer)
        pub_st = json.loads(self.game.ui_state(viewer))
        own_seat = self.human_seat if self.mode == "human" else 0
        opp_seat = 1 - own_seat
        own_deck = own_remaining_deck(self.game, own_seat)
        opp_class = int(pub_st["players"][opp_seat]["class_id"])
        opp_read = infer_opponent_archetypes(opp_class, extract_opp_revealed_cards(pub_st, opp_seat), top_k=3)
        top_blunders = sorted(self.blunders, key=lambda x: x["drop"], reverse=True)[:3]

        legal = self.game.legal_actions() if not is_ended else []
        legal_meta: List[dict] = []
        if self.mode == "watch" or int(st["decision_player"]) == self.human_seat:
            actor = int(st["decision_player"])
            for a in legal:
                legal_meta.append(describe_action_rich(self.game, int(a), st, actor, state_viewer))
        replay_turn_hands = None
        if is_ended:
            replay_turn_hands = [
                {
                    "turn": int(t),
                    "p0": [card_name(c) for c in h0],
                    "p1": [card_name(c) for c in h1],
                }
                for t, (h0, h1) in sorted(self.turn_hands.items())
            ]
        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "human_seat": self.human_seat,
            "viewer": state_viewer,
            "opponent_label": self.opponent_label,
            "deck_a": {"id": self.deck_a["id"], "name": self.deck_a["name"], "class_name": self.deck_a["class_name"]},
            "deck_b": {"id": self.deck_b["id"], "name": self.deck_b["name"], "class_name": self.deck_b["class_name"]},
            "state": st,
            "legal_actions": legal,
            "legal_meta": legal_meta,
            "frames": frames or [],
            "saved_log": self.saved_log_path,
            "replay_turn_hands": replay_turn_hands,
            "can_undo": len(self.undo_stack) > 0,
            "own_remaining_deck": own_deck,
            "opp_archetype_read": opp_read,
            "win_history": self.win_history,
            "blunders": top_blunders,
        }

    def _save_replay_log(self) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"match_{self.session_id[:8]}_{ts}.md"
        fpath = os.path.join(LOGS_DIR, fname)
        winner = self.game.winner
        win_str = "平局/未决" if winner is None else f"P{winner} ({self.deck_a['name'] if winner == 0 else self.deck_b['name']})"
        lines = [
            f"# SVWB v6 对局复盘战报 ({self.session_id[:8]})",
            "",
            f"- 时间：{self.created_at}",
            f"- 模式：{'人机对战' if self.mode == 'human' else 'AI 互打观战'}",
            f"- 对手：{self.opponent_label}",
            f"- P0：{self.deck_a['name']}（{self.deck_a['class_name']}）" + (" [先手]" if self.first_seat == 0 else " [后手]"),
            f"- P1：{self.deck_b['name']}（{self.deck_b['class_name']}）" + (" [先手]" if self.first_seat == 1 else " [后手]"),
            f"- 种子：{self.seed}",
            f"- 胜者：{win_str}（总回合 {self.game.turn}）",
            "",
            "## 各回合复盘手牌（含双方隐藏手牌）",
        ]
        for t in sorted(self.turn_hands):
            h0, h1 = self.turn_hands[t]
            h0_str = "、".join(card_name(c) for c in h0) or "空"
            h1_str = "、".join(card_name(c) for c in h1) or "空"
            lines.append(f"### 第 {t} 回合")
            lines.append(f"- 〔复盘手牌〕P0：{h0_str} ｜ P1：{h1_str}")
        lines.append("")
        lines.append("## 动作序列")
        lines.extend(self.replay_entries)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        self.saved_log_path = fpath
        return fpath


SESSIONS: Dict[str, GameSession] = {}

app = FastAPI(title="SVWB v6 (Rust swb-core)", version="6.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class NewGameReq(BaseModel):
    mode: str = "human"
    deck_a: str = "deckB"
    deck_b: str = "deckA"
    opp_type: str = "pimc_std"
    ai_a_type: str = "pimc_fast"
    ai_b_type: str = "pimc_std"
    mulligan: str = "manual"
    first_mode: str = "p0"  # "p0" | "p1" | "random"
    seed: Optional[int] = None


class ActionReq(BaseModel):
    session_id: str
    action_id: int


class WatchStepReq(BaseModel):
    session_id: str
    steps: int = 1


class CoachReq(BaseModel):
    session_id: str
    steps: int = 1


class SaveCustomDeckReq(BaseModel):
    id: Optional[str] = None
    name: str
    class_id: int
    archetype: str = "自组卡组"
    format: str = "rotation"
    card_ids: List[int]


@app.get("/")
def root_page():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        return HTMLResponse("<h1>SVWB v6</h1><p>static/index.html missing</p>")
    return FileResponse(index_path)


@app.get("/api/meta")
def get_meta():
    opps = []
    if os.path.exists(PPO_V8_LONG_PATH):
        opps.append({"id": "v8_long_6h_pimc", "name": "【全职业最强】v8_long_6h 260M 长程 + PIMC 强搜（worlds=4, 贝叶斯读牌）"})
        opps.append({"id": "v8_long_6h", "name": "v8_long_6h 260M 长程（纯神经秒出）"})
    if os.path.exists(PPO_V8_LAPIN_S2_PATH):
        opps.append({"id": "v8_lapin_s2_pimc", "name": "【兔子专精】v8_lapin_s2 二期 + PIMC 强搜（worlds=4, 贝叶斯读牌）"})
        opps.append({"id": "v8_lapin_s2", "name": "v8_lapin_s2 二期（纯神经秒出）"})
    if os.path.exists(PPO_V8_LAPIN_S1_PATH):
        opps.append({"id": "v8_lapin_s1_pimc", "name": "v8_lapin_s1 一期 + PIMC 强搜"})
        opps.append({"id": "v8_lapin_s1", "name": "v8_lapin_s1 一期（纯神经秒出）"})
    if os.path.exists(PPO_V7_MASTER_PATH):
        opps.append({"id": "v7_master_pimc", "name": "v7_s3c 20M + PIMC 强搜（worlds=4, 贝叶斯读牌）"})
        opps.append({"id": "v7_master", "name": "v7_s3c 20M（纯神经秒出）"})
    if os.path.exists(PPO_V62_PATH):
        opps.append({"id": "v6_2_master_pimc", "name": "v6.2_master + PIMC 大师（贝叶斯读牌）"})
        opps.append({"id": "v6_2_master", "name": "v6.2_master（纯神经秒出）"})
    if os.path.exists(PPO_V61_PATH):
        opps.append({"id": "v6_1_ppo_pimc", "name": "v6.1_ppo + PIMC 搜索（大师）"})
        opps.append({"id": "v6_1_ppo", "name": "v6.1_ppo（纯神经秒出）"})
    opps.extend([
        {"id": "pimc_std", "name": "PIMC 搜索教师（标准 worlds=6, beam=16, reply=True）"},
        {"id": "pimc_fast", "name": "PIMC 快速教师（worlds=2, beam=12, reply=False）"},
        {"id": "random", "name": "随机策略"},
    ])
    all_decks = _all_decks()
    return {
        "engine": f"swb-core {swb_core.version()} (obs v{swb_core.obs_version()}, action_dim={swb_core.action_size()})",
        "bundle_cards": BUNDLE_INFO[0],
        "bundle_rules": BUNDLE_INFO[1],
        "decks": [_deck_summary(d) for d in all_decks],
        "opponents": opps,
    }


@app.get("/api/cards")
def api_get_cards():
    items = []
    for cid, c in CARD_CATALOG.items():
        if c.get("is_token"):
            continue
        items.append({
            "card_id": cid,
            "name": c["name"],
            "class_id": c["class_id"],
            "class_name": c["class_name"],
            "cost": c["cost"],
            "card_type": c["card_type"],
            "attack": c["attack"],
            "health": c["health"],
            "keywords": c["keywords"],
            "tribe_name": c["tribe_name"],
            "effect_zh": c["effect_zh"],
            "card_set_id": int(c.get("card_set_id", 0)),
            "in_rotation": bool(c.get("in_rotation", False)),
            "has_image": cid in IMAGE_INDEX,
        })
    items.sort(key=lambda x: (x["cost"], x["class_id"], x["card_id"]))
    return {
        "cards": items,
        "count": len(items),
        "rotation_set_ids": sorted(ROTATION_SET_IDS),
        "all_set_ids": sorted(UNLIMITED_SET_IDS),
    }


@app.get("/api/decks/{deck_id}")
def api_get_deck_detail(deck_id: str):
    d = _find_deck(deck_id)
    if not d:
        raise HTTPException(status_code=404, detail="Deck not found")
    counts: Dict[int, int] = {}
    for cid in d.get("card_ids", []):
        ic = int(cid)
        counts[ic] = counts.get(ic, 0) + 1
    cards_info = []
    for cid, cnt in counts.items():
        meta = CARD_CATALOG.get(cid, {})
        cards_info.append({
            "card_id": cid,
            "name": meta.get("name", f"#{cid}"),
            "count": cnt,
            "cost": int(meta.get("cost", 0)),
            "card_type": meta.get("card_type", ""),
            "class_id": int(meta.get("class_id", 0)),
            "class_name": meta.get("class_name", ""),
            "attack": meta.get("attack"),
            "health": meta.get("health"),
            "keywords": meta.get("keywords") or [],
            "effect_zh": meta.get("effect_zh", ""),
            "card_set_id": int(meta.get("card_set_id", 0)),
            "in_rotation": bool(meta.get("in_rotation", False)),
        })
    cards_info.sort(key=lambda c: (c["cost"], c["card_id"]))
    out = _deck_summary(d)
    out["card_ids"] = [int(x) for x in d.get("card_ids", [])]
    out["cards"] = cards_info
    return out


@app.get("/api/custom_decks")
def api_list_custom_decks():
    decks = _load_custom_decks()
    return {"decks": [_deck_summary(d) for d in decks], "raw": decks}


@app.post("/api/custom_decks")
def api_save_custom_deck(req: SaveCustomDeckReq):
    name = (req.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="请输入卡组名称")
    if len(name) > 40:
        raise HTTPException(status_code=400, detail="卡组名称不能超过 40 个字符")
    cls_id = int(req.class_id)
    if cls_id not in (1, 2, 3, 4, 5, 6, 7):
        raise HTTPException(status_code=400, detail="职业必须为 1–7 之一")
    card_ids = [int(x) for x in (req.card_ids or [])]
    if len(card_ids) != 40:
        raise HTTPException(status_code=400, detail=f"卡组必须恰好 40 张（当前 {len(card_ids)} 张）")
    fmt = str(req.format or "rotation").strip().lower()
    if fmt not in VALID_DECK_FORMATS:
        raise HTTPException(status_code=400, detail="赛制只能为 rotation（指定）或 unlimited（无限）")

    counts: Dict[int, int] = {}
    for cid in card_ids:
        meta = CARD_CATALOG.get(cid)
        if not meta or meta.get("is_token"):
            raise HTTPException(status_code=400, detail=f"卡牌 #{cid} 不存在或为不可构筑衍生物")
        if meta["class_id"] not in (0, cls_id):
            raise HTTPException(
                status_code=400,
                detail=f"「{meta['name']}」属于 {meta['class_name']}，不能加入 {CLASS_CN[cls_id]} 卡组",
            )
        counts[cid] = counts.get(cid, 0) + 1
        if counts[cid] > 3:
            raise HTTPException(status_code=400, detail=f"「{meta['name']}」超过 3 张上限")

    if fmt == "rotation":
        legacy = []
        seen_legacy = set()
        for cid in card_ids:
            meta = CARD_CATALOG[cid]
            if int(meta.get("card_set_id", 0)) not in ROTATION_SET_IDS and cid not in seen_legacy:
                seen_legacy.add(cid)
                legacy.append(meta)
        if legacy:
            shown = "、".join(
                f"「{m['name']}」(卡包 {m.get('card_set_id')})" for m in legacy[:6]
            )
            more = f" 等共 {len(legacy)} 种退环境卡" if len(legacy) > 6 else ""
            raise HTTPException(
                status_code=400,
                detail=f"指定赛制不能使用已退环境卡牌：{shown}{more}。请移除这些卡牌，或改用无限赛制保存",
            )

    # 按费用与 ID 规范排序保存
    card_ids.sort(key=lambda cid: (CARD_CATALOG[cid]["cost"], cid))
    decks = _load_custom_decks()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    req_id = (req.id or "").strip()
    if req_id and not req_id.startswith("custom_"):
        req_id = ""
    deck_id = req_id or f"custom_{uuid.uuid4().hex[:8]}"
    new_entry = {
        "id": deck_id,
        "name": name,
        "archetype": (req.archetype or "").strip() or "自组卡组",
        "class_id": cls_id,
        "class_name": CLASS_CN[cls_id],
        "source": "custom",
        "ladder_eligible": False,
        "is_custom": True,
        "format": fmt,
        "updated_at": now_str,
        "card_ids": card_ids,
    }
    replaced = False
    for i, d in enumerate(decks):
        if d["id"] == deck_id:
            decks[i] = new_entry
            replaced = True
            break
    if not replaced:
        decks.insert(0, new_entry)
    _save_custom_decks(decks)
    return {"deck": _deck_summary(new_entry), "card_ids": card_ids, "decks": [_deck_summary(d) for d in decks]}


@app.delete("/api/custom_decks/{deck_id}")
def api_delete_custom_deck(deck_id: str):
    decks = _load_custom_decks()
    kept = [d for d in decks if d["id"] != deck_id]
    if len(kept) == len(decks):
        raise HTTPException(status_code=404, detail="未找到该本地自组卡组")
    _save_custom_decks(kept)
    return {"deleted": deck_id, "decks": [_deck_summary(d) for d in kept]}


@app.get("/api/ladder")
def get_ladder():
    if not os.path.exists(LADDER_PATH):
        return {"available": False, "decks_ranked": [], "archetypes": [], "top8_pimc": []}
    with open(LADDER_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Attach 40-card breakdown per ranked deck for UI inspection
    for item in data.get("decks_ranked", []):
        d = DECKS_BY_ID.get(item["id"])
        if d:
            counts: Dict[int, int] = {}
            for cid in d["card_ids"]:
                counts[int(cid)] = counts.get(int(cid), 0) + 1
            cards_info = []
            for cid, cnt in counts.items():
                meta = CARD_CATALOG.get(cid, {})
                cards_info.append({
                    "card_id": cid,
                    "name": meta.get("name", f"#{cid}"),
                    "count": cnt,
                    "cost": meta.get("cost", 0),
                    "card_type": meta.get("card_type", ""),
                    "effect_zh": meta.get("effect_zh", ""),
                })
            cards_info.sort(key=lambda c: (c["cost"], c["card_id"]))
            item["cards"] = cards_info
    data["available"] = True
    return data


def _svg_fallback(cid: int) -> str:
    c = CARD_CATALOG.get(cid, {})
    name = (c.get("name") or f"#{cid}")[:10]
    ctype = c.get("card_type") or ""
    cost = c.get("cost", "?")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="240" height="310" viewBox="0 0 240 310">'
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#2a2238"/>'
        f'<stop offset="100%" stop-color="#14111c"/></linearGradient></defs>'
        f'<rect width="240" height="310" rx="14" fill="url(#g)" stroke="#c8a258" stroke-width="3"/>'
        f'<circle cx="34" cy="34" r="22" fill="#1b4e3c" stroke="#d8b96a" stroke-width="2"/>'
        f'<text x="34" y="42" text-anchor="middle" fill="#fff" font-size="22" font-weight="bold">{cost}</text>'
        f'<text x="120" y="150" text-anchor="middle" fill="#f3dfb0" font-size="20" font-weight="bold">{name}</text>'
        f'<text x="120" y="185" text-anchor="middle" fill="#9ea6c2" font-size="14">{ctype} #{cid}</text>'
        f'</svg>'
    )


@app.get("/api/card_image/{cid}")
def get_card_image(cid: int):
    path = IMAGE_INDEX.get(int(cid))
    if path and os.path.exists(path):
        return FileResponse(path, media_type="image/png")
    return Response(content=_svg_fallback(int(cid)), media_type="image/svg+xml")


@app.get("/api/card_info/{cid}")
def get_card_info(cid: int):
    c = CARD_CATALOG.get(int(cid))
    if not c:
        raise HTTPException(status_code=404, detail="Card not found")
    return c


@app.post("/api/game/new")
def api_new_game(req: NewGameReq):
    da = _find_deck(req.deck_a) or DECKS_LIST[0]
    db = _find_deck(req.deck_b) or DECKS_LIST[1]
    seed = req.seed if req.seed is not None else random.randint(1, 2_000_000_000)
    if req.first_mode == "p0":
        first_seat = 0
    elif req.first_mode == "p1":
        first_seat = 1
    else:
        first_seat = random.Random(seed).randint(0, 1)

    sid = str(uuid.uuid4())
    sess = GameSession(
        session_id=sid,
        mode=req.mode,
        deck_a=da,
        deck_b=db,
        human_seat=0,
        opp_type=req.opp_type,
        ai_a_type=req.ai_a_type,
        ai_b_type=req.ai_b_type,
        mulligan_mode=req.mulligan,
        seed=seed,
        first_seat=first_seat,
    )
    if len(SESSIONS) >= 16:
        oldest_key = next(iter(SESSIONS))
        SESSIONS.pop(oldest_key, None)
    SESSIONS[sid] = sess
    frames = sess.run_auto_mulligan_if_needed()
    init_pct = _eval_win_pct(sess.game, sess.human_seat if sess.mode == "human" else 0)
    if init_pct is not None:
        sess.win_history.append({"step": 0, "turn": int(sess.game.turn), "actor": 0, "desc": "开局", "win_pct": init_pct})
        if sess.mode == "human" and not (sess.game.terminated or sess.game.truncated):
            sess.turn_start_pct = init_pct
    return sess.current_payload(frames=frames)


@app.post("/api/game/action")
def api_action(req: ActionReq):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    if sess.game.terminated or sess.game.truncated:
        raise HTTPException(status_code=400, detail="Game already finished")
    legal = sess.game.legal_actions()
    if req.action_id not in legal:
        raise HTTPException(status_code=400, detail=f"Illegal action {req.action_id}")
    is_human_move = sess.mode == "human" and int(sess.game.decision_player) == sess.human_seat
    viewer = sess.viewer_seat()
    # 记录动作前阶段：换牌阶段的胜率回落属于换牌方差，不计入伏笔（先手/后手均屏蔽）
    pre_phase = json.loads(sess.game.ui_state(viewer)).get("phase")
    pre_turn = int(sess.game.turn)
    if is_human_move:
        sess.push_undo()

    fr0 = sess._step_one(req.action_id)
    frames = [fr0]
    st_after = fr0.get("state_after") or {}
    if is_human_move:
        post_pct = _eval_win_pct(sess.game, sess.human_seat)
        if post_pct is not None:
            sess.win_history.append({
                "step": len(sess.win_history),
                "turn": int(st_after.get("turn", fr0["state_after"]["turn"])),
                "actor": sess.human_seat,
                "desc": fr0["action_desc_zh"],
                "win_pct": post_pct,
            })
        # 整回合伏笔判定：不再对回合内每个子动作逐个判定（斩杀起手步 / 绝杀步会被误扣），
        # 改为在我方结束回合交出行动权时（且非己方获胜终局）对比「本回合初 vs 本回合末」胜率。
        terminated = bool(st_after.get("terminated") or st_after.get("truncated"))
        handed_over = terminated or int(st_after.get("decision_player", sess.human_seat)) != sess.human_seat
        self_win = terminated and st_after.get("winner") == sess.human_seat
        if handed_over and not self_win and pre_phase != "mulligan":
            turn_start = sess.turn_start_pct
            if turn_start is not None and post_pct is not None:
                drop = round(turn_start - post_pct, 1)
                if drop >= 12.0:
                    sess.blunders.append({
                        "turn": pre_turn,
                        "action_desc": f"第 {pre_turn} 回合整体",
                        "before_pct": turn_start,
                        "after_pct": post_pct,
                        "drop": drop,
                    })

    ai_frames = sess.advance_ai()
    frames.extend(ai_frames)
    if ai_frames:
        ai_after_pct = _eval_win_pct(sess.game, sess.human_seat if sess.mode == "human" else 0)
        if ai_after_pct is not None:
            sess.win_history.append({
                "step": len(sess.win_history),
                "turn": int(sess.game.turn),
                "actor": 1 - (sess.human_seat if sess.mode == "human" else 0),
                "desc": "对手回合后",
                "win_pct": ai_after_pct,
            })
            # 行动权回到我方：记录新回合开局胜率，供整回合伏笔对比
            if sess.mode == "human" and not (sess.game.terminated or sess.game.truncated):
                sess.turn_start_pct = ai_after_pct
    return sess.current_payload(frames=frames)


@app.post("/api/game/undo")
def api_undo(req: CoachReq):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    n = max(1, min(20, int(getattr(req, "steps", 1) or 1)))
    ok = 0
    for _ in range(n):
        if not sess.undo_last():
            break
        ok += 1
    if not ok:
        raise HTTPException(status_code=400, detail="没有可悔棋的操作")
    return sess.current_payload(frames=[])


class PolicyReq(BaseModel):
    session_id: str
    top_k: int = 8
    temp: float = 1.6  # 仅用于可视化：对策略 logits 做温度平滑，更易读出备选倾向


@app.post("/api/game/policy")
def api_policy(req: PolicyReq):
    """单次前向的神经策略先验分布（用于右侧情报栏的候选决策条形图）。

    - 人机模式：展示我方（当前决策方）的候选分布，作为「教练参考」，不泄露对手隐藏信息；
    - 观战模式：展示当前行动 AI 的真实策略分布。
    """
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    if sess.game.terminated or sess.game.truncated:
        return {"items": [], "source": None, "reason": "ended"}
    seat = int(sess.game.decision_player)
    legal = [int(a) for a in sess.game.legal_actions()]
    if len(legal) <= 1:
        return {"items": [], "source": None, "reason": "forced", "seat": seat}
    model_path = _active_ppo_path()
    if not model_path:
        return {"items": [], "source": None, "reason": "no_model", "seat": seat}
    try:
        import numpy as np
        import torch

        nb = _get_neural_bundle(model_path)
        obs_np = np.frombuffer(sess.game.observation_v3(seat), dtype=np.uint8).copy()
        obs_t = torch.from_numpy(obs_np).unsqueeze(0).to(nb["dev"])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=nb["bf16"]):
            logits, v_pub, _ = nb["net"].forward_actor(obs_t)
        scores = logits[0].detach().float().cpu().tolist()
        vals = np.array([scores[a] for a in legal], dtype=np.float64)
        vals = (vals - vals.max()) / max(0.2, min(6.0, float(req.temp or 1.0)))
        probs = np.exp(vals)
        probs = probs / max(1e-9, probs.sum())
        order = np.argsort(-probs)[: max(1, min(12, int(req.top_k)))]
        viewer = sess.viewer_seat()
        st = json.loads(sess.game.ui_state(viewer))
        items = []
        for rank, oi in enumerate(order):
            aid = legal[int(oi)]
            rich = describe_action_rich(sess.game, aid, st, seat, viewer)
            items.append({
                "action_id": aid,
                "desc_zh": rich["desc_zh"],
                "type": rich["type"],
                "prob": round(float(probs[int(oi)]) * 100.0, 1),
                "is_best": rank == 0,
            })
        value = float(v_pub.float().item())
        return {
            "items": items,
            "seat": seat,
            "source": os.path.basename(model_path),
            "value_pct": round(max(0.0, min(100.0, 50.0 + 50.0 * value)), 1),
            "perspective": "self" if (sess.mode == "watch" or seat == sess.human_seat) else "opp",
            "temp": float(req.temp or 1.0),
        }
    except Exception as exc:  # noqa: BLE001
        return {"items": [], "source": None, "reason": f"error: {exc}"}


@app.post("/api/game/step_watch")
def api_step_watch(req: WatchStepReq):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    frames = sess.advance_watch(req.steps)
    return sess.current_payload(frames=frames)


@app.post("/api/game/coach")
def api_coach(req: CoachReq):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    if sess.game.terminated or sess.game.truncated:
        return {"suggestions": [], "all_lethal": False, "lethal_worlds": 0, "worlds": 0, "micros": 0}
    viewer = sess.viewer_seat()
    actor = int(sess.game.decision_player)
    if sess.mode == "human" and actor != sess.human_seat:
        raise HTTPException(status_code=400, detail="Not human turn")
    t0 = time.perf_counter()
    if sess.coach_teacher is None:
        sess.coach_teacher = (
            make_teacher("v8_long_6h_pimc", sess.seed + 999)
            or make_teacher("v7_master_pimc", sess.seed + 999)
            or make_teacher("v6_2_master_pimc", sess.seed + 999)
            or make_teacher("pimc_std", sess.seed + 999)
        )
    ana = sess.coach_teacher.analyze(sess.game)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    st = json.loads(sess.game.ui_state(viewer))
    q_pairs = sorted(ana.get("q", []), key=lambda x: x[1], reverse=True)
    suggestions = []
    for aid, qval in q_pairs[:3]:
        rich = describe_action_rich(sess.game, int(aid), st, actor, viewer)
        win_pct = round(max(0.0, min(100.0, 50.0 + 50.0 * float(qval))), 1)
        suggestions.append({
            "action_id": int(aid),
            "desc_zh": rich["desc_zh"],
            "q": round(float(qval), 4),
            "win_pct": win_pct,
            "is_best": int(aid) == int(ana.get("action", -1)),
        })
    line_desc_zh: List[str] = []
    g_sim = sess.game.clone_game()
    line_all_own = True
    for a in ana.get("line", [])[:12]:
        ia = int(a)
        if g_sim.terminated or g_sim.truncated or ia not in g_sim.legal_actions():
            break
        if int(g_sim.decision_player) != actor:
            line_all_own = False
        st_sim = json.loads(g_sim.ui_state(viewer))
        line_desc_zh.append(describe_action_rich(g_sim, ia, st_sim, int(g_sim.decision_player), viewer)["desc_zh"])
        g_sim.step(ia)
    # 引擎 find_lethal（lethal_budget=3000）是纯 DFS，手牌多时可能先耗尽预算而漏斩；
    # 若神经引导束搜索给出的 line 能在「己方回合内」直接走到终局取胜，则该线不依赖
    # 对手任何隐藏信息（所有定化世界一致成立），据此补正 all_lethal / lethal_worlds。
    verified_lethal = bool(
        line_all_own and line_desc_zh and g_sim.terminated
        and g_sim.winner is not None and int(g_sim.winner) == actor
    )
    worlds = int(ana.get("worlds", 0))
    lethal_worlds = int(ana.get("lethal_worlds", 0))
    all_lethal = bool(ana.get("all_lethal", False)) or verified_lethal
    if verified_lethal:
        lethal_worlds = max(lethal_worlds, worlds)
    return {
        "best_action": int(ana.get("action", -1)),
        "suggestions": suggestions,
        "all_lethal": all_lethal,
        "verified_lethal": verified_lethal,
        "lethal_worlds": lethal_worlds,
        "worlds": worlds,
        "micros": int(ana.get("micros", 0)),
        "elapsed_ms": elapsed_ms,
        "line_zh": line_desc_zh,
        "line_desc_zh": line_desc_zh,
    }


@app.get("/api/game/state")
def api_get_state(session_id: str = Query(...)):
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return sess.current_payload()


@app.get("/api/game/replay")
def api_get_replay(session_id: str = Query(...)):
    """整局只读逐帧回看（独立于悔棋栈，不消耗/不回滚）。"""
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "frames": sess.replay_frames, "count": len(sess.replay_frames)}


@app.post("/api/game/save_log")
def api_save_log(req: CoachReq):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    path = sess._save_replay_log()
    return {"saved_log": path}


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    port = int(os.environ.get("SVWB_PORT", "8001"))
    print(f"Starting SVWB v6 Server at http://127.0.0.1:{port} | cards={len(CARD_CATALOG)} | images={len(IMAGE_INDEX)}")
    uvicorn.run(app, host="127.0.0.1", port=port)
