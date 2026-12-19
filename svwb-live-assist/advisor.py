# -*- coding: utf-8 -*-
"""只读桥接 svwb-v6 的搜索/网络模块，把实时识别的结构化盘面转为 LiveSpec 并给出中文打牌建议。

红线：
- 只把仓库根目录下的 svwb-v6 加入 sys.path 并只读导入模块/读取权重；
- 绝不 import svwb-v6/server.py（避免实例化原前端全局 FastAPI）；
- 设置 sys.dont_write_bytecode = True，避免在 svwb-v6 里生成 __pycache__；
- 绝不写入 svwb-v6 下的任何文件。
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

sys.dont_write_bytecode = True

ROOT_DIR = os.path.abspath(os.environ.get("SVWB_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
V6_DIR = os.path.join(ROOT_DIR, "svwb-v6")
BUNDLE_PATH = os.path.join(ROOT_DIR, "社区项目", "swb-core-main", "data", "bundle.json")
OFFICIAL_CARDS_ZH_PATH = os.path.join(V6_DIR, "data", "official_cards_chs.json")
DECKS_V6_PATH = os.path.join(V6_DIR, "decks_v6.json")
CUSTOM_DECKS_PATH = os.path.join(V6_DIR, "data", "custom_decks.json")
SPEC_POOL_PATH = os.path.join(V6_DIR, "data", "arena_spec_pool.json")
ASSETS_DIR = os.path.join(ROOT_DIR, "模拟前端素材")
LIVE_DIR = os.path.dirname(os.path.abspath(__file__))
CAPTURED_DECKS_PATH = os.path.join(LIVE_DIR, "data", "captured_decks.json")

if V6_DIR not in sys.path:
    # 追加到末尾，绝不抢占本目录模块（避免 svwb-v6/server.py 等同名模块遮蔽本服务）
    sys.path.append(V6_DIR)

import numpy as np
import torch
import swb_core
from net_v7 import load_net_any
from net_v6 import ACTION_SIZE, OBS_V3_SIZE
from belief_v6 import attach_arch_belief, infer_opponent_archetypes
from burst_cards import apply_burst

CLASS_CN = {0: "中立", 1: "精灵", 2: "皇家护卫", 3: "巫师", 4: "龙族", 5: "梦魇", 6: "主教", 7: "超越者"}
CLASS_SHORT = {0: "中立", 1: "妖", 2: "皇", 3: "法", 4: "龙", 5: "梦", 6: "教", 7: "鱼"}
VALID_CLASS_IDS = (1, 2, 3, 4, 5, 6, 7)

MODEL_SPECS: Dict[str, dict] = {
    "v8_lapin_s2": {
        "id": "v8_lapin_s2",
        "label": "v8_lapin_s2 · 兔子教专精二期（默认）",
        "short": "v8_lapin_s2 兔子专精",
        "file": "v8_lapin_s2.pt",
        "path": os.path.join(V6_DIR, "models", "v8_lapin_s2.pt"),
        "description": "兔子教专精二期权重，PIMC 强搜 worlds=4 / 贝叶斯读牌",
    },
    "v8_long_6h": {
        "id": "v8_long_6h",
        "label": "v8_long_6h · 260M 长程通才",
        "short": "v8_long_6h 长程通才",
        "file": "v8_long_6h.pt",
        "path": os.path.join(V6_DIR, "models", "v8_long_6h.pt"),
        "description": "全职业长程续训主力权重，PIMC 强搜 worlds=4 / 贝叶斯读牌",
    },
}
DEFAULT_MODEL_ID = "v8_lapin_s2"

# 三档搜索配置：标准（秒出） / 深度（推荐） / 极限（10000 节点 + 50k 斩杀预算）
SEARCH_PROFILES: Dict[str, dict] = {
    "standard": {
        "id": "standard",
        "label": "标准 · 秒出",
        "description": "worlds=4 / beam=16 / 600 节点 / 3k 斩杀预算，快速给出主推荐与候补",
        "worlds": 4, "beam": 16, "per_root": 1, "max_depth": 16, "node_cap": 600,
        "reply": True, "reply_beam": 3, "reply_depth": 10, "reply_node_cap": 200,
        "reply_firsts": 5, "reply_per_first": 1, "reply_cap": 5,
        "lethal_budget": 3000, "reply_lethal_budget": 300,
        "step_prior_k": 6, "reply_prior_k": 6, "prior_beam": 6,
        "threads": 4, "risk_lambda": 0.0,
    },
    "deep": {
        "id": "deep",
        "label": "深度 · 推荐",
        "description": "worlds=8 / beam=28 / 3000 节点 / 20k 斩杀预算，风险厌恶 0.15",
        "worlds": 8, "beam": 28, "per_root": 2, "max_depth": 24, "node_cap": 3000,
        "reply": True, "reply_beam": 5, "reply_depth": 14, "reply_node_cap": 450,
        "reply_firsts": 8, "reply_per_first": 2, "reply_cap": 8,
        "lethal_budget": 20000, "reply_lethal_budget": 1000,
        "step_prior_k": 8, "reply_prior_k": 6, "prior_beam": 10,
        "threads": 8, "risk_lambda": 0.15,
    },
    "ultra": {
        "id": "ultra",
        "label": "极限 · 10000节点",
        "description": "worlds=12 / beam=48 / 10000 节点 / 50k 斩杀预算，风险厌恶 0.20",
        "worlds": 12, "beam": 48, "per_root": 2, "max_depth": 28, "node_cap": 10000,
        "reply": True, "reply_beam": 6, "reply_depth": 16, "reply_node_cap": 800,
        "reply_firsts": 10, "reply_per_first": 2, "reply_cap": 12,
        "lethal_budget": 50000, "reply_lethal_budget": 2000,
        "step_prior_k": 10, "reply_prior_k": 6, "prior_beam": 14,
        "threads": 8, "risk_lambda": 0.20,
    },
}
DEFAULT_SEARCH_DEPTH = "standard"

# 只读加载 bundle 一次（swb_core 要求先 load_bundle）
BUNDLE_INFO = swb_core.load_bundle(BUNDLE_PATH)

_ANALYZE_LOCK = threading.RLock()
_CACHE_LOCK = threading.Lock()
_NEURAL_CACHE: Dict[str, dict] = {}


class AdvisorError(Exception):
    """面向用户的中文可读错误（由服务层转成 400 / JSON detail）。"""


# ---------------------------------------------------------------------------
# 卡表 / 卡组元数据（只读）
# ---------------------------------------------------------------------------
def _scan_images(assets_dir: str) -> Dict[int, str]:
    idx: Dict[int, str] = {}
    for sub in ("cards", "tokens"):
        d = os.path.join(assets_dir, sub)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                continue
            m = re.search(r"_(\d{6,9})\.[a-zA-Z0-9]+$", fn)
            if m:
                idx.setdefault(int(m.group(1)), os.path.join(d, fn))
    return idx


def _walk_ops(ops: Iterable[dict], out: Set[str]) -> None:
    for o in ops or []:
        k = o.get("kind")
        if k:
            out.add(str(k))
        for key in (
            "earth_rite_operations", "necromancy_operations", "faith_operations", "then_operations",
            "else_operations", "optional_operations", "repeat_operations", "granted_operations",
        ):
            _walk_ops(o.get(key) or [], out)
        for sub in o.get("random_distribution_operations") or []:
            _walk_ops(sub or [], out)
        for key in ("choose_one_options", "random_choice_options"):
            for opt in o.get(key) or []:
                _walk_ops(opt.get("operations") or [], out)


def _load_metadata() -> dict:
    with open(BUNDLE_PATH, "r", encoding="utf-8") as f:
        bundle = json.load(f)
    official: Dict = {}
    if os.path.exists(OFFICIAL_CARDS_ZH_PATH):
        try:
            raw = json.load(open(OFFICIAL_CARDS_ZH_PATH, "r", encoding="utf-8"))
            official = raw.get("cards", raw) if isinstance(raw, dict) else {}
        except Exception:
            official = {}
    image_index = _scan_images(ASSETS_DIR)
    play_modes: Dict[int, List[dict]] = {}
    for item in bundle.get("play_modes", []):
        try:
            play_modes[int(item[0])] = list(item[1] or [])
        except Exception:
            continue
    countdowns: Dict[int, int] = {}
    for item in bundle.get("countdowns", []):
        try:
            countdowns[int(item[0])] = int(item[1])
        except Exception:
            continue

    # 与 svwb-v6/server.py 同口径动态计算指定 / 无限卡包
    expansion_set_ids = sorted({
        int(c.get("card_set_id", 0))
        for c in bundle["cards"]
        if int(c.get("card_set_id", 0)) not in (10000, 90000) and c.get("is_collectible", True)
    })
    rotation_set_ids = {10000} | set(expansion_set_ids[-6:])
    unlimited_set_ids = {10000} | set(expansion_set_ids)

    cards: Dict[int, dict] = {}
    for c in bundle["cards"]:
        cid = int(c["card_id"])
        off = official.get(str(cid), {}) if isinstance(official, dict) else {}
        set_id = int(c.get("card_set_id", 0))
        is_token = set_id == 90000 or not c.get("is_collectible", True)
        effect_zh = str(off.get("effect_zh") or "").strip() if isinstance(off, dict) else ""
        if not effect_zh:
            kw = c.get("keywords") or []
            effect_zh = ("关键词：" + "、".join(kw)) if kw else ""
        name = str(off.get("name") or c.get("name") or f"#{cid}") if isinstance(off, dict) else str(c.get("name") or f"#{cid}")
        card_type = str(c.get("card_type") or "")
        cards[cid] = {
            "card_id": cid,
            "name": name,
            "class_id": int(c.get("class_id", 0)),
            "class_name": CLASS_CN.get(int(c.get("class_id", 0)), str(c.get("class_name") or "中立")),
            "cost": int(c.get("cost", 0)),
            "card_type": card_type,
            "attack": c.get("attack"),
            "health": c.get("life"),
            "keywords": list(c.get("keywords") or []),
            "tribe_name": str(c.get("tribe_name") or ""),
            "effect_zh": effect_zh,
            "card_set_id": set_id,
            "in_rotation": set_id in rotation_set_ids,
            "is_token": bool(is_token),
            "has_image": cid in image_index,
            "image_path": image_index.get(cid),
            "image_url": f"/api/card_img/{cid}",
            "play_modes": play_modes.get(cid, []),
            "countdown": countdowns.get(cid),
        }
    # 纹章（附加效果）：只接受 bundle.emblem_defs 中存在的 emblem_id，避免 LiveSpec 反序列化报错
    crest_path = os.path.join(ROOT_DIR, "crest_effects.json")
    crest_by_src: Dict[int, dict] = {}
    if os.path.exists(crest_path):
        try:
            for item in json.load(open(crest_path, "r", encoding="utf-8")) or []:
                s = str(item.get("source_card_id") or "")
                if s.isdigit():
                    crest_by_src[int(s)] = item
        except Exception:
            crest_by_src = {}
    emblems: Dict[str, dict] = {}
    for pair in bundle.get("emblem_defs", []) or []:
        try:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                eid, definition = str(pair[0]), pair[1] or {}
            elif isinstance(pair, dict):
                definition = pair
                eid = str(pair.get("emblem_id") or "")
            else:
                continue
        except Exception:
            continue
        if not eid:
            continue
        src = int(definition.get("source_card_id") or 0)
        crest = crest_by_src.get(src, {})
        src_meta = cards.get(src)
        cname = (src_meta or {}).get("name") if src_meta else None
        raw_name = str(crest.get("crest_name") or definition.get("name") or "").strip()
        label = f"{cname} 纹章" if cname else (f"纹章 · {raw_name or eid}")
        emblems[eid] = {
            "id": eid,
            "label": label,
            "raw_name": raw_name,
            "source_card_id": src,
            "text_zh": str(crest.get("text_zh") or definition.get("text_zh") or ""),
            "countdown": definition.get("countdown"),
            "has_zh": bool(crest.get("text_zh")) or bool(cname),
        }
    # 直接直伤 / 打脸规则（用于对手已公开高危牌提醒）
    face_ops = {"damage_leader", "distribute_damage", "random_distribute"}
    direct_face: Set[int] = set()
    for r in bundle.get("rules", []):
        kinds: Set[str] = set()
        _walk_ops(r.get("operations") or [], kinds)
        if kinds & face_ops:
            try:
                direct_face.add(int(r["card_id"]))
            except Exception:
                continue
    return {
        "cards": cards,
        "image_index": image_index,
        "rotation_set_ids": sorted(rotation_set_ids),
        "unlimited_set_ids": sorted(unlimited_set_ids),
        "direct_face_ids": direct_face,
        "bundle_card_count": len(bundle["cards"]),
        "emblems": emblems,
        "crest_count": len(crest_by_src),
    }


_META = _load_metadata()
CARD_META: Dict[int, dict] = _META["cards"]
IMAGE_INDEX: Dict[int, str] = _META["image_index"]
ROTATION_SET_IDS: Set[int] = set(_META["rotation_set_ids"])
UNLIMITED_SET_IDS: Set[int] = set(_META["unlimited_set_ids"])
DIRECT_FACE_IDS: Set[int] = _META["direct_face_ids"]
EMBLEMS: Dict[str, dict] = _META.get("emblems", {})
COLLECTIBLE_IDS: Set[int] = {cid for cid, c in CARD_META.items() if not c["is_token"]}


def card_name(cid: Any) -> str:
    try:
        return CARD_META[int(cid)]["name"]
    except Exception:
        return f"卡牌#{cid}"


def _valid_cid(v: Any) -> Optional[int]:
    try:
        cid = int(v)
    except Exception:
        return None
    return cid if cid in CARD_META else None


def _valid_collectible(v: Any) -> Optional[int]:
    cid = _valid_cid(v)
    return cid if cid in COLLECTIBLE_IDS else None


def load_decks() -> List[dict]:
    """只读合并自组卡组、v8 训练卡池（arena_spec_pool.json）与 decks_v6.json。

    顺序：本地自组 -> v8_spec_hero（置顶于内置卡组最前）-> v8_spec_opp -> 社区/内置；
    按 id 去重，同 id 保留 decks_v6 原中文名/形态（如 community_50）。
    """
    out: List[dict] = []
    seen: Set[str] = set()
    v6_by_id: Dict[str, dict] = {}
    if os.path.exists(DECKS_V6_PATH):
        try:
            raw_v6 = json.load(open(DECKS_V6_PATH, "r", encoding="utf-8"))
            for d in raw_v6.get("decks", []) if isinstance(raw_v6, dict) else []:
                if isinstance(d, dict) and d.get("id"):
                    v6_by_id[str(d["id"])] = d
        except Exception:
            v6_by_id = {}

    def _norm(d: dict, source: str, is_custom: bool,
              fallback: Optional[dict] = None) -> Optional[dict]:
        if not isinstance(d, dict):
            return None
        ids: List[int] = []
        for x in d.get("card_ids") or []:
            v = _valid_collectible(x)
            if v is not None:
                ids.append(v)
        if len(ids) < 1:
            return None
        did = str(d.get("id") or "")
        if not did or did in seen:
            return None
        seen.add(did)
        cls_id = int(d.get("class_id", 0))
        is_rotation = bool(ids) and all(CARD_META[c]["in_rotation"] for c in ids)
        fmt = "rotation" if is_rotation else "unlimited"
        if is_custom and d.get("format") in ("rotation", "unlimited"):
            fmt = str(d["format"])
        # 同 id 与 decks_v6 重合时保留原中文名与形态标签
        fb = fallback if isinstance(fallback, dict) else {}
        name = str(fb.get("name") or d.get("name") or did)
        archetype = str(fb.get("archetype") or d.get("archetype") or ("自组卡组" if is_custom else "卡组"))
        if not is_custom and source == "community":
            source_out = str(d.get("source") or "community")
        else:
            source_out = source if source in ("captured", "v8_spec_hero", "v8_spec_opp") else ("custom" if is_custom else str(d.get("source") or "community"))
        return {
            "id": did,
            "name": name,
            "archetype": archetype,
            "class_id": cls_id,
            "class_name": CLASS_CN.get(cls_id, str(d.get("class_name") or "未知")),
            "source": source_out,
            "ladder_eligible": bool(d.get("ladder_eligible", False)),
            "is_custom": bool(is_custom or d.get("is_custom")),
            "updated_at": str(d.get("updated_at") or ""),
            "card_count": len(ids),
            "card_ids": ids,
            "is_rotation": is_rotation,
            "format": fmt,
        }

    # 0) 本地采集卡组（置顶）
    for d in load_captured_decks():
        item = _norm(d, "captured", True)
        if item:
            out.append(item)

    # 1) 本地自组卡组
    if os.path.exists(CUSTOM_DECKS_PATH):
        try:
            raw = json.load(open(CUSTOM_DECKS_PATH, "r", encoding="utf-8"))
            for d in raw.get("decks", []) if isinstance(raw, dict) else []:
                item = _norm(d, "custom", True)
                if item:
                    out.append(item)
        except Exception:
            pass

    # 2) v8 训练卡池（只读）：hero 置顶 + opp 对手卡组
    #    - 过滤掉与 hero_decks 40 张卡表完全相同的 opp_decks（tuple(sorted(card_ids)) 相同）
    #    - opp_decks 按 rating 降序排列
    if os.path.exists(SPEC_POOL_PATH):
        try:
            raw_sp = json.load(open(SPEC_POOL_PATH, "r", encoding="utf-8"))
            hero_decks = [d for d in (raw_sp.get("hero_decks") or []) if isinstance(d, dict)]
            opp_decks = [d for d in (raw_sp.get("opp_decks") or []) if isinstance(d, dict)]
            hero_keys: Set[Tuple[int, ...]] = set()
            for d in hero_decks:
                ids_h = tuple(sorted(int(x) for x in (d.get("card_ids") or []) if str(x).lstrip("-").isdigit()))
                if ids_h:
                    hero_keys.add(ids_h)
            for d in hero_decks:
                item = _norm(d, "v8_spec_hero", False, fallback=v6_by_id.get(str(d.get("id") or "")))
                if item:
                    out.append(item)
            opp_sorted = sorted(opp_decks, key=lambda d: (-float(d.get("rating") or 0.0), str(d.get("id") or "")))
            for d in opp_sorted:
                ids_o = tuple(sorted(int(x) for x in (d.get("card_ids") or []) if str(x).lstrip("-").isdigit()))
                if ids_o and ids_o in hero_keys:
                    continue
                did = str(d.get("id") or "")
                item = _norm(d, "v8_spec_opp", False, fallback=v6_by_id.get(did))
                if item:
                    out.append(item)
        except Exception:
            pass

    # 3) 社区 / 内置卡组（decks_v6.json）
    for did, d in v6_by_id.items():
        item = _norm(d, "community", False)
        if item:
            out.append(item)
    return out


def _validate_deck_payload(class_id: int, card_ids: Sequence[Any]) -> List[int]:
    if int(class_id) not in VALID_CLASS_IDS:
        raise AdvisorError(f"无效职业：{class_id}（需为 1~7）")
    cls_id = int(class_id)
    ids: List[int] = []
    for raw_c in card_ids or []:
        cid = _valid_collectible(raw_c)
        if cid is None:
            raise AdvisorError(f"卡组包含无效或不可收集卡牌（衍生物）：{raw_c}")
        c_cls = int(CARD_META[cid]["class_id"])
        if c_cls not in (0, cls_id):
            raise AdvisorError(f"卡牌「{CARD_META[cid]['name']}」属于{CLASS_CN.get(c_cls, '其他职业')}，不能放入{CLASS_CN[cls_id]}卡组")
        ids.append(cid)
    if len(ids) != 40:
        raise AdvisorError(f"卡组必须为 40 张（当前 {len(ids)} 张）")
    from collections import Counter
    for cid, cnt in Counter(ids).items():
        if cnt > 3:
            raise AdvisorError(f"同名卡牌「{CARD_META[cid]['name']}」最多 3 张（当前 {cnt} 张）")
    return ids


def _guess_archetype(class_id: int, card_ids: Sequence[int]) -> str:
    from collections import Counter
    cur_cnt = Counter(int(x) for x in card_ids)
    best_arch = "采集卡组"
    best_overlap = 23  # 至少 24/40 张重合才归为已知形态
    # 跳过磁盘读取 captured_decks 以免递归；直接读已有参考池
    for d in load_decks():
        if d.get("source") == "captured" or int(d.get("class_id", 0)) != int(class_id):
            continue
        arch = str(d.get("archetype") or "").strip()
        if not arch or arch in ("自组卡组", "采集卡组", "卡组"):
            continue
        ov = sum((cur_cnt & Counter(int(x) for x in d.get("card_ids") or [])).values())
        if ov > best_overlap:
            best_overlap = ov
            best_arch = arch
    return best_arch


def load_captured_decks(path: str = CAPTURED_DECKS_PATH) -> List[dict]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        decks = raw.get("decks", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        return [d for d in decks if isinstance(d, dict) and d.get("id") and d.get("card_ids")]
    except Exception:
        return []


def _write_captured_decks(decks: List[dict], path: str = CAPTURED_DECKS_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"decks": decks}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def save_captured_deck(
    name: str,
    class_id: int,
    card_ids: Sequence[int],
    archetype: Optional[str] = None,
    deck_id: Optional[str] = None,
    path: str = CAPTURED_DECKS_PATH,
) -> dict:
    """校验并保存采集卡组到 data/captured_decks.json（原子写盘）。"""
    ids = _validate_deck_payload(class_id, card_ids)
    cls_id = int(class_id)
    clean_name = str(name or "").strip() or f"采集·{CLASS_CN[cls_id]} {time.strftime('%H:%M')}"
    is_rotation = all(CARD_META[c]["in_rotation"] for c in ids)
    fmt = "rotation" if is_rotation else "unlimited"
    arch = str(archetype or "").strip() or _guess_archetype(cls_id, ids)
    did = str(deck_id or "").strip() or f"captured_{int(time.time() * 1000)}"
    entry = {
        "id": did,
        "name": clean_name,
        "archetype": arch,
        "class_id": cls_id,
        "class_name": CLASS_CN[cls_id],
        "source": "captured",
        "is_custom": True,
        "ladder_eligible": True,
        "is_rotation": is_rotation,
        "format": fmt,
        "card_count": 40,
        "card_ids": ids,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with _CACHE_LOCK:
        cur = [d for d in load_captured_decks(path) if str(d.get("id")) != did]
        cur.insert(0, entry)
        _write_captured_decks(cur, path)
    return entry


def delete_captured_deck(deck_id: str, path: str = CAPTURED_DECKS_PATH) -> bool:
    did = str(deck_id or "").strip()
    if not did:
        return False
    with _CACHE_LOCK:
        cur = load_captured_decks(path)
        kept = [d for d in cur if str(d.get("id")) != did]
        if len(kept) == len(cur):
            return False
        _write_captured_decks(kept, path)
    return True


def get_deck_by_id(deck_id: str) -> Optional[dict]:
    for d in load_decks():
        if d["id"] == deck_id:
            return d
    return None


# ---------------------------------------------------------------------------
# 网络 / Teacher 懒加载
# ---------------------------------------------------------------------------
def _get_neural_bundle(model_id: str) -> dict:
    if model_id not in MODEL_SPECS:
        raise AdvisorError(f"未知模型：{model_id}（可选：{', '.join(MODEL_SPECS)})")
    spec = MODEL_SPECS[model_id]
    if not os.path.exists(spec["path"]):
        raise AdvisorError(f"模型文件不存在：{spec['path']}")
    with _CACHE_LOCK:
        if model_id in _NEURAL_CACHE:
            return _NEURAL_CACHE[model_id]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = load_net_any(spec["path"], dev)
        net.eval()
        if hasattr(net, "cache_card_emb_table"):
            try:
                net.cache_card_emb_table()
            except Exception:
                pass
        use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        # 4096 行缓冲区：极限档大 batch 也不会阻塞推理
        cap = 4096
        obs_buf = np.empty(cap * OBS_V3_SIZE, dtype=np.uint8)
        val_buf = np.empty(cap, dtype=np.float32)
        logits_buf = np.empty(cap * ACTION_SIZE, dtype=np.float32)

        def serve_fn(n: int):
            x = torch.from_numpy(obs_buf[: n * OBS_V3_SIZE].reshape(n, OBS_V3_SIZE)).to(dev)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, v_pub, _ = net.forward_actor(x)
            val_buf[:n] = (0.85 * v_pub.float()).clamp(-0.85, 0.85).cpu().numpy()
            logits_buf[: n * ACTION_SIZE] = logits.float().cpu().numpy().reshape(-1)

        srv = swb_core.NetServer(
            serve_fn, obs_buf, val_buf, logits_buf, min_rows=1, max_wait_us=1000, obs_size=OBS_V3_SIZE
        )
        bundle = {
            "model_id": model_id,
            "spec": spec,
            "net": net,
            "dev": dev,
            "bf16": use_bf16,
            "srv": srv,
            "obs_buf": obs_buf,
            "val_buf": val_buf,
            "logits_buf": logits_buf,
            "loaded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _NEURAL_CACHE[model_id] = bundle
        return bundle


def loaded_models() -> List[str]:
    return sorted(_NEURAL_CACHE.keys())


def _make_teacher(nb: dict, seed: int, light: bool = False, depth: str = DEFAULT_SEARCH_DEPTH):
    if light:
        t = swb_core.Teacher(
            worlds=2, beam=8, per_root=1, max_depth=10, node_cap=180,
            reply=False, reply_beam=2, reply_depth=6, reply_node_cap=60,
            reply_firsts=2, reply_per_first=1, reply_cap=2,
            lethal_budget=450, threads=2, seed=seed, reply_lethal_budget=0,
        )
        attach_arch_belief(t)
        t.set_heuristic(None, None, None, None, 1.2, 1.8)
        t.set_net(
            nb["srv"], alpha=0.90, prior_k=0, leaf_top=0, reply_leaf_top=0,
            win_value=1.0, step_prior_k=4, reply_prior_k=0, neural_beam=False, prior_beam=4,
        )
        apply_burst(t)
        return t
    if depth not in SEARCH_PROFILES:
        raise AdvisorError(f"未知搜索深度：{depth}（可选：{' / '.join(SEARCH_PROFILES)}）")
    prof = SEARCH_PROFILES[depth]
    t = swb_core.Teacher(
        worlds=int(prof["worlds"]),
        beam=int(prof["beam"]),
        per_root=int(prof["per_root"]),
        max_depth=int(prof["max_depth"]),
        node_cap=int(prof["node_cap"]),
        reply=bool(prof["reply"]),
        reply_beam=int(prof["reply_beam"]),
        reply_depth=int(prof["reply_depth"]),
        reply_node_cap=int(prof["reply_node_cap"]),
        reply_firsts=int(prof["reply_firsts"]),
        reply_per_first=int(prof["reply_per_first"]),
        reply_cap=int(prof["reply_cap"]),
        lethal_budget=int(prof["lethal_budget"]),
        threads=int(prof["threads"]),
        seed=seed,
        reply_lethal_budget=int(prof["reply_lethal_budget"]),
    )
    attach_arch_belief(t)
    t.set_heuristic(None, None, None, None, 1.2, 1.8)
    t.set_net(
        nb["srv"], alpha=0.95, prior_k=0, leaf_top=0, reply_leaf_top=0,
        win_value=1.0, step_prior_k=int(prof["step_prior_k"]),
        reply_prior_k=int(prof["reply_prior_k"]), neural_beam=False,
        prior_beam=int(prof["prior_beam"]),
    )
    risk_lambda = float(prof.get("risk_lambda", 0.0) or 0.0)
    if risk_lambda > 0 and hasattr(t, "set_risk_lambda"):
        try:
            t.set_risk_lambda(risk_lambda)
        except Exception:
            pass
    # 全部档位均开启自动斩杀剪枝
    apply_burst(t)
    return t


def search_profiles_info() -> List[dict]:
    order = ["standard", "deep", "ultra"]
    out = []
    for pid in order:
        p = SEARCH_PROFILES[pid]
        out.append({
            "id": pid,
            "label": p["label"],
            "description": p["description"],
            "worlds": p["worlds"],
            "node_cap": p["node_cap"],
            "lethal_budget": p["lethal_budget"],
            "risk_lambda": p["risk_lambda"],
        })
    return out


# ---------------------------------------------------------------------------
# 结构化盘面 -> LiveSpec
# ---------------------------------------------------------------------------
def _as_int(v: Any, default: int = 0, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    try:
        n = int(round(float(v)))
    except Exception:
        n = int(default)
    if lo is not None:
        n = max(lo, n)
    if hi is not None:
        n = min(hi, n)
    return n


def _as_bool(v: Any, default: bool = False) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on", "是")
    return default


def _normalize_board(items: Any) -> List[dict]:
    out: List[dict] = []
    if not isinstance(items, list):
        return out
    for it in items:
        if not isinstance(it, dict):
            continue
        cid = _valid_cid(it.get("card") if it.get("card") is not None else it.get("card_id"))
        if cid is None:
            continue
        meta = CARD_META[cid]
        kind = str(it.get("kind") or ("amulet" if meta["card_type"] == "护符" else "unit")).lower()
        if meta["card_type"] == "护符":
            kind = "amulet"
        if kind == "amulet":
            cd = it.get("countdown")
            if cd is None:
                cd = meta.get("countdown")
            out.append({
                "kind": "amulet",
                "card": cid,
                "countdown": max(0, _as_int(cd, 0)) if cd is not None else None,
                "activated": _as_bool(it.get("activated"), False),
            })
        else:
            atk = _as_int(it.get("atk") if it.get("atk") is not None else meta["attack"], 0, 0, 999)
            hp = _as_int(it.get("hp") if it.get("hp") is not None else (meta["health"] or 1), 1, 1, 999)
            mhp = _as_int(it.get("max_hp") if it.get("max_hp") is not None else hp, hp, hp, 999)
            kw = it.get("kw") or it.get("keywords") or []
            if not isinstance(kw, list):
                kw = []
            # 透传视觉识别的攻击态（vision_v2）：can_attack / leader_attack / attacks_remaining
            can_attack = it.get("can_attack")
            leader_attack = it.get("leader_attack")
            if can_attack is not None:
                can_attack = _as_bool(can_attack, False)
                leader_attack = _as_bool(leader_attack if leader_attack is not None else can_attack, can_attack)
            elif leader_attack is not None:
                leader_attack = _as_bool(leader_attack, False)
            attacks_remaining = it.get("attacks_remaining")
            if can_attack is False:
                attacks_remaining = 0
            elif attacks_remaining is not None:
                attacks_remaining = max(0, _as_int(attacks_remaining, 0, 0, 9))
            elif can_attack is True:
                attacks_remaining = 1
            out.append({
                "kind": "unit",
                "card": cid,
                "atk": atk,
                "hp": hp,
                "max_hp": mhp,
                "summoned_this_turn": _as_bool(it.get("summoned_this_turn"), False),
                "attacked": _as_bool(it.get("attacked"), False),
                "evolved": _as_bool(it.get("evolved"), False),
                "super_evolved": _as_bool(it.get("super_evolved"), False),
                "kw": [str(x) for x in kw],
                "can_attack": can_attack,
                "attacks_remaining": attacks_remaining,
                "ambush": None,
                "leader_attack": leader_attack,
            })
    # 场面槽位顺序由调用方传入；过滤掉超长异常
    return out[:7]


def _normalize_emblems(items: Any) -> List[dict]:
    """把 {"id"/"emblem_id", countdown?} 或 id 字符串列表转为 LiveEmblem 结构（仅保留合法纹章）。"""
    out: List[dict] = []
    if not isinstance(items, list):
        return out
    seen: Set[str] = set()
    for it in items:
        eid = None
        cd = None
        if isinstance(it, str):
            eid = it.strip()
        elif isinstance(it, dict):
            eid = str(it.get("id") or it.get("emblem_id") or "").strip()
            cd = it.get("countdown")
        if not eid or eid not in EMBLEMS or eid in seen:
            continue
        seen.add(eid)
        meta = EMBLEMS[eid]
        if cd is None:
            cd = meta.get("countdown")
        out.append({
            "id": eid,
            "countdown": _as_int(cd, 0, 0, 99) if cd is not None else None,
            "activation_counts": [],
            "once_per_turn_used": [],
        })
        if len(out) >= 8:
            break
    return out


def build_live_spec(state: Dict) -> Tuple[dict, dict]:
    """把追踪器状态转为 LiveSpec 字典与简报。缺项时抛出清晰中文 AdvisorError。"""
    if not isinstance(state, dict):
        raise AdvisorError("盘面状态为空，请先抓拍画面或手动修正盘面")
    me = state.get("me") or {}
    opp = state.get("opp") or {}
    me_cls = _as_int(me.get("class_id"), 0)
    opp_cls = _as_int(opp.get("class_id"), 0)
    if me_cls not in VALID_CLASS_IDS:
        raise AdvisorError("尚未确定我方职业，请先在顶部选择我方卡组")
    if opp_cls not in VALID_CLASS_IDS:
        raise AdvisorError("尚未确定对手职业，请在顶部「对手职业」或盘面修正中选择")
    me_hp = _as_int(me.get("hp"), 20, 0, 99)
    opp_hp = _as_int(opp.get("hp"), 20, 0, 99)
    if me_hp <= 0 or opp_hp <= 0:
        raise AdvisorError("主战者体力为 0，对局可能已结束，请开始新一局或手动修正体力")

    me_board = _normalize_board(me.get("board"))
    opp_board = _normalize_board(opp.get("board"))
    me_hand_all = me.get("hand") if isinstance(me.get("hand"), list) else []
    me_hand = [c for c in (_valid_cid(x) for x in me_hand_all) if c is not None][:10]
    if not me_hand and not me_board:
        raise AdvisorError("当前盘面尚未识别出己方手牌与场面，请先抓拍画面或手动修正")

    # 手牌信息（对齐 live.rs LiveHand）
    src_info = me.get("hand_info") if isinstance(me.get("hand_info"), list) else []
    hand_info = []
    for i, cid in enumerate(me_hand):
        info = src_info[i] if i < len(src_info) and isinstance(src_info[i], dict) else {}
        cost = info.get("cost")
        cost = _as_int(cost, CARD_META[cid]["cost"], 0, 99) if cost is not None else CARD_META[cid]["cost"]
        hand_info.append({
            "cost": cost,
            "spellboost": _as_int(info.get("spellboost"), 0, 0, 99),
            "ub_bonus": _as_int(info.get("ub_bonus"), 0, 0, 99),
            "fusion_used": _as_bool(info.get("fusion_used"), False),
            "public_known": _as_bool(info.get("public_known"), False),
        })

    # 牌库：优先使用追踪器给出的剩余多集；若缺失则按 deck_list 填充到 deck_count，避免 LiveSpec 缺牌
    deck_list: List[int] = []
    for x in me.get("deck_list") or []:
        v = _valid_collectible(x)
        if v is not None:
            deck_list.append(v)
    deck: List[int] = []
    for x in me.get("deck") or []:
        v = _valid_collectible(x)
        if v is not None:
            deck.append(v)
    deck_count = _as_int(me.get("deck_count"), len(deck) if deck else 0, 0, 40)
    if not deck and deck_count > 0:
        filler_src = deck_list or [c for c in me_hand if c in COLLECTIBLE_IDS] or [next(iter(COLLECTIBLE_IDS))]
        deck = [filler_src[i % len(filler_src)] for i in range(deck_count)]
    if not deck_list:
        deck_list = list(deck)
    if not deck_list:
        # 空牌库：给一个合法的 1 张占位，LiveSpec 要求 deck_list 元素合法（正常对局不会走到这里）
        deck_list = [next(iter(COLLECTIBLE_IDS))]

    me_gy = [v for v in (_valid_cid(x) for x in (me.get("graveyard") or [])) if v is not None]
    me_played = [v for v in (_valid_collectible(x) for x in (me.get("played") or [])) if v is not None]
    me_entered = [v for v in (_valid_cid(x) for x in (me.get("entered") or [])) if v is not None]

    # 对手公开信息
    opp_hand: List[int] = []
    for x in opp.get("hand") or []:
        v = _valid_collectible(x)
        if v is not None:
            opp_hand.append(v)
    opp_hand_count = _as_int(opp.get("hand_count"), len(opp_hand) + 4, 0, 10)
    hand_hidden = max(0, opp_hand_count - len(opp_hand))
    # 公开牌多重集：优先使用追踪器维护的 revealed（已含场面 + 墓地并将单卡限定 ≤3 张）
    if isinstance(opp.get("revealed"), list) and opp.get("revealed"):
        revealed_src: List[Any] = list(opp.get("revealed"))
    else:
        revealed_src = []
        for key in ("played", "graveyard"):
            vals = opp.get(key)
            if isinstance(vals, list):
                revealed_src.extend(vals)
        for b in opp_board:
            revealed_src.append(b["card"])
    # 公开牌保留重复张数（多重集），每张可收集卡最多计 3 张，不去重
    revealed: List[int] = []
    rev_counts: Dict[int, int] = {}
    for x in revealed_src:
        v = _valid_collectible(x)
        if v is not None and rev_counts.get(v, 0) < 3:
            rev_counts[v] = rev_counts.get(v, 0) + 1
            revealed.append(v)
    opp_gy = [v for v in (_valid_cid(x) for x in (opp.get("graveyard") or [])) if v is not None]
    opp_played = [v for v in (_valid_collectible(x) for x in (opp.get("played") or [])) if v is not None]
    opp_entered = [v for v in (_valid_cid(x) for x in (opp.get("entered") or [])) if v is not None]
    opp_deck_count = _as_int(opp.get("deck_count"), max(0, 40 - opp_hand_count), 0, 60)

    turn = _as_int(state.get("turn"), 0, 1, 99)
    first = 1 if _as_int(state.get("first"), 0) in (1,) else 0
    me_ts = _as_int(me.get("turns_started"), max(1, (turn + (1 if first == 0 else 0)) // 2), 0, 99)
    opp_ts = _as_int(opp.get("turns_started"), max(1, (turn + (1 if first == 1 else 0)) // 2), 0, 99)
    if turn <= 0:
        turn = max(1, me_ts + opp_ts)

    spec = {
        "seed": _as_int(state.get("seed"), 20261217),
        "turn": turn,
        "first": first,
        "me": {
            "class_id": me_cls,
            "hp": me_hp,
            "max_hp": _as_int(me.get("max_hp"), 20, 1, 99),
            "pp": _as_int(me.get("pp"), 0, 0, 10),
            "max_pp": _as_int(me.get("max_pp"), 0, 0, 10),
            "evo": _as_int(me.get("evo"), 2, 0, 9),
            "super_evo": _as_int(me.get("super_evo"), 2, 0, 9),
            "turns_started": me_ts,
            "evolved_this_turn": _as_bool(me.get("evolved_this_turn"), False),
            "super_evolved_this_turn": _as_bool(me.get("super_evolved_this_turn"), False),
            "cards_played_this_turn": _as_int(me.get("cards_played_this_turn"), 0, 0, 20),
            "shadows": _as_int(me.get("shadows"), 0, 0, 99),
            "extra_pp_available": _as_bool(me.get("extra_pp_available"), False),
            "extra_pp_uses": _as_int(me.get("extra_pp_uses"), 0, 0, 5),
            "hand": me_hand,
            "hand_info": hand_info,
            "deck": deck,
            "deck_list": deck_list,
            "graveyard": me_gy,
            "played": me_played,
            "entered": me_entered,
            "emblems": _normalize_emblems(me.get("emblems")),
            "board": me_board,
        },
        "opp": {
            "class_id": opp_cls,
            "hp": opp_hp,
            "max_hp": _as_int(opp.get("max_hp"), 20, 1, 99),
            "pp": _as_int(opp.get("pp"), 0, 0, 10),
            "max_pp": _as_int(opp.get("max_pp"), 0, 0, 10),
            "evo": _as_int(opp.get("evo"), 2, 0, 9),
            "super_evo": _as_int(opp.get("super_evo"), 2, 0, 9),
            "turns_started": opp_ts,
            "shadows": _as_int(opp.get("shadows"), 0, 0, 99),
            "hand": opp_hand,
            "hand_hidden": hand_hidden,
            "deck_count": opp_deck_count,
            "revealed": revealed,
            "graveyard": opp_gy,
            "played": opp_played,
            "entered": opp_entered,
            "emblems": _normalize_emblems(opp.get("emblems")),
            "board": opp_board,
        },
    }
    summary = {
        "turn": turn,
        "first": first,
        "me_class": CLASS_CN.get(me_cls, str(me_cls)),
        "opp_class": CLASS_CN.get(opp_cls, str(opp_cls)),
        "me_hp": me_hp,
        "opp_hp": opp_hp,
        "me_pp": f"{spec['me']['pp']}/{spec['me']['max_pp']}",
        "me_hand_count": len(me_hand),
        "me_board_count": len(me_board),
        "opp_board_count": len(opp_board),
        "opp_hand_hidden": hand_hidden,
        "opp_revealed_count": len(revealed),
    }
    return spec, summary


# ---------------------------------------------------------------------------
# 动作中文格式化 / 线路验证 / 候补路线
# ---------------------------------------------------------------------------
_MODE_TYPE_ZH = {
    "enhance": "爆能强化", "accelerate": "激奏", "crystallize": "结晶",
    "earth_rite": "土之秘术", "fusion": "融合", "mode": "模式",
}


def _mode_label(meta: dict, mode: str, raw: dict) -> str:
    for pm in meta.get("play_modes", []) or []:
        if str(pm.get("mode_id")) == str(mode):
            lbl = pm.get("label") or pm.get("mode_name") or ""
            if lbl:
                return str(lbl)
    mtype = str(raw.get("mode_type") or "")
    mcost = raw.get("mode_cost")
    base = _MODE_TYPE_ZH.get(mtype, mtype or str(mode))
    return f"{base} {mcost}" if mcost is not None else base


def describe_action_zh(game, aid: int) -> str:
    """把 swb_core.describe_action 的原始结构翻译为简体中文动作描述（独立实现，不 import server）。"""
    try:
        raw = json.loads(swb_core.describe_action(game, int(aid)))
    except Exception:
        return f"动作 #{aid}"
    typ = str(raw.get("type") or "unknown")
    if typ == "end_turn":
        return "结束回合"
    if typ == "use_extra_pp":
        return "使用额外 PP（+1）"
    if typ in ("play", "play_special"):
        cid = raw.get("card")
        name = card_name(cid)
        mode = str(raw.get("mode") or "normal")
        meta = CARD_META.get(int(cid), {}) if cid is not None else {}
        slot = raw.get("hand_slot")
        dup = ""
        if slot is not None:
            try:
                st = json.loads(game.ui_state(0))
                hand = st["players"][0].get("hand") or []
                same = sum(1 for h in hand if h.get("card_id") == cid)
                if same > 1:
                    dup = f"（手牌第 {int(slot) + 1} 张）"
            except Exception:
                dup = ""
        if typ == "play_special" or mode not in ("normal", "", "none"):
            return f"以「{_mode_label(meta, mode, raw)}」打出「{name}」{dup}"
        return f"打出「{name}」{dup}"
    if typ == "begin_fusion":
        return f"发动融合：「{card_name(raw.get('card'))}」"
    if typ == "attack":
        atk_name = card_name(raw.get("attacker") if raw.get("attacker") is not None else raw.get("card"))
        tgt = raw.get("target")
        if isinstance(tgt, dict):
            zone = str(tgt.get("zone") or "")
            if zone == "leader":
                owner = "我方" if str(tgt.get("owner")) == "self" else "敌方"
                return f"「{atk_name}」攻击{owner}主战者"
            if zone == "board":
                owner = "我方" if str(tgt.get("owner")) == "self" else "敌方"
                tname = card_name(tgt.get("card")) if tgt.get("card") is not None else "敌方随从"
                return f"「{atk_name}」攻击{owner}场面上的「{tname}」"
            if zone == "hand":
                return f"「{atk_name}」攻击手牌「{card_name(tgt.get('card'))}」"
        return f"「{atk_name}」发起攻击"
    if typ == "evolve":
        return f"进化「{card_name(raw.get('card'))}」"
    if typ == "super_evolve":
        return f"超进化「{card_name(raw.get('card'))}」"
    if typ in ("activate_amulet", "activate"):
        return f"启动护符「{card_name(raw.get('card'))}」"
    if typ in ("choose", "choose_graveyard"):
        opt = raw.get("option") or {}
        label = str(opt.get("label") or raw.get("prompt") or "").strip()
        tgt = opt.get("target") if isinstance(opt, dict) else None
        if isinstance(tgt, dict) and tgt.get("card") is not None:
            tname = card_name(tgt.get("card"))
            if label and label != tname:
                return f"选择：{tname}（{label}）"
            return f"选择：{tname}"
        return f"选择：{label}" if label else "做出抉择"
    if typ == "graveyard_page":
        return "墓地翻页"
    return f"动作 #{aid}（{typ}）"


def _run_own_line(game, actions: Sequence[int], max_steps: int = 16) -> Tuple[List[dict], bool, Any, bool]:
    """在 clone 上验证并展开一条行动序列（仅己方回合步骤）。

    返回 (steps, verified_lethal, end_game, diverged)；
    diverged=True 表示线路在未终局且仍为我方回合时因非法/不可用步提前截断。
    """
    g = game.clone_game()
    steps: List[dict] = []
    all_own = True
    line = [int(x) for x in list(actions)[:max_steps]]
    for a in line:
        if g.terminated or g.truncated:
            break
        if int(g.decision_player) != 0:
            all_own = False
            break
        ia = int(a)
        try:
            legal = [int(x) for x in g.legal_actions()]
        except Exception:
            break
        if ia not in legal:
            break
        desc = describe_action_zh(g, ia)
        steps.append({"action_id": ia, "desc_zh": desc})
        try:
            g.step(ia)
        except Exception:
            break
    verified = bool(
        all_own and bool(steps) and g.terminated and g.winner is not None and int(g.winner) == 0
    )
    diverged = bool(
        len(steps) < len(line)
        and not g.terminated and not g.truncated
        and int(g.decision_player) == 0
    )
    return steps, verified, g, diverged


def _continue_candidate(game, first_aid: int, light_teacher, max_steps: int = 8,
                        deadline: Optional[float] = None) -> Tuple[List[dict], bool]:
    """候补首动 + 仅 1 次轻量 Teacher.analyze 取 line 后续展开（砍掉逐步骤搜的耗时）。"""
    g = game.clone_game()
    steps: List[dict] = []
    try:
        legal = [int(x) for x in g.legal_actions()]
    except Exception:
        return steps, False
    if int(first_aid) not in legal:
        return steps, False
    steps.append({"action_id": int(first_aid), "desc_zh": describe_action_zh(g, int(first_aid))})
    try:
        g.step(int(first_aid))
    except Exception:
        return steps, False
    verified = False
    if len(steps) < max_steps and not g.terminated and not g.truncated and int(g.decision_player) == 0:
        if deadline is not None and time.perf_counter() > deadline:
            return steps, False
        try:
            ana_k = light_teacher.analyze(g)
        except Exception:
            ana_k = {}
        line_k = []
        for x in (ana_k.get("line") or []):
            try:
                line_k.append(int(x))
            except Exception:
                continue
        if not line_k:
            try:
                a0 = int(ana_k.get("action", -1))
                if a0 >= 0:
                    line_k = [a0]
            except Exception:
                line_k = []
        if line_k:
            steps2, verified, _g_end, _div = _run_own_line(g, line_k, max_steps=max_steps - len(steps))
            steps.extend(steps2)
    return steps, bool(verified)


def _win_pct(qval: float) -> float:
    return round(max(0.0, min(100.0, 50.0 + 50.0 * float(qval))), 1)


def _belief_for(opp_cls: int, revealed: Sequence[int]) -> List[dict]:
    try:
        ids = [int(x) for x in revealed if int(x) in COLLECTIBLE_IDS]
        return list(infer_opponent_archetypes(opp_cls, ids, top_k=3) or [])
    except Exception:
        return []


def _high_threat_warnings(opp_cls: int, public_ids: Sequence[int]) -> List[dict]:
    warns: List[dict] = []
    seen: Set[int] = set()
    for cid in public_ids:
        cid = int(cid)
        if cid in seen or cid not in COLLECTIBLE_IDS:
            continue
        seen.add(cid)
        meta = CARD_META[cid]
        effect = meta.get("effect_zh", "")
        is_direct = cid in DIRECT_FACE_IDS or bool(re.search(r"主战者.*(造成|受到).{0,6}伤害|对.{0,10}主战者.{0,8}造成", effect))
        if not is_direct:
            continue
        short = effect.replace("\n", " ").strip()
        if len(short) > 58:
            short = short[:58] + "…"
        warns.append({
            "level": "danger",
            "card_id": cid,
            "name": meta["name"],
            "text": f"对手已公开高危直伤牌「{meta['name']}」：{short}" if short else f"对手已公开高危直伤牌「{meta['name']}」",
        })
        if len(warns) >= 4:
            break
    return warns


def compute_lethal_flags(verified_lethal: bool, all_lethal: bool, lethal_worlds: int,
                         primary_diverged: bool) -> Dict[str, bool]:
    """斩杀信号判定（审计 Bug #1 修复）：

    - 只有「确定性必斩 / 全部世界斩杀 / 存在斩杀世界」才算斩杀信号；
    - 单纯的 primary_diverged（主路线含随机或抽牌分叉）绝不触发 lethal.triggered，
      也不标红斩杀徽章，仅在 warnings 中给出 info 级提示。
    """
    verified = bool(verified_lethal)
    has_lethal_signal = bool(verified or all_lethal or int(lethal_worlds or 0) > 0)
    fork_lethal = bool((not verified) and (bool(all_lethal) or int(lethal_worlds or 0) > 0))
    return {
        "verified": verified,
        "has_lethal_signal": has_lethal_signal,
        "fork_lethal": fork_lethal,
        "triggered": has_lethal_signal,
        "diverged": bool(primary_diverged),
    }


# ---------------------------------------------------------------------------
# 主分析入口
# ---------------------------------------------------------------------------
def analyze(state: Dict, model_id: str = DEFAULT_MODEL_ID, extra: Optional[dict] = None,
            depth: str = DEFAULT_SEARCH_DEPTH) -> Dict:
    """对追踪器状态运行完整分析：主路线 + Top-3 候补 + 贝叶斯形态推断 + 抽牌概率 + 高危提醒。

    depth 支持 standard / deep / ultra 三档搜索；
    所有 swb_core / PIMC 调用在全局锁内串行，避免并发冲击 NetServer。
    """
    extra = extra or {}
    model_id = model_id if model_id in MODEL_SPECS else DEFAULT_MODEL_ID
    if depth not in SEARCH_PROFILES:
        raise AdvisorError(f"未知搜索深度：{depth}（可选：{' / '.join(SEARCH_PROFILES)}）")
    prof = SEARCH_PROFILES[depth]
    t_all = time.perf_counter()
    spec, spec_summary = build_live_spec(state)

    with _ANALYZE_LOCK:
        nb = _get_neural_bundle(model_id)
        t0 = time.perf_counter()
        try:
            g = swb_core.live_position(json.dumps(spec, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            raise AdvisorError(f"盘面转换为 LiveSpec 后构建失败：{exc}") from exc
        if g.terminated or g.truncated:
            raise AdvisorError("盘面已处于终局状态，无法继续推演，请开始新一局或修正体力")
        # 若当前不是己方行动回合（例如刚结束回合被识别），仍以 LiveSpec 强制己方行动主阶段推演
        seed = int(state.get("seed", 20261217)) ^ (int(g.turn) * 1000003)
        teacher = _make_teacher(nb, seed, light=False, depth=depth)
        try:
            ana = teacher.analyze(g)
        except Exception as exc:  # noqa: BLE001
            raise AdvisorError(f"PIMC 推演失败：{exc}") from exc
        main_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        q_pairs = []
        for item in ana.get("q", []) or []:
            try:
                q_pairs.append((int(item[0]), float(item[1])))
            except Exception:
                continue
        q_pairs.sort(key=lambda x: (-x[1], x[0]))
        best_aid = int(ana.get("action", -1))
        best_q = _win_pct(q_pairs[0][1]) if q_pairs else 50.0
        best_q_raw = q_pairs[0][1] if q_pairs else 0.0
        for aid, qv in q_pairs:
            if aid == best_aid:
                best_q_raw = qv
                best_q = _win_pct(qv)
                break

        # 主路线：优先使用 ana["line"]
        line = [int(x) for x in (ana.get("line") or [])]
        if not line and best_aid >= 0:
            line = [best_aid]
        primary_steps, primary_verified, _g1, primary_diverged = _run_own_line(g, line, max_steps=16)
        line_verified_lethal = primary_verified
        worlds = _as_int(ana.get("worlds"), 0, 0, 999)
        lethal_worlds = _as_int(ana.get("lethal_worlds"), 0, 0, 999)
        all_lethal = bool(ana.get("all_lethal", False)) or line_verified_lethal
        verified_lethal = bool(line_verified_lethal)
        if verified_lethal:
            lethal_worlds = max(lethal_worlds, worlds)
        _flags = compute_lethal_flags(verified_lethal, all_lethal, lethal_worlds, primary_diverged)
        has_lethal_signal = _flags["has_lethal_signal"]
        fork_lethal = _flags["fork_lethal"]

        main_route = {
            "rank": 1,
            "win_pct": best_q,
            "delta_pct": 0.0,
            "first_action_id": best_aid if best_aid >= 0 else (primary_steps[0]["action_id"] if primary_steps else -1),
            "steps": primary_steps,
            "verified_lethal": verified_lethal,
            "diverged": primary_diverged,
            "label": "主推荐",
        }

        # 候补 2、3：取 q 排名第 2、3 的首动，clone 后步进并由轻量 Teacher 一次 analyze 展开后续
        used_first: Set[int] = {int(main_route["first_action_id"])}
        cand_routes: List[dict] = []
        light_teacher = None
        for aid, qv in q_pairs:
            if len(cand_routes) >= 2:
                break
            if aid in used_first:
                continue
            used_first.add(aid)
            if light_teacher is None:
                light_teacher = _make_teacher(nb, seed ^ 0x5A5A, light=True)
            deadline = time.perf_counter() + 4.0
            steps_k, ver_k = _continue_candidate(g, aid, light_teacher, max_steps=8, deadline=deadline)
            if not steps_k:
                continue
            cand_routes.append({
                "rank": 0,  # 稍后重排
                "win_pct": _win_pct(qv),
                "delta_pct": round(_win_pct(qv) - best_q, 1),
                "first_action_id": int(aid),
                "steps": steps_k,
                "verified_lethal": bool(ver_k),
                "label": "候补",
            })
        routes = [main_route] + cand_routes
        for i, r in enumerate(routes, start=1):
            r["rank"] = i
            r["delta_pct"] = round(float(r["win_pct"]) - float(best_q), 1)
            if i == 1:
                r["label"] = "主推荐"
            elif r["delta_pct"] >= -3.0:
                r["label"] = f"候补 {i - 1} · 接近最优"
            else:
                r["label"] = f"候补 {i - 1}"

    # ---- 贝叶斯形态推断 / 抽牌概率 / 高危提醒 ----
    opp_cls = int(spec["opp"]["class_id"])
    public_ids = extra.get("opp_public")
    if not isinstance(public_ids, list):
        public_ids = list(spec["opp"]["revealed"])
    # 保留重复张数（多重集），仅过滤非法/衍生物 id
    pub: List[int] = []
    for x in public_ids:
        v = _valid_collectible(x)
        if v is not None:
            pub.append(v)
    belief = _belief_for(opp_cls, pub)

    draw_probs = extra.get("draw_probs")
    if not isinstance(draw_probs, list):
        draw_probs = []

    warnings: List[dict] = []
    if verified_lethal:
        warnings.append({
            "level": "danger", "kind": "lethal",
            "text": "斩杀警报：已找到并验证当回合可直接取胜的完整路线，请按主推荐顺序出牌！",
        })
    elif has_lethal_signal:
        # 存在斩杀线（含随机/抽牌分叉或仅部分世界可斩）：warn 提示，非确定性必斩
        warnings.append({
            "level": "warn", "kind": "lethal",
            "text": "存在斩杀线（含随机效果或抽牌分叉），执行关键步后请抓拍重算。",
        })
    elif primary_diverged:
        # 主路线仅因随机/抽牌分叉中断，不构成斩杀线
        warnings.append({
            "level": "info", "kind": "diverged",
            "text": "主路线含抽牌或随机效果，执行关键步后请抓拍重算。",
        })
    warnings.extend(_high_threat_warnings(opp_cls, pub))
    if not pub:
        warnings.append({
            "level": "info", "kind": "belief",
            "text": f"对手（{CLASS_CN.get(opp_cls, opp_cls)}）尚未公开足够卡牌，形态推断主要基于职业先验。",
        })
    elif belief and belief[0]["prob"] >= 65.0 and belief[0]["archetype"] != "未知/自创构筑":
        warnings.append({
            "level": "info", "kind": "belief",
            "text": f"形态推断：对手大概率为「{belief[0]['archetype']}」（{belief[0]['prob']}%）。",
        })
    if any(b["archetype"] == "未知/自创构筑" and b["prob"] >= 40 for b in belief):
        warnings.append({
            "level": "warn", "kind": "belief",
            "text": "对手已公开多张非主流构筑卡牌，可能是未知/自创卡组，请谨慎按形态留牌。",
        })
    if best_q >= 70.0 and not (verified_lethal or all_lethal):
        warnings.append({"level": "good", "kind": "edge", "text": f"当前评估胜率 {best_q}%，局势明显占优，注意防对手反杀。"})
    elif best_q <= 30.0:
        warnings.append({"level": "warn", "kind": "edge", "text": f"当前评估胜率仅 {best_q}%，局势危急，可考虑搏命路线或寻找翻盘机会。"})

    elapsed_ms = round((time.perf_counter() - t_all) * 1000.0, 1)
    return {
        "ok": True,
        "model_id": model_id,
        "model_name": MODEL_SPECS[model_id]["short"],
        "depth": depth,
        "depth_label": prof["label"],
        "elapsed_ms": elapsed_ms,
        "pimc_ms": main_ms,
        "best": {
            "win_pct": best_q,
            "first_action_id": main_route["first_action_id"],
            "steps": primary_steps,
            "verified_lethal": verified_lethal,
            "all_lethal": all_lethal,
            "diverged": primary_diverged,
        },
        "candidates": routes,
        "lethal": {
            "triggered": has_lethal_signal,
            "verified": verified_lethal,
            "all_lethal": all_lethal,
            "lethal_worlds": lethal_worlds,
            "worlds": worlds,
            "diverged": primary_diverged,
            "fork": fork_lethal,
            "micros": _as_int(ana.get("micros"), 0),
        },
        "warnings": warnings,
        "opp_belief": belief,
        "opp_public": pub,
        "draw_probs": draw_probs,
        "stats": ana.get("stats") if isinstance(ana.get("stats"), dict) else {},
        "spec_summary": spec_summary,
    }


def build_public_cards_table() -> Dict[str, dict]:
    """给前端 /api/bootstrap 的精简中文卡表（含全拼与首字母，用于拼音/中文搜索）。"""
    try:
        from pypinyin import lazy_pinyin, Style
    except Exception:
        lazy_pinyin = None
        Style = None
    out: Dict[str, dict] = {}
    for cid, c in CARD_META.items():
        py_full, py_init = "", ""
        if lazy_pinyin is not None:
            try:
                py_full = "".join(lazy_pinyin(c["name"]))
                py_init = "".join(lazy_pinyin(c["name"], style=Style.FIRST_LETTER))
            except Exception:
                pass
        out[str(cid)] = {
            "card_id": cid,
            "name": c["name"],
            "py": py_full,
            "py_short": py_init,
            "cost": c["cost"],
            "class_id": c["class_id"],
            "class_name": c["class_name"],
            "type": c["card_type"],
            "atk": c["attack"],
            "hp": c["health"],
            "effect_zh": c["effect_zh"],
            "keywords": c["keywords"],
            "tribe_name": c["tribe_name"],
            "set_id": c["card_set_id"],
            "in_rotation": c["in_rotation"],
            "is_token": c["is_token"],
            "image_url": c["image_url"],
        }
    return out


def emblems_info() -> List[dict]:
    """可选纹章清单（仅含已有简体中文名/中文效果说明的纹章，供前端手动修正附加效果）。"""
    rows = [e for e in EMBLEMS.values() if e.get("has_zh")]
    rows.sort(key=lambda e: (e["label"], e["id"]))
    return [{
        "id": e["id"], "label": e["label"], "text_zh": e["text_zh"],
        "countdown": e["countdown"], "has_zh": e["has_zh"],
    } for e in rows]


def models_info() -> List[dict]:
    out = []
    for mid, spec in MODEL_SPECS.items():
        out.append({
            "id": mid,
            "label": spec["label"],
            "short": spec["short"],
            "file": spec["file"],
            "available": os.path.exists(spec["path"]),
            "description": spec["description"],
            "loaded": mid in _NEURAL_CACHE,
        })
    return out


# ---------------------------------------------------------------------------
# 起手换牌神经网络推演（直接复用 svwb-v6/arena_bot.py::battle_to_obs_v3）
# ---------------------------------------------------------------------------
def _pick_class_rep_cid(cat: Any, class_id: int, preferred: Sequence[int] = ()) -> int:
    cls_id = int(class_id) if int(class_id) in VALID_CLASS_IDS else 0
    if cls_id == 0:
        return 0
    for cid in preferred:
        try:
            c = int(cid)
            if cat.class_id(c) == cls_id:
                return c
        except Exception:
            continue
    for cid in sorted(COLLECTIBLE_IDS):
        if cat.class_id(cid) == cls_id:
            return cid
    return 0


def build_mulligan_obs(
    hand_ids: Sequence[int],
    deck_list: Sequence[int],
    my_class_id: int,
    opp_class_id: int,
    first: int,
) -> Tuple[np.ndarray, List[int], List[int]]:
    """构造与 obs.rs::encode_v3 逐字节对齐的 1024B 起手换牌观测。"""
    from arena_bot import Catalog, battle_to_obs_v3

    cat = Catalog.get()
    clean_hand = [int(c) for c in hand_ids if int(c) in CARD_META][:4]
    if not clean_hand:
        raise AdvisorError("换牌手牌为空或均不是合法卡牌，无法进行换牌推演")
    my_cls = int(my_class_id) if int(my_class_id) in VALID_CLASS_IDS else 0
    if my_cls == 0:
        for cid in list(deck_list or []) + clean_hand:
            mc = CARD_META.get(int(cid), {}).get("class_id", 0)
            if mc in VALID_CLASS_IDS:
                my_cls = int(mc)
                break
    opp_cls = int(opp_class_id) if int(opp_class_id) in VALID_CLASS_IDS else 6

    base_deck = [int(c) for c in (deck_list or []) if int(c) in COLLECTIBLE_IDS][:40]
    if len(base_deck) < len(clean_hand):
        base_deck = list(clean_hand)
    rem_deck = list(base_deck)
    for hid in clean_hand:
        if hid in rem_deck:
            rem_deck.remove(hid)
    if len(base_deck) >= 40:
        rem_deck = rem_deck[: max(0, 40 - len(clean_hand))]

    me_rep = _pick_class_rep_cid(cat, my_cls, preferred=list(base_deck) + clean_hand)
    opp_rep = _pick_class_rep_cid(cat, opp_cls)
    init_me = ([{"cardId": me_rep}] if me_rep else []) + [{"cardId": int(c)} for c in base_deck]
    init_opp = [{"cardId": opp_rep}] if opp_rep else []

    seat = 0 if int(first) == 0 else 1
    phase = "mulligan_first" if seat == 0 else "mulligan_second"
    me_player = {
        "life": 20, "maxLife": 20, "pp": 0, "maxPp": 0, "ep": 2, "sep": 2,
        "turnCount": 0,
        "hand": [{"card": {"cardId": int(cid)}} for cid in clean_hand],
        "handCount": len(clean_hand),
        "deck": [{"card": {"cardId": int(cid)}} for cid in rem_deck],
        "deckCount": len(rem_deck),
        "classId": my_cls,
        "initialDeck": init_me,
        "extraPpEarlyUsed": False,
        "extraPpLateUsed": False,
        "board": [], "destroyedFollowers": [], "publicSpent": [], "crests": [],
    }
    op_player = {
        "life": 20, "maxLife": 20, "pp": 0, "maxPp": 0, "ep": 2, "sep": 2,
        "turnCount": 0,
        "hand": [],
        "handCount": 4,
        "deckCount": 36,
        "classId": opp_cls,
        "initialDeck": init_opp,
        "extraPpEarlyUsed": False,
        "extraPpLateUsed": False,
        "board": [], "destroyedFollowers": [], "publicSpent": [], "crests": [],
    }
    fake_state = {
        "phase": phase,
        "yourSeat": seat,
        "battle": {
            "totalTurns": 0,
            "current": seat,
            "first": me_player if seat == 0 else op_player,
            "second": op_player if seat == 0 else me_player,
        },
    }
    obs = battle_to_obs_v3(fake_state, cat)
    return obs, clean_hand, rem_deck


def analyze_mulligan(
    hand_ids: Sequence[int],
    deck_list: Sequence[int],
    my_class_id: int,
    opp_class_id: int,
    first: int,
    model_id: str = DEFAULT_MODEL_ID,
) -> Dict:
    """用神经网络前向一次完成起手换牌 2^n 掩码评估，返回与前端兼容的推荐结构。"""
    t_all = time.perf_counter()
    model_id = model_id if model_id in MODEL_SPECS else DEFAULT_MODEL_ID
    obs, clean_hand, _rem_deck = build_mulligan_obs(hand_ids, deck_list, my_class_id, opp_class_id, first)
    n = len(clean_hand)
    n_masks = 1 << n
    seat = 0 if int(first) == 0 else 1

    with _ANALYZE_LOCK:
        nb = _get_neural_bundle(model_id)
        t_nn = time.perf_counter()
        dev = nb["dev"]
        use_bf16 = nb["bf16"]
        net = nb["net"]
        x = torch.from_numpy(obs.reshape(1, OBS_V3_SIZE)).to(dev)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, v_pub, _ = net.forward_actor(x)
        mull_logits = logits[0, 45: 45 + n_masks].float()
        probs = torch.softmax(mull_logits, dim=0).cpu().numpy()
        v_val = float(torch.clamp(0.85 * v_pub.float(), -0.85, 0.85)[0].item())
        pimc_ms = round((time.perf_counter() - t_nn) * 1000.0, 2)

    base_wp = _win_pct(v_val)
    order = sorted(range(n_masks), key=lambda m: (-float(probs[m]), m))
    top1_mask = int(order[0])
    top1_prob_pct = round(float(probs[top1_mask]) * 100.0, 1)

    def build_plan(mask: int) -> Tuple[List[int], List[int], List[dict], str]:
        keep_idx = [i for i in range(n) if not ((mask >> i) & 1)]
        swap_idx = [i for i in range(n) if (mask >> i) & 1]
        steps = []
        for i, cid in enumerate(clean_hand):
            meta = CARD_META[cid]
            is_swap = bool((mask >> i) & 1)
            act = "换掉" if is_swap else "保留"
            steps.append({
                "idx": i,
                "action": "swap" if is_swap else "keep",
                "card_id": cid,
                "name": meta["name"],
                "cost": int(meta["cost"]),
                "desc_zh": f"{act} 第{i + 1}张「{meta['name']}」（{int(meta['cost'])}费）",
            })
        if not swap_idx:
            summary = "全部保留"
        elif not keep_idx:
            summary = "全部换掉"
        else:
            summary = f"保留 {len(keep_idx)} 张 / 换掉 {len(swap_idx)} 张"
        return keep_idx, swap_idx, steps, summary

    top1_keep, top1_swap, top1_steps, top1_summary = build_plan(top1_mask)
    best = {
        "win_pct": base_wp,
        "prob_pct": top1_prob_pct,
        "mask": top1_mask,
        "keep_indices": top1_keep,
        "swap_indices": top1_swap,
        "summary_zh": f"{top1_summary}（推荐度 {top1_prob_pct:.1f}%）",
        "steps": top1_steps,
        "verified_lethal": False,
        "all_lethal": False,
        "diverged": False,
    }
    candidates = []
    for rank_idx, m in enumerate(order[:3], start=1):
        k_idx, s_idx, m_steps, m_sum = build_plan(int(m))
        p_pct = round(float(probs[m]) * 100.0, 1)
        candidates.append({
            "rank": rank_idx,
            "label": ("主推荐" if rank_idx == 1 else f"候补 {rank_idx - 1}") + f" · {m_sum}",
            "win_pct": p_pct,
            "prob_pct": p_pct,
            "delta_pct": round(p_pct - top1_prob_pct, 1),
            "mask": int(m),
            "keep_indices": k_idx,
            "swap_indices": s_idx,
            "steps": m_steps,
            "verified_lethal": False,
            "all_lethal": False,
            "diverged": False,
        })

    order_zh = "后手" if seat == 1 else "先手"
    if not top1_swap:
        adv_phrase = "建议全部保留"
    elif not top1_keep:
        adv_phrase = "建议全部换掉"
    else:
        adv_phrase = f"建议保留 {len(top1_keep)} 张、换掉 {len(top1_swap)} 张"
    elapsed_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
    return {
        "ok": True,
        "phase": "mulligan",
        "first": seat,
        "model_id": model_id,
        "model_name": MODEL_SPECS[model_id]["short"],
        "depth": "mulligan",
        "depth_label": "起手换牌（神经直出）",
        "elapsed_ms": elapsed_ms,
        "pimc_ms": pimc_ms,
        "best": best,
        "candidates": candidates,
        "lethal": {
            "triggered": False,
            "verified": False,
            "all_lethal": False,
            "lethal_worlds": 0,
            "worlds": 0,
        },
        "warnings": [{
            "level": "info",
            "text": f"当前为{order_zh}起手换牌阶段：{adv_phrase}（按上方顺序操作后点击游戏内「决定」）",
        }],
        "opp_belief": [],
        "obs_meta": {
            "phase_byte": int(obs[1]),
            "me_class": int(obs[816]),
            "opp_class": int(obs[817]),
        },
    }
