# -*- coding: utf-8 -*-
"""Card static-semantics table, derived 100% from `bundle.json`.

Design goal: `net_v8` must survive a bundle swap (new set, new cards) with zero
code changes. Instead of learning a free embedding per dense row (which dies
whenever the bundle order or contents change), every card gets a fixed-length
vector read off its *printed stats + rule AST*:

  * slot layout matches the Rust encoder: slot = dense bundle index + 1,
    slot 0 = empty / padding, the last slot = UNK (unknown card id);
  * a card that exists in a future bundle but not in this one lands on UNK and
    still gets its AST semantics from the new bundle, i.e. zero-shot usable.

Nothing here hardcodes a card id, a card name, or an archetype name.
"""
import json
import os
from typing import Dict, List, Optional, Tuple

import torch

V6_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(V6_DIR)
BUNDLE_PATH = os.path.join(ROOT_DIR, "社区项目", "swb-core-main", "data", "bundle.json")
CACHE_PATH = os.path.join(V6_DIR, "card_features_v8.pt")

F_STATIC = 40
CARD_CAP = 4096  # 0 = empty, 1.. = dense index + 1, CARD_CAP-1 = UNK

# Keyword spellings used by the bundle, including the engine's aliases
# (mirrors `src/kw.rs::ALIASES`, which is what the Rust loader normalises).
_KW = {
    "storm": ("疾驰",),
    "rush": ("突进",),
    "ward": ("守护",),
    "bane": ("必杀", "毁灭"),
    "ambush": ("潜行",),
    "drain": ("吸血", "虹吸"),
    "barrier": ("屏障", "障壁"),
    "intimidate": ("威慑",),
    "aura": ("灵气", "无敌", "光纹", "光紋"),
    "last_words": ("谢幕曲",),
    "fanfare": ("入场曲",),
    "on_evolve": ("进化时",),
    "on_super_evolve": ("超进化时",),
    "emblem": ("纹章",),
    "faith": ("信仰",),
    "enhance": ("爆能强化",),
    "mode": ("模式",),
    "fusion": ("融合",),
    "countdown": ("吟唱", "倒数"),
    "activate": ("启动",),
    "earth_rite": ("土之秘术",),
    "overflow": ("觉醒",),
    "combo": ("连击",),
    "cooperation": ("协作",),
}

# Rule-AST op buckets. Every op is counted on its own `kind`; nested operation
# lists are walked so that conditional / choose-one / optional branches count.
_OP_BUCKETS = {
    "face_damage": {"damage_leader"},
    "unit_damage": {"damage_unit", "distribute_damage", "random_distribute"},
    "removal": {"destroy", "banish", "destroy_same_name", "banish_same_name", "banish_hand",
                "banish_deck_filtered", "banish_from_graveyard"},
    "draw": {"draw", "draw_filtered", "add_card", "add_card_to_deck", "copy_to_hand",
             "copy_random_enemy_deck_to_hand", "copy_leftmost_hand_to_hand"},
    "summon": {"summon", "summon_copy", "summon_source_card", "summon_event_source_copy",
               "summon_destroyed_followers", "summon_exact_copy", "summon_hand_copy",
               "summon_from_hand", "summon_from_deck", "summon_destroyed_amulets",
               "summon_from_graveyard", "reanimate"},
    "heal": {"heal_leader", "heal_unit", "heal_unit_and_leader"},
    "mana": {"restore_mana", "change_max_mana", "restore_evolution_points",
             "restore_super_evolution_points", "spend_mana"},
    "cost": {"change_cost", "change_deck_cost", "spellboost_hand"},
    "buff": {"buff_unit", "buff_hand_card", "buff_deck_cards", "set_stats", "swap_stats",
             "add_keyword", "add_random_keywords", "remove_keyword", "grant_attacks_per_turn"},
    "emblem": {"gain_emblem", "add_emblem", "remove_emblem", "remove_all_emblems",
               "grant_faith_ability", "consume_faith", "grant_faith_mode_selection_bonus"},
    "countdown": {"reduce_countdown", "increase_countdown"},
    "flexible": {"choose_one", "optional"},
}
_BUCKET_ORDER = ["face_damage", "unit_damage", "removal", "draw", "summon", "heal", "mana",
                 "cost", "buff", "emblem", "countdown", "flexible"]
_NESTED_OPS = ("earth_rite_operations", "necromancy_operations", "faith_operations",
               "then_operations", "else_operations", "optional_operations",
               "repeat_operations", "granted_operations")


def _walk_ops(ops, counts: Dict[str, int]):
    for op in ops or []:
        kind = op.get("kind")
        for bucket, kinds in _OP_BUCKETS.items():
            if kind in kinds:
                counts[bucket] += 1
                break
        for key in _NESTED_OPS:
            _walk_ops(op.get(key), counts)
        for sub in op.get("random_distribution_operations") or []:
            _walk_ops(sub, counts)
        for key in ("choose_one_options", "random_choice_options"):
            for opt in op.get(key) or []:
                _walk_ops(opt.get("operations"), counts)


def _n(count: int) -> float:
    return min(count, 4) / 4.0


def card_features_from_bundle(bundle_path: str = BUNDLE_PATH) -> Tuple[List[int], torch.Tensor]:
    """Return `(card_ids_by_slot, feats[CARD_CAP, F_STATIC])` for one bundle."""
    with open(bundle_path, "r", encoding="utf-8") as f:
        b = json.load(f)

    cards = b["cards"]
    rules_by_card: Dict[int, list] = {}
    for r in b.get("rules") or []:
        rules_by_card.setdefault(int(r["card_id"]), []).append(r.get("operations") or [])
    def _keys(seq):
        """bundle keeps these as `[[card_id, payload], ...]` pairs."""
        out = set()
        for item in seq or []:
            try:
                out.add(int(item[0]))
            except (TypeError, ValueError, IndexError):
                continue
        return out

    play_modes = _keys(b.get("play_modes"))
    fusion_defs = _keys(b.get("fusion_defs"))
    countdowns = _keys(b.get("countdowns"))

    ids = [0] * CARD_CAP
    feats = torch.zeros(CARD_CAP, F_STATIC, dtype=torch.float32)

    for i, c in enumerate(cards):
        slot = i + 1
        if slot >= CARD_CAP - 1:
            break
        cid = int(c["card_id"])
        ids[slot] = cid
        kws = set(c.get("keywords") or [])
        counts = {k: 0 for k in _BUCKET_ORDER}
        for ops in rules_by_card.get(cid, []):
            _walk_ops(ops, counts)

        v = [0.0] * F_STATIC
        v[0] = min(float(c.get("cost") or 0), 10.0) / 10.0
        v[1] = min(float(c.get("attack") or 0), 10.0) / 10.0
        v[2] = min(float(c.get("life") or 0), 10.0) / 10.0
        ctype = c.get("card_type")
        v[3] = 1.0 if ctype == "随从" else 0.0
        v[4] = 1.0 if ctype == "法术" else 0.0
        v[5] = 1.0 if ctype == "护符" else 0.0
        cls = int(c.get("class_id") or 0)
        if 0 <= cls < 8:
            v[6 + cls] = 1.0
        for j, key in enumerate(("storm", "rush", "ward", "bane", "ambush", "drain", "barrier",
                                 "intimidate", "aura", "last_words", "fanfare", "on_evolve",
                                 "on_super_evolve")):
            v[14 + j] = 1.0 if any(k in kws for k in _KW[key]) else 0.0
        # AST effect buckets
        v[27] = _n(counts["face_damage"])
        v[28] = _n(counts["unit_damage"])
        v[29] = _n(counts["removal"])
        v[30] = _n(counts["draw"])
        v[31] = _n(counts["summon"])
        v[32] = _n(counts["heal"])
        v[33] = _n(counts["mana"])
        v[34] = _n(counts["cost"])
        v[35] = _n(counts["buff"])
        v[36] = _n(counts["emblem"] + (1 if any(k in kws for k in _KW["emblem"]) else 0)
                   + (1 if any(k in kws for k in _KW["faith"]) else 0))
        cd = (1 if cid in countdowns else 0) + counts["countdown"]
        v[37] = 1.0 if cd > 0 else 0.0
        flexible = (cid in play_modes) or (cid in fusion_defs) or counts["flexible"] > 0
        v[38] = 1.0 if flexible else 0.0
        # last slot: "engine complexity" — how many distinct ability keywords it carries
        abilities = len(set(c.get("keywords") or []))
        v[39] = min(abilities, 5) / 5.0
        feats[slot] = torch.tensor(v, dtype=torch.float32)

    return ids, feats


def build(bundle_path: str = BUNDLE_PATH, cache_path: Optional[str] = CACHE_PATH,
          refresh: bool = False) -> dict:
    """Build (or load from cache) `{card_ids, id_to_slot, feats, bundle_path, ...}`.

    The cache is only reused when the source bundle is *bit-identical* to the one
    it was built from (path + size + mtime_ns). Swapping `bundle.json` for a new
    game version therefore rebuilds automatically instead of silently serving a
    stale card table.
    """
    abs_bundle = os.path.abspath(bundle_path)
    st = os.stat(bundle_path) if os.path.exists(bundle_path) else None
    stamp = {
        "bundle_path": abs_bundle,
        "bundle_mtime_ns": int(st.st_mtime_ns) if st else None,
        "bundle_size": int(st.st_size) if st else None,
    }
    if (not refresh) and cache_path and os.path.exists(cache_path):
        try:
            blob = torch.load(cache_path, map_location="cpu", weights_only=False)
            meta_ok = all(blob.get(k) == v for k, v in stamp.items())
            if (blob.get("f_static") == F_STATIC and blob.get("card_cap") == CARD_CAP
                    and meta_ok):
                return blob
        except Exception:
            pass
    ids, feats = card_features_from_bundle(bundle_path)
    blob = {
        "card_ids": ids,
        "id_to_slot": {cid: slot for slot, cid in enumerate(ids) if cid > 0},
        "feats": feats,
        "f_static": F_STATIC,
        "card_cap": CARD_CAP,
        **stamp,
    }
    if cache_path:
        torch.save(blob, cache_path)
    return blob


def table_for_ids(target_card_ids: List[int], src_card_ids: List[int],
                  src_feats: torch.Tensor) -> torch.Tensor:
    """Rebuild the static table in *target* slot order from a *source* table.

    `src_feats` rows follow `src_card_ids` (source slot order). Each target slot
    is filled by looking its card id up in the source table. Unknown ids (or
    ids the source bundle does not know) get an all-zero row, which is exactly
    the neutral prior the static projection was trained from.
    """
    if len(src_card_ids) != src_feats.shape[0]:
        raise ValueError(
            f"src_card_ids ({len(src_card_ids)}) and src_feats rows "
            f"({src_feats.shape[0]}) disagree")
    src_by_id = {int(cid): slot for slot, cid in enumerate(src_card_ids) if int(cid) > 0}
    out = torch.zeros(len(target_card_ids), src_feats.shape[1], dtype=src_feats.dtype)
    for slot, cid in enumerate(target_card_ids):
        src = src_by_id.get(int(cid))
        if src is not None:
            out[slot] = src_feats[src]
    return out


if __name__ == "__main__":
    blob = build(refresh=True)
    f = blob["feats"]
    n_cards = len(blob["id_to_slot"])
    print(f"card_features: {n_cards} cards -> slots 1..{n_cards}, F_STATIC={F_STATIC}, table {tuple(f.shape)}")
    filled = (f[1:n_cards + 1] != 0).any(dim=-1).sum().item()
    print(f"non-zero feature rows: {filled}/{n_cards}")
    print(f"row min/max: {f[1:n_cards + 1].min().item():.3f} / {f[1:n_cards + 1].max().item():.3f}")
    print(f"UNK row all-zero: {bool((f[CARD_CAP - 1] == 0).all())}")
    # 海盗旗 / 金币 抽查：旗应为谢幕+直伤，金币应有模式
    for probe in (90021210, 90021350, 10923310):
        slot = blob["id_to_slot"].get(probe)
        if slot:
            print(f"  card {probe} slot {slot}: {f[slot].tolist()}")
