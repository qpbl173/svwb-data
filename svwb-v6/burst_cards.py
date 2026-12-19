"""从 `bundle.json` 自动推导 `Teacher.set_burst_cards()` 的 burst 卡表。

`lethal_bound`（`search/plan.rs`）把 `burst` 里的卡按「可能额外造成 12 点主战者伤害」
做上界；负 id 表示「可能回费/减费」，此时手牌费用不再作为上界约束。

推导规则（全部来自 bundle 数据，不写死卡号）：

1. 直伤类规则（`damage_leader` / `distribute_damage` / `random_distribute` / `damage_unit`）；
2. 召唤类规则（`summon*`，覆盖疾驰召唤 / 铺场斩杀）；
3. 回费/减费类规则（`restore_mana` / `change_max_mana` / `change_cost` / `change_deck_cost`
   / `reduce_countdown`）→ 记为负 id；
4. 疾驰随从（`keywords` 含 疾驰）；
5. 谢幕曲护符（`ability_keywords` 含 谢幕曲，例如「令人战栗的海盗旗」）；
6. Buff 类（`buff_unit` / `add_keyword` / `grant_attacks_per_turn` / `gain_emblem` /
   `add_emblem`，覆盖黄金之鞋、加攻疾驰、伤害纹章等靠增益达成斩杀）。

用法：

    import swb_core
    from burst_cards import build_burst, apply_burst
    ids = build_burst()                 # set[int]，可直接喂 set_burst_cards
    t = swb_core.Teacher(...)
    apply_burst(t)                      # 等价 t.set_burst_cards(sorted(ids))
"""
from __future__ import annotations

import json
import os
from typing import Iterable, Set

V6_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(V6_DIR)
BUNDLE_PATH = os.path.join(ROOT_DIR, "社区项目", "swb-core-main", "data", "bundle.json")

FACE_DAMAGE_OPS = {"damage_leader", "distribute_damage", "random_distribute"}
UNIT_DAMAGE_OPS = {"damage_unit"}
SUMMON_OPS = {
    "summon",
    "summon_from_deck",
    "summon_from_hand",
    "summon_copy",
    "summon_exact_copy",
    "summon_from_graveyard",
    "reanimate",
}
MANA_OPS = {
    "restore_mana",
    "change_max_mana",
    "change_cost",
    "change_deck_cost",
    "restore_evolution_points",
    "restore_super_evolution_points",
}
# 靠 Buff 达成的斩杀：黄金之鞋这类加攻/加疾驰、伤害纹章等。只加不改（不是直伤），
# 但不进 burst 表会让 `lethal_bound` 低估手牌可打出的伤害而误剪斩杀线。
BUFF_BURST_OPS = {
    "buff_unit",
    "add_keyword",
    "grant_attacks_per_turn",
    "gain_emblem",
    "add_emblem",
}

_CACHE: Set[int] | None = None


def _walk(ops: Iterable[dict], out: Set[str]) -> None:
    for o in ops or []:
        k = o.get("kind")
        if k:
            out.add(k)
        for sub in (
            "earth_rite_operations",
            "necromancy_operations",
            "faith_operations",
            "then_operations",
            "else_operations",
            "optional_operations",
            "repeat_operations",
            "granted_operations",
        ):
            _walk(o.get(sub) or [], out)
        for sub in o.get("random_distribution_operations") or []:
            _walk(sub or [], out)
        for key in ("choose_one_options", "random_choice_options"):
            for opt in o.get(key) or []:
                _walk(opt.get("operations") or [], out)


def build_burst(bundle_path: str = BUNDLE_PATH, refresh: bool = False) -> Set[int]:
    """返回 burst 卡 id 集合（含负 id 表示回费/减费卡）。"""
    global _CACHE
    if _CACHE is not None and not refresh:
        return set(_CACHE)

    with open(bundle_path, "r", encoding="utf-8") as f:
        b = json.load(f)
    cards = {int(c["card_id"]): c for c in b["cards"]}
    pos: Set[int] = set()
    neg: Set[int] = set()

    for r in b.get("rules", []):
        cid = int(r["card_id"])
        kinds: Set[str] = set()
        _walk(r.get("operations") or [], kinds)
        if kinds & FACE_DAMAGE_OPS:
            pos.add(cid)
        if kinds & UNIT_DAMAGE_OPS:
            pos.add(cid)
        if kinds & SUMMON_OPS:
            pos.add(cid)
        if kinds & MANA_OPS:
            neg.add(cid)
        if kinds & BUFF_BURST_OPS:
            pos.add(cid)
        # 谢幕曲护符：销毁时结算（海盗旗这类炸旗伤害）
        c = cards.get(cid) or {}
        if r.get("trigger") == "last_words" and c.get("card_type") == "护符":
            pos.add(cid)

    for cid, c in cards.items():
        kw = c.get("keywords") or []
        ab = c.get("ability_keywords") or []
        if c.get("card_type") == "随从" and "疾驰" in kw:
            pos.add(cid)
        if c.get("card_type") == "护符" and "谢幕曲" in ab:
            pos.add(cid)

    out = {int(x) for x in pos} | {-int(x) for x in neg}
    _CACHE = out
    return set(out)


def apply_burst(teacher, bundle_path: str = BUNDLE_PATH) -> Set[int]:
    """把自动 burst 表装到 Teacher 上（开启斩杀剪枝）。"""
    ids = build_burst(bundle_path)
    teacher.set_burst_cards(sorted(ids))
    return ids


if __name__ == "__main__":
    ids = build_burst()
    pos = sorted(i for i in ids if i > 0)
    neg = sorted(-i for i in ids if i < 0)
    print(f"burst 卡表：{len(pos)} 张正 id，{len(neg)} 张回费/减费（负 id）")
    print("回费/减费卡 id:", neg[:20])
    print("样例正 id:", pos[:20])
