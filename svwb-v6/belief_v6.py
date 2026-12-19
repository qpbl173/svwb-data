import json
import math
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional

V6_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(V6_DIR)
DECKS_PATH = os.path.join(V6_DIR, "decks_v6.json")
BUNDLE_PATH = os.path.join(ROOT_DIR, "社区项目", "swb-core-main", "data", "bundle.json")
META_WEIGHTS_PATH = os.path.join(V6_DIR, "meta_weights_v6.json")

# cache keyed by use_meta_prior
_ARCH_CACHE: Dict[bool, dict] = {}
_META_CACHE: Dict[bool, dict] = {}

# Open-world fallback entry: share of the within-class prior mass given to
# "unknown / homebrew deck" so unseen cards never force a bad known archetype.
OPEN_W = 0.05
OPEN_W_SAFE = 1.0 - OPEN_W
OPEN_WORLD_NAME = "未知/自创构筑"


def _meta_shares() -> Dict[str, float]:
    """`meta_weights_v6.json::archetype_meta_share`（百分数，按形态名）。缺文件则空表。"""
    try:
        with open(META_WEIGHTS_PATH, "r", encoding="utf-8") as f:
            return {k: float(v) for k, v in (json.load(f).get("archetype_meta_share") or {}).items()}
    except (OSError, ValueError):
        return {}


def _build_arch_data(use_meta_prior: bool = True) -> tuple[dict, dict]:
    if use_meta_prior in _ARCH_CACHE and use_meta_prior in _META_CACHE:
        return _ARCH_CACHE[use_meta_prior], _META_CACHE[use_meta_prior]

    with open(DECKS_PATH, "r", encoding="utf-8") as f:
        decks = [d for d in json.load(f)["decks"] if d.get("ladder_eligible")]
    with open(BUNDLE_PATH, "r", encoding="utf-8") as f:
        bundle = json.load(f)
    collectible_ids = {int(c["card_id"]) for c in bundle["cards"] if c.get("card_set_id") != 90000}
    class_of = {int(c["card_id"]): int(c.get("class_id") or 0) for c in bundle["cards"]
                if c.get("card_set_id") != 90000}
    meta_share = _meta_shares() if use_meta_prior else {}

    by_class: Dict[int, List[dict]] = defaultdict(list)
    for d in decks:
        by_class[int(d["class_id"])].append(d)

    alpha = 0.05
    arch_data: Dict[int, dict] = {}
    meta_by_class: Dict[int, dict] = {}

    for cls_id, cls_decks in by_class.items():
        by_arch: Dict[str, List[dict]] = defaultdict(list)
        for d in cls_decks:
            by_arch[d["archetype"]].append(d)
        n_arch = len(by_arch)

        # Within-class archetype prior: meta share when available, uniform otherwise.
        if meta_share:
            raw = {a: float(meta_share.get(a, 0.0)) for a in by_arch}
            pos = [v for v in raw.values() if v > 0]
            floor = 0.25 * (sum(pos) / len(pos)) if pos else 1.0
            w = {a: (raw[a] if raw[a] > 0 else floor) for a in raw}
            tot = sum(w.values())
            arch_w = {a: w[a] / tot for a in w}
        else:
            arch_w = {a: 1.0 / n_arch for a in by_arch}

        # Build per-archetype mean copy counts for filler
        arch_fillers: Dict[str, tuple[List[int], List[float]]] = {}
        class_vocab = set()
        for arch, ad_list in by_arch.items():
            agg = defaultdict(float)
            for d in ad_list:
                for cid in d["card_ids"]:
                    agg[int(cid)] += 1.0 / len(ad_list)
                    class_vocab.add(int(cid))
            fids = sorted(agg.keys())
            fws = [float(agg[cid]) for cid in fids]
            arch_fillers[arch] = (fids, fws)

        entries = []
        entry_meta = []
        for arch, ad_list in by_arch.items():
            prior = OPEN_W_SAFE * arch_w[arch] / len(ad_list)
            log_prior = math.log(max(prior, 1e-12))
            fids, fws = arch_fillers[arch]
            for d in ad_list:
                cids = [int(x) for x in d["card_ids"]]
                entries.append((cids, log_prior, fids, fws))
                entry_meta.append({
                    "archetype": arch,
                    "log_prior": log_prior,
                    "counts": Counter(cids),
                })

        # ---- open-world fallback: unknown / homebrew decks ----
        # One extra entry per class carrying `OPEN_W` of the prior mass (the rest
        # is renormalised above). Its `counts` spread one copy over the whole
        # class + neutral collectible pool, so any card the known archetypes do
        # not play pushes the posterior toward this entry instead of forcing it
        # onto the least-bad known list. Rust derives counts from `ids`, so the
        # pool list is passed as the entry's deck as well; `sample_remaining`
        # then draws a uniform 40 from that pool.
        pool_ids = sorted(cid for cid in class_of if class_of[cid] in (cls_id, 0))
        if pool_ids:
            lp = math.log(OPEN_W)
            entries.append((pool_ids, lp, pool_ids, [1.0] * len(pool_ids), {cid: 1 for cid in pool_ids}))
            entry_meta.append({
                "archetype": OPEN_WORLD_NAME,
                "log_prior": lp,
                "counts": Counter(pool_ids),
            })

        arch_data[cls_id] = {"alpha": alpha, "entries": entries}
        meta_by_class[cls_id] = {
            "alpha": alpha,
            "vocab": max(len(class_vocab), len(pool_ids)),
            "class_vocab": class_vocab | set(pool_ids),
            "collectible": collectible_ids,
            "entries": entry_meta,
            "arch_prior": arch_w,
            "open_world_prior": OPEN_W,
            "use_meta_prior": bool(meta_share),
        }

    _ARCH_CACHE[use_meta_prior] = arch_data
    _META_CACHE[use_meta_prior] = meta_by_class
    return arch_data, meta_by_class


def attach_arch_belief(teacher, use_meta_prior: bool = True):
    """Attach the 63-deck archetype Bayesian ArchPosterior belief to a swb_core.Teacher.

    `use_meta_prior=True` weights each archetype by its ladder meta share
    (`meta_weights_v6.json::archetype_meta_share`) inside the same class;
    `False` restores the old equal prior.
    """
    arch_data, _ = _build_arch_data(use_meta_prior)
    teacher.set_belief("arch", arch_data)
    return teacher


def infer_opponent_archetypes(opp_class_id: int, revealed_card_ids: List[int], top_k: int = 3,
                              use_meta_prior: bool = True) -> List[dict]:
    """Symmetric Bayesian posterior matching `determinize.rs::ArchPosterior::posterior` using ONLY public revealed cards."""
    _, meta_by_class = _build_arch_data(use_meta_prior)
    m = meta_by_class.get(int(opp_class_id))
    if not m or not m["entries"]:
        return []

    alpha = m["alpha"]
    vocab = max(1, m["vocab"])
    # Count only non-token cards (tokens cannot come from 40-card deck)
    rev_counts = Counter(int(cid) for cid in revealed_card_ids if int(cid) in m["collectible"])

    logs = []
    for e in m["entries"]:
        ll = e["log_prior"]
        cnts = e["counts"]
        # 与 Rust 侧逐位一致：分母用该条目自身的总拷贝数（常规 40 张卡组仍是 40），
        # 开放世界全池兜底条目按真实池大小归一化，否则单卡似然会被高估 5–7 倍。
        entry_total = max(40.0, float(sum(cnts.values())))
        denom = math.log(entry_total + alpha * vocab)
        for cid, k in rev_counts.items():
            n = cnts.get(cid, 0)
            ll += k * (math.log(n + alpha) - denom)
        logs.append((e["archetype"], ll))

    max_ll = max(ll for _, ll in logs)
    arch_probs: Dict[str, float] = defaultdict(float)
    total_w = 0.0
    for arch, ll in logs:
        w = math.exp(ll - max_ll)
        arch_probs[arch] += w
        total_w += w

    ranked = sorted(arch_probs.items(), key=lambda x: -x[1])[:top_k]
    return [
        {"archetype": arch, "prob": round(w / max(total_w, 1e-12) * 100.0, 1)}
        for arch, w in ranked
    ]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, V6_DIR)
    import swb_core
    swb_core.load_bundle(BUNDLE_PATH)
    t = swb_core.Teacher(worlds=2, beam=12, reply=False, threads=1, seed=42)
    attach_arch_belief(t)
    # Test Bayesian read on Dragon Ramp cards (10042310 = 龙之启示)
    r_dragon = infer_opponent_archetypes(4, [10042310, 10042310], top_k=3)
    print("Dragon read after 2x 龙之启示:", r_dragon)
    assert any(x["archetype"] == "跳费龙" for x in r_dragon[:2])
    # Test Bayesian read on Nightmare (Midrange)
    r_nm = infer_opponent_archetypes(5, [10851120, 10951120], top_k=3)
    print("Nightmare read:", r_nm)

    # ---- 开放世界后验平滑性自检（对应 determinize.rs 每条目自身分母）----
    _, meta_by_class = _build_arch_data(True)
    m4 = meta_by_class[4]
    known = set()
    for e in m4["entries"]:
        if e["archetype"] != OPEN_WORLD_NAME:
            known |= set(e["counts"].keys())
    cold = sorted(cid for cid in m4["class_vocab"] if cid not in known)
    print(f"[open-world] 职业4 冷门卡 {len(cold)} 张，抽样 {cold[:4]}")
    common = sorted(known)[:1]
    r_mix = infer_opponent_archetypes(4, common + cold[:1], top_k=3)
    r_cold = infer_opponent_archetypes(4, cold[:4], top_k=3)
    print("  1 常见 + 1 冷门 →", r_mix)
    print("  4 张冷门       →", r_cold)
    assert r_mix[0]["archetype"] != OPEN_WORLD_NAME or r_mix[0]["prob"] < 60.0, \
        f"1 张冷门不该直接崩塌到开放世界：{r_mix}"
    assert r_cold[0]["archetype"] == OPEN_WORLD_NAME, f"4 张未知卡应平滑切到开放世界：{r_cold}"
    print("belief_v6 self-test PASSED!")
