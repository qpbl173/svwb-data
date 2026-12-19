# -*- coding: utf-8 -*-
"""从 `decks_v6.json` + 外部 spec 生成 Stage 2 的 OOD 留出拆分配置 `splits_v8.json`。

脚本内**没有任何形态名 / 卡 ID 硬编码**：OOD 形态只来自 spec 文件
（默认 `splits_v8_spec.json`），其余全部从牌表统计。产物字段：

  pools           训练 / 留出两组卡组 ID（decks_v6.json 的 `id`）
  train_deck_ids  13 个训练形态的全部卡组
  ood_deck_ids    3 个留出形态的全部卡组（Stage 2 / Stage 3 主训练全程不碰）
  ood_unique_card_ids  只出现在 OOD 卡组、未出现在任何训练卡组的卡牌
  train_card_ids  训练卡组出现过的全部卡牌（供"真零样本"压力测试对齐）
"""
import argparse
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default=os.path.join(HERE, "splits_v8_spec.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "splits_v8.json"))
    args = ap.parse_args()

    spec = json.load(open(args.spec, encoding="utf-8"))
    decks_path = os.path.join(HERE, os.path.basename(spec.get("source_decks", "decks_v6.json")))
    decks = json.load(open(decks_path, encoding="utf-8"))["decks"]
    filt = spec.get("pool_filter") or {}
    pool = [d for d in decks if all(d.get(k) == v for k, v in filt.items())]
    ood_arch = list(spec["ood_archetypes"])

    known = {d["archetype"] for d in pool}
    missing = [a for a in ood_arch if a not in known]
    if missing:
        raise SystemExit(f"spec 里的形态不在候选池：{missing}")

    ood = [d for d in pool if d["archetype"] in ood_arch]
    train = [d for d in pool if d["archetype"] not in ood_arch]

    ood_cards = {int(c) for d in ood for c in d["card_ids"]}
    train_cards = {int(c) for d in train for c in d["card_ids"]}
    uniq = sorted(ood_cards - train_cards)

    # 覆盖度自检：职业数、形态数
    train_classes = sorted({d["class_id"] for d in train})
    ood_classes = sorted({d["class_id"] for d in ood})
    min_cls = int(spec.get("min_train_classes", 0))
    if len(train_classes) < min_cls:
        raise SystemExit(f"训练集职业覆盖不足：{train_classes} < {min_cls}")

    out = {
        "spec_file": os.path.basename(args.spec),
        "source_decks": os.path.basename(decks_path),
        "pool_filter": filt,
        "ood_archetypes": ood_arch,
        "train_archetypes": sorted({d["archetype"] for d in train}),
        "train_deck_ids": [d["id"] for d in train],
        "ood_deck_ids": [d["id"] for d in ood],
        "train_card_ids": sorted(train_cards),
        "ood_unique_card_ids": uniq,
        "stats": {
            "pool_decks": len(pool),
            "train_decks": len(train),
            "ood_decks": len(ood),
            "train_archetypes": len({d["archetype"] for d in train}),
            "ood_archetypes": len(ood_arch),
            "train_classes": train_classes,
            "ood_classes": ood_classes,
            "train_card_ids": len(train_cards),
            "ood_card_ids": len(ood_cards),
            "ood_unique_card_ids": len(uniq),
        },
    }
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    st = out["stats"]
    print(f"[splits] pool={st['pool_decks']} → train={st['train_decks']} decks / "
          f"{st['train_archetypes']} 形态 / 职业 {st['train_classes']}；"
          f"OOD={st['ood_decks']} decks / {st['ood_archetypes']} 形态 / 职业 {st['ood_classes']}")
    print(f"[splits] 训练集覆盖 {st['train_card_ids']} 张卡，OOD 覆盖 {st['ood_card_ids']} 张，"
          f"其中 OOD 独有 {st['ood_unique_card_ids']} 张")
    print(f"[splits] 留出形态: {', '.join(ood_arch)}")
    print(f"[splits] 训练形态: {', '.join(out['train_archetypes'])}")
    print(f"[splits] 写出 {args.out}")


if __name__ == "__main__":
    main()
