"""带卡组标签的留出集（同 eval_heldout 口径），并按「是否触及 OOD 形态」切片算 MSE。"""
import json
import os
import sys

import numpy as np
import torch

V6 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V6)
import swb_core  # noqa: E402
from eval_v6 import build_eval_specs, make_heur_teacher  # noqa: E402
from eval_v7_gate import BUNDLE, DECKS  # noqa: E402
from net_v7 import load_net_any  # noqa: E402

LAB = os.path.join(V6, "v8_heldout_labelled.npz")


def build():
    swb_core.load_bundle(BUNDLE)
    decks = json.load(open(DECKS, encoding="utf-8"))["decks"]
    core = [d for d in decks if d.get("ladder_core")]
    ood_ids = set(json.load(open(os.path.join(V6, "splits_v8.json"), encoding="utf-8"))["ood_deck_ids"])
    seed = 20261212
    specs = build_eval_specs(core, 128, seed + 9)
    heur = make_heur_teacher(seed + 33, threads=8)
    res = swb_core.generate([tuple(s) for s in specs], [heur], threads=16, seed=seed + 5)
    n = int(res["n"])
    obs = np.asarray(res["obs_v3"], dtype=np.uint8).reshape(n, 1024)
    out = np.asarray(res["outcome"], dtype=np.float32)
    g = np.asarray(res["game"], dtype=np.int64)
    cards_by_deck = {d["id"]: list(d["card_ids"]) for d in core}
    ood_card_sets = [set(cards_by_deck[i]) for i in ood_ids if i in cards_by_deck]
    ood_mask = np.zeros(n, dtype=bool)
    for i in range(n):
        sa = specs[int(g[i])]
        ca, cb = list(sa[0]), list(sa[2])
        for s in ood_card_sets:
            if set(ca) == s or set(cb) == s:
                ood_mask[i] = True
                break
    np.savez_compressed(LAB, obs=obs, out=out, ood=ood_mask)
    print(f"[labelled] n={n} OOD 触及 {int(ood_mask.sum())} / 干净 {int((~ood_mask).sum())}", flush=True)
    return obs, out, ood_mask


def main():
    if os.path.exists(LAB):
        z = np.load(LAB)
        obs, out, ood_mask = z["obs"], z["out"], z["ood"]
    else:
        obs, out, ood_mask = build()
    print(f"[slice] 全量 n={len(out)}；OOD 触及 {int(ood_mask.sum())}，干净 {int((~ood_mask).sum())}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in sys.argv[1:]:
        net = load_net_any(path, dev)
        preds = []
        with torch.no_grad():
            for s in range(0, obs.shape[0], 4096):
                x = torch.from_numpy(obs[s: s + 4096]).float().to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, vp, _ = net.forward_actor(x)
                preds.append(vp.float().cpu().numpy())
        p = np.concatenate(preds)
        for tag, sel in (("全量", np.ones_like(ood_mask, dtype=bool)), ("剔除OOD形态", ~ood_mask)):
            mse = float(((p[sel] - out[sel]) ** 2).mean())
            mae = float(np.abs(p[sel] - out[sel]).mean())
            print(f"[slice] {os.path.basename(path):26s} {tag:12s} n={int(sel.sum()):5d} "
                  f"MSE={mse:.4f} MAE={mae:.4f} pred_std={p[sel].std():.3f}", flush=True)


if __name__ == "__main__":
    main()
