"""留出集 v_pub 校准快评（带缓存）。

第一次调用会生成真 obs_v3 留出状态并缓存到 v7_heldout_cache.npz，
之后只做前向，几秒钟出结果。用于快速对比多个权重的价值头健康度。

用法：
  python eval_heldout.py models/a.pt models/b.pt ...
"""
import json
import os
import sys

import numpy as np
import torch

V6 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V6)
import swb_core  # noqa: E402
from eval_v6 import build_eval_specs, make_heur_teacher  # noqa: E402
from eval_v7_gate import BUNDLE, DECKS, OBS_V3_SIZE, value_calibration  # noqa: E402
from net_v7 import load_net_any  # noqa: E402

CACHE = os.path.join(V6, "v7_heldout_cache.npz")


def get_heldout(dev):
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return z["obs"], z["out"]
    swb_core.load_bundle(BUNDLE)
    decks = json.load(open(DECKS, encoding="utf-8"))["decks"]
    core = [d for d in decks if d.get("ladder_core")]
    seed = 20261212
    specs = build_eval_specs(core, 128, seed + 9)
    heur = make_heur_teacher(seed + 33, threads=8)
    res = swb_core.generate([tuple(s) for s in specs], [heur], threads=16, seed=seed + 5)
    n = int(res["n"])
    obs = np.asarray(res["obs_v3"], dtype=np.uint8).reshape(n, OBS_V3_SIZE)
    out = np.asarray(res["outcome"], dtype=np.float32)
    np.savez_compressed(CACHE, obs=obs, out=out)
    return obs, out


def main():
    swb_core.load_bundle(BUNDLE)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obs, out = get_heldout(dev)
    print(f"[heldout] n={obs.shape[0]} outcome std={out.std():.3f}", flush=True)
    rows = []
    for path in sys.argv[1:]:
        if not os.path.exists(path):
            print(f"[heldout] MISSING {path}", flush=True)
            continue
        net = load_net_any(path, dev)
        mse, mae = value_calibration(net, dev, obs, out)
        preds = []
        with torch.no_grad():
            for s in range(0, obs.shape[0], 4096):
                x = torch.from_numpy(obs[s:s + 4096]).to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, vp, _ = net.forward_actor(x)
                preds.append(vp.float().cpu().numpy())
        p = np.concatenate(preds)
        rows.append({"name": os.path.basename(path), "mse": round(mse, 4), "mae": round(mae, 4),
                     "pred_mean": round(float(p.mean()), 4), "pred_std": round(float(p.std()), 4)})
        print(f"[heldout] {os.path.basename(path):30s} mse={mse:.4f} mae={mae:.4f} "
              f"(pred std={p.std():.3f})", flush=True)
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
