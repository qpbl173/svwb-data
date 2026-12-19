# -*- coding: utf-8 -*-
"""Stage 3 第一拍：跳过阶段 A，只在 v8_init 上跑阶段 B（仅换牌头）→ models/v8_warmstart.pt

严格只解冻 `mull_card_head.`，主干 bit-level 零扰动。
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

V6 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V6)

import swb_core  # noqa: E402
from distill_v8 import (  # noqa: E402
    BUNDLE, CHOICE_OFFSET, INIT_CKPT, MULL_NPZ, N_MULL_MASK, _freeze_except, _masked_logits, _mull_eval,
)
from net_v7 import load_net_any  # noqa: E402
from net_v8 import V8_ARCH  # noqa: E402

OUT = os.path.join(V6, "models", "v8_warmstart.pt")


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    swb_core.load_bundle(BUNDLE)
    use_bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()

    mull = np.load(MULL_NPZ)
    n_m = int(mull["obs_v3"].shape[0])
    perm = np.random.RandomState(2026 + 99).permutation(n_m)
    n_val = max(1, min(max(800, n_m // 10), n_m // 4))
    idx_val, idx_tr = perm[:n_val], perm[n_val:]

    net = load_net_any(INIT_CKPT, dev)
    net.res_drop_p = 0.0
    net.train()
    _freeze_except(net, ("mull_card_head.",))
    params = [p for p in net.parameters() if p.requires_grad]
    print(f"[warmstart] init={os.path.basename(INIT_CKPT)} 起手 {n_m}（训 {len(idx_tr)} / 验 {len(idx_val)}）"
          f" 可训练参数 {sum(p.numel() for p in params):,}", flush=True)

    ep_b, bs_b, lr_b, lr_bmin = 10, 256, 1e-3, 1e-4
    opt = torch.optim.AdamW(params, lr=lr_b, weight_decay=1e-4)
    steps = max(1, len(idx_tr) // bs_b)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps * ep_b, eta_min=lr_bmin)

    for ep in range(ep_b):
        order = idx_tr[np.random.RandomState(7 + ep).permutation(len(idx_tr))]
        agg = {k: 0.0 for k in ("loss", "kl", "ce")}
        nb = 0
        for s in range(0, len(order) - bs_b + 1, bs_b):
            idx = order[s: s + bs_b]
            mo = torch.from_numpy(mull["obs_v3"][idx]).float().to(dev)
            mlg = torch.from_numpy(mull["legal"][idx]).float().to(dev)
            mq = torch.from_numpy(mull["q_mull"][idx]).float().to(dev)
            mb = torch.from_numpy(mull["best_mask"][idx].astype(np.int64)).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                mlogits, _, _ = net.forward_actor(mo)
            sl = mlogits.float()[:, CHOICE_OFFSET: CHOICE_OFFSET + N_MULL_MASK]
            sl = _masked_logits(sl, mlg[:, CHOICE_OFFSET: CHOICE_OFFSET + N_MULL_MASK])
            mt = torch.softmax(mq / 0.04, dim=-1)
            mkl = -(mt * torch.log_softmax(sl, dim=-1)).sum(-1).mean()
            mce = F.cross_entropy(sl, mb)
            loss = mkl + 0.3 * mce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            nb += 1
            agg["loss"] += float(loss.detach())
            agg["kl"] += float(mkl.detach())
            agg["ce"] += float(mce.detach())
        ev = _mull_eval(net, mull, idx_val, dev)
        r = ev["all"]
        print(f"[warmstart] ep{ep} {nb} step 均值 " + " ".join(f"{k}={agg[k]/max(nb,1):.4f}" for k in agg)
              + f" | 验证 Top-1 {r[0]:.3f} Top-3 {r[1]:.3f} regret {r[2]:.4f}", flush=True)

    ev = _mull_eval(net, mull, idx_val, dev)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(True)
    torch.save({"model": net.state_dict(), "arch": V8_ARCH, "card_id_table": net.card_id_table,
                "train": {"stage": "warmstart_mull_only", "init": os.path.basename(INIT_CKPT),
                          "openings": n_m, "train": int(len(idx_tr)), "val": int(len(idx_val)),
                          "epochs": ep_b, "batch": bs_b, "lr": "1e-3->1e-4",
                          "keep": ["mull_card_head."],
                          "split": {k: [round(v[0], 4), round(v[1], 4), round(v[2], 4), v[3]]
                                    for k, v in ev.items()}}},
               OUT)
    r = ev["all"]
    print(f"[warmstart] 保存 {OUT}（Top-1 {r[0]:.3f} / Top-3 {r[1]:.3f} / regret {r[2]:.4f}）", flush=True)


if __name__ == "__main__":
    main()
