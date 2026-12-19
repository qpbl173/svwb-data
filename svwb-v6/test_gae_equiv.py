"""一次性的 GAE 单循环等价性单测。

校验 compute_zero_sum_gae(..., rews_val=X) 返回的第三项，与单独调用
compute_zero_sum_gae(X, ..., rews_val=None) 的第二项逐元素一致（< 1e-6）。
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_v7_ppo import compute_zero_sum_gae  # noqa: E402

torch.manual_seed(0)
T, N = 64, 16
rews = torch.randn(T, N)
rews_val = torch.randn(T, N)
dones = (torch.rand(T, N) < 0.05).float()
dps = torch.randint(0, 2, (T, N)).to(torch.uint8)
vals = torch.randn(T, N) * 0.5
next_dp = torch.randint(0, 2, (N,)).to(torch.uint8)
next_val = torch.randn(N) * 0.5

ok = True
for tg in (False, True):
    a1, r1, rv1 = compute_zero_sum_gae(rews, dones, dps, vals, next_dp, next_val,
                                      0.998, 0.97, turn_gae=tg, rews_val=rews_val)
    a2, r2 = compute_zero_sum_gae(rews_val, dones, dps, vals, next_dp, next_val,
                                  0.998, 0.97, turn_gae=tg)
    a3, r3 = compute_zero_sum_gae(rews, dones, dps, vals, next_dp, next_val,
                                  0.998, 0.97, turn_gae=tg, rews_val=None)
    e1 = (rv1 - r2).abs().max().item()
    e2 = (r1 - r3).abs().max().item()
    e3 = (a1 - a3).abs().max().item()
    print(f"turn_gae={tg}: |ret_pair - ret_solo|max={e1:.3e} | ret_adv vs solo={e2:.3e} "
          f"| adv vs solo={e3:.3e} shape={tuple(rv1.shape)}")
    ok &= (e1 < 1e-6) and (e2 < 1e-6) and (e3 < 1e-6)
    ok &= tuple(rv1.shape) == (T, N)

print("GAE_EQUIV", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
