# Skid buffer on T4 (commit 03a33bd, run 2026-12-13)

Horizon sweep, 8192 lanes (4096 burst lanes checked): exact on 4096/4096 for
orig and retimed at L = 4, 8, 16, 32. No out-of-memory.

| lanes | biggest stall | checker | sim (buffered) | sim_nobuf | warm total | batching |
|---|---|---|---|---|---|---|
| 4096 | checker 48.3% (ceiling 1.89x) | 0.661 s | 0.382 s | 0.310 s | 1.402 s | already batched at M=723, no gain (verified) |
| 65536 | sim 46.7% (ceiling 1.82x) | 2.082 s (24.3%) | 3.997 s | 2.456 s | 8.900 s | withheld (c=0.00491, s=0.00063, residual 2.2%) |

Checker at 64K lanes: 2.87 s (38%) before the sampled reference -> 2.08 s (24%), 1.38x.
At 64K lanes the GPU is work-bound (launch cost s is ~13% of per-cycle cost c), so batching
cannot help; the remaining checker cost is the all-lane horizon + scoreboard check.
sim_nobuf cold run carries ~1.7-2.0 s one-time warm-up (first design on the GPU).
