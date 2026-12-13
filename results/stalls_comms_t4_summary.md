# Stall finder on gysim comms blocks, Colab T4 (user run, 2026-12-13)

| block | lanes | biggest stall | sim share | batching | sim cold one-time s |
|---|---|---|---|---|---|
| Hamming | 4096 | stimulus 56.9% | 9.8% | withheld (held-out > 15%) | 1.67 |
| Hamming | 65536 | stimulus 93.8% (13.3 s) | 2.7% | already batched M=128, verified | 1.68 |
| scrambler | 4096 | synth 59.6% | 21.9% | withheld (residual 11.3%) | 1.68 |
| scrambler | 65536 | checker 47.3% | 11.0% | already batched M=129, verified | 2.70 |
| FIR | 4096 | synth 85.3% | 12.2% | already batched M=129, verified | 1.80 |
| FIR | 65536 | synth 53.6% | 15.9% | no-response | 1.77 |

Read: on the GPU the sim loop is only 3-22% of warm time; batching it further gains nothing.
The stalls are the test bench around it: stimulus generation (Hamming, CPU-side torch, up to 16x
ceiling), synth (FIR), the Python reference checker (scrambler at 64K lanes), and a ~1.7 s
one-time CUDA/JIT start in the first sim call.
Full per-stage tables were pasted in the session; this file keeps the summary.

## After moving stimulus (Hamming, scrambler) and the scrambler checker onto the GPU (user re-run)

| block | lanes | warm total before -> after | speed-up | stage fixed | biggest stall now |
|---|---|---|---|---|---|
| Hamming | 65536 | 14.182 s -> 1.151 s | 12.3x | stimulus 13.310 -> 0.202 s | synth 39% |
| Hamming | 4096 | 1.354 s -> 0.629 s | 2.15x | stimulus 0.768 -> 0.013 s | synth 74% |
| scrambler | 65536 | 1.846 s -> 0.620 s | 2.98x | checker 0.877 -> 0.099 s, stimulus 0.397 -> 0.003 s | synth 51% |
| scrambler | 4096 | 0.517 s -> 0.441 s | 1.17x | checker 0.069 -> 0.016 s | synth 71% |

Same checks pass (same digests and asserts). The fix ceilings the stall finder printed before were
16.26x (Hamming 64K stimulus) and 1.90x (scrambler 64K checker); measured 12.3x and 2.98x (the
scrambler gained from the stimulus too). Next stall everywhere: synth (~0.3-0.45 s, repeated every run).
