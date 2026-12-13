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
