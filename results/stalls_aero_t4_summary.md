# Stall finder on the airflow LBM test, Colab T4 (user run, 2026-12-13)

Self-check: lift -0.0470..0.0470, mass drift 9.3e-4, batched vs one-at-a-time diff 1.1e-6.

| grid | per case at M=1 | c (work/case) | s (launch/case) | N_rec | held-out | as printed | corrected |
|---|---|---|---|---|---|---|---|
| 48x128 | 0.51 s | 0.0164 s | 0.495 s | 30.1 | 7.3% (M=4) | rec M 272, -41.72x (bug) | rec M 16 (all cases), ~10.8x whole-test |
| 192x512 | 0.55 s | 0.491 s | 0.058 s | 0.12 | 1.0% | rec M 2, 1.06x | same |

Read: small grid is launch-bound on the GPU (N_rec 30: 97% of per-case time is per-step launch cost);
batching all 16 angles into one tensor is predicted ~10.8x faster. Large grid saturates the GPU
(N_rec 0.12), so batching gains ~6%. No U-shape on the T4 (k term not triggered), unlike CPU.
Bugs found by this run and fixed: recommended M not capped at the loop's cycles; whole-test gain
computed model-vs-model went negative when the model overshot the measured loop time (now the
measured loop seconds are scaled by the model ratio). Corrected numbers computed by hand from the
printed c, s and loop seconds; confirm with a re-run.
