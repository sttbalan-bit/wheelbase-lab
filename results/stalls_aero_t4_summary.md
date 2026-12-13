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

## Re-run after the report fixes (user run)
- 48x128: verified, rec M 16 (all cases), predicted 11.96x whole-test, held-out 1.0%.
- 192x512: verified, rec M 2, predicted 1.06x, held-out 1.3%.
- Measured curve (tools/aero_u_fit.py, 48 cases, 150 steps), ms per case:
  M1 129.1, M2 64.1, M3 43.8, M4 32.5, M6 21.4, M8 16.2, M12 10.8, M16 9.0, M24 8.7, M48 8.5.
  Pure 1/M (launch-bound) up to M~12-16, then flat: the GPU saturates (a knee, not a U).
  Measured gain M16 vs M1 14.3x (prediction 11.96x: conservative); best measured M48 15.3x.
- Formula: 2-term fit on M = 1, 2, 16 predicts held-out M 3-12 within 5%, but misses M24/M48 by
  -31%/-61% (extrapolating past the swept range). The k*M fit goes negative-c here (rejected by the
  tool's c > 0 rule). Rule added: recommended M is capped at the largest measured M.
