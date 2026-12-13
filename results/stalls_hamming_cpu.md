# Stall finder report

Biggest stall: synth (45.1%, ceiling 1.82x).
Batching sim: no recommendation (no-response).

Warm total 1.399 s, unstaged 0.0%, timer overhead 2.5 us

| stage | warm median s | spread s | share % | cold s | one-time s | flags |
|---|---|---|---|---|---|---|
| checker | 0.001 | 0.000 | 0.1 | 0.001 | 0.000 |  |
| setup | 0.001 | 0.000 | 0.1 | 0.003 | 0.002 |  |
| sim | 0.477 | 0.034 | 34.1 | 0.473 | -0.004 |  |
| stimulus | 0.290 | 0.042 | 20.7 | 0.302 | 0.012 |  |
| synth | 0.630 | 0.066 | 45.1 | 0.653 | 0.023 |  |

Ties: setup ~ checker

Loop sim: status no-response, c=0.003548, s=-4.881e-05, residual 1.0%

