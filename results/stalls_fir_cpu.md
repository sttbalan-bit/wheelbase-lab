# Stall finder report

Biggest stall: sim (51.4%, ceiling 2.06x).
Batching sim: no recommendation (no-response).

Warm total 4.603 s, unstaged 0.0%, timer overhead 2.5 us

| stage | warm median s | spread s | share % | cold s | one-time s | flags |
|---|---|---|---|---|---|---|
| checker | 0.013 | 0.001 | 0.3 | 0.012 | -0.001 |  |
| setup | 0.004 | 0.002 | 0.1 | 0.006 | 0.002 |  |
| sim | 2.367 | 0.443 | 51.4 | 2.285 | -0.082 |  |
| stimulus | 0.011 | 0.004 | 0.2 | 0.011 | 0.001 |  |
| synth | 2.208 | 0.274 | 48.0 | 2.295 | 0.087 |  |

Ties: sim ~ synth; checker ~ stimulus

Loop sim: status no-response, c=0.01654, s=0.000608, residual 1.7%

