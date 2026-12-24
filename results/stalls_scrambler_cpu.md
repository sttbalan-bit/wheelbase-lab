# Stall finder report

Biggest stall: synth (61.0%, ceiling 2.57x).
Batching sim: already batched at M=129 (>= recommended M), no gain (verified).

Warm total 0.890 s, unstaged -0.1%, timer overhead 2.5 us

| stage | warm median s | spread s | share % | cold s | one-time s | flags |
|---|---|---|---|---|---|---|
| checker | 0.106 | 0.002 | 11.9 | 0.110 | 0.003 |  |
| setup | 0.001 | 0.000 | 0.1 | 0.003 | 0.002 |  |
| sim | 0.226 | 0.011 | 25.4 | 0.241 | 0.015 |  |
| stimulus | 0.014 | 0.003 | 1.6 | 0.016 | 0.001 |  |
| synth | 0.544 | 0.094 | 61.0 | 0.548 | 0.005 |  |

Loop sim: status verified, c=0.001644, s=0.0006776, residual 6.4%

