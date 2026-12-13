# Stall finder report

Biggest stall: synth (70.3%, ceiling 3.33x).
Batching sim: already batched at M=65 (>= recommended M), no gain (verified).

Warm total 0.781 s, unstaged 0.5%, timer overhead 2.5 us

| stage | warm median s | spread s | share % | cold s | one-time s | flags |
|---|---|---|---|---|---|---|
| checker | 0.025 | 0.002 | 3.2 | 0.028 | 0.003 |  |
| setup | 0.006 | 0.001 | 0.7 | 0.011 | 0.005 |  |
| sim | 0.201 | 0.013 | 25.8 | 0.201 | 0.000 |  |
| synth | 0.547 | 0.054 | 70.3 | 0.561 | 0.014 |  |

Loop sim: status verified, c=0.002861, s=0.0003125, residual 1.2%

