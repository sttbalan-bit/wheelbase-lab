# Stall finder report

Biggest stall: synth (71.3%, ceiling 3.51x).
Batching sim: predicted 0.99x whole-test, held-out error 6.2% (verified).

Warm total 0.798 s, unstaged -0.3%, timer overhead 0.0000 s

| stage | warm median s | spread s | share % | cold s | one-time s | flags |
|---|---|---|---|---|---|---|
| checker | 0.022 | 0.002 | 2.8 | 0.031 | 0.009 |  |
| setup | 0.006 | 0.001 | 0.7 | 0.079 | 0.073 |  |
| sim | 0.202 | 0.009 | 25.2 | 0.222 | 0.020 |  |
| synth | 0.571 | 0.177 | 71.3 | 3.015 | 2.445 |  |

Loop sim: status verified, c=0.002913, s=0.0002714, residual 2.0%, recommended M 1

