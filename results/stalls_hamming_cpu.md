# Stall finder report

Biggest stall: sim (57.2%, ceiling 2.34x).
Batching sim: no recommendation (no-response).

Warm total 0.903 s, unstaged -0.0%, timer overhead 2.4 us

| stage | warm median s | spread s | share % | cold s | one-time s | flags |
|---|---|---|---|---|---|---|
| checker | 0.001 | 0.001 | 0.1 | 0.001 | -0.000 |  |
| compile | 0.019 | 0.068 | 2.1 | 0.022 | 0.003 |  |
| setup | 0.001 | 0.001 | 0.1 | 0.003 | 0.002 |  |
| sim | 0.517 | 0.024 | 57.2 | 0.503 | -0.014 |  |
| stimulus | 0.365 | 0.022 | 40.4 | 0.309 | -0.056 |  |
| synth | 0.000 | 0.000 | 0.0 | 0.000 | -0.000 |  |

Ties: compile ~ setup; setup ~ checker

Loop sim: status no-response, c=0.003856, s=-0.0001203, residual 1.1%

