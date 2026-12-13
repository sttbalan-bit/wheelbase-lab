# Stall finder report

Biggest stall: sim (60.0%, ceiling 2.50x).
Batching sim: already batched at M=722 (>= recommended M), no gain (verified).

Warm total 7.257 s, unstaged -0.0%, timer overhead 2.5 us

| stage | warm median s | spread s | share % | cold s | one-time s | flags |
|---|---|---|---|---|---|---|
| checker | 0.380 | 0.055 | 5.2 | 0.361 | -0.018 |  |
| compile | 0.002 | 0.000 | 0.0 | 0.002 | 0.000 |  |
| setup | 0.002 | 0.000 | 0.0 | 0.004 | 0.002 |  |
| setup_sim_nobuf | 0.001 | 0.001 | 0.0 | 0.001 | 0.000 |  |
| sim | 4.356 | 0.367 | 60.0 | 4.363 | 0.006 |  |
| sim_nobuf | 2.513 | 0.037 | 34.6 | 2.595 | 0.082 |  |
| stimulus | 0.006 | 0.001 | 0.1 | 0.011 | 0.005 |  |
| synth | 0.000 | 0.000 | 0.0 | 0.000 | -0.000 |  |

Ties: setup ~ setup_sim_nobuf

Loop sim: status verified, c=0.006657, s=0.000479, residual 4.0%

