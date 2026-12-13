# Stall finder report

Biggest stall: sim (58.6%, ceiling 2.40x).
Batching sim: already batched at M=723 (>= recommended M), no gain (verified).

Warm total 8.198 s, unstaged 0.5%, timer overhead 2.5 us

| stage | warm median s | spread s | share % | cold s | one-time s | flags |
|---|---|---|---|---|---|---|
| checker | 0.456 | 0.029 | 5.6 | 0.435 | -0.021 |  |
| compile | 0.002 | 0.000 | 0.0 | 0.002 | 0.000 |  |
| setup | 0.001 | 0.000 | 0.0 | 0.001 | -0.000 |  |
| setup_sim_nobuf | 0.001 | 0.000 | 0.0 | 0.003 | 0.002 |  |
| sim | 4.782 | 0.346 | 58.6 | 4.801 | 0.019 |  |
| sim_nobuf | 2.911 | 0.101 | 35.7 | 2.948 | 0.037 |  |
| stimulus | 0.003 | 0.002 | 0.0 | 0.005 | 0.002 |  |
| synth | 0.000 | 0.000 | 0.0 | 0.000 | -0.000 |  |

Ties: stimulus ~ compile; compile ~ setup; setup ~ setup_sim_nobuf

Loop sim: status verified, c=0.00636, s=0.0007709, residual 2.5%

