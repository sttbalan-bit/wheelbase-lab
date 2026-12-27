# Phase 40 | Longer dispatch margin

Prespecify a 2.5 ms minimum dispatch margin for all checks and compare against Phase 39 and Linux on independent seeds 40001–40003. Keep Phase 39 workloads and trial counts. Require 130 of 144 injected queues moved correctly per seed, zero other moves, exactly one start per task, at least 35% lower mean than Linux, no more than 25% mean increase over Phase 39 and no more than 0.25 ms median overhead versus Linux on clear pairs. These are controlled synthetic tests. Reproduction elsewhere and broader workloads are still required.
