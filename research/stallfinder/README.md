# StallFinder queue experiments · Phases 35–42

**Experimental.** Can a coordinator rescue a waiting job when its partner finishes first? A third worker may help when separate queues are required. For interchangeable jobs, compare with a shared pool of the same capacity before adopting the extra coordination.

The test jobs use generated SQLite data and local socket pairs. Only pending jobs that can safely run on another worker are eligible. A cancellation must succeed before resubmission. A per-job guard handles ambiguous submission failures. This assumes one coordinator controls private futures in a single process. It offers no crash recovery or distributed exactly-once guarantee.

## Start here

Use a fresh checkout on Linux with Python 3.12 and at least two logical CPUs. The scripts use the standard library. Keep assertions enabled. From the repository root run

```bash
cd research/stallfinder/src
python check_research.py
python stream42.py
```

Phase 42 compares dedicated queues, a shared three-thread pool and a coordinator with a relief worker. Each configuration runs with generated delays and again with clean work. Compare wall time including final drain, CPU time and extra moves. A completed run can still fail its performance criteria.

## Reproduce individual experiments

| Phase | Script | Question |
|---|---|---|
| [35](src/plan.md) | `bench35.py` then `score35.py` | Does monitoring outperform two identical controls? |
| [36](src/plan36.md) | `queue36.py` | Can the learner tell a queue from slow work already running? |
| [37](src/plan37.md) | `queue37.py` | Does first completion reveal an unseen queue? |
| [38](src/plan38.md) | `queue38.py` and `stream38.py` | What changes when the coordinator waits for the remaining dispatch margin? |
| [39](src/plan39.md) | `stream39.py` | Should completion trigger a check during the pause? |
| [40](src/plan40.md) | `stream40.py` | Does a longer margin reduce extra moves? |
| [41](src/plan41.md) | `stream41.py` | Are batches faster after outstanding work finishes? |
| [42](src/plan42.md) | `stream42.py` | Does the benefit survive an equal-capacity comparison? |

Phase 35 creates a temporary competing process and changes CPU affinity within the benchmark. Other scripts intentionally block workers. Run on an idle test machine. Generated traces stay local. Repeating a queue or stream command replays existing JSON. Use a fresh working directory for independent measurements. Phase 35 requires an unused trials35 directory.

The isolated helper modules under src preserve the experiment interfaces. They do not change the installed Wheelbase package. This source snapshot contains no recorded runs, notebook or audit archive.
