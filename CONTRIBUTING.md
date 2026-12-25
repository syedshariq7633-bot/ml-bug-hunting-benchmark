# Contributing to ML Bug-Hunting Benchmark Suite

We welcome new high-signal ML bug-hunting tasks and grader hardening improvements!

## Task Design Standards
Every new task under `tasks/task_XX_<slug>/` MUST include:
1. `README.md` describing the domain, observed production failure symptom, and exact acceptance criteria (without giving away the full code fix).
2. `Dockerfile` and pinned `requirements.txt` so the task runs cleanly in an isolated container.
3. `generate_data.py` + deterministic `data/dataset.csv` with realistic signal, noise, and structural pitfalls.
4. `starter/pipeline.py` containing a realistic, non-trivial ML engineering bug.
5. `solution/pipeline.py` implementing a clean, idiomatic, reproducible fix.
6. `tests/test_grader.py` with **objective, behavioral/invariance tests** (e.g., canary data mutation checks, fold-index disjointness assertions, cross-process bit-for-bit determinism) rather than brittle AST/string matching.

## Verification Checklist
```bash
ruff check src tasks tests
ruff format --check src tasks tests
python -m ml_bug_bench.runner --verify-dual
```
Both invariants must hold:
- **Broken starter FAILS** its grader.
- **Reference solution PASSES** its grader.
