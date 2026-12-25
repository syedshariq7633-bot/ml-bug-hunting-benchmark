## Summary
<!-- Describe the task, grader enhancement, or bug fix in this PR. -->

## Verification Checklist
- [ ] `ruff check src tasks tests` and `ruff format --check src tasks tests` pass
- [ ] `pytest tests/test_suite_integrity.py` passes
- [ ] `python -m ml_bug_bench.runner --verify-dual` confirms **0/N broken starters pass** and **N/N reference solutions pass**
