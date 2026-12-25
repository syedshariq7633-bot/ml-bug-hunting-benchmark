"""Repository-level integrity tests verifying every self-contained ML benchmark task."""

from __future__ import annotations

from ml_bug_bench.runner import discover_tasks

REQUIRED_FILES = [
    "README.md",
    "Dockerfile",
    "requirements.txt",
    "generate_data.py",
    "data/dataset.csv",
    "starter/pipeline.py",
    "solution/pipeline.py",
    "tests/test_grader.py",
]


def test_all_eight_tasks_are_self_contained_and_complete() -> None:
    tasks = discover_tasks()
    assert len(tasks) == 8, f"Expected 8 tasks, found {len(tasks)}"

    for task_dir in tasks:
        for rel_path in REQUIRED_FILES:
            full = task_dir / rel_path
            assert full.exists(), f"Task `{task_dir.name}` is missing required file `{rel_path}`"
            assert full.stat().st_size > 0, f"Task `{task_dir.name}` has empty file `{rel_path}`"
