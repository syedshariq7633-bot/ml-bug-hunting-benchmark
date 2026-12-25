"""Unified Benchmark Orchestrator CLI (`ml-bench`) for grading starter & solution targets.

Capabilities:
- `--generate-data`: deterministically generates CSV datasets for all 8 tasks.
- `--target starter|solution`: runs each task's isolated pytest grader against the selected target.
- `--verify-dual`: enforces both benchmark invariants:
    1. Every broken starter MUST FAIL its objective grader (0/N pass).
    2. Every reference solution MUST PASS its objective grader (N/N pass).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_ROOT = REPO_ROOT / "tasks"

TASK_METADATA: dict[str, dict[str, str]] = {
    "task_01_preprocessing_leakage": {
        "bug_class": "Target & Preprocessing Leakage Before Split",
        "stack": "scikit-learn",
        "difficulty": "Medium",
    },
    "task_02_timeseries_cv_leakage": {
        "bug_class": "Random KFold + Non-Causal Rolling Window on Time Series",
        "stack": "LightGBM + scikit-learn",
        "difficulty": "Medium-Hard",
    },
    "task_03_grouped_cv_entity_leakage": {
        "bug_class": "Random StratifiedKFold Entity Leakage (Patients)",
        "stack": "XGBoost + scikit-learn",
        "difficulty": "Medium-Hard",
    },
    "task_04_imbalance_accuracy_trap": {
        "bug_class": "Class-Imbalance Accuracy Paradox & Threshold Trap",
        "stack": "LightGBM + scikit-learn",
        "difficulty": "Medium",
    },
    "task_05_nondeterministic_gbdt_seeds": {
        "bug_class": "Non-Deterministic Seeds, Threads & PYTHONHASHSEED Drift",
        "stack": "XGBoost + LightGBM",
        "difficulty": "Medium",
    },
    "task_06_smote_oversampling_leakage": {
        "bug_class": "SMOTE Minority Oversampling Before CV Split",
        "stack": "XGBoost + scikit-learn",
        "difficulty": "Hard",
    },
    "task_07_early_stopping_test_leakage": {
        "bug_class": "Early Stopping & Model Selection Directly on Test Set",
        "stack": "XGBoost + scikit-learn",
        "difficulty": "Medium-Hard",
    },
    "task_08_missing_value_and_category_drift": {
        "bug_class": "Stateless get_dummies Drift, Unseen Categories & MNAR NaNs",
        "stack": "LightGBM + scikit-learn",
        "difficulty": "Medium-Hard",
    },
}


@dataclass
class TaskGradeResult:
    task_id: str
    target: str
    passed: bool
    exit_code: int
    duration_s: float
    summary_line: str
    bug_class: str
    stack: str
    difficulty: str


def discover_tasks(tasks_root: Path = TASKS_ROOT) -> list[Path]:
    return sorted(p for p in tasks_root.iterdir() if p.is_dir() and p.name.startswith("task_"))


def generate_all_datasets(tasks: list[Path]) -> None:
    for task_dir in tasks:
        gen_script = task_dir / "generate_data.py"
        if not gen_script.exists():
            raise FileNotFoundError(f"Missing dataset generator: {gen_script}")
        proc = subprocess.run(
            [sys.executable, str(gen_script)],
            cwd=str(task_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"[{task_dir.name}] {proc.stdout.strip()}")


def grade_task(task_dir: Path, target: str) -> TaskGradeResult:
    meta = TASK_METADATA.get(
        task_dir.name,
        {"bug_class": "ML Engineering Bug", "stack": "Python", "difficulty": "Medium"},
    )
    env = {**os.environ, "BENCH_TARGET": target}
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_grader.py"],
        cwd=str(task_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    duration = round(time.perf_counter() - t0, 2)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    summary = (
        lines[-1]
        if lines
        else (proc.stderr.strip().splitlines()[-1] if proc.stderr else "no output")
    )

    return TaskGradeResult(
        task_id=task_dir.name,
        target=target,
        passed=(proc.returncode == 0),
        exit_code=proc.returncode,
        duration_s=duration,
        summary_line=summary,
        bug_class=meta["bug_class"],
        stack=meta["stack"],
        difficulty=meta["difficulty"],
    )


def render_markdown_report(
    starter_results: list[TaskGradeResult] | None,
    solution_results: list[TaskGradeResult] | None,
) -> str:
    lines = ["# ML Bug-Hunting Benchmark — Verification Report", ""]
    if starter_results and solution_results:
        starter_pass = sum(1 for r in starter_results if r.passed)
        sol_pass = sum(1 for r in solution_results if r.passed)
        total = len(solution_results)
        lines.extend(
            [
                f"- **Broken Starter Pass Rate:** `{starter_pass}/{total}` (Expected: `0/{total}` — every planted bug caught)",
                f"- **Reference Solution Pass Rate:** `{sol_pass}/{total}` (Expected: `{total}/{total}` — every reference fix passes)",
                "",
                "| Task | Bug Class | Stack | Starter (Expected FAIL) | Solution (Expected PASS) | Sol Time |",
                "| :--- | :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for st, so in zip(starter_results, solution_results, strict=True):
            st_badge = "PASS (BUG MISSED!)" if st.passed else "FAIL (Caught)"
            so_badge = "PASS" if so.passed else "FAIL"
            lines.append(
                f"| `{so.task_id}` | {so.bug_class} | {so.stack} | {st_badge} | **{so_badge}** | {so.duration_s:.2f}s |"
            )
    else:
        active = solution_results or starter_results or []
        label = active[0].target if active else "unknown"
        passed = sum(1 for r in active if r.passed)
        lines.extend(
            [
                f"- **Target:** `{label}`",
                f"- **Passed:** `{passed}/{len(active)}`",
                "",
                "| Task | Bug Class | Stack | Status | Time | Summary |",
                "| :--- | :--- | :--- | :---: | :---: | :--- |",
            ]
        )
        for r in active:
            status = "PASS" if r.passed else "FAIL"
            lines.append(
                f"| `{r.task_id}` | {r.bug_class} | {r.stack} | **{status}** | {r.duration_s:.2f}s | `{r.summary_line}` |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ML Bug-Hunting Benchmark Suite graders.")
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Generate/refresh deterministic datasets for all tasks.",
    )
    parser.add_argument(
        "--target",
        choices=["starter", "solution"],
        default=None,
        help="Run all task graders against a single target.",
    )
    parser.add_argument(
        "--verify-dual",
        action="store_true",
        help="Enforce dual benchmark invariant: all starters FAIL and all solutions PASS.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write JSON and Markdown verification reports.",
    )
    args = parser.parse_args()

    tasks = discover_tasks()
    if args.generate_data:
        generate_all_datasets(tasks)
        if not args.target and not args.verify_dual:
            return

    starter_results: list[TaskGradeResult] | None = None
    solution_results: list[TaskGradeResult] | None = None

    if args.verify_dual:
        starter_results = [grade_task(t, "starter") for t in tasks]
        solution_results = [grade_task(t, "solution") for t in tasks]
    elif args.target == "starter":
        starter_results = [grade_task(t, "starter") for t in tasks]
    else:
        solution_results = [grade_task(t, "solution") for t in tasks]

    md = render_markdown_report(starter_results, solution_results)
    print(md)

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "starter": [asdict(r) for r in starter_results] if starter_results else None,
            "solution": [asdict(r) for r in solution_results] if solution_results else None,
        }
        (args.output_dir / "benchmark_report.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        (args.output_dir / "benchmark_report.md").write_text(md, encoding="utf-8")

    if args.verify_dual:
        assert starter_results is not None and solution_results is not None
        unexpected_starter_passes = [r.task_id for r in starter_results if r.passed]
        failed_solutions = [r.task_id for r in solution_results if not r.passed]
        if unexpected_starter_passes or failed_solutions:
            if unexpected_starter_passes:
                print(
                    f"ERROR: Broken starter unexpectedly PASSED: {unexpected_starter_passes}",
                    file=sys.stderr,
                )
            if failed_solutions:
                print(f"ERROR: Reference solution FAILED: {failed_solutions}", file=sys.stderr)
            sys.exit(1)
    elif (
        args.target == "solution"
        and solution_results
        and not all(r.passed for r in solution_results)
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
