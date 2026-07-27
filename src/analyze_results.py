"""
Day 7 — Batch results analysis.

Takes the raw per-case output from run_day6_batch.py (falls back to
run_day5_batch.py's output if Day 6 hasn't been run yet) and turns it
into the actual deliverable this project's evaluation-focused thesis
needs: not just "N passed," but WHICH specific checks fail most often —
that's what tells you where to actually spend prompt-refinement effort,
rather than guessing.

Usage:
    python3 src/analyze_results.py
"""
import json
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


def load_results(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def compute_summary(results: list[dict]) -> dict:
    total = len(results)
    errors = [r for r in results if r.get("error")]
    non_error = [r for r in results if not r.get("error")]

    passed_ids = {r["case_id"] for r in non_error if r.get("final_status") == "passed_evaluation"}
    sent_to_human = [r for r in non_error if str(r.get("final_status", "")).startswith("sent_to_human")]

    passed = [r for r in non_error if r["case_id"] in passed_ids]
    passed_clean = [r for r in passed if r.get("retry_count", 0) == 0]
    passed_after_retry = [r for r in passed if r.get("retry_count", 0) > 0]

    retry_counts = [r.get("retry_count", 0) for r in non_error if r.get("retry_count") is not None]
    cases_needing_retry = [rc for rc in retry_counts if rc > 0]

    by_category = defaultdict(lambda: {"total": 0, "passed": 0})
    by_source = defaultdict(lambda: {"total": 0, "passed": 0})
    for r in non_error:
        cat = r.get("category", "unknown")
        src = r.get("data_source", "hand_authored")
        by_category[cat]["total"] += 1
        by_source[src]["total"] += 1
        if r["case_id"] in passed_ids:
            by_category[cat]["passed"] += 1
            by_source[src]["passed"] += 1

    # The actual point of this analysis: which SPECIFIC checks fail, not
    # just how many cases fail overall — this is what tells you where to
    # spend prompt-refinement effort.
    deterministic_failure_counts = Counter()
    judge_failure_counts = Counter()
    for r in non_error:
        eval_data = r.get("evaluation") or {}
        for check in eval_data.get("deterministic_checks", []):
            if not check.get("passed"):
                deterministic_failure_counts[check["check_id"]] += 1
        for check in eval_data.get("judge_checks", []):
            if not check.get("passed"):
                judge_failure_counts[check["check_id"]] += 1

    return {
        "total_cases": total,
        "hard_errors": len(errors),
        "passed_total": len(passed),
        "passed_clean_no_retry": len(passed_clean),
        "passed_after_retry": len(passed_after_retry),
        "sent_to_human_after_retries": len(sent_to_human),
        "pass_rate": len(passed) / total if total else 0,
        "avg_retries_all_cases": sum(retry_counts) / len(retry_counts) if retry_counts else 0,
        "avg_retries_among_cases_that_needed_one": (
            sum(cases_needing_retry) / len(cases_needing_retry) if cases_needing_retry else 0
        ),
        "by_category": dict(by_category),
        "by_data_source": dict(by_source),
        "deterministic_failure_counts": dict(deterministic_failure_counts),
        "judge_failure_counts": dict(judge_failure_counts),
        "error_case_ids": [r["case_id"] for r in errors],
    }


def print_summary(summary: dict):
    print("=" * 60)
    print("DAY 7 BATCH RESULTS SUMMARY")
    print("=" * 60)
    print(f"Total cases: {summary['total_cases']}")
    print(f"Hard errors (not evaluation failures — investigate separately): {summary['hard_errors']}")
    print(f"Passed (any path): {summary['passed_total']} ({summary['pass_rate']*100:.1f}%)")
    print(f"  - Passed clean, no retry needed: {summary['passed_clean_no_retry']}")
    print(f"  - Passed after 1+ retry (the loop actually fixed something): {summary['passed_after_retry']}")
    print(f"Sent to human review (exhausted retries, still failing): {summary['sent_to_human_after_retries']}")

    print(f"\nAverage retries (all non-error cases): {summary['avg_retries_all_cases']:.2f}")
    if summary["avg_retries_among_cases_that_needed_one"]:
        print(f"Average retries (among cases that needed >=1): "
              f"{summary['avg_retries_among_cases_that_needed_one']:.2f}")

    print("\n--- Pass rate by category ---")
    for cat, stats in summary["by_category"].items():
        rate = stats["passed"] / stats["total"] * 100 if stats["total"] else 0
        print(f"  {cat}: {stats['passed']}/{stats['total']} ({rate:.1f}%)")

    print("\n--- Pass rate by data source ---")
    for src, stats in summary["by_data_source"].items():
        rate = stats["passed"] / stats["total"] * 100 if stats["total"] else 0
        print(f"  {src}: {stats['passed']}/{stats['total']} ({rate:.1f}%)")

    print("\n--- Deterministic check failures (Layer 1) — the actual prompt-refinement targets ---")
    if summary["deterministic_failure_counts"]:
        for check_id, count in sorted(summary["deterministic_failure_counts"].items()):
            print(f"  {check_id}: failed {count} time(s)")
    else:
        print("  None — every case that reached evaluation passed all Layer 1 checks.")

    print("\n--- Judge check failures (Layer 2) ---")
    if summary["judge_failure_counts"]:
        for check_id, count in sorted(summary["judge_failure_counts"].items()):
            print(f"  {check_id}: failed {count} time(s)")
    else:
        print("  None (or Layer 1 failures meant Layer 2 never ran for those cases).")

    if summary["error_case_ids"]:
        print(f"\n--- Hard error cases (NOT evaluation failures — a node crashed; investigate these first) ---")
        for cid in summary["error_case_ids"]:
            print(f"  {cid}")


def export_csv(results: list[dict], out_path: Path):
    rows = []
    for r in results:
        eval_data = r.get("evaluation") or {}
        failed_det = [c["check_id"] for c in eval_data.get("deterministic_checks", []) if not c.get("passed")]
        failed_judge = [c["check_id"] for c in eval_data.get("judge_checks", []) if not c.get("passed")]
        rows.append({
            "case_id": r.get("case_id"),
            "category": r.get("category"),
            "data_source": r.get("data_source", "hand_authored"),
            "final_status": r.get("final_status"),
            "retry_count": r.get("retry_count"),
            "overall_passed": eval_data.get("overall_passed"),
            "deterministic_passed": eval_data.get("deterministic_passed"),
            "judge_passed": eval_data.get("judge_passed"),
            "failed_deterministic_checks": ";".join(failed_det),
            "failed_judge_checks": ";".join(failed_judge),
            "hard_error": r.get("error") or "",
        })
    fieldnames = list(rows[0].keys()) if rows else [
        "case_id", "category", "data_source", "final_status", "retry_count",
        "overall_passed", "deterministic_passed", "judge_passed",
        "failed_deterministic_checks", "failed_judge_checks", "hard_error",
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    input_path = DATA_DIR / "day6_graph_results.json"
    if not input_path.exists():
        input_path = DATA_DIR / "day5_evaluation_results.json"
        if input_path.exists():
            print("Note: day6_graph_results.json not found, falling back to Day 5's "
                  "results (no retry loop in that run — retry_count will be absent).\n")
    if not input_path.exists():
        print("No batch results found. Run src/run_day6_batch.py first.")
        sys.exit(1)

    print(f"Analyzing: {input_path}\n")
    results = load_results(input_path)
    summary = compute_summary(results)
    print_summary(summary)

    csv_path = DATA_DIR / "day7_results_table.csv"
    export_csv(results, csv_path)
    print(f"\nCSV exported: {csv_path}")
    print("\nNext step: open that CSV and the printed failure-category breakdown above.")
    print("Whichever check_id fails most often is where prompt refinement should focus —")
    print("not a guess, the actual observed pattern from this run.")


if __name__ == "__main__":
    main()
