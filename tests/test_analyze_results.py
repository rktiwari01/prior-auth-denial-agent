"""
Tests for analyze_results.py's stats computation, using a small synthetic
dataset with KNOWN correct answers — not real batch output, since the
point is verifying the arithmetic/logic is right, independent of whatever
a live run happens to produce.
"""
import sys
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from analyze_results import compute_summary, export_csv


def _case(case_id, category="lumbar_mri", data_source="hand_authored",
          final_status="passed_evaluation", retry_count=0,
          det_failures=None, judge_failures=None, error=None,
          overall_passed=None, deterministic_passed=None, judge_passed=None):
    """Build one synthetic case result, shaped like a real day6_graph_results.json entry."""
    if error:
        return {"case_id": case_id, "error": error}

    det_failures = det_failures or []
    judge_failures = judge_failures or []
    deterministic_checks = [
        {"check_id": cid, "check_name": cid, "passed": cid not in det_failures, "detail": ""}
        for cid in ["D1", "D2", "D3", "D4", "D5"]
    ]
    judge_checks = [
        {"check_id": cid, "check_name": cid, "passed": cid not in judge_failures, "reasoning": ""}
        for cid in ["J1", "J2", "J3"]
    ] if not det_failures else []  # Layer 2 doesn't run if Layer 1 failed, matching real evaluator behavior

    if deterministic_passed is None:
        deterministic_passed = len(det_failures) == 0
    if judge_passed is None:
        judge_passed = len(judge_failures) == 0 if deterministic_passed else None
    if overall_passed is None:
        overall_passed = deterministic_passed and (judge_passed is True)

    return {
        "case_id": case_id, "category": category, "data_source": data_source,
        "final_status": final_status, "retry_count": retry_count,
        "evaluation": {
            "deterministic_checks": deterministic_checks,
            "deterministic_passed": deterministic_passed,
            "judge_checks": judge_checks,
            "judge_passed": judge_passed,
            "overall_passed": overall_passed,
        },
    }


def test_basic_pass_rate_and_counts():
    results = [
        _case("A", final_status="passed_evaluation", retry_count=0),
        _case("B", final_status="passed_evaluation", retry_count=0),
        _case("C", final_status="passed_evaluation", retry_count=1),
        _case("D", final_status="sent_to_human_after_2_retries", retry_count=2, det_failures=["D1"]),
    ]
    summary = compute_summary(results)
    assert summary["total_cases"] == 4
    assert summary["passed_total"] == 3
    assert summary["passed_clean_no_retry"] == 2
    assert summary["passed_after_retry"] == 1
    assert summary["sent_to_human_after_retries"] == 1
    assert summary["pass_rate"] == 0.75


def test_hard_errors_excluded_from_pass_rate_denominator_correctly():
    # Hard errors should be counted separately, not silently included in
    # (or silently excluded from) the pass-rate math in a way that skews it.
    results = [
        _case("A", final_status="passed_evaluation"),
        _case("B", error="drafting_node failed: something broke"),
    ]
    summary = compute_summary(results)
    assert summary["total_cases"] == 2  # error case still counts toward total
    assert summary["hard_errors"] == 1
    assert summary["passed_total"] == 1
    assert summary["pass_rate"] == 0.5  # 1 passed / 2 total (includes the error case in denominator)
    assert summary["error_case_ids"] == ["B"]


def test_average_retries_calculations():
    results = [
        _case("A", retry_count=0),
        _case("B", retry_count=0),
        _case("C", retry_count=1),
        _case("D", retry_count=2),
    ]
    summary = compute_summary(results)
    # all cases: (0+0+1+2)/4 = 0.75
    assert summary["avg_retries_all_cases"] == 0.75
    # only cases needing >=1 retry: (1+2)/2 = 1.5
    assert summary["avg_retries_among_cases_that_needed_one"] == 1.5


def test_category_and_source_breakdowns():
    results = [
        _case("A", category="lumbar_mri", data_source="hand_authored", final_status="passed_evaluation"),
        _case("B", category="lumbar_mri", data_source="synthea_templated", final_status="passed_evaluation"),
        _case("C", category="power_wheelchair", data_source="hand_authored",
              final_status="sent_to_human_after_2_retries", det_failures=["D1"]),
    ]
    summary = compute_summary(results)
    assert summary["by_category"]["lumbar_mri"] == {"total": 2, "passed": 2}
    assert summary["by_category"]["power_wheelchair"] == {"total": 1, "passed": 0}
    assert summary["by_data_source"]["hand_authored"] == {"total": 2, "passed": 1}
    assert summary["by_data_source"]["synthea_templated"] == {"total": 1, "passed": 1}


def test_deterministic_failure_categorization_counts_specific_checks():
    results = [
        _case("A", det_failures=["D1"], final_status="sent_to_human_after_2_retries"),
        _case("B", det_failures=["D1", "D5"], final_status="sent_to_human_after_2_retries"),
        _case("C", det_failures=["D3"], final_status="sent_to_human_after_2_retries"),
    ]
    summary = compute_summary(results)
    assert summary["deterministic_failure_counts"]["D1"] == 2
    assert summary["deterministic_failure_counts"]["D5"] == 1
    assert summary["deterministic_failure_counts"]["D3"] == 1
    assert "D2" not in summary["deterministic_failure_counts"]
    assert "D4" not in summary["deterministic_failure_counts"]


def test_judge_failure_categorization():
    results = [
        _case("A", judge_failures=["J2"], final_status="sent_to_human_after_2_retries"),
        _case("B", judge_failures=["J2", "J3"], final_status="sent_to_human_after_2_retries"),
    ]
    summary = compute_summary(results)
    assert summary["judge_failure_counts"]["J2"] == 2
    assert summary["judge_failure_counts"]["J3"] == 1
    assert "J1" not in summary["judge_failure_counts"]


def test_empty_results_does_not_crash():
    summary = compute_summary([])
    assert summary["total_cases"] == 0
    assert summary["pass_rate"] == 0  # not a ZeroDivisionError


def test_csv_export_produces_one_row_per_case_with_correct_columns(tmp_path):
    results = [
        _case("A", det_failures=["D1"], final_status="sent_to_human_after_2_retries", retry_count=2),
        _case("B", final_status="passed_evaluation", retry_count=0),
    ]
    out_path = tmp_path / "test_export.csv"
    export_csv(results, out_path)

    with open(out_path) as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    row_a = next(r for r in rows if r["case_id"] == "A")
    assert row_a["failed_deterministic_checks"] == "D1"
    assert row_a["retry_count"] == "2"
    row_b = next(r for r in rows if r["case_id"] == "B")
    assert row_b["failed_deterministic_checks"] == ""


def test_csv_export_handles_empty_results(tmp_path):
    out_path = tmp_path / "test_export_empty.csv"
    export_csv([], out_path)
    with open(out_path) as f:
        rows = list(csv.DictReader(f))
    assert rows == []
