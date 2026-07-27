"""
Day 6 batch test: run every case through the REAL graph — extraction,
matching, drafting, evaluation, and now the actual conditional retry
loop — and confirm it terminates cleanly for every single case, with no
hangs and a bounded number of draft attempts per case.

This supersedes run_day5_batch.py's manual chaining: that file predates
the evaluator being wired into the graph at all. This is the first batch
run using the graph exactly as it will actually run in production.

Usage:
    python3 src/run_day6_batch.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import PolicyRetriever
from graph import build_graph, run_case, MAX_RETRIES
from llm_provider import provider_status, PROVIDER_CONFIG, DailyQuotaExhaustedError

DATA_DIR = Path(__file__).parent.parent / "data" / "synthetic_cases"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "day6_graph_results.json"


def load_all_cases():
    cases = []
    with open(DATA_DIR / "cases.json") as f:
        cases += json.load(f)
    synthea_path = DATA_DIR / "cases_synthea.json"
    if synthea_path.exists():
        with open(synthea_path) as f:
            cases += json.load(f)
    return cases


def main():
    provider, key_env, ready = provider_status()
    if not ready:
        print(f"LLM_PROVIDER={provider}, but {key_env} is not set. Export it first.")
        sys.exit(1)

    cases = load_all_cases()
    retriever = PolicyRetriever()
    app = build_graph(retriever)  # built once, reused for every case

    print(f"Running {len(cases)} cases through the full graph (with retry loop, "
          f"max {MAX_RETRIES} retries/case).")
    print("Each retry re-runs drafting AND evaluation, so this can take longer per")
    print("case than Day 4/5's runs did — that's the retry loop actually working,")
    print("not a regression.\n")

    results = []
    n_passed_clean = 0        # passed on the first attempt, no retries needed
    n_passed_after_retry = 0  # failed at least once, but a retry fixed it
    n_sent_to_human = 0       # exhausted all retries, still failing
    n_errors = 0
    stopped_early = False

    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['case_id']} ({case['category']})...", end=" ")

        try:
            result = run_case(case, retriever, app)
        except DailyQuotaExhaustedError as e:
            # This is NOT a per-case failure — it's a global stop condition.
            # Continuing the loop here is exactly what burned through 21 more
            # doomed API calls in the run that first surfaced this bug.
            print(f"\n\n{'!'*60}")
            print(f"STOPPING BATCH: {e}")
            print(f"{'!'*60}")
            print(f"\nCompleted {i-1}/{len(cases)} cases before hitting the daily quota.")
            print("This is not fixable by waiting a few seconds/minutes — daily quotas")
            print("reset on the provider's own schedule (usually ~24h). Options:")
            print("  1. Wait until the quota resets and rerun (results so far are saved)")
            print("  2. Switch LLM_PROVIDER in .env to a different provider for now")
            print("  3. If on Gemini, check aistudio.google.com for your exact reset time")
            stopped_early = True
            break

        if result.get("error"):
            n_errors += 1
            print(f"✗ ERROR: {result['error']}")
        elif result["final_status"] == "passed_evaluation" and result["retry_count"] == 0:
            n_passed_clean += 1
            print("✓ passed on first attempt")
        elif result["final_status"] == "passed_evaluation":
            n_passed_after_retry += 1
            print(f"✓ passed after {result['retry_count']} retry(ies)")
        else:
            n_sent_to_human += 1
            print(f"⚠ sent to human review after {result['retry_count']} retries (still failing)")

        results.append({
            "case_id": case["case_id"],
            "category": case["category"],
            "final_status": result.get("final_status"),
            "retry_count": result.get("retry_count"),
            "error": result.get("error"),
            "evaluation": result.get("evaluation"),
            "final_letter": result.get("draft", {}).get("full_letter_text") if result.get("draft") else None,
        })

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    if stopped_early:
        print(f"Batch STOPPED EARLY due to daily quota exhaustion. {len(results)}/{len(cases)} cases completed.")
    else:
        print(f"Done. {len(cases)} cases run through the full graph with retry loop.")
    print(f"Passed on first attempt (no retry needed): {n_passed_clean}")
    print(f"Passed after 1+ retry (the loop actually fixed something): {n_passed_after_retry}")
    print(f"Sent to human review (exhausted {MAX_RETRIES} retries, still failing): {n_sent_to_human}")
    print(f"Hard errors: {n_errors}")
    print(f"Results so far: {OUTPUT_PATH}")
    if not stopped_early:
        print(f"\nEvery case terminated (this summary printing at all is part of that proof — "
              f"a hung case would have stopped execution before reaching here).")

    if n_passed_after_retry > 0:
        print(f"\n{n_passed_after_retry} case(s) needed a retry to pass — that's the")
        print("evaluator+retry loop doing real work, not just theoretical wiring. Worth")
        print("reading those specific cases in the output JSON for your Day 10 writeup:")
        print("look at what the first draft got wrong and what the revised draft fixed.")


if __name__ == "__main__":
    main()
