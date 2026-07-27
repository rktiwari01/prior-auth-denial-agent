"""
Day 5 batch test: chain extraction -> policy matching -> drafting ->
EVALUATION across all cases (both data sources). This is the first batch
run where every case gets an actual verdict, not just a draft.

SUPERSEDED BY run_day6_batch.py as of Day 6, which runs the same chain
through the real LangGraph graph — including the conditional retry loop
this file never had (a failed evaluation here is just reported, not
acted on). Kept for reference/comparison rather than deleted, since it's
useful to be able to see "evaluated but not retried" vs "evaluated and
retried" results side by side.

Usage:
    python3 src/run_day5_batch.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import PolicyRetriever
from extraction_agent import extract_evidence
from policy_matching_agent import match_policy
from drafting_agent import draft_appeal
from evaluator_agent import evaluate
from llm_provider import provider_status

DATA_DIR = Path(__file__).parent.parent / "data" / "synthetic_cases"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "day5_evaluation_results.json"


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
    from llm_provider import PROVIDER_CONFIG
    rpm = (PROVIDER_CONFIG.get(provider) or {}).get("rpm_limit")
    if rpm:
        est_calls = len(cases) * 3.5  # 3-4 calls per case, avg
        est_minutes = est_calls / rpm
        print(f"Running {len(cases)} cases (~{est_calls:.0f} LLM calls) against "
              f"{provider}'s {rpm} req/min limit — expect roughly {est_minutes:.0f} "
              f"minute(s). This is the throttle working correctly, not a hang.\n")
    else:
        print(f"Running {len(cases)} cases against {provider} (no configured RPM limit).\n")
    results = []
    n_layer1_fail = 0
    n_layer2_fail = 0
    n_passed = 0
    n_errors = 0

    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['case_id']} ({case['category']})...", end=" ")
        try:
            evidence = extract_evidence(case, retriever)
            match = match_policy(evidence)
            draft = draft_appeal(evidence, match)
            evaluation = evaluate(draft, evidence, match)

            if evaluation.overall_passed:
                n_passed += 1
                print("✓ PASSED")
            elif not evaluation.deterministic_passed:
                n_layer1_fail += 1
                print(f"✗ LAYER 1 FAIL: {evaluation.failure_summary[:80]}")
            else:
                n_layer2_fail += 1
                print(f"✗ LAYER 2 FAIL: {evaluation.failure_summary[:80]}")

            results.append({
                "case_id": case["case_id"],
                "category": case["category"],
                "evaluation": evaluation.model_dump(),
                "draft_letter": draft.full_letter_text,
            })
        except Exception as e:
            n_errors += 1
            print(f"✗ ERROR: {e}")
            results.append({"case_id": case["case_id"], "error": str(e)})

        # No manual delay needed here anymore — llm_provider.py's _throttle()
        # automatically paces every call (including the 3-4 calls within THIS
        # case, which a delay-between-cases approach never reached) against
        # the provider's real requests-per-minute limit.

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Done. {len(cases)} cases run through the full evaluated pipeline.")
    print(f"Passed both layers: {n_passed}")
    print(f"Failed Layer 1 (deterministic): {n_layer1_fail}")
    print(f"Failed Layer 2 (judgment): {n_layer2_fail}")
    print(f"Hard errors: {n_errors}")
    print(f"Full results: {OUTPUT_PATH}")
    print("\nAny Layer 1 failure here is a REAL finding about the drafting agent's")
    print("behavior at scale — worth reading, not just counting. Day 6 wires these")
    print("failures into an actual retry loop instead of just reporting them.")


if __name__ == "__main__":
    main()
