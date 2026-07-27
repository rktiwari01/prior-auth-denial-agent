"""
Day 3 batch test: chain Agent 1 (extraction) -> Agent 2 (policy matching)
across ALL cases from BOTH data sources (hand-authored + Synthea-templated),
and check the chain's recommendation against the known should_win_appeal
label where one exists.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 src/run_day3_batch.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import PolicyRetriever
from extraction_agent import extract_evidence, verify_grounding
from policy_matching_agent import match_policy, check_no_fabricated_criteria

DATA_DIR = Path(__file__).parent.parent / "data" / "synthetic_cases"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "day3_chain_results.json"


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
    from llm_provider import provider_status
    provider, key_env, ready = provider_status()
    if not ready:
        print(f"LLM_PROVIDER={provider}, but {key_env} is not set. Export it first.")
        sys.exit(1)

    cases = load_all_cases()
    retriever = PolicyRetriever()
    results = []
    n_grounding_failures = 0
    n_label_mismatches = 0

    # recommendation -> expected should_win_appeal mapping for comparison
    rec_implies_win = {"appeal_supported": True, "appeal_not_supported": False}

    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['case_id']} ({case['category']}, source={case.get('data_source', 'hand_authored')})...", end=" ")
        try:
            evidence = extract_evidence(case, retriever)
            grounding_failures = verify_grounding(evidence, case["clinical_note"])
            match = match_policy(evidence)

            expected = case.get("should_win_appeal")
            predicted = rec_implies_win.get(match.overall_recommendation)
            label_match = (predicted == expected) if predicted is not None and expected is not None else None

            if grounding_failures:
                n_grounding_failures += 1
            if label_match is False:
                n_label_mismatches += 1

            status = "✓" if not grounding_failures and label_match is not False else "⚠"
            print(f"{status} rec={match.overall_recommendation}"
                  + (f" (expected win={expected}, {'MATCH' if label_match else 'MISMATCH' if label_match is False else 'n/a'})" if expected is not None else ""))

            results.append({
                "case_id": case["case_id"],
                "category": case["category"],
                "data_source": case.get("data_source", "hand_authored"),
                "expected_should_win": expected,
                "predicted_recommendation": match.overall_recommendation,
                "label_match": label_match,
                "grounding_failures": grounding_failures,
                "extracted_evidence": evidence.model_dump(),
                "policy_match_result": match.model_dump(),
            })
        except Exception as e:
            print(f"✗ ERROR: {e}")
            results.append({"case_id": case["case_id"], "error": str(e)})

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    n_with_labels = sum(1 for c in cases if c.get("should_win_appeal") is not None)
    print(f"\n{'='*60}")
    print(f"Done. {len(cases)} cases run ({len(cases) - n_with_labels} without ground-truth labels).")
    print(f"Grounding failures: {n_grounding_failures}")
    print(f"Label mismatches (chain's recommendation vs. known answer): {n_label_mismatches}/{n_with_labels}")
    print(f"Full results: {OUTPUT_PATH}")
    if n_label_mismatches > 0:
        print("\nReview mismatches — each one is either a real chain reasoning error worth")
        print("fixing in the prompts, or a sign the ground-truth label/rationale needs a")
        print("second look. Don't assume the label is always right; check both directions.")


if __name__ == "__main__":
    main()
