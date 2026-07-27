"""
Day 2 batch test: run the extraction agent over all 20 synthetic cases,
check grounding on each, and report a pass/fail summary.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 src/run_day2_batch.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import PolicyRetriever
from extraction_agent import extract_evidence, verify_grounding

CASES_PATH = Path(__file__).parent.parent / "data" / "synthetic_cases" / "cases.json"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "day2_extraction_results.json"


def main():
    from llm_provider import provider_status
    provider, key_env, ready = provider_status()
    if not ready:
        print(f"LLM_PROVIDER={provider}, but {key_env} is not set. Export it first:")
        print(f"  export {key_env}=...")
        sys.exit(1)

    with open(CASES_PATH) as f:
        cases = json.load(f)

    retriever = PolicyRetriever()
    results = []
    n_grounding_failures = 0

    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['case_id']} ({case['category']})...", end=" ")
        try:
            evidence = extract_evidence(case, retriever)
            failures = verify_grounding(evidence, case["clinical_note"])
            if failures:
                n_grounding_failures += 1
                print(f"⚠ grounding failed on: {failures}")
            else:
                print(f"✓ {len(evidence.fields)} fields extracted, all grounded")
            results.append({
                "case_id": case["case_id"],
                "category": case["category"],
                "n_fields_extracted": len(evidence.fields),
                "grounding_failures": failures,
                "extracted_evidence": evidence.model_dump(),
            })
        except Exception as e:
            print(f"✗ ERROR: {e}")
            results.append({"case_id": case["case_id"], "error": str(e)})

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*50}")
    print(f"Done. {len(cases)} cases run, {n_grounding_failures} with grounding failures.")
    print(f"Full results written to: {OUTPUT_PATH}")
    if n_grounding_failures > 0:
        print("\nReview the grounding failures above — that's the extraction prompt")
        print("telling you where it's hallucinating or over-summarizing rather than")
        print("quoting exactly. Fix EXTRACTION_SYSTEM_PROMPT in extraction_agent.py")
        print("and rerun before moving on to Day 3.")


if __name__ == "__main__":
    main()
