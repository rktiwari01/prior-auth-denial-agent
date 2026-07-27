"""
Day 4 batch test: run every case through the ACTUAL LangGraph state
machine (graph.py) rather than manually chaining function calls like
run_day3_batch.py did. Same cases, same underlying agents — the point of
this file is testing the graph wiring itself at scale, not just on one
example.

Usage:
    export LLM_PROVIDER=gemini  (or groq / openrouter / ollama / anthropic)
    export GEMINI_API_KEY=...   (not needed for ollama)
    python3 src/run_day4_batch.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import PolicyRetriever
from graph import build_graph, run_case
from llm_provider import provider_status

DATA_DIR = Path(__file__).parent.parent / "data" / "synthetic_cases"
OUTPUT_PATH = Path(__file__).parent.parent / "data" / "day4_graph_results.json"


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
    app = build_graph(retriever)  # built once, reused for every case — this is the payoff of Day 4's wiring
    print(f"Graph built once, running {len(cases)} cases through it.\n")

    results = []
    n_errors = 0
    n_with_check_notes = 0

    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] {case['case_id']} ({case['category']}, source={case.get('data_source', 'hand_authored')})...", end=" ")
        result = run_case(case, retriever, app)
        if result.get("error"):
            n_errors += 1
            print(f"✗ {result['error']}")
        elif result["early_check_failures"]:
            n_with_check_notes += 1
            print(f"⚠ {len(result['early_check_failures'])} check note(s)")
        else:
            print("✓ clean run")
        results.append({
            "case_id": case["case_id"],
            "category": case["category"],
            "data_source": case.get("data_source", "hand_authored"),
            "error": result.get("error"),
            "early_check_failures": result.get("early_check_failures", []),
            "final_letter": result.get("draft", {}).get("full_letter_text") if result.get("draft") else None,
        })

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Done. {len(cases)} cases run through the graph.")
    print(f"Hard errors (a node threw): {n_errors}")
    print(f"Cases with deterministic check notes: {n_with_check_notes}")
    print(f"Full results (including final letters): {OUTPUT_PATH}")
    print("\nNote: check notes here are informational only (Day 4 doesn't act on them yet).")
    print("Day 5 turns these same checks into the real evaluator agent, and Day 6 wires")
    print("in the pass/fail routing that actually sends a failing draft back for revision.")


if __name__ == "__main__":
    main()
