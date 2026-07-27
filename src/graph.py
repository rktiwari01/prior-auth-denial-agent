"""
The actual agent graph — first real LangGraph wiring in this project.

Everything before this file (extraction_agent.py, policy_matching_agent.py,
drafting_agent.py) was three independently-callable functions. This file
is what turns them into an actual agent *pipeline*: typed state passed
node to node, built once via StateGraph, compiled, and invoked as a
single unit. Day 6 will extend this same graph with the evaluator agent
and the conditional pass/fail retry loop — this file is the foundation
that gets built on, not a throwaway.

Design notes:
  - State is a TypedDict of plain dicts/primitives (not the Pydantic
    models directly), because LangGraph state needs to be a serializable
    mapping it can merge between node updates. Each node reconstructs the
    Pydantic model it needs from the dict, does its work, and returns the
    result serialized back to a dict via `.model_dump()`. A little
    re-serialization overhead per node, but it keeps LangGraph's state
    handling and this project's existing Pydantic schemas both doing the
    job they're actually good at, rather than fighting each other.
  - The PolicyRetriever is expensive to build (fits TF-IDF over all
    policy chunks) and has no reason to be rebuilt per case, so it's
    built once and closed over by `build_graph()`, not stored in graph
    state.
  - Each node also runs its own deterministic checks (verify_grounding,
    check_no_fabricated_criteria, check_required_sections /
    check_draft_grounding) and records failures into state — not to
    block the pipeline yet (that's Day 6's job with the real evaluator
    agent and retry routing), just so Day 4/5 testing surfaces problems
    immediately instead of silently.
"""
import sys
from pathlib import Path
from typing import TypedDict, Optional

sys.path.insert(0, str(Path(__file__).parent))
from langgraph.graph import StateGraph, END

from retrieval import PolicyRetriever
from schemas import ExtractedEvidence, PolicyMatchResult, AppealDraft
from extraction_agent import extract_evidence, verify_grounding
from policy_matching_agent import match_policy, check_no_fabricated_criteria
from drafting_agent import draft_appeal, check_required_sections, check_draft_grounding


class GraphState(TypedDict):
    case: dict
    evidence: Optional[dict]
    policy_match: Optional[dict]
    draft: Optional[dict]
    early_check_failures: list[str]   # accumulated deterministic-check findings, informational for now
    error: Optional[str]


def build_graph(retriever: PolicyRetriever):
    """Builds and compiles the 3-node agent graph. Returns the compiled,
    invokable graph app."""

    def extraction_node(state: GraphState) -> dict:
        try:
            evidence = extract_evidence(state["case"], retriever)
        except Exception as e:
            return {"error": f"extraction_node failed: {e}"}
        failures = verify_grounding(evidence, state["case"]["clinical_note"])
        notes = [f"extraction grounding failures: {failures}"] if failures else []
        return {"evidence": evidence.model_dump(), "early_check_failures": state.get("early_check_failures", []) + notes}

    def matching_node(state: GraphState) -> dict:
        if state.get("error"):
            return {}
        try:
            evidence = ExtractedEvidence(**state["evidence"])
            match = match_policy(evidence)
        except Exception as e:
            return {"error": f"matching_node failed: {e}"}
        policy_text = " ".join(c["text"] for c in state["evidence"]["retrieved_policy_clauses"])
        suspicious = check_no_fabricated_criteria(match, policy_text)
        notes = [f"suspicious/unfamiliar criteria: {suspicious}"] if suspicious else []
        return {"policy_match": match.model_dump(), "early_check_failures": state.get("early_check_failures", []) + notes}

    def drafting_node(state: GraphState) -> dict:
        if state.get("error"):
            return {}
        try:
            evidence = ExtractedEvidence(**state["evidence"])
            match = PolicyMatchResult(**state["policy_match"])
            draft = draft_appeal(evidence, match)
        except Exception as e:
            return {"error": f"drafting_node failed: {e}"}
        missing = check_required_sections(draft)
        ungrounded = check_draft_grounding(draft, evidence)
        notes = []
        if missing:
            notes.append(f"missing sections: {missing}")
        if ungrounded:
            notes.append(f"ungrounded citations: {ungrounded}")
        return {"draft": draft.model_dump(), "early_check_failures": state.get("early_check_failures", []) + notes}

    graph = StateGraph(GraphState)
    graph.add_node("extract", extraction_node)
    graph.add_node("match", matching_node)
    graph.add_node("draft", drafting_node)
    graph.set_entry_point("extract")
    graph.add_edge("extract", "match")
    graph.add_edge("match", "draft")
    graph.add_edge("draft", END)

    return graph.compile()


def run_case(case: dict, retriever: PolicyRetriever, app=None) -> GraphState:
    """Convenience wrapper: build (or reuse) the graph and run one case through it."""
    if app is None:
        app = build_graph(retriever)
    initial_state: GraphState = {
        "case": case, "evidence": None, "policy_match": None, "draft": None,
        "early_check_failures": [], "error": None,
    }
    return app.invoke(initial_state)


if __name__ == "__main__":
    import json
    from llm_provider import provider_status

    provider, key_env, ready = provider_status()
    retriever = PolicyRetriever()
    app = build_graph(retriever)
    print(f"Graph compiled: {list(app.get_graph().nodes)}")

    with open(Path(__file__).parent.parent / "data" / "synthetic_cases" / "cases.json") as f:
        cases = json.load(f)
    test_case = cases[0]
    print(f"\nTest case: {test_case['case_id']} ({test_case['category']})")

    if not ready:
        print(f"\nLLM_PROVIDER={provider}, but {key_env} not set — graph structure verified above,")
        print("but running it end-to-end needs a real key (every node calls an LLM).")
        print(f"Set {key_env} and rerun this file for the real end-to-end graph run.")
    else:
        result = run_case(test_case, retriever, app)
        if result.get("error"):
            print(f"\n✗ Graph run failed: {result['error']}")
        else:
            print("\n✓ Graph ran end-to-end. Final appeal letter:\n")
            print(result["draft"]["full_letter_text"])
            if result["early_check_failures"]:
                print(f"\n⚠ Deterministic check notes accumulated along the way: {result['early_check_failures']}")
            else:
                print("\n✓ No deterministic check failures at any node.")
