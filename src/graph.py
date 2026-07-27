"""
The agent graph — now closes the loop.

Day 4 built the linear extract->match->draft pipeline. Day 5 built the
evaluator as a standalone-testable agent, chained manually in
run_day5_batch.py rather than wired into the graph. This file is where
those two things actually meet: the evaluator becomes a real graph node,
and a failed evaluation routes back to the drafting node for revision —
with the prior failure's specific reason injected into the retry prompt
— instead of just being reported and ignored.

This is the piece that makes the project's central claim true: not "an
agent drafts letters," but "an agent's output is checked, and a bad
output gets a chance to be fixed before a human ever sees it."

Retry design:
  - MAX_RETRIES = 2, meaning up to 3 total drafting attempts per case
    (1 initial + 2 retries) before giving up and routing to human review
    regardless of outcome. This cap is what guarantees the graph
    terminates — see tests/test_graph_retry_loop.py, which proves this
    with a mocked evaluator that always fails, confirming the graph
    still stops after exactly 3 draft attempts rather than looping
    forever.
  - The retry_count increment happens inside draft_node itself (when it
    detects it's processing revision_feedback from a prior failed
    evaluation), not in the routing function — LangGraph's conditional
    edge functions return only the next node's name, they can't also
    update state, so the counting has to live in a node.
  - human_review is a real terminal node (not just END) so a case's
    final_status distinguishes "passed evaluation cleanly" from "sent to
    a human after exhausting retries" — a case that needed 2 retries and
    a case that passed immediately are NOT the same outcome, and Day 7's
    batch analysis needs that distinction to be visible, not collapsed.
"""
import sys
from pathlib import Path
from typing import TypedDict, Optional

sys.path.insert(0, str(Path(__file__).parent))
from langgraph.graph import StateGraph, END

from retrieval import PolicyRetriever
from schemas import ExtractedEvidence, PolicyMatchResult, AppealDraft, EvaluationResult
from extraction_agent import extract_evidence, verify_grounding
from policy_matching_agent import match_policy, check_no_fabricated_criteria
from drafting_agent import draft_appeal, check_required_sections, check_draft_grounding
from evaluator_agent import evaluate
from llm_provider import DailyQuotaExhaustedError

MAX_RETRIES = 2


class GraphState(TypedDict):
    case: dict
    evidence: Optional[dict]
    policy_match: Optional[dict]
    draft: Optional[dict]
    evaluation: Optional[dict]
    retry_count: int
    early_check_failures: list[str]
    error: Optional[str]
    final_status: Optional[str]  # "passed_evaluation" | "sent_to_human_after_retries" | "error"


def build_graph(retriever: PolicyRetriever):
    """Builds and compiles the full agent graph, including the evaluator
    and the conditional retry loop. Returns the compiled, invokable app."""

    def extraction_node(state: GraphState) -> dict:
        try:
            evidence = extract_evidence(state["case"], retriever)
        except DailyQuotaExhaustedError:
            raise  # a global stop condition, not a per-case error — must propagate to the batch runner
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
        except DailyQuotaExhaustedError:
            raise  # a global stop condition, not a per-case error — must propagate to the batch runner
        except Exception as e:
            return {"error": f"matching_node failed: {e}"}
        policy_text = " ".join(c["text"] for c in state["evidence"]["retrieved_policy_clauses"])
        suspicious = check_no_fabricated_criteria(match, policy_text)
        notes = [f"suspicious/unfamiliar criteria: {suspicious}"] if suspicious else []
        return {"policy_match": match.model_dump(), "early_check_failures": state.get("early_check_failures", []) + notes}

    def draft_node(state: GraphState) -> dict:
        if state.get("error"):
            return {}

        # If there's a prior FAILED evaluation in state, this is a retry —
        # extract its failure_summary as feedback and count this attempt.
        is_retry = False
        revision_feedback = None
        prior_eval = state.get("evaluation")
        if prior_eval and not prior_eval.get("overall_passed"):
            is_retry = True
            revision_feedback = prior_eval.get("failure_summary")

        try:
            evidence = ExtractedEvidence(**state["evidence"])
            match = PolicyMatchResult(**state["policy_match"])
            draft = draft_appeal(evidence, match, revision_feedback=revision_feedback)
        except DailyQuotaExhaustedError:
            raise  # a global stop condition, not a per-case error — must propagate to the batch runner
        except Exception as e:
            return {"error": f"drafting_node failed: {e}"}

        missing = check_required_sections(draft)
        ungrounded = check_draft_grounding(draft, evidence)
        notes = []
        if missing:
            notes.append(f"missing sections: {missing}")
        if ungrounded:
            notes.append(f"ungrounded citations: {ungrounded}")

        update = {"draft": draft.model_dump(), "early_check_failures": state.get("early_check_failures", []) + notes}
        if is_retry:
            update["retry_count"] = state.get("retry_count", 0) + 1
        return update

    def evaluate_node(state: GraphState) -> dict:
        if state.get("error"):
            return {}
        try:
            evidence = ExtractedEvidence(**state["evidence"])
            match = PolicyMatchResult(**state["policy_match"])
            draft = AppealDraft(**state["draft"])
            evaluation = evaluate(draft, evidence, match)
        except DailyQuotaExhaustedError:
            raise  # a global stop condition, not a per-case error — must propagate to the batch runner
        except Exception as e:
            return {"error": f"evaluate_node failed: {e}"}
        return {"evaluation": evaluation.model_dump()}

    def human_review_node(state: GraphState) -> dict:
        if state.get("error"):
            return {"final_status": "error"}
        evaluation = state.get("evaluation") or {}
        if evaluation.get("overall_passed"):
            return {"final_status": "passed_evaluation"}
        return {"final_status": f"sent_to_human_after_{state.get('retry_count', 0)}_retries"}

    def route_after_evaluation(state: GraphState) -> str:
        """Conditional edge: pass -> human_review. Fail + retries remain ->
        back to draft. Fail + retries exhausted -> human_review anyway,
        flagged, rather than looping forever."""
        if state.get("error"):
            return "human_review"
        evaluation = state.get("evaluation") or {}
        if evaluation.get("overall_passed"):
            return "human_review"
        if state.get("retry_count", 0) < MAX_RETRIES:
            return "draft"
        return "human_review"

    graph = StateGraph(GraphState)
    graph.add_node("extract", extraction_node)
    graph.add_node("match", matching_node)
    graph.add_node("draft", draft_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("human_review", human_review_node)

    graph.set_entry_point("extract")
    graph.add_edge("extract", "match")
    graph.add_edge("match", "draft")
    graph.add_edge("draft", "evaluate")
    graph.add_conditional_edges(
        "evaluate", route_after_evaluation, {"draft": "draft", "human_review": "human_review"}
    )
    graph.add_edge("human_review", END)

    return graph.compile()


def run_case(case: dict, retriever: PolicyRetriever, app=None) -> GraphState:
    """Convenience wrapper: build (or reuse) the graph and run one case through it."""
    if app is None:
        app = build_graph(retriever)
    initial_state: GraphState = {
        "case": case, "evidence": None, "policy_match": None, "draft": None,
        "evaluation": None, "retry_count": 0, "early_check_failures": [],
        "error": None, "final_status": None,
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
        print("\nThe retry loop's termination guarantee is proven WITHOUT a live key in")
        print("tests/test_graph_retry_loop.py, using a mocked always-failing evaluator.")
    else:
        result = run_case(test_case, retriever, app)
        if result.get("error"):
            print(f"\n✗ Graph run failed: {result['error']}")
        else:
            print(f"\n✓ Graph ran end-to-end. final_status={result['final_status']}, "
                  f"retries used={result['retry_count']}")
            print("\nFinal appeal letter:\n")
            print(result["draft"]["full_letter_text"])
            if result["early_check_failures"]:
                print(f"\n⚠ Deterministic check notes accumulated along the way: {result['early_check_failures']}")
