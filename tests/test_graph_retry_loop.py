"""
Proves graph.py's retry loop actually terminates, using mocked agent
functions so this runs in milliseconds with zero API calls — this is the
single most important test in the project's whole test suite. A retry
loop that doesn't provably terminate is a real production hazard (an
infinite loop against a paid API is not a hypothetical risk, it's a
bill), so this needs to be proven with a controlled test, not just
trusted because the code "looks right."

Strategy: mock extract_evidence/match_policy/draft_appeal to return
cheap, valid, deterministic objects instantly, and mock `evaluate` to
ALWAYS return a failing EvaluationResult. If the retry cap works, the
graph must still terminate after exactly MAX_RETRIES+1 draft attempts,
route to human_review, and set the correct final_status — not loop
forever.
"""
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from schemas import (
    ExtractedField, PolicyClause, ExtractedEvidence,
    CriterionAssessment, PolicyMatchResult, AppealDraft,
    DeterministicCheckResult, EvaluationResult,
)
import graph as graph_module


def _make_evidence():
    return ExtractedEvidence(
        case_id="RETRY-TEST", category="lumbar_mri",
        fields=[ExtractedField(field_name="f", value="v", verbatim_span="some evidence span")],
        retrieved_policy_clauses=[PolicyClause(source_doc="lumbar_mri_criteria", text="criteria text", relevance_score=0.5)],
        extraction_notes="",
    )


def _make_match():
    return PolicyMatchResult(
        case_id="RETRY-TEST",
        criteria_assessed=[CriterionAssessment(criterion_summary="c", status="met", supporting_evidence="f")],
        overall_recommendation="appeal_supported", matching_notes="",
    )


def _make_draft():
    return AppealDraft(
        case_id="RETRY-TEST", patient_claim_reference="RE: Claim #RETRY-TEST",
        criteria_addressed=["c"], supporting_evidence_citations=["some evidence span"],
        request_statement="Please approve.", full_letter_text="Some letter text.",
    )


def _make_failing_evaluation():
    return EvaluationResult(
        case_id="RETRY-TEST",
        deterministic_checks=[DeterministicCheckResult(check_id="D1", check_name="Grounding", passed=False, detail="deliberately always fails")],
        deterministic_passed=False, judge_checks=[], judge_passed=None,
        overall_passed=False, failure_summary="deliberately always fails, for this test",
    )


def test_retry_loop_terminates_after_max_retries_when_always_failing():
    draft_call_count = {"n": 0}

    def fake_draft_appeal(evidence, match, revision_feedback=None):
        draft_call_count["n"] += 1
        return _make_draft()

    with patch.object(graph_module, "extract_evidence", return_value=_make_evidence()), \
         patch.object(graph_module, "verify_grounding", return_value=[]), \
         patch.object(graph_module, "match_policy", return_value=_make_match()), \
         patch.object(graph_module, "check_no_fabricated_criteria", return_value=[]), \
         patch.object(graph_module, "draft_appeal", side_effect=fake_draft_appeal), \
         patch.object(graph_module, "check_required_sections", return_value=[]), \
         patch.object(graph_module, "check_draft_grounding", return_value=[]), \
         patch.object(graph_module, "evaluate", return_value=_make_failing_evaluation()), \
         patch("retrieval.PolicyRetriever") as MockRetriever:

        mock_retriever_instance = MagicMock()
        MockRetriever.return_value = mock_retriever_instance

        app = graph_module.build_graph(mock_retriever_instance)
        result = graph_module.run_case({"case_id": "RETRY-TEST", "clinical_note": "note text"}, mock_retriever_instance, app)

    # THE CORE ASSERTION: the graph terminated at all (this test itself
    # finishing, rather than hanging, is part of the proof) and did so
    # after exactly MAX_RETRIES+1 = 3 draft attempts, not fewer (retries
    # not happening) and not more (cap not enforced / infinite loop).
    assert draft_call_count["n"] == graph_module.MAX_RETRIES + 1, (
        f"Expected exactly {graph_module.MAX_RETRIES + 1} draft attempts "
        f"(1 initial + {graph_module.MAX_RETRIES} retries), got {draft_call_count['n']}"
    )
    assert result["retry_count"] == graph_module.MAX_RETRIES
    assert result["final_status"] == f"sent_to_human_after_{graph_module.MAX_RETRIES}_retries"
    assert result["error"] is None


def test_retry_loop_stops_immediately_on_first_pass():
    """Sanity check the opposite direction: if evaluation passes on the
    FIRST attempt, there should be no retries at all, not just a lower
    number — confirms the loop doesn't retry when it has no reason to."""
    draft_call_count = {"n": 0}

    def fake_draft_appeal(evidence, match, revision_feedback=None):
        draft_call_count["n"] += 1
        return _make_draft()

    passing_eval = EvaluationResult(
        case_id="RETRY-TEST", deterministic_checks=[], deterministic_passed=True,
        judge_checks=[], judge_passed=True, overall_passed=True, failure_summary="All checks passed.",
    )

    with patch.object(graph_module, "extract_evidence", return_value=_make_evidence()), \
         patch.object(graph_module, "verify_grounding", return_value=[]), \
         patch.object(graph_module, "match_policy", return_value=_make_match()), \
         patch.object(graph_module, "check_no_fabricated_criteria", return_value=[]), \
         patch.object(graph_module, "draft_appeal", side_effect=fake_draft_appeal), \
         patch.object(graph_module, "check_required_sections", return_value=[]), \
         patch.object(graph_module, "check_draft_grounding", return_value=[]), \
         patch.object(graph_module, "evaluate", return_value=passing_eval), \
         patch("retrieval.PolicyRetriever") as MockRetriever:

        mock_retriever_instance = MagicMock()
        MockRetriever.return_value = mock_retriever_instance
        app = graph_module.build_graph(mock_retriever_instance)
        result = graph_module.run_case({"case_id": "RETRY-TEST", "clinical_note": "note text"}, mock_retriever_instance, app)

    assert draft_call_count["n"] == 1
    assert result["retry_count"] == 0
    assert result["final_status"] == "passed_evaluation"


def test_daily_quota_error_propagates_through_graph_instead_of_being_swallowed():
    """This is the exact bug a real Day 6 batch run surfaced: every node
    catches generic Exceptions into state['error'], which meant a
    DailyQuotaExhaustedError raised deep in draft_appeal got silently
    absorbed as a per-case failure instead of stopping the whole batch —
    so the batch runner kept calling run_case for 21 more cases against
    an already-exhausted quota. Confirms the fix: this specific exception
    must propagate all the way out of run_case, not end up in state."""
    from llm_provider import DailyQuotaExhaustedError

    def fake_draft_appeal_raises_quota_error(evidence, match, revision_feedback=None):
        raise DailyQuotaExhaustedError("daily quota exhausted for this test")

    with patch.object(graph_module, "extract_evidence", return_value=_make_evidence()), \
         patch.object(graph_module, "verify_grounding", return_value=[]), \
         patch.object(graph_module, "match_policy", return_value=_make_match()), \
         patch.object(graph_module, "check_no_fabricated_criteria", return_value=[]), \
         patch.object(graph_module, "draft_appeal", side_effect=fake_draft_appeal_raises_quota_error), \
         patch("retrieval.PolicyRetriever") as MockRetriever:

        mock_retriever_instance = MagicMock()
        MockRetriever.return_value = mock_retriever_instance
        app = graph_module.build_graph(mock_retriever_instance)

        raised = False
        try:
            graph_module.run_case({"case_id": "RETRY-TEST", "clinical_note": "note text"}, mock_retriever_instance, app)
        except DailyQuotaExhaustedError:
            raised = True

        assert raised, (
            "DailyQuotaExhaustedError must propagate out of run_case, not be "
            "absorbed into state['error'] like a normal per-case failure"
        )
