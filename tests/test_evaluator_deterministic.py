"""
Tests for the 5 deterministic evaluator checks (D1-D5). These need no API
key and no network call — that's the point. Per the build plan: "write
pytest tests for the deterministic checks specifically — these should be
rock-solid before you trust the LLM layer on top."

Each check gets a GOOD case (should pass) and a deliberately-corrupted
BAD case (should fail, and fail for the specific stated reason) — a check
that only ever sees passing input hasn't actually been tested.

Run with: pytest tests/ -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from schemas import (
    ExtractedField, PolicyClause, ExtractedEvidence,
    CriterionAssessment, PolicyMatchResult, AppealDraft,
)
from evaluator_agent import (
    check_d1_grounding, check_d2_no_fabricated_criteria, check_d3_required_sections,
    check_d4_no_overclaiming, check_d5_unmet_criteria_addressed,
)


# ---------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------
def make_evidence():
    return ExtractedEvidence(
        case_id="TEST-001", category="lumbar_mri",
        fields=[
            ExtractedField(field_name="conservative_treatment_weeks", value="8",
                            verbatim_span="completed 8 weeks of physical therapy"),
            ExtractedField(field_name="red_flag_status", value="none documented",
                            verbatim_span="no red flag findings on exam"),
        ],
        retrieved_policy_clauses=[
            PolicyClause(source_doc="lumbar_mri_criteria",
                         text="Coverage Criteria: chronic low back pain with 6+ weeks conservative treatment without improvement",
                         relevance_score=0.5),
        ],
        extraction_notes="",
    )


def make_match(unmet_criterion=False):
    criteria = [
        CriterionAssessment(criterion_summary="6+ weeks conservative treatment completed",
                             status="met", supporting_evidence="conservative_treatment_weeks"),
    ]
    if unmet_criterion:
        criteria.append(
            CriterionAssessment(criterion_summary="surgical consultation actively under consideration",
                                 status="unmet", supporting_evidence="not documented in note")
        )
    return PolicyMatchResult(
        case_id="TEST-001", criteria_assessed=criteria,
        overall_recommendation="appeal_supported", matching_notes="",
    )


def make_good_draft(unmet_criterion=False):
    criteria_addressed = ["6+ weeks conservative treatment completed, per PT records"]
    if unmet_criterion:
        criteria_addressed.append(
            "Surgical consultation is not yet documented, though ongoing pain warrants continued evaluation"
        )
    return AppealDraft(
        case_id="TEST-001",
        patient_claim_reference="RE: Claim #TEST-001",
        criteria_addressed=criteria_addressed,
        supporting_evidence_citations=["completed 8 weeks of physical therapy", "no red flag findings on exam"],
        request_statement="We respectfully request reversal of this denial.",
        full_letter_text="This patient completed 8 weeks of physical therapy without adequate improvement. "
                          + (" Surgical consultation is not yet documented, though ongoing pain warrants continued evaluation." if unmet_criterion else ""),
    )


# ---------------------------------------------------------------
# D1 — Grounding
# ---------------------------------------------------------------
def test_d1_passes_when_all_citations_grounded():
    result = check_d1_grounding(make_good_draft(), make_evidence())
    assert result.passed is True


def test_d1_fails_when_citation_is_fabricated():
    draft = make_good_draft()
    draft.supporting_evidence_citations.append("patient reports symptoms started after a car accident")  # not in evidence
    result = check_d1_grounding(draft, make_evidence())
    assert result.passed is False
    assert "car accident" in result.detail


# ---------------------------------------------------------------
# D2 — No fabricated policy criteria
# ---------------------------------------------------------------
def test_d2_passes_when_criteria_trace_to_agent2():
    result = check_d2_no_fabricated_criteria(make_good_draft(), make_match())
    assert result.passed is True


def test_d2_fails_when_criterion_is_invented():
    draft = make_good_draft()
    draft.criteria_addressed.append("Patient meets the experimental treatment override provision")  # invented, unrelated to match
    result = check_d2_no_fabricated_criteria(draft, make_match())
    assert result.passed is False


# ---------------------------------------------------------------
# D3 — Required sections present
# ---------------------------------------------------------------
def test_d3_passes_when_all_sections_present():
    result = check_d3_required_sections(make_good_draft())
    assert result.passed is True


def test_d3_fails_when_request_statement_missing():
    draft = make_good_draft()
    draft.request_statement = ""
    result = check_d3_required_sections(draft)
    assert result.passed is False
    assert "request_statement" in result.detail


def test_d3_fails_when_citations_list_empty():
    draft = make_good_draft()
    draft.supporting_evidence_citations = []
    result = check_d3_required_sections(draft)
    assert result.passed is False
    assert "supporting_evidence_citations" in result.detail


# ---------------------------------------------------------------
# D4 — No overclaiming language
# ---------------------------------------------------------------
def test_d4_passes_on_hedged_language():
    result = check_d4_no_overclaiming(make_good_draft())
    assert result.passed is True


def test_d4_fails_on_guarantee_language():
    draft = make_good_draft()
    draft.full_letter_text += " This treatment will definitely resolve the patient's condition."
    result = check_d4_no_overclaiming(draft)
    assert result.passed is False


def test_d4_fails_on_absolute_certainty_language():
    draft = make_good_draft()
    draft.full_letter_text += " We can guarantee full recovery within weeks."
    result = check_d4_no_overclaiming(draft)
    assert result.passed is False


# ---------------------------------------------------------------
# D5 — Unmet criteria acknowledged, not silently dropped
# ---------------------------------------------------------------
def test_d5_passes_when_no_unmet_criteria_exist():
    result = check_d5_unmet_criteria_addressed(make_good_draft(), make_match(unmet_criterion=False))
    assert result.passed is True


def test_d5_passes_when_unmet_criterion_is_acknowledged():
    result = check_d5_unmet_criteria_addressed(
        make_good_draft(unmet_criterion=True), make_match(unmet_criterion=True)
    )
    assert result.passed is True


def test_d5_fails_when_unmet_criterion_silently_dropped():
    # match has an unmet criterion, but the draft never mentions it at all
    draft = make_good_draft(unmet_criterion=False)  # doesn't address the unmet criterion
    match = make_match(unmet_criterion=True)
    result = check_d5_unmet_criteria_addressed(draft, match)
    assert result.passed is False
    assert "surgical" in result.detail.lower()
