"""
Structured data contracts passed between agents.
Built first, per the Day 1->Day 2 handoff plan, so every agent boundary
is a typed schema rather than free text.
"""
from pydantic import BaseModel, Field
from typing import Literal, Optional


class PolicyClause(BaseModel):
    """One retrieved chunk of a policy document, with its source."""
    source_doc: str
    text: str
    relevance_score: float


class ExtractedField(BaseModel):
    """One clinical fact pulled from the note, tied to where it came from.

    `verbatim_span` is the exact substring from the source note that
    supports this field — this is what the Day 5 evaluator's grounding
    check (D1) will match against. If the extraction agent can't point
    to an exact span, it must not report the field.
    """
    field_name: str
    value: str
    verbatim_span: str = Field(
        description="Exact substring copied from the clinical note that supports this value."
    )


class ExtractedEvidence(BaseModel):
    """Agent 1's full output for one case."""
    case_id: str
    category: Literal["lumbar_mri", "power_wheelchair", "outpatient_pt_threshold"]
    fields: list[ExtractedField]
    retrieved_policy_clauses: list[PolicyClause]
    extraction_notes: str = Field(
        description="Agent's own brief note on anything ambiguous or missing in the source note."
    )


class CriterionAssessment(BaseModel):
    """Agent 2's judgment on a single policy criterion for one case."""
    criterion_summary: str = Field(description="Short paraphrase of the specific policy criterion being assessed.")
    status: Literal["met", "unmet", "ambiguous"]
    supporting_evidence: str = Field(
        description="Which extracted field(s)/values support this status, or what's missing if unmet/ambiguous."
    )


class PolicyMatchResult(BaseModel):
    """Agent 2's full output for one case."""
    case_id: str
    criteria_assessed: list[CriterionAssessment]
    overall_recommendation: Literal["appeal_supported", "appeal_not_supported", "insufficient_documentation"]
    matching_notes: str = Field(
        description="Agent's own brief note on any conflicting or borderline criteria."
    )


class AppealDraft(BaseModel):
    """Agent 3's full output for one case — the actual appeal letter draft.

    Required sections (per Data_Quality/rubric D3 check): a claim
    reference, the criteria addressed with evidence woven in, an explicit
    list of the supporting evidence citations used, and a request
    statement. Structuring these as separate fields (not just one big
    `full_letter_text` blob) is what lets the Day 5 evaluator check each
    requirement independently rather than trying to parse a paragraph.
    """
    case_id: str
    patient_claim_reference: str
    criteria_addressed: list[str] = Field(
        description="One entry per policy criterion discussed, with the supporting evidence woven in."
    )
    supporting_evidence_citations: list[str] = Field(
        description="The exact verbatim spans (from Agent 1's extracted evidence) cited in this draft."
    )
    request_statement: str = Field(description="The explicit ask — what the appeal is requesting.")
    full_letter_text: str = Field(description="The complete appeal letter as it would actually be sent.")


class DeterministicCheckResult(BaseModel):
    """One Layer-1 rule-based check result — no LLM involved, pure code."""
    check_id: str  # D1-D5, matches rubric/hard_fail_rubric_v0.md
    check_name: str
    passed: bool
    detail: str


class JudgeCheckResult(BaseModel):
    """One Layer-2 LLM-as-judge check result."""
    check_id: str  # J1-J3, matches rubric/hard_fail_rubric_v0.md
    check_name: str
    passed: bool
    reasoning: str


class EvaluationResult(BaseModel):
    """Agent 4's full output — the evaluator's verdict on one draft.

    Layer 1 (deterministic) always runs and is always cheap. Layer 2
    (LLM-as-judge) only runs if every Layer-1 check passes — no point
    spending a model call judging tone/coherence on a draft that already
    has a hallucinated citation in it. This mirrors the rubric's own
    stated short-circuit design (rubric/hard_fail_rubric_v0.md).
    """
    case_id: str
    deterministic_checks: list[DeterministicCheckResult]
    deterministic_passed: bool
    judge_checks: list[JudgeCheckResult] = Field(default_factory=list)
    judge_passed: Optional[bool] = None
    overall_passed: bool
    failure_summary: str = Field(
        description="Human/agent-readable summary of what failed, if anything — "
                    "this is what Day 6 will feed back to the drafting agent on retry."
    )
