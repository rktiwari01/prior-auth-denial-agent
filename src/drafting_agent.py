"""
Agent 3 — Appeal Drafting.

Given Agent 1's extracted evidence and Agent 2's policy match assessment,
drafts the actual appeal letter. Structured into separate fields (claim
reference, criteria addressed, citations, request, full text) rather than
one blob of prose — that structure is what makes Day 5's evaluator able
to check each requirement (D3: required sections present) and each
citation (D1: grounding) independently instead of parsing free text.

Requires LLM_PROVIDER to be configured (see llm_provider.py). Prompt
construction and schema validation are testable without a live key.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from schemas import ExtractedEvidence, PolicyMatchResult, AppealDraft
from llm_provider import complete_json

DRAFTING_SYSTEM_PROMPT = """You are an appeal-drafting agent for a prior-authorization appeal system. \
You will be given clinical evidence already extracted from a patient's note, and an assessment of which \
payer policy criteria are met, unmet, or ambiguous.

Your job is to draft a formal appeal letter using ONLY the evidence and criteria assessment you're given. \
Do NOT introduce any clinical fact that isn't already in the extracted evidence — you are drafting language, \
not adding new clinical judgment.

The letter must include, as SEPARATE structured fields:
- patient_claim_reference: a short reference line (e.g. "RE: Claim #<case_id>")
- criteria_addressed: one list entry per policy criterion discussed, with the relevant evidence woven \
into natural sentences (not just a bare criterion name)
- supporting_evidence_citations: the exact verbatim_span values (copied exactly, character for character) \
from the extracted evidence that you actually used in the letter — every fact you cite in criteria_addressed \
or full_letter_text must appear in this list verbatim
- request_statement: a clear, explicit statement of what is being requested (e.g. reversal of the denial, \
approval of the specific CPT/HCPCS code)
- full_letter_text: the complete letter as it would actually be sent, incorporating all of the above in \
professional, formal appeal-letter tone

If the policy match assessment's overall_recommendation is "appeal_not_supported" or \
"insufficient_documentation", still draft the letter using whatever supportive evidence exists, but do not \
overstate certainty — reflect the actual strength of the case honestly in your tone and claims.

Respond ONLY with valid JSON matching this schema:
{
  "patient_claim_reference": str,
  "criteria_addressed": [str, ...],
  "supporting_evidence_citations": [str, ...],
  "request_statement": str,
  "full_letter_text": str
}"""


def build_drafting_prompt(evidence: ExtractedEvidence, match: PolicyMatchResult, revision_feedback: str | None = None) -> str:
    fields_text = "\n".join(f"- {f.field_name}: {f.value} (source: \"{f.verbatim_span}\")" for f in evidence.fields)
    criteria_text = "\n".join(
        f"- [{c.status.upper()}] {c.criterion_summary} — {c.supporting_evidence}"
        for c in match.criteria_assessed
    )
    revision_section = ""
    if revision_feedback:
        revision_section = f"""

IMPORTANT — THIS IS A REVISION. Your previous draft for this case FAILED evaluation for the following
reason(s): {revision_feedback}
Fix these specific issues in this new draft. Do not repeat the same mistake — in particular, if the
failure mentions an ungrounded/fabricated citation, only cite facts that appear verbatim in the extracted
evidence below; if it mentions a missing or silently-dropped criterion, make sure every criterion (met AND
unmet) is explicitly addressed this time."""
    return f"""EXTRACTED CLINICAL EVIDENCE:
{fields_text}

POLICY CRITERIA ASSESSMENT (overall recommendation: {match.overall_recommendation}):
{criteria_text}
{revision_section}

Draft the appeal letter per your instructions, case reference: {evidence.case_id}"""


def draft_appeal(evidence: ExtractedEvidence, match: PolicyMatchResult, revision_feedback: str | None = None) -> AppealDraft:
    """Run Agent 3 given Agent 1 and Agent 2's outputs for a single case.

    `revision_feedback`, when provided (by graph.py on a retry after a
    failed evaluation), is the prior EvaluationResult.failure_summary —
    injected into the prompt so the retry actually targets the specific
    thing that failed, rather than blindly regenerating and hoping."""
    prompt = build_drafting_prompt(evidence, match, revision_feedback)
    parsed = complete_json(DRAFTING_SYSTEM_PROMPT, prompt, tier="strong", max_tokens=3072)  # argument quality matters — strong tier
    # max_tokens bumped from 1536 -> 3072 after a real Day 6 batch run showed
    # genuine truncation (response cut off mid-word) on more detailed cases —
    # 1536 wasn't enough headroom for a full letter + criteria list + citations.

    return AppealDraft(
        case_id=evidence.case_id,
        patient_claim_reference=parsed["patient_claim_reference"],
        criteria_addressed=parsed["criteria_addressed"],
        supporting_evidence_citations=parsed["supporting_evidence_citations"],
        request_statement=parsed["request_statement"],
        full_letter_text=parsed["full_letter_text"],
    )


def check_required_sections(draft: AppealDraft) -> list[str]:
    """Deterministic check (preview of Day 5's D3): are all required sections
    actually present and non-empty? Returns missing/empty section names."""
    missing = []
    if not draft.patient_claim_reference.strip():
        missing.append("patient_claim_reference")
    if not draft.criteria_addressed:
        missing.append("criteria_addressed")
    if not draft.supporting_evidence_citations:
        missing.append("supporting_evidence_citations")
    if not draft.request_statement.strip():
        missing.append("request_statement")
    if not draft.full_letter_text.strip():
        missing.append("full_letter_text")
    return missing


def check_draft_grounding(draft: AppealDraft, evidence: ExtractedEvidence) -> list[str]:
    """Deterministic check (preview of Day 5's D1, applied at the drafting
    step): does every citation the draft claims to use actually match a
    verbatim span from Agent 1's extraction? Returns citations that don't."""
    real_spans = {f.verbatim_span for f in evidence.fields}
    return [c for c in draft.supporting_evidence_citations if c not in real_spans]


if __name__ == "__main__":
    from llm_provider import provider_status
    from extraction_agent import extract_evidence
    from policy_matching_agent import match_policy
    from retrieval import PolicyRetriever

    provider, key_env, ready = provider_status()
    retriever = PolicyRetriever()
    with open(Path(__file__).parent.parent / "data" / "synthetic_cases" / "cases.json") as f:
        cases = json.load(f)
    test_case = cases[0]
    print(f"Test case: {test_case['case_id']} ({test_case['category']})")

    if not ready:
        print(f"\nLLM_PROVIDER={provider}, but {key_env} not set — building the drafting prompt")
        print("from mock evidence/match objects to test structure only.\n")
        from schemas import ExtractedField, PolicyClause, CriterionAssessment
        clauses = retriever.retrieve(test_case["clinical_note"], k=3, category_filter=test_case["category"])
        mock_evidence = ExtractedEvidence(
            case_id=test_case["case_id"], category=test_case["category"],
            fields=[ExtractedField(field_name="mock_field", value="mock_value", verbatim_span="mock span")],
            retrieved_policy_clauses=[PolicyClause(**c) for c in clauses], extraction_notes="",
        )
        mock_match = PolicyMatchResult(
            case_id=test_case["case_id"],
            criteria_assessed=[CriterionAssessment(criterion_summary="mock criterion", status="met", supporting_evidence="mock_field")],
            overall_recommendation="appeal_supported", matching_notes="",
        )
        prompt = build_drafting_prompt(mock_evidence, mock_match)
        print(f"--- Constructed prompt ({len(prompt)} chars) ---")
        print(prompt[:600] + "...")
        print(f"\nSet {key_env} and rerun for the real chained test (extract -> match -> draft).")
    else:
        evidence = extract_evidence(test_case, retriever)
        match = match_policy(evidence)
        draft = draft_appeal(evidence, match)
        print("\n--- Appeal draft ---")
        print(draft.model_dump_json(indent=2))
        missing = check_required_sections(draft)
        ungrounded = check_draft_grounding(draft, evidence)
        if missing:
            print(f"\n⚠ MISSING SECTIONS: {missing}")
        if ungrounded:
            print(f"\n⚠ UNGROUNDED CITATIONS: {ungrounded}")
        if not missing and not ungrounded:
            print("\n✓ All required sections present, all citations grounded.")
