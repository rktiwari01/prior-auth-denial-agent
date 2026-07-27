"""
Agent 2 — Policy Matching.

Given Agent 1's extracted evidence for a case, determines which specific
policy criteria are met, unmet, or ambiguous, and produces an overall
recommendation. This is deliberately a separate agent from extraction
(not one combined LLM call) so each has a narrow, checkable job: Agent 1
only extracts facts with verbatim grounding, Agent 2 only reasons about
those facts against policy — matching the same separation-of-concerns
that makes the eventual evaluator agent (Day 5) able to check each step
independently rather than auditing one large opaque judgment.

Requires ANTHROPIC_API_KEY. Prompt construction and schema validation are
testable without it; only the live call needs a real key.
"""
import os
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from schemas import ExtractedEvidence, PolicyMatchResult, CriterionAssessment
from llm_provider import complete_json

MATCHING_SYSTEM_PROMPT = """You are a policy-matching agent for a prior-authorization appeal system. \
You will be given a set of clinical facts already extracted from a patient's note (with each fact tied \
to its source), plus the relevant payer policy excerpts.

Your ONLY job is to assess each distinct policy criterion against the extracted facts, and classify it as:
- "met": the extracted facts clearly satisfy this criterion
- "unmet": the extracted facts clearly do NOT satisfy this criterion
- "ambiguous": the extracted facts are insufficient to determine either way

For each criterion, cite which specific extracted field(s) support your assessment, or what's missing.

Do NOT invent facts not present in the extracted evidence — you may only reason over what Agent 1 already \
extracted. If a criterion can't be assessed because Agent 1 didn't extract a relevant fact, mark it \
"ambiguous" and say what's missing, don't assume it in either direction.

Then give an overall_recommendation:
- "appeal_supported": at least one full criterion pathway is clearly met
- "appeal_not_supported": the criteria are clearly and unambiguously unmet
- "insufficient_documentation": too much is ambiguous to make a supported case either way

Respond ONLY with valid JSON matching this schema:
{
  "criteria_assessed": [{"criterion_summary": str, "status": "met"|"unmet"|"ambiguous", "supporting_evidence": str}, ...],
  "overall_recommendation": "appeal_supported"|"appeal_not_supported"|"insufficient_documentation",
  "matching_notes": str
}"""


def build_matching_prompt(evidence: ExtractedEvidence) -> str:
    fields_text = "\n".join(f"- {f.field_name}: {f.value}" for f in evidence.fields)
    policy_text = "\n\n".join(
        f"[{c.source_doc}]\n{c.text}" for c in evidence.retrieved_policy_clauses
    )
    extraction_note = f"\n\nExtraction agent's own note: {evidence.extraction_notes}" if evidence.extraction_notes else ""
    return f"""RELEVANT POLICY EXCERPTS:
{policy_text}

EXTRACTED CLINICAL FACTS (from Agent 1):
{fields_text}{extraction_note}

Assess each distinct policy criterion against these facts, per your instructions."""


def match_policy(evidence: ExtractedEvidence) -> PolicyMatchResult:
    """Run Agent 2 on Agent 1's output for a single case. Provider is
    selected via the LLM_PROVIDER env var (see llm_provider.py)."""
    prompt = build_matching_prompt(evidence)
    parsed = complete_json(MATCHING_SYSTEM_PROMPT, prompt, tier="light")  # structured classification — light tier is enough

    return PolicyMatchResult(
        case_id=evidence.case_id,
        criteria_assessed=[CriterionAssessment(**c) for c in parsed["criteria_assessed"]],
        overall_recommendation=parsed["overall_recommendation"],
        matching_notes=parsed.get("matching_notes", ""),
    )


def check_no_fabricated_criteria(result: PolicyMatchResult, policy_clauses_text: str) -> list[str]:
    """Lightweight deterministic sanity check (a preview of Day 5's D2 check):
    does each assessed criterion summary share any real vocabulary with the
    actual policy text, or does it look like it came from nowhere? This is a
    coarse heuristic here, not the real D2 check (which will match against a
    structured criterion list) — good enough to catch a completely
    off-the-rails response during Day 3 development."""
    suspicious = []
    policy_words = set(policy_clauses_text.lower().split())
    for c in result.criteria_assessed:
        crit_words = set(c.criterion_summary.lower().split())
        overlap = crit_words & policy_words
        if len(overlap) < 2:
            suspicious.append(c.criterion_summary)
    return suspicious


if __name__ == "__main__":
    from extraction_agent import extract_evidence
    from retrieval import PolicyRetriever

    retriever = PolicyRetriever()
    with open(Path(__file__).parent.parent / "data" / "synthetic_cases" / "cases.json") as f:
        cases = json.load(f)
    test_case = cases[0]
    print(f"Test case: {test_case['case_id']} ({test_case['category']})")

    from llm_provider import provider_status
    provider, key_env, ready = provider_status()

    if not ready:
        print(f"\nLLM_PROVIDER={provider}, but {key_env} not set — building the matching prompt")
        print("from a MOCK evidence object (using the case's known fields directly) to test structure only.\n")
        from schemas import ExtractedField, PolicyClause
        clauses = retriever.retrieve(test_case["clinical_note"], k=3, category_filter=test_case["category"])
        mock_evidence = ExtractedEvidence(
            case_id=test_case["case_id"],
            category=test_case["category"],
            fields=[ExtractedField(field_name="mock_field", value="mock_value", verbatim_span="mock")],
            retrieved_policy_clauses=[PolicyClause(**c) for c in clauses],
            extraction_notes="",
        )
        prompt = build_matching_prompt(mock_evidence)
        print(f"--- Constructed prompt ({len(prompt)} chars) ---")
        print(prompt[:600] + "...")
        print(f"\nSet {key_env} and run run_day3_batch.py for the real chained test.")
    else:
        evidence = extract_evidence(test_case, retriever)
        result = match_policy(evidence)
        print("\n--- Policy match result ---")
        print(result.model_dump_json(indent=2))
