"""
Agent 1 — Evidence Extraction.

Given a case's clinical note (+ its category), retrieves the relevant
policy clauses and asks the LLM to extract only the specific clinical
facts the policy actually cares about, each tied to a verbatim source
span. This verbatim-span requirement is what makes Day 5's grounding
check (D1) possible later — it can't verify a fact against the source
note if the extraction agent didn't say exactly where it came from.

Requires ANTHROPIC_API_KEY to be set in the environment. Everything up
to the actual API call (retrieval, prompt construction, schema
validation of the response) runs and is tested without it; only the
live extraction call itself needs a real key.
"""
import os
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from retrieval import PolicyRetriever
from schemas import ExtractedEvidence, ExtractedField, PolicyClause
from llm_provider import complete_json

EXTRACTION_SYSTEM_PROMPT = """You are a clinical evidence extraction agent for a prior-authorization \
appeal system. You will be given a clinical note and relevant excerpts from a payer coverage policy.

Your ONLY job is to extract the specific clinical facts from the note that are relevant to the policy \
criteria shown to you. For each fact you extract:
- Give it a short field_name (e.g. "conservative_treatment_duration_weeks")
- Give its value
- Give the EXACT verbatim substring from the clinical note that supports it — copy it exactly, \
character for character, do not paraphrase or summarize the source span.

Do NOT extract a fact you cannot point to an exact verbatim span for. Do NOT infer facts that aren't \
stated in the note, even if they seem clinically likely. If the note is ambiguous or missing information \
relevant to a policy criterion, say so in extraction_notes rather than guessing.

Respond ONLY with valid JSON matching this schema:
{
  "fields": [{"field_name": str, "value": str, "verbatim_span": str}, ...],
  "extraction_notes": str
}"""


def build_extraction_prompt(clinical_note: str, policy_clauses: list[dict]) -> str:
    policy_text = "\n\n".join(f"[{c['source_doc']}]\n{c['text']}" for c in policy_clauses)
    return f"""RELEVANT POLICY EXCERPTS:
{policy_text}

CLINICAL NOTE:
{clinical_note}

Extract the clinical facts relevant to the policy criteria above, per your instructions."""


def extract_evidence(case: dict, retriever: PolicyRetriever) -> ExtractedEvidence:
    """Run Agent 1 on a single case. Provider is selected via the LLM_PROVIDER
    env var (see llm_provider.py) — defaults to Gemini's free tier."""
    policy_clauses = retriever.retrieve(
        case["clinical_note"], k=4, category_filter=case["category"]
    )
    prompt = build_extraction_prompt(case["clinical_note"], policy_clauses)

    raw_text = complete_json(EXTRACTION_SYSTEM_PROMPT, prompt)
    parsed = json.loads(raw_text)  # will raise clearly if the model didn't return valid JSON

    return ExtractedEvidence(
        case_id=case["case_id"],
        category=case["category"],
        fields=[ExtractedField(**f) for f in parsed["fields"]],
        retrieved_policy_clauses=[PolicyClause(**c) for c in policy_clauses],
        extraction_notes=parsed.get("extraction_notes", ""),
    )


def verify_grounding(evidence: ExtractedEvidence, clinical_note: str) -> list[str]:
    """Deterministic check (this is Day 5's D1 check, done early as a sanity gate
    on the extraction agent itself): does every verbatim_span actually appear in
    the source note? Returns a list of field_names that fail — empty list = all good."""
    failures = []
    for field in evidence.fields:
        if field.verbatim_span not in clinical_note:
            failures.append(field.field_name)
    return failures


if __name__ == "__main__":
    retriever = PolicyRetriever()
    print(f"Retriever ready: {len(retriever.chunks)} policy chunks loaded.\n")

    with open(Path(__file__).parent.parent / "data" / "synthetic_cases" / "cases.json") as f:
        cases = json.load(f)
    test_case = cases[0]
    print(f"Test case: {test_case['case_id']} ({test_case['category']})")

    from llm_provider import provider_status
    provider, key_env, ready = provider_status()

    if not ready:
        print(f"\nLLM_PROVIDER={provider}, but {key_env} not set — running retrieval + prompt")
        print("construction only (the part that's testable without a live API key).\n")
        policy_clauses = retriever.retrieve(
            test_case["clinical_note"], k=4, category_filter=test_case["category"]
        )
        prompt = build_extraction_prompt(test_case["clinical_note"], policy_clauses)
        print("--- Retrieved policy clauses ---")
        for c in policy_clauses:
            print(f"  [{c['relevance_score']}] {c['source_doc']}")
        print(f"\n--- Constructed prompt ({len(prompt)} chars) ---")
        print(prompt[:600] + "...")
        print(f"\nSet {key_env} and rerun this file to test the live extraction call.")
    else:
        evidence = extract_evidence(test_case, retriever)
        print("\n--- Extracted evidence ---")
        print(evidence.model_dump_json(indent=2))
        failures = verify_grounding(evidence, test_case["clinical_note"])
        if failures:
            print(f"\n⚠ GROUNDING CHECK FAILED for fields: {failures}")
        else:
            print("\n✓ Grounding check passed — every extracted field's span is verbatim in the note.")
