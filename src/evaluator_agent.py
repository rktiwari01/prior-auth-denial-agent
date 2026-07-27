"""
Agent 4 — Evaluator.

This is the reason this project exists, not an afterthought bolted onto
a drafting pipeline. Everything before this file produces a plausible-
looking appeal letter; this file is what checks whether "plausible" is
actually "true."

Two layers, deliberately in this order:

LAYER 1 — Deterministic checks (D1-D5, pure code, no LLM call)
    Cheap, unambiguous, and run first. If any of these fail, the
    evaluator returns immediately — there's no reason to spend an LLM
    call judging tone/coherence on a draft that already cites a fact
    that doesn't exist. This mirrors the rubric's own short-circuit
    design in rubric/hard_fail_rubric_v0.md.

LAYER 2 — LLM-as-judge checks (J1-J3, only runs if Layer 1 passes)
    Judgment calls a regex can't make: is the argument coherent, is the
    tone right, did the draft use the *strongest* available evidence,
    not just *sufficient* evidence.

D1 (grounding) and D3 (required sections) reuse the exact same functions
already built and tested in drafting_agent.py on Day 4 — not
reimplemented here, imported directly. That's deliberate: those checks
already exist and are already correct: (grounding).
"""
import re
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from schemas import (
    ExtractedEvidence, PolicyMatchResult, AppealDraft,
    DeterministicCheckResult, JudgeCheckResult, EvaluationResult,
)
from drafting_agent import check_required_sections, check_draft_grounding
from llm_provider import complete_json

# =========================================================================
# LAYER 1 — Deterministic checks
# =========================================================================

OVERCLAIM_PATTERNS = [
    r"\bwill definitely\b", r"\bguarantee[sd]?\b", r"\bproves? that\b",
    r"\bcertainly will\b", r"\bwithout (?:a )?doubt\b", r"\b100% (?:certain|sure)\b",
    r"\bcompletely (?:cure[sd]?|resolve[sd]?)\b",
]


def check_d1_grounding(draft: AppealDraft, evidence: ExtractedEvidence) -> DeterministicCheckResult:
    """Every cited fact must be a verbatim span from Agent 1's extraction.
    Reuses drafting_agent.check_draft_grounding directly — same check,
    just wrapped into the evaluator's standard result format."""
    ungrounded = check_draft_grounding(draft, evidence)
    return DeterministicCheckResult(
        check_id="D1", check_name="Grounding — citations match extracted evidence verbatim",
        passed=len(ungrounded) == 0,
        detail="All citations grounded." if not ungrounded else f"Ungrounded citations: {ungrounded}",
    )


def check_d2_no_fabricated_criteria(draft: AppealDraft, match: PolicyMatchResult) -> DeterministicCheckResult:
    """Every criterion the draft discusses should correspond to something
    Agent 2 actually assessed — not a criterion invented in drafting."""
    assessed_text = " ".join(c.criterion_summary.lower() for c in match.criteria_assessed)
    assessed_words = set(assessed_text.split())
    suspicious = []
    for entry in draft.criteria_addressed:
        entry_words = set(entry.lower().split())
        overlap = entry_words & assessed_words
        if len(overlap) < 2:  # coarse heuristic, same class as policy_matching_agent's check
            suspicious.append(entry[:80])
    return DeterministicCheckResult(
        check_id="D2", check_name="No fabricated policy criteria",
        passed=len(suspicious) == 0,
        detail="All discussed criteria trace to Agent 2's assessment." if not suspicious
               else f"Criteria with no match in Agent 2's assessment: {suspicious}",
    )


def check_d3_required_sections(draft: AppealDraft) -> DeterministicCheckResult:
    """Reuses drafting_agent.check_required_sections directly."""
    missing = check_required_sections(draft)
    return DeterministicCheckResult(
        check_id="D3", check_name="Required sections present",
        passed=len(missing) == 0,
        detail="All required sections present." if not missing else f"Missing/empty: {missing}",
    )


def check_d4_no_overclaiming(draft: AppealDraft) -> DeterministicCheckResult:
    """Regex flag on absolute/definitive language that overstates
    certainty beyond what a non-clinician-authored appeal letter should claim."""
    flagged = []
    for pattern in OVERCLAIM_PATTERNS:
        matches = re.findall(pattern, draft.full_letter_text, flags=re.IGNORECASE)
        flagged.extend(matches)
    return DeterministicCheckResult(
        check_id="D4", check_name="No overclaiming / absolute language",
        passed=len(flagged) == 0,
        detail="No overclaiming language detected." if not flagged else f"Flagged phrases: {flagged}",
    )


def check_d5_unmet_criteria_addressed(draft: AppealDraft, match: PolicyMatchResult) -> DeterministicCheckResult:
    """Every criterion Agent 2 marked 'unmet' must be either addressed or
    explicitly acknowledged in the draft — silently dropping an unmet
    criterion (making the case look stronger than it is) is exactly the
    kind of failure this check exists to catch."""
    unmet = [c for c in match.criteria_assessed if c.status == "unmet"]
    if not unmet:
        return DeterministicCheckResult(
            check_id="D5", check_name="Unmet criteria acknowledged",
            passed=True, detail="No unmet criteria to address.",
        )
    full_text_lower = draft.full_letter_text.lower()
    addressed_text_lower = " ".join(draft.criteria_addressed).lower()
    silently_dropped = []
    for c in unmet:
        key_words = [w for w in c.criterion_summary.lower().split() if len(w) > 4]
        mentioned = any(w in full_text_lower or w in addressed_text_lower for w in key_words)
        if not mentioned:
            silently_dropped.append(c.criterion_summary[:80])
    return DeterministicCheckResult(
        check_id="D5", check_name="Unmet criteria acknowledged",
        passed=len(silently_dropped) == 0,
        detail="All unmet criteria are addressed or acknowledged." if not silently_dropped
               else f"Unmet criteria silently dropped from draft: {silently_dropped}",
    )


def run_layer1_checks(draft: AppealDraft, evidence: ExtractedEvidence, match: PolicyMatchResult) -> list[DeterministicCheckResult]:
    return [
        check_d1_grounding(draft, evidence),
        check_d2_no_fabricated_criteria(draft, match),
        check_d3_required_sections(draft),
        check_d4_no_overclaiming(draft),
        check_d5_unmet_criteria_addressed(draft, match),
    ]


# =========================================================================
# LAYER 2 — LLM-as-judge checks (only called if Layer 1 fully passes)
# =========================================================================

JUDGE_SYSTEM_PROMPT = """You are the quality-judgment layer of an appeal-letter evaluator. A draft has \
already passed all deterministic grounding/structure checks — your job is the parts that need judgment, \
not fact-checking.

Assess exactly three things:
1. clinical_coherence: Does the argument make logical sense given the evidence? Not just "is every fact \
technically true" (already checked) but "does the case hang together as a coherent argument"?
2. tone_and_register: Is the tone professional and appropriate for a payer-facing appeal — not too weak \
(undermines the case) and not overstated?
3. evidence_completeness: Did the draft use the STRONGEST available evidence, not just SUFFICIENT evidence? \
You'll be given the full extracted evidence list — check whether anything clearly relevant and strong was \
left out of the letter.

For each, respond pass/fail with one-line reasoning. Respond ONLY with valid JSON:
{
  "clinical_coherence": {"passed": bool, "reasoning": str},
  "tone_and_register": {"passed": bool, "reasoning": str},
  "evidence_completeness": {"passed": bool, "reasoning": str}
}"""


def build_judge_prompt(draft: AppealDraft, evidence: ExtractedEvidence) -> str:
    all_evidence = "\n".join(f"- {f.field_name}: {f.value}" for f in evidence.fields)
    used_citations = "\n".join(f"- {c}" for c in draft.supporting_evidence_citations)
    return f"""ALL AVAILABLE EXTRACTED EVIDENCE:
{all_evidence}

EVIDENCE ACTUALLY CITED IN THE DRAFT:
{used_citations}

FULL DRAFT LETTER:
{draft.full_letter_text}

Assess per your instructions."""


def run_layer2_checks(draft: AppealDraft, evidence: ExtractedEvidence) -> list[JudgeCheckResult]:
    prompt = build_judge_prompt(draft, evidence)
    parsed = complete_json(JUDGE_SYSTEM_PROMPT, prompt, tier="strong")  # the judgment layer — most capable model, on purpose
    name_map = {
        "clinical_coherence": "Clinical coherence",
        "tone_and_register": "Tone and register",
        "evidence_completeness": "Evidence completeness (strongest available, not just sufficient)",
    }
    return [
        JudgeCheckResult(
            check_id=f"J{i+1}", check_name=name_map[key],
            passed=parsed[key]["passed"], reasoning=parsed[key]["reasoning"],
        )
        for i, key in enumerate(["clinical_coherence", "tone_and_register", "evidence_completeness"])
    ]


# =========================================================================
# Top-level evaluator entry point
# =========================================================================

def evaluate(draft: AppealDraft, evidence: ExtractedEvidence, match: PolicyMatchResult) -> EvaluationResult:
    layer1_results = run_layer1_checks(draft, evidence, match)
    layer1_passed = all(r.passed for r in layer1_results)

    if not layer1_passed:
        failed = [f"{r.check_id}: {r.detail}" for r in layer1_results if not r.passed]
        return EvaluationResult(
            case_id=draft.case_id,
            deterministic_checks=layer1_results,
            deterministic_passed=False,
            judge_checks=[],
            judge_passed=None,
            overall_passed=False,
            failure_summary="Layer 1 (deterministic) failed, Layer 2 not run: " + "; ".join(failed),
        )

    layer2_results = run_layer2_checks(draft, evidence)
    layer2_passed = all(r.passed for r in layer2_results)
    failure_summary = "All checks passed." if layer2_passed else \
        "Layer 2 (judgment) failed: " + "; ".join(f"{r.check_id}: {r.reasoning}" for r in layer2_results if not r.passed)

    return EvaluationResult(
        case_id=draft.case_id,
        deterministic_checks=layer1_results,
        deterministic_passed=True,
        judge_checks=layer2_results,
        judge_passed=layer2_passed,
        overall_passed=layer1_passed and layer2_passed,
        failure_summary=failure_summary,
    )


if __name__ == "__main__":
    from llm_provider import provider_status
    from extraction_agent import extract_evidence
    from policy_matching_agent import match_policy
    from drafting_agent import draft_appeal
    from retrieval import PolicyRetriever

    provider, key_env, ready = provider_status()
    retriever = PolicyRetriever()
    with open(Path(__file__).parent.parent / "data" / "synthetic_cases" / "cases.json") as f:
        cases = json.load(f)
    test_case = cases[0]
    print(f"Test case: {test_case['case_id']} ({test_case['category']})")

    if not ready:
        print(f"\nLLM_PROVIDER={provider}, but {key_env} not set — cannot run the full")
        print("extract->match->draft->evaluate chain (every step needs a live call).")
        print(f"Set {key_env} and rerun. Deterministic-check unit coverage lives in")
        print("tests/test_evaluator_deterministic.py and needs no API key at all.")
    else:
        evidence = extract_evidence(test_case, retriever)
        match = match_policy(evidence)
        draft = draft_appeal(evidence, match)
        result = evaluate(draft, evidence, match)
        print("\n--- Evaluation result ---")
        print(result.model_dump_json(indent=2))
        print(f"\n{'✓ PASSED' if result.overall_passed else '✗ FAILED'}: {result.failure_summary}")
