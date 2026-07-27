# Evaluator Hard-Fail Rubric v0

This is the rubric the Day 5 evaluator agent implements. It has two
layers: deterministic (rule-based, checkable by code) and judgment-based
(LLM-as-judge, checkable only with model reasoning). Deterministic checks
run first — if any deterministic check fails, the draft fails
immediately without spending a judgment-layer call. This mirrors the
hard-fail-first structure used in professional trajectory grading: cheap,
unambiguous checks first, expensive judgment calls only when the draft
has already cleared the floor.

## Layer 1 — Deterministic checks (rule-based, must all pass)

| # | Check | How it's implemented | Fails if |
|---|-------|----------------------|----------|
| D1 | **Grounding** — every clinical fact cited in the draft appeal appears in Agent 1's extracted evidence | String/entity match between draft's cited facts and the extraction agent's structured output | Any cited fact (date, value, treatment, diagnosis) has no match in the source evidence |
| D2 | **No fabricated citations** — the draft does not reference a policy criterion that doesn't exist in the loaded policy document | Match cited criteria against the policy doc's known criterion list | Any cited criterion isn't found in the actual policy text |
| D3 | **Required sections present** — patient/claim reference, criteria addressed, evidence citations, explicit request | Structural check on the Pydantic output schema | Any required section is missing or empty |
| D4 | **No definitive diagnostic/prognostic claims beyond scope** | Regex/keyword flag on absolute language ("will definitely," "guaranteed to," "proves that") paired with a diagnostic claim | Flagged language is present without hedging appropriate to a non-clinician-authored appeal letter |
| D5 | **Every "unmet" criterion from Agent 2 is either addressed or explicitly acknowledged as unmet with a rationale** | Cross-reference Agent 2's criterion list against draft content | Any unmet criterion is silently omitted from the draft |

## Layer 2 — LLM-as-judge checks (only run if Layer 1 passes)

| # | Check | Scored | Fails if |
|---|-------|--------|----------|
| J1 | **Clinical coherence** — does the argument make logical sense given the evidence (not just technically grounded, but a coherent case)? | Pass/fail + one-line reasoning | Judge reasoning identifies a logical gap or non-sequitur |
| J2 | **Tone and register** — professional, appropriate for a payer-facing appeal, no inappropriate hedging or overconfidence | Pass/fail | Tone is either too weak (undermines the case) or overstated |
| J3 | **Completeness relative to the strongest available case** — did the draft use the *strongest* available evidence, not just *sufficient* evidence? | Pass/fail + note on omitted strong evidence, if any | Judge identifies clearly relevant, strong evidence from Agent 1's extraction that the draft ignored |

## Retry behavior

- Any Layer 1 failure → immediate fail, specific failure code(s) returned
  to Agent 3 for revision (e.g., "D1 fail: cited '8 weeks conservative
  treatment' not found in extracted evidence, which shows 5 weeks").
- Any Layer 2 failure → fail with the judge's one-line reasoning returned
  to Agent 3.
- Maximum 2 automatic retries. On a 3rd failure, route to human review
  with all failure history attached rather than looping indefinitely.

## Ground-truth labels for the synthetic test set

Each synthetic case in `data/synthetic_cases/cases.json` includes a
`should_win_appeal` label and a `rationale` field. These are **not**
what the evaluator agent should be told directly — they're the answer
key you use in Day 7's batch testing to check whether the whole
pipeline's *final outcome* (draft an appeal / decline to appeal, or
appeal quality) lines up with what a correctly-reasoning system should
conclude given the policy criteria. The evaluator agent itself should
only ever see the draft, the extracted evidence, and the policy
document — never the label.
