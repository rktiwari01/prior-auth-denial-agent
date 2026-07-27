# Prior-Authorization Denial Appeal Agent

**A multi-agent LangGraph system that drafts evidence-backed insurance
appeal letters — with a dedicated evaluator agent that checks every draft
against a hard-fail rubric before a human ever sees it.**

## Why this exists

U.S. healthcare systems spend an estimated **$31 billion/year** on prior
authorization processes, and hospitals report **$5–10M/year** in denied
claims — with 30–40% of denials estimated as recoverable on appeal, but
left unaddressed due to limited staffing. This project explores whether
an agentic pipeline can do the evidence-gathering and drafting work,
*without* introducing the thing that makes AI risky in healthcare:
ungrounded or hallucinated claims in a document that gets submitted to a
payer.

That's the actual point of this project — not "an LLM writes an appeal
letter," but **"can an agent's output be verified before it's trusted,"**
applied to a domain where getting that wrong has real consequences.

## Architecture

```
Denial letter + clinical note
        │
        ▼
Evidence extraction agent  (RAG over the clinical note)
        │
        ▼
Policy matching agent      (RAG over payer policy criteria)
        │
        ▼
Appeal drafting agent      (drafts the structured appeal)
        │
        ▼
Evaluator agent            (hard-fail rubric check — deterministic
        │                   grounding checks + LLM-as-judge)
   ┌────┴────┐
  pass       fail → back to drafting agent (max 2 retries)
   │
   ▼
Human review → submitted appeal
```

*(As of Day 6, this is the actual `graph.py` wiring, not just a plan — the
retry loop is a real LangGraph conditional edge, proven to terminate via
a mocked always-failing test in `tests/test_graph_retry_loop.py`.)*

Every fact the appeal-drafting agent cites must trace back to a verbatim
span in the extraction agent's output — the evaluator's grounding check
verifies this programmatically, not just by "asking the model if it's
sure."

## Status

| Day | Deliverable | Status |
|---|---|---|
| 1 | Policy research (real CMS LCD/NCD criteria), synthetic test data, hard-fail rubric | ✅ |
| 2 | Retrieval layer + evidence extraction agent | ✅ |
| 3 | Policy matching agent, second data source (Synthea), free-tier LLM provider layer | ✅ |
| 4 | Appeal drafting agent + first LangGraph state machine | ✅ |
| 5 | Evaluator agent (the core differentiator) | ✅ |
| 6 | Conditional routing + retry loop | ✅ |
| 7 | Batch testing across all cases | 🟡 tooling built, awaiting a full run (blocked on free-tier daily quota reset) |
| 8 | Streamlit demo UI | ⬜ |
| 9 | Real MIMIC-IV data (pending PhysioNet credentialing) | ⬜ |
| 10 | Documentation, results writeup, demo video | ⬜ |

## Tech stack

`LangGraph` (agent orchestration) · `Pydantic` (structured agent-to-agent
contracts) · `scikit-learn` TF-IDF (retrieval — chosen over embedding
APIs for zero-dependency portability; see `src/retrieval.py`) ·
Gemini / Groq / OpenRouter / Claude (provider-agnostic LLM layer, free
tier by default — see `src/llm_provider.py`) · `Synthea` (MIT-licensed
synthetic patient data, see `src/template_synthea_cases.py`)

## Data honesty

Every dataset used here is either fully synthetic (hand-authored or
Synthea-generated) or genuinely public (CMS coverage policy text). No
real patient data appears anywhere in this repo. Full provenance detail
in the section below.

---

