# Prior-Authorization Denial Appeal Agent

Multi-agent LangGraph system that reads a denial letter + clinical note,
extracts evidence, matches it against payer policy criteria, drafts an
appeal, and runs every draft through an evaluator agent with hard-fail
rubric checks before it reaches a human.

This is the Day 1 scaffold — data, policy criteria, and evaluation
rubric are in place; agent code comes Days 2–6.

## What's here

```
data/
  policies/
    lumbar_mri_criteria.md              # Category 1 policy, real CMS LCD basis
    power_wheelchair_criteria.md         # Category 2 policy, real CMS LCD/NCD basis
    outpatient_pt_kx_threshold_criteria.md  # Category 3 policy, real CMS 2026 threshold basis
  synthetic_cases/
    cases.json                           # 20 labeled synthetic (denial letter, clinical note) pairs
rubric/
  hard_fail_rubric_v0.md                 # Evaluator agent's rubric — Layer 1 deterministic, Layer 2 LLM-judge
generate_cases.py                        # Script that produced cases.json (for provenance/reproducibility)
```

## Data provenance (be precise about this — an interviewer will ask)

- **Policy criteria**: extracted and paraphrased from real, current CMS
  Local Coverage Determinations, National Coverage Determinations, and
  billing/coding articles (specific LCD/NCD numbers cited in each policy
  file). Real policy language, not invented.
- **Synthetic cases — two independent sources, both tagged for provenance:**
  - `cases.json` — hand-authored fictional patients/scenarios, written to
    test specific real policy criteria (including deliberate "should not
    win" cases). No real patient data of any kind.
  - `cases_synthea.json` — templated from [Synthea](https://github.com/synthetichealth/synthea)
    (MIT-licensed, fully synthetic patient generator). Real generated
    patients with genuine SNOMED-coded conditions and dated procedure/device
    records, converted to note-style prose by `src/template_synthea_cases.py`.
    Regenerate via: `java -jar synthea-with-dependencies.jar -p 300 ...`
    then `python3 src/template_synthea_cases.py <csv_dir>`. See that
    script's docstring for why Synthea was chosen over MTSamples
    (copyright: MTSamples content isn't licensed for bulk redistribution,
    so it's not bundled in this repo — run your own local scrape against
    mtsamples.com if you want that note style, and keep it out of
    anything you publish).
  - Every case in both files has all-fictional patient identifiers. No
    real patient data of any kind appears anywhere in this repo.
- **Real clinical note text** (MIMIC-IV-Note): not yet integrated —
  requires PhysioNet credentialed access (see below), currently blocked
  on finding a reference for the credentialing application. Not on the
  critical path — everything in Days 2–8 works fully on the two
  synthetic sources above.

## Getting PhysioNet / MIMIC-IV credentialed access (do this today — it has lead time)

1. Create a PhysioNet account: https://physionet.org/register/
2. Complete the required training: **CITI "Data or Specimens Only
   Research"** course (physionet.org/about/citi-course/ has the exact
   enrollment path). This typically takes 3-6 hours of coursework and
   may take a few days to get institutionally approved depending on your
   CITI account setup — start it now, don't wait until Day 9.
3. Once CITI training is complete, go to the MIMIC-IV project page
   (physionet.org/content/mimic-iv/) and request credentialed access,
   which includes signing the **PhysioNet Credentialed Health Data Use
   Agreement**.
4. Approval timelines vary — budget up to ~2 weeks. If it's not through
   by Day 9, that day's fallback plan (MIMIC-IV Demo + synthetic data,
   both already usable today with zero credentialing) still gives you a
   complete, honest, demoable project.
5. In the meantime, `physionet.org/content/mimic-iv-demo/` is available
   right now with zero credentialing — 100-patient subset, structured
   data only (no free-text notes), useful for grounding ICD/CPT codes
   even before full access comes through.

## LLM provider (free by default, open-source options available)

Agent calls go through `src/llm_provider.py`. Four options, each a real
tradeoff — pick based on what matters more to you right now:

| Provider | Model is open-weight? | Cost | Setup |
|---|---|---|---|
| **Ollama** (`LLM_PROVIDER=ollama`) | ✅ Yes — runs Llama/Mistral/Qwen etc. locally | ✅ Free, no API at all, no rate limits (bounded only by your hardware) | Install Ollama, `ollama pull llama3.1:8b`, `ollama serve` — no key needed |
| **Groq** | ✅ Yes — hosts open-weight Llama 3.3 70B | ✅ Free tier (tighter daily cap) | `console.groq.com` — free key, no card |
| **OpenRouter** | ✅ Yes — free-tier open-weight models | ✅ Free tier | `openrouter.ai` — free key, no card |
| **Gemini** (default) | ❌ No — closed-weight, just free to call | ✅ Most generous free quota (~1,500 req/day) | `aistudio.google.com/apikey` — free key, no card |
| Anthropic | ❌ No — closed-weight, paid | ❌ Paid (occasional $5 trial credit) | `console.anthropic.com` |

**If "open source" matters all the way down to the model weights, use
Ollama or Groq, not Gemini** — Gemini is free to call but the model
itself is proprietary. Gemini stayed the *default* here purely for its
higher free daily quota during heavy batch-testing days; switch anytime
by editing one line in `.env`, no code changes:

```bash
cp .env.example .env
# edit .env: set LLM_PROVIDER=ollama (or groq / openrouter / gemini / anthropic)
# and fill in the matching API key line — only one is required
```

`.env` is gitignored and loads automatically (via `python-dotenv`) every
time you run anything in this project — set it once, it survives across
terminal sessions and reboots. (If you'd rather not use a `.env` file,
`export LLM_PROVIDER=...` / `$env:LLM_PROVIDER=...` still works too, but
only for that one terminal session.)

Every dependency in this project (`scikit-learn`, `Pydantic`, `LangGraph`,
the `openai` client SDK) is itself open source, regardless of which
provider you point it at — the tradeoff table above is specifically about
the *model* being called, not the code calling it.

Caveat on Gemini specifically: Google's free tier may use your prompts to
improve their models (paid tier opts out). Fine for this project's
synthetic/public data — not a habit to carry into anything sensitive.

### Testing your provider setup

Before running a full batch, confirm connectivity with one command:

```bash
python3 src/test_providers.py
```

This tests every provider you have a key set for (others show as
`SKIPPED`, not an error) with one minimal real call each, and reports
`OK`/`FAILED` with the actual response or error. Useful both the first
time you set a key up, and any time a batch run starts failing partway
through — run this first to isolate "provider is down/misconfigured"
from "something's actually wrong in the agent code."

Switching which provider the whole pipeline uses — extraction, matching,
drafting, and every batch/graph script — is one line in `.env`, no code
changes anywhere:
```
LLM_PROVIDER=groq   # or gemini / openrouter / ollama / anthropic
```
This isn't a per-file setting you need to remember to update in multiple
places — every agent reads it fresh at call time via `llm_provider.py`,
so the graph in `graph.py` and every batch runner automatically follow
whatever's in `.env`, with nothing else to configure.

### Model tiering

Not every agent call gets the same model. Each call specifies a `tier`:

| Tier | Used by | Why |
|---|---|---|
| `light` | extraction, policy matching | Mechanical, structured tasks — pull a fact, classify a criterion. A smaller/cheaper model handles these well. |
| `strong` | drafting, evaluator Layer-2 judgment | Argument quality and judgment reliability actually matter here — the evaluator specifically gets the best available model, since its correctness is what the whole pipeline's trustworthiness rests on. |

This mirrors the project's own thesis directly: not every step deserves
the same scrutiny or the same resources. Configured per-provider in
`PROVIDER_CONFIG` inside `llm_provider.py` — e.g. Gemini's `light` tier
uses `gemini-3.1-flash-lite`, `strong` uses `gemini-3.5-flash`.

One practical bonus, not just a cost/quality tradeoff: Gemini's free-tier
rate limits are confirmed **per-model**, not per-project (verified from a
real 429 error's own message: `limit: 5, model: gemini-3.5-flash`) — so
routing extraction/matching to the lighter model gives them a genuinely
separate request budget, not just a cheaper one. `llm_provider.py`'s
rate limiter tracks usage per `(provider, model)` pair for exactly this
reason.

### Observability — LangSmith tracing (optional)

Every call in `complete_json` is wrapped in `@traceable`. With
`LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` set in `.env` (free
account at smith.langchain.com), every call — system prompt, user
prompt, tier, model, output, latency — is logged and viewable per-run.
With those unset (the default), `@traceable` is a no-op — zero behavior
change, nothing extra happens, this is safe to leave in place whether or
not you use LangSmith.

Worth knowing why this needed to be added explicitly rather than "just
working" from LangGraph alone: LangSmith's automatic zero-code tracing
instruments LangChain's own wrapped client classes (`ChatAnthropic`,
`ChatOpenAI`, etc.) — this project calls the raw `anthropic` and `openai`
SDKs directly instead (a deliberate earlier choice, to keep the provider
abstraction thin), so those calls need the explicit `@traceable` wrapper
to show up in LangSmith at all.

## Scaling considerations (documented, not built — see reasoning below)

This project is intentionally sized for what it's actually for: a
portfolio/evaluation-focused build, not a production deployment. Hitting
Gemini's free-tier 5 requests/minute limit during Day 5 batch testing
surfaced a real, useful question — what would actually need to change to
run this at real volume? Answering that clearly is worth more here than
half-building infrastructure the project doesn't need. Four separate
constraints, each with a different fix:

**Addendum from Day 6 — a second, separate limit surfaced in production
testing.** The per-minute limit above turned out not to be the only
ceiling: a real Day 6 batch run hit a **per-DAY** quota (20 requests/day
for `gemini-3.5-flash`, confirmed from the error's own `quotaId:
GenerateRequestsPerDayPerProjectPerModel`) that the rate limiter had no
awareness of. Worse, the bug wasn't just "no handling" — every graph
node caught this exception the same as any other per-case failure,
which meant the batch runner kept calling the API for 21 more cases
against an already-dead quota instead of stopping. Fixed by giving this
its own exception type (`DailyQuotaExhaustedError`) that explicitly
propagates past every node's generic error handling and is caught at
the batch-runner level to stop the whole run — see
`tests/test_graph_retry_loop.py::test_daily_quota_error_propagates_through_graph_instead_of_being_swallowed`
for the test that proves this specific failure can't happen again. The
general lesson: a per-minute rate limiter is necessary but not
sufficient — daily/monthly quotas are a structurally different
constraint (no amount of waiting within a session fixes them) and need
their own detection and their own response (stop, don't retry).

**1. Provider tier.** 5 RPM is a free-tier ceiling, not a technical one —
paid tiers on every provider go from single digits to hundreds/thousands
of RPM. The provider abstraction already built (`LLM_PROVIDER=anthropic`
+ billing) makes this a one-line change, not a rewrite — that was the
point of building it as an abstraction in the first place.

**2. Concurrency.** The pipeline is currently fully sequential — one
case's 3-4 calls happen one after another, then the next case starts. At
real volume you'd process multiple *cases* concurrently (asyncio or a
worker pool) while still respecting a *shared* rate-limit budget across
all workers — the `_throttle()` function would need to become
async-aware and shared, not per-process. Important nuance: concurrency
alone doesn't help while still rate-limited on a free tier — it would
just hit the 429 wall faster. Constraint 1 has to be solved first.

**3. Cost / model tiering.** Partially addressed already (see above) —
extraction/matching use a lighter model than drafting/judgment. At
larger scale this same principle extends further: caching repeated
retrieval results, batching non-urgent evaluation calls, and potentially
routing the *most* routine cases through an even cheaper/faster path
while reserving full evaluation depth for borderline or high-stakes ones.

**4. Observability.** Partially addressed already (LangSmith tracing
above). At real volume, per-call tracing becomes essential rather than
optional — `print()` statements and one JSON file per batch run (the
current approach) doesn't hold up past a few dozen cases, let alone
thousands.

**Not addressed, and deliberately left as documented next steps rather
than built:**
- **Retrieval infra** — TF-IDF over 3 small policy files works fine now;
  real scale (hundreds of payer policies) would want a proper vector
  index, not an in-memory scikit-learn fit on every startup.
- **Data storage** — the ~24 cases living in a JSON file loaded fully
  into memory won't hold up past a few hundred/thousand; that becomes a
  real database question.
- **Deployment shape** — this is a batch script today. A real service
  would be request/response (e.g. FastAPI) backed by an async queue,
  since a single case can take 10-30+ seconds through 4 sequential
  calls — not something you want blocking a synchronous HTTP request.

Building all of this out would be scope creep away from what this
project is actually trying to demonstrate. Model tiering and tracing
were worth building now because they have real payoff *today*, not just
at hypothetical future scale — cheaper/faster batch runs, and actual
debuggability when something goes wrong. The rest is real, and worth
being able to speak to clearly, without being built prematurely.

## Next steps (Day 2+)

See the 10-day build plan shared separately. Day 2 starts the RAG layer
over `data/policies/` and the evidence-extraction agent against
`data/synthetic_cases/cases.json`.
