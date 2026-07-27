"""
LLM provider abstraction — lets every agent call one function,
`complete_json(system, user, tier)`, regardless of which provider is
actually answering. This exists specifically so you can develop and
batch-test on a free tier (Gemini, by default) and only spend real money
on Claude once you're confident the prompts are solid, without touching
agent code at all when you switch.

MODEL TIERING (added when scaling this beyond free-tier prototyping):
  Every agent call now specifies a `tier`: "light" or "strong". Not every
  step needs the same model:
    - "light": extraction and policy matching — mechanical, structured
      tasks (pull a fact, classify a criterion) that a smaller/cheaper
      model handles well.
    - "strong": drafting and the evaluator's Layer-2 judgment — where
      argument quality and judgment reliability actually matter, so the
      best available model is worth the extra cost specifically there.
  This mirrors the project's own thesis: not every step deserves the same
  scrutiny or the same resources — the evaluator gets the most capable
  model precisely because its correctness is what the whole pipeline's
  trustworthiness rests on.

RATE LIMITING: tracked per (provider, model) pair, not just per provider
  — confirmed from a real 429 error that Gemini's limits are per-model
  ("limit: 5, model: gemini-3.5-flash"), so a lighter model may carry a
  genuinely separate (often higher) free-tier budget, not just a
  cost/quality tradeoff.

LANGSMITH TRACING: every call is wrapped in @traceable. This is a no-op
  with zero behavior change unless LANGSMITH_TRACING=true and
  LANGSMITH_API_KEY are set (see .env.example) — safe to leave in place
  whether or not you're using LangSmith. Raw provider SDK calls (not
  LangChain-wrapped clients) don't get automatic tracing from LangGraph
  alone, which is why this is explicit here rather than assumed free.

Setup:
    export LLM_PROVIDER=gemini        # or: groq | openrouter | ollama | anthropic
    export GEMINI_API_KEY=...         # aistudio.google.com/apikey — no card needed
    # or GROQ_API_KEY / OPENROUTER_API_KEY / ANTHROPIC_API_KEY, matching LLM_PROVIDER
"""
import os
import re
import json
import time
import collections

from dotenv import load_dotenv
load_dotenv()  # loads a local .env file if present, so keys survive across terminal sessions
              # instead of needing $env:... re-set every time you open a new shell

from langsmith import traceable

PROVIDER_CONFIG = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "models": {
            # rpm_limit=5 is CONFIRMED from a real 429 error's own message for
            # gemini-3.5-flash on this project. Flash-Lite's number below is
            # NOT confirmed the same way — published estimates range from 15
            # to 30 RPM depending on source/date, which is itself the real
            # lesson: these numbers drift too fast to trust as ground truth.
            # 15 used here as the more conservative, more consistently-cited
            # figure. THE AUTHORITATIVE SOURCE IS YOUR OWN ACCOUNT: check
            # aistudio.google.com's live rate-limit view for this project, or
            # just read the real number straight off a 429 error message the
            # way the "strong" tier's 5 was confirmed — update this the
            # moment either of those tells you something different.
            "light": {"name": "gemini-3.1-flash-lite", "rpm_limit": 15},
            "strong": {"name": "gemini-3.5-flash", "rpm_limit": 5},
        },
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "models": {
            # Neither number below is confirmed from a real error the way
            # Gemini's is — Groq's free tier is generally more generous
            # per-minute (tighter on daily total instead). Reasonable
            # starting estimates; tighten if you see a real 429.
            "light": {"name": "llama-3.1-8b-instant", "rpm_limit": 30},
            "strong": {"name": "llama-3.3-70b-versatile", "rpm_limit": 25},
        },
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "models": {
            # Same caveat — estimates, not confirmed. OpenRouter's specific
            # free-model roster also changes over time; verify these model
            # IDs are still listed as ":free" at openrouter.ai/models if
            # this 404s.
            "light": {"name": "meta-llama/llama-3.2-3b-instruct:free", "rpm_limit": 20},
            "strong": {"name": "meta-llama/llama-3.3-70b-instruct:free", "rpm_limit": 15},
        },
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key_env": None,  # Ollama doesn't require a real key
        "models": {
            # Requires having pulled these locally (`ollama pull <name>`) —
            # swap for whatever you actually have if these aren't pulled.
            "light": {"name": "llama3.2:3b", "rpm_limit": None},  # local, no provider-side limit
            "strong": {"name": "llama3.1:8b", "rpm_limit": None},
        },
    },
}

ANTHROPIC_MODELS = {
    # Anthropic isn't in PROVIDER_CONFIG since it uses its own native SDK,
    # not the OpenAI-compatible path — kept as a separate small mapping.
    "light": "claude-haiku-4-5-20251001",
    "strong": "claude-sonnet-4-5",
}

JSON_FORMAT_INSTRUCTION = (
    "\n\nRespond ONLY with valid JSON, no markdown fences, no commentary, no reasoning or "
    "preamble before or after the JSON object. This is critical: any line breaks WITHIN a "
    "string value must be escaped as \\n (the two characters backslash-n), never a literal "
    "newline — a raw line break inside a JSON string makes the whole response unparseable. "
    "Your entire response must be nothing but the JSON object itself, starting with { and "
    "ending with }."
)


class DailyQuotaExhaustedError(Exception):
    """Raised when a 429 is specifically a PER-DAY quota (not per-minute).
    Unlike a per-minute rate limit, waiting and retrying does NOT help —
    the quota doesn't refill until the provider's reset (usually ~24h),
    so batch scripts should catch this and stop entirely rather than
    continuing to burn through remaining cases against a quota that's
    already dead for the rest of the day."""
    pass


class ResponseTruncatedError(Exception):
    """Raised when a provider's response was cut off by max_tokens before
    completing — distinct from a malformed-but-complete JSON response,
    since no repair logic can recover content that was never generated."""
    pass


def provider_status() -> tuple[str, str | None, bool]:
    """Returns (provider_name, key_env_var_or_None, is_ready). Centralized here
    so every agent/batch script checks readiness the same way, instead of each
    re-implementing the provider->key_env mapping (which is exactly the kind
    of duplication that caused real bugs earlier in this project)."""
    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
    if provider == "anthropic":
        key_env = "ANTHROPIC_API_KEY"
    elif provider == "ollama":
        key_env = None
    elif provider in PROVIDER_CONFIG:
        key_env = PROVIDER_CONFIG[provider]["api_key_env"]
    else:
        key_env = None
    ready = provider == "ollama" or bool(key_env and os.environ.get(key_env))
    return provider, key_env, ready


def _parse_json_with_repair(text: str) -> dict:
    """Parse a JSON response with fallback repairs for common LLM JSON
    formatting quirks, instead of failing hard on the first hiccup.

    Observed failure modes this handles, each genuinely different:
    1. Literal newlines inside string values (model doesn't escape \\n).
    2. Trailing commas before a closing } or ].
    3. Chatty preamble/reasoning text before or after the actual JSON
       object (e.g. "wait, let me think about this... {actual json}") —
       observed from gemini-3.5-flash specifically during a real Day 6
       batch run, not hypothetical.
    """
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        text = text.removeprefix("json").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        pass

    repaired = re.sub(r",(\s*[}\]])", r"\1", text)
    try:
        return json.loads(repaired, strict=False)
    except json.JSONDecodeError:
        pass

    # Repair 3: extract the outermost {...} substring, discarding any
    # reasoning/commentary the model wrote before or after it. Finds the
    # first '{' and its MATCHING closing '}' (brace-depth counting, not
    # just "first { to last }", so nested objects inside the JSON don't
    # confuse the boundary).
    start = text.find("{")
    if start != -1:
        depth = 0
        end = None
        for i, ch in enumerate(text[start:], start=start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is not None:
            candidate = text[start:end]
            try:
                return json.loads(candidate, strict=False)
            except json.JSONDecodeError:
                candidate_repaired = re.sub(r",(\s*[}\]])", r"\1", candidate)
                try:
                    return json.loads(candidate_repaired, strict=False)
                except json.JSONDecodeError:
                    pass

    raise ValueError(
        f"Could not parse JSON response even after repair attempts. "
        f"Raw response (first 500 chars): {text[:500]!r}"
    )


def _extract_retry_delay_seconds(error_text: str, default: float = 15.0) -> float:
    """Pull a suggested retry delay out of a 429 error message if the
    provider gave one (Gemini's does, as 'retryDelay': '11s'), else fall
    back to a reasonable default wait."""
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)", error_text)
    if match:
        return float(match.group(1)) + 1.0
    return default


# Call history keyed by (provider, model) — NOT just provider. Confirmed
# from a real 429 that Gemini's limit is per-model, so light/strong tiers
# genuinely have independent budgets, not just independent cost.
_call_history: dict[tuple[str, str], collections.deque] = collections.defaultdict(collections.deque)


def _throttle(provider: str, model: str) -> None:
    """Blocks (sleeps) just long enough to keep this (provider, model)
    pair's calls within its configured requests-per-minute limit, using a
    real sliding 60-second window — not a guessed fixed delay between
    batch-script iterations.

    Lives here rather than in each batch script so it applies
    automatically and correctly everywhere, including mid-case bursts
    (extract->match->draft->evaluate) that a delay-between-cases approach
    never reaches at all.
    """
    rpm_limit = None
    if provider == "anthropic":
        rpm_limit = None  # paid tier, no free-tier-style ceiling assumed here
    elif provider in PROVIDER_CONFIG:
        for tier_cfg in PROVIDER_CONFIG[provider]["models"].values():
            if tier_cfg["name"] == model:
                rpm_limit = tier_cfg["rpm_limit"]
                break

    if not rpm_limit:
        return

    key = (provider, model)
    history = _call_history[key]
    now = time.time()
    while history and now - history[0] > 60:
        history.popleft()

    if len(history) >= rpm_limit:
        wait = 60 - (now - history[0]) + 0.5
        if wait > 0:
            time.sleep(wait)
        now = time.time()
        while history and now - history[0] > 60:
            history.popleft()

    history.append(time.time())


def _resolve_model(provider: str, tier: str) -> str:
    if provider == "anthropic":
        return ANTHROPIC_MODELS[tier]
    if provider in PROVIDER_CONFIG:
        return PROVIDER_CONFIG[provider]["models"][tier]["name"]
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'.")


@traceable(name="complete_json")
def complete_json(system: str, user: str, tier: str = "light", max_tokens: int = 1024) -> dict:
    """Send one system+user turn to whichever provider LLM_PROVIDER selects,
    using the model mapped to `tier` ("light" or "strong"), and return the
    PARSED JSON response as a dict.

    Wrapped in @traceable: if LANGSMITH_TRACING=true and LANGSMITH_API_KEY
    are set (see .env.example), every call — system prompt, user prompt,
    tier, model, output, latency — is logged to smith.langchain.com. If
    those aren't set, @traceable is a no-op and this behaves exactly as
    before; nothing about default behavior changes.

    Retries exactly once on a 429/rate-limit error, waiting the provider's
    suggested delay if one was given.
    """
    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
    model = _resolve_model(provider, tier)

    def _call() -> str:
        _throttle(provider, model)
        if provider == "anthropic":
            import anthropic
            client = anthropic.Anthropic()
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system + JSON_FORMAT_INSTRUCTION,
                messages=[{"role": "user", "content": user}],
            )
            if response.stop_reason == "max_tokens":
                raise ResponseTruncatedError(
                    f"Response truncated at max_tokens={max_tokens} before completing. "
                    f"Increase max_tokens for this call — the content was cut off, not malformed; "
                    f"no amount of JSON repair can recover text that was never generated."
                )
            return response.content[0].text

        if provider in PROVIDER_CONFIG:
            cfg = PROVIDER_CONFIG[provider]
            api_key = "ollama-local" if cfg["api_key_env"] is None else os.environ.get(cfg["api_key_env"])
            if not api_key:
                raise RuntimeError(
                    f"LLM_PROVIDER={provider} but {cfg['api_key_env']} is not set. "
                    f"Export it, or switch LLM_PROVIDER to a provider you've configured."
                )
            from openai import OpenAI
            client = OpenAI(base_url=cfg["base_url"], api_key=api_key)
            response = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system + JSON_FORMAT_INSTRUCTION},
                    {"role": "user", "content": user},
                ],
            )
            choice = response.choices[0]
            if choice.finish_reason == "length":
                raise ResponseTruncatedError(
                    f"Response truncated at max_tokens={max_tokens} before completing. "
                    f"Increase max_tokens for this call — the content was cut off, not malformed; "
                    f"no amount of JSON repair can recover text that was never generated."
                )
            return choice.message.content

        raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Known: anthropic, {', '.join(PROVIDER_CONFIG)}")

    try:
        raw_text = _call()
    except ResponseTruncatedError:
        raise  # not retryable by waiting — needs a caller-side max_tokens increase, surface immediately
    except Exception as e:
        error_text = str(e)
        # A per-DAY quota (e.g. "GenerateRequestsPerDayPerProjectPerModel") will NOT be
        # fixed by waiting the suggested retryDelay — that delay is for per-minute limits.
        # Retrying here would just waste time on a call that's guaranteed to fail again.
        if "PerDay" in error_text or "RequestsPerDay" in error_text or "daily" in error_text.lower():
            raise DailyQuotaExhaustedError(
                f"Daily quota exhausted for {provider}/{model}. This will not resolve by "
                f"waiting/retrying within this session — it resets on the provider's own "
                f"schedule (usually ~24h). Original error: {error_text}"
            ) from e
        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text or "rate_limit" in error_text.lower():
            wait = _extract_retry_delay_seconds(error_text)
            time.sleep(wait)
            raw_text = _call()
        else:
            raise

    return _parse_json_with_repair(raw_text)


if __name__ == "__main__":
    provider = os.environ.get("LLM_PROVIDER", "gemini")
    print(f"LLM_PROVIDER={provider}")
    _, key_env, ready = provider_status()
    tracing_on = os.environ.get("LANGSMITH_TRACING", "").lower() == "true"
    print(f"LangSmith tracing: {'ON' if tracing_on else 'off (set LANGSMITH_TRACING=true to enable)'}")
    if not ready:
        print(f"No {key_env} set — this is a structure-only check.")
        print(f"Set {key_env} and rerun to test a real completion.")
    else:
        if provider == "ollama":
            print("Ollama selected — assuming a local server is running (`ollama serve`).")
        for tier in ("light", "strong"):
            model = _resolve_model(provider, tier)
            print(f"\nTesting tier='{tier}' (model={model})...")
            result = complete_json(
                "Respond with JSON like {\"ok\": true} and nothing else.",
                "Confirm you're working.",
                tier=tier,
            )
            print("Response (already parsed):", result)
