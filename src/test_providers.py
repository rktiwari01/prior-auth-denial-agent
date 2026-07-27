"""
Tests every LLM provider you have a key configured for, one at a time,
with one minimal real call each — a fast way to confirm the whole
switching mechanism actually works end to end, not just that the code
compiles.

This is deliberately separate from each agent's own `if __name__` smoke
test (those test that agent's actual prompt/schema; this only tests "can
I reach this provider and get JSON back at all").

Usage:
    python3 src/test_providers.py
    (set whichever API key env vars you have first; providers with no
    key set are reported as SKIPPED, not FAILED — that's expected, not
    an error, unless you specifically meant to have that one configured)
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import llm_provider

TEST_SYSTEM = "Respond with JSON exactly like {\"provider_check\": true, \"note\": \"<one short phrase>\"} and nothing else."
TEST_USER = "Confirm you are working."

ALL_PROVIDERS = ["ollama", "gemini", "groq", "openrouter", "anthropic"]
KEY_ENV = {
    "ollama": None,
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def test_one(provider: str) -> tuple[str, str, float | None]:
    """Returns (status, detail, elapsed_seconds). status is one of:
    SKIPPED (no key set), OK, FAILED."""
    key_env = KEY_ENV[provider]
    if key_env and not os.environ.get(key_env):
        return "SKIPPED", f"{key_env} not set", None

    os.environ["LLM_PROVIDER"] = provider  # override for this test only
    start = time.time()
    try:
        # complete_json already returns a parsed dict (with JSON-repair applied
        # internally) — this used to return raw text, which is what the old
        # json.loads() call below assumed. That mismatch is exactly the bug
        # that produced "the JSON object must be str, bytes or bytearray, not
        # dict": this file wasn't updated when complete_json's return type
        # changed during the model-tiering work. Fixed by just using the dict
        # directly instead of re-parsing something that's no longer text.
        response = llm_provider.complete_json(TEST_SYSTEM, TEST_USER)
        elapsed = time.time() - start
        return "OK", f"response: {response}", elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "FAILED", str(e)[:200], elapsed


def main():
    original_provider = os.environ.get("LLM_PROVIDER")
    print("Testing every configured provider with one real call each...\n")
    print(f"{'Provider':<12} {'Status':<14} {'Time':<8} Detail")
    print("-" * 80)

    results = {}
    for provider in ALL_PROVIDERS:
        status, detail, elapsed = test_one(provider)
        time_str = f"{elapsed:.2f}s" if elapsed is not None else "-"
        print(f"{provider:<12} {status:<14} {time_str:<8} {detail}")
        results[provider] = status

    # restore whatever LLM_PROVIDER was set to before this script touched it
    if original_provider:
        os.environ["LLM_PROVIDER"] = original_provider
    elif "LLM_PROVIDER" in os.environ:
        del os.environ["LLM_PROVIDER"]

    print("\n" + "=" * 80)
    n_ok = sum(1 for s in results.values() if s.startswith("OK"))
    n_skipped = sum(1 for s in results.values() if s == "SKIPPED")
    n_failed = sum(1 for s in results.values() if s == "FAILED")
    print(f"{n_ok} working, {n_skipped} skipped (no key configured), {n_failed} failed.")

    if n_ok == 0:
        print("\nNo provider is currently working. Set at least one API key env var")
        print("(GEMINI_API_KEY is the easiest free option) and rerun this script.")
    else:
        working = [p for p, s in results.items() if s.startswith("OK")]
        print(f"\nWorking providers: {', '.join(working)}")
        print(f"Your default (LLM_PROVIDER env var) is currently: {os.environ.get('LLM_PROVIDER', 'gemini (unset, using default)')}")
        print("Switch anytime with: export LLM_PROVIDER=<name> — every agent and the")
        print("graph pick this up automatically, nothing else to configure.")

    if n_failed > 0:
        print(f"\n⚠ {n_failed} provider(s) had a key set but the call failed — check the")
        print("Detail column above. Common causes: typo'd key, key not yet active")
        print("(some providers take a minute after creation), or a model name that's")
        print("been renamed/retired since this script was written (check")
        print("PROVIDER_CONFIG in llm_provider.py against the provider's current docs).")


if __name__ == "__main__":
    main()
