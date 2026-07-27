"""
LLM provider abstraction — lets every agent call one function,
`complete_json(system, user)`, regardless of which provider is actually
answering. This exists specifically so you can develop and batch-test
on a free tier (Gemini, by default) and only spend real money on Claude
once you're confident the prompts are solid, without touching agent code
at all when you switch.

Why Gemini as the free default (checked current as of this build, provider
free tiers change often — re-verify before relying on this long-term):
  - ~1,500 requests/day, ~1M tokens/minute on Gemini 2.5 Flash, no credit
    card required. That's enough to batch-test all ~24 cases many times
    over in a day, which Groq's tighter ~1,000 req/day / 6,000 TPM cap
    would make more annoying for iterative prompt development.
  - Gemini exposes an OpenAI-compatible endpoint, so this file can use
    the same `openai` SDK call shape for Gemini, Groq, and OpenRouter —
    one code path, three interchangeable free/cheap providers, just by
    changing an env var. Only Anthropic uses its own native SDK below,
    since that's what the agents were originally built against.

Caveat worth knowing, not hiding: Google's free-tier terms allow using
your prompts to improve their models (paid tier and Vertex AI opt out of
this). For this project that's low-stakes since all data here is
synthetic/public policy text — but don't reach for the free tier this
way if you're ever testing with anything sensitive.

Setup:
    export LLM_PROVIDER=gemini        # or: groq | openrouter | anthropic
    export GEMINI_API_KEY=...         # console.cloud.google.com/apis or aistudio.google.com/apikey — no card needed
    # or GROQ_API_KEY / OPENROUTER_API_KEY / ANTHROPIC_API_KEY, matching LLM_PROVIDER
"""
import os

from dotenv import load_dotenv
load_dotenv()  # loads a local .env file if present, so keys survive across terminal sessions
              # instead of needing $env:... re-set every time you open a new shell

PROVIDER_CONFIG = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "model": "gemini-3.5-flash",  # updated 2026-07-24 after gemini-2.5-flash was
                                       # deprecated for new API keys — Gemini model names
                                       # churn fast, if this 404s again check
                                       # ai.google.dev/gemini-api/docs/models for the
                                       # current free-tier model ID and update this line
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "model": "llama-3.3-70b-versatile",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "api_key_env": None,  # Ollama doesn't require a real key
        "model": "llama3.1:8b",
    },
}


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


def complete_json(system: str, user: str, max_tokens: int = 1024) -> str:
    """Send one system+user turn to whichever provider LLM_PROVIDER selects,
    with a JSON-only instruction reinforced, and return the raw text response.
    Every agent's *_agent.py calls this instead of talking to a provider SDK
    directly — that's the whole point of the abstraction."""
    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()

    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        response = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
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
            model=cfg["model"],
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system + "\n\nRespond ONLY with valid JSON, no markdown fences, no commentary."},
                {"role": "user", "content": user},
            ],
        )
        content = response.choices[0].message.content
        # Some open-weight models wrap JSON in ```json fences despite instructions; strip if present.
        content = content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            content = content.removeprefix("json").strip()
        return content

    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Known: anthropic, {', '.join(PROVIDER_CONFIG)}")


if __name__ == "__main__":
    provider = os.environ.get("LLM_PROVIDER", "gemini")
    print(f"LLM_PROVIDER={provider}")
    cfg = PROVIDER_CONFIG.get(provider)
    key_env = None if provider == "ollama" else ("ANTHROPIC_API_KEY" if provider == "anthropic" else (cfg["api_key_env"] if cfg else None))
    ready = provider == "ollama" or (key_env and os.environ.get(key_env))
    if not ready:
        print(f"No {key_env} set — this is a structure-only check.")
        print(f"Set {key_env} and rerun to test a real completion.")
    else:
        if provider == "ollama":
            print("Ollama selected — assuming a local server is running (`ollama serve`).")
        result = complete_json(
            "Respond with JSON like {\"ok\": true} and nothing else.",
            "Confirm you're working.",
        )
        print("Response:", result)
