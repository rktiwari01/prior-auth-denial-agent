"""
Tests for two failure modes discovered from a REAL Day 6 batch run against
gemini-3.5-flash, both genuinely different from the per-minute rate limit
already handled:

1. Daily quota exhaustion — must fail immediately (DailyQuotaExhaustedError),
   NOT retry-after-delay like a per-minute 429 does, since waiting doesn't
   help a quota that resets in ~24h, not 429's stated ~60s.
2. Response truncation — must fail immediately (ResponseTruncatedError) and
   NOT be swallowed into a confusing JSON-parse error, since truncated
   content is genuinely missing, not malformed.

All mocked — no real API calls, no real sleeping.
"""
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import llm_provider


def setup_function():
    llm_provider._call_history.clear()


def _mock_openai_response(content: str, finish_reason: str = "stop"):
    choice = MagicMock()
    choice.finish_reason = finish_reason
    choice.message.content = content
    response = MagicMock()
    response.choices = [choice]
    return response


def test_daily_quota_error_raises_immediately_no_retry_sleep(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(llm_provider, "_throttle", lambda *a, **kw: None)

    call_count = {"n": 0}

    def raise_daily_quota_error(*args, **kwargs):
        call_count["n"] += 1
        raise Exception(
            "429 - quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier, "
            "quotaValue: 20, retryDelay: '57s'"
        )

    with patch("openai.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = raise_daily_quota_error
        MockOpenAI.return_value = mock_client

        with patch("time.sleep") as mock_sleep:
            try:
                llm_provider.complete_json("system prompt", "user prompt", tier="strong")
                assert False, "expected DailyQuotaExhaustedError to be raised"
            except llm_provider.DailyQuotaExhaustedError:
                pass
            # the whole point: must NOT have waited-and-retried like a per-minute 429 does
            mock_sleep.assert_not_called()

    # must have been called exactly once — no retry attempt for a daily quota
    assert call_count["n"] == 1


def test_per_minute_429_still_retries_normally(monkeypatch):
    """Confirms the fix for daily quotas didn't break the existing,
    correct per-minute retry behavior — a genuine per-minute 429 (no
    'PerDay' in the message) should still wait and retry once."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(llm_provider, "_throttle", lambda *a, **kw: None)

    call_count = {"n": 0}

    def flaky_call(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise Exception("429 - quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier, retryDelay: '2s'")
        return _mock_openai_response('{"ok": true}')

    with patch("openai.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = flaky_call
        MockOpenAI.return_value = mock_client

        with patch("time.sleep") as mock_sleep:
            result = llm_provider.complete_json("system prompt", "user prompt", tier="strong")
            mock_sleep.assert_called_once()  # DID wait, correctly, for a per-minute limit

    assert result == {"ok": True}
    assert call_count["n"] == 2  # first call failed, second (retry) succeeded


def test_truncated_response_raises_immediately_not_json_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(llm_provider, "_throttle", lambda *a, **kw: None)

    with patch("openai.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_openai_response(
            '{"full_letter_text": "This letter was cut off mid-sen',  # genuinely incomplete
            finish_reason="length",
        )
        MockOpenAI.return_value = mock_client

        try:
            llm_provider.complete_json("system prompt", "user prompt", tier="strong", max_tokens=10)
            assert False, "expected ResponseTruncatedError to be raised"
        except llm_provider.ResponseTruncatedError as e:
            assert "max_tokens" in str(e)


def test_complete_response_with_stop_finish_reason_does_not_raise(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    monkeypatch.setattr(llm_provider, "_throttle", lambda *a, **kw: None)

    with patch("openai.OpenAI") as MockOpenAI:
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_openai_response(
            '{"ok": true}', finish_reason="stop"
        )
        MockOpenAI.return_value = mock_client

        result = llm_provider.complete_json("system prompt", "user prompt", tier="light")
        assert result == {"ok": True}
