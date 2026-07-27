"""
Tests for llm_provider._throttle — verifies the sliding-window rate
limiter actually blocks when it should and doesn't when it shouldn't,
using a mocked clock so the tests run in milliseconds, not real minutes.

Throttling is keyed by (provider, model) — not just provider — since a
real 429 confirmed Gemini's limits are per-model, meaning "light" and
"strong" tiers genuinely have independent budgets.
"""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import llm_provider


def setup_function():
    """Reset call history before each test so tests don't interfere with each other."""
    llm_provider._call_history.clear()
    llm_provider.PROVIDER_CONFIG["_test_provider"] = {
        "models": {"light": {"name": "test-light-model", "rpm_limit": 3},
                   "strong": {"name": "test-strong-model", "rpm_limit": 1}},
    }


def test_calls_under_limit_do_not_sleep():
    with patch("time.sleep") as mock_sleep, patch("time.time", return_value=1000.0):
        llm_provider._throttle("_test_provider", "test-light-model")
        llm_provider._throttle("_test_provider", "test-light-model")
        llm_provider._throttle("_test_provider", "test-light-model")
        mock_sleep.assert_not_called()


def test_call_over_limit_within_window_sleeps():
    with patch("time.sleep") as mock_sleep, patch("time.time", return_value=1000.0):
        # fill the light-tier limit (3 calls) at t=1000
        llm_provider._throttle("_test_provider", "test-light-model")
        llm_provider._throttle("_test_provider", "test-light-model")
        llm_provider._throttle("_test_provider", "test-light-model")
    # a 4th call 5 seconds later (still within the 60s window) should sleep
    with patch("time.sleep") as mock_sleep, patch("time.time", return_value=1005.0):
        llm_provider._throttle("_test_provider", "test-light-model")
        mock_sleep.assert_called_once()
        waited = mock_sleep.call_args[0][0]
        assert 54 <= waited <= 56


def test_call_after_window_expires_does_not_sleep():
    with patch("time.sleep") as mock_sleep, patch("time.time", return_value=1000.0):
        llm_provider._throttle("_test_provider", "test-light-model")
        llm_provider._throttle("_test_provider", "test-light-model")
        llm_provider._throttle("_test_provider", "test-light-model")
    with patch("time.sleep") as mock_sleep, patch("time.time", return_value=1061.0):
        llm_provider._throttle("_test_provider", "test-light-model")
        mock_sleep.assert_not_called()


def test_light_and_strong_tiers_have_independent_budgets():
    # light-tier limit is 3, strong-tier limit is 1 (see setup_function) —
    # filling light's budget should NOT affect strong's, and vice versa.
    with patch("time.sleep") as mock_sleep, patch("time.time", return_value=1000.0):
        llm_provider._throttle("_test_provider", "test-light-model")
        llm_provider._throttle("_test_provider", "test-light-model")
        llm_provider._throttle("_test_provider", "test-light-model")  # fills light's budget of 3
        llm_provider._throttle("_test_provider", "test-strong-model")  # different model, independent budget
        mock_sleep.assert_not_called()


def test_provider_with_no_matching_model_never_throttles():
    # a model name that isn't in any tier's config for this provider —
    # should be treated as "no known limit" rather than erroring.
    with patch("time.sleep") as mock_sleep:
        for _ in range(20):
            llm_provider._throttle("_test_provider", "some-unlisted-model")
        mock_sleep.assert_not_called()


def test_ollama_models_never_throttle_since_rpm_limit_is_none():
    with patch("time.sleep") as mock_sleep:
        for _ in range(20):
            llm_provider._throttle("ollama", "llama3.2:3b")
            llm_provider._throttle("ollama", "llama3.1:8b")
        mock_sleep.assert_not_called()


def test_anthropic_never_throttles_no_free_tier_ceiling_assumed():
    with patch("time.sleep") as mock_sleep:
        for _ in range(20):
            llm_provider._throttle("anthropic", "claude-sonnet-4-5")
        mock_sleep.assert_not_called()


def test_different_providers_have_independent_call_histories():
    llm_provider.PROVIDER_CONFIG["_test_a"] = {"models": {"light": {"name": "model-a", "rpm_limit": 1}}}
    llm_provider.PROVIDER_CONFIG["_test_b"] = {"models": {"light": {"name": "model-b", "rpm_limit": 1}}}
    with patch("time.sleep") as mock_sleep, patch("time.time", return_value=1000.0):
        llm_provider._throttle("_test_a", "model-a")  # fills provider A's limit
        llm_provider._throttle("_test_b", "model-b")  # provider B is independent, should NOT sleep
        mock_sleep.assert_not_called()
