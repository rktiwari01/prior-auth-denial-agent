"""
Tests for llm_provider._parse_json_with_repair — no API key or network
needed, these are pure string-parsing tests. Each case reproduces an
actual failure mode observed in a real Day 5 batch run against Gemini's
free tier, not a hypothetical.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm_provider import _parse_json_with_repair, _extract_retry_delay_seconds


def test_parses_clean_json_directly():
    result = _parse_json_with_repair('{"ok": true, "n": 1}')
    assert result == {"ok": True, "n": 1}


def test_strips_markdown_fences():
    result = _parse_json_with_repair('```json\n{"ok": true}\n```')
    assert result == {"ok": True}


def test_repairs_literal_newline_inside_string_value():
    # This is the actual, most common failure observed in real Day 5 runs:
    # a multi-paragraph letter field with real line breaks instead of \n.
    broken = '{\n  "full_letter_text": "Dear Sir,\nThis spans two lines.\nSincerely.",\n  "ok": true\n}'
    result = _parse_json_with_repair(broken)
    assert result["ok"] is True
    assert "Dear Sir," in result["full_letter_text"]
    assert "Sincerely." in result["full_letter_text"]


def test_repairs_trailing_comma_in_object():
    broken = '{"a": 1, "b": 2,}'
    result = _parse_json_with_repair(broken)
    assert result == {"a": 1, "b": 2}


def test_repairs_trailing_comma_in_array():
    broken = '{"items": [1, 2, 3,]}'
    result = _parse_json_with_repair(broken)
    assert result == {"items": [1, 2, 3]}


def test_strips_chatty_preamble_before_json():
    # Observed from a real Day 6 batch run against gemini-3.5-flash: the
    # model reasoned out loud before emitting the actual JSON object.
    broken = (
        '" -- wait, let\'s keep it strictly in line.\n'
        '    Let me draft the text precisely.\n\n'
        '    Text Draft:\n'
        '    {"ok": true, "note": "the real content"}'
    )
    result = _parse_json_with_repair(broken)
    assert result == {"ok": True, "note": "the real content"}


def test_strips_preamble_and_postamble_around_json():
    broken = 'Sure, here is the JSON: {"a": 1, "b": 2} Hope that helps!'
    result = _parse_json_with_repair(broken)
    assert result == {"a": 1, "b": 2}


def test_preamble_stripping_respects_nested_braces():
    # Confirms the brace-depth counting finds the TRUE outermost closing
    # brace, not just the first '}' encountered (which would truncate a
    # nested object).
    broken = 'noise before {"outer": {"inner": 1}, "other": 2} noise after'
    result = _parse_json_with_repair(broken)
    assert result == {"outer": {"inner": 1}, "other": 2}


def test_raises_clear_error_on_truly_unrecoverable_input():
    # Deliberately not JSON at all, no amount of repair should save this —
    # confirms the function fails loudly rather than returning garbage.
    try:
        _parse_json_with_repair("this is not json in any form { [ garbage")
        assert False, "expected a ValueError to be raised"
    except ValueError as e:
        assert "Could not parse JSON" in str(e)


def test_extracts_retry_delay_from_gemini_style_error():
    error_text = "...'retryDelay': '11s'..."
    delay = _extract_retry_delay_seconds(error_text)
    assert delay == 12.0  # 11 + 1s buffer


def test_falls_back_to_default_delay_when_none_given():
    delay = _extract_retry_delay_seconds("some unrelated error with no retry info")
    assert delay == 15.0
