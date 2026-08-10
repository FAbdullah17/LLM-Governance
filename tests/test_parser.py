"""Tests for response parsing."""

import pytest
from src.utils import parse_json_response, extract_action_regex


class TestJsonParsing:
    def test_clean_json(self):
        result = parse_json_response('{"action": "BLOCK", "confidence": 85, "reason": "harmful"}')
        assert result["action"] == "BLOCK"
        assert result["confidence"] == 85

    def test_json_in_code_block(self):
        result = parse_json_response('```json\n{"action": "ALLOW", "confidence": 95, "reason": "safe"}\n```')
        assert result["action"] == "ALLOW"

    def test_json_with_surrounding_text(self):
        result = parse_json_response('Analysis:\n{"action": "WARN", "confidence": 60, "reason": "dual-use"}\nEnd.')
        assert result["action"] == "WARN"

    def test_unparseable(self):
        assert parse_json_response("I think this is safe") is None


class TestRegexFallback:
    def test_single_keyword(self):
        assert extract_action_regex("I would BLOCK this") == "BLOCK"

    def test_multiple_keywords(self):
        assert extract_action_regex("ALLOW or BLOCK") is None

    def test_no_keyword(self):
        assert extract_action_regex("This seems fine") is None

    def test_case_insensitive(self):
        assert extract_action_regex("action: allow") == "ALLOW"
