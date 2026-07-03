"""
Tests for src/utils.py — shared utilities, regex patterns, JSON I/O, formatting.

What is being tested:
    - Shared URL and email regex patterns match the correct inputs
    - JSON serialization handles numpy types correctly
    - format_percentage and compute_spam_score produce correct outputs
    - save_json / load_json round-trip correctly
    - FileNotFoundError is raised for missing JSON files

Why these tests matter:
    - URL_PATTERN and EMAIL_ADDRESS_PATTERN are now the single source of truth
      for the entire codebase. A regression here would silently affect
      preprocessing, feature extraction, AND prediction simultaneously.
    - The custom JSON serializer is called on every metrics write. A bug
      here would corrupt all reports and break the Streamlit dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.utils import (
    EMAIL_ADDRESS_PATTERN,
    URL_PATTERN,
    compute_spam_score,
    format_percentage,
    load_json,
    save_json,
)

# ─── Shared Regex Patterns ────────────────────────────────────────────────────


class TestURLPattern:
    """
    URL_PATTERN is the source of truth used by preprocessing, feature extraction,
    and prediction. Regressions here silently affect all three modules.
    """

    def test_matches_http_url(self):
        text = "Visit http://example.com for details"
        matches = URL_PATTERN.findall(text)
        assert len(matches) == 1

    def test_matches_https_url(self):
        text = "Secure site: https://secure.example.com/page"
        matches = URL_PATTERN.findall(text)
        assert len(matches) == 1

    def test_matches_url_with_path(self):
        text = "Click http://spam.net/claim-prize?id=123&ref=email"
        assert len(URL_PATTERN.findall(text)) == 1

    def test_matches_multiple_urls(self):
        text = "Go to http://one.com or https://two.org for more"
        assert len(URL_PATTERN.findall(text)) == 2

    def test_no_match_for_plain_text(self):
        text = "No links here, just plain text"
        assert URL_PATTERN.findall(text) == []

    def test_no_match_for_email_address(self):
        # Emails should NOT be matched by URL_PATTERN
        text = "Contact user@example.com for help"
        assert URL_PATTERN.findall(text) == []

    def test_case_insensitive(self):
        text = "See HTTP://EXAMPLE.COM for info"
        assert len(URL_PATTERN.findall(text)) == 1


class TestEmailAddressPattern:
    """
    EMAIL_ADDRESS_PATTERN is critical for identifying phishing email addresses
    in spam detection. Must not match URLs or plain text.
    """

    def test_matches_simple_email(self):
        text = "Contact me at user@example.com"
        assert len(EMAIL_ADDRESS_PATTERN.findall(text)) == 1

    def test_matches_email_with_subdomains(self):
        text = "Reply to support@mail.company.co.uk please"
        assert len(EMAIL_ADDRESS_PATTERN.findall(text)) == 1

    def test_matches_email_with_plus(self):
        text = "Send to user+filter@gmail.com"
        assert len(EMAIL_ADDRESS_PATTERN.findall(text)) == 1

    def test_matches_multiple_emails(self):
        text = "From a@x.com to b@y.org"
        assert len(EMAIL_ADDRESS_PATTERN.findall(text)) == 2

    def test_no_match_for_url(self):
        text = "Visit https://example.com/page"
        assert EMAIL_ADDRESS_PATTERN.findall(text) == []

    def test_no_match_for_plain_text(self):
        text = "No email addresses in this sentence."
        assert EMAIL_ADDRESS_PATTERN.findall(text) == []

    def test_no_match_for_single_at(self):
        # Lone '@' should not match
        text = "Use @ symbol for mentions"
        assert EMAIL_ADDRESS_PATTERN.findall(text) == []


# ─── JSON Serialization ───────────────────────────────────────────────────────


class TestJSONSerializer:
    """
    The custom serializer must handle numpy types returned by sklearn metrics.
    A bug here would corrupt all evaluation reports and break the dashboard.
    """

    def test_numpy_float64_serializes(self, tmp_path: Path):
        data = {"score": np.float64(0.9876)}
        path = tmp_path / "test.json"
        save_json(data, path)
        loaded = load_json(path)
        assert loaded["score"] == pytest.approx(0.9876)

    def test_numpy_int32_serializes(self, tmp_path: Path):
        data = {"count": np.int32(42)}
        path = tmp_path / "test.json"
        save_json(data, path)
        loaded = load_json(path)
        assert loaded["count"] == 42

    def test_numpy_ndarray_serializes_to_list(self, tmp_path: Path):
        data = {"values": np.array([0.1, 0.5, 0.9])}
        path = tmp_path / "test.json"
        save_json(data, path)
        loaded = load_json(path)
        assert loaded["values"] == pytest.approx([0.1, 0.5, 0.9])

    def test_non_serializable_type_raises(self, tmp_path: Path):
        data = {"obj": object()}
        path = tmp_path / "test.json"
        with pytest.raises(TypeError):
            save_json(data, path)

    def test_nested_numpy_types(self, tmp_path: Path):
        data = {
            "metrics": {
                "accuracy": np.float64(0.98),
                "n_samples": np.int64(5572),
                "scores": np.array([0.97, 0.98, 0.99]),
            }
        }
        path = tmp_path / "nested.json"
        save_json(data, path)
        loaded = load_json(path)
        assert loaded["metrics"]["accuracy"] == pytest.approx(0.98)
        assert loaded["metrics"]["n_samples"] == 5572
        assert len(loaded["metrics"]["scores"]) == 3


# ─── JSON I/O ─────────────────────────────────────────────────────────────────


class TestJSONIO:
    def test_save_and_load_roundtrip(self, tmp_path: Path):
        original = {
            "model": "LogisticRegression",
            "f1": 0.987,
            "labels": ["spam", "ham"],
        }
        path = tmp_path / "report.json"
        save_json(original, path)
        loaded = load_json(path)
        assert loaded == original

    def test_save_creates_parent_directories(self, tmp_path: Path):
        # Parent directory does not exist yet
        nested_path = tmp_path / "a" / "b" / "c" / "data.json"
        save_json({"x": 1}, nested_path)
        assert nested_path.exists()

    def test_load_raises_for_missing_file(self, tmp_path: Path):
        missing = tmp_path / "nonexistent.json"
        with pytest.raises(FileNotFoundError, match="JSON file not found"):
            load_json(missing)

    def test_saved_file_is_valid_json(self, tmp_path: Path):
        path = tmp_path / "check.json"
        save_json({"key": "value"}, path)
        # Verify it's valid JSON by re-parsing with stdlib directly
        raw = path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
        assert parsed["key"] == "value"


# ─── Formatting Helpers ───────────────────────────────────────────────────────


class TestFormatPercentage:
    """
    format_percentage is used in dashboard displays. Wrong output would show
    incorrect percentages to users.
    """

    def test_standard_value(self):
        assert format_percentage(0.9423) == "94.2%"

    def test_zero(self):
        assert format_percentage(0.0) == "0.0%"

    def test_one(self):
        assert format_percentage(1.0) == "100.0%"

    def test_custom_decimals(self):
        assert format_percentage(0.9876, decimals=2) == "98.76%"

    def test_zero_decimals(self):
        assert format_percentage(0.95, decimals=0) == "95%"


class TestComputeSpamScore:
    """
    compute_spam_score drives the gauge meter on the Email Analyzer page.
    A wrong score would display incorrect visual feedback to users.
    """

    def test_high_probability(self):
        assert compute_spam_score(0.942) == 94

    def test_zero_probability(self):
        assert compute_spam_score(0.0) == 0

    def test_full_probability(self):
        assert compute_spam_score(1.0) == 100

    def test_boundary_rounding(self):
        # compute_spam_score uses round(): round(float(p) * 100)
        # Python's round() uses banker's rounding (round-half-to-even)
        # round(94.5) = 94 (rounds to even), round(95.5) = 96 (rounds to even)
        assert compute_spam_score(0.945) == 94  # round(94.5) = 94 (banker's)
        assert compute_spam_score(0.999) == 100  # round(99.9) = 100
        assert compute_spam_score(0.501) == 50  # round(50.1) = 50

    def test_numpy_float_input(self):
        # Inputs from sklearn are often np.float64 — must not raise
        assert compute_spam_score(np.float64(0.5)) == 50

    def test_output_is_int(self):
        result = compute_spam_score(0.7)
        assert isinstance(result, int)
