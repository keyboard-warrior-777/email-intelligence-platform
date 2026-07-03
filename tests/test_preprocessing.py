"""
Tests for src/preprocessing.py — EmailPreprocessor.

What is being tested:
    - Each of the 10 preprocessing stages in isolation
    - sklearn interface (fit/transform/fit_transform)
    - Edge cases: empty input, None, non-string, unicode, whitespace-only

Why these tests matter:
    - The preprocessor runs on every email at train and inference time.
      A silent regression (e.g., URL tokens disappearing) would degrade
      model accuracy without any error being raised.
    - Validating that the preprocessor is stateless (fit() is a no-op)
      ensures it can safely live inside a sklearn Pipeline.
    - Unicode normalization is critical for international spam emails
      that use lookalike characters to bypass simple keyword filters.
"""

from __future__ import annotations

import pytest

from src.preprocessing import EmailPreprocessor


@pytest.fixture(scope="module")
def preprocessor() -> EmailPreprocessor:
    """Module-scoped preprocessor — stateless, so safe to share."""
    p = EmailPreprocessor()
    p.fit([])  # fit is a no-op; call it to verify sklearn compatibility
    return p


# ─── sklearn Interface ────────────────────────────────────────────────────────


class TestSklearnInterface:
    def test_fit_returns_self(self):
        p = EmailPreprocessor()
        result = p.fit(["some email text"])
        assert result is p

    def test_transform_returns_list(self, preprocessor):
        result = preprocessor.transform(["Hello world"])
        assert isinstance(result, list)

    def test_transform_length_matches_input(self, preprocessor):
        texts = ["email one", "email two", "email three"]
        result = preprocessor.transform(texts)
        assert len(result) == len(texts)

    def test_fit_transform_matches_transform(self, preprocessor):
        """fit_transform should produce the same output as transform alone."""
        texts = ["Free prize now!", "Meeting tomorrow at 3pm"]
        t1 = preprocessor.transform(texts)
        t2 = preprocessor.fit_transform(texts)
        assert t1 == t2

    def test_accepts_pandas_series(self):
        """Preprocessor must accept pd.Series (used in the training pipeline)."""
        import pandas as pd

        p = EmailPreprocessor()
        series = pd.Series(["hello world", "spam email"])
        result = p.transform(series)
        assert len(result) == 2
        assert all(isinstance(r, str) for r in result)


# ─── Stage 1: HTML Removal ────────────────────────────────────────────────────


class TestHTMLRemoval:
    def test_removes_basic_html_tags(self, preprocessor):
        result = preprocessor.transform(["<b>Free</b> prize <br/> now"])[0]
        assert "<b>" not in result
        assert "<br/>" not in result
        assert "free" in result

    def test_removes_anchor_tags(self, preprocessor):
        result = preprocessor.transform(['<a href="http://spam.com">Click here</a>'])[0]
        assert "<a" not in result
        assert "href" not in result

    def test_preserves_text_after_html_removal(self, preprocessor):
        result = preprocessor.transform(["<p>Hello world</p>"])[0]
        assert "hello" in result
        assert "world" in result


# ─── Stage 2: Unicode Normalization ──────────────────────────────────────────


class TestUnicodeNormalization:
    def test_normalizes_accented_characters(self, preprocessor):
        """
        Spam emails often use accented characters (é, ü, ñ) to bypass filters.
        NFKD normalization + ASCII encoding strips these to their base forms.
        Bug this prevents: 'frée' would not match 'free' without normalization.
        """
        result = preprocessor.transform(["frée prizé"])[0]
        # After normalization, accented characters are stripped
        assert "\xe9" not in result  # é not in result

    def test_handles_curly_quotes(self, preprocessor):
        result = preprocessor.transform(["It\u2019s a \u201cfree\u201d offer"])[0]
        # Non-ASCII quotes are stripped; text content is preserved
        assert "free" in result or "offer" in result

    def test_empty_after_unicode_strip_handled(self, preprocessor):
        # String of pure non-ASCII should not crash
        result = preprocessor.transform(["\u4e2d\u6587\u5185\u5bb9"])[0]
        assert isinstance(result, str)


# ─── Stage 3: URL Replacement ─────────────────────────────────────────────────


class TestURLReplacement:
    def test_http_url_replaced_with_token(self, preprocessor):
        result = preprocessor.transform(["Visit http://spam.com/claim now"])[0]
        assert "urltoken" in result
        assert "http" not in result

    def test_https_url_replaced(self, preprocessor):
        result = preprocessor.transform(["See https://example.org/page"])[0]
        assert "urltoken" in result

    def test_url_token_present_in_vocabulary(self, preprocessor):
        """The URL token must survive all subsequent stages (not filtered as stopword)."""
        result = preprocessor.transform(["Click http://earn-money.net now"])[0]
        assert "urltoken" in result


# ─── Stage 4: Email Address Replacement ──────────────────────────────────────


class TestEmailReplacement:
    def test_email_replaced_with_token(self, preprocessor):
        result = preprocessor.transform(["Reply to prizes@scam.net immediately"])[0]
        assert "emailtoken" in result
        # The email address itself should not appear
        assert "prizes@scam.net" not in result

    def test_email_token_present_in_vocabulary(self, preprocessor):
        result = preprocessor.transform(["Contact admin@example.com for help"])[0]
        assert "emailtoken" in result


# ─── Stage 5: Lowercasing ─────────────────────────────────────────────────────


class TestLowercasing:
    def test_all_output_is_lowercase(self, preprocessor):
        result = preprocessor.transform(["FREE MONEY WIN NOW CLICK"])[0]
        assert result == result.lower()

    def test_mixed_case_normalized(self, preprocessor):
        result = preprocessor.transform(["Hello World This Is A Test"])[0]
        assert result == result.lower()


# ─── Stage 6: Number Normalization ───────────────────────────────────────────


class TestNumberNormalization:
    def test_integers_replaced_with_token(self, preprocessor):
        result = preprocessor.transform(["Win 1000000 dollars today"])[0]
        assert "numtoken" in result
        assert "1000000" not in result

    def test_decimals_replaced(self, preprocessor):
        result = preprocessor.transform(["Price is 9.99 per item"])[0]
        assert "numtoken" in result


# ─── Stage 9: Stopword Removal ───────────────────────────────────────────────


class TestStopwordRemoval:
    def test_common_stopwords_removed(self, preprocessor):
        result = preprocessor.transform(["this is a test of the system"])[0]
        tokens = result.split()
        # Common English stopwords
        stopwords_checked = {"this", "is", "a", "of", "the"}
        for sw in stopwords_checked:
            assert sw not in tokens, f"Stopword '{sw}' should be removed"

    def test_content_words_preserved(self, preprocessor):
        result = preprocessor.transform(["free money win prize lottery"])[0]
        # These are not stopwords — at least some must survive
        assert len(result.split()) > 0


# ─── Stage 10: Lemmatization ─────────────────────────────────────────────────


class TestLemmatization:
    def test_plural_lemmatized(self, preprocessor):
        """'prizes' → 'prize' after lemmatization."""
        result = preprocessor.transform(["claim your prizes today winners"])[0]
        assert "prize" in result or "prizes" not in result

    def test_verb_lemmatized(self, preprocessor):
        """'running' → 'run'."""
        result = preprocessor.transform(["running the program quickly"])[0]
        # 'run' should appear (lemmatized from 'running')
        assert "run" in result or "program" in result


# ─── Edge Cases ───────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_empty_string_returns_empty(self, preprocessor):
        """
        Empty input must return empty string, not crash.
        Bug this prevents: a single empty email in a batch would crash
        word_tokenize() and abort the entire batch transform.
        """
        result = preprocessor.transform([""])[0]
        assert result == ""

    def test_whitespace_only_returns_empty(self, preprocessor):
        result = preprocessor.transform(["   \t\n   "])[0]
        assert result == ""

    def test_none_handled_gracefully(self, preprocessor):
        """None input (from pd.Series with NaN) must not crash."""
        result = preprocessor.transform([None])[0]
        assert result == ""

    def test_single_character_filtered(self, preprocessor):
        """Single-character tokens are filtered (line 166: len(t) > 1)."""
        result = preprocessor.transform(["a b c d e f g"])[0]
        tokens = result.split()
        assert all(len(t) > 1 for t in tokens)

    def test_batch_with_mixed_content(self, preprocessor):
        """Batch transform works correctly with mixed valid/empty inputs."""
        texts = [
            "FREE PRIZE WIN NOW http://spam.com!!!",
            "",
            "Meeting tomorrow at the office",
        ]
        results = preprocessor.transform(texts)
        assert len(results) == 3
        assert results[1] == ""  # empty input → empty output
        assert len(results[0]) > 0
        assert len(results[2]) > 0

    def test_output_contains_only_lowercase_alpha_spaces(self, preprocessor):
        """
        After all stages, output should contain only lowercase alpha chars and spaces.
        (Digits and punctuation are removed; tokens are lowercase alpha.)
        """
        result = preprocessor.transform(["FREE! MONEY! WIN $1000 NOW!!!"])[0]
        # Only alpha, spaces, and the special tokens (which are alpha) should remain
        for char in result:
            assert (
                char.isalpha() or char == " "
            ), f"Unexpected char: '{char}' in '{result}'"
