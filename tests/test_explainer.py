"""
Tests for src/explainer.py — EmailExplainer and ExplanationResult.

What is being tested:
    - ExplanationResult structure (word weights, summary text)
    - Validation (unloaded predictor, empty text)
    - Word weights: spam words have positive scores, ham words negative
    - Class index ordering matches sklearn's alphabetical ordering

Why these tests matter:
    - LIME is the primary explainability feature. A wrong class index
      would show ham words as spam indicators and vice versa — a
      fundamental correctness failure that would mislead users.
    - The class ordering (ham=0, spam=1) is critical and not obvious.
      sklearn sorts class names alphabetically, so 'ham' < 'spam'.
      This test documents and guards that invariant.
    - Using low num_samples=100 keeps the test suite fast (< 5s) while
      still verifying the explain() interface.

Note: LIME tests are marked @pytest.mark.slow for CI filtering.
"""

from __future__ import annotations

import pytest
from conftest import HAM_TEXTS, SPAM_TEXTS

from src.explainer import EmailExplainer, ExplanationResult
from src.predictor import EmailPredictor

# ─── ExplanationResult Dataclass ─────────────────────────────────────────────


class TestExplanationResult:
    def test_default_fields_are_empty(self):
        result = ExplanationResult()
        assert result.top_spam_words == []
        assert result.top_ham_words == []
        assert result.all_word_weights == {}
        assert result.explanation_text == ""

    def test_fields_accept_data(self):
        result = ExplanationResult(
            top_spam_words=[("free", 0.5)],
            top_ham_words=[("meeting", 0.3)],
            all_word_weights={"free": 0.5, "meeting": -0.3},
            explanation_text="Spam signals: 'free'",
        )
        assert result.top_spam_words[0] == ("free", 0.5)
        assert result.all_word_weights["free"] == 0.5


# ─── EmailExplainer Construction ─────────────────────────────────────────────


class TestEmailExplainerConstruction:
    def test_default_parameters(self):
        e = EmailExplainer()
        assert e.num_features == 15
        assert e.num_samples == 3000

    def test_custom_parameters(self):
        e = EmailExplainer(num_features=5, num_samples=100)
        assert e.num_features == 5
        assert e.num_samples == 100

    def test_class_names_order(self):
        """
        sklearn alphabetically sorts classes: ['ham', 'spam'].
        spam class index must be 1.
        Bug this prevents: if _SPAM_CLASS_IDX is 0 instead of 1,
        LIME returns ham word weights as spam signals.
        """
        e = EmailExplainer()
        assert e._CLASS_NAMES == ["ham", "spam"]
        assert e._SPAM_CLASS_IDX == 1


# ─── Validation ───────────────────────────────────────────────────────────────


class TestExplainerValidation:
    def test_raises_for_unloaded_predictor(self):
        e = EmailExplainer(num_samples=100)
        unloaded = EmailPredictor()
        with pytest.raises(RuntimeError, match="predictor.load()"):
            e.explain("some text", unloaded)

    def test_raises_for_empty_text(self, loaded_predictor):
        e = EmailExplainer(num_samples=100)
        with pytest.raises(ValueError, match="empty"):
            e.explain("", loaded_predictor)

    def test_raises_for_whitespace_only(self, loaded_predictor):
        e = EmailExplainer(num_samples=100)
        with pytest.raises(ValueError, match="empty"):
            e.explain("   ", loaded_predictor)

    def test_raises_for_none(self, loaded_predictor):
        e = EmailExplainer(num_samples=100)
        with pytest.raises(ValueError):
            e.explain(None, loaded_predictor)


# ─── Explanation Output ───────────────────────────────────────────────────────


@pytest.mark.slow
class TestExplainerOutput:
    """
    These tests call LIME with low num_samples=100 for speed.
    Run with: pytest -m slow
    Skip with: pytest -m "not slow"
    """

    @pytest.fixture(scope="class")
    def spam_explanation(self, loaded_predictor):
        e = EmailExplainer(num_features=10, num_samples=100)
        return e.explain(SPAM_TEXTS[0], loaded_predictor)

    @pytest.fixture(scope="class")
    def ham_explanation(self, loaded_predictor):
        e = EmailExplainer(num_features=10, num_samples=100)
        return e.explain(HAM_TEXTS[0], loaded_predictor)

    def test_returns_explanation_result(self, spam_explanation):
        assert isinstance(spam_explanation, ExplanationResult)

    def test_top_spam_words_are_tuples(self, spam_explanation):
        for item in spam_explanation.top_spam_words:
            assert isinstance(item, tuple) and len(item) == 2

    def test_spam_word_scores_are_positive(self, spam_explanation):
        """
        Spam word scores must be positive (they increase spam probability).
        Bug this prevents: returning raw LIME weights where ham indicators
        are negative — we store them with abs() in top_ham_words.
        """
        for word, score in spam_explanation.top_spam_words:
            assert score > 0, f"Spam word '{word}' has non-positive score {score}"

    def test_ham_word_scores_are_positive(self, spam_explanation):
        """
        top_ham_words stores ABSOLUTE values of negative weights.
        All scores in top_ham_words must be positive.
        """
        for word, score in spam_explanation.top_ham_words:
            assert score > 0, f"Ham word '{word}' has non-positive score {score}"

    def test_all_word_weights_contains_all_features(self, spam_explanation):
        total = len(spam_explanation.top_spam_words) + len(
            spam_explanation.top_ham_words
        )
        assert len(spam_explanation.all_word_weights) == total

    def test_explanation_text_is_non_empty_string(self, spam_explanation):
        assert isinstance(spam_explanation.explanation_text, str)
        assert len(spam_explanation.explanation_text) > 0

    def test_top_words_limited_to_10(self, spam_explanation):
        """explain() limits results to top 10 spam and top 10 ham words."""
        assert len(spam_explanation.top_spam_words) <= 10
        assert len(spam_explanation.top_ham_words) <= 10

    def test_explanation_text_contains_signals(self, spam_explanation):
        """Summary must mention either spam signals or legitimacy signals."""
        text = spam_explanation.explanation_text
        assert "signal" in text.lower() or "No clear" in text


# ─── Build Summary ────────────────────────────────────────────────────────────


class TestBuildSummary:
    """Test _build_summary directly (private method) to avoid LIME overhead."""

    def test_both_spam_and_ham(self):
        e = EmailExplainer()
        result = e._build_summary(
            [("free", 0.5), ("prize", 0.3)],
            [("meeting", 0.4), ("report", 0.2)],
        )
        assert "Spam signals" in result
        assert "Legitimacy signals" in result
        assert "free" in result
        assert "meeting" in result

    def test_only_spam_signals(self):
        e = EmailExplainer()
        result = e._build_summary([("click", 0.8)], [])
        assert "Spam signals" in result
        assert "Legitimacy" not in result

    def test_only_ham_signals(self):
        e = EmailExplainer()
        result = e._build_summary([], [("report", 0.6)])
        assert "Legitimacy signals" in result
        assert "Spam signals" not in result

    def test_no_signals(self):
        e = EmailExplainer()
        result = e._build_summary([], [])
        assert "No clear" in result

    def test_limited_to_five_words_each(self):
        e = EmailExplainer()
        spam_words = [(f"w{i}", 0.1 * (10 - i)) for i in range(10)]
        result = e._build_summary(spam_words, [])
        # Only the first 5 words appear in the summary
        shown_words = result.replace("Spam signals: ", "").split(", ")
        assert len(shown_words) <= 5
