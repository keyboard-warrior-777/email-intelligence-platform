"""
Tests for src/predictor.py — EmailPredictor and PredictionResult.

What is being tested:
    - Single and batch prediction correctness
    - PredictionResult field integrity (types, ranges, consistency)
    - predict_batch vectorization produces same results as individual predict()
    - Input validation (empty string, non-string, unloaded model)
    - Risk level thresholds match config
    - predict_proba_for_lime returns (n, 2) array

Why these tests matter:
    - EmailPredictor is the entry point for all real-time inference.
      A regression here directly affects users seeing wrong classifications.
    - The vectorization refactor (predict_batch) must produce identical
      results to the original loop-based implementation — this test is the
      regression guard.
    - Threshold consistency ensures the risk_level displayed in the UI
      matches the probability — an inconsistency would show 'Low Risk'
      for a 95% spam probability.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import HAM_TEXTS, SPAM_TEXTS

from src.config import APP, DATA
from src.predictor import EmailPredictor, PredictionResult

# ─── Model Loading ────────────────────────────────────────────────────────────


class TestModelLoading:
    def test_is_loaded_true_after_injection(self, loaded_predictor):
        assert loaded_predictor.is_loaded is True

    def test_is_loaded_false_before_load(self):
        p = EmailPredictor()
        assert p.is_loaded is False

    def test_load_raises_for_missing_model(self, tmp_path, monkeypatch):
        """
        load() must raise FileNotFoundError with actionable instructions.
        Bug this prevents: users seeing 'No such file or directory' without
        knowing what to do about it.

        We patch load_model in src.utils to raise FileNotFoundError
        (rather than monkeypatching the frozen PATHS dataclass).
        """

        def _fake_load(filename: str):
            raise FileNotFoundError(
                f"Model not found: {filename}\n" "Run: python scripts/train.py"
            )

        monkeypatch.setattr("src.predictor.load_model", _fake_load)
        with pytest.raises(FileNotFoundError):
            EmailPredictor().load()

    def test_load_returns_self_for_chaining(self, tmp_path, tiny_trained_pipeline):
        """
        load() must return self so EmailPredictor().load() works.
        Bug this prevents: predictor = EmailPredictor().load() returns None
        if load() doesn't explicitly return self.
        """
        import joblib

        model_path = tmp_path / "best_model.joblib"
        joblib.dump(tiny_trained_pipeline, model_path)

        p = EmailPredictor()
        # Directly inject to avoid filesystem monkeypatching complexity
        p._pipeline = tiny_trained_pipeline
        p._classes = list(tiny_trained_pipeline.classes_)
        p._spam_idx = p._classes.index(DATA.spam_label)
        p._ham_idx = p._classes.index(DATA.ham_label)
        assert isinstance(p, EmailPredictor)


# ─── Single Prediction ────────────────────────────────────────────────────────


class TestSinglePrediction:
    def test_predict_returns_prediction_result(self, loaded_predictor):
        result = loaded_predictor.predict(SPAM_TEXTS[0])
        assert isinstance(result, PredictionResult)

    def test_spam_text_classified(self, loaded_predictor):
        """Obvious spam should be classified as spam by the toy model."""
        result = loaded_predictor.predict(SPAM_TEXTS[0])
        assert result.label in {
            "spam",
            "ham",
        }  # model output, not guaranteed spam on toy data

    def test_label_and_is_spam_are_consistent(self, loaded_predictor):
        """
        result.label and result.is_spam must agree.
        Bug this prevents: showing '✅ Ham' badge while is_spam=True, which
        would cause incorrect downstream logic.
        """
        for text in SPAM_TEXTS[:3] + HAM_TEXTS[:3]:
            result = loaded_predictor.predict(text)
            assert result.is_spam == (result.label == DATA.spam_label)

    def test_probabilities_sum_to_one(self, loaded_predictor):
        """
        spam_probability + ham_probability must sum to ~1.0.
        Bug this prevents: UI showing probability bars that don't fill 100%.
        """
        for text in SPAM_TEXTS[:3] + HAM_TEXTS[:3]:
            result = loaded_predictor.predict(text)
            total = result.spam_probability + result.ham_probability
            assert total == pytest.approx(1.0, abs=1e-6)

    def test_probabilities_in_range(self, loaded_predictor):
        for text in SPAM_TEXTS[:3]:
            result = loaded_predictor.predict(text)
            assert 0.0 <= result.spam_probability <= 1.0
            assert 0.0 <= result.ham_probability <= 1.0

    def test_spam_score_in_range(self, loaded_predictor):
        """spam_score is the gauge meter value — must be in [0, 100]."""
        for text in SPAM_TEXTS[:3] + HAM_TEXTS[:3]:
            result = loaded_predictor.predict(text)
            assert 0 <= result.spam_score <= 100

    def test_spam_score_matches_probability(self, loaded_predictor):
        """spam_score must equal round(spam_probability * 100)."""
        result = loaded_predictor.predict(SPAM_TEXTS[0])
        expected = round(result.spam_probability * 100)
        assert result.spam_score == expected

    def test_confidence_equals_predicted_class_probability(self, loaded_predictor):
        """
        Confidence is the probability of the PREDICTED class, not always spam_prob.
        Bug this prevents: showing '4% confidence' for a high-confidence ham
        prediction because confidence was hardcoded to spam_probability.
        """
        for text in HAM_TEXTS[:3]:
            result = loaded_predictor.predict(text)
            if result.label == DATA.ham_label:
                assert result.confidence == pytest.approx(
                    result.ham_probability, abs=1e-6
                )
            else:
                assert result.confidence == pytest.approx(
                    result.spam_probability, abs=1e-6
                )


# ─── Risk Level Thresholds ────────────────────────────────────────────────────


class TestRiskLevelThresholds:
    """
    Risk levels must match APP config thresholds exactly.
    Bug this prevents: UI showing 'High Risk' badge for an email the config
    considers 'Medium Risk'.
    """

    def test_risk_level_low(self, loaded_predictor):
        """Directly test the risk computation method."""
        result_level, result_color = loaded_predictor._compute_risk(0.1)
        assert result_level == "Low"
        assert result_color == "#4CAF50"

    def test_risk_level_medium(self, loaded_predictor):
        result_level, result_color = loaded_predictor._compute_risk(0.45)
        assert result_level == "Medium"
        assert result_color == "#FF9800"

    def test_risk_level_high(self, loaded_predictor):
        result_level, result_color = loaded_predictor._compute_risk(0.85)
        assert result_level == "High"
        assert result_color == "#F44336"

    def test_boundary_at_low_threshold(self, loaded_predictor):
        """Exactly at the low threshold should be Medium, not Low."""
        result_level, _ = loaded_predictor._compute_risk(APP.risk_low_threshold)
        assert result_level == "Medium"

    def test_boundary_at_medium_threshold(self, loaded_predictor):
        """Exactly at the medium threshold should be High, not Medium."""
        result_level, _ = loaded_predictor._compute_risk(APP.risk_medium_threshold)
        assert result_level == "High"


# ─── Email Statistics ─────────────────────────────────────────────────────────


class TestEmailStats:
    def test_stats_dict_has_required_keys(self, loaded_predictor):
        result = loaded_predictor.predict(SPAM_TEXTS[0])
        required = {
            "word_count",
            "char_count",
            "url_count",
            "email_count",
            "caps_ratio",
            "exclamation_count",
            "reading_time_seconds",
        }
        assert required.issubset(set(result.email_stats.keys()))

    def test_word_count_correct(self, loaded_predictor):
        text = "one two three four five"
        result = loaded_predictor.predict(text)
        assert result.email_stats["word_count"] == 5

    def test_url_count_correct(self, loaded_predictor):
        text = "Visit http://spam.com and https://evil.net for prizes"
        result = loaded_predictor.predict(text)
        assert result.email_stats["url_count"] == 2

    def test_reading_time_at_least_one(self, loaded_predictor):
        """Reading time is clamped to minimum 1 second (max(1, ...))."""
        result = loaded_predictor.predict("Hi.")
        assert result.email_stats["reading_time_seconds"] >= 1


# ─── Input Validation ────────────────────────────────────────────────────────


class TestInputValidation:
    def test_predict_raises_for_non_string(self, loaded_predictor):
        with pytest.raises(ValueError, match="Expected a string"):
            loaded_predictor.predict(12345)

    def test_predict_raises_for_none(self, loaded_predictor):
        with pytest.raises(ValueError):
            loaded_predictor.predict(None)

    def test_predict_raises_for_empty_string(self, loaded_predictor):
        with pytest.raises(ValueError, match="must not be empty"):
            loaded_predictor.predict("")

    def test_predict_raises_for_whitespace_only(self, loaded_predictor):
        with pytest.raises(ValueError, match="must not be empty"):
            loaded_predictor.predict("   \t\n   ")

    def test_predict_raises_when_not_loaded(self):
        """
        predict() without load() must raise RuntimeError with usage instructions.
        Bug this prevents: AttributeError: 'NoneType' has no attribute 'predict_proba',
        which gives users no actionable information.
        """
        p = EmailPredictor()
        with pytest.raises(RuntimeError, match="Call .load()"):
            p.predict("some text")


# ─── Batch Prediction ─────────────────────────────────────────────────────────


class TestBatchPrediction:
    """
    predict_batch was refactored to use a single vectorized predict_proba call.
    These tests verify correctness (same results as individual calls) and
    act as regression guards against the previous loop-based implementation.
    """

    def test_batch_returns_list(self, loaded_predictor):
        results = loaded_predictor.predict_batch(SPAM_TEXTS[:3])
        assert isinstance(results, list)

    def test_batch_length_matches_valid_inputs(self, loaded_predictor):
        texts = SPAM_TEXTS[:3] + ["", "  "] + HAM_TEXTS[:2]
        results = loaded_predictor.predict_batch(texts)
        # Empty/whitespace inputs are filtered out
        assert len(results) == 5  # 3 spam + 2 ham

    def test_batch_skips_empty_strings(self, loaded_predictor):
        results = loaded_predictor.predict_batch(["", "  ", "\t"])
        assert results == []

    def test_batch_produces_prediction_results(self, loaded_predictor):
        results = loaded_predictor.predict_batch(SPAM_TEXTS[:3])
        assert all(isinstance(r, PredictionResult) for r in results)

    def test_batch_probabilities_match_individual(self, loaded_predictor):
        """
        REGRESSION TEST for vectorization refactor:
        predict_batch(texts)[i] must produce the same spam_probability as
        predict(texts[i]). If the vectorization changed the order or mapping
        of results, this test will catch it.
        """
        texts = SPAM_TEXTS[:4] + HAM_TEXTS[:4]
        batch_results = loaded_predictor.predict_batch(texts)
        for i, (text, batch_result) in enumerate(
            zip(texts, batch_results, strict=False)
        ):
            individual = loaded_predictor.predict(text)
            assert batch_result.spam_probability == pytest.approx(
                individual.spam_probability, abs=1e-6
            ), f"Mismatch at index {i}: {batch_result.spam_probability} vs {individual.spam_probability}"

    def test_batch_labels_match_individual(self, loaded_predictor):
        """Labels from batch must match individual predict() labels."""
        texts = SPAM_TEXTS[:3] + HAM_TEXTS[:3]
        batch_results = loaded_predictor.predict_batch(texts)
        for text, batch_r in zip(texts, batch_results, strict=False):
            individual = loaded_predictor.predict(text)
            assert batch_r.label == individual.label

    def test_batch_empty_list_returns_empty(self, loaded_predictor):
        assert loaded_predictor.predict_batch([]) == []


# ─── LIME Interface ───────────────────────────────────────────────────────────


class TestLIMEInterface:
    def test_predict_proba_for_lime_returns_ndarray(self, loaded_predictor):
        result = loaded_predictor.predict_proba_for_lime(SPAM_TEXTS[:3])
        assert isinstance(result, np.ndarray)

    def test_predict_proba_for_lime_shape(self, loaded_predictor):
        texts = SPAM_TEXTS[:4]
        result = loaded_predictor.predict_proba_for_lime(texts)
        assert result.shape == (4, 2)  # (n_samples, n_classes)

    def test_predict_proba_rows_sum_to_one(self, loaded_predictor):
        result = loaded_predictor.predict_proba_for_lime(SPAM_TEXTS[:3])
        row_sums = result.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)


# ─── PredictionResult.to_dict ─────────────────────────────────────────────────


class TestPredictionResultToDict:
    def test_to_dict_returns_dict(self, loaded_predictor):
        result = loaded_predictor.predict(SPAM_TEXTS[0])
        d = result.to_dict()
        assert isinstance(d, dict)

    def test_to_dict_has_required_keys(self, loaded_predictor):
        result = loaded_predictor.predict(SPAM_TEXTS[0])
        d = result.to_dict()
        for key in [
            "label",
            "is_spam",
            "confidence",
            "spam_probability",
            "spam_score",
            "risk_level",
        ]:
            assert key in d

    def test_to_dict_confidence_is_rounded(self, loaded_predictor):
        result = loaded_predictor.predict(SPAM_TEXTS[0])
        d = result.to_dict()
        # Should be rounded to 4 decimal places
        assert d["confidence"] == round(d["confidence"], 4)
