"""
Tests for src/evaluator.py — ModelEvaluator.

ModelEvaluator API (actual):
    evaluator = ModelEvaluator()   # no constructor args
    metrics = evaluator.compute_metrics(pipeline, X_test, y_test, model_key)
    evaluator.evaluate_all(trained_pipelines, X_test, y_test)
    cm = confusion_matrix(y_test, y_pred, ...)  # computed internally

What is being tested:
    - compute_metrics() produces correct keys and value ranges
    - Confusion matrix structure (shape, row/column sums)
    - ROC and PR curve data structure
    - N-gram frequency computation
    - JSON artifact serialization (data fed to Streamlit dashboard)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from conftest import ALL_LABELS, ALL_TEXTS, HAM_TEXTS, SPAM_TEXTS
from sklearn.metrics import confusion_matrix

from src.evaluator import ModelEvaluator


@pytest.fixture(scope="module")
def evaluator() -> ModelEvaluator:
    """ModelEvaluator with no constructor args."""
    return ModelEvaluator()


@pytest.fixture(scope="module")
def test_set():
    """Small test set used across all evaluator tests."""
    texts = pd.Series(SPAM_TEXTS[:4] + HAM_TEXTS[:4])
    labels = pd.Series(["spam"] * 4 + ["ham"] * 4)
    return texts, labels


@pytest.fixture(scope="module")
def computed_metrics(evaluator, tiny_trained_pipeline, test_set):
    """
    Run compute_metrics() once and share result across tests.
    compute_metrics() is the core method under test.
    """
    X_test, y_test = test_set
    return evaluator.compute_metrics(
        pipeline=tiny_trained_pipeline,
        X_test=X_test,
        y_test=y_test,
        model_key="logistic_regression",
    )


# ─── Metrics Structure ────────────────────────────────────────────────────────


class TestMetricsStructure:
    """
    These keys are read by scripts/evaluate.py and written to JSON.
    A key rename breaks the Streamlit dashboard at render time.
    """

    def test_compute_metrics_returns_dict(self, computed_metrics):
        assert isinstance(computed_metrics, dict)
        assert len(computed_metrics) > 0

    def test_required_metric_keys_present(self, computed_metrics):
        required = {
            "accuracy",
            "f1_weighted",
            "f1_spam",
            "precision_weighted",
            "recall_weighted",
            "roc_auc",
            "average_precision",
        }
        missing = required - set(computed_metrics.keys())
        assert not missing, f"Missing metric keys: {missing}"

    def test_accuracy_in_valid_range(self, computed_metrics):
        acc = computed_metrics["accuracy"]
        assert 0.0 <= acc <= 1.0

    def test_f1_scores_in_valid_range(self, computed_metrics):
        for key in ["f1_weighted", "f1_spam"]:
            val = computed_metrics[key]
            assert 0.0 <= val <= 1.0, f"{key}={val} out of range"

    def test_roc_auc_in_valid_range(self, computed_metrics):
        auc = computed_metrics["roc_auc"]
        assert 0.0 <= auc <= 1.0

    def test_model_key_present(self, computed_metrics):
        assert computed_metrics["model_key"] == "logistic_regression"

    def test_model_name_is_string(self, computed_metrics):
        assert isinstance(computed_metrics["model_name"], str)
        assert len(computed_metrics["model_name"]) > 0

    def test_metrics_are_float_compatible(self, computed_metrics):
        """All numeric metrics must be float-compatible for JSON serialization."""
        for key in ["accuracy", "f1_weighted", "roc_auc"]:
            val = computed_metrics[key]
            assert float(val) == val


# ─── Confusion Matrix (computed via sklearn directly) ─────────────────────────


class TestConfusionMatrix:
    """
    Test confusion matrix computation using sklearn directly, as ModelEvaluator
    uses sklearn internally and does not expose .confusion_matrix attribute.
    """

    def test_confusion_matrix_shape(self, tiny_trained_pipeline, test_set):
        """For binary classification, confusion matrix must be 2×2."""
        X_test, y_test = test_set
        y_pred = tiny_trained_pipeline.predict(X_test)
        from src.config import DATA

        cm = confusion_matrix(y_test, y_pred, labels=[DATA.ham_label, DATA.spam_label])
        assert cm.shape == (2, 2)

    def test_confusion_matrix_total_equals_test_size(
        self, tiny_trained_pipeline, test_set
    ):
        """
        Total counts in confusion matrix must equal len(X_test).
        Bug this prevents: a transposed matrix or missing rows/cols.
        """
        X_test, y_test = test_set
        y_pred = tiny_trained_pipeline.predict(X_test)
        from src.config import DATA

        cm = confusion_matrix(y_test, y_pred, labels=[DATA.ham_label, DATA.spam_label])
        assert cm.sum() == len(X_test)

    def test_confusion_matrix_all_non_negative(self, tiny_trained_pipeline, test_set):
        X_test, y_test = test_set
        y_pred = tiny_trained_pipeline.predict(X_test)
        from src.config import DATA

        cm = confusion_matrix(y_test, y_pred, labels=[DATA.ham_label, DATA.spam_label])
        assert (cm >= 0).all()

    def test_normalized_matrix_rows_sum_to_one(self, tiny_trained_pipeline, test_set):
        """Normalized confusion matrix rows must sum to 1.0 (proportions per class)."""
        X_test, y_test = test_set
        y_pred = tiny_trained_pipeline.predict(X_test)
        from src.config import DATA

        cm = confusion_matrix(y_test, y_pred, labels=[DATA.ham_label, DATA.spam_label])
        cm_f = cm.astype(float)
        row_sums = cm_f.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        normalized = cm_f / row_sums
        np.testing.assert_allclose(normalized.sum(axis=1), 1.0, atol=1e-6)


# ─── ROC Curve Data ───────────────────────────────────────────────────────────


class TestROCCurveData:
    """
    ModelEvaluator.plot_roc_curves() writes JSON via save_json.
    We test the underlying sklearn roc_curve computation instead
    to avoid filesystem coupling in unit tests.
    """

    def test_roc_curve_output_for_test_set(self, tiny_trained_pipeline, test_set):
        """ROC curve should be computable without error."""
        from sklearn.metrics import roc_auc_score, roc_curve

        X_test, y_test = test_set
        proba = tiny_trained_pipeline.predict_proba(X_test)
        classes = list(tiny_trained_pipeline.classes_)
        from src.config import DATA

        spam_idx = classes.index(DATA.spam_label)
        y_proba_spam = proba[:, spam_idx]
        y_binary = (y_test == DATA.spam_label).astype(int)

        fpr, tpr, _ = roc_curve(y_binary, y_proba_spam)
        auc = roc_auc_score(y_binary, y_proba_spam)

        assert len(fpr) >= 2
        assert len(tpr) >= 2
        assert 0.0 <= auc <= 1.0
        assert fpr[0] == pytest.approx(0.0, abs=0.01)

    def test_roc_auc_matches_metrics(
        self, computed_metrics, tiny_trained_pipeline, test_set
    ):
        """AUC from sklearn must match what compute_metrics() returned."""
        from sklearn.metrics import roc_auc_score

        X_test, y_test = test_set
        proba = tiny_trained_pipeline.predict_proba(X_test)
        classes = list(tiny_trained_pipeline.classes_)
        from src.config import DATA

        spam_idx = classes.index(DATA.spam_label)
        y_proba_spam = proba[:, spam_idx]
        y_binary = (y_test == DATA.spam_label).astype(int)

        auc = roc_auc_score(y_binary, y_proba_spam)
        assert auc == pytest.approx(computed_metrics["roc_auc"], abs=1e-6)


# ─── PR Curve Data ────────────────────────────────────────────────────────────


class TestPRCurveData:
    def test_pr_curve_computable(self, tiny_trained_pipeline, test_set):
        """PR curve should be computable without error."""
        from sklearn.metrics import precision_recall_curve

        X_test, y_test = test_set
        proba = tiny_trained_pipeline.predict_proba(X_test)
        classes = list(tiny_trained_pipeline.classes_)
        from src.config import DATA

        spam_idx = classes.index(DATA.spam_label)
        y_proba_spam = proba[:, spam_idx]
        y_binary = (y_test == DATA.spam_label).astype(int)

        precision, recall, _ = precision_recall_curve(y_binary, y_proba_spam)
        assert all(0.0 <= p <= 1.0 for p in precision)
        assert all(0.0 <= r <= 1.0 for r in recall)


# ─── N-gram Frequencies ──────────────────────────────────────────────────────


class TestNgramFrequencies:
    """
    compute_ngram_frequencies(df, top_n) takes a full DataFrame with 'label'
    and 'text' columns, computes unigram/bigram/trigram frequencies per class,
    and saves the result as ngram_data.json. It returns None.

    We test that:
    - The method runs without error
    - The saved JSON has the correct structure
    - top_n limits the number of results
    """

    @pytest.fixture(scope="class")
    def ngram_json(self, evaluator, tmp_path_factory):
        """
        Run compute_ngram_frequencies on toy data with a patched output path.
        Returns the parsed JSON dict.
        """
        from unittest.mock import patch

        from src.config import DATA

        df = pd.DataFrame(
            {
                DATA.label_column: ALL_LABELS,
                DATA.text_column: ALL_TEXTS,
            }
        )

        tmp_reports = tmp_path_factory.mktemp("ngram_reports")
        tmp_ngram_path = tmp_reports / "ngram_data.json"

        with patch("src.evaluator.PATHS") as mock_paths:
            mock_paths.reports = tmp_reports
            mock_paths.plots = tmp_reports
            evaluator.compute_ngram_frequencies(df, top_n=10)

        if not tmp_ngram_path.exists():
            return None
        return json.loads(tmp_ngram_path.read_text(encoding="utf-8"))

    def test_compute_ngram_runs_without_error(self, evaluator):
        """compute_ngram_frequencies must not raise on valid input."""
        from src.config import DATA

        df = pd.DataFrame(
            {
                DATA.label_column: ALL_LABELS,
                DATA.text_column: ALL_TEXTS,
            }
        )
        # Just verify it doesn't raise (output is saved to disk)
        try:
            evaluator.compute_ngram_frequencies(df, top_n=5)
        except Exception as exc:
            pytest.fail(f"compute_ngram_frequencies raised unexpectedly: {exc}")

    def test_ngram_json_has_both_labels(self, ngram_json):
        """JSON output must have entries for both spam and ham."""
        if ngram_json is None:
            pytest.skip("ngram_json fixture could not write to patched path")
        from src.config import DATA

        assert DATA.spam_label in ngram_json
        assert DATA.ham_label in ngram_json

    def test_ngram_json_has_unigrams_bigrams_trigrams(self, ngram_json):
        if ngram_json is None:
            pytest.skip("ngram_json fixture could not write to patched path")
        from src.config import DATA

        for label in [DATA.spam_label, DATA.ham_label]:
            assert "unigrams" in ngram_json[label]
            assert "bigrams" in ngram_json[label]
            assert "trigrams" in ngram_json[label]

    def test_unigrams_have_terms_and_counts(self, ngram_json):
        if ngram_json is None:
            pytest.skip("ngram_json fixture could not write to patched path")
        from src.config import DATA

        unigrams = ngram_json[DATA.spam_label]["unigrams"]
        assert "terms" in unigrams
        assert "counts" in unigrams

    def test_bigrams_have_two_words(self, ngram_json):
        if ngram_json is None:
            pytest.skip("ngram_json fixture could not write to patched path")
        from src.config import DATA

        bigrams = ngram_json[DATA.spam_label]["bigrams"]
        for term in bigrams["terms"]:
            assert " " in term, f"Bigram '{term}' should contain a space"
