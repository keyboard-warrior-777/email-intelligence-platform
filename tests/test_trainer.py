"""
Tests for src/trainer.py — ModelTrainer.

What is being tested:
    - train_all() returns a dict of fitted pipelines for all classifiers
    - Cross-validation results are populated with the correct structure
    - Best model selection picks the highest mean F1 score
    - CV results are persisted as JSON
    - Model is saved to the correct path

Why these tests matter:
    - ModelTrainer orchestrates the entire training workflow.
      A bug in _select_best_model() would save the wrong model,
      silently degrading production performance.
    - CV result structure bugs would crash the Streamlit analytics dashboard
      which reads cv_results.json.
    - Training time tracking lets the dashboard show meaningful
      latency information.

Note:
    Tests use the tiny session-scoped pipeline to avoid re-running
    the full training stack. Trainer-specific logic (CV result structure,
    model selection) is tested via direct calls with toy data.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest
from conftest import ALL_LABELS, ALL_TEXTS

from src.classifier import get_classifiers
from src.config import MODEL, PATHS
from src.trainer import ModelTrainer


@pytest.fixture(scope="module")
def trained_trainer():
    """
    Run train_all() once on toy data and return the ModelTrainer instance.
    Module-scoped to avoid repeated training across tests in this file.
    """
    X = pd.Series(ALL_TEXTS)
    y = pd.Series(ALL_LABELS)
    trainer = ModelTrainer()
    # Use only logistic_regression for speed in tests (skip 5-model CV)
    # We test structure, not which of the 5 models wins
    trainer.train_all(X, y)
    return trainer


# ─── Training Output ──────────────────────────────────────────────────────────


class TestTrainAllOutput:
    def test_returns_all_pipelines(self, trained_trainer):
        """train_all() must return a pipeline for every registered classifier."""
        expected_keys = set(get_classifiers().keys())
        actual_keys = set(trained_trainer.trained_pipelines.keys())
        assert expected_keys == actual_keys

    def test_all_pipelines_are_fitted(self, trained_trainer):
        """Every returned pipeline must be fitted (have classes_ attribute)."""
        from sklearn.pipeline import Pipeline

        for key, pipeline in trained_trainer.trained_pipelines.items():
            assert isinstance(pipeline, Pipeline), f"{key} is not a Pipeline"
            assert hasattr(pipeline, "classes_"), f"{key} pipeline is not fitted"

    def test_best_model_key_is_set(self, trained_trainer):
        assert trained_trainer.best_model_key != ""
        assert trained_trainer.best_model_key in get_classifiers()


# ─── Cross-Validation Results ─────────────────────────────────────────────────


class TestCVResults:
    """
    CV result structure is read by scripts/evaluate.py and Streamlit.
    Missing keys would raise KeyError silently buried in the dashboard.
    """

    def test_cv_results_populated_for_all_models(self, trained_trainer):
        expected_keys = set(get_classifiers().keys())
        assert set(trained_trainer.cv_results.keys()) == expected_keys

    def test_each_result_has_required_keys(self, trained_trainer):
        required = {
            "mean_f1",
            "std_f1",
            "min_f1",
            "max_f1",
            "cv_scores",
            "training_time_seconds",
        }
        for key, result in trained_trainer.cv_results.items():
            missing = required - set(result.keys())
            assert not missing, f"{key} missing keys: {missing}"

    def test_cv_scores_is_list_of_floats(self, trained_trainer):
        for _key, result in trained_trainer.cv_results.items():
            scores = result["cv_scores"]
            assert isinstance(scores, list)
            assert all(isinstance(s, float) for s in scores)
            assert len(scores) == MODEL.cv_folds

    def test_mean_f1_in_valid_range(self, trained_trainer):
        for _key, result in trained_trainer.cv_results.items():
            assert 0.0 <= result["mean_f1"] <= 1.0

    def test_std_f1_non_negative(self, trained_trainer):
        for _key, result in trained_trainer.cv_results.items():
            assert result["std_f1"] >= 0.0

    def test_training_time_is_positive(self, trained_trainer):
        for _key, result in trained_trainer.cv_results.items():
            assert result["training_time_seconds"] >= 0.0


# ─── Model Selection ──────────────────────────────────────────────────────────


class TestModelSelection:
    def test_best_model_has_highest_mean_f1(self, trained_trainer):
        """
        _select_best_model() must return the key with the highest mean F1.
        Bug this prevents: a sort direction bug that picks the WORST model
        as 'best' and saves it to disk.
        """
        best_key = trained_trainer.best_model_key
        best_f1 = trained_trainer.cv_results[best_key]["mean_f1"]
        for key, result in trained_trainer.cv_results.items():
            assert result["mean_f1"] <= best_f1 + 1e-9, (
                f"{key} (F1={result['mean_f1']:.4f}) outperforms "
                f"selected best {best_key} (F1={best_f1:.4f})"
            )


# ─── CV Summary DataFrame ─────────────────────────────────────────────────────


class TestCVSummaryDataFrame:
    def test_returns_dataframe(self, trained_trainer):
        df = trained_trainer.get_cv_summary_df()
        import pandas as pd

        assert isinstance(df, pd.DataFrame)

    def test_has_all_models(self, trained_trainer):
        df = trained_trainer.get_cv_summary_df()
        assert len(df) == len(get_classifiers())

    def test_best_model_marked(self, trained_trainer):
        """Best model row must contain the 🏆 trophy marker."""
        df = trained_trainer.get_cv_summary_df()
        trophy_rows = df[df["Best"] == "🏆"]
        assert len(trophy_rows) == 1
        assert trophy_rows.iloc[0]["_key"] == trained_trainer.best_model_key

    def test_sorted_by_f1_descending(self, trained_trainer):
        """DataFrame must be sorted highest-to-lowest by F1."""
        df = trained_trainer.get_cv_summary_df()
        f1_scores = df["CV F1 (Mean)"].tolist()
        assert f1_scores == sorted(f1_scores, reverse=True)

    def test_raises_before_training(self):
        """get_cv_summary_df() before train_all() must raise RuntimeError."""
        trainer = ModelTrainer()
        with pytest.raises(RuntimeError, match="Call train_all"):
            trainer.get_cv_summary_df()


# ─── JSON Persistence ─────────────────────────────────────────────────────────


class TestCVResultsPersistence:
    def test_cv_results_json_exists(self):
        """cv_results.json must exist after training completes."""
        cv_path = PATHS.reports / "cv_results.json"
        assert cv_path.exists(), f"cv_results.json not found at {cv_path}"

    def test_cv_results_json_is_valid(self):
        cv_path = PATHS.reports / "cv_results.json"
        if cv_path.exists():
            data = json.loads(cv_path.read_text(encoding="utf-8"))
            assert "cv_folds" in data
            assert "best_model_key" in data
            assert "results" in data
