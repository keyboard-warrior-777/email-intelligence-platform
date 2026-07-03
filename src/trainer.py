"""
Model training, cross-validation, and selection for the Email Intelligence Platform.

Training workflow:
    1. For each of the 5 classifiers, build a complete Pipeline.
    2. Run stratified 5-fold cross-validation on the training set.
    3. Rank by F1-weighted score (robust to class imbalance).
    4. Train the best model on the FULL training set (not just one CV fold).
    5. Also train all other models on the full set (for dashboard comparison).
    6. Serialize the best model pipeline with Joblib.
    7. Save CV results as JSON for the analytics dashboard.

Why train ALL models (not just the best)?
    The model comparison dashboard shows metrics for all 5 models side by side.
    This requires all models to be trained and evaluated on the same test set.
    The best model is simply the one saved for production inference.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.classifier import CLASSIFIER_INFO, build_pipeline, get_classifiers
from src.config import MODEL, PATHS
from src.logger import get_logger
from src.utils import save_json, save_model

logger = get_logger(__name__)


class ModelTrainer:
    """
    Orchestrates training, cross-validation, and model selection.

    After calling train_all(), the following attributes are populated:
        - cv_results: Cross-validation scores for each model
        - trained_pipelines: Fully trained Pipeline objects for each model
        - best_model_key: Key of the highest-scoring model
    """

    def __init__(self) -> None:
        self.cv_results: dict[str, dict[str, Any]] = {}
        self.trained_pipelines: dict[str, Pipeline] = {}
        self.best_model_key: str = ""

    # ─── Public Interface ─────────────────────────────────────────────────

    def train_all(
        self,
        X_train: pd.Series,
        y_train: pd.Series,
    ) -> dict[str, Pipeline]:
        """
        Run the full training workflow for all classifiers.

        Steps:
            1. Cross-validate all classifiers on X_train.
            2. Select the best by F1-weighted score.
            3. Train all classifiers on the full X_train.
            4. Save the best model pipeline to disk.
            5. Persist CV results as JSON.

        Args:
            X_train: Training email texts (pd.Series of strings).
            y_train: Training labels ('spam' or 'ham').

        Returns:
            Dict of {classifier_key: fitted Pipeline} for all 5 classifiers.
        """
        n_classifiers = len(get_classifiers())
        logger.info(
            "=== Starting training: %d classifiers, %d-fold CV ===",
            n_classifiers,
            MODEL.cv_folds,
        )

        # Phase 1: Cross-validation (model selection)
        self.cv_results = self._cross_validate_all(X_train, y_train)
        self.best_model_key = self._select_best_model()

        best_info = CLASSIFIER_INFO[self.best_model_key]
        best_score = self.cv_results[self.best_model_key]["mean_f1"]
        logger.info(
            "=== Best model: %s (CV F1=%.4f) ===",
            best_info.name,
            best_score,
        )

        # Phase 2: Train all models on full training set
        logger.info("Training all models on full training set...")
        for key in get_classifiers():
            self.trained_pipelines[key] = self._train_single(key, X_train, y_train)

        # Phase 3: Persist best model and CV metadata
        best_pipeline = self.trained_pipelines[self.best_model_key]
        saved_path = save_model(best_pipeline, MODEL.best_model_filename)
        logger.info("Best pipeline saved: %s", saved_path)

        self._persist_cv_results()
        logger.info("=== Training complete ===")

        return self.trained_pipelines

    def get_cv_summary_df(self) -> pd.DataFrame:
        """
        Return cross-validation results as a formatted DataFrame.

        Useful for the Streamlit dashboard and for printing a summary table.
        """
        if not self.cv_results:
            raise RuntimeError("No CV results. Call train_all() first.")

        rows = []
        for key, result in self.cv_results.items():
            rows.append(
                {
                    "Model": CLASSIFIER_INFO[key].name,
                    "CV F1 (Mean)": round(result["mean_f1"], 4),
                    "CV F1 (Std)": round(result["std_f1"], 4),
                    "CV F1 (Min)": round(result["min_f1"], 4),
                    "CV F1 (Max)": round(result["max_f1"], 4),
                    "Time (s)": result["training_time_seconds"],
                    "Best": "🏆" if key == self.best_model_key else "",
                    "_key": key,
                }
            )

        return (
            pd.DataFrame(rows)
            .sort_values("CV F1 (Mean)", ascending=False)
            .reset_index(drop=True)
        )

    # ─── Private Methods ──────────────────────────────────────────────────

    def _cross_validate_all(
        self,
        X_train: pd.Series,
        y_train: pd.Series,
    ) -> dict[str, dict[str, Any]]:
        """
        Run stratified K-fold cross-validation for every classifier.

        StratifiedKFold ensures each fold maintains the same spam/ham ratio
        as the full dataset. Without stratification, a fold could accidentally
        contain very few spam examples, giving misleading CV scores.

        n_jobs=-1 parallelizes CV across available CPU cores.
        """
        cv = StratifiedKFold(
            n_splits=MODEL.cv_folds,
            shuffle=True,
            random_state=MODEL.random_state,
        )

        results: dict[str, dict[str, Any]] = {}

        for key in get_classifiers():
            info = CLASSIFIER_INFO[key]
            logger.info("Cross-validating: %s ...", info.name)

            start = time.perf_counter()
            pipeline = build_pipeline(key)

            scores = cross_val_score(
                estimator=pipeline,
                X=X_train,
                y=y_train,
                cv=cv,
                scoring=MODEL.scoring_metric,
                n_jobs=-1,
                error_score="raise",
            )

            elapsed = round(time.perf_counter() - start, 2)

            results[key] = {
                "mean_f1": float(scores.mean()),
                "std_f1": float(scores.std()),
                "min_f1": float(scores.min()),
                "max_f1": float(scores.max()),
                "cv_scores": scores.tolist(),
                "training_time_seconds": elapsed,
            }

            logger.info(
                "  %-30s F1=%.4f ± %.4f | time=%.1fs",
                info.name,
                scores.mean(),
                scores.std(),
                elapsed,
            )

        return results

    def _select_best_model(self) -> str:
        """
        Return the classifier key with the highest mean CV F1-weighted score.

        F1-weighted is used instead of accuracy because the dataset is
        class-imbalanced. Accuracy would reward a model that simply predicts
        the majority class (ham) and ignores spam.
        """
        return max(self.cv_results, key=lambda k: self.cv_results[k]["mean_f1"])

    def _train_single(
        self,
        key: str,
        X_train: pd.Series,
        y_train: pd.Series,
    ) -> Pipeline:
        """Train a single pipeline on the full training set."""
        pipeline = build_pipeline(key)
        pipeline.fit(X_train, y_train)
        logger.info("Trained: %s", CLASSIFIER_INFO[key].name)
        return pipeline

    def _persist_cv_results(self) -> None:
        """Save cross-validation results to JSON for the analytics dashboard."""
        PATHS.ensure_directories()
        payload = {
            "cv_folds": MODEL.cv_folds,
            "scoring_metric": MODEL.scoring_metric,
            "best_model_key": self.best_model_key,
            "best_model_name": CLASSIFIER_INFO[self.best_model_key].name,
            "results": self.cv_results,
        }
        save_json(payload, PATHS.reports / "cv_results.json")
        logger.info("CV results persisted.")
