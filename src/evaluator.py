"""
Model evaluation and visualization for the Email Intelligence Platform.

Generates the full evaluation suite:
    - Per-model metrics: accuracy, precision, recall, F1, ROC-AUC
    - Confusion matrix (normalized, heatmap)
    - ROC curves (all models, one figure)
    - Precision-Recall curves (all models, one figure)
    - Model comparison bar chart
    - Word clouds (spam and ham)
    - Feature importance (top-N spam-predictive TF-IDF terms)
    - Structured JSON evaluation report

All plots use a dark theme consistent with the Streamlit dark UI.
matplotlib.use("Agg") forces the non-interactive backend — required for
server environments (Docker, Streamlit Cloud) where there is no display.
"""

from __future__ import annotations

import warnings
from typing import Any

import matplotlib

matplotlib.use(
    "Agg"
)  # Must be called before pyplot import — required for headless environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from wordcloud import WordCloud

from src.classifier import CLASSIFIER_INFO
from src.config import DATA, MODEL, PATHS
from src.feature_engineering import CUSTOM_FEATURE_NAMES
from src.logger import get_logger
from src.utils import save_json

logger = get_logger(__name__)

# ─── Visualization Constants ──────────────────────────────────────────────────

_DARK_BG = "#0f1117"
_DARK_AXES = "#1a1c24"
_TEXT_COLOR = "#e0e0e0"
_GRID_COLOR = "#2a2c34"

_PLOT_RCPARAMS: dict[str, Any] = {
    "figure.facecolor": _DARK_BG,
    "axes.facecolor": _DARK_AXES,
    "axes.edgecolor": "#444444",
    "axes.labelcolor": _TEXT_COLOR,
    "text.color": _TEXT_COLOR,
    "xtick.color": "#aaaaaa",
    "ytick.color": "#aaaaaa",
    "grid.color": _GRID_COLOR,
    "grid.alpha": 0.5,
    "legend.facecolor": _DARK_AXES,
    "legend.edgecolor": "#444444",
}

# Model colors for consistent cross-plot identification
_MODEL_COLORS: dict[str, str] = {
    key: info.color for key, info in CLASSIFIER_INFO.items()
}


class ModelEvaluator:
    """
    Computes evaluation metrics and generates all visualizations.

    Usage:
        evaluator = ModelEvaluator()
        all_metrics = evaluator.evaluate_all(trained_pipelines, X_test, y_test)

    All plots are saved to reports/plots/ as PNG files.
    All metrics are saved to reports/evaluation_report.json.
    """

    def __init__(self) -> None:
        plt.rcParams.update(_PLOT_RCPARAMS)
        PATHS.ensure_directories()

    # ─── Public Interface ─────────────────────────────────────────────────

    def evaluate_all(
        self,
        trained_pipelines: dict[str, Pipeline],
        X_test: pd.Series,
        y_test: pd.Series,
    ) -> dict[str, dict[str, Any]]:
        """
        Evaluate all trained models and generate the complete visualization suite.

        Args:
            trained_pipelines: Dict of {key: fitted Pipeline} from ModelTrainer.
            X_test:            Held-out email texts.
            y_test:            Held-out labels.

        Returns:
            Dict of {key: metrics_dict} for all models.
        """
        logger.info(
            "Evaluating %d models on test set (%d samples)...",
            len(trained_pipelines),
            len(X_test),
        )

        all_metrics: dict[str, dict[str, Any]] = {}
        for key, pipeline in trained_pipelines.items():
            all_metrics[key] = self.compute_metrics(pipeline, X_test, y_test, key)

        # Identify best model by F1-weighted for per-model plots
        best_key = max(all_metrics, key=lambda k: all_metrics[k]["f1_weighted"])

        # Generate all visualizations
        self.plot_model_comparison(all_metrics)
        self.plot_roc_curves(trained_pipelines, X_test, y_test)
        self.plot_precision_recall_curves(trained_pipelines, X_test, y_test)
        self.plot_confusion_matrix(
            trained_pipelines[best_key], X_test, y_test, best_key
        )
        self.plot_feature_importance(trained_pipelines[best_key])

        # Save structured JSON report
        save_json(all_metrics, PATHS.reports / MODEL.evaluation_report_filename)
        logger.info("Evaluation complete. Report → %s", PATHS.reports)

        return all_metrics

    def compute_metrics(
        self,
        pipeline: Pipeline,
        X_test: pd.Series,
        y_test: pd.Series,
        model_key: str,
    ) -> dict[str, Any]:
        """
        Compute the full metrics suite for a single fitted pipeline.

        Metrics computed:
            - Accuracy: overall fraction correct (misleading for imbalanced data)
            - F1-weighted: accounts for class imbalance (primary metric)
            - F1-spam: F1 score specifically for the spam class
            - Precision, Recall (weighted)
            - ROC-AUC: area under ROC curve (threshold-independent)
            - Full classification report (per-class precision/recall/F1)

        Args:
            pipeline:   Fitted sklearn Pipeline.
            X_test:     Test texts.
            y_test:     Test labels.
            model_key:  Key for logging and report labelling.

        Returns:
            Dict of all computed metrics.
        """
        y_pred = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)

        classes = list(pipeline.classes_)
        spam_idx = classes.index(DATA.spam_label)
        y_proba_spam = probabilities[:, spam_idx]
        y_binary = (y_test == DATA.spam_label).astype(int)

        metrics: dict[str, Any] = {
            "model_key": model_key,
            "model_name": CLASSIFIER_INFO[model_key].name,
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
            "f1_spam": float(
                f1_score(y_test, y_pred, pos_label=DATA.spam_label, average="binary")
            ),
            "precision_weighted": float(
                precision_score(y_test, y_pred, average="weighted")
            ),
            "recall_weighted": float(recall_score(y_test, y_pred, average="weighted")),
            "roc_auc": float(roc_auc_score(y_binary, y_proba_spam)),
            "average_precision": float(average_precision_score(y_binary, y_proba_spam)),
            "classification_report": classification_report(
                y_test,
                y_pred,
                target_names=["Ham", "Spam"],
                output_dict=True,
            ),
        }

        logger.info(
            "%-30s | Acc=%.4f | F1=%.4f | AUC=%.4f | AP=%.4f",
            CLASSIFIER_INFO[model_key].name,
            metrics["accuracy"],
            metrics["f1_weighted"],
            metrics["roc_auc"],
            metrics["average_precision"],
        )
        return metrics

    # ─── Visualization Methods ────────────────────────────────────────────

    def plot_confusion_matrix(
        self,
        pipeline: Pipeline,
        X_test: pd.Series,
        y_test: pd.Series,
        model_key: str,
    ) -> None:
        """
        Plot a normalized confusion matrix heatmap for the given model.

        Normalization (by row) shows proportions rather than raw counts,
        making it easier to see error rates regardless of class size.
        """
        y_pred = pipeline.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=[DATA.ham_label, DATA.spam_label])
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2%",
            cmap="Blues",
            xticklabels=["Ham", "Spam"],
            yticklabels=["Ham", "Spam"],
            ax=ax,
            linewidths=0.5,
            linecolor="#333",
            cbar_kws={"label": "Proportion", "shrink": 0.8},
        )
        ax.set_title(
            f"Confusion Matrix — {CLASSIFIER_INFO[model_key].name}",
            pad=14,
            fontsize=12,
        )
        ax.set_xlabel("Predicted Label", labelpad=8)
        ax.set_ylabel("True Label", labelpad=8)
        plt.tight_layout()
        self._save_figure(fig, "confusion_matrix.png")

    def plot_roc_curves(
        self,
        trained_pipelines: dict[str, Pipeline],
        X_test: pd.Series,
        y_test: pd.Series,
    ) -> None:
        """Plot ROC curves for all models on a single figure."""
        y_binary = (y_test == DATA.spam_label).astype(int)
        fig, ax = plt.subplots(figsize=(8, 6))

        for key, pipeline in trained_pipelines.items():
            classes = list(pipeline.classes_)
            spam_idx = classes.index(DATA.spam_label)
            y_proba = pipeline.predict_proba(X_test)[:, spam_idx]

            fpr, tpr, _ = roc_curve(y_binary, y_proba)
            auc = roc_auc_score(y_binary, y_proba)
            label = f"{CLASSIFIER_INFO[key].short_name} (AUC={auc:.3f})"

            ax.plot(
                fpr,
                tpr,
                label=label,
                color=_MODEL_COLORS.get(key, "#ffffff"),
                linewidth=2.0,
            )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="#555555",
            alpha=0.7,
            label="Random Classifier (AUC=0.500)",
        )
        ax.set_xlabel("False Positive Rate", labelpad=8)
        ax.set_ylabel("True Positive Rate", labelpad=8)
        ax.set_title("ROC Curves — All Models", pad=14, fontsize=12)
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        self._save_figure(fig, "roc_curves.png")

    def plot_precision_recall_curves(
        self,
        trained_pipelines: dict[str, Pipeline],
        X_test: pd.Series,
        y_test: pd.Series,
    ) -> None:
        """
        Plot Precision-Recall curves for all models.

        PR curves are more informative than ROC curves when the dataset is
        imbalanced. They show the trade-off between catching more spam
        (recall) and avoiding false alarms (precision).
        """
        y_binary = (y_test == DATA.spam_label).astype(int)
        fig, ax = plt.subplots(figsize=(8, 6))

        for key, pipeline in trained_pipelines.items():
            classes = list(pipeline.classes_)
            spam_idx = classes.index(DATA.spam_label)
            y_proba = pipeline.predict_proba(X_test)[:, spam_idx]

            precision, recall, _ = precision_recall_curve(y_binary, y_proba)
            ap = average_precision_score(y_binary, y_proba)
            label = f"{CLASSIFIER_INFO[key].short_name} (AP={ap:.3f})"

            ax.plot(
                recall,
                precision,
                label=label,
                color=_MODEL_COLORS.get(key, "#ffffff"),
                linewidth=2.0,
            )

        ax.set_xlabel("Recall", labelpad=8)
        ax.set_ylabel("Precision", labelpad=8)
        ax.set_title("Precision-Recall Curves — All Models", pad=14, fontsize=12)
        ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        self._save_figure(fig, "pr_curves.png")

    def plot_model_comparison(self, all_metrics: dict[str, dict[str, Any]]) -> None:
        """Bar chart comparing all models across Accuracy, F1-Weighted, and ROC-AUC."""
        metrics_spec = [
            ("accuracy", "Accuracy"),
            ("f1_weighted", "F1-Weighted"),
            ("roc_auc", "ROC-AUC"),
        ]

        model_keys = list(all_metrics.keys())
        x = np.arange(len(model_keys))
        width = 0.25
        fig, ax = plt.subplots(figsize=(13, 6))

        for i, (metric_key, metric_label) in enumerate(metrics_spec):
            values = [all_metrics[k][metric_key] for k in model_keys]
            bars = ax.bar(
                x + i * width,
                values,
                width,
                label=metric_label,
                alpha=0.88,
            )
            for bar, val in zip(bars, values, strict=False):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.001,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color=_TEXT_COLOR,
                )

        ax.set_xticks(x + width)
        ax.set_xticklabels(
            [CLASSIFIER_INFO[k].short_name for k in model_keys],
            rotation=10,
            ha="right",
            fontsize=9,
        )
        ax.set_ylim(0.88, 1.01)
        ax.set_ylabel("Score", labelpad=8)
        ax.set_title("Model Performance Comparison", pad=14, fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.25)
        plt.tight_layout()
        self._save_figure(fig, "model_comparison.png")

    def plot_word_clouds(self, df: pd.DataFrame) -> None:
        """
        Generate word clouds for spam and ham email collections.

        Args:
            df: Full dataset DataFrame with 'label' and 'text' columns.
        """
        for label, filename, colormap in [
            (DATA.spam_label, "spam_wordcloud.png", "Reds"),
            (DATA.ham_label, "ham_wordcloud.png", "Blues"),
        ]:
            subset = df[df[DATA.label_column] == label][DATA.text_column]
            combined_text = " ".join(subset.tolist())

            wc = WordCloud(
                width=900,
                height=450,
                background_color=_DARK_BG,
                colormap=colormap,
                max_words=120,
                collocations=False,
                prefer_horizontal=0.9,
            ).generate(combined_text)

            fig, ax = plt.subplots(figsize=(11, 5.5))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            ax.set_title(
                f"Most Common Words — {label.capitalize()} Emails",
                pad=12,
                fontsize=12,
            )
            plt.tight_layout()
            self._save_figure(fig, filename)

    def plot_feature_importance(
        self,
        pipeline: Pipeline,
        top_n: int = 25,
    ) -> None:
        """
        Plot the top N spam-predictive features from the best model.

        Extracts coefficients from Logistic Regression or LinearSVC internals.
        Positive coefficients indicate spam-predictive features.
        Negative coefficients indicate ham-predictive features.

        Gracefully skips if the classifier does not expose coefficients
        (e.g., Random Forest, which uses feature_importances_ instead).
        """
        try:
            coef, feature_names = self._extract_coefficients(pipeline)
            if coef is None:
                return

            n = min(top_n, len(coef))
            # Top N by absolute coefficient value
            top_idx = np.argsort(np.abs(coef))[-n:][::-1]
            top_names = [
                feature_names[i] if i < len(feature_names) else f"feature_{i}"
                for i in top_idx
            ]
            top_scores = coef[top_idx]

            colors = ["#FF6B6B" if s > 0 else "#4FC3F7" for s in top_scores]

            fig, ax = plt.subplots(figsize=(10, max(6, n * 0.32)))
            ax.barh(
                range(n),
                top_scores[::-1],
                color=colors[::-1],
                alpha=0.85,
            )
            ax.set_yticks(range(n))
            ax.set_yticklabels(
                [name[:40] for name in top_names[::-1]],
                fontsize=8.5,
            )
            ax.set_xlabel(
                "Coefficient (+ spam predictive, − ham predictive)", labelpad=8
            )
            ax.set_title(f"Top {n} Most Influential Features", pad=14, fontsize=12)
            ax.axvline(x=0, color="#555555", linewidth=0.8)
            ax.grid(True, axis="x", alpha=0.25)
            plt.tight_layout()
            self._save_figure(fig, "feature_importance.png")

        except Exception as exc:
            logger.warning("Could not generate feature importance plot: %s", exc)

    # ─── Raw Data Export (for Plotly Dashboard) ───────────────────────────

    def save_raw_evaluation_data(
        self,
        trained_pipelines: dict[str, Pipeline],
        X_test: pd.Series,
        y_test: pd.Series,
        all_metrics: dict[str, dict[str, Any]],
    ) -> None:
        """
        Save raw evaluation data as JSON for the Streamlit interactive dashboard.

        The Streamlit dashboard uses Plotly for interactive charts. Plotly needs
        the raw data arrays (fpr, tpr, precision, recall) — it cannot read PNG files.
        Saving this data here means the dashboard can build interactive charts at
        startup without re-running any ML computation.

        Saves:
            reports/roc_curve_data.json        — (fpr, tpr, auc) per model
            reports/pr_curve_data.json         — (precision, recall, ap) per model
            reports/confusion_matrix_data.json — raw + normalized confusion matrix
            reports/feature_importance_data.json — feature names + coefficients
            reports/metrics_summary.json       — flat metrics table for the dashboard
        """
        logger.info("Saving raw evaluation data for dashboard...")
        y_binary = (y_test == DATA.spam_label).astype(int)
        best_key = max(all_metrics, key=lambda k: all_metrics[k]["f1_weighted"])

        # ── ROC Curve Data ────────────────────────────────────────────────
        roc_data: dict[str, Any] = {}
        for key, pipeline in trained_pipelines.items():
            classes = list(pipeline.classes_)
            spam_idx = classes.index(DATA.spam_label)
            y_proba = pipeline.predict_proba(X_test)[:, spam_idx]
            fpr, tpr, _ = roc_curve(y_binary, y_proba)
            auc = roc_auc_score(y_binary, y_proba)
            # Downsample to 200 points max (full arrays are thousands of points)
            step = max(1, len(fpr) // 200)
            roc_data[key] = {
                "fpr": fpr[::step].tolist(),
                "tpr": tpr[::step].tolist(),
                "auc": round(float(auc), 4),
                "model_name": CLASSIFIER_INFO[key].short_name,
                "color": CLASSIFIER_INFO[key].color,
            }
        save_json(roc_data, PATHS.reports / "roc_curve_data.json")

        # ── PR Curve Data ─────────────────────────────────────────────────
        pr_data: dict[str, Any] = {}
        for key, pipeline in trained_pipelines.items():
            classes = list(pipeline.classes_)
            spam_idx = classes.index(DATA.spam_label)
            y_proba = pipeline.predict_proba(X_test)[:, spam_idx]
            precision, recall, _ = precision_recall_curve(y_binary, y_proba)
            ap = average_precision_score(y_binary, y_proba)
            step = max(1, len(precision) // 200)
            pr_data[key] = {
                "precision": precision[::step].tolist(),
                "recall": recall[::step].tolist(),
                "ap": round(float(ap), 4),
                "model_name": CLASSIFIER_INFO[key].short_name,
                "color": CLASSIFIER_INFO[key].color,
            }
        save_json(pr_data, PATHS.reports / "pr_curve_data.json")

        # ── Confusion Matrix Data ─────────────────────────────────────────
        best_pipeline = trained_pipelines[best_key]
        y_pred = best_pipeline.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=[DATA.ham_label, DATA.spam_label])
        cm_norm = (cm.astype(float) / cm.sum(axis=1, keepdims=True)).tolist()
        save_json(
            {
                "best_model_key": best_key,
                "best_model_name": CLASSIFIER_INFO[best_key].name,
                "labels": ["Ham", "Spam"],
                "matrix_raw": cm.tolist(),
                "matrix_normalized": cm_norm,
                "test_size": int(len(X_test)),
            },
            PATHS.reports / "confusion_matrix_data.json",
        )

        # ── Feature Importance Data ────────────────────────────────────────
        try:
            coef, feature_names = self._extract_coefficients(best_pipeline)
            if coef is not None:
                top_n = 30
                top_idx = np.argsort(np.abs(coef))[-top_n:][::-1]
                save_json(
                    {
                        "model_name": CLASSIFIER_INFO[best_key].name,
                        "features": [
                            feature_names[i] if i < len(feature_names) else f"feat_{i}"
                            for i in top_idx
                        ],
                        "coefficients": coef[top_idx].tolist(),
                        "colors": ["spam" if coef[i] > 0 else "ham" for i in top_idx],
                    },
                    PATHS.reports / "feature_importance_data.json",
                )
        except Exception as exc:
            logger.warning("Could not save feature importance data: %s", exc)

        # ── Flat Metrics Summary ───────────────────────────────────────────
        metrics_summary = []
        for key, m in all_metrics.items():
            metrics_summary.append(
                {
                    "model_key": key,
                    "model_name": CLASSIFIER_INFO[key].name,
                    "short_name": CLASSIFIER_INFO[key].short_name,
                    "color": CLASSIFIER_INFO[key].color,
                    "accuracy": round(m["accuracy"], 4),
                    "f1_weighted": round(m["f1_weighted"], 4),
                    "f1_spam": round(m["f1_spam"], 4),
                    "precision_weighted": round(m["precision_weighted"], 4),
                    "recall_weighted": round(m["recall_weighted"], 4),
                    "roc_auc": round(m["roc_auc"], 4),
                    "average_precision": round(m["average_precision"], 4),
                    "is_best": key == best_key,
                }
            )
        save_json(
            {"best_model": best_key, "models": metrics_summary},
            PATHS.reports / "metrics_summary.json",
        )
        logger.info("Raw evaluation data saved to reports/")

    def compute_ngram_frequencies(self, df: pd.DataFrame, top_n: int = 30) -> None:
        """
        Compute token, bigram, and trigram frequencies for spam and ham emails.

        Uses CountVectorizer with different ngram_range settings on raw text.
        Saved as JSON for the n-gram analysis tab in the Streamlit dashboard.

        Args:
            df:    Full dataset DataFrame with 'label' and 'text' columns.
            top_n: Number of top n-grams to save per class per n-gram type.
        """
        logger.info("Computing n-gram frequencies...")

        result: dict[str, Any] = {}

        for label in [DATA.spam_label, DATA.ham_label]:
            texts = df[df[DATA.label_column] == label][DATA.text_column].tolist()
            result[label] = {}

            for ngram_name, ngram_range in [
                ("unigrams", (1, 1)),
                ("bigrams", (2, 2)),
                ("trigrams", (3, 3)),
            ]:
                vec = CountVectorizer(
                    ngram_range=ngram_range,
                    max_features=top_n,
                    stop_words="english",
                )
                try:
                    matrix = vec.fit_transform(texts)
                    counts = np.asarray(matrix.sum(axis=0)).ravel()
                    vocab = vec.get_feature_names_out()
                    sorted_idx = np.argsort(counts)[::-1]
                    result[label][ngram_name] = {
                        "terms": vocab[sorted_idx].tolist(),
                        "counts": counts[sorted_idx].tolist(),
                    }
                except Exception as exc:
                    logger.warning(
                        "N-gram computation failed (%s): %s", ngram_name, exc
                    )
                    result[label][ngram_name] = {"terms": [], "counts": []}

        save_json(result, PATHS.reports / "ngram_data.json")
        logger.info("N-gram frequency data saved.")

    # ─── Helper Methods ───────────────────────────────────────────────────

    def _extract_coefficients(
        self, pipeline: Pipeline
    ) -> tuple[np.ndarray | None, list[str]]:
        """
        Extract coefficient array and matching feature names from a pipeline.

        Handles Logistic Regression, SGDClassifier, and CalibratedClassifierCV
        wrapping LinearSVC.

        Returns:
            Tuple of (coefficients array, feature_names list).
            Returns (None, []) if coefficients cannot be extracted.
        """
        classifier = pipeline.named_steps["classifier"]
        feature_union = pipeline.named_steps["features"]

        # Build full feature name list
        text_pipeline = dict(feature_union.transformer_list)["text_features"]
        tfidf = text_pipeline.named_steps["tfidf"]
        tfidf_names = list(tfidf.get_feature_names_out())
        all_names = tfidf_names + CUSTOM_FEATURE_NAMES

        # Extract coefficients depending on classifier type
        if hasattr(classifier, "coef_"):
            coef = np.array(classifier.coef_).ravel()
        elif hasattr(classifier, "calibrated_classifiers_"):
            # CalibratedClassifierCV wrapping LinearSVC
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                coef = np.mean(
                    [
                        cc.estimator.coef_.ravel()
                        for cc in classifier.calibrated_classifiers_
                    ],
                    axis=0,
                )
        else:
            logger.info(
                "Classifier '%s' does not expose linear coefficients. "
                "Skipping feature importance plot.",
                type(classifier).__name__,
            )
            return None, []

        return coef, all_names

    def _save_figure(self, fig: plt.Figure, filename: str) -> None:
        """Save a matplotlib figure to the plots directory and close it."""
        path = PATHS.plots / filename
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=_DARK_BG)
        plt.close(fig)
        logger.info("Plot saved: %s", path)
