"""
Post-training artifact generation for the Email Intelligence Platform.

This module generates all supplementary files that the Streamlit dashboard
reads at startup — so users never wait for computation inside the UI.

Generated artifacts:
    reports/model_metadata.json     — Comprehensive best-model profile
    reports/sample_predictions.json — ~20 pre-classified email examples
    reports/lime_examples.json      — Pre-computed LIME explanations
    reports/model_summary.md        — Human-readable narrative summary

Design rationale:
    Separating artifact generation from evaluation (evaluator.py) follows
    the Single Responsibility Principle:
    - evaluator.py  → computes metrics and saves plots/raw data
    - reporter.py   → generates human-facing artifacts from computed results

    The Streamlit app reads JSON files at startup via @st.cache_data.
    This means all ML work happens once (during evaluate.py), and the UI
    is purely a presentation layer with zero ML computation at startup.
"""

from __future__ import annotations

import platform
import sys
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from src.classifier import CLASSIFIER_INFO
from src.config import DATA, MODEL, PATHS
from src.explainer import EmailExplainer
from src.logger import get_logger
from src.predictor import EmailPredictor
from src.trainer import ModelTrainer
from src.utils import save_json

logger = get_logger(__name__)


class ModelReporter:
    """
    Generates all human-facing artifacts after model training and evaluation.

    Usage (called from scripts/evaluate.py after ModelEvaluator.evaluate_all()):
        reporter = ModelReporter()
        reporter.generate_all(trainer, all_metrics, X_test, y_test, df)
    """

    def generate_all(
        self,
        trainer: ModelTrainer,
        all_metrics: dict[str, Any],
        X_test: pd.Series,
        y_test: pd.Series,
        df: pd.DataFrame,
    ) -> None:
        """
        Run all artifact generators in sequence.

        Args:
            trainer:     Fitted ModelTrainer with cv_results and best_model_key.
            all_metrics: Evaluation metrics from ModelEvaluator.evaluate_all().
            X_test:      Held-out test email texts.
            y_test:      Held-out test labels.
            df:          Full dataset (for n-gram analysis).
        """
        logger.info("=== Generating supplementary artifacts ===")
        PATHS.ensure_directories()

        self.generate_model_metadata(trainer, all_metrics, X_test)
        self.generate_sample_predictions(X_test, y_test)
        self.generate_lime_examples(X_test, y_test)
        self.generate_model_summary(trainer, all_metrics)

        logger.info("=== Artifact generation complete ===")

    # ─── Model Metadata ───────────────────────────────────────────────────

    def generate_model_metadata(
        self,
        trainer: ModelTrainer,
        all_metrics: dict[str, Any],
        X_test: pd.Series,
    ) -> None:
        """
        Generate a comprehensive JSON profile of the best model.

        Includes runtime info, vocabulary size, prediction latency,
        and the full metrics suite. This is what the Home Dashboard reads.
        """
        best_key = trainer.best_model_key
        best_pipeline = trainer.trained_pipelines[best_key]
        best_metrics = all_metrics[best_key]
        cv_result = trainer.cv_results[best_key]

        # Vocabulary size from the TF-IDF step inside the pipeline
        feature_union = best_pipeline.named_steps["features"]
        text_pipeline = dict(feature_union.transformer_list)["text_features"]
        tfidf = text_pipeline.named_steps["tfidf"]
        vocab_size = len(tfidf.vocabulary_)

        # Prediction latency (median over 50 warm-up calls)
        sample_text = X_test.iloc[0]
        _ = best_pipeline.predict_proba([sample_text])  # warm-up
        times = []
        for _ in range(50):
            t0 = time.perf_counter()
            best_pipeline.predict_proba([sample_text])
            times.append(time.perf_counter() - t0)
        latency_ms = round(float(np.median(times)) * 1000, 3)

        # Best model hyperparameters
        classifier = best_pipeline.named_steps["classifier"]
        try:
            params = classifier.get_params()
            # Remove nested objects (not JSON serializable)
            params = {
                k: v
                for k, v in params.items()
                if isinstance(v, (int, float, str, bool, type(None)))
            }
        except Exception:
            params = {}

        metadata: dict[str, Any] = {
            "model_name": CLASSIFIER_INFO[best_key].name,
            "model_key": best_key,
            "algorithm": CLASSIFIER_INFO[best_key].description,
            "why_chosen": CLASSIFIER_INFO[best_key].why_chosen,
            "strengths": CLASSIFIER_INFO[best_key].strengths,
            "date_trained": datetime.now(UTC).isoformat(),
            "dataset": {
                "filename": DATA.raw_filename,
                "test_size_ratio": DATA.test_size,
                "test_samples": len(X_test),
            },
            "vocabulary_size": vocab_size,
            "performance": {
                "accuracy": best_metrics["accuracy"],
                "f1_weighted": best_metrics["f1_weighted"],
                "f1_spam": best_metrics["f1_spam"],
                "precision_weighted": best_metrics["precision_weighted"],
                "recall_weighted": best_metrics["recall_weighted"],
                "roc_auc": best_metrics["roc_auc"],
                "average_precision": best_metrics["average_precision"],
            },
            "cross_validation": {
                "folds": MODEL.cv_folds,
                "scoring_metric": MODEL.scoring_metric,
                "mean_f1": cv_result["mean_f1"],
                "std_f1": cv_result["std_f1"],
                "cv_scores": cv_result["cv_scores"],
            },
            "inference": {
                "prediction_latency_ms": latency_ms,
                "feature_dimensions": vocab_size + 10,  # TF-IDF + custom
            },
            "hyperparameters": params,
            "environment": {
                "sklearn_version": sklearn.__version__,
                "python_version": sys.version.split()[0],
                "platform": platform.system(),
            },
        }

        save_json(metadata, PATHS.reports / "model_metadata.json")
        logger.info(
            "Model metadata saved | vocab=%d | latency=%.1fms",
            vocab_size,
            latency_ms,
        )

    # ─── Sample Predictions ───────────────────────────────────────────────

    def generate_sample_predictions(
        self,
        X_test: pd.Series,
        y_test: pd.Series,
        n_per_class: int = 10,
    ) -> None:
        """
        Generate a JSON file with ~20 pre-classified email examples.

        Selects equal numbers of spam and ham examples from the test set
        to ensure the sample is balanced. Each example includes the full
        PredictionResult fields so the UI can display them without rerunning.

        Args:
            X_test:       Test email texts.
            y_test:       True test labels.
            n_per_class:  Number of examples per class (spam + ham).
        """
        try:
            predictor = EmailPredictor().load()
        except FileNotFoundError:
            logger.warning("Model not found. Skipping sample predictions.")
            return

        logger.info(
            "Generating %d sample predictions (%d per class)...",
            n_per_class * 2,
            n_per_class,
        )

        samples: list[dict[str, Any]] = []

        for label in [DATA.spam_label, DATA.ham_label]:
            # Get test samples for this class
            mask = y_test == label
            class_texts = X_test[mask].reset_index(drop=True)
            n_available = min(n_per_class, len(class_texts))

            # Select diverse samples (evenly spaced indices)
            indices = np.linspace(0, n_available - 1, n_available, dtype=int)
            np.random.seed(42)
            np.random.shuffle(indices)
            selected_indices = indices[:n_per_class]

            for idx in selected_indices:
                text = class_texts.iloc[int(idx)]
                t0 = time.perf_counter()
                result = predictor.predict(text)
                inference_ms = round((time.perf_counter() - t0) * 1000, 2)

                samples.append(
                    {
                        "id": len(samples) + 1,
                        "true_label": label,
                        "text_preview": text[:200] + "..." if len(text) > 200 else text,
                        "text_length": len(text),
                        "prediction": result.label,
                        "correct": result.label == label,
                        "confidence": round(result.confidence, 4),
                        "spam_probability": round(result.spam_probability, 4),
                        "ham_probability": round(result.ham_probability, 4),
                        "spam_score": result.spam_score,
                        "risk_level": result.risk_level,
                        "reasons": result.reasons,
                        "email_stats": result.email_stats,
                        "inference_time_ms": inference_ms,
                    }
                )

        # Sort: spam first, then ham
        samples.sort(key=lambda x: (x["true_label"] != DATA.spam_label, x["id"]))

        save_json(
            {"total": len(samples), "samples": samples},
            PATHS.reports / "sample_predictions.json",
        )
        logger.info("Sample predictions saved: %d examples", len(samples))

    # ─── LIME Examples ────────────────────────────────────────────────────

    def generate_lime_examples(
        self,
        X_test: pd.Series,
        y_test: pd.Series,
        n_spam: int = 3,
        n_ham: int = 3,
    ) -> None:
        """
        Generate pre-computed LIME explanations for the Explainability page.

        Running LIME takes 2-5 seconds per example. Pre-computing them here
        means the Streamlit UI can display rich explanations instantly without
        any ML computation at request time.

        Args:
            X_test:  Test email texts.
            y_test:  True test labels.
            n_spam:  Number of spam examples to explain.
            n_ham:   Number of ham examples to explain.
        """
        try:
            predictor = EmailPredictor().load()
        except FileNotFoundError:
            logger.warning("Model not found. Skipping LIME examples.")
            return

        explainer = EmailExplainer(num_features=15, num_samples=1500)
        examples: list[dict[str, Any]] = []

        for label, n in [(DATA.spam_label, n_spam), (DATA.ham_label, n_ham)]:
            mask = y_test == label
            class_texts = X_test[mask].reset_index(drop=True)
            # Pick the first n examples with reasonable length (50-500 chars)
            candidates = class_texts[class_texts.str.len().between(50, 500)].head(n)

            for i, text in enumerate(candidates):
                logger.info("Explaining %s example %d/%d...", label, i + 1, n)
                try:
                    result = predictor.predict(text)
                    explanation = explainer.explain(text, predictor)

                    examples.append(
                        {
                            "id": len(examples) + 1,
                            "label": label,
                            "text": text,
                            "prediction": result.label,
                            "spam_score": result.spam_score,
                            "confidence": round(result.confidence, 4),
                            "top_spam_words": explanation.top_spam_words[:10],
                            "top_ham_words": explanation.top_ham_words[:10],
                            "all_word_weights": explanation.all_word_weights,
                            "explanation_text": explanation.explanation_text,
                        }
                    )
                except Exception as exc:
                    logger.warning("LIME failed for example %d: %s", i, exc)

        save_json(
            {"total": len(examples), "examples": examples},
            PATHS.reports / "lime_examples.json",
        )
        logger.info("LIME examples saved: %d explanations", len(examples))

    # ─── Model Summary ────────────────────────────────────────────────────

    def generate_model_summary(
        self,
        trainer: ModelTrainer,
        all_metrics: dict[str, Any],
    ) -> None:
        """
        Generate a human-readable Markdown model summary.

        This appears on the Home Dashboard and About page.
        Written in plain English so it's accessible to non-technical
        stakeholders reviewing the GitHub repository.
        """
        best_key = trainer.best_model_key
        best_info = CLASSIFIER_INFO[best_key]
        best_m = all_metrics[best_key]
        cv = trainer.cv_results[best_key]

        # Build model comparison table rows
        table_rows: list[str] = []
        for key, m in sorted(
            all_metrics.items(),
            key=lambda x: x[1]["f1_weighted"],
            reverse=True,
        ):
            info = CLASSIFIER_INFO[key]
            crown = " 🏆" if key == best_key else ""
            table_rows.append(
                f"| {info.name}{crown} | {m['accuracy']:.4f} | "
                f"{m['f1_weighted']:.4f} | {m['f1_spam']:.4f} | "
                f"{m['roc_auc']:.4f} |"
            )

        table_md = "\n".join(table_rows)

        summary = f"""# Model Training Summary

## Best Model: {best_info.name}

**Why it won**: {best_info.why_chosen}

### Performance on Test Set

| Metric | Score |
|--------|-------|
| Accuracy | {best_m['accuracy']:.4f} |
| F1-Weighted | {best_m['f1_weighted']:.4f} |
| F1-Spam | {best_m['f1_spam']:.4f} |
| ROC-AUC | {best_m['roc_auc']:.4f} |
| Average Precision | {best_m['average_precision']:.4f} |
| CV F1 (mean ± std) | {cv['mean_f1']:.4f} ± {cv['std_f1']:.4f} |

### Model Comparison

| Model | Accuracy | F1-Weighted | F1-Spam | ROC-AUC |
|-------|----------|-------------|---------|---------|
{table_md}

### Strengths of {best_info.name}
{chr(10).join(f'- {s}' for s in best_info.strengths)}

### Known Limitations
- Binary classification only (spam vs. ham)
- Performance may degrade on email domains not represented in the training data
- LIME explanations are local approximations and may not reflect global model behavior
- Does not parse email headers, attachments, or embedded images

### Suitable Use Cases
- Email filtering in personal or small-scale business contexts
- Educational demonstration of NLP and ML classification pipelines
- Baseline benchmark for more advanced deep learning approaches

### Future Improvements
- Incorporate email header features (sender domain, Reply-To mismatch)
- Experiment with transformer-based embeddings (DistilBERT, FastText)
- Add active learning loop for continuous model improvement
- Implement multi-class classification (phishing, promotional, legitimate)
- Add confidence threshold tuning for precision-recall trade-off control

---
*Generated on {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}*
"""

        summary_path = PATHS.reports / "model_summary.md"
        summary_path.write_text(summary, encoding="utf-8")
        logger.info("Model summary saved: %s", summary_path)
