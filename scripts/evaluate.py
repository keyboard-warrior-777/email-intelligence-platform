"""
Evaluation entry point for the Email Intelligence Platform.

Usage:
    python scripts/evaluate.py

Requires:
    - Trained model at models/saved/best_model.joblib
    - Run 'python scripts/train.py' first if model does not exist.

This script:
    1.  Loads the dataset and creates the test split
    2.  Trains all 5 classifiers on the full training set
    3.  Computes full metrics for all classifiers on the test set
    4.  Generates static matplotlib plots (PNG)
    5.  Saves raw JSON data for interactive Plotly dashboard charts
    6.  Computes n-gram frequency distributions (token/bigram/trigram)
    7.  Generates model_metadata.json (comprehensive best-model profile)
    8.  Generates sample_predictions.json (~20 pre-classified examples)
    9.  Generates lime_examples.json (pre-computed LIME explanations)
    10. Generates model_summary.md (narrative summary)
    11. Prints formatted metrics table to terminal

After running this script, launch the dashboard with:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.classifier import CLASSIFIER_INFO
from src.dataset import DatasetLoader
from src.evaluator import ModelEvaluator
from src.logger import get_logger
from src.reporter import ModelReporter
from src.trainer import ModelTrainer

logger = get_logger("scripts.evaluate")


def main() -> None:
    logger.info("=== Email Intelligence Platform — Evaluation Script ===")

    # ─── Load Dataset ─────────────────────────────────────────────────────
    loader = DatasetLoader()
    df = loader.load()
    X_train, X_test, y_train, y_test = loader.split(df)

    # ─── Train All Models ─────────────────────────────────────────────────
    # We train all models here because we need all 5 pipelines for comparison
    # plots and multi-model ROC/PR curves on the dashboard.
    trainer = ModelTrainer()
    trained_pipelines = trainer.train_all(X_train, y_train)

    # ─── Evaluate All Models ──────────────────────────────────────────────
    evaluator = ModelEvaluator()
    all_metrics = evaluator.evaluate_all(trained_pipelines, X_test, y_test)

    # ─── Save Raw Data for Plotly Dashboard ───────────────────────────────
    logger.info("Saving raw data for interactive dashboard charts...")
    evaluator.save_raw_evaluation_data(trained_pipelines, X_test, y_test, all_metrics)

    # ─── Compute N-gram Frequencies ───────────────────────────────────────
    evaluator.compute_ngram_frequencies(df)

    # ─── Generate Supplementary Artifacts ────────────────────────────────
    reporter = ModelReporter()
    reporter.generate_all(trainer, all_metrics, X_test, y_test, df)

    # ─── Print Results Table ──────────────────────────────────────────────
    rows = []
    for key, m in all_metrics.items():
        rows.append(
            {
                "Model": CLASSIFIER_INFO[key].short_name,
                "Accuracy": f"{m['accuracy']:.4f}",
                "F1 (Weighted)": f"{m['f1_weighted']:.4f}",
                "F1 (Spam)": f"{m['f1_spam']:.4f}",
                "ROC-AUC": f"{m['roc_auc']:.4f}",
                "Avg Precision": f"{m['average_precision']:.4f}",
            }
        )

    results_df = pd.DataFrame(rows).sort_values("F1 (Weighted)", ascending=False)

    print("\n" + "=" * 75)
    print("EVALUATION RESULTS (Test Set)")
    print("=" * 75)
    print(results_df.to_string(index=False))
    print("=" * 75)
    print("\nAll artifacts saved to: reports/")
    print(
        "Interactive plots data: reports/roc_curve_data.json, reports/pr_curve_data.json"
    )
    print("Model profile:          reports/model_metadata.json")
    print("Sample predictions:     reports/sample_predictions.json")
    print("LIME examples:          reports/lime_examples.json")
    print("Summary document:       reports/model_summary.md\n")
    print("To launch the dashboard:")
    print("    python -m streamlit run app/streamlit_app.py\n")


if __name__ == "__main__":
    main()
