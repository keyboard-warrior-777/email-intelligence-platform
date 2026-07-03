"""
Training entry point for the Email Intelligence Platform.

Usage:
    python scripts/train.py
    python scripts/train.py --data-path data/raw/custom_dataset.csv

This script:
    1. Loads and validates the dataset
    2. Splits into train/test sets
    3. Cross-validates 5 classifiers
    4. Trains the best model on the full training set
    5. Generates word clouds
    6. Saves the best pipeline to models/saved/best_model.joblib

After running this script:
    - Run: python scripts/evaluate.py  (to generate all evaluation plots)
    - Run: streamlit run app/streamlit_app.py  (to launch the web app)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import DatasetLoader
from src.evaluator import ModelEvaluator
from src.logger import get_logger
from src.trainer import ModelTrainer

logger = get_logger("scripts.train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train all classifiers and save the best model."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Path to the dataset CSV. Defaults to data/raw/spam.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger.info("=== Email Intelligence Platform — Training Script ===")

    # ─── Load Dataset ─────────────────────────────────────────────────────
    loader = DatasetLoader(filepath=args.data_path)
    df = loader.load()
    X_train, X_test, y_train, y_test = loader.split(df)

    # ─── Train Models ─────────────────────────────────────────────────────
    trainer = ModelTrainer()
    trainer.train_all(X_train, y_train)

    # ─── Print CV Summary ─────────────────────────────────────────────────
    cv_df = trainer.get_cv_summary_df()
    print("\n" + "=" * 60)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 60)
    print(
        cv_df[["Model", "CV F1 (Mean)", "CV F1 (Std)", "Time (s)", "Best"]].to_string(
            index=False
        )
    )
    print("=" * 60 + "\n")

    # ─── Generate Word Clouds ─────────────────────────────────────────────
    logger.info("Generating word clouds...")
    evaluator = ModelEvaluator()
    evaluator.plot_word_clouds(df)

    logger.info(
        "Training complete. Run 'python scripts/evaluate.py' for full evaluation."
    )


if __name__ == "__main__":
    main()
