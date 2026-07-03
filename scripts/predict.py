"""
CLI prediction entry point for the Email Intelligence Platform.

Usage:
    # Predict from a string argument
    python scripts/predict.py --text "Congratulations! You've won a FREE iPhone!"

    # Predict from a text file
    python scripts/predict.py --file sample_emails/spam_1.txt

    # Output as JSON (useful for scripting)
    python scripts/predict.py --text "Hello team..." --json

Requires:
    - Trained model at models/saved/best_model.joblib
    - Run 'python scripts/train.py' first if model does not exist.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.logger import get_logger
from src.predictor import EmailPredictor

logger = get_logger("scripts.predict")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify an email as spam or ham from the command line."
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--text",
        type=str,
        help="Email text to classify (wrap in quotes).",
    )
    input_group.add_argument(
        "--file",
        type=Path,
        help="Path to a .txt file containing the email text.",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Output result as JSON instead of human-readable format.",
    )
    return parser.parse_args()


def load_text(args: argparse.Namespace) -> str:
    """Load email text from CLI argument or file."""
    if args.text:
        return args.text

    file_path = args.file
    if not file_path.exists():
        print(f"Error: File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    return file_path.read_text(encoding="utf-8")


def main() -> None:
    args = parse_args()
    text = load_text(args)

    predictor = EmailPredictor().load()
    result = predictor.predict(text)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return

    # ─── Human-Readable Output ────────────────────────────────────────────
    divider = "=" * 50
    print(f"\n{divider}")
    print("  EMAIL INTELLIGENCE PLATFORM — PREDICTION")
    print(divider)
    print(f"  Prediction  : {result.label.upper()}")
    print(f"  Confidence  : {result.confidence * 100:.1f}%")
    print(f"  Spam Score  : {result.spam_score}/100")
    print(f"  Risk Level  : {result.risk_level}")
    print(divider)

    if result.reasons:
        print("  Reasons:")
        for reason in result.reasons:
            print(f"    ✗ {reason}")

    print(divider)
    print("  Recommendations:")
    for rec in result.recommendations:
        print(f"    → {rec}")

    print(divider)
    print(
        f"  Email Stats: {result.email_stats['word_count']} words | "
        f"{result.email_stats['url_count']} URLs | "
        f"CAPS {result.email_stats['caps_percentage']}%"
    )
    print(divider + "\n")


if __name__ == "__main__":
    main()
