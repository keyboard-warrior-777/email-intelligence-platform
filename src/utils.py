"""
Shared utility functions for the Email Intelligence Platform.

This module contains stateless helpers used across the entire codebase.
No business logic lives here — only pure utility functions for I/O,
formatting, NLTK resource management, and data conversion.

Shared constants (also used by preprocessing and feature_engineering):
    URL_PATTERN           — Matches http/https URLs
    EMAIL_ADDRESS_PATTERN — Matches RFC-5321-style email addresses

Centralizing these patterns here ensures all modules use identical
regex logic. A bug fix or improvement only needs to happen in one place.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import nltk
import numpy as np

from src.config import PATHS
from src.logger import get_logger

logger = get_logger(__name__)

# ─── Shared Compiled Regex Patterns ──────────────────────────────────────────
# Defined here and imported by preprocessing.py, feature_engineering.py,
# and predictor.py. A single source of truth prevents silent divergence
# if the regex logic ever needs to be updated.

URL_PATTERN = re.compile(
    r"http[s]?://(?:[a-zA-Z]|[0-9]|[$\-_@.&+!*(),]|(?:%[0-9a-fA-F]{2}))+",
    re.IGNORECASE,
)
"""Matches http and https URLs. Source of truth for the entire project."""

EMAIL_ADDRESS_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)
"""Matches RFC-5321-style email addresses. Source of truth for the entire project."""

# ─── NLTK Resource Management ─────────────────────────────────────────────────

_NLTK_RESOURCES: list[tuple[str, str]] = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]


def download_nltk_resources() -> None:
    """
    Download required NLTK resources if not already present.

    Checks for each resource using nltk.data.find() before downloading.
    This means subsequent calls are fast (no-ops) once resources exist.
    Safe to call at module import time.
    """
    for resource_path, resource_id in _NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            logger.info("Downloading NLTK resource: %s", resource_id)
            nltk.download(resource_id, quiet=True)


# ─── Model Serialization ──────────────────────────────────────────────────────


def save_model(pipeline: Any, filename: str) -> Path:
    """
    Serialize a fitted sklearn Pipeline to disk using Joblib.

    Joblib is preferred over pickle for sklearn objects because it handles
    numpy arrays and sparse matrices more efficiently (memory-mapped files).

    Args:
        pipeline: A fitted sklearn Pipeline to serialize.
        filename:  Filename (not full path) to save under models/saved/.

    Returns:
        The full Path where the model was saved.
    """
    PATHS.ensure_directories()
    save_path = PATHS.models_saved / filename
    joblib.dump(pipeline, save_path, compress=3)
    logger.info("Model saved: %s (%.1f KB)", save_path, save_path.stat().st_size / 1024)
    return save_path


def load_model(filename: str) -> Any:
    """
    Load a serialized sklearn Pipeline from disk.

    Args:
        filename: Filename (not full path) under models/saved/.

    Returns:
        The deserialized sklearn Pipeline.

    Raises:
        FileNotFoundError: With a helpful message if the file does not exist.
    """
    model_path = PATHS.models_saved / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Run 'python scripts/train.py' to train and save the model first."
        )

    pipeline = joblib.load(model_path)
    logger.info("Model loaded from: %s", model_path)
    return pipeline


# ─── JSON I/O ─────────────────────────────────────────────────────────────────


def save_json(data: dict[str, Any], filepath: Path) -> None:
    """
    Save a dictionary as a formatted JSON file.

    Args:
        data:     The dictionary to serialize.
        filepath: Full path to the output JSON file.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=_json_serializer)
    logger.debug("JSON saved: %s", filepath)


def load_json(filepath: Path) -> dict[str, Any]:
    """
    Load a JSON file into a dictionary.

    Args:
        filepath: Full path to the JSON file.

    Returns:
        Parsed dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"JSON file not found: {filepath}")

    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


def _json_serializer(obj: Any) -> Any:
    """
    Custom JSON serializer for types not handled by the default encoder.

    Handles numpy floats/ints that appear in metrics dictionaries.
    numpy is imported at module level — this avoids the anti-pattern of
    importing inside a function body on every json.dump call.
    """
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable.")


# ─── Formatting Helpers ───────────────────────────────────────────────────────


def format_percentage(value: float, decimals: int = 1) -> str:
    """
    Format a float in [0, 1] as a human-readable percentage string.

    Args:
        value:    Float between 0 and 1.
        decimals: Number of decimal places.

    Returns:
        Formatted string, e.g. '94.2%'.

    Example:
        >>> format_percentage(0.9423)
        '94.2%'
    """
    return f"{value * 100:.{decimals}f}%"


def compute_spam_score(spam_probability: float) -> int:
    """
    Convert a spam probability to an integer risk score in [0, 100].

    Args:
        spam_probability: Model output probability for the spam class.

    Returns:
        Integer score from 0 (definitely ham) to 100 (definitely spam).

    Example:
        >>> compute_spam_score(0.942)
        94
    """
    return round(float(spam_probability) * 100)
