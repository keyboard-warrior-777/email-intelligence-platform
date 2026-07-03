"""
Custom hand-crafted email feature extraction for the Email Intelligence Platform.

Why custom features matter (interview-ready explanation):
    TF-IDF captures WHAT words appear. Custom features capture HOW the email
    is written — its structure and style. Spam emails have distinctive patterns:
    excessive capitalization, many URLs, lots of exclamation marks.
    These structural signals are lost after TF-IDF tokenization.

    By combining TF-IDF with custom features via FeatureUnion, the model learns
    from both content and writing style simultaneously. This is how real
    commercial spam filters work.

Design — sklearn Transformer:
    EmailFeatureExtractor extends BaseEstimator + TransformerMixin for Pipeline
    compatibility. It returns a scipy sparse matrix (not dense array) so that
    FeatureUnion can use scipy.sparse.hstack to concatenate it with TF-IDF's
    sparse matrix output without materializing dense arrays in memory.

Features extracted (10 total):
    1.  url_count            — Number of URLs (phishing signal)
    2.  email_count          — Number of email addresses
    3.  caps_ratio           — Fraction of alpha chars that are uppercase
    4.  exclamation_count    — Number of '!' characters
    5.  question_count       — Number of '?' characters
    6.  word_count           — Total word count
    7.  char_count           — Total character count
    8.  avg_word_length      — Mean length of words
    9.  special_char_density — Ratio of special chars to total chars
    10. digit_ratio          — Ratio of digit chars to total chars
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin

from src.logger import get_logger
from src.utils import EMAIL_ADDRESS_PATTERN, URL_PATTERN

logger = get_logger(__name__)

# ─── Public Feature Name Registry ────────────────────────────────────────────
# Order must match the column order returned by _extract_single().
# Used by the evaluator for feature importance axis labels.

CUSTOM_FEATURE_NAMES: list[str] = [
    "url_count",
    "email_count",
    "caps_ratio",
    "exclamation_count",
    "question_count",
    "word_count",
    "char_count",
    "avg_word_length",
    "special_char_density",
    "digit_ratio",
]

_N_FEATURES = len(CUSTOM_FEATURE_NAMES)


class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts 10 hand-crafted numeric features from raw email text.

    Operates on the ORIGINAL (unprocessed) text, not on preprocessed text.
    This is intentional: signals like CAPS ratio and exclamation density
    are meaningful only before normalization destroys them.

    Returns a scipy.sparse.csr_matrix of shape (n_samples, 10).
    Sparse output ensures memory-efficient concatenation with TF-IDF in
    sklearn's FeatureUnion via scipy.sparse.hstack.

    All features are non-negative, satisfying MultinomialNB's constraint.
    """

    # ─── Compiled Patterns ────────────────────────────────────────────
    # Imported from src.utils — single source of truth.
    _URL_PATTERN = URL_PATTERN
    _EMAIL_PATTERN = EMAIL_ADDRESS_PATTERN
    _SPECIAL_CHAR_PATTERN = re.compile(r"[^a-zA-Z0-9\s]")

    # ─── sklearn Interface ────────────────────────────────────────────────

    def fit(self, X: Any, y: Any = None) -> EmailFeatureExtractor:
        """No-op fit for sklearn Pipeline compatibility."""
        return self

    def transform(self, X: Any, y: Any = None) -> sp.csr_matrix:
        """
        Extract features from each email text.

        Args:
            X: Iterable of raw email text strings.

        Returns:
            Sparse matrix of shape (n_samples, 10) with dtype float64.
            Using float64 ensures compatibility with all sklearn estimators.
        """
        feature_matrix = np.array(
            [self._extract_single(text) for text in X],
            dtype=np.float64,
        )
        # Convert to sparse for memory-efficient FeatureUnion concatenation
        return sp.csr_matrix(feature_matrix)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """
        Return feature names as a numpy array.

        sklearn's TransformerMixin.get_feature_names_out() contract requires
        returning np.ndarray (not list[str]). Returning a list causes type
        errors in sklearn's Pipeline.get_feature_names_out() introspection.

        Required by sklearn's feature name protocol (sklearn >= 1.0).
        """
        return np.array(CUSTOM_FEATURE_NAMES, dtype=object)

    # ─── Feature Extraction ───────────────────────────────────────────────

    def _extract_single(self, text: str) -> list[float]:
        """
        Extract all 10 numeric features from a single email string.

        Returns a list of exactly _N_FEATURES floats in the order
        defined by CUSTOM_FEATURE_NAMES.
        """
        if not isinstance(text, str) or not text.strip():
            return [0.0] * _N_FEATURES

        words = text.split()
        word_count = len(words)
        char_count = len(text)

        # URL and email counts (before text is cleaned)
        url_count = float(len(self._URL_PATTERN.findall(text)))
        email_count = float(len(self._EMAIL_PATTERN.findall(text)))

        # CAPS ratio: uppercase alpha chars / total alpha chars
        alpha_chars = sum(c.isalpha() for c in text)
        upper_chars = sum(c.isupper() for c in text if c.isalpha())
        caps_ratio = upper_chars / alpha_chars if alpha_chars > 0 else 0.0

        # Punctuation-based signals
        exclamation_count = float(text.count("!"))
        question_count = float(text.count("?"))

        # Length-based features
        avg_word_length = (
            sum(len(w) for w in words) / word_count if word_count > 0 else 0.0
        )

        # Density-based features
        special_chars = len(self._SPECIAL_CHAR_PATTERN.findall(text))
        special_char_density = special_chars / char_count if char_count > 0 else 0.0

        digit_chars = sum(c.isdigit() for c in text)
        digit_ratio = digit_chars / char_count if char_count > 0 else 0.0

        return [
            url_count,
            email_count,
            caps_ratio,
            exclamation_count,
            question_count,
            float(word_count),
            float(char_count),
            avg_word_length,
            special_char_density,
            digit_ratio,
        ]
