"""
Multi-stage NLP text preprocessing for email content.

This module implements a custom sklearn transformer that cleans raw email
text through 10 sequential stages before it is fed to the TF-IDF vectorizer.

Design decision — sklearn Transformer pattern:
    EmailPreprocessor extends BaseEstimator + TransformerMixin, making it
    a first-class sklearn component. This means it:
    - Can live inside a sklearn Pipeline
    - Gets fit/transform/fit_transform for free via TransformerMixin
    - Supports GridSearchCV parameter tuning (get_params/set_params)
    - Is serializable by Joblib alongside the full pipeline

    The alternative (a standalone function) would not be serializable
    and could not participate in sklearn Pipelines cleanly.

Pipeline stages:
    1.  HTML tag removal
    2.  Unicode normalization (NFKD → ASCII)
    3.  URL replacement with __URL__ token
    4.  Email address replacement with __EMAIL__ token
    5.  Lowercasing
    6.  Number normalization → __NUM__
    7.  Punctuation and non-alpha character removal
    8.  NLTK word tokenization
    9.  Stopword removal (English)
    10. WordNet lemmatization
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.base import BaseEstimator, TransformerMixin

from src.logger import get_logger
from src.utils import EMAIL_ADDRESS_PATTERN, URL_PATTERN, download_nltk_resources

# Ensure NLTK resources are available on import
download_nltk_resources()

logger = get_logger(__name__)


class EmailPreprocessor(BaseEstimator, TransformerMixin):
    """
    Multi-stage NLP text preprocessor for raw email content.

    Implements sklearn's BaseEstimator and TransformerMixin to function
    as a native step inside sklearn Pipelines.

    Regex patterns are compiled at the class level (not per-call) to avoid
    recompilation overhead. On large datasets this provides a meaningful
    speedup since each pattern is compiled exactly once.

    The lemmatizer and stopword set are initialized lazily on first use
    to keep import time fast when the module is loaded.
    """

    # ─── Compiled Regex Patterns ──────────────────────────────────────────
    # Imported from src.utils — single source of truth shared across the project.
    # Compiling once at class level (not per-call) still avoids per-call overhead.

    _HTML_PATTERN = re.compile(r"<[^>]+>", re.IGNORECASE)
    _URL_PATTERN = URL_PATTERN
    _EMAIL_PATTERN = EMAIL_ADDRESS_PATTERN
    _NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")
    _NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
    _WHITESPACE_PATTERN = re.compile(r"\s+")

    # ─── Replacement Tokens ───────────────────────────────────────────────
    # Using tokens (not empty strings) preserves the semantic signal that
    # a URL or email address existed. TF-IDF will learn these tokens as
    # spam indicators.
    _URL_TOKEN = " urltoken "
    _EMAIL_TOKEN = " emailtoken "
    _NUM_TOKEN = " numtoken "

    def __init__(self) -> None:
        # Lazy initialization — created on first use in transform()
        self._lemmatizer: WordNetLemmatizer | None = None
        self._stop_words: frozenset[str] | None = None

    # ─── sklearn Interface ────────────────────────────────────────────────

    def fit(self, X: Any, y: Any = None) -> EmailPreprocessor:
        """
        No-op fit. Required for sklearn Pipeline compatibility.

        This preprocessor is stateless — it does not learn anything from
        training data. fit() just returns self.
        """
        return self

    def transform(self, X: Any, y: Any = None) -> list[str]:
        """
        Transform a collection of raw email texts into cleaned strings.

        Args:
            X: Iterable of raw email text strings (list, pd.Series, etc.).
            y: Ignored. Present for sklearn API compatibility.

        Returns:
            List of preprocessed text strings, one per input email.
        """
        return [self._preprocess_single(text) for text in X]

    # ─── Preprocessing Stages ─────────────────────────────────────────────

    def _preprocess_single(self, text: str) -> str:
        """
        Apply all 10 preprocessing stages to a single email string.

        Args:
            text: Raw email text.

        Returns:
            Cleaned, tokenized, lemmatized string ready for TF-IDF.
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        # Stage 1: Remove HTML markup
        text = self._HTML_PATTERN.sub(" ", text)

        # Stage 2: Normalize Unicode (handles Â£, Ã©, etc.)
        text = unicodedata.normalize("NFKD", text)
        text = text.encode("ascii", "ignore").decode("ascii")

        # Stage 3: Replace URLs with token (count preserved by feature extractor)
        text = self._URL_PATTERN.sub(self._URL_TOKEN, text)

        # Stage 4: Replace email addresses with token
        text = self._EMAIL_PATTERN.sub(self._EMAIL_TOKEN, text)

        # Stage 5: Lowercase
        text = text.lower()

        # Stage 6: Replace numbers with token (e.g. "1000000" → "numtoken")
        text = self._NUMBER_PATTERN.sub(self._NUM_TOKEN, text)

        # Stage 7: Remove punctuation and non-alpha characters
        text = self._NON_ALPHA_PATTERN.sub(" ", text)
        text = self._WHITESPACE_PATTERN.sub(" ", text).strip()

        # Stage 8: Tokenize
        tokens = word_tokenize(text)

        # Stage 9: Remove stopwords (English) and single characters
        stop_words = self._get_stop_words()
        tokens = [t for t in tokens if t not in stop_words and len(t) > 1]

        # Stage 10: Lemmatize (e.g. "running" → "run", "prizes" → "prize")
        lemmatizer = self._get_lemmatizer()
        tokens = [lemmatizer.lemmatize(t) for t in tokens]

        return " ".join(tokens)

    # ─── Lazy Resource Accessors ──────────────────────────────────────────

    def _get_lemmatizer(self) -> WordNetLemmatizer:
        """Return the lemmatizer, initializing it on first call."""
        if self._lemmatizer is None:
            self._lemmatizer = WordNetLemmatizer()
        return self._lemmatizer

    def _get_stop_words(self) -> frozenset[str]:
        """
        Return the English stopword set as a frozenset.

        frozenset provides O(1) membership testing vs list's O(n),
        which matters when filtering thousands of tokens per email.
        """
        if self._stop_words is None:
            self._stop_words = frozenset(stopwords.words("english"))
        return self._stop_words
