"""
Feature pipeline construction for the Email Intelligence Platform.

This module assembles the FeatureUnion that combines TF-IDF text features
with hand-crafted email features into a single feature matrix.

Architecture (interview-ready explanation):
    The full feature pipeline is a FeatureUnion of two branches:

    Branch 1 — Text Features:
        Raw text → EmailPreprocessor (clean) → TfidfVectorizer (vectorize)
        Output: sparse matrix of shape (n_samples, 10_000)

    Branch 2 — Custom Features:
        Raw text → EmailFeatureExtractor (10 numeric signals)
        Output: sparse matrix of shape (n_samples, 10)

    FeatureUnion concatenates these horizontally via scipy.sparse.hstack:
        Output: sparse matrix of shape (n_samples, 10_010)

    Crucially, BOTH branches receive the SAME raw text as input.
    Branch 1 preprocesses internally; Branch 2 extracts from original text.
    This preserves CAPS ratio and punctuation signals that preprocessing destroys.

    The resulting sparse matrix is then passed to the classifier.

Why FeatureUnion over ColumnTransformer?
    ColumnTransformer is designed for DataFrames with heterogeneous column types.
    FeatureUnion is designed for applying multiple transformers to the SAME input.
    Since both branches receive the same raw text string, FeatureUnion is correct.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import NLP
from src.feature_engineering import EmailFeatureExtractor
from src.logger import get_logger
from src.preprocessing import EmailPreprocessor

logger = get_logger(__name__)


def build_feature_pipeline() -> FeatureUnion:
    """
    Build and return the configured (unfitted) FeatureUnion.

    This function is called once per classifier pipeline in classifier.py.
    Each pipeline gets its own fresh FeatureUnion instance so that fitting
    one pipeline does not affect another.

    TF-IDF Configuration decisions:
        - ngram_range=(1, 2): Unigrams + bigrams. "Free money" is more
          informative than "free" + "money" separately.
        - max_features=10_000: Caps vocabulary. Prevents memory issues and
          reduces overfitting to rare, noisy terms.
        - min_df=2: Ignores terms in < 2 documents (noise words).
        - max_df=0.95: Ignores terms in > 95% of documents (de facto stopwords
          that didn't get caught by NLTK's list).
        - sublinear_tf=True: Uses log(1 + tf) instead of raw tf. Reduces the
          outsized influence of very frequent terms like "the" or "is".
        - strip_accents="unicode": Handles accented characters robustly.

    Returns:
        An unfitted FeatureUnion combining TF-IDF and custom features.
    """
    logger.debug(
        "Building FeatureUnion: TF-IDF (max_features=%d, ngram=%s) + %d custom features",
        NLP.max_features,
        NLP.ngram_range,
        10,
    )

    text_pipeline = Pipeline(
        [
            ("preprocessor", EmailPreprocessor()),
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=NLP.max_features,
                    ngram_range=NLP.ngram_range,
                    min_df=NLP.min_df,
                    max_df=NLP.max_df,
                    sublinear_tf=NLP.sublinear_tf,
                    analyzer=NLP.analyzer,
                    strip_accents="unicode",
                ),
            ),
        ]
    )

    return FeatureUnion(
        transformer_list=[
            ("text_features", text_pipeline),
            ("custom_features", EmailFeatureExtractor()),
        ]
    )
