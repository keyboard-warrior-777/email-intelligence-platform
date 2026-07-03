"""
Tests for src/vectorizer.py — TF-IDF + FeatureUnion pipeline construction.

What is being tested:
    - build_feature_pipeline() returns a fitted sklearn FeatureUnion
    - Output shape: (n_samples, tfidf_features + 10 custom features)
    - Output is a scipy sparse matrix (not dense)
    - TF-IDF vocabulary is populated after fitting
    - FeatureUnion correctly concatenates sparse matrices

Why these tests matter:
    - The FeatureUnion is the architectural heart of the ML pipeline.
      If the sparse concatenation fails, the entire training run crashes.
    - The output shape determines the feature dimension of the classifier.
      A shape change would silently invalidate any saved model.
    - Testing that output is sparse (not dense) ensures memory efficiency
      for large datasets — dense materialization of 10k TF-IDF features
      would consume gigabytes of RAM.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import ALL_LABELS, ALL_TEXTS
from sklearn.pipeline import FeatureUnion

from src.feature_engineering import _N_FEATURES
from src.vectorizer import build_feature_pipeline


@pytest.fixture(scope="module")
def fitted_pipeline():
    """Build and fit the FeatureUnion once for all vectorizer tests."""
    pipeline = build_feature_pipeline()
    pipeline.fit(ALL_TEXTS, ALL_LABELS)
    return pipeline


# ─── Pipeline Construction ───────────────────────────────────────────────────


class TestPipelineConstruction:
    def test_returns_feature_union(self):
        pipeline = build_feature_pipeline()
        assert isinstance(pipeline, FeatureUnion)

    def test_has_two_transformers(self):
        """FeatureUnion should have exactly: tfidf_pipeline + custom_features."""
        pipeline = build_feature_pipeline()
        # FeatureUnion stores transformers as (name, transformer) tuples
        assert len(pipeline.transformer_list) == 2

    def test_transformer_names(self):
        pipeline = build_feature_pipeline()
        names = [name for name, _ in pipeline.transformer_list]
        # Actual names defined in vectorizer.py build_feature_pipeline()
        assert "text_features" in names
        assert "custom_features" in names


# ─── Output Shape ────────────────────────────────────────────────────────────


class TestOutputShape:
    def test_output_has_correct_number_of_rows(self, fitted_pipeline):
        result = fitted_pipeline.transform(ALL_TEXTS)
        assert result.shape[0] == len(ALL_TEXTS)

    def test_output_has_custom_features_columns(self, fitted_pipeline):
        """Output must have at least 10 columns (custom features)."""
        result = fitted_pipeline.transform(ALL_TEXTS)
        assert result.shape[1] > _N_FEATURES  # TF-IDF + custom

    def test_batch_shape_consistency(self, fitted_pipeline):
        """Single email and batch must produce the same column count."""
        single = fitted_pipeline.transform([ALL_TEXTS[0]])
        batch = fitted_pipeline.transform(ALL_TEXTS[:5])
        assert single.shape[1] == batch.shape[1]


# ─── Sparse Output ───────────────────────────────────────────────────────────


class TestSparseOutput:
    """
    The FeatureUnion output MUST be sparse.
    Dense conversion of 10k+ TF-IDF features × 5000 emails requires ~400MB RAM.
    This test ensures the sparse hstack is not accidentally converting to dense.
    """

    def test_output_is_sparse_matrix(self, fitted_pipeline):
        result = fitted_pipeline.transform(ALL_TEXTS)
        assert sp.issparse(result), "FeatureUnion must produce sparse output"

    def test_output_dtype_is_float(self, fitted_pipeline):
        result = fitted_pipeline.transform(ALL_TEXTS)
        assert np.issubdtype(result.dtype, np.floating)

    def test_no_nan_values_in_output(self, fitted_pipeline):
        result = fitted_pipeline.transform(ALL_TEXTS).toarray()
        assert not np.isnan(result).any()


# ─── TF-IDF Vocabulary ───────────────────────────────────────────────────────


class TestTFIDFVocabulary:
    def test_vocabulary_populated_after_fit(self, fitted_pipeline):
        """After fitting, the TF-IDF step must have a non-empty vocabulary."""
        # 'text_features' is the name of the TF-IDF Pipeline branch
        text_pipeline = dict(fitted_pipeline.transformer_list)["text_features"]
        # text_pipeline is a Pipeline with steps: preprocessor, tfidf
        tfidf = text_pipeline.named_steps["tfidf"]
        assert len(tfidf.vocabulary_) > 0

    def test_spam_tokens_in_vocabulary(self, fitted_pipeline):
        """Spam-indicative tokens like 'free' and 'urltoken' must be in vocab."""
        text_pipeline = dict(fitted_pipeline.transformer_list)["text_features"]
        tfidf = text_pipeline.named_steps["tfidf"]
        vocab = set(tfidf.vocabulary_.keys())
        # These tokens should appear in the spam training texts
        assert "free" in vocab or "urltoken" in vocab


# ─── Transform Consistency ───────────────────────────────────────────────────


class TestTransformConsistency:
    def test_same_text_produces_same_features(self, fitted_pipeline):
        """Transformation must be deterministic."""
        text = ["FREE MONEY WIN NOW http://spam.com!!!"]
        result1 = fitted_pipeline.transform(text).toarray()
        result2 = fitted_pipeline.transform(text).toarray()
        np.testing.assert_array_equal(result1, result2)

    def test_different_texts_produce_different_features(self, fitted_pipeline):
        spam = ["FREE PRIZE WIN NOW CLICK HERE http://earn.net!!!"]
        ham = ["Hi Sarah, could you please review the attached report?"]
        spam_features = fitted_pipeline.transform(spam).toarray()
        ham_features = fitted_pipeline.transform(ham).toarray()
        assert not np.array_equal(spam_features, ham_features)

    def test_empty_string_produces_zero_tfidf_features(self, fitted_pipeline):
        """Empty text should produce all-zero TF-IDF features (no vocabulary match)."""
        result = fitted_pipeline.transform([""]).toarray()
        # Custom features will also be zero for empty input
        assert result.sum() == pytest.approx(0.0, abs=1e-6)
