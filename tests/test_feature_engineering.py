"""
Tests for src/feature_engineering.py — EmailFeatureExtractor.

What is being tested:
    - Each of the 10 custom features individually with controlled inputs
    - Sparse matrix output shape and dtype
    - sklearn interface (fit/transform/get_feature_names_out)
    - Boundary conditions (zero URLs, all-caps, no words)
    - Non-negativity constraint (required by MultinomialNB)

Why these tests matter:
    - Custom features are hand-crafted domain knowledge that augments TF-IDF.
      A wrong formula (e.g., caps_ratio dividing by 0) would corrupt the
      feature matrix and silently degrade model accuracy.
    - The sparse matrix output shape must match the expected (n_samples, 10).
      A shape mismatch would crash the FeatureUnion concatenation silently.
    - MultinomialNB requires all feature values >= 0. Any negative value
      would raise a cryptic sklearn error during training.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from src.feature_engineering import (
    _N_FEATURES,
    CUSTOM_FEATURE_NAMES,
    EmailFeatureExtractor,
)


@pytest.fixture(scope="module")
def extractor() -> EmailFeatureExtractor:
    return EmailFeatureExtractor()


# ─── sklearn Interface ────────────────────────────────────────────────────────


class TestSklearnInterface:
    def test_fit_returns_self(self, extractor):
        result = extractor.fit(["some text"])
        assert result is extractor

    def test_transform_returns_sparse_matrix(self, extractor):
        result = extractor.transform(["Hello world"])
        assert sp.issparse(result), "Output must be a sparse matrix for FeatureUnion"

    def test_transform_output_shape(self, extractor):
        texts = ["email one", "email two", "email three"]
        result = extractor.transform(texts)
        assert result.shape == (3, _N_FEATURES)

    def test_get_feature_names_out_returns_ndarray(self, extractor):
        """
        sklearn contract: get_feature_names_out must return np.ndarray.
        Bug this prevents: Pipeline.get_feature_names_out() raises TypeError
        if the transformer returns a list instead of ndarray.
        """
        names = extractor.get_feature_names_out()
        assert isinstance(names, np.ndarray)

    def test_feature_names_match_registry(self, extractor):
        names = extractor.get_feature_names_out()
        assert list(names) == CUSTOM_FEATURE_NAMES

    def test_feature_count_is_10(self, extractor):
        assert _N_FEATURES == 10
        assert len(CUSTOM_FEATURE_NAMES) == 10

    def test_output_dtype_is_float64(self, extractor):
        """float64 is required for compatibility with all sklearn estimators."""
        result = extractor.transform(["Test email content"])
        assert result.dtype == np.float64


# ─── Feature 1: URL Count ─────────────────────────────────────────────────────


class TestURLCount:
    """
    URL count is a strong spam signal — phishing emails contain many links.
    Bug this prevents: if URL regex changes in utils.py but not here,
    URL counts would be 0 for all emails, losing a key spam signal.
    """

    def test_counts_single_url(self, extractor):
        text = "Click here http://spam.com for your prize"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("url_count")
        assert features[idx] == 1.0

    def test_counts_multiple_urls(self, extractor):
        text = "Go to http://one.com and https://two.org for more info"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("url_count")
        assert features[idx] == 2.0

    def test_zero_urls_for_plain_text(self, extractor):
        text = "Hi Sarah, please review the attached report."
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("url_count")
        assert features[idx] == 0.0


# ─── Feature 2: Email Count ───────────────────────────────────────────────────


class TestEmailCount:
    def test_counts_single_email_address(self, extractor):
        text = "Reply to prizes@scam.net for your reward"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("email_count")
        assert features[idx] == 1.0

    def test_zero_email_count(self, extractor):
        text = "No email address in this message"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("email_count")
        assert features[idx] == 0.0


# ─── Feature 3: CAPS Ratio ────────────────────────────────────────────────────


class TestCAPSRatio:
    """
    CAPS ratio distinguishes aggressive spam (ALL CAPS SHOUTING) from
    normal emails. Bug this prevents: division by zero on emails with no
    alphabetic characters would produce NaN or crash.
    """

    def test_all_caps_gives_ratio_one(self, extractor):
        text = "FREE MONEY WIN NOW CLICK HERE"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("caps_ratio")
        assert features[idx] == pytest.approx(1.0)

    def test_lowercase_gives_ratio_zero(self, extractor):
        text = "hello this is a normal email"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("caps_ratio")
        assert features[idx] == pytest.approx(0.0)

    def test_mixed_case_gives_intermediate_ratio(self, extractor):
        text = "Hello WORLD"  # 5 upper out of 10 alpha chars = 0.5
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("caps_ratio")
        assert 0.0 < features[idx] < 1.0

    def test_no_alpha_chars_returns_zero_not_nan(self, extractor):
        """A text of only digits/punctuation should return 0.0, not NaN."""
        text = "123 !!! ??? 456"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("caps_ratio")
        assert features[idx] == 0.0
        assert not np.isnan(features[idx])


# ─── Feature 4 & 5: Punctuation Counts ───────────────────────────────────────


class TestPunctuationCounts:
    def test_exclamation_count(self, extractor):
        text = "Win NOW!!! Click here! FREE!!!"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("exclamation_count")
        # 3 (!!!) + 1 (!) + 3 (!!!) = 7 exclamation marks
        assert features[idx] == 7.0

    def test_question_count(self, extractor):
        text = "Are you sure? Is this real? Why not?"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("question_count")
        assert features[idx] == 3.0

    def test_zero_counts_for_plain_text(self, extractor):
        text = "Hi Sarah, please review the attached document."
        features = extractor.transform([text]).toarray()[0]
        exc_idx = CUSTOM_FEATURE_NAMES.index("exclamation_count")
        qst_idx = CUSTOM_FEATURE_NAMES.index("question_count")
        assert features[exc_idx] == 0.0
        assert features[qst_idx] == 0.0


# ─── Features 6 & 7: Word and Char Count ─────────────────────────────────────


class TestLengthFeatures:
    def test_word_count_correct(self, extractor):
        text = "one two three four five"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("word_count")
        assert features[idx] == 5.0

    def test_char_count_correct(self, extractor):
        text = "hello"  # 5 characters
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("char_count")
        assert features[idx] == 5.0


# ─── Feature 8: Average Word Length ──────────────────────────────────────────


class TestAvgWordLength:
    def test_avg_word_length_correct(self, extractor):
        text = "cat dogs elephant"  # (3 + 4 + 8) / 3 = 5.0
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("avg_word_length")
        assert features[idx] == pytest.approx(5.0)

    def test_zero_avg_for_empty(self, extractor):
        features = extractor.transform([""]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("avg_word_length")
        assert features[idx] == 0.0


# ─── Feature 10: Digit Ratio ──────────────────────────────────────────────────


class TestDigitRatio:
    def test_digit_ratio_all_digits(self, extractor):
        text = "12345"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("digit_ratio")
        assert features[idx] == pytest.approx(1.0)

    def test_digit_ratio_no_digits(self, extractor):
        text = "hello world"
        features = extractor.transform([text]).toarray()[0]
        idx = CUSTOM_FEATURE_NAMES.index("digit_ratio")
        assert features[idx] == pytest.approx(0.0)


# ─── Non-negativity (MultinomialNB constraint) ────────────────────────────────


class TestNonNegativity:
    """
    MultinomialNB requires all feature values to be non-negative.
    A single negative value would raise a ValueError during training.
    """

    def test_all_features_non_negative_for_spam(self, extractor):
        text = "FREE MONEY WIN NOW!!! Click http://spam.com CLAIM YOUR PRIZE!!!"
        features = extractor.transform([text]).toarray()[0]
        assert all(f >= 0.0 for f in features), "Negative feature values detected"

    def test_all_features_non_negative_for_ham(self, extractor):
        text = "Hi Sarah, can you send me the quarterly report for Q3?"
        features = extractor.transform([text]).toarray()[0]
        assert all(f >= 0.0 for f in features), "Negative feature values detected"

    def test_all_features_non_negative_for_empty(self, extractor):
        features = extractor.transform([""]).toarray()[0]
        assert all(f >= 0.0 for f in features)

    def test_no_nan_values(self, extractor):
        """NaN values would silently corrupt model weights."""
        texts = [
            "FREE PRIZE!!!",
            "",
            "123",
            "!!!???",
            "hi",
        ]
        result = extractor.transform(texts).toarray()
        assert not np.isnan(result).any(), "NaN values found in feature matrix"


# ─── Edge Cases ───────────────────────────────────────────────────────────────


class TestEdgeCases:
    def test_empty_string_returns_zero_vector(self, extractor):
        features = extractor.transform([""]).toarray()[0]
        assert list(features) == [0.0] * _N_FEATURES

    def test_none_returns_zero_vector(self, extractor):
        features = extractor.transform([None]).toarray()[0]
        assert list(features) == [0.0] * _N_FEATURES

    def test_whitespace_only_returns_zero_vector(self, extractor):
        features = extractor.transform(["   \t\n   "]).toarray()[0]
        assert list(features) == [0.0] * _N_FEATURES

    def test_batch_shape_is_correct(self, extractor):
        texts = ["email one"] * 5
        result = extractor.transform(texts)
        assert result.shape == (5, _N_FEATURES)
