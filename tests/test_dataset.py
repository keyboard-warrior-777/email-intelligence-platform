"""
Tests for src/dataset.py — DatasetLoader.

What is being tested:
    - CSV loading with standard and alternative column name formats
    - Label validation and normalization (uppercase, whitespace)
    - Duplicate and short text removal
    - Stratified train/test split ratios
    - Descriptive error messages for missing/malformed files

Why these tests matter:
    - The dataset module is the entry point for all training data.
      A silent data quality bug here would propagate through the entire
      training pipeline and corrupt model performance metrics.
    - Column aliasing (v1/v2, Category/Message) supports multiple real-world
      dataset formats. Regressions here would silently break for new users.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import DATA
from src.dataset import DatasetLoader

# ─── File Loading ─────────────────────────────────────────────────────────────


class TestFileLoading:
    def test_loads_standard_csv(self, tmp_dataset_csv: Path):
        """Standard label/text column names load without error."""
        loader = DatasetLoader(filepath=tmp_dataset_csv)
        df = loader.load()
        assert len(df) > 0
        assert DATA.label_column in df.columns
        assert DATA.text_column in df.columns

    def test_loads_uci_format(self, tmp_uci_csv: Path):
        """
        UCI SMS Spam format uses v1/v2 columns.
        Bug this prevents: new users with the UCI dataset would get a
        'Could not identify label column' error without column aliasing.
        """
        loader = DatasetLoader(filepath=tmp_uci_csv)
        df = loader.load()
        assert DATA.label_column in df.columns
        assert DATA.text_column in df.columns
        assert set(df[DATA.label_column].unique()) == {"spam", "ham"}

    def test_raises_for_missing_file(self, tmp_path: Path):
        """Missing dataset produces a helpful error message with download instructions."""
        missing = tmp_path / "nonexistent.csv"
        loader = DatasetLoader(filepath=missing)
        with pytest.raises(FileNotFoundError, match="Dataset not found"):
            loader.load()

    def test_error_message_contains_download_instructions(self, tmp_path: Path):
        loader = DatasetLoader(filepath=tmp_path / "missing.csv")
        with pytest.raises(FileNotFoundError) as exc_info:
            loader.load()
        assert "kaggle" in str(exc_info.value).lower() or "scripts/train.py" in str(
            exc_info.value
        )

    def test_raises_for_missing_label_column(self, tmp_path: Path):
        """CSV without a recognizable label column raises ValueError."""
        bad_csv = tmp_path / "bad.csv"
        pd.DataFrame({"email_body": ["text"], "unknown_col": ["val"]}).to_csv(
            bad_csv, index=False
        )
        loader = DatasetLoader(filepath=bad_csv)
        with pytest.raises(ValueError, match="Could not identify label column"):
            loader.load()

    def test_raises_for_missing_text_column(self, tmp_path: Path):
        """CSV without a recognizable text column raises ValueError."""
        bad_csv = tmp_path / "bad.csv"
        pd.DataFrame({"label": ["spam"], "unknowncol": ["text"]}).to_csv(
            bad_csv, index=False
        )
        loader = DatasetLoader(filepath=bad_csv)
        with pytest.raises(ValueError, match="Could not identify text column"):
            loader.load()


# ─── Label Validation ─────────────────────────────────────────────────────────


class TestLabelValidation:
    def test_normalizes_uppercase_labels(self, tmp_path: Path):
        """
        Labels like 'SPAM' and 'HAM' must be normalized to lowercase.
        Bug this prevents: case mismatch causes all labels to fail validation
        and raises ValueError even for valid datasets with different casing.
        """
        csv_path = tmp_path / "upper.csv"
        pd.DataFrame(
            {
                "label": ["SPAM", "HAM", "Spam", "Ham"],
                "text": [
                    "Win free money now click here",
                    "Hi could you review the proposal",
                    "You won a prize click now",
                    "Team meeting tomorrow at 3pm",
                ],
            }
        ).to_csv(csv_path, index=False)
        loader = DatasetLoader(filepath=csv_path)
        df = loader.load()
        assert set(df[DATA.label_column].unique()) == {"spam", "ham"}

    def test_raises_for_invalid_labels(self, tmp_path: Path):
        """
        Unexpected label values (e.g., 'junk', '1', '0') raise ValueError
        with an informative message listing the offending values.
        """
        csv_path = tmp_path / "invalid.csv"
        pd.DataFrame(
            {
                "label": ["junk", "ham"],
                "text": ["Some text here", "Another email text"],
            }
        ).to_csv(csv_path, index=False)
        loader = DatasetLoader(filepath=csv_path)
        with pytest.raises(ValueError, match="Unexpected label values"):
            loader.load()

    def test_drops_null_rows(self, tmp_path: Path):
        """Rows with null labels or texts are silently dropped."""
        csv_path = tmp_path / "nulls.csv"
        pd.DataFrame(
            {
                "label": ["spam", None, "ham", "spam"],
                "text": ["Free prize", None, "Work report", "WIN NOW"],
            }
        ).to_csv(csv_path, index=False)
        loader = DatasetLoader(filepath=csv_path)
        df = loader.load()
        assert df.isnull().sum().sum() == 0


# ─── Data Cleaning ────────────────────────────────────────────────────────────


class TestDataCleaning:
    def test_removes_duplicates(self, tmp_path: Path):
        """Duplicate emails are removed (same text, same label)."""
        csv_path = tmp_path / "dupes.csv"
        duplicate_text = "Win free money now click here prize"
        pd.DataFrame(
            {
                "label": ["spam", "spam", "ham"],
                "text": [duplicate_text, duplicate_text, "Hi Sarah, meeting at 3pm."],
            }
        ).to_csv(csv_path, index=False)
        loader = DatasetLoader(filepath=csv_path)
        df = loader.load()
        assert len(df) == 2  # One spam + one ham

    def test_removes_short_texts(self, tmp_path: Path):
        """
        Texts shorter than DATA.min_text_length characters are removed.
        Bug this prevents: very short texts ('ok', 'hi') provide no useful
        signal and can confuse the TF-IDF vocabulary.
        """
        csv_path = tmp_path / "short.csv"
        pd.DataFrame(
            {
                "label": ["spam", "ham", "ham"],
                "text": [
                    "a" * 5,  # Too short (< min_text_length)
                    "Hi how are you",  # Just long enough
                    "Meeting at 3pm in the main conference room tomorrow morning.",
                ],
            }
        ).to_csv(csv_path, index=False)
        loader = DatasetLoader(filepath=csv_path)
        df = loader.load()
        all_lengths = df[DATA.text_column].str.len()
        assert all(all_lengths >= DATA.min_text_length)

    def test_output_has_exactly_two_columns(self, tmp_dataset_csv: Path):
        """
        Extra CSV columns (e.g., UCI 'Unnamed: 2') are dropped.
        The loader always returns exactly label + text.
        """
        loader = DatasetLoader(filepath=tmp_dataset_csv)
        df = loader.load()
        assert list(df.columns) == [DATA.label_column, DATA.text_column]


# ─── Train/Test Split ─────────────────────────────────────────────────────────


class TestTrainTestSplit:
    def test_split_ratios_are_correct(self, tmp_dataset_csv: Path):
        loader = DatasetLoader(filepath=tmp_dataset_csv)
        df = loader.load()
        X_train, X_test, y_train, y_test = loader.split(df)
        total = len(X_train) + len(X_test)
        assert total == len(df)
        assert abs(len(X_test) / total - DATA.test_size) < 0.05

    def test_split_is_stratified(self, tmp_dataset_csv: Path):
        """
        Both train and test sets must maintain the spam/ham ratio of the full
        dataset. Without stratification, a fold could have 0 spam examples,
        making metrics meaningless.
        """
        loader = DatasetLoader(filepath=tmp_dataset_csv)
        df = loader.load()
        _, _, y_train, y_test = loader.split(df)
        full_spam_ratio = (df[DATA.label_column] == "spam").mean()
        train_spam_ratio = (y_train == "spam").mean()
        test_spam_ratio = (y_test == "spam").mean()
        # Both should be within 15% of the full dataset ratio (small dataset)
        assert abs(train_spam_ratio - full_spam_ratio) < 0.15
        assert abs(test_spam_ratio - full_spam_ratio) < 0.15

    def test_split_returns_series(self, tmp_dataset_csv: Path):
        loader = DatasetLoader(filepath=tmp_dataset_csv)
        df = loader.load()
        X_train, X_test, y_train, y_test = loader.split(df)
        import pandas as pd

        assert isinstance(X_train, pd.Series)
        assert isinstance(y_train, pd.Series)

    def test_no_overlap_between_splits(self, tmp_dataset_csv: Path):
        """Train and test sets must not share any indices."""
        loader = DatasetLoader(filepath=tmp_dataset_csv)
        df = loader.load()
        X_train, X_test, y_train, y_test = loader.split(df)
        assert len(set(X_train.index) & set(X_test.index)) == 0


# ─── Label Distribution ───────────────────────────────────────────────────────


class TestGetLabelDistribution:
    def test_returns_correct_counts(self, sample_df: pd.DataFrame):
        loader = DatasetLoader()  # filepath doesn't matter for this method
        dist = loader.get_label_distribution(sample_df)
        assert dist["spam"] == 8
        assert dist["ham"] == 8
