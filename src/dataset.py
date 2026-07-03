"""
Dataset loading, validation, and splitting for the Email Intelligence Platform.

Supports multiple CSV column formats automatically:
    - Standard:  'label', 'text'
    - UCI SMS:   'v1', 'v2'
    - Kaggle:    'Category', 'Message'

Recommended dataset:
    Kaggle "Email Spam Classification" dataset (~5,572 records).
    Download URL: https://www.kaggle.com/datasets/balaka18/email-spam-classification
    Place the file at: data/raw/spam.csv

    Alternative (also works out of the box):
    UCI SMS Spam Collection: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA, PATHS
from src.logger import get_logger

logger = get_logger(__name__)

# ─── Column Name Aliases ─────────────────────────────────────────────────────
# Maps known column name variants to our internal standard names.
_LABEL_ALIASES: list[str] = ["label", "v1", "category", "class", "spam", "type"]
_TEXT_ALIASES: list[str] = ["text", "v2", "message", "email", "body", "content"]


class DatasetLoader:
    """
    Loads, validates, cleans, and splits the spam email dataset.

    Design:
        Each method performs a single transformation and logs its outcome.
        The public interface is load() → split(), with internal helpers
        for column standardization, validation, and cleaning.

    Usage:
        loader = DatasetLoader()
        df = loader.load()
        X_train, X_test, y_train, y_test = loader.split(df)
    """

    def __init__(self, filepath: Path | None = None) -> None:
        """
        Args:
            filepath: Optional explicit path to the CSV file.
                      Defaults to data/raw/<DATA.raw_filename>.
        """
        self.filepath = filepath or (PATHS.data_raw / DATA.raw_filename)

    # ─── Public Interface ─────────────────────────────────────────────────

    def load(self) -> pd.DataFrame:
        """
        Load the dataset from CSV and apply all validation/cleaning steps.

        Returns:
            Cleaned DataFrame with exactly two columns: 'label' and 'text'.

        Raises:
            FileNotFoundError: If the dataset CSV does not exist.
            ValueError: If required columns are missing or labels are invalid.
        """
        self._check_file_exists()

        logger.info("Loading dataset: %s", self.filepath)
        raw_df = pd.read_csv(self.filepath, encoding="latin-1")
        logger.info("Raw dataset: %d rows, %d columns", *raw_df.shape)

        df = self._standardize_columns(raw_df)
        df = self._validate_labels(df)
        df = self._remove_duplicates_and_short(df)

        spam_count = (df[DATA.label_column] == DATA.spam_label).sum()
        ham_count = (df[DATA.label_column] == DATA.ham_label).sum()

        logger.info(
            "Dataset ready: %d total | %d spam (%.1f%%) | %d ham (%.1f%%)",
            len(df),
            spam_count,
            spam_count / len(df) * 100,
            ham_count,
            ham_count / len(df) * 100,
        )
        return df

    def split(
        self,
        df: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """
        Split the dataset into train and test sets with stratification.

        Stratification ensures both splits maintain the same spam/ham ratio
        as the full dataset. This is critical for imbalanced datasets —
        without it, one split could accidentally have very few spam examples.

        Args:
            df: Cleaned DataFrame from load().

        Returns:
            Tuple of (X_train, X_test, y_train, y_test) as pandas Series.
        """
        X = df[DATA.text_column]
        y = df[DATA.label_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=DATA.test_size,
            random_state=DATA.random_state,
            stratify=y,
        )

        logger.info(
            "Train/test split: %d train | %d test (%.0f%% / %.0f%%)",
            len(X_train),
            len(X_test),
            (1 - DATA.test_size) * 100,
            DATA.test_size * 100,
        )
        return X_train, X_test, y_train, y_test

    def get_label_distribution(self, df: pd.DataFrame) -> dict[str, int]:
        """Return a dict of {label: count} for the given DataFrame."""
        return df[DATA.label_column].value_counts().to_dict()

    # ─── Private Helpers ──────────────────────────────────────────────────

    def _check_file_exists(self) -> None:
        """Raise a descriptive FileNotFoundError if the dataset is missing."""
        if not self.filepath.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.filepath}\n\n"
                "To set up the dataset:\n"
                "  1. Download from Kaggle:\n"
                "     https://www.kaggle.com/datasets/balaka18/email-spam-classification\n"
                "  2. Rename the file to 'spam.csv'\n"
                "  3. Place it in: data/raw/spam.csv\n"
                "  4. Run: python scripts/train.py"
            )

    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rename CSV columns to the internal standard names ('label', 'text').

        Handles column name variants from different dataset sources.
        Case-insensitive matching.

        Raises:
            ValueError: If label or text columns cannot be identified.
        """
        col_lower = {col.lower().strip(): col for col in df.columns}
        mapping: dict[str, str] = {}

        # Find label column
        for alias in _LABEL_ALIASES:
            if alias in col_lower:
                mapping[col_lower[alias]] = DATA.label_column
                break

        # Find text column
        for alias in _TEXT_ALIASES:
            if alias in col_lower:
                mapping[col_lower[alias]] = DATA.text_column
                break

        if DATA.label_column not in mapping.values():
            raise ValueError(
                f"Could not identify label column.\n"
                f"Expected one of: {_LABEL_ALIASES}\n"
                f"Found columns: {list(df.columns)}"
            )
        if DATA.text_column not in mapping.values():
            raise ValueError(
                f"Could not identify text column.\n"
                f"Expected one of: {_TEXT_ALIASES}\n"
                f"Found columns: {list(df.columns)}"
            )

        df = df.rename(columns=mapping)
        # Keep only the two standard columns; drop any extras (e.g., UCI's unnamed cols)
        return df[[DATA.label_column, DATA.text_column]].copy()

    def _validate_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Drop nulls and ensure all labels are 'spam' or 'ham'.

        Normalizes labels to lowercase and strips whitespace.

        Raises:
            ValueError: If unexpected label values are found.
        """
        null_count = df.isnull().sum().sum()
        if null_count > 0:
            logger.warning("Dropping %d rows containing null values.", null_count)
            df = df.dropna()

        # Normalize label strings
        df[DATA.label_column] = (
            df[DATA.label_column].astype(str).str.strip().str.lower()
        )

        valid_labels = {DATA.spam_label, DATA.ham_label}
        invalid_mask = ~df[DATA.label_column].isin(valid_labels)

        if invalid_mask.any():
            invalid = df.loc[invalid_mask, DATA.label_column].unique().tolist()
            raise ValueError(
                f"Unexpected label values: {invalid}\n"
                f"Expected: {sorted(valid_labels)}"
            )

        return df

    def _remove_duplicates_and_short(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate emails and very short texts.

        Very short texts (< DATA.min_text_length chars) are noise —
        they don't contain enough signal for meaningful classification.
        """
        before = len(df)
        df = df.drop_duplicates(subset=[DATA.text_column])
        df = df[df[DATA.text_column].str.len() >= DATA.min_text_length]
        df = df.reset_index(drop=True)

        dropped = before - len(df)
        if dropped > 0:
            logger.info(
                "Removed %d records (duplicates or too short). Remaining: %d",
                dropped,
                len(df),
            )
        return df
