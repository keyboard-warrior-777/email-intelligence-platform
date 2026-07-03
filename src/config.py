"""
Central configuration for the Email Intelligence Platform.

Design philosophy:
    All hyperparameters, file paths, and application settings are defined
    here as frozen dataclasses. 'Frozen' means the instances are immutable —
    you cannot accidentally overwrite a path or hyperparameter at runtime.

    Using dataclasses (not a dict, not a .ini file, not Pydantic) gives us:
    - Full type safety with Python's type system
    - IDE autocompletion for every config key
    - Zero external dependencies
    - Immutability via frozen=True
    - Readable, self-documenting code

Usage:
    from src.config import PATHS, DATA, NLP, MODEL, APP, LOG

    # Access any setting:
    model_path = PATHS.models_saved / MODEL.best_model_filename
    folds = MODEL.cv_folds
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

# ─── Project Root ─────────────────────────────────────────────────────────────
# __file__ is src/config.py → parent is src/ → parent.parent is project root.
ROOT_DIR: Path = Path(__file__).resolve().parent.parent


# ─── Path Configuration ───────────────────────────────────────────────────────
@dataclass(frozen=True)
class PathConfig:
    """
    All project file paths derived from ROOT_DIR.

    Using Path objects (not strings) ensures cross-platform compatibility
    — this works identically on Windows, macOS, and Linux.
    """

    root: Path = ROOT_DIR
    data_raw: Path = ROOT_DIR / "data" / "raw"
    data_processed: Path = ROOT_DIR / "data" / "processed"
    models_saved: Path = ROOT_DIR / "models" / "saved"
    reports: Path = ROOT_DIR / "reports"
    plots: Path = ROOT_DIR / "reports" / "plots"
    sample_emails: Path = ROOT_DIR / "sample_emails"

    def ensure_directories(self) -> None:
        """Create all directories if they don't already exist."""
        dirs = [
            self.data_raw,
            self.data_processed,
            self.models_saved,
            self.reports,
            self.plots,
            self.sample_emails,
        ]
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)


# ─── Data Configuration ───────────────────────────────────────────────────────
@dataclass(frozen=True)
class DataConfig:
    """
    Dataset loading and splitting configuration.

    The platform supports any CSV with two columns:
    - text_column: the raw email text
    - label_column: 'spam' or 'ham'

    These column names match the standard Kaggle spam dataset format.
    """

    raw_filename: str = "spam.csv"
    test_size: float = 0.2  # 80/20 train-test split
    random_state: int = 42  # Fixed seed for reproducibility
    min_text_length: int = 10  # Drop emails shorter than N characters
    label_column: str = "label"
    text_column: str = "text"
    spam_label: str = "spam"
    ham_label: str = "ham"


# ─── NLP Configuration ───────────────────────────────────────────────────────
@dataclass(frozen=True)
class NLPConfig:
    """
    TF-IDF vectorizer configuration.

    Key decisions:
    - ngram_range=(1, 2): Captures both single words and word pairs.
      "free money" is more informative than "free" + "money" separately.
    - max_features=10_000: Caps vocabulary size to prevent memory issues
      with large datasets while retaining the most informative terms.
    - min_df=2: Ignores terms appearing in fewer than 2 documents.
      Prevents overfitting to rare noise words.
    - max_df=0.95: Ignores terms in >95% of documents (de facto stopwords).
    - sublinear_tf=True: Applies log(1 + tf) instead of raw tf.
      Reduces the outsized influence of very frequent terms.
    """

    max_features: int = 10_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.95
    sublinear_tf: bool = True
    analyzer: str = "word"


# ─── Model Configuration ─────────────────────────────────────────────────────
@dataclass(frozen=True)
class ModelConfig:
    """
    Training and serialization configuration.

    cv_folds=5: Stratified 5-fold cross-validation. 'Stratified' ensures
    each fold has the same spam/ham ratio as the full dataset.
    This is critical for imbalanced datasets.

    scoring_metric='f1_weighted': Weighted F1 accounts for class imbalance.
    Accuracy would be misleading if ham >> spam.
    """

    cv_folds: int = 5
    scoring_metric: str = "f1_weighted"
    random_state: int = 42
    best_model_filename: str = "best_model.joblib"
    evaluation_report_filename: str = "evaluation_report.json"
    metrics_filename: str = "model_metrics.json"


# ─── Application Configuration ───────────────────────────────────────────────
@dataclass(frozen=True)
class AppConfig:
    """Streamlit application display settings."""

    app_title: str = "Email Intelligence Platform"
    app_icon: str = "📧"
    page_layout: str = "wide"
    history_max_entries: int = 50
    # Spam risk thresholds for UI labelling
    risk_low_threshold: float = 0.3  # Below this → Low Risk
    risk_medium_threshold: float = 0.6  # Below this → Medium Risk
    # Above medium threshold → High Risk


# ─── Logging Configuration ───────────────────────────────────────────────────
@dataclass(frozen=True)
class LogConfig:
    """
    Structured logging configuration.

    The format includes timestamp, level (padded for alignment),
    module name, and message. This format is readable both in
    the terminal and in log files.
    """

    level: int = logging.INFO
    fmt: str = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
    date_fmt: str = "%Y-%m-%d %H:%M:%S"


# ─── Singleton Configuration Instances ───────────────────────────────────────
# Import these directly in other modules. Never instantiate new config objects.
#
# Example:
#   from src.config import PATHS, DATA, NLP, MODEL, APP, LOG
#
PATHS = PathConfig()
DATA = DataConfig()
NLP = NLPConfig()
MODEL = ModelConfig()
APP = AppConfig()
LOG = LogConfig()
