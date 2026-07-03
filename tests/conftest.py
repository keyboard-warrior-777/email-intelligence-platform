"""
Shared pytest fixtures for the Email Intelligence Platform test suite.

Design philosophy:
    - session-scoped fixtures for expensive objects (trained pipeline, NLTK resources)
    - function-scoped fixtures for anything that writes to disk (uses tmp_path)
    - All fixtures are self-documenting: docstrings explain what bug they test against

Fixture hierarchy:
    tiny_trained_pipeline (session) — trains once, reused across all tests
    loaded_predictor (function)     — injects the pipeline directly, no disk I/O
    tmp_dataset_csv (function)      — writes a minimal CSV to a temp directory
"""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import pandas as pd
import pytest

# ─── Representative email texts ──────────────────────────────────────────────
# These are used by multiple test files. Centralizing them here means
# a single change propagates everywhere — no scattered magic strings.

SPAM_TEXTS = [
    "FREE iPhone WIN NOW click here http://spam.com CLAIM your PRIZE!!!",
    "CONGRATULATIONS you have WON $1000000 dollars LIMITED TIME OFFER act now",
    "Click CLICK CLICK to get FREE FREE FREE money now!!! http://earn.net",
    "You are selected as lucky winner click here to claim your prize guaranteed",
    "URGENT: your account will be suspended CALL NOW 1-800-FREE immediately",
    "Win a luxury car FREE! No purchase necessary! Act now! http://click.me",
    "Make $5000 a week working from home. Guaranteed! http://scam.net earn money",
    "AMAZING offer! Get rich quick! Click here! FREE money waiting for you now!",
]

HAM_TEXTS = [
    "Hi Sarah, can you send me the quarterly report for Q3 review?",
    "The meeting is scheduled for Thursday at 3pm. Please confirm your attendance.",
    "I wanted to let you know that the project deadline has been extended by a week.",
    "Could you review the attached document and provide your feedback by Friday?",
    "Thanks for your help with the presentation yesterday. It went very well.",
    "Please find the invoice attached. Payment is due within 30 days of receipt.",
    "The team lunch has been moved to Friday. We hope you can make it.",
    "Let me know if you have any questions about the proposal I sent yesterday.",
]

ALL_TEXTS = SPAM_TEXTS + HAM_TEXTS
ALL_LABELS = ["spam"] * len(SPAM_TEXTS) + ["ham"] * len(HAM_TEXTS)


# ─── NLTK bootstrapping ──────────────────────────────────────────────────────


@pytest.fixture(scope="session", autouse=True)
def ensure_nltk_resources() -> None:
    """
    Download NLTK resources once for the entire test session.

    autouse=True means this runs before every test without needing to be
    explicitly requested. Without this, tests importing preprocessing would
    trigger downloads mid-test, causing unpredictable timing.
    """
    from src.utils import download_nltk_resources

    download_nltk_resources()


# ─── Core data fixtures ───────────────────────────────────────────────────────


@pytest.fixture
def spam_text() -> str:
    """A representative spam email text for single-item tests."""
    return SPAM_TEXTS[0]


@pytest.fixture
def ham_text() -> str:
    """A representative ham email text for single-item tests."""
    return HAM_TEXTS[0]


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """
    A small, balanced DataFrame with 'label' and 'text' columns.

    Uses the standard internal column names so DatasetLoader tests
    don't need to exercise column standardization.
    """
    return pd.DataFrame({"label": ALL_LABELS, "text": ALL_TEXTS})


@pytest.fixture
def tmp_dataset_csv(tmp_path: Path, sample_df: pd.DataFrame) -> Path:
    """
    Write a minimal dataset CSV to a temp directory.

    Returns the full path so tests can pass it to DatasetLoader(filepath=...).
    Using tmp_path ensures isolation — files are cleaned up after each test.

    Bug this prevents:
        Tests that accidentally write to or read from data/raw/spam.csv (the
        real dataset) are silently coupled to the environment. This fixture
        enforces isolation.
    """
    csv_path = tmp_path / "spam.csv"
    sample_df.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def tmp_uci_csv(tmp_path: Path) -> Path:
    """
    A CSV in UCI SMS Spam Collection format (v1, v2 column names).

    Tests that DatasetLoader handles alternative column name conventions.
    """
    data = {
        "v1": ["spam", "ham", "spam", "ham"],
        "v2": [
            "Win a FREE prize now!!! http://win.com",
            "Hi, can you call me back when free?",
            "URGENT claim your $1000 reward today",
            "Team standup at 10am in the main conference room.",
        ],
    }
    csv_path = tmp_path / "sms_spam.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)
    return csv_path


# ─── ML pipeline fixtures ─────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def tiny_trained_pipeline():
    """
    A minimal sklearn Pipeline trained on 16 toy emails.

    Session-scoped so it's built once and shared across all tests that
    need a trained model. Training even a small pipeline takes ~2-5 seconds
    due to NLTK preprocessing; doing it per-test would make the suite
    unacceptably slow.

    Bug this prevents:
        Tests that don't share a trained pipeline may each trigger a full
        training run, making CI pipelines extremely slow and fragile.
    """
    from src.classifier import build_pipeline

    pipeline = build_pipeline("logistic_regression")
    pipeline.fit(ALL_TEXTS, ALL_LABELS)
    return pipeline


@pytest.fixture
def loaded_predictor(tiny_trained_pipeline):
    """
    A fully loaded EmailPredictor backed by the toy pipeline.

    Injects the pipeline directly (no disk I/O) to keep tests fast and
    isolated from the filesystem. Uses internal attribute injection because
    EmailPredictor's .load() is a thin wrapper over load_model().

    Bug this prevents:
        Tests that call EmailPredictor().load() depend on models/saved/
        best_model.joblib existing, making them coupled to the training
        environment rather than testing the predictor logic itself.
    """
    from src.config import DATA
    from src.predictor import EmailPredictor

    predictor = EmailPredictor()
    predictor._pipeline = tiny_trained_pipeline
    predictor._classes = list(tiny_trained_pipeline.classes_)
    predictor._spam_idx = predictor._classes.index(DATA.spam_label)
    predictor._ham_idx = predictor._classes.index(DATA.ham_label)
    return predictor


@pytest.fixture
def saved_model(tmp_path: Path, tiny_trained_pipeline) -> Path:
    """
    Serialize the tiny pipeline to a temp file.

    Returns the full .joblib Path for tests that exercise load_model().

    Bug this prevents:
        load_model() tests would rely on a real trained model file existing,
        making them environment-dependent and fragile in CI.
    """
    model_path = tmp_path / "best_model.joblib"
    joblib.dump(tiny_trained_pipeline, model_path)
    return model_path


# ─── Helpers ──────────────────────────────────────────────────────────────────


def make_csv_bytes(rows: list[dict]) -> bytes:
    """
    Create an in-memory CSV from a list of dicts.

    Used by Streamlit batch-upload tests and evaluator tests that need
    CSV input without writing to disk.
    """
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return buf.read()
