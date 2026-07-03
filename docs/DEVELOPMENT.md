# Development Guide — Email Intelligence Platform

## Prerequisites

| Tool | Minimum Version | Purpose |
|------|----------------|---------|
| Python | 3.12 | Runtime |
| Git | 2.40+ | Version control |
| Docker (optional) | 24.0+ | Container build/run |

---

## Setup

### 1. Clone and enter the repository

```bash
git clone https://github.com/keyboard-warrior-777/email-intelligence-platform.git
cd email-intelligence-platform
```

### 2. Create a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install in editable mode with dev tools

```bash
pip install -e ".[dev]"
```

This installs the project as an editable package (changes to `src/` are immediately reflected without reinstalling) and includes `pytest`, `ruff`, and `black`.

Alternatively, using `requirements.txt` directly:
```bash
pip install -r requirements.txt
```

### 4. Download the dataset

Download `spam.csv` from [Kaggle](https://www.kaggle.com/datasets/balaka18/email-spam-classification) and place it at:
```
data/raw/spam.csv
```

The `DatasetLoader` also auto-detects the UCI SMS format (`v1`/`v2` columns) without configuration changes.

---

## Development Workflow

### Full training + evaluation pipeline

```bash
# Step 1: Train all classifiers (CV + best model saved)
python scripts/train.py

# Step 2: Generate all evaluation artifacts
# NOTE: This re-trains all 5 models to generate comparative dashboard data.
# Expected runtime: 2-5 minutes. This is intentional — see docs/ARCHITECTURE.md.
python scripts/evaluate.py

# Step 3: Launch the dashboard
streamlit run app/streamlit_app.py
```

### CLI prediction (without the dashboard)

```bash
# Classify from command line
python scripts/predict.py --text "Congratulations! You've won a FREE iPhone!"

# Classify from a text file
python scripts/predict.py --file sample_emails/spam_1.txt

# JSON output
python scripts/predict.py --text "Your invoice is attached." --json
```

---

## Running Tests

```bash
# Run the full test suite
python -m pytest

# Run with verbose output
python -m pytest -v

# Run a specific test module
python -m pytest tests/test_predictor.py -v

# Run only fast tests (skip slow integration tests)
python -m pytest -m "not slow"

# Run with coverage (requires pytest-cov)
python -m pytest --cov=src --cov-report=term-missing
```

---

## Code Quality

### Linting (Ruff)

```bash
ruff check src/ tests/ scripts/ app/
```

Ruff enforces: pycodestyle (E/W), pyflakes (F), isort (I), pep8-naming (N), pyupgrade (UP), flake8-bugbear (B), flake8-comprehensions (C4).

### Formatting (Black)

```bash
# Check formatting
black --check src/ tests/ scripts/ app/

# Apply formatting
black src/ tests/ scripts/ app/
```

Both tools are configured in `pyproject.toml` with `line-length = 88`.

---

## Code Standards

### Type Hints
All public functions and methods must have complete type hints. Use `from __future__ import annotations` at the top of every module for forward reference support.

```python
# Correct
def predict(self, text: str) -> PredictionResult:
    ...

# Incorrect — missing return type
def predict(self, text: str):
    ...
```

### Docstrings
Use Google-style docstrings for all public classes, methods, and functions:

```python
def compute_metrics(
    self,
    pipeline: Pipeline,
    X_test: pd.Series,
    y_test: pd.Series,
    model_key: str,
) -> dict[str, Any]:
    """
    Compute the full metrics suite for a single fitted pipeline.

    Args:
        pipeline:  Fitted sklearn Pipeline.
        X_test:    Test email texts.
        y_test:    Test labels.
        model_key: Key for logging and report labelling.

    Returns:
        Dict mapping metric names to float values.
    """
```

### Logging
Use structured logging, never `print()` in library code:

```python
from src.logger import get_logger
logger = get_logger(__name__)

logger.info("Dataset loaded: %d records", len(df))
logger.warning("Low sample count: %d", count)
logger.error("Failed to load: %s", error)
```

Use `%s` format strings (not f-strings) in logging calls — this defers string formatting until the message is actually emitted, avoiding unnecessary work when the log level is suppressed.

### Error Handling
Raise specific exceptions with actionable messages:

```python
# Correct — user knows exactly what to do
raise FileNotFoundError(
    f"Dataset not found: {self.filepath}\n"
    "Download from https://www.kaggle.com/datasets/balaka18/email-spam-classification\n"
    "Place at: data/raw/spam.csv"
)

# Incorrect — unhelpful
raise FileNotFoundError("File not found")
```

### Configuration
Never hardcode paths or hyperparameters. Always read from `src/config.py`:

```python
from src.config import PATHS, DATA, NLP, MODEL

# Correct
model_path = PATHS.models_saved / MODEL.best_model_filename

# Incorrect
model_path = Path("models/saved/best_model.joblib")
```

---

## Architecture Rules

1. **`src/` is a library.** Modules in `src/` must not import from `app/` or `scripts/`.
2. **Pipelines are the API.** All ML logic belongs inside sklearn Pipelines. No raw transform calls outside a Pipeline.
3. **No ML in the Streamlit app.** `app/streamlit_app.py` reads pre-computed JSON files and calls `EmailPredictor.predict()`. Nothing heavier.
4. **Test isolation.** Tests must not write to `data/raw/`, `models/saved/`, or `reports/`. Use `tmp_path` from pytest fixtures for any disk I/O.
5. **Single responsibility.** If a function does two things, split it into two functions.

---

## Project Structure Reference

```
email-intelligence-platform/
├── src/                    ← Core ML library
│   ├── config.py
│   ├── logger.py
│   ├── dataset.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── vectorizer.py
│   ├── classifier.py
│   ├── trainer.py
│   ├── evaluator.py
│   ├── predictor.py
│   ├── explainer.py
│   ├── reporter.py
│   └── utils.py
├── app/                    ← Streamlit presentation layer
│   ├── streamlit_app.py
│   ├── charts.py
│   └── styles.py
├── scripts/                ← CLI entry points
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/                  ← pytest test suite
├── data/
│   ├── raw/                ← Dataset (not committed)
│   └── processed/          ← Reserved for future use
├── models/
│   └── saved/              ← Trained model (not committed)
├── reports/                ← JSON artifacts + PNG plots (not committed)
├── sample_emails/          ← Demo emails for CLI
├── assets/
│   └── screenshots/        ← Dashboard screenshots for README
├── .github/workflows/      ← CI configuration
├── docs/                   ← Documentation
├── pyproject.toml          ← Build system + tool config
├── requirements.txt        ← Direct dependencies
├── Dockerfile
├── README.md
├── LICENSE
├── CHANGELOG.md
└── ROADMAP.md
```

---

## Contributing

1. Fork the repository on GitHub.
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Make your changes following the code standards above.
4. Run the full test suite: `python -m pytest`
5. Run linting: `ruff check src/ tests/ scripts/ app/`
6. Run formatting: `black --check src/ tests/ scripts/ app/`
7. Open a pull request with a clear description of your changes.

CI will automatically run formatting, linting, and tests on your pull request.

