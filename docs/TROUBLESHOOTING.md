# Troubleshooting Guide — Email Intelligence Platform

---

## Installation Issues

### `pip install` fails with dependency conflicts

**Symptom**: `pip` raises `ResolutionImpossible` or similar on `pip install -r requirements.txt`.

**Solution**: Ensure you are in a clean virtual environment:
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

---

### `ModuleNotFoundError: No module named 'src'`

**Symptom**: Running scripts from an IDE or from a directory other than the project root raises an import error.

**Cause**: Python cannot find the `src` package.

**Solution**: Always run scripts from the repository root:
```bash
# Correct (from repo root)
python scripts/train.py

# Incorrect
cd scripts && python train.py
```

Alternatively, install as an editable package:
```bash
pip install -e ".[dev]"
```

---

### `ModuleNotFoundError: No module named 'numpy'` (in .venv)

**Symptom**: `numpy` is missing even after installing requirements.

**Cause**: You may have activated the wrong virtual environment, or installed into the system Python instead of the venv.

**Solution**:
```bash
# Verify which Python is active
python -c "import sys; print(sys.executable)"
# Should show a path inside your .venv directory

# Re-install into the active environment
pip install numpy
```

---

## NLTK Issues

### `LookupError: Resource punkt not found`

**Symptom**: Running the preprocessor raises a NLTK LookupError.

**Cause**: NLTK resources were not downloaded.

**Solution**: The project auto-downloads NLTK resources on first import via `download_nltk_resources()`. If this fails (e.g., in an offline environment), download manually:

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

---

## Dataset Issues

### `FileNotFoundError: Dataset not found: data/raw/spam.csv`

**Cause**: The dataset CSV file has not been placed in the correct location.

**Solution**:
1. Download `spam.csv` from [Kaggle](https://www.kaggle.com/datasets/balaka18/email-spam-classification)
2. Place it at: `data/raw/spam.csv`

The loader also accepts the UCI SMS format (`v1`/`v2` columns) — ensure the filename matches `DATA.raw_filename` in `config.py` (`"spam.csv"` by default).

### `ValueError: Unexpected label values`

**Cause**: The dataset contains labels other than `"spam"` and `"ham"`.

**Solution**: Inspect your CSV:
```python
import pandas as pd
df = pd.read_csv("data/raw/spam.csv", encoding="latin-1")
print(df.iloc[:, 0].unique())  # Check label column values
```

Normalize the labels to lowercase `"spam"` and `"ham"`.

---

## Training Issues

### Training is very slow

**Cause**: `scripts/evaluate.py` re-trains all 5 models by design (to generate comparative dashboard data). This takes 2–5 minutes on most hardware.

**Solution**: This behavior is intentional. If you only need a trained model for inference (not the dashboard), run only `scripts/train.py` — it takes ~1–2 minutes.

### `MemoryError` during training

**Cause**: The full 10,010-dimensional sparse feature matrix requires ~1 GB of RAM during training.

**Solution**: Reduce `NLP.max_features` in `src/config.py`:
```python
max_features: int = 5_000  # Reduce from 10,000
```

---

## Model File Issues

### `FileNotFoundError: Model not found: models/saved/best_model.joblib`

**Cause**: The model has not been trained yet.

**Solution**: Run:
```bash
python scripts/train.py
```

---

## Dashboard Issues

### Dashboard loads but shows "Model not trained" banner

**Cause**: `models/saved/best_model.joblib` does not exist.

**Solution**: Run `python scripts/train.py` first.

### Analytics page shows "No data available"

**Cause**: `reports/*.json` files have not been generated.

**Solution**: Run `python scripts/evaluate.py`.

### LIME explanation takes very long or times out

**Cause**: LIME generates 3,000 perturbations per explanation. On older hardware, this may take >10 seconds.

**Solution**: The `EmailExplainer` constructor accepts a `num_samples` parameter:
```python
# In src/explainer.py or via reporter.py call:
explainer = EmailExplainer(num_features=15, num_samples=1000)  # Reduce from 3000
```

---

## Docker Issues

### Container starts but dashboard shows empty / model not found

**Cause**: The trained model and report files are not inside the container.

**Solution**: Mount your local artifacts as Docker volumes:
```bash
docker run -p 8501:8501 \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/reports:/app/reports" \
  email-intelligence-platform
```

**Windows PowerShell:**
```powershell
docker run -p 8501:8501 `
  -v "${PWD}\models:/app/models" `
  -v "${PWD}\reports:/app/reports" `
  email-intelligence-platform
```

---

## Test Issues

### Tests fail with `FrozenInstanceError`

**Cause**: A test is attempting to modify a frozen config dataclass.

**Solution**: Do not modify `PATHS`, `DATA`, `NLP`, `MODEL`, `APP`, or `LOG` directly. Use `unittest.mock.patch` to mock the functions that use them:
```python
from unittest.mock import patch
with patch("src.utils.load_model", return_value=mock_pipeline):
    ...
```

### Tests are very slow

**Cause**: The `tiny_trained_pipeline` fixture is being rebuilt per test instead of per session.

**Solution**: Ensure `conftest.py` has `scope="session"` on the `tiny_trained_pipeline` fixture, and that your test functions request it via the fixture parameter name (not by calling it directly).

---

## CI Issues

### CI fails on formatting: `black --check`

**Solution**: Run Black locally before pushing:
```bash
black src/ tests/ scripts/ app/
git add -A && git commit -m "Apply Black formatting"
```

### CI fails on linting: `ruff check`

**Solution**: Run Ruff locally and fix reported issues:
```bash
ruff check src/ tests/ scripts/ app/ --fix
```
