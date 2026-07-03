# API Reference — Email Intelligence Platform

Complete documentation of all public classes and functions in `src/`.

---

## `src.config`

### `PathConfig`
Frozen dataclass holding all project paths derived from the repository root.

| Attribute | Type | Value |
|-----------|------|-------|
| `root` | `Path` | Repository root directory |
| `data_raw` | `Path` | `data/raw/` |
| `data_processed` | `Path` | `data/processed/` |
| `models_saved` | `Path` | `models/saved/` |
| `reports` | `Path` | `reports/` |
| `plots` | `Path` | `reports/plots/` |
| `sample_emails` | `Path` | `sample_emails/` |

**Method**: `ensure_directories() -> None` — Creates all directories if they don't exist.

**Usage**: `from src.config import PATHS`

### `DataConfig`
| Attribute | Default | Description |
|-----------|---------|-------------|
| `raw_filename` | `"spam.csv"` | Dataset filename in `data/raw/` |
| `test_size` | `0.2` | Fraction of data for test set |
| `random_state` | `42` | Fixed seed for reproducibility |
| `min_text_length` | `10` | Drop emails shorter than N chars |
| `label_column` | `"label"` | Internal label column name |
| `text_column` | `"text"` | Internal text column name |

### `NLPConfig`
| Attribute | Default | Description |
|-----------|---------|-------------|
| `max_features` | `10_000` | TF-IDF vocabulary size cap |
| `ngram_range` | `(1, 2)` | Unigrams and bigrams |
| `min_df` | `2` | Ignore terms in < 2 documents |
| `max_df` | `0.95` | Ignore terms in > 95% of documents |
| `sublinear_tf` | `True` | Apply log(1 + tf) normalization |

### `ModelConfig`
| Attribute | Default | Description |
|-----------|---------|-------------|
| `cv_folds` | `5` | Stratified K-fold splits |
| `scoring_metric` | `"f1_weighted"` | CV scoring metric |
| `random_state` | `42` | Fixed seed for reproducibility |
| `best_model_filename` | `"best_model.joblib"` | Saved model filename |

### `AppConfig`
| Attribute | Default | Description |
|-----------|---------|-------------|
| `history_max_entries` | `50` | Max prediction history entries |
| `risk_low_threshold` | `0.3` | Below → "Low" risk |
| `risk_medium_threshold` | `0.6` | Below → "Medium" risk, above → "High" |

---

## `src.dataset`

### `DatasetLoader`

```python
class DatasetLoader:
    def __init__(self, filepath: Path | None = None) -> None
```

**Args**: `filepath` — Optional explicit CSV path. Defaults to `data/raw/spam.csv`.

#### `load() -> pd.DataFrame`
Load, validate, clean, and return the dataset.

**Returns**: DataFrame with exactly two columns: `label` and `text`.

**Raises**:
- `FileNotFoundError` — Dataset CSV does not exist (with download instructions)
- `ValueError` — Column detection fails or unexpected label values found

#### `split(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]`
Stratified train/test split.

**Returns**: `(X_train, X_test, y_train, y_test)` as pandas Series.

#### `get_label_distribution(df: pd.DataFrame) -> dict[str, int]`
Returns `{"spam": N, "ham": M}` for the given DataFrame.

---

## `src.preprocessing`

### `EmailPreprocessor`

A scikit-learn `TransformerMixin`. Cleans raw email text through 10 sequential stages.

```python
class EmailPreprocessor(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> "EmailPreprocessor"
    def transform(self, X: Any, y: Any = None) -> list[str]
```

**Input**: Iterable of raw email text strings.
**Output**: List of cleaned, tokenized, lemmatized strings.

Stages: HTML removal → Unicode normalization → URL token → Email token → Lowercase → Number token → Punctuation removal → Tokenize → Stopwords → Lemmatize.

---

## `src.feature_engineering`

### `EmailFeatureExtractor`

A scikit-learn `TransformerMixin`. Extracts 10 numeric structural features from raw email text.

```python
class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X: Any, y: Any = None) -> "EmailFeatureExtractor"
    def transform(self, X: Any, y: Any = None) -> scipy.sparse.csr_matrix
    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray
```

**Input**: Iterable of raw email text strings.
**Output**: `csr_matrix` of shape `(n_samples, 10)`, `dtype=float64`.

### `CUSTOM_FEATURE_NAMES`
```python
CUSTOM_FEATURE_NAMES: list[str] = [
    "url_count", "email_count", "caps_ratio",
    "exclamation_count", "question_count", "word_count",
    "char_count", "avg_word_length", "special_char_density", "digit_ratio"
]
```

---

## `src.vectorizer`

### `build_feature_pipeline() -> FeatureUnion`
Build and return the configured (unfitted) FeatureUnion combining TF-IDF and custom features.

**Output shape**: `(n_samples, 10,010)` sparse matrix after fitting.

---

## `src.classifier`

### `get_classifiers() -> dict[str, object]`
Returns fresh, unfitted classifier instances keyed by name.

**Keys**: `"naive_bayes"`, `"logistic_regression"`, `"linear_svm"`, `"random_forest"`, `"sgd_classifier"`

### `build_pipeline(classifier_key: str) -> Pipeline`
Build a complete sklearn Pipeline for the given classifier key.

**Raises**: `ValueError` if key is not recognized.

### `CLASSIFIER_INFO: dict[str, ClassifierInfo]`
Metadata for all 5 classifiers (name, description, strengths, color).

---

## `src.trainer`

### `ModelTrainer`

```python
class ModelTrainer:
    cv_results: dict[str, dict[str, Any]]
    trained_pipelines: dict[str, Pipeline]
    best_model_key: str
```

#### `train_all(X_train, y_train) -> dict[str, Pipeline]`
Run complete training workflow: CV → selection → full training → serialization.

**Returns**: Dict of `{key: fitted_pipeline}` for all 5 classifiers.

#### `get_cv_summary_df() -> pd.DataFrame`
Return cross-validation results as a sorted DataFrame.

**Columns**: `Model`, `CV F1 (Mean)`, `CV F1 (Std)`, `CV F1 (Min)`, `CV F1 (Max)`, `Time (s)`, `Best`

---

## `src.predictor`

### `PredictionResult`

```python
@dataclass
class PredictionResult:
    label: str                    # "spam" or "ham"
    is_spam: bool
    confidence: float             # [0, 1] — probability of predicted class
    spam_probability: float       # [0, 1] — raw spam probability
    ham_probability: float        # [0, 1] — raw ham probability
    spam_score: int               # [0, 100] — gauge meter value
    risk_level: str               # "Low", "Medium", or "High"
    risk_color: str               # Hex color for UI
    email_stats: dict[str, Any]   # word_count, url_count, caps_ratio, etc.
    reasons: list[str]            # Human-readable prediction signals
    recommendations: list[str]    # Actionable next steps

    def to_dict(self) -> dict[str, Any]: ...
```

### `EmailPredictor`

```python
class EmailPredictor:
    def load(self, filename: str = MODEL.best_model_filename) -> "EmailPredictor"
    def predict(self, text: str) -> PredictionResult
    def predict_batch(self, texts: list[str]) -> list[PredictionResult]
    def predict_proba_for_lime(self, texts: list[str]) -> np.ndarray
    @property
    def is_loaded(self) -> bool
```

#### `load(filename)`
Load the serialized pipeline. Returns `self` for chaining: `predictor = EmailPredictor().load()`

#### `predict(text: str) -> PredictionResult`
Classify a single email. Raises `RuntimeError` if not loaded, `ValueError` if text is empty.

#### `predict_batch(texts: list[str]) -> list[PredictionResult]`
Classify multiple emails with a single vectorized pipeline call (5–10× faster than looping).

#### `predict_proba_for_lime(texts: list[str]) -> np.ndarray`
LIME-compatible interface. Returns `(n_samples, 2)` probability array.

---

## `src.explainer`

### `ExplanationResult`

```python
@dataclass
class ExplanationResult:
    top_spam_words: list[tuple[str, float]]  # (word, score) pairs, sorted descending
    top_ham_words: list[tuple[str, float]]   # (word, |score|) pairs, sorted descending
    all_word_weights: dict[str, float]       # All word → importance mappings
    explanation_text: str                    # Human-readable summary
```

### `EmailExplainer`

```python
class EmailExplainer:
    def __init__(self, num_features: int = 15, num_samples: int = 3000) -> None
    def explain(self, text: str, predictor: EmailPredictor) -> ExplanationResult
```

#### `explain(text, predictor)`
Generate LIME explanation. Takes ~3s on modern hardware (3,000 perturbations).

**Raises**: `RuntimeError` if predictor is not loaded; `ValueError` if text is empty.

---

## `src.utils`

### Constants

```python
URL_PATTERN: re.Pattern          # Matches http/https URLs
EMAIL_ADDRESS_PATTERN: re.Pattern # Matches RFC-5321-style email addresses
```

### Functions

```python
def download_nltk_resources() -> None
def save_model(pipeline: Any, filename: str) -> Path
def load_model(filename: str) -> Any
def save_json(data: dict[str, Any], filepath: Path) -> None
def load_json(filepath: Path) -> dict[str, Any]
def format_percentage(value: float, decimals: int = 1) -> str
def compute_spam_score(spam_probability: float) -> int
```
