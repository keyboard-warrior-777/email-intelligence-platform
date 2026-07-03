# Architecture — Email Intelligence Platform

## Design Philosophy

This project is built around three principles that separate it from tutorial-level implementations:

1. **Offline computation, online presentation.** All ML computation runs once during `evaluate.py`. The Streamlit dashboard reads pre-computed JSON files — it performs zero ML at startup. This makes the UI feel like a production SaaS product.
2. **Sklearn-native pipelines.** All preprocessing, feature extraction, and prediction are encapsulated in sklearn `Pipeline` objects. This guarantees no data leakage between training and inference.
3. **Single responsibility per module.** Each file in `src/` does exactly one thing. None import from `app/` or `scripts/`.

---

## Component Map

```
TRAINING PHASE (scripts/train.py, scripts/evaluate.py)
┌─────────────┐   ┌─────────────┐   ┌──────────────┐   ┌─────────────┐
│ DatasetLoader│──▶│ ModelTrainer│──▶│ ModelEvaluator│──▶│ ModelReporter│
└─────────────┘   └─────────────┘   └──────────────┘   └─────────────┘
       │                 │                  │                   │
       ▼                 ▼                  ▼                   ▼
 data/raw/        models/saved/      reports/*.json      reports/*.json
 spam.csv        best_model.joblib  roc_curve_data.json  model_metadata.json

SERVING PHASE (streamlit run app/streamlit_app.py)
┌───────────────────────────────────────────────────────────────────┐
│                        streamlit_app.py                            │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ charts.py│  │ styles.py│  │ EmailPredictor│  │ EmailExplainer│  │
│  │ (Plotly) │  │  (CSS)   │  │  (live ~10ms)│  │  (on demand) │  │
│  └──────────┘  └──────────┘  └──────────────┘  └──────────────┘  │
└───────────────────────────────────────────────────────────────────┘
```

---

## Pipeline Architecture (Core Design)

```
Raw Email Text
      │
      ├────────────────────────────────────────────────────────┐
      │                                                        │
      ▼                                                        ▼
[Branch 1: Text Features]                        [Branch 2: Custom Features]
EmailPreprocessor (10 stages):                   EmailFeatureExtractor:
  1. Strip HTML                                    • url_count
  2. Unicode normalize (NFKD → ASCII)              • email_count
  3. Replace URLs → urltoken                       • caps_ratio
  4. Replace emails → emailtoken                   • exclamation_count
  5. Lowercase                                     • question_count
  6. Replace numbers → numtoken                    • word_count
  7. Remove punctuation                            • char_count
  8. NLTK word_tokenize                            • avg_word_length
  9. Stopwords removal (frozenset O(1))            • special_char_density
  10. WordNet lemmatize                            • digit_ratio
         │                                                     │
         ▼                                                     ▼
TfidfVectorizer                               scipy.sparse.csr_matrix
  ngram_range=(1,2)                             shape: (n_samples, 10)
  max_features=10,000
  sublinear_tf=True
  min_df=2, max_df=0.95
  strip_accents="unicode"
         │
         ▼
  sparse matrix
  shape: (n_samples, 10,000)
         │
         └────────────────────────────────────────────────────┘
                                   │
                           scipy.sparse.hstack
                                   │
                                   ▼
                     Unified Feature Matrix
                     shape: (n_samples, 10,010)
                                   │
                                   ▼
                            Classifier
                   (LR / SVM / NB / RF / SGD)
```

### Why FeatureUnion, not ColumnTransformer?

`ColumnTransformer` is designed for DataFrames with heterogeneous column types. `FeatureUnion` applies multiple transformers to the **same input**. Since both branches receive the same raw email text string, `FeatureUnion` is architecturally correct.

### Why custom features extracted from raw text?

CAPS ratio, URL count, and exclamation density are meaningful structural signals. `EmailPreprocessor` lowercases and strips punctuation — extracting custom features after preprocessing would zero out these signals. `EmailFeatureExtractor` operates on the original text before normalization.

---

## Module Responsibilities

| Module | Responsibility |
|--------|---------------|
| `config.py` | Frozen dataclass configuration; immutable at runtime |
| `logger.py` | Named hierarchical logger factory |
| `dataset.py` | CSV loading, column normalization, validation, splitting |
| `preprocessing.py` | 10-stage NLP cleaner (sklearn TransformerMixin) |
| `feature_engineering.py` | 10 structural features → sparse matrix |
| `vectorizer.py` | FeatureUnion assembly (TF-IDF + custom) |
| `classifier.py` | 5 classifier definitions + pipeline factory |
| `trainer.py` | Cross-validation, model selection, serialization |
| `evaluator.py` | Metrics, matplotlib plots, JSON export for dashboard |
| `predictor.py` | Single + batch inference, PredictionResult dataclass |
| `explainer.py` | LIME word-level explainability |
| `reporter.py` | JSON artifact generation for dashboard pre-loading |
| `utils.py` | Shared regex patterns, JSON I/O, model serialization |

---

## Data Flow: Training

```
data/raw/spam.csv
    │
    ▼ DatasetLoader.load()
DataFrame [label, text]
    │
    ▼ DatasetLoader.split()
X_train, X_test, y_train, y_test
    │
    ├── StratifiedKFold(5) × 5 classifiers → cv_results
    ├── Select best model by mean_f1
    ├── Train all 5 models on full X_train
    └── save_model(best_pipeline, "best_model.joblib")
        save_json(cv_results, "reports/cv_results.json")
```

## Data Flow: Evaluation

```
trained_pipelines + X_test + y_test
    │
    ├── compute_metrics() × 5 → all_metrics
    ├── Generate matplotlib PNG plots → reports/plots/
    ├── save_raw_evaluation_data() → reports/*.json (for Plotly)
    ├── compute_ngram_frequencies() → reports/ngram_data.json
    └── ModelReporter.generate_all()
        ├── model_metadata.json
        ├── sample_predictions.json
        ├── lime_examples.json
        └── model_summary.md
```

## Data Flow: Inference

```
streamlit run app/streamlit_app.py
    │
    ├── @st.cache_resource: EmailPredictor().load()  [once, all users]
    ├── @st.cache_data: load_json(reports/*.json)    [once per file]
    │
    └── User submits email
        ▼
        EmailPredictor.predict(text)   ~10ms
        PredictionResult {label, confidence, spam_score, reasons, ...}
        │
        └── Optional: EmailExplainer.explain(text, predictor)  ~3s
```

---

## Configuration System

```python
# All config in frozen dataclasses — FrozenInstanceError if mutated
@dataclass(frozen=True)
class PathConfig:
    root: Path = ROOT_DIR
    data_raw: Path = ROOT_DIR / "data" / "raw"
    models_saved: Path = ROOT_DIR / "models" / "saved"
    reports: Path = ROOT_DIR / "reports"

PATHS = PathConfig()  # Singleton — import this, never instantiate your own
```

`frozen=True` raises `FrozenInstanceError` on mutation, preventing the class of runtime bugs where a training loop accidentally overwrites a path or hyperparameter. All paths use `pathlib.Path` for cross-platform compatibility.

---

## Testing Architecture

```
tests/
├── conftest.py                    ← Session-scoped fixtures
├── test_dataset.py                ← CSV loading, normalization, splitting
├── test_preprocessing.py          ← All 10 preprocessing stages
├── test_feature_engineering.py    ← All 10 custom features
├── test_vectorizer.py             ← FeatureUnion output shape and dtype
├── test_trainer.py                ← CV, model selection, serialization
├── test_evaluator.py              ← Metrics computation, JSON export
├── test_predictor.py              ← Single/batch prediction
├── test_explainer.py              ← LIME integration
├── test_reporter.py               ← Artifact generation
└── test_utils.py                  ← JSON I/O, regex, serialization
```

The session-scoped `tiny_trained_pipeline` fixture trains once for the entire session, keeping the full 224-test suite under 60 seconds.
