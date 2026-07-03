# Changelog — Email Intelligence Platform

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
Versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] — 2024-07-02

### Added

**Core ML Library (`src/`)**
- `config.py`: Frozen dataclass configuration system (`PATHS`, `DATA`, `NLP`, `MODEL`, `APP`, `LOG`) — immutable at runtime, type-safe, cross-platform via `pathlib`
- `logger.py`: Named hierarchical logger factory with idempotent initialization
- `dataset.py`: `DatasetLoader` with case-insensitive column alias detection supporting Kaggle, UCI SMS, and generic CSV formats
- `preprocessing.py`: `EmailPreprocessor` sklearn `TransformerMixin` — 10-stage NLP pipeline (HTML, Unicode, URL token, email token, lowercase, number token, punctuation, tokenize, stopwords, lemmatize)
- `feature_engineering.py`: `EmailFeatureExtractor` — 10 structural features (URL count, email count, CAPS ratio, exclamation count, question count, word count, char count, avg word length, special char density, digit ratio) as `scipy.sparse.csr_matrix`
- `vectorizer.py`: `build_feature_pipeline()` assembling `FeatureUnion` of TF-IDF + custom features (10,010-dimensional sparse output)
- `classifier.py`: `CLASSIFIER_INFO` metadata + `build_pipeline()` factory for 5 classifiers (Naive Bayes, Logistic Regression, CalibratedClassifierCV-wrapped LinearSVC, Random Forest, SGD)
- `trainer.py`: `ModelTrainer` with stratified 5-fold CV, F1-weighted model selection, and Joblib serialization
- `evaluator.py`: `ModelEvaluator` computing accuracy, F1-weighted, F1-spam, ROC-AUC, average precision; generating matplotlib PNG plots and exporting raw data as JSON for Plotly
- `predictor.py`: `EmailPredictor` with `PredictionResult` dataclass, vectorized `predict_batch()`, LIME-compatible `predict_proba_for_lime()`
- `explainer.py`: `EmailExplainer` wrapping `LimeTextExplainer` with full Pipeline integration (perturbations update TF-IDF AND structural features)
- `reporter.py`: `ModelReporter` generating `model_metadata.json`, `sample_predictions.json`, `lime_examples.json`, `model_summary.md`
- `utils.py`: Shared compiled regex patterns, JSON I/O with numpy type serialization, Joblib model serialization, formatting helpers

**Training Scripts (`scripts/`)**
- `scripts/train.py`: Cross-validation → model selection → full training → serialization
- `scripts/evaluate.py`: Full evaluation suite → comparative dashboard artifacts
- `scripts/predict.py`: CLI email classifier (text string or file input, JSON output option)

**Streamlit Dashboard (`app/`)**
- `app/streamlit_app.py`: 6-page SaaS-style dashboard (Home, Email Analyzer, Batch Analysis, Analytics, Explainability, About)
- `app/charts.py`: Plotly chart factory — ROC curves, PR curves, confusion heatmap, feature importance, n-gram bars, spam gauge, probability bars, model comparison, LIME word chart
- `app/styles.py`: CSS injection + UI component library (prediction badges, stat grids, risk badges, highlight text)

**Testing (`tests/`)**
- 224 tests across 10 modules
- `conftest.py`: Session-scoped `tiny_trained_pipeline`, `loaded_predictor`, `saved_model` fixtures

**Infrastructure**
- `Dockerfile`: `python:3.12-slim` base, requirements layer caching, NLTK pre-download, non-root app directory
- `.github/workflows/ci.yml`: Ruff lint → Black format check → NLTK download → pytest
- `pyproject.toml`: `[build-system]`, `[project]` metadata, `[project.optional-dependencies]`, tool config for Ruff, Black, pytest

**Documentation**
- `README.md`: Full professional README with architecture diagrams, quick start, model performance, deep dives
- `docs/ARCHITECTURE.md`: Component map, module responsibilities, data flow diagrams
- `docs/DEVELOPMENT.md`: Setup, workflow, code standards, contribution guide
- `docs/USER_GUIDE.md`: Dashboard pages, CLI usage, Python API, dataset formats
- `docs/DEPLOYMENT.md`: Docker, Compose, Streamlit Cloud, Heroku, security notes
- `docs/API_REFERENCE.md`: All public classes, methods, and dataclasses
- `docs/TROUBLESHOOTING.md`: Common issues and solutions
- `docs/INTERVIEW_GUIDE.md`: 30s/2min/5min explanations, Q&A bank, resume keywords
- `docs/CAREER_MATERIALS.md`: GitHub description, resume bullets, LinkedIn description, portfolio descriptions
- `ROADMAP.md`: Planned improvements v1.1 → v2.0
- `LICENSE`: MIT License

### Fixed
- `src/evaluator.py`: Moved `matplotlib.use("Agg")` before `pyplot` import — prevents crash in headless environments (Docker, CI)
- `ci.yml` + `Dockerfile`: Removed `averaged_perceptron_tagger` NLTK download — was never used by the codebase
- `app/streamlit_app.py`: Updated placeholder GitHub URL to `TODO-YOUR-USERNAME` pattern
- `Dockerfile`: Updated placeholder maintainer label to `TODO` pattern
