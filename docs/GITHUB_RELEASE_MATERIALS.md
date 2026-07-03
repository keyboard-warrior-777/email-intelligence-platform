# GitHub Release Materials — Email Intelligence Platform v1.0.0

---

## GitHub Repository Description

> AI-powered email spam classifier — FeatureUnion pipeline (TF-IDF + structural features), 5-model comparison, LIME explainability, interactive Plotly dashboard. Built with production ML engineering practices: sklearn Pipelines, Docker, CI, 224 pytest tests.

*(140 characters — fits GitHub's description field)*

---

## GitHub Topics

Copy and paste into the repository Topics field on GitHub:

```
machine-learning  nlp  spam-detection  scikit-learn  streamlit
text-classification  tfidf  feature-engineering  lime-explainability
plotly  docker  python  natural-language-processing  portfolio
email-classification  naive-bayes  logistic-regression  svm
cross-validation  feature-union  python3  pytest
```

---

## Repository Tags

For the v1.0.0 GitHub Release:
- Tag: `v1.0.0`
- Release title: `v1.0.0 — Initial Release`

---

## Release Notes (v1.0.0)

```markdown
## Email Intelligence Platform v1.0.0 — Initial Release

### What is this?

A production-quality email spam classifier built to professional software engineering
standards. Five classifiers compared, LIME explainability, interactive Streamlit
dashboard, Docker deployment, and 224 automated tests.

### Highlights

- **FeatureUnion Pipeline**: TF-IDF (10K features, bigrams) + 10 hand-crafted
  structural features combined as sparse matrices
- **5 Classifiers**: Naive Bayes, Logistic Regression, Calibrated LinearSVM,
  Random Forest, SGD — selected via stratified 5-fold CV
- **LIME Explainability**: Word-level explanations flowing through the full
  sklearn Pipeline (perturbations update both TF-IDF and structural features)
- **Interactive Dashboard**: 6-page Streamlit app with Plotly ROC curves,
  PR curves, confusion matrix, feature importance, n-gram analysis
- **Offline Architecture**: All ML runs during evaluate.py; the dashboard
  reads pre-computed JSON — startup is instant
- **224 Tests**: 10 test modules, session-scoped fixtures for fast execution

### Installation

```bash
git clone https://github.com/keyboard-warrior-777/email-intelligence-platform.git
cd email-intelligence-platform
pip install -r requirements.txt
python scripts/train.py
python scripts/evaluate.py
streamlit run app/streamlit_app.py
```

### Requirements

- Python 3.12+
- Dataset: [Kaggle Email Spam](https://www.kaggle.com/datasets/balaka18/email-spam-classification)

### Full documentation

See the [docs/](docs/) directory for architecture, API reference, deployment,
and career materials.
```

---

## Badges for README

Already included in README.md. For reference:

```markdown
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![CI](https://img.shields.io/github/actions/workflow/status/keyboard-warrior-777/email-intelligence-platform/ci.yml?style=for-the-badge&label=CI)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-224%20passing-success?style=for-the-badge)
```

---

## Screenshot Placeholders

Add screenshots at these paths for the README:

| Path | Content |
|------|---------|
| `assets/screenshots/home_dashboard.png` | Home page — KPI cards, model metadata |
| `assets/screenshots/email_analyzer.png` | Email Analyzer — spam result + confidence gauge |
| `assets/screenshots/analytics_roc.png` | Analytics — ROC curves for all 5 models |
| `assets/screenshots/explainability.png` | Explainability — LIME word importance chart |
| `assets/screenshots/batch_analysis.png` | Batch Analysis — CSV results table |

After adding screenshots, add this section to README.md after the Features section:

```markdown
## Screenshots

| Home Dashboard | Email Analyzer |
|:-:|:-:|
| ![Home](assets/screenshots/home_dashboard.png) | ![Analyzer](assets/screenshots/email_analyzer.png) |

| Analytics — ROC Curves | LIME Explainability |
|:-:|:-:|
| ![ROC](assets/screenshots/analytics_roc.png) | ![LIME](assets/screenshots/explainability.png) |
```

---

## Demo GIF Placeholder

Record a 30-60 second screen recording showing:
1. Paste a spam email → click Analyze → see the result and gauge
2. Switch to Explainability → see LIME word highlights
3. Switch to Analytics → show ROC curves

Save as `assets/demo.gif` and add to README.md:

```markdown
![Demo](assets/demo.gif)
```

Tools for recording on Windows: ShareX (free), ScreenToGif (free).

---

## Resume Bullet Points

*(Pick 3-4 based on the role)*

**ML Engineering:**
- Built production-quality email spam classifier with sklearn FeatureUnion combining TF-IDF (10K features, bigrams) and 10 hand-crafted structural features (URL count, CAPS ratio, symbol density), achieving >98% F1-weighted on held-out test data
- Integrated LIME explainability through the full sklearn Pipeline, ensuring word perturbations dynamically update both TF-IDF and custom structural features
- Applied CalibratedClassifierCV (Platt scaling) to convert LinearSVC decision scores to calibrated probabilities, required for LIME and UI confidence metrics
- Selected best classifier from 5 candidates (Naive Bayes, LR, SVM, RF, SGD) via stratified 5-fold CV scored on F1-weighted to account for class imbalance

**Software Engineering:**
- Architected clean MVC separation between ML library (src/), CLI scripts, and Streamlit dashboard, with presentation layer reading pre-computed JSON — zero ML at startup
- Built 224 pytest unit tests across 10 modules with session-scoped fixtures keeping full suite under 60 seconds
- Containerized with Docker (python:3.12-slim), layer-cached requirements, and pre-downloaded NLTK resources
- Configured GitHub Actions CI with Ruff linting, Black formatting, and pytest gate

---

## LinkedIn Project Description

**Email Intelligence Platform | AI Spam Classifier**
*Python · scikit-learn · NLTK · LIME · Streamlit · Plotly · Docker*

Built a production-quality NLP email spam classifier demonstrating professional ML engineering practices:

🔬 FeatureUnion pipeline: TF-IDF (10K features, bigrams) + 10 structural features (URL count, CAPS ratio, exclamation density) — combined as scipy.sparse matrices
🤖 5 classifiers compared via stratified 5-fold CV: Naive Bayes, Logistic Regression, Calibrated LinearSVM, Random Forest, SGD
📊 LIME explainability integrated through the full Pipeline — perturbations update both TF-IDF and custom features correctly
⚡ Streamlit SaaS-style dashboard reads pre-computed JSON — instant startup, zero ML at request time
🧪 224 pytest tests | Docker | GitHub Actions CI

→ https://github.com/keyboard-warrior-777/email-intelligence-platform

---

## Portfolio Description

**Email Intelligence Platform**

An AI-powered spam email classifier demonstrating production Machine Learning and Software Engineering practices. Unlike typical notebook implementations, this project is fully engineered: sklearn Pipelines prevent data leakage, FeatureUnion combines semantic and structural features, Platt scaling calibrates SVM probabilities, and LIME correctly explains predictions through the full pipeline. A 6-page Streamlit dashboard loads instantly from pre-computed artifacts. Ships with Docker, GitHub Actions CI, and 224 automated tests.

*Python · scikit-learn · LIME · Streamlit · Plotly · Docker · pytest*

---

## 30-Second Explanation

> "I built a production-quality email spam classifier in Python. Instead of a Jupyter notebook, I built a proper ML system — sklearn Pipelines prevent data leakage, FeatureUnion combines TF-IDF with structural signals like CAPS ratio and URL count, and Platt scaling gives the SVM calibrated probabilities. LIME explains individual predictions by flowing through the full pipeline. The Streamlit dashboard loads instantly because all heavy computation runs offline. 224 tests, Docker, and CI complete the package."

---

## 2-Minute Explanation

> "The project classifies emails as spam or ham using a multi-stage NLP pipeline. I compared five classifiers — Naive Bayes as baseline, Logistic Regression, Linear SVM, Random Forest, and SGD — using 5-fold stratified cross-validation scored on F1-weighted to handle class imbalance.

> The feature pipeline uses sklearn's FeatureUnion. One branch preprocesses text through 10 stages — HTML stripping, Unicode normalization, URL tokenization, NLTK tokenization, stopword removal, and lemmatization — then vectorizes with TF-IDF using bigrams and 10,000 features with log normalization. The other branch extracts 10 structural signals from the original raw text — URL count, CAPS ratio, exclamation density — before normalization destroys them. Both outputs are sparse matrices concatenated via scipy.sparse.hstack.

> The SVM gets special treatment: LinearSVC doesn't produce probabilities. I wrap it with CalibratedClassifierCV using Platt scaling to convert decision scores to calibrated probabilities — required for both LIME and the UI confidence gauge.

> The Streamlit dashboard is a pure presentation layer. All curves, metrics, and LIME examples are pre-computed by the evaluation script and stored as JSON. The dashboard reads those files at startup — zero ML computation at request time."

---

## 5-Minute Technical Explanation

**Opening (30s)**: Spam classification looks simple but requires careful engineering at every layer — data leakage in preprocessing, probability calibration for SVMs, LIME integration through custom feature pipelines, and keeping the dashboard responsive when LIME takes 3 seconds per explanation.

**NLP Pipeline (60s)**: Walk through all 10 preprocessing stages — HTML for newsletters, Unicode normalization for international spam, URL token replacement to preserve the semantic signal that a link existed without including the actual URL in vocabulary. Explain why custom features are extracted from raw text before the preprocessor runs.

**FeatureUnion (60s)**: Explain why FeatureUnion over ColumnTransformer. Describe the sparse matrix constraint — why EmailFeatureExtractor returns csr_matrix, how scipy.sparse.hstack avoids the MemoryError that would occur with dense materialization at 10,000+ training samples.

**Model Selection (45s)**: 5 classifiers, stratified K-fold, F1-weighted as the correct metric for imbalanced data. Why SVM wins on text: high-dimensional TF-IDF space is nearly linearly separable, and SVMs maximize the margin.

**Calibration (30s)**: LinearSVC decision function vs. calibrated probability. Why Platt scaling, why it's required for LIME.

**LIME (45s)**: 3,000 perturbations, each routed through the full sklearn Pipeline — which means removing a word from the text also changes url_count, caps_ratio, and all other structural features dynamically. The wrong integration would feed LIME preprocessed text and bypass this.

**Architecture (30s)**: Offline computation in evaluate.py, instant UI via JSON pre-loading, st.cache_resource for the model singleton.

**Testing + Deployment (30s)**: Session-scoped trained pipeline fixture, 224 tests under 60 seconds, Docker, GitHub Actions CI.
