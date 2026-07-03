# Career Materials — Email Intelligence Platform

---

## GitHub Repository Description

> AI-powered email spam classifier with 5-model comparison, FeatureUnion pipeline (TF-IDF + structural features), LIME explainability, and an interactive Streamlit SaaS dashboard. Built with production engineering practices: Docker, GitHub Actions CI, 224 pytest tests.

---

## GitHub Topics

```
machine-learning  nlp  spam-detection  scikit-learn  streamlit
text-classification  tfidf  feature-engineering  lime-explainability
plotly  docker  python  natural-language-processing  portfolio
email-classification  naive-bayes  logistic-regression  svm
cross-validation  featureunion
```

---

## Resume Bullet Points

Choose 3-4 of these based on the role you're applying for:

**ML Engineering focus:**
- Built a production-quality email spam classifier using scikit-learn Pipelines with FeatureUnion combining TF-IDF (10K features, bigrams) and 10 hand-crafted structural features, achieving >98% F1-weighted on held-out test data
- Implemented LIME (Local Interpretable Model-agnostic Explanations) correctly through the full sklearn Pipeline, ensuring word perturbations update both TF-IDF and custom structural features simultaneously
- Applied CalibratedClassifierCV (Platt scaling) to convert LinearSVC decision scores into calibrated probabilities, required for the LIME explainer and UI confidence metrics
- Selected the best model from 5 classifiers (Naive Bayes, Logistic Regression, Linear SVM, Random Forest, SGD) using stratified 5-fold cross-validation scored on F1-weighted

**Software Engineering focus:**
- Architected a clean MVC separation between the ML library (src/), CLI scripts (scripts/), and Streamlit dashboard (app/), with a zero-computation presentation layer that reads pre-generated JSON artifacts
- Built 224 pytest unit tests across 10 modules with session-scoped fixtures for expensive objects (trained Pipeline), keeping full test suite execution under 60 seconds
- Containerized the application with Docker (python:3.12-slim) using layer-cached requirements and NLTK pre-download for reproducible deployments
- Configured GitHub Actions CI pipeline with Ruff linting, Black formatting enforcement, and pytest gate on all pull requests

**Data Science focus:**
- Compared 5 classifiers on email spam detection using stratified K-fold cross-validation, with F1-weighted as the primary metric to account for class imbalance (~85% ham, ~15% spam)
- Engineered 10 structural email features (CAPS ratio, URL count, exclamation density, symbol ratio) extracted from raw text before normalization, combined with TF-IDF via sklearn FeatureUnion
- Generated interactive analytics dashboard with Plotly ROC curves, Precision-Recall curves, confusion matrix, and feature importance visualizations across all 5 models
- Pre-computed LIME explanations and model evaluation artifacts to JSON, enabling a Streamlit dashboard that loads in <1 second with zero ML computation at startup

---

## LinkedIn Project Description

**Email Intelligence Platform | AI-Powered Spam Classifier**

Built a production-quality NLP project that goes beyond tutorials — architected as a professional ML system rather than a Jupyter notebook.

**Technical highlights:**
🔬 FeatureUnion pipeline combining TF-IDF (10K features, unigrams + bigrams) with 10 hand-crafted structural features (URL count, CAPS ratio, symbol density)
🤖 5 classifiers compared: Naive Bayes, Logistic Regression, Linear SVM, Random Forest, SGD — selected via stratified 5-fold cross-validation
📊 LIME explainability showing which words drove each individual prediction
⚡ Streamlit SaaS-style dashboard with interactive Plotly visualizations — loads instantly via pre-computed JSON artifacts
🧪 224 pytest unit tests across 10 modules with session-scoped fixtures
🐳 Docker containerization + GitHub Actions CI (Ruff, Black, pytest)

**Tech stack:** Python · scikit-learn · NLTK · LIME · Streamlit · Plotly · Docker · GitHub Actions · pytest

GitHub: https://github.com/keyboard-warrior-777/email-intelligence-platform

---

## Portfolio Description (Short)

**Email Intelligence Platform**

An AI-powered email spam classifier demonstrating production-quality Machine Learning and Software Engineering practices. Features a multi-model comparison pipeline (5 classifiers), FeatureUnion combining TF-IDF with structural features, LIME word-level explainability, and an interactive Streamlit dashboard. Built with Docker, CI/CD, and 224 automated tests.

*Python · scikit-learn · NLTK · LIME · Streamlit · Plotly · Docker*

---

## Portfolio Description (Long)

**Email Intelligence Platform** is a Natural Language Processing project that classifies emails as spam or ham using a professional ML pipeline. Unlike typical tutorial implementations, this project is engineered as a complete software system:

**ML Architecture**: A `FeatureUnion` of TF-IDF vectorization (10,000 features, unigrams + bigrams, sublinear TF normalization) and 10 hand-crafted structural features (URL density, CAPS ratio, exclamation count, symbol density) feeds into 5 different classifiers. The best model is selected via stratified 5-fold cross-validation scored on F1-weighted — the correct metric for imbalanced datasets.

**Key Engineering Decisions**:
- `LinearSVC` wrapped in `CalibratedClassifierCV` (Platt scaling) for valid probability output
- Custom features extracted from **raw text** before preprocessing destroys structural signals
- LIME integrated through the full sklearn Pipeline for correct feature perturbation behavior
- All ML computation runs offline; the Streamlit dashboard reads pre-generated JSON for instant load times

**Software Quality**: 224 pytest unit tests, session-scoped fixtures for performance, Docker containerization, GitHub Actions CI with formatting and linting gates.

---

## 30-Second Elevator Pitch

> "I built a production-quality spam email classifier in Python. Instead of a Jupyter notebook, I architected it as a proper ML system — sklearn Pipelines prevent data leakage, FeatureUnion combines TF-IDF with structural email signals, and Platt scaling calibrates the SVM's probabilities. LIME explains individual predictions by routing perturbations through the full pipeline. The Streamlit dashboard loads instantly because all heavy computation runs offline. The whole thing ships with Docker, CI, and 224 tests."

---

## Common Follow-Up Questions

**"What would you improve?"**
> "I'd add email header parsing — sender domain reputation, Reply-To mismatch, and SPF/DKIM validation are strong signals the current model can't see. I'd also experiment with sentence embeddings to replace TF-IDF for better semantic understanding."

**"Why not use a deep learning model?"**
> "For this dataset size (~5,000 emails), linear models trained on TF-IDF features outperform neural networks. Text in high-dimensional TF-IDF space is nearly linearly separable, and SVMs are specifically designed to find optimal decision boundaries in this setting. Neural networks need significantly more data to generalize better."

**"How would you scale this to production?"**
> "The prediction path is already fast — ~10ms per email with the sklearn Pipeline. For higher volume, I'd replace Streamlit with a FastAPI service, containerize with Docker, and deploy behind a load balancer. The `SGDClassifier` included in the model registry supports online learning via `partial_fit()`, enabling continuous model updates without full retraining."

