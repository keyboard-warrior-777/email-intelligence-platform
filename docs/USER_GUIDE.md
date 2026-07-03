# User Guide — Email Intelligence Platform

## Overview

The Email Intelligence Platform provides three ways to classify emails:

| Method | When to Use |
|--------|-------------|
| Streamlit Dashboard | Visual analysis, interactive exploration |
| CLI (`scripts/predict.py`) | Scripting, automation, quick tests |
| Python API (`src/predictor.py`) | Integration into other applications |

---

## Setup

See the [Quick Start in README.md](../README.md#quick-start) for installation and dataset setup.

After installation and training, the full workflow is:

```bash
python scripts/train.py        # Step 1: Train models (~2-3 min)
python scripts/evaluate.py     # Step 2: Generate dashboard artifacts (~3-5 min)
streamlit run app/streamlit_app.py  # Step 3: Launch dashboard
```

---

## Dashboard Pages

### 🏠 Home
The home page shows:
- **System Status**: Whether the trained model is loaded and all artifacts are available
- **KPI Cards**: Best model name, accuracy, F1 score, ROC-AUC
- **Model Metadata**: Training date, Python version, sklearn version, vocabulary size, prediction latency
- **Cross-Validation Summary**: Table of all 5 models ranked by CV F1

**Prerequisites**: Run `scripts/evaluate.py` first to generate `reports/model_metadata.json`.

---

### 📧 Email Analyzer
Classify a single email with full analysis.

1. Paste or type an email into the text area
2. Click **Analyze Email**
3. View:
   - **Prediction**: SPAM or HAM badge
   - **Confidence**: Model confidence percentage
   - **Spam Score Gauge**: Visual risk meter (0-100)
   - **Risk Level**: Low / Medium / High with color coding
   - **Email Statistics**: Word count, URL count, CAPS percentage, reading time
   - **Reasons**: Human-readable signals explaining the prediction
   - **Recommendations**: Actionable next steps

You can also load one of the built-in sample emails using the sidebar buttons.

**How confidence works**: For a spam prediction, confidence is the raw spam probability. For a ham prediction, it's the ham probability. Both are calibrated — they represent genuine probability estimates, not raw distance scores.

---

### 📂 Batch Analysis
Classify multiple emails at once from a CSV file.

**Required CSV format**:
```
text
"Congratulations! You've won a FREE iPhone!"
"Hi Sarah, please review the attached report."
"URGENT: Your account has been compromised!"
```

- The column must be named `text` (case-insensitive)
- Each row is one email
- No label column required

1. Upload your CSV using the file uploader
2. Click **Classify All**
3. View the results table with prediction, confidence, and spam score per email
4. Download the results as a CSV

---

### 📊 Analytics
Interactive evaluation dashboard with Plotly charts:

- **ROC Curves**: All 5 models on the same plot. Area under the curve (AUC) measures discrimination ability at all thresholds.
- **Precision-Recall Curves**: More informative than ROC for class-imbalanced data. Shows the precision/recall trade-off for each model.
- **Confusion Matrix**: Normalized heatmap for the best model. Row-normalized so you see error rates regardless of class size.
- **Feature Importance**: Top-N TF-IDF and structural features by linear coefficient magnitude.
- **Model Comparison**: Side-by-side bar chart comparing accuracy, F1, and ROC-AUC for all 5 models.
- **N-gram Analysis**: Most frequent unigrams, bigrams, and trigrams in spam vs. ham emails.

**Prerequisites**: Run `scripts/evaluate.py` first to generate the JSON data files in `reports/`.

---

### 🔍 Explainability
LIME (Local Interpretable Model-agnostic Explanations) shows exactly which words pushed the prediction toward spam or ham.

**How LIME works**:
1. Takes the email you want to explain
2. Generates ~3,000 variants by randomly masking (removing) words
3. Asks the model to classify each variant
4. Fits a linear model on these results, weighted by similarity to the original
5. The linear model's coefficients reveal which words had the most influence

**Using the Explainability page**:
1. Paste the email text you want to explain
2. Ensure **"Generate LIME explanation"** is checked
3. Click **Analyze Email** (this takes ~3 seconds)
4. View:
   - **Word Importance Chart**: Words coloured red (spam indicator) or blue (ham indicator)
   - **Top Spam Words**: Ranked list of words that most increased spam probability
   - **Top Ham Words**: Ranked list of words that most decreased spam probability
   - **Summary**: Human-readable explanation sentence

You can also select from pre-computed examples on the Explainability page directly.

---

### ℹ️ About
Architecture overview, technology stack, dataset information, and academic references.

---

## CLI Usage

### Classify from text

**Windows:**
```powershell
python scripts\predict.py --text "Congratulations! You've won a FREE iPhone!"
```

**macOS/Linux:**
```bash
python scripts/predict.py --text "Congratulations! You've won a FREE iPhone!"
```

### Classify from a file

```bash
python scripts/predict.py --file sample_emails/spam_1.txt
```

### JSON output (for scripting)

```bash
python scripts/predict.py --text "Your invoice is attached." --json
```

Output:
```json
{
  "label": "ham",
  "is_spam": false,
  "confidence": 0.9821,
  "spam_probability": 0.0179,
  "ham_probability": 0.9821,
  "spam_score": 2,
  "risk_level": "Low",
  ...
}
```

---

## Python API Usage

```python
from src.predictor import EmailPredictor

# Load the trained model
predictor = EmailPredictor().load()

# Classify a single email
result = predictor.predict("Congratulations! You've won a FREE iPhone!")
print(result.label)          # "spam"
print(result.confidence)     # 0.9943
print(result.spam_score)     # 99
print(result.risk_level)     # "High"
print(result.reasons)        # ["Promotional language ('free') detected", ...]

# Classify multiple emails at once (vectorized — faster than a loop)
texts = ["FREE money now!", "Meeting at 3pm tomorrow."]
results = predictor.predict_batch(texts)
for r in results:
    print(r.label, r.spam_score)
```

---

## Understanding the Results

### Spam Score
A score from 0 (definitely ham) to 100 (definitely spam). Computed directly from the calibrated spam probability:
- `spam_score = round(spam_probability * 100)`

### Risk Levels
| Level | Spam Probability | Color |
|-------|-----------------|-------|
| Low | < 30% | 🟢 Green |
| Medium | 30% – 60% | 🟡 Amber |
| High | > 60% | 🔴 Red |

Thresholds are configurable in `src/config.py` → `AppConfig`.

### Confidence
For a **spam** prediction: `confidence = spam_probability`
For a **ham** prediction: `confidence = ham_probability`

Confidence is always the probability for the predicted class — it tells you how certain the model is about its decision.

### Why predictions might be wrong

The model is trained on a specific dataset. Emails from domains, styles, or languages not well-represented in the training data may be misclassified. Common edge cases:
- Marketing emails from legitimate companies (may be flagged as spam)
- Very short emails with no strong signals (low confidence)
- Emails with unusual encoding or formatting

Use the LIME Explainability page to understand why a specific email was classified the way it was.

---

## Supported Dataset Formats

The `DatasetLoader` auto-detects column names:

| Format | Label Column | Text Column |
|--------|-------------|------------|
| Standard | `label` | `text` |
| UCI SMS | `v1` | `v2` |
| Kaggle | `category` | `message` |
| Generic | `class`, `type`, `spam` | `email`, `body`, `content` |

Detection is case-insensitive. Extra columns are automatically dropped.
