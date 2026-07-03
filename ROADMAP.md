# Roadmap — Email Intelligence Platform

This roadmap lists planned improvements in priority order. Contributions are welcome — see [DEVELOPMENT.md](docs/DEVELOPMENT.md) for contribution guidelines.

---

## Version 1.1 — Near Term

### Email Header Features
- Parse sender domain, Reply-To mismatch, X-Mailer headers
- Add SPF/DKIM status as binary features
- Expected improvement: significant reduction in false negatives on sophisticated phishing

### Confidence Threshold Tuning
- Add a threshold slider to the Email Analyzer page
- Allow users to trade off precision vs. recall for their use case
- Export threshold-specific metrics (PR curve point selection)

### Batch Analysis Improvements
- Support `.txt` zip archive upload (classify an entire email folder)
- Add per-batch summary statistics (spam rate, average confidence, risk distribution)
- Export results as Excel with conditional formatting

---

## Version 1.2 — Medium Term

### Sentence Embedding Features
- Replace or augment TF-IDF with FastText or DistilBERT sentence embeddings
- Expected improvement: better handling of paraphrased spam that avoids keyword lists
- Challenge: increases model size and inference time significantly

### Multi-class Classification
- Extend labels from binary (spam/ham) to multi-class: phishing, promotional, newsletter, transactional, personal
- Requires a new dataset with multi-class annotations
- Requires changes to the evaluation pipeline (macro-averaged metrics)

### Active Learning Loop
- Allow users to mark predictions as correct/incorrect via the dashboard
- Feed corrections back into `SGDClassifier.partial_fit()` for online model updates
- Store feedback in a local SQLite database

---

## Version 2.0 — Long Term

### FastAPI Backend
- Replace Streamlit with a React frontend + FastAPI REST API
- Expose `POST /predict` and `POST /batch` endpoints
- Enable integration into email clients and other applications

### Multilingual Support
- Extend preprocessing to handle non-English emails
- Add language detection and language-specific stopword lists
- Requires multilingual training data

### A/B Testing Framework
- Deploy two model versions simultaneously
- Route traffic between them and compare real-world performance
- Automate model promotion when challenger beats champion

### Monitoring and Drift Detection
- Log prediction distributions over time
- Alert when spam probability distribution shifts (concept drift)
- Implement periodic retraining triggers

---

## Accepted Limitations (Not Planned)

These are known limitations that are out of scope for this project:

- **Email attachment parsing**: Classifying spam based on PDF/Word attachment content is a separate problem domain
- **Image-based spam**: Emails where the spam content is entirely within an image require OCR, which is beyond the scope of this text-based classifier
- **Real-time email integration**: Plugging into Gmail/Outlook APIs is a deployment concern, not an ML concern, and is left to the deploying organization
