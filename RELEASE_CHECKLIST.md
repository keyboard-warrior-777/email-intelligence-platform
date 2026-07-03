# Release Checklist — Email Intelligence Platform

Use this checklist before every public release.

---

## Pre-Release Verification

### Code Quality
- [ ] All tests pass: `python -m pytest`
- [ ] No linting errors: `ruff check src/ tests/ scripts/ app/`
- [ ] No formatting violations: `black --check src/ tests/ scripts/ app/`
- [ ] No TODO or placeholder strings in committed files

### Packaging
- [ ] `pyproject.toml` `version` field updated to release version
- [ ] `pip install -e ".[dev]"` succeeds on a clean environment
- [ ] `pip show email-intelligence-platform` shows correct version and metadata
- [ ] All `src/` imports resolve correctly after editable install

### Documentation
- [ ] `README.md` version badge matches release version
- [ ] `CHANGELOG.md` has an entry for this release
- [ ] All documented commands verified to work (see Task 4 verification)
- [ ] No broken internal links in docs/

### Repository Files
- [ ] `README.md` present
- [ ] `LICENSE` present with correct author name
- [ ] `CHANGELOG.md` present
- [ ] `ROADMAP.md` present
- [ ] `CONTRIBUTING.md` present
- [ ] `CODE_OF_CONDUCT.md` present
- [ ] `SECURITY.md` present
- [ ] `docs/ARCHITECTURE.md` present
- [ ] `docs/DEVELOPMENT.md` present
- [ ] `docs/USER_GUIDE.md` present
- [ ] `docs/DEPLOYMENT.md` present
- [ ] `docs/API_REFERENCE.md` present
- [ ] `docs/TROUBLESHOOTING.md` present
- [ ] `docs/INTERVIEW_GUIDE.md` present
- [ ] `docs/CAREER_MATERIALS.md` present

### GitHub-Specific
- [ ] Repository description set
- [ ] Topics/tags added (see docs/CAREER_MATERIALS.md)
- [ ] `README.md` CI badge URL matches actual repository
- [ ] `README.md` clone URL matches actual repository
- [ ] Screenshots added to `assets/screenshots/`
- [ ] `.gitignore` correctly excludes `data/raw/`, `models/saved/`, `reports/*.json`

### Training & Artifacts
- [ ] `python scripts/train.py` completes without errors
- [ ] `models/saved/best_model.joblib` generated
- [ ] `python scripts/evaluate.py` completes without errors
- [ ] `reports/model_metadata.json` generated
- [ ] `reports/metrics_summary.json` generated
- [ ] `reports/roc_curve_data.json` generated
- [ ] `reports/confusion_matrix_data.json` generated
- [ ] `reports/lime_examples.json` generated

### Dashboard
- [ ] `streamlit run app/streamlit_app.py` launches without error
- [ ] Home page loads and shows model metadata
- [ ] Email Analyzer classifies a test email correctly
- [ ] Batch Analysis processes an uploaded CSV
- [ ] Analytics page displays interactive Plotly charts
- [ ] Explainability page shows LIME word chart
- [ ] About page renders correctly

### Docker
- [ ] `docker build -t email-intelligence-platform .` succeeds
- [ ] `docker run -p 8501:8501 ...` starts without error
- [ ] Dashboard accessible at http://localhost:8501

### CI
- [ ] CI badge in README is green
- [ ] GitHub Actions workflow passes on `main` branch

---

## Release Steps

1. Update `version` in `pyproject.toml`
2. Update `CHANGELOG.md` with release date
3. Commit: `git commit -m "chore: prepare v1.0.0 release"`
4. Tag: `git tag v1.0.0`
5. Push: `git push origin main --tags`
6. Create GitHub Release from the tag with the CHANGELOG entry as release notes

---

## Post-Release
- [ ] GitHub Release created with release notes from CHANGELOG
- [ ] Repository made public (if not already)
- [ ] LinkedIn post / portfolio updated
