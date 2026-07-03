# Contributing to Email Intelligence Platform

Thank you for your interest in contributing. This is a portfolio project by Sarthak Singh, and contributions of all kinds are welcome — bug reports, documentation improvements, and code changes.

---

## Getting Started

### 1. Fork and clone

```bash
git clone https://github.com/keyboard-warrior-777/email-intelligence-platform.git
cd email-intelligence-platform
```

### 2. Set up your environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

### 3. Verify the setup

```bash
python -m pytest
```

All 224 tests must pass before you begin making changes.

---

## How to Contribute

### Reporting Bugs

Open a [GitHub Issue](https://github.com/keyboard-warrior-777/email-intelligence-platform/issues) and include:

- Python version (`python --version`)
- Operating system
- Steps to reproduce
- Expected vs actual behaviour
- Relevant error output or tracebacks

### Suggesting Features

Open a GitHub Issue labelled `enhancement`. Please check the [ROADMAP.md](ROADMAP.md) first — the feature may already be planned.

### Submitting Code Changes

1. Create a feature branch:
   ```bash
   git checkout -b fix/your-fix-name
   # or
   git checkout -b feature/your-feature-name
   ```

2. Make your changes, following the code standards in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

3. Run the full quality suite:
   ```bash
   python -m pytest
   ruff check src/ tests/ scripts/ app/
   black --check src/ tests/ scripts/ app/
   ```

4. All checks must pass.

5. Open a Pull Request against `main` with a clear description of:
   - What the change does
   - Why it's needed
   - How it was tested

---

## Code Standards

The full guide is in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). Key points:

- **Type hints** are required on all public functions
- **Google-style docstrings** on all public classes and methods
- **Structured logging** — no `print()` in library code (`src/`)
- **Pathlib** for all file paths
- **No ML logic in `app/`** — the Streamlit layer is presentation-only

---

## Architecture Constraints

The ML implementation is stable. Please do not open PRs that:

- Redesign the feature pipeline or FeatureUnion
- Replace LIME with a different explainability framework
- Replace the sklearn Pipeline with a non-sklearn approach
- Modify the Streamlit page structure

Changes in these areas require a prior discussion via GitHub Issues.

---

## Commit Style

Use conventional commits:

```
fix: correct matplotlib backend initialization order
feat: add email header feature extraction
docs: update DEPLOYMENT.md with Streamlit Cloud instructions
test: add test for batch prediction edge case
chore: remove unused NLTK resource download
```

---

## Questions

Open a [GitHub Discussion](https://github.com/keyboard-warrior-777/email-intelligence-platform/discussions) or a GitHub Issue labelled `question`.
