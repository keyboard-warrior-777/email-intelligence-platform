# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.0.x   | ✅ Yes    |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub Issues.**

If you discover a security vulnerability, report it privately via:

**GitHub Security Advisories**: [Report a vulnerability](https://github.com/keyboard-warrior-777/email-intelligence-platform/security/advisories/new)

Or email: **keyboard-warrior-777@users.noreply.github.com**

Please include:
- A clear description of the vulnerability
- Steps to reproduce
- Potential impact
- Any suggested fix if known

You will receive an acknowledgement within 48 hours.

---

## Security Scope

### In scope
- Vulnerabilities in the application code (`src/`, `app/`, `scripts/`)
- Dependency vulnerabilities with exploitable attack vectors
- Docker image security issues

### Out of scope
- Vulnerabilities in third-party ML frameworks (sklearn, LIME, Streamlit) — report those upstream
- Issues requiring physical access to the deployment machine
- Social engineering attacks

---

## Security Design Notes

This application is designed as a **portfolio demonstration tool**:

- No user data is persisted. All email text submitted through the dashboard is processed in memory and immediately discarded.
- No database is required or used.
- No authentication or user accounts are implemented.
- No external API calls are made during prediction.
- NLTK resources are downloaded at container build time, not at runtime.
- The trained model file (`models/saved/best_model.joblib`) is a serialized sklearn Pipeline. **Do not load untrusted `.joblib` files** — joblib uses pickle internally, which can execute arbitrary code if the file is tampered with.

### Production Deployment Warning

This application does not include authentication. If deploying to a public endpoint, add authentication (e.g., Streamlit Secrets + a login gate) before exposing it to untrusted users.

---

## Dependency Updates

Dependencies are pinned to minimum compatible versions in `requirements.txt` and `pyproject.toml`. If a dependency receives a security patch:

1. Update the minimum version in both files
2. Run `pip install -r requirements.txt`
3. Run `python -m pytest` to verify no regressions
4. Update `CHANGELOG.md`
5. Tag a new patch release
