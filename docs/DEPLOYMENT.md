# Deployment Guide — Email Intelligence Platform

## Local Development

See [DEVELOPMENT.md](DEVELOPMENT.md) for local setup.

---

## Docker

### Build the image

```bash
docker build -t email-intelligence-platform .
```

### Run the container

```bash
docker run -p 8501:8501 email-intelligence-platform
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Important: Model and data are not baked into the image

The Dockerfile does not include the trained model (`models/saved/best_model.joblib`) or the reports (`reports/*.json`) because these are generated from your specific dataset and are excluded from the repository via `.gitignore`.

To run the full dashboard, you have two options:

#### Option A: Mount a volume (recommended for development)

```bash
# After running train.py and evaluate.py locally:
docker run -p 8501:8501 \
  -v "$(pwd)/models:/app/models" \
  -v "$(pwd)/reports:/app/reports" \
  email-intelligence-platform
```

**Windows PowerShell:**
```powershell
docker run -p 8501:8501 `
  -v "${PWD}\models:/app/models" `
  -v "${PWD}\reports:/app/reports" `
  email-intelligence-platform
```

#### Option B: Copy artifacts into the container

```bash
# Build the image
docker build -t email-intelligence-platform .

# Create and start a container
docker create --name eip email-intelligence-platform

# Copy artifacts in
docker cp models/saved/best_model.joblib eip:/app/models/saved/
docker cp reports/ eip:/app/reports/

# Start
docker start eip
```

### Docker Compose (optional)

Create `docker-compose.yml` for persistent artifact management:

```yaml
version: "3.9"
services:
  app:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - ./models:/app/models
      - ./reports:/app/reports
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8501/_stcore/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 30s
```

```bash
docker-compose up -d
```

---

## Streamlit Community Cloud (Free Hosting)

[Streamlit Community Cloud](https://streamlit.io/cloud) allows free public deployment directly from a GitHub repository.

**Limitation**: Your model file and report JSONs cannot be committed to the repository (they're in `.gitignore`). You have two options:

### Option A: Commit a pre-trained model to a private branch

1. Create a `deployment` branch
2. Remove `models/saved/*` and `reports/*.json` from `.gitignore` on that branch only
3. Commit the artifacts
4. Deploy from the `deployment` branch on Streamlit Cloud

### Option B: Use Streamlit Secrets for a hosted model

Store the model on a cloud storage service (AWS S3, Google Cloud Storage) and load it at startup using credentials stored in Streamlit secrets.

---

## Heroku

```bash
# Install Heroku CLI
heroku create your-app-name

# Add a Procfile
echo "web: streamlit run app/streamlit_app.py --server.port \$PORT --server.address 0.0.0.0" > Procfile

# Deploy
git push heroku main
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `STREAMLIT_SERVER_PORT` | `8501` | Port for the Streamlit server |
| `STREAMLIT_SERVER_ADDRESS` | `0.0.0.0` | Bind address |
| `STREAMLIT_SERVER_HEADLESS` | `true` | Disable browser auto-open |
| `PYTHONDONTWRITEBYTECODE` | `1` | Prevent .pyc file creation |
| `PYTHONUNBUFFERED` | `1` | Ensure logs appear in real time |

---

## Production Checklist

Before deploying to a public environment:

- [ ] Run `python scripts/train.py` with your production dataset
- [ ] Run `python scripts/evaluate.py` to generate all report artifacts
- [ ] Verify `models/saved/best_model.joblib` exists
- [ ] Verify `reports/model_metadata.json` exists
- [ ] Update `LABEL maintainer` in `Dockerfile` with your name
- [ ] Update the GitHub URL in `app/streamlit_app.py` → `menu_items`
- [ ] Test the Docker build locally before pushing to a registry
- [ ] Test the health check endpoint: `curl http://localhost:8501/_stcore/health`

---

## Security Notes

- The application does not store any user-submitted email data
- All predictions run in memory and are discarded after the response
- No database is required
- No external API calls are made during prediction
- NLTK resources are downloaded at container build time, not at runtime
