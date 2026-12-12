# AI-Powered Product Review Analysis

A full-stack B.Tech Artificial Intelligence and Data Science project for review sentiment, aspect-level feedback, and potentially suspicious review signals. The application stores reviews and analysis in SQLite and exposes them through a FastAPI REST API and a React/Vite dashboard.

> **Interpretation:** Outputs are model estimates, not ground-truth determinations. In particular, “Potentially suspicious” means the review has patterns worth checking; it does not prove that the review is fake. The included labeled samples are curated demonstration/training data and are not a representative benchmark.

## Features

- Analyze a single review or upload a CSV dataset.
- Overall positive, negative, and neutral classification with confidence probabilities.
- Aspect-level analysis for camera, battery, display, price, performance, product quality, delivery, and customer service.
- Suspicious-review signal estimation using text and review metadata (rating mismatch, duplicates, similarity, and reviewer activity).
- Dashboard, filters, product comparisons, CSV/PDF reports, and model evaluation metrics.
- SQLite persistence and a demonstration dataset that is clearly identified in the UI/API.
- Lightweight Scikit-learn inference by default; optional DistilBERT sentiment support.

## Architecture

```text
frontend/                     React + Vite + Recharts
  src/
    components/               Navigation, analysis output
    pages/                    Home, dashboard, upload, analysis, comparison, reports
    services/api.js           REST API client
    styles.css                Responsive dashboard styling
backend/
  app/
    main.py                   FastAPI app, CORS, startup
    routes/api.py             REST endpoints
    schemas/                  Pydantic request/response models
    database/                 SQLAlchemy SQLite setup
    models/                   Dataset, product, review, analysis, metrics entities
    services/                 Ingestion, analytics, comparison, reporting
    ml/                       Preprocessing and supervised ML pipelines
      datasets.py             Curated labeled development examples
      artifacts/              Serialized trained models and evaluated metrics
data/sample_reviews.csv       Demonstration reviews (includes duplicates/signals)
reports/                      Generated report output
```

### Machine-learning notes

- Sentiment baseline: TF-IDF n-grams, VADER features when its lexicon is available, and Logistic Regression. It uses a deduplicated stratified 60/20/20 train/validation/test split, selects regularization on validation macro-F1, and reports test metrics.
- Optional transformer: DistilBERT sentiment can be enabled with `ENABLE_TRANSFORMER=true`. It may download model files on first use; if unavailable or disabled, the trained Scikit-learn pipeline remains active.
- Aspect analysis: discourse-aware clause splitting, a supervised TF-IDF aspect classifier, semantic prototype similarity for multi-aspect extraction, and an independently trained clause sentiment classifier with an uncertainty-only lexical calibration.
- Review-risk model: Logistic Regression and Random Forest candidates combine TF-IDF with text/metadata features. The validation split selects the model and the held-out test split is used for reported metrics. Predictions remain probabilistic and explainable.
- The source datasets are small curated examples in `backend/app/ml/datasets.py`. Reported metrics apply only to their held-out splits and should not be presented as production/generalization performance.
- `POST /api/retrain` repeats training, validation selection, held-out evaluation, and artifact persistence. It does not claim externally benchmarked accuracy.

## Requirements

- Python 3.10+ (tested with Python 3.13 in the development environment)
- Node.js 20+ and npm
- Optional: a Hugging Face model cache or internet access to download DistilBERT

## Run locally (two VS Code terminals)

### Terminal 1 — backend

```powershell
cd "C:\Users\ADMIN\Downloads\PRODUCT REVIEW AI\backend"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API is available at `http://127.0.0.1:8000`; interactive API documentation is at `http://127.0.0.1:8000/docs`. On first startup, the bundled `data/sample_reviews.csv` is loaded into SQLite as demonstration data if the database is empty.

For optional DistilBERT sentiment, install the additional dependencies and opt in before starting the API:

```powershell
python -m pip install -r requirements-transformer.txt
$env:ENABLE_TRANSFORMER = "true"
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### Terminal 2 — frontend

```powershell
cd "C:\Users\ADMIN\Downloads\PRODUCT REVIEW AI\frontend"
npm.cmd install
npm.cmd run dev
```

Open the Vite URL printed in the terminal (normally `http://127.0.0.1:5173`). The dashboard uses `http://127.0.0.1:8000/api` by default. Set `VITE_API_URL` before starting Vite to use a different API base URL.

## Test and build

Backend integration tests (run from `backend/`):

```powershell
$env:ENABLE_TRANSFORMER = "false"
python -m pytest -q
```

Frontend production build (run from `frontend/`):

```powershell
npm.cmd run build
```

## CSV format

Required: `Review_Text` and either `Product_ID` or `Product_Name`. Optional recognized columns include `Category`, `Rating` (1–5), `Review_Date`, and `Reviewer_ID`. Column matching is case-insensitive and common variants such as `review`, `text`, `stars`, and `product` are accepted. Invalid/empty review text is skipped, missing optional values are handled, ratings are parsed and bounded, and normalized duplicate text is flagged.

The included [sample dataset](data/sample_reviews.csv) is demonstration data. You can upload it from the dashboard or use it as a template for your own CSV.

## REST endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/upload` | Validate, persist, and optionally analyze a CSV upload |
| POST | `/api/analyze` | Analyze a single review or selected stored reviews |
| POST | `/api/sentiment` | Overall sentiment and probabilities |
| POST | `/api/aspect-analysis` | Aspect extraction and per-aspect sentiment |
| POST | `/api/fake-review-detection` | Suspicious-review signal assessment |
| GET | `/api/dashboard` | KPIs, chart data, model status, and upload history |
| GET | `/api/reviews` | Search/filter stored reviews |
| GET | `/api/products` | Product review and rating summaries |
| POST | `/api/compare` | Compare two products |
| GET | `/api/report?format=csv\|pdf` | Download a generated report |
| GET | `/api/metrics` | Evaluated model metrics |
| POST | `/api/retrain` | Retrain/evaluate the bundled labeled models |
| GET | `/api/health` | API health and transformer status |
