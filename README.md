# BetSki

BetSki is an end-to-end NBA prediction platform that transforms game data into win probabilities, betting-risk scores, and plain-English prediction explanations. It combines a machine learning pipeline, FastAPI backend, React dashboard, and cloud deployment architecture into a deployed full-stack analytics product.

> Live Demo: https://bet-ski.com

> Public portfolio version: secrets, production data, trained artifacts, and private infrastructure values have been removed.

## Highlights

- Predicts NBA matchup win probabilities
- Scores betting risk on each prediction
- Explains model output in readable language
- Displays upcoming games, past predictions, and model performance in React
- Uses FastAPI for prediction and evaluation endpoints
- Keeps local and cloud artifact access behind a shared storage service
- Includes tests for API behavior, prediction storage, odds handling, evaluation, and feature workflows

## Tech Stack

- **Frontend:** React, React Router, responsive dashboard UI, CSS
- **Backend:** FastAPI, Pydantic, Uvicorn
- **ML/Data:** Python, pandas, scikit-learn, joblib, nba_api
- **Evaluation:** backtesting scripts, model metrics, probability calibration checks
- **Cloud:** AWS EC2 deployment, S3-compatible artifact storage

## Demo

The React app includes a landing page, dashboard, prediction cards, risk badges, explanation panels, past prediction results, and auth-ready sign-in/sign-up views.

If the backend is unavailable, the frontend uses clearly labeled demo data so the product experience still works locally.

```bash
# Backend
uvicorn src.api.main:app --reload

# Frontend
cd frontend
npm install
npm start
```

Open:

```text
http://localhost:3000
```

The local frontend example points to:

```text
REACT_APP_BETSKI_API_URL=http://127.0.0.1:8000
```

## Architecture

```text
NBA data sources
  -> ingestion + cleaning
  -> feature engineering
  -> model training / calibration
  -> prediction generation
  -> FastAPI service layer
  -> React dashboard
```

Cloud-ready flow:

```text
React frontend
  -> FastAPI backend
  -> prediction and evaluation services
  -> local files or S3-compatible artifact storage
```

## Quick Setup

```bash
pip install -r requirements.txt
cp .env.example .env
cp frontend/.env.example frontend/.env
```

Run a production frontend build:

```bash
cd frontend
npm run build
```

Run evaluation scripts:

```bash
python scripts/evaluate_model.py
python scripts/backtest_model.py
```

## Project Structure

```text
BetSki_Public/
├── frontend/             # React dashboard and auth-ready UI
├── src/
│   ├── api/              # FastAPI routes
│   ├── data/             # Data ingestion and cleaning
│   ├── features/         # Feature engineering
│   ├── models/           # Training, tuning, prediction
│   ├── odds/             # Odds normalization and market comparison
│   ├── predictions/      # Prediction generation and storage
│   ├── risk/             # Risk scoring
│   └── services/         # Storage and prediction services
├── scripts/              # Evaluation, backtesting, refresh helpers
├── tests/                # Unit and integration tests
├── deploy/               # Optional deployment notes
├── data/                 # Public-safe placeholders only
└── artifacts/            # Public-safe placeholders only
```

## Engineering Accomplishments

- Built a full ML workflow from data ingestion to prediction serving
- Designed a FastAPI backend with clean prediction, evaluation, and service boundaries
- Created a React dashboard that remains viewable through demo fallback data
- Added risk scoring and explanation layers on top of model probabilities
- Abstracted artifact storage so local and cloud-backed deployments share one interface
- Prepared a recruiter-safe public repo by removing credentials, private data, generated outputs, and model binaries

## Public-Safe Cleanup

This repo intentionally excludes `.env` files, API keys, admin keys, AWS credentials, private bucket names, trained model binaries, production datasets, generated predictions, odds snapshots, logs, caches, and build output.

Use `.env.example` and `frontend/.env.example` as safe local templates.

## Future Work

- Add hosted screenshots and a short walkthrough video
- Expand player-level prediction support
- Add injury and lineup context
- Improve calibration with more seasons of data
- Include a small public sample dataset for richer local demos
