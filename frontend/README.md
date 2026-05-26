# BetSki React Frontend

This is a plain React app built with `react-scripts`. It does not use Vite.

## Run Locally

Start FastAPI from the project root:

```bash
venv/bin/uvicorn src.api.main:app --reload
```

Start React:

```bash
cd frontend
npm install
npm start
```

Open:

```text
http://localhost:3000
```

## API URL

By default, the frontend calls:

```text
http://127.0.0.1:8000
```

To change it, create `frontend/.env.local`:

```bash
REACT_APP_BETSKI_API_URL=https://api.example.com
```

## Easy Edit Points

- Main app flow: `src/App.js`
- API calls and backend fallback: `src/api/betskiApi.js`
- Demo games: `src/data/demoData.js`
- Dark theme styles: `src/styles.css`
- Premium player tab: `src/components/PremiumPlayers.js`
- Past predictions tab: `src/components/PastPredictions.js`
- Game cards: `src/components/GameCard.js`

## Backend Endpoints Used

- `GET /upcoming`
- `POST /predict-future`
- `GET /past-predictions`

If the backend is unavailable, the Games tab uses clearly labeled demo data.
The Games tab filters out past dates, while Past Predictions shows completed
games with Hit/Miss results.
