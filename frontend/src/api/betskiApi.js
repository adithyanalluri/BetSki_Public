import { demoGames, demoPastPredictions } from "../data/demoData";

export const API_BASE_URL = (
  process.env.REACT_APP_API_BASE_URL ||
  process.env.REACT_APP_BETSKI_API_URL ||
  "https://api.example.com"
).replace(/\/$/, "");

const DASHBOARD_GAME_LIMIT = 8;
async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });

  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      if (payload.detail) {
        message = payload.detail;
      }
    } catch {
      message = message || "API request failed.";
    }
    throw new Error(message);
  }

  return response.json();
}

function normalizeRiskLevel(riskLevel, riskScore) {
  const normalized = String(riskLevel || "").toLowerCase();
  if (normalized === "moderate") {
    return "Medium";
  }
  if (normalized === "low" || normalized === "medium" || normalized === "high") {
    return normalized.charAt(0).toUpperCase() + normalized.slice(1);
  }
  if (riskScore <= 3) {
    return "Low";
  }
  if (riskScore <= 6) {
    return "Medium";
  }
  return "High";
}

function getWinnerProbability(prediction) {
  if (prediction.predicted_winner === prediction.home_team) {
    return prediction.home_win_probability;
  }
  return prediction.away_win_probability;
}

function dateOnly(dateValue) {
  return String(dateValue || "").slice(0, 10);
}

function todayDateString() {
  const today = new Date();
  const year = today.getFullYear();
  const month = String(today.getMonth() + 1).padStart(2, "0");
  const day = String(today.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function isFutureGame(game) {
  return dateOnly(game.game_date) >= todayDateString();
}

function formatGame(prediction, upcomingGame) {
  return {
    ...prediction,
    season: upcomingGame?.season,
    status: upcomingGame?.status,
    risk_label: normalizeRiskLevel(prediction.risk_level, prediction.risk_score),
    winner_probability: getWinnerProbability(prediction),
  };
}

function formatDemoGame(game) {
  return formatGame(game, game);
}

function formatPastPrediction(prediction) {
  const confidence = Number(prediction.pick_confidence);

  return {
    ...prediction,
    risk_label: normalizeRiskLevel(prediction.risk_level, prediction.risk_score),
    winner_probability: getWinnerProbability(prediction),
    pick_label: prediction.predicted_pick || prediction.predicted_winner,
    confidence_probability: Number.isFinite(confidence) ? confidence : null,
    confidence_label: prediction.pick_confidence_label || "",
  };
}

function errorMessage(error) {
  if (error instanceof Error) {
    return error.message;
  }
  return "Unable to connect to the BetSki API.";
}

function formatLastUpdated(value) {
  if (!value) {
    return "";
  }

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return value;
  }

  return date.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function statusFromPayload(payload) {
  return {
    lastUpdated: formatLastUpdated(payload.last_updated),
    rawLastUpdated: payload.last_updated || "",
    storageSource: payload.source || "",
    gamesCount: payload.games_count || payload.count || 0,
    hitCount: payload.hit_count,
    missCount: payload.miss_count,
    hitRate: payload.hit_rate,
  };
}

export async function loadDashboardGames() {
  try {
    const payload = await getLatestPredictionsWithOdds();
    const visibleGames = (payload.predictions || [])
      .filter(isFutureGame)
      .slice(0, DASHBOARD_GAME_LIMIT);

    return {
      apiBaseUrl: API_BASE_URL,
      source: "api",
      status: statusFromPayload(payload),
      games: visibleGames.map(formatDemoGame),
      error: "",
    };
  } catch (error) {
    return {
      apiBaseUrl: API_BASE_URL,
      source: "demo",
      status: {
        lastUpdated: "",
        rawLastUpdated: "",
        storageSource: "demo",
        gamesCount: 0,
      },
      games: demoGames.filter(isFutureGame).map(formatDemoGame),
      error: errorMessage(error),
    };
  }
}

export async function getLatestPredictionsWithOdds() {
  return requestJson("/predictions/latest-with-odds");
}

export async function loadPastPredictions() {
  try {
    const payload = await requestJson("/predictions/past");
    const predictions = payload.predictions || [];

    return {
      apiBaseUrl: API_BASE_URL,
      source: "api",
      status: statusFromPayload(payload),
      predictions: predictions.map(formatPastPrediction),
      error: "",
    };
  } catch (error) {
    return {
      apiBaseUrl: API_BASE_URL,
      source: "demo",
      status: {
        lastUpdated: "",
        rawLastUpdated: "",
        storageSource: "demo",
        gamesCount: 0,
      },
      predictions: demoPastPredictions.map(formatPastPrediction),
      error: errorMessage(error),
    };
  }
}

export async function loadPredictionStatus() {
  try {
    const payload = await requestJson("/predictions/status");
    return {
      apiBaseUrl: API_BASE_URL,
      source: "api",
      status: statusFromPayload(payload),
      error: "",
    };
  } catch (error) {
    return {
      apiBaseUrl: API_BASE_URL,
      source: "demo",
      status: {
        lastUpdated: "",
        rawLastUpdated: "",
        storageSource: "demo",
        gamesCount: 0,
      },
      error: errorMessage(error),
    };
  }
}
