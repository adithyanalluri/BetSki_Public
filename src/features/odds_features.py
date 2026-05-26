from __future__ import annotations

from typing import Any

import pandas as pd

from src.odds.implied_probability import american_odds_to_implied_probability


ODDS_FEATURE_COLUMNS = [
    "odds_available",
    "home_moneyline",
    "away_moneyline",
    "home_implied_probability",
    "away_implied_probability",
    "market_home_probability",
    "market_away_probability",
    "market_adjusted_home_probability",
    "market_adjusted_away_probability",
    "market_favorite_home",
    "market_confidence",
    "market_prob_diff",
    "home_market_edge",
    "away_market_edge",
    "sportsbook_count",
]
ODDS_NUMERIC_DEFAULTS = {
    "odds_available": 0.0,
    "home_moneyline": 0.0,
    "away_moneyline": 0.0,
    "home_implied_probability": 0.5,
    "away_implied_probability": 0.5,
    "market_home_probability": 0.5,
    "market_away_probability": 0.5,
    "market_adjusted_home_probability": 0.5,
    "market_adjusted_away_probability": 0.5,
    "market_favorite_home": 0.5,
    "market_confidence": 0.5,
    "market_prob_diff": 0.0,
    "home_market_edge": 0.0,
    "away_market_edge": 0.0,
    "sportsbook_count": 0.0,
}


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(number):
        return None
    return number


def _moneyline(row: dict[str, Any], side: str) -> float | None:
    return _safe_float(row.get(f"{side}_moneyline", row.get(f"{side}_odds")))


def _implied_probability(
    row: dict[str, Any],
    side: str,
    moneyline: float | None,
) -> float | None:
    existing = _safe_float(row.get(f"{side}_implied_probability"))
    if existing is not None:
        return existing
    if moneyline is None:
        return None

    try:
        return american_odds_to_implied_probability(moneyline)
    except (TypeError, ValueError):
        return None


def _market_probabilities(
    home_implied_probability: float | None,
    away_implied_probability: float | None,
) -> tuple[float | None, float | None]:
    if home_implied_probability is None or away_implied_probability is None:
        return None, None

    total = home_implied_probability + away_implied_probability
    if total <= 0:
        return None, None
    return home_implied_probability / total, away_implied_probability / total


def _empty_odds_features() -> dict[str, float | None]:
    return {column: None for column in ODDS_FEATURE_COLUMNS}


def _normalize_date(value: Any) -> str:
    if value is None:
        return ""
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return str(value).strip()
    return parsed.date().isoformat()


def _normalize_team(value: Any) -> str:
    return str(value or "").strip().upper()


def _match_key(row: dict[str, Any]) -> tuple[str, str, str] | None:
    game_date = _normalize_date(row.get("game_date"))
    home_team = _normalize_team(row.get("home_team"))
    away_team = _normalize_team(row.get("away_team"))
    if not game_date or not home_team or not away_team:
        return None
    return game_date, home_team, away_team


def odds_features_from_snapshot(row: dict[str, Any]) -> dict[str, float | None]:
    """Build odds features from a prediction-time snapshot row.

    The source row is expected to be a snapshot-forward prediction artifact. This
    function intentionally ignores completed-result fields such as final score,
    actual_winner, and result.
    """
    features = _empty_odds_features()
    odds_available = row.get("odds_available") is True
    features["odds_available"] = 1.0 if odds_available else 0.0
    if not odds_available:
        return features

    home_moneyline = _moneyline(row, "home")
    away_moneyline = _moneyline(row, "away")
    home_implied_probability = _implied_probability(row, "home", home_moneyline)
    away_implied_probability = _implied_probability(row, "away", away_moneyline)

    market_home_probability = _safe_float(row.get("market_home_probability"))
    market_away_probability = _safe_float(row.get("market_away_probability"))
    if market_home_probability is None or market_away_probability is None:
        market_home_probability, market_away_probability = _market_probabilities(
            home_implied_probability,
            away_implied_probability,
        )

    features.update(
        {
            "home_moneyline": home_moneyline,
            "away_moneyline": away_moneyline,
            "home_implied_probability": home_implied_probability,
            "away_implied_probability": away_implied_probability,
            "market_home_probability": market_home_probability,
            "market_away_probability": market_away_probability,
            "market_adjusted_home_probability": _safe_float(
                row.get("market_adjusted_home_probability")
            ),
            "market_adjusted_away_probability": _safe_float(
                row.get("market_adjusted_away_probability")
            ),
            "home_market_edge": _safe_float(
                row.get("home_market_edge", row.get("home_edge"))
            ),
            "away_market_edge": _safe_float(
                row.get("away_market_edge", row.get("away_edge"))
            ),
            "sportsbook_count": _safe_float(row.get("sportsbook_count")),
        }
    )

    if market_home_probability is not None and market_away_probability is not None:
        features["market_favorite_home"] = (
            1.0 if market_home_probability >= market_away_probability else 0.0
        )
        features["market_confidence"] = max(
            market_home_probability,
            market_away_probability,
        )
        features["market_prob_diff"] = market_home_probability - market_away_probability

    if features["market_adjusted_home_probability"] is None:
        features["market_adjusted_home_probability"] = market_home_probability
    if features["market_adjusted_away_probability"] is None:
        features["market_adjusted_away_probability"] = market_away_probability

    if features["home_market_edge"] is None and market_home_probability is not None:
        home_model_probability = _safe_float(row.get("home_win_probability"))
        if home_model_probability is not None:
            features["home_market_edge"] = (
                home_model_probability - market_home_probability
            )
    if features["away_market_edge"] is None and market_away_probability is not None:
        away_model_probability = _safe_float(row.get("away_win_probability"))
        if away_model_probability is not None:
            features["away_market_edge"] = (
                away_model_probability - market_away_probability
            )

    return features


def extract_odds_feature_rows(predictions: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue

        game_id = str(prediction.get("game_id") or "").strip()
        match_key = _match_key(prediction)
        if not game_id and match_key is None:
            continue

        rows.append(
            {
                "game_id": game_id or None,
                "game_date": match_key[0] if match_key else None,
                "home_team": match_key[1] if match_key else None,
                "away_team": match_key[2] if match_key else None,
                **odds_features_from_snapshot(prediction),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "game_id",
            "game_date",
            "home_team",
            "away_team",
            *ODDS_FEATURE_COLUMNS,
        ],
    )


def _row_odds_features(
    row: pd.Series,
    by_game_id: dict[str, dict[str, Any]],
    by_match_key: dict[tuple[str, str, str], dict[str, Any]],
) -> dict[str, Any]:
    game_id = str(row.get("game_id") or "").strip()
    if game_id and game_id in by_game_id:
        return by_game_id[game_id]

    key = _match_key(row.to_dict())
    if key is not None and key in by_match_key:
        return by_match_key[key]

    return _empty_odds_features() | {"odds_available": 0.0}


def add_odds_features(
    features: pd.DataFrame,
    odds_predictions: list[dict[str, Any]] | None,
) -> pd.DataFrame:
    """Append snapshot-forward odds features to game-level features."""
    output = features.copy()
    odds_rows = extract_odds_feature_rows(odds_predictions or [])

    by_game_id = {
        str(row["game_id"]): row.loc[ODDS_FEATURE_COLUMNS].to_dict()
        for _, row in odds_rows.dropna(subset=["game_id"]).iterrows()
    }
    by_match_key = {}
    for _, row in odds_rows.dropna(
        subset=["game_date", "home_team", "away_team"],
    ).iterrows():
        key = (
            str(row["game_date"]),
            str(row["home_team"]),
            str(row["away_team"]),
        )
        by_match_key.setdefault(key, row.loc[ODDS_FEATURE_COLUMNS].to_dict())

    appended = [
        _row_odds_features(row, by_game_id=by_game_id, by_match_key=by_match_key)
        for _, row in output.iterrows()
    ]
    odds_frame = pd.DataFrame(appended, columns=ODDS_FEATURE_COLUMNS)
    for column in ODDS_FEATURE_COLUMNS:
        output[column] = pd.to_numeric(odds_frame[column], errors="coerce")

    output.attrs["odds_coverage"] = summarize_odds_coverage(output)
    return output


def impute_missing_odds_features(features: pd.DataFrame) -> pd.DataFrame:
    """Fill missing odds features with neutral values plus odds_available=0."""
    output = features.copy()
    for column in ODDS_FEATURE_COLUMNS:
        if column not in output.columns:
            output[column] = pd.NA
        output[column] = pd.to_numeric(output[column], errors="coerce")
        output[column] = output[column].fillna(ODDS_NUMERIC_DEFAULTS[column])
    return output


def summarize_odds_coverage(features: pd.DataFrame) -> dict[str, float | int]:
    total_rows = int(len(features))
    if "odds_available" not in features.columns or total_rows == 0:
        return {
            "total_rows": total_rows,
            "odds_available_rows": 0,
            "odds_coverage": 0.0,
        }

    odds_available = pd.to_numeric(
        features["odds_available"],
        errors="coerce",
    ).fillna(0)
    odds_available_rows = int((odds_available == 1).sum())
    return {
        "total_rows": total_rows,
        "odds_available_rows": odds_available_rows,
        "odds_coverage": odds_available_rows / total_rows if total_rows else 0.0,
    }
