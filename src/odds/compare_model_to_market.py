from __future__ import annotations

from src.odds.implied_probability import american_odds_to_implied_probability
from src.odds.normalize_odds import normalize_game_date, normalize_team_name


ADJUSTED_MODEL_WEIGHT = 0.7
ADJUSTED_MARKET_WEIGHT = 0.3


def _value_rating(model_edge: float) -> str:
    if model_edge <= 0:
        return "No Edge"
    if model_edge < 0.05:
        return "Small Edge"
    if model_edge < 0.10:
        return "Medium Edge"
    return "Large Edge"


def _valid_prediction(prediction: dict) -> bool:
    required_fields = (
        "home_team",
        "away_team",
        "home_win_probability",
        "away_win_probability",
    )
    return all(field in prediction for field in required_fields)


def _valid_odds_row(odds_row: dict) -> bool:
    required_fields = ("home_team", "away_team")
    return all(field in odds_row for field in required_fields)


def _odds_value(odds_row: dict, side: str) -> object:
    return odds_row.get(f"{side}_odds", odds_row.get(f"{side}_moneyline"))


def _row_game_date(row: dict) -> str | None:
    raw_date = row.get("game_date", row.get("commence_time"))
    if not raw_date:
        return None

    try:
        return normalize_game_date(str(raw_date))
    except (TypeError, ValueError):
        return None


def _row_team(row: dict, side: str) -> str | None:
    raw_team = row.get(f"{side}_team")
    if not raw_team:
        return None

    try:
        return normalize_team_name(str(raw_team))
    except (TypeError, ValueError):
        return None


def odds_prediction_match_key(row: dict) -> tuple[str, str, str] | None:
    """Return the team/date key used to match odds rows to predictions."""
    if not isinstance(row, dict):
        return None

    game_date = _row_game_date(row)
    home_team = _row_team(row, "home")
    away_team = _row_team(row, "away")
    if not game_date or not home_team or not away_team:
        return None
    return game_date, home_team, away_team


def _matchup_key(row: dict) -> tuple[str, str] | None:
    home_team = _row_team(row, "home")
    away_team = _row_team(row, "away")
    if not home_team or not away_team:
        return None
    return home_team, away_team


def _market_group_key(row: dict) -> tuple[object, ...]:
    if "game_id" in row and row["game_id"] is not None:
        return ("game_id", row["game_id"])

    return (
        "matchup",
        row.get("game_date"),
        row.get("home_team"),
        row.get("away_team"),
    )


def _sportsbook_names(rows: list[dict]) -> list[object]:
    sportsbooks = []
    for row in rows:
        sportsbook = row.get("sportsbook")
        if sportsbook is not None and sportsbook not in sportsbooks:
            sportsbooks.append(sportsbook)
    return sportsbooks


def _market_probabilities(
    home_implied_probability: float,
    away_implied_probability: float,
) -> tuple[float, float]:
    total_probability = home_implied_probability + away_implied_probability
    if total_probability <= 0:
        raise ValueError("market implied probabilities must sum above zero")

    return (
        home_implied_probability / total_probability,
        away_implied_probability / total_probability,
    )


def _adjusted_probability(
    model_probability: float,
    market_probability: float,
) -> float:
    return (
        ADJUSTED_MODEL_WEIGHT * model_probability
        + ADJUSTED_MARKET_WEIGHT * market_probability
    )


def _model_market_agreement(
    prediction: dict,
    market_home_probability: float,
    market_away_probability: float,
) -> bool | None:
    predicted_winner = prediction.get("predicted_winner")
    if predicted_winner not in {
        prediction.get("home_team"),
        prediction.get("away_team"),
    }:
        return None

    market_favorite = (
        prediction.get("home_team")
        if market_home_probability >= market_away_probability
        else prediction.get("away_team")
    )
    return predicted_winner == market_favorite


def _odds_unavailable_prediction(prediction: dict, reason: str) -> dict:
    return {
        **prediction,
        "sportsbook": None,
        "home_odds": None,
        "away_odds": None,
        "home_implied_probability": None,
        "away_implied_probability": None,
        "market_home_probability": None,
        "market_away_probability": None,
        "market_adjusted_home_probability": None,
        "market_adjusted_away_probability": None,
        "odds_available": False,
        "odds_unavailable_reason": reason,
        "model_market_agreement": None,
    }


def select_best_market_rows(rows: list[dict]) -> list[dict]:
    """Select the best sportsbook row for each game."""
    if not isinstance(rows, list):
        raise TypeError("rows must be a list")

    grouped_rows: dict[tuple[object, ...], list[dict]] = {}
    for row in rows:
        grouped_rows.setdefault(_market_group_key(row), []).append(row)

    selected_rows = []
    for group in grouped_rows.values():
        best_row = max(
            group,
            key=lambda row: (
                row.get("model_edge", 0),
                row.get("value_side") == row.get("predicted_winner"),
            ),
        )
        selected_rows.append(
            {
                **best_row,
                "sportsbook_count": len(group),
                "available_sportsbooks": _sportsbook_names(group),
            }
        )

    return selected_rows


def compare_predictions_to_odds(
    predictions: list[dict],
    normalized_odds: list[dict],
) -> list[dict]:
    """Compare model predictions with sportsbook market odds."""
    if not isinstance(predictions, list):
        raise TypeError("predictions must be a list")
    if not isinstance(normalized_odds, list):
        raise TypeError("normalized_odds must be a list")

    comparison_rows = []
    for prediction in predictions:
        if not isinstance(prediction, dict) or not _valid_prediction(prediction):
            continue

        for odds_row in matching_odds_for_prediction(prediction, normalized_odds):
            try:
                home_odds = _odds_value(odds_row, "home")
                away_odds = _odds_value(odds_row, "away")
                home_implied_probability = odds_row.get(
                    "home_implied_probability"
                ) or american_odds_to_implied_probability(home_odds)
                away_implied_probability = odds_row.get(
                    "away_implied_probability"
                ) or american_odds_to_implied_probability(away_odds)
                market_home_probability, market_away_probability = (
                    _market_probabilities(
                        home_implied_probability,
                        away_implied_probability,
                    )
                )
                home_edge = (
                    prediction["home_win_probability"] - market_home_probability
                )
                away_edge = (
                    prediction["away_win_probability"] - market_away_probability
                )
            except (TypeError, ValueError):
                continue

            value_side = None
            model_edge = 0.0
            if home_edge > away_edge and home_edge > 0:
                value_side = prediction["home_team"]
                model_edge = home_edge
            elif away_edge > home_edge and away_edge > 0:
                value_side = prediction["away_team"]
                model_edge = away_edge

            comparison_rows.append(
                {
                    **prediction,
                    "sportsbook": odds_row.get("sportsbook"),
                    "home_odds": home_odds,
                    "away_odds": away_odds,
                    "home_implied_probability": home_implied_probability,
                    "away_implied_probability": away_implied_probability,
                    "market_home_probability": market_home_probability,
                    "market_away_probability": market_away_probability,
                    "market_adjusted_home_probability": _adjusted_probability(
                        prediction["home_win_probability"],
                        market_home_probability,
                    ),
                    "market_adjusted_away_probability": _adjusted_probability(
                        prediction["away_win_probability"],
                        market_away_probability,
                    ),
                    "home_edge": home_edge,
                    "away_edge": away_edge,
                    "value_side": value_side,
                    "model_edge": model_edge,
                    "value_rating": _value_rating(model_edge),
                    "odds_available": True,
                    "model_market_agreement": _model_market_agreement(
                        prediction,
                        market_home_probability,
                        market_away_probability,
                    ),
                }
            )

    return comparison_rows


def matching_odds_for_prediction(
    prediction: dict,
    normalized_odds: list[dict],
) -> list[dict]:
    """Find sportsbook rows for one prediction by team and game date."""
    if not isinstance(prediction, dict):
        return []

    prediction_key = odds_prediction_match_key(prediction)
    prediction_matchup = _matchup_key(prediction)
    if not prediction_key and not prediction_matchup:
        return []

    matches = []
    for odds_row in normalized_odds:
        if not isinstance(odds_row, dict) or not _valid_odds_row(odds_row):
            continue

        odds_key = odds_prediction_match_key(odds_row)
        if prediction_key and odds_key:
            if prediction_key == odds_key:
                matches.append(odds_row)
            continue

        if prediction_matchup and _matchup_key(odds_row) == prediction_matchup:
            matches.append(odds_row)

    return matches


def enrich_predictions_with_odds(
    predictions: list[dict],
    normalized_odds: list[dict],
    unavailable_reason: str = "no odds available",
) -> list[dict]:
    """Return latest predictions with market fields added when odds match."""
    if not isinstance(predictions, list):
        raise TypeError("predictions must be a list")
    if not isinstance(normalized_odds, list):
        raise TypeError("normalized_odds must be a list")

    comparison_rows = compare_predictions_to_odds(predictions, normalized_odds)
    best_market_rows = select_best_market_rows(comparison_rows)
    best_by_game_id = {
        row["game_id"]: row
        for row in best_market_rows
        if row.get("game_id") is not None
    }
    best_by_key = {
        key: row
        for row in best_market_rows
        if (key := odds_prediction_match_key(row)) is not None
    }

    enriched = []
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue

        game_id = prediction.get("game_id")
        matched_row = best_by_game_id.get(game_id) if game_id is not None else None
        if matched_row is None:
            key = odds_prediction_match_key(prediction)
            matched_row = best_by_key.get(key)

        if matched_row is not None:
            enriched.append(matched_row)
        else:
            enriched.append(
                _odds_unavailable_prediction(
                    prediction=prediction,
                    reason=unavailable_reason,
                )
            )

    return enriched
