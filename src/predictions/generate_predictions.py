from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import PROCESSED_DATA_DIR
from src.data.fetch_schedule import DEFAULT_LOOKAHEAD_DAYS
from src.data.fetch_upcoming_games import fetch_upcoming_games
from src.data.fetch_espn_scores import fetch_espn_nba_scores_range
from src.features.build_future_features import (
    FUTURE_FEATURES_FILE,
    build_future_feature_dataset,
    load_feature_columns,
)
from src.features.rolling_features import ALL_GAMES_FILE, load_all_games
from src.odds.compare_model_to_market import enrich_predictions_with_odds
from src.odds.refresh_odds import refresh_latest_odds
from src.predictions.prediction_store import PredictionStore
from src.predictions.prediction_store import save_latest_with_odds
from src.services.future_prediction_service import FuturePredictionService
from src.services.prediction_service import PredictionService
from src.services.storage_service import StorageService


PAST_FEATURES_FILE = PROCESSED_DATA_DIR / "features_all_seasons.csv"
DEFAULT_PAST_LIMIT = 25
EASTERN = ZoneInfo("America/New_York")
STATIC_FUTURE_FEATURES_FALLBACK_NOTE = (
    "Live upcoming-games feature refresh failed; using static future_features.csv."
)
ESPN_TO_NBA_TEAM_ABBREVIATIONS = {
    "GS": "GSW",
    "NY": "NYK",
    "NO": "NOP",
    "SA": "SAS",
}
COMPLETED_PREDICTION_RESULTS = {"hit", "miss"}
FEATURE_METADATA_COLUMNS = {
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "season",
    "status",
}
SNAPSHOT_ODDS_FIELDS = {
    "odds_available",
    "sportsbook",
    "home_odds",
    "away_odds",
    "home_implied_probability",
    "away_implied_probability",
    "market_home_probability",
    "market_away_probability",
    "market_adjusted_home_probability",
    "market_adjusted_away_probability",
    "home_edge",
    "away_edge",
    "model_edge",
    "value_side",
    "value_rating",
    "sportsbook_count",
    "available_sportsbooks",
    "odds_unavailable_reason",
    "odds_snapshot_timestamp",
    "prediction_snapshot_timestamp",
    "model_market_agreement",
}


@dataclass(frozen=True)
class FutureFeatureRefresh:
    features: pd.DataFrame
    mode: str
    source: str
    error: str | None = None


def _actual_winner(game: dict[str, Any]) -> str:
    return str(game["home_team"]) if int(game["home_win"]) == 1 else str(game["away_team"])


def _prediction_result(
    prediction: dict[str, Any],
    actual_winner: str,
) -> str:
    return "Hit" if prediction["predicted_winner"] == actual_winner else "Miss"


def _data_cutoff_date() -> date:
    return datetime.now(EASTERN).date()


def _normalize_future_features(features: pd.DataFrame) -> pd.DataFrame:
    features = features.copy()
    features["game_date"] = pd.to_datetime(features["game_date"], errors="coerce")
    features = features.dropna(subset=["game_date"])
    features["game_id"] = features["game_id"].astype(str)
    return features.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def _feature_columns_in_frame(features: pd.DataFrame) -> list[str]:
    return [
        column
        for column in features.columns
        if column not in FEATURE_METADATA_COLUMNS
    ]


def _validate_future_feature_columns(
    features: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    actual_columns = _feature_columns_in_frame(features)
    if actual_columns != feature_columns:
        raise ValueError(
            "Generated future feature columns do not match model columns. "
            f"Expected {feature_columns}; found {actual_columns}."
        )


def _save_future_features(
    features: pd.DataFrame,
    output_path: Path = FUTURE_FEATURES_FILE,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    StorageService().save_file(output_path, "processed")


def build_live_future_features(
    cutoff_date: date,
    lookahead_days: int = DEFAULT_LOOKAHEAD_DAYS,
) -> pd.DataFrame:
    """Fetch live upcoming games and build model-ready future features."""
    upcoming_games = fetch_upcoming_games(
        start_date=cutoff_date,
        days=lookahead_days,
    )
    completed_games = load_all_games(ALL_GAMES_FILE)
    feature_columns = load_feature_columns()
    future_features = build_future_feature_dataset(
        completed_games=completed_games,
        upcoming_games=upcoming_games,
        feature_columns=feature_columns,
    )
    _validate_future_feature_columns(future_features, feature_columns)
    _save_future_features(future_features)
    return future_features


def _load_static_future_features() -> pd.DataFrame:
    return FuturePredictionService().future_features


def refresh_future_features(
    cutoff_date: date,
    lookahead_days: int = DEFAULT_LOOKAHEAD_DAYS,
) -> FutureFeatureRefresh:
    try:
        future_features = build_live_future_features(
            cutoff_date=cutoff_date,
            lookahead_days=lookahead_days,
        )
        return FutureFeatureRefresh(
            features=future_features,
            mode="live",
            source=str(FUTURE_FEATURES_FILE),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: live future feature refresh failed: {exc}")
        return FutureFeatureRefresh(
            features=_load_static_future_features(),
            mode="static_fallback",
            source=str(FUTURE_FEATURES_FILE),
            error=str(exc),
        )


def _is_unconcluded_future_row(row: pd.Series, cutoff_date: date) -> bool:
    game_date = row["game_date"].date()
    status_text = str(row.get("status", "")).strip().lower()
    concluded_status = {"final", "final/ot", "postponed", "canceled", "cancelled"}
    return game_date >= cutoff_date and status_text not in concluded_status


def _stale_future_prediction(prediction: dict[str, Any]) -> dict[str, Any]:
    return {
        **prediction,
        "home_points": None,
        "away_points": None,
        "actual_winner": None,
        "result": "Pending final",
        "prediction_status": "concluded_or_stale_static_future_game",
        "source_note": (
            "Moved out of latest predictions because its game_date is before "
            "the current data cutoff date, but final score data was not present "
            "in static future_features.csv."
        ),
    }


def _latest_completed_feature_date(features: pd.DataFrame) -> date | None:
    game_dates = pd.to_datetime(features["game_date"], errors="coerce").dropna()
    if game_dates.empty:
        return None
    return game_dates.max().date()


def _prediction_match_key(prediction: dict[str, Any]) -> tuple[str, str, str] | None:
    game_date = str(prediction.get("game_date") or "").strip()
    home_team = _team_match_code(prediction.get("home_team"))
    away_team = _team_match_code(prediction.get("away_team"))
    if not game_date or not home_team or not away_team:
        return None
    return game_date, home_team, away_team


def _team_match_code(value: Any) -> str:
    team = str(value or "").strip().upper()
    return ESPN_TO_NBA_TEAM_ABBREVIATIONS.get(team, team)


def _load_stored_prediction_candidates(
    store: PredictionStore,
) -> list[dict[str, Any]]:
    candidates = []
    for loader_name in ("load_latest_with_odds", "load_latest", "load_past"):
        loader = getattr(store, loader_name, None)
        if loader is None:
            continue

        try:
            predictions, _ = loader()
        except FileNotFoundError:
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: could not load stored prediction candidates: {exc}")
            continue

        candidates.extend(predictions)

    return candidates


def _load_stored_past_predictions(
    store: PredictionStore,
) -> list[dict[str, Any]]:
    try:
        predictions, _ = store.load_past()
    except FileNotFoundError:
        return []
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: could not load stored past predictions: {exc}")
        return []
    return predictions


def _is_completed_prediction(prediction: dict[str, Any]) -> bool:
    result = str(prediction.get("result") or "").strip().lower()
    return result in COMPLETED_PREDICTION_RESULTS


def _prediction_identity_key(
    prediction: dict[str, Any],
) -> tuple[str, ...] | None:
    game_id = str(prediction.get("game_id") or "").strip()
    if game_id:
        return ("game_id", game_id)

    match_key = _prediction_match_key(prediction)
    if match_key is None:
        return None
    return ("matchup", *match_key)


def _dedupe_predictions(
    predictions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    deduped = []
    seen_keys = set()
    for prediction in predictions:
        key = _prediction_identity_key(prediction)
        if key is None:
            deduped.append(prediction)
            continue

        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(prediction)
    return deduped


def _merge_duplicate_past_prediction(
    existing: dict[str, Any],
    incoming: dict[str, Any],
) -> dict[str, Any]:
    if _is_completed_prediction(existing):
        return existing
    if _is_completed_prediction(incoming):
        return incoming
    return existing


def _merge_past_prediction_records(
    prediction_groups: list[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    index_by_key: dict[tuple[str, ...], int] = {}

    for predictions in prediction_groups:
        for prediction in predictions:
            key = _prediction_identity_key(prediction)
            if key is None:
                merged.append(prediction)
                continue

            if key not in index_by_key:
                index_by_key[key] = len(merged)
                merged.append(prediction)
                continue

            index = index_by_key[key]
            merged[index] = _merge_duplicate_past_prediction(
                existing=merged[index],
                incoming=prediction,
            )

    return merged


def _sort_predictions_newest_first(
    predictions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return sorted(
        predictions,
        key=lambda prediction: (
            str(prediction.get("game_date") or ""),
            str(prediction.get("game_id") or ""),
        ),
        reverse=True,
    )


def _latest_prediction_game_date(
    predictions: list[dict[str, Any]],
) -> str | None:
    game_dates = [
        str(prediction.get("game_date"))
        for prediction in predictions
        if prediction.get("game_date")
    ]
    if not game_dates:
        return None
    return max(game_dates)


def _evaluate_prediction_with_score(
    prediction: dict[str, Any],
    score: dict[str, Any],
) -> dict[str, Any]:
    actual_winner = _prediction_actual_winner(prediction, score)
    return {
        **prediction,
        "home_points": int(score["home_points"]),
        "away_points": int(score["away_points"]),
        "actual_winner": actual_winner,
        "result": _prediction_result(prediction, actual_winner),
        "prediction_status": "completed",
        "result_source": "ESPN scoreboard",
    }


def _prediction_actual_winner(
    prediction: dict[str, Any],
    score: dict[str, Any],
) -> str:
    score_winner = str(score["actual_winner"])
    score_winner_code = _team_match_code(score_winner)
    for team_key in ("home_team", "away_team"):
        prediction_team = str(prediction.get(team_key) or "")
        if _team_match_code(prediction_team) == score_winner_code:
            return prediction_team
    return score_winner


def _evaluate_predictions_with_espn_scores(
    candidates: list[dict[str, Any]],
    scores: pd.DataFrame,
) -> list[dict[str, Any]]:
    if not candidates or scores.empty:
        print(
            "ESPN rows matched to predictions: "
            f"0 (candidates={len(candidates)}, scores={len(scores)})"
        )
        return []

    score_rows = scores.to_dict(orient="records")
    scores_by_game_id = {
        str(score["game_id"]): score
        for score in score_rows
        if score.get("game_id")
    }
    scores_by_match_key = {}
    for score in score_rows:
        key = _prediction_match_key(score)
        if key:
            scores_by_match_key[key] = score

    evaluated = []
    seen_keys = set()
    matched_score_ids = set()
    game_id_matches = 0
    matchup_matches = 0
    for prediction in candidates:
        key = _prediction_identity_key(prediction)
        if key is not None and key in seen_keys:
            continue

        game_id = str(prediction.get("game_id") or "")
        score = scores_by_game_id.get(game_id)
        matched_by_game_id = score is not None
        if score is None:
            match_key = _prediction_match_key(prediction)
            score = scores_by_match_key.get(match_key)

        if score is None:
            continue

        evaluated.append(_evaluate_prediction_with_score(prediction, score))
        if key is not None:
            seen_keys.add(key)
        matched_score_ids.add(str(score.get("game_id") or ""))
        if matched_by_game_id:
            game_id_matches += 1
        else:
            matchup_matches += 1

    unmatched_scores = max(0, len(score_rows) - len(matched_score_ids))
    print(
        "ESPN rows matched to predictions: "
        f"{len(evaluated)} "
        f"(game_id={game_id_matches}, matchup={matchup_matches}, "
        f"unmatched_scores={unmatched_scores})"
    )

    return evaluated


def generate_espn_past_prediction_fallback(
    service: PredictionService,
    store: PredictionStore,
    cutoff_date: date,
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    latest_completed_date = _latest_completed_feature_date(service.features)
    if latest_completed_date is None:
        return []

    fetch_start = latest_completed_date + timedelta(days=1)
    if fetch_start > cutoff_date:
        return []

    try:
        scores = fetch_espn_nba_scores_range(
            fetch_start.isoformat(),
            cutoff_date.isoformat(),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: ESPN score fallback failed: {exc}")
        return []

    stored_candidates = _load_stored_prediction_candidates(store)
    all_candidates = [
        *stored_candidates,
        *candidates,
    ]
    all_candidates = _dedupe_predictions(all_candidates)
    print(
        "ESPN fallback prediction candidates: "
        f"stored={len(stored_candidates)}, generated={len(candidates)}, "
        f"unique={len(all_candidates)}"
    )
    evaluated = _evaluate_predictions_with_espn_scores(all_candidates, scores)
    print(f"ESPN fallback completed predictions created/updated: {len(evaluated)}")
    return evaluated


def generate_latest_prediction_groups(
    cutoff_date: date | None = None,
    lookahead_days: int = DEFAULT_LOOKAHEAD_DAYS,
) -> dict[str, Any]:
    """Generate upcoming predictions from live future features with static fallback."""
    cutoff_date = cutoff_date or _data_cutoff_date()
    refresh = refresh_future_features(
        cutoff_date=cutoff_date,
        lookahead_days=lookahead_days,
    )
    if refresh.features.empty:
        return {
            "latest_predictions": [],
            "stale_predictions": [],
            "metadata": {
                "data_cutoff_date": cutoff_date.isoformat(),
                "future_features_source": refresh.source,
                "future_features_mode": refresh.mode,
                "future_features_rows": 0,
                "stale_future_rows_filtered": 0,
                "future_features_error": refresh.error,
            },
        }

    service = FuturePredictionService(future_features=refresh.features)
    future_features = _normalize_future_features(service.future_features)

    upcoming_rows = future_features[
        future_features.apply(_is_unconcluded_future_row, axis=1, cutoff_date=cutoff_date)
    ]
    stale_rows = future_features.loc[
        ~future_features["game_id"].isin(upcoming_rows["game_id"])
    ]

    latest_predictions = [
        service.predict_by_game_id(str(game_id))
        for game_id in upcoming_rows["game_id"].astype(str).tolist()
    ]
    stale_predictions = [
        _stale_future_prediction(service.predict_by_game_id(str(game_id)))
        for game_id in stale_rows["game_id"].astype(str).tolist()
    ]
    return {
        "latest_predictions": latest_predictions,
        "stale_predictions": stale_predictions,
        "metadata": {
            "data_cutoff_date": cutoff_date.isoformat(),
            "future_features_source": refresh.source,
            "future_features_mode": refresh.mode,
            "future_features_rows": int(len(future_features)),
            "stale_future_rows_filtered": int(len(stale_predictions)),
            "future_features_error": refresh.error,
        },
    }


def generate_latest_predictions() -> list[dict[str, Any]]:
    return generate_latest_prediction_groups()["latest_predictions"]


def refresh_latest_predictions_with_market_odds(
    latest_predictions: list[dict[str, Any]],
    snapshot_timestamp: str | None = None,
) -> dict[str, Any]:
    """Fetch odds and save latest predictions enriched for display/benchmarking."""
    if not latest_predictions:
        save_latest_with_odds([])
        return {
            "odds_status": "skipped",
            "odds_rows_count": 0,
            "latest_with_odds_count": 0,
            "odds_error": None,
        }

    try:
        normalized_odds = refresh_latest_odds()
        latest_with_odds = enrich_predictions_with_odds(
            latest_predictions,
            normalized_odds,
        )
        latest_with_odds = _add_snapshot_timestamps(
            latest_with_odds,
            prediction_snapshot_timestamp=snapshot_timestamp,
            odds_snapshot_timestamp=snapshot_timestamp,
        )
        save_latest_with_odds(latest_with_odds)
        return {
            "odds_status": "success",
            "odds_rows_count": len(normalized_odds),
            "latest_with_odds_count": len(latest_with_odds),
            "odds_error": None,
        }
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: odds refresh/enrichment failed: {exc}")
        latest_with_odds = enrich_predictions_with_odds(
            latest_predictions,
            [],
            unavailable_reason=f"odds refresh failed: {exc}",
        )
        latest_with_odds = _add_snapshot_timestamps(
            latest_with_odds,
            prediction_snapshot_timestamp=snapshot_timestamp,
        )
        save_latest_with_odds(latest_with_odds)
        return {
            "odds_status": "failed",
            "odds_rows_count": 0,
            "latest_with_odds_count": len(latest_with_odds),
            "odds_error": str(exc),
        }


def _add_snapshot_timestamps(
    predictions: list[dict[str, Any]],
    prediction_snapshot_timestamp: str | None = None,
    odds_snapshot_timestamp: str | None = None,
) -> list[dict[str, Any]]:
    enriched = []
    for prediction in predictions:
        row = dict(prediction)
        if prediction_snapshot_timestamp and "prediction_snapshot_timestamp" not in row:
            row["prediction_snapshot_timestamp"] = prediction_snapshot_timestamp
        if odds_snapshot_timestamp and row.get("odds_available") is True:
            row.setdefault("odds_snapshot_timestamp", odds_snapshot_timestamp)
        enriched.append(row)
    return enriched


def generate_past_predictions(
    limit: int = DEFAULT_PAST_LIMIT,
    service: PredictionService | None = None,
) -> list[dict[str, Any]]:
    service = service or PredictionService(features_path=PAST_FEATURES_FILE)
    required_columns = {"home_points", "away_points", "home_win"}
    missing_columns = required_columns.difference(service.features.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Historical feature dataset is missing columns: {missing}")

    games = service.features.copy()
    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")
    games = games.dropna(subset=["game_date"])
    games = games.sort_values(["game_date", "game_id"], ascending=False).head(limit)

    past_predictions = []
    for game in games.to_dict(orient="records"):
        prediction = service.predict_by_game_id(str(game["game_id"]))
        actual_winner = _actual_winner(game)
        past_predictions.append(
            {
                **prediction,
                "home_points": int(game["home_points"]),
                "away_points": int(game["away_points"]),
                "actual_winner": actual_winner,
                "result": _prediction_result(prediction, actual_winner),
            }
        )

    return past_predictions


def generate_and_save_prediction_artifacts(
    store: PredictionStore | None = None,
    past_limit: int = DEFAULT_PAST_LIMIT,
    lookahead_days: int = DEFAULT_LOOKAHEAD_DAYS,
) -> dict[str, Any]:
    store = store or PredictionStore()
    now = datetime.now(EASTERN)
    generated_at = now.replace(microsecond=0).isoformat()
    cutoff_date = now.date()
    latest_groups = generate_latest_prediction_groups(
        cutoff_date=cutoff_date,
        lookahead_days=lookahead_days,
    )
    latest_predictions = latest_groups["latest_predictions"]
    stale_predictions = latest_groups["stale_predictions"]
    prediction_service = PredictionService(features_path=PAST_FEATURES_FILE)
    historical_past_predictions = generate_past_predictions(
        limit=past_limit,
        service=prediction_service,
    )
    stored_completed_past_predictions = [
        prediction
        for prediction in _load_stored_past_predictions(store)
        if _is_completed_prediction(prediction)
    ]
    print(
        "Stored completed past predictions preserved: "
        f"{len(stored_completed_past_predictions)}"
    )
    espn_past_predictions = generate_espn_past_prediction_fallback(
        service=prediction_service,
        store=store,
        cutoff_date=cutoff_date,
        candidates=[*stale_predictions, *latest_predictions],
    )
    past_predictions = _sort_predictions_newest_first(
        _merge_past_prediction_records(
            [
                stored_completed_past_predictions,
                espn_past_predictions,
                stale_predictions,
                historical_past_predictions,
            ]
        )
    )
    print(f"Total merged past predictions before save: {len(past_predictions)}")
    print(
        "Latest game_date in saved past_predictions: "
        f"{_latest_prediction_game_date(past_predictions)}"
    )
    metadata = latest_groups["metadata"]
    odds_metadata = refresh_latest_predictions_with_market_odds(
        latest_predictions,
        snapshot_timestamp=generated_at,
    )

    status_payload = {
        "status": "success",
        "last_updated": generated_at,
        "generated_at": generated_at,
        "data_cutoff_date": cutoff_date.isoformat(),
        "source": "LOCAL",
        "games_count": len(latest_predictions),
        "upcoming_games_count": len(latest_predictions),
        "past_games_count": len(past_predictions),
        **metadata,
        **odds_metadata,
    }
    paths = store.save_artifacts(
        latest_predictions=latest_predictions,
        past_predictions=past_predictions,
        status_payload=status_payload,
    )

    return {
        **status_payload,
        "paths": {name: str(path) for name, path in paths.items()},
    }


if __name__ == "__main__":
    print(generate_and_save_prediction_artifacts())
