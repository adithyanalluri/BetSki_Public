from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predictions.generate_predictions import _dedupe_predictions  # noqa: E402
from src.predictions.generate_predictions import _sort_predictions_newest_first  # noqa: E402
from src.predictions.prediction_store import PredictionStore  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402


EASTERN = ZoneInfo("America/New_York")
IMPORT_SOURCE = "historical_import:nba_predictions_apr13_may16_adjusted"
EXPECTED_FIELDS = {
    "date",
    "sport_league",
    "teams_or_event",
    "pick_prediction",
    "confidence",
    "result",
    "final_score_outcome",
}
TEAM_CODES = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}
PICK_ALIASES = {
    "Hawks": "ATL",
    "Celtics": "BOS",
    "Nets": "BKN",
    "Hornets": "CHA",
    "Bulls": "CHI",
    "Cavaliers": "CLE",
    "Cavs": "CLE",
    "Mavericks": "DAL",
    "Mavs": "DAL",
    "Nuggets": "DEN",
    "Pistons": "DET",
    "Warriors": "GSW",
    "Rockets": "HOU",
    "Pacers": "IND",
    "Clippers": "LAC",
    "Lakers": "LAL",
    "Grizzlies": "MEM",
    "Heat": "MIA",
    "Bucks": "MIL",
    "Timberwolves": "MIN",
    "Wolves": "MIN",
    "Pelicans": "NOP",
    "Knicks": "NYK",
    "Thunder": "OKC",
    "Magic": "ORL",
    "76ers": "PHI",
    "Sixers": "PHI",
    "Suns": "PHX",
    "Trail Blazers": "POR",
    "Blazers": "POR",
    "Kings": "SAC",
    "Spurs": "SAS",
    "Raptors": "TOR",
    "Jazz": "UTA",
    "Wizards": "WAS",
}


def load_import_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, list):
        raise ValueError(f"Historical prediction import must be a list: {path}")
    return payload


def normalize_historical_predictions(
    rows: list[dict[str, Any]],
    import_source: str = IMPORT_SOURCE,
) -> list[dict[str, Any]]:
    return [
        normalize_historical_prediction(row, index=index, import_source=import_source)
        for index, row in enumerate(rows, start=1)
    ]


def normalize_historical_prediction(
    row: dict[str, Any],
    index: int,
    import_source: str = IMPORT_SOURCE,
) -> dict[str, Any]:
    _validate_row_shape(row, index)
    game_date = _parse_date(str(row["date"]), index)
    away_team, home_team = _parse_matchup(str(row["teams_or_event"]), index)
    pick_team, pick_market, pick_spread = _parse_pick(str(row["pick_prediction"]), index)
    if pick_team not in {away_team, home_team}:
        raise ValueError(
            f"Row {index} pick team {pick_team} is not in matchup {away_team} @ {home_team}."
        )
    score = _parse_score(
        str(row["final_score_outcome"]),
        away_team=away_team,
        home_team=home_team,
        index=index,
    )
    confidence = _parse_confidence(str(row["confidence"]), index)

    result = _result_from_pick(
        pick_team=pick_team,
        pick_market=pick_market,
        pick_spread=pick_spread,
        score=score,
    )
    original_result = _normalize_original_result(str(row["result"]), index)
    result_corrected = original_result != result
    probability_by_team = _probability_by_team(
        away_team=away_team,
        home_team=home_team,
        pick_team=pick_team,
        confidence=confidence,
    )

    pick_type = "Moneyline" if pick_market == "ML" else "Spread"
    return {
        "game_id": _stable_game_id(
            game_date=game_date,
            away_team=away_team,
            home_team=home_team,
            pick_text=str(row["pick_prediction"]),
        ),
        "game_date": game_date,
        "home_team": home_team,
        "away_team": away_team,
        "home_win_probability": probability_by_team[home_team],
        "away_win_probability": probability_by_team[away_team],
        "predicted_winner": pick_team,
        "predicted_pick": str(row["pick_prediction"]),
        "pick_team": pick_team,
        "pick_market": pick_market,
        "pick_type": pick_type,
        "pick_spread": pick_spread,
        "pick_confidence": confidence,
        "pick_confidence_label": str(row["confidence"]),
        "probability_source": "imported_pick_confidence",
        "risk_score": 5,
        "risk_level": "Medium",
        "reasons": [
            f"Imported historical {pick_type.lower()} pick: {row['pick_prediction']} at {row['confidence']} confidence.",
            "Final result was calculated from the listed pick and final score.",
        ],
        "home_points": score["home_points"],
        "away_points": score["away_points"],
        "actual_winner": score["actual_winner"],
        "result": result,
        "original_result": original_result,
        "result_corrected": result_corrected,
        "prediction_status": "completed",
        "result_source": "historical import final score",
        "import_source": import_source,
        "source_matchup": str(row["teams_or_event"]),
        "source_final_score": str(row["final_score_outcome"]),
        "source_result": str(row["result"]),
    }


def summarize_predictions(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    hits = sum(1 for prediction in predictions if prediction.get("result") == "Hit")
    misses = sum(1 for prediction in predictions if prediction.get("result") == "Miss")
    total = hits + misses
    corrected = sum(1 for prediction in predictions if prediction.get("result_corrected"))
    return {
        "total": total,
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / total if total else None,
        "corrected_results": corrected,
    }


def import_historical_predictions_file(
    source_path: Path,
    store: PredictionStore | None = None,
    import_source: str = IMPORT_SOURCE,
) -> dict[str, Any]:
    store = store or PredictionStore()
    imported = normalize_historical_predictions(
        load_import_rows(source_path),
        import_source=import_source,
    )

    try:
        existing_past, _ = store.load_past()
    except FileNotFoundError:
        existing_past = []

    try:
        latest_predictions, _ = store.load_latest()
    except FileNotFoundError:
        latest_predictions = []

    try:
        status_payload, _ = store.load_status()
    except FileNotFoundError:
        status_payload = {"status": "success"}

    past_predictions = _sort_predictions_newest_first(
        _dedupe_predictions([*imported, *existing_past])
    )
    now = datetime.now(EASTERN).replace(microsecond=0).isoformat()
    status_payload = {
        **status_payload,
        "status": "success",
        "last_updated": now,
        "generated_at": status_payload.get("generated_at") or now,
        "source": "LOCAL",
        "past_games_count": len(past_predictions),
        "historical_import_source": import_source,
        "historical_import_count": len(imported),
        "historical_import_hits": summarize_predictions(imported)["hits"],
        "historical_import_misses": summarize_predictions(imported)["misses"],
        "historical_import_corrected_results": summarize_predictions(imported)[
            "corrected_results"
        ],
    }

    paths = store.save_artifacts(
        latest_predictions=latest_predictions,
        past_predictions=past_predictions,
        status_payload=status_payload,
    )
    return {
        "imported": summarize_predictions(imported),
        "past": summarize_predictions(past_predictions),
        "paths": {name: str(path) for name, path in paths.items()},
    }


def _validate_row_shape(row: dict[str, Any], index: int) -> None:
    if not isinstance(row, dict):
        raise ValueError(f"Row {index} must be an object.")

    missing_fields = EXPECTED_FIELDS.difference(row)
    if missing_fields:
        missing = ", ".join(sorted(missing_fields))
        raise ValueError(f"Row {index} is missing fields: {missing}")

    if str(row["sport_league"]).strip().upper() != "NBA":
        raise ValueError(f"Row {index} is not an NBA prediction.")


def _parse_date(value: str, index: int) -> str:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date().isoformat()
    except ValueError as exc:
        raise ValueError(f"Row {index} has invalid date: {value}") from exc


def _parse_matchup(value: str, index: int) -> tuple[str, str]:
    teams = value.split(" @ ")
    if len(teams) != 2:
        raise ValueError(f"Row {index} matchup must use 'Away @ Home': {value}")

    away_team = TEAM_CODES.get(teams[0].strip())
    home_team = TEAM_CODES.get(teams[1].strip())
    if not away_team or not home_team:
        raise ValueError(f"Row {index} has an unknown team in matchup: {value}")
    return away_team, home_team


def _parse_pick(value: str, index: int) -> tuple[str, str, float | None]:
    match = re.fullmatch(r"(.+?)\s+(ML|[+-]\d+(?:\.\d+)?)", value.strip())
    if not match:
        raise ValueError(f"Row {index} has unsupported pick format: {value}")

    team_name, market = match.groups()
    pick_team = PICK_ALIASES.get(team_name.strip()) or TEAM_CODES.get(team_name.strip())
    if not pick_team:
        raise ValueError(f"Row {index} has unknown pick team: {value}")

    if market == "ML":
        return pick_team, market, None
    return pick_team, market, float(market)


def _parse_score(
    value: str,
    away_team: str,
    home_team: str,
    index: int,
) -> dict[str, Any]:
    match = re.fullmatch(r"([A-Z]{2,3}) (\d+)-(\d+)", value.strip())
    if not match:
        raise ValueError(f"Row {index} has unsupported score format: {value}")

    winner, winner_points, loser_points = match.groups()
    winner_points = int(winner_points)
    loser_points = int(loser_points)
    if winner == home_team:
        return {
            "home_team": home_team,
            "away_team": away_team,
            "home_points": winner_points,
            "away_points": loser_points,
            "actual_winner": home_team,
        }
    if winner == away_team:
        return {
            "home_team": home_team,
            "away_team": away_team,
            "home_points": loser_points,
            "away_points": winner_points,
            "actual_winner": away_team,
        }
    raise ValueError(
        f"Row {index} score winner {winner} is not in matchup {away_team} @ {home_team}."
    )


def _parse_confidence(value: str, index: int) -> float:
    match = re.fullmatch(r"(\d+)%", value.strip())
    if not match:
        raise ValueError(f"Row {index} has invalid confidence: {value}")
    confidence = int(match.group(1)) / 100
    if not 0 <= confidence <= 1:
        raise ValueError(f"Row {index} confidence is out of range: {value}")
    return confidence


def _normalize_original_result(value: str, index: int) -> str:
    normalized = value.strip().lower()
    if normalized == "win":
        return "Hit"
    if normalized == "loss":
        return "Miss"
    raise ValueError(f"Row {index} has unsupported result: {value}")


def _result_from_pick(
    pick_team: str,
    pick_market: str,
    pick_spread: float | None,
    score: dict[str, Any],
) -> str:
    if pick_market == "ML":
        return "Hit" if pick_team == score["actual_winner"] else "Miss"

    home_points = int(score["home_points"])
    away_points = int(score["away_points"])
    if pick_team == score.get("home_team"):
        margin = home_points - away_points
    else:
        margin = away_points - home_points

    adjusted_margin = margin + float(pick_spread or 0)
    if adjusted_margin == 0:
        return "Push"
    return "Hit" if adjusted_margin > 0 else "Miss"


def _probability_by_team(
    away_team: str,
    home_team: str,
    pick_team: str,
    confidence: float,
) -> dict[str, float]:
    other_probability = 1 - confidence
    if pick_team == home_team:
        return {home_team: confidence, away_team: other_probability}
    return {home_team: other_probability, away_team: confidence}


def _stable_game_id(
    game_date: str,
    away_team: str,
    home_team: str,
    pick_text: str,
) -> str:
    seed = f"{game_date}|{away_team}|{home_team}|{pick_text}"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:10]
    return f"imported-nba-{game_date.replace('-', '')}-{away_team.lower()}-{home_team.lower()}-{digest}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import historical NBA prediction cards into past_predictions.json."
    )
    parser.add_argument("source_json", type=Path, help="Path to historical JSON file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = import_historical_predictions_file(
        args.source_json,
        store=PredictionStore(storage=StorageService()),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
