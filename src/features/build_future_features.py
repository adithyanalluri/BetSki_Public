from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FEATURE_COLUMNS_PATH, PROCESSED_DATA_DIR, RAW_DATA_DIR  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402
from src.features.elo_features import (  # noqa: E402
    ELO_FEATURE_COLUMNS,
    build_future_elo_features,
)
from src.features.odds_features import (  # noqa: E402
    ODDS_FEATURE_COLUMNS,
    impute_missing_odds_features,
)
from src.features.rolling_features import (  # noqa: E402
    ALL_GAMES_FILE,
    build_team_game_history,
    load_all_games,
)


UPCOMING_GAMES_FILE = RAW_DATA_DIR / "upcoming_games.csv"
FUTURE_FEATURES_FILE = PROCESSED_DATA_DIR / "future_features.csv"
REST_DAY_CAP = 7
METADATA_COLUMNS = [
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "season",
    "status",
]
ROLLING_FEATURE_COLUMNS = [
    "last_5_win_pct",
    "last_10_point_diff",
    "avg_points_scored",
    "avg_points_allowed",
]
REST_FEATURE_COLUMNS = [
    "rest_days",
    "back_to_back",
]


def load_feature_columns(feature_columns_path: Path = FEATURE_COLUMNS_PATH) -> list[str]:
    feature_columns_path = StorageService().load_file(
        str(feature_columns_path),
        "artifacts",
    )
    with feature_columns_path.open("r", encoding="utf-8") as file:
        feature_columns = json.load(file)

    if not isinstance(feature_columns, list) or not all(
        isinstance(column, str) for column in feature_columns
    ):
        raise ValueError("feature_columns.json must contain a list of column names.")

    return feature_columns


def load_upcoming_games(input_path: Path = UPCOMING_GAMES_FILE) -> pd.DataFrame:
    input_path = StorageService().load_file(str(input_path), "raw")
    if not input_path.exists():
        raise FileNotFoundError(f"Upcoming games file does not exist: {input_path}")

    upcoming = pd.read_csv(input_path, dtype={"game_id": str})
    return prepare_upcoming_games(upcoming)


def prepare_upcoming_games(upcoming_games: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize upcoming games from CSV or live schedule fetches."""
    upcoming = upcoming_games.copy()
    missing_columns = set(METADATA_COLUMNS).difference(upcoming.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Upcoming games file is missing required columns: {missing}")

    upcoming = upcoming.loc[:, METADATA_COLUMNS].copy()
    upcoming["game_id"] = upcoming["game_id"].astype(str)
    upcoming["game_date"] = pd.to_datetime(upcoming["game_date"], errors="coerce")
    upcoming["home_team"] = upcoming["home_team"].astype(str).str.strip().str.upper()
    upcoming["away_team"] = upcoming["away_team"].astype(str).str.strip().str.upper()
    upcoming["season"] = upcoming["season"].astype(str)
    upcoming["status"] = upcoming["status"].astype(str)

    required_values = upcoming[["game_id", "game_date", "home_team", "away_team"]]
    if required_values.isna().any().any():
        missing_counts = required_values.isna().sum()
        missing_counts = missing_counts[missing_counts > 0]
        raise ValueError(
            "Upcoming games contain missing required values:\n"
            f"{missing_counts.to_string()}"
        )

    blank_teams = (
        upcoming["home_team"].eq("")
        | upcoming["away_team"].eq("")
    )
    if blank_teams.any():
        raise ValueError(f"Found {blank_teams.sum()} upcoming games with blank teams.")

    same_team_games = upcoming[upcoming["home_team"] == upcoming["away_team"]]
    if not same_team_games.empty:
        raise ValueError(
            f"Found {len(same_team_games)} upcoming games where home_team equals away_team."
        )

    duplicate_game_ids = upcoming["game_id"].duplicated().sum()
    if duplicate_game_ids:
        raise ValueError(f"Found {duplicate_game_ids} duplicate upcoming game_id rows.")

    return upcoming.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def _team_feature_names(prefix: str) -> list[str]:
    return [
        f"{prefix}_{column}"
        for column in [*ROLLING_FEATURE_COLUMNS, *REST_FEATURE_COLUMNS]
    ]


def _build_team_histories(completed_games: pd.DataFrame) -> dict[str, pd.DataFrame]:
    team_history = build_team_game_history(completed_games)
    team_history = team_history.sort_values(["team", "game_date", "game_id"])
    return {
        team: history.reset_index(drop=True)
        for team, history in team_history.groupby("team", sort=False)
    }


def _features_for_team(
    team_histories: dict[str, pd.DataFrame],
    team: str,
    upcoming_date: pd.Timestamp,
) -> dict[str, float | int] | None:
    history = team_histories.get(team)
    if history is None:
        return None

    prior_games = history[history["game_date"] < upcoming_date]
    if prior_games.empty:
        return None

    last_completed_game_date = prior_games["game_date"].iloc[-1]
    rest_days = int((upcoming_date - last_completed_game_date).days)
    rest_days = max(0, min(rest_days, REST_DAY_CAP))

    return {
        "last_5_win_pct": float(prior_games["win"].tail(5).mean()),
        "last_10_point_diff": float(prior_games["point_diff"].tail(10).mean()),
        "avg_points_scored": float(prior_games["points_scored"].mean()),
        "avg_points_allowed": float(prior_games["points_allowed"].mean()),
        "rest_days": rest_days,
        "back_to_back": int(rest_days == 1),
    }


def _prefix_features(features: dict[str, float | int], prefix: str) -> dict[str, float | int]:
    return {f"{prefix}_{column}": value for column, value in features.items()}


def _output_feature_columns(feature_columns: list[str]) -> list[str]:
    return [
        *feature_columns,
        *(column for column in ELO_FEATURE_COLUMNS if column not in feature_columns),
    ]


def _needs_odds_features(feature_columns: list[str]) -> bool:
    return bool(set(ODDS_FEATURE_COLUMNS).intersection(feature_columns))


def build_future_feature_dataset(
    completed_games: pd.DataFrame,
    upcoming_games: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    upcoming_games = prepare_upcoming_games(upcoming_games)
    team_histories = _build_team_histories(completed_games)
    future_elo_features = build_future_elo_features(completed_games, upcoming_games)
    output_feature_columns = _output_feature_columns(feature_columns)
    rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, str]] = []

    for upcoming in upcoming_games.itertuples(index=False):
        game_id = str(upcoming.game_id)
        home_features = _features_for_team(
            team_histories=team_histories,
            team=upcoming.home_team,
            upcoming_date=upcoming.game_date,
        )
        away_features = _features_for_team(
            team_histories=team_histories,
            team=upcoming.away_team,
            upcoming_date=upcoming.game_date,
        )

        if home_features is None or away_features is None:
            skipped_rows.append(
                {
                    "game_id": game_id,
                    "reason": "missing prior completed team history",
                }
            )
            continue

        row = {
            "game_id": game_id,
            "game_date": upcoming.game_date,
            "home_team": upcoming.home_team,
            "away_team": upcoming.away_team,
            "season": upcoming.season,
            "status": upcoming.status,
            **_prefix_features(home_features, "home"),
            **_prefix_features(away_features, "away"),
            **future_elo_features.loc[game_id].to_dict(),
        }
        rows.append(row)

    future_features = pd.DataFrame(rows, columns=[*METADATA_COLUMNS, *output_feature_columns])
    if _needs_odds_features(output_feature_columns):
        future_features = impute_missing_odds_features(future_features)

    future_features = future_features.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    future_features.attrs["rows_skipped"] = len(skipped_rows)
    future_features.attrs["skipped_rows"] = skipped_rows
    return future_features


def save_future_features(
    completed_games_path: Path = ALL_GAMES_FILE,
    upcoming_games_path: Path = UPCOMING_GAMES_FILE,
    feature_columns_path: Path = FEATURE_COLUMNS_PATH,
    output_path: Path = FUTURE_FEATURES_FILE,
) -> pd.DataFrame:
    print(f"Reading completed games from {completed_games_path}")
    completed_games = load_all_games(completed_games_path)
    print(f"Completed games loaded: {len(completed_games)}")

    print(f"Reading upcoming games from {upcoming_games_path}")
    upcoming_games = load_upcoming_games(upcoming_games_path)
    print(f"Upcoming games loaded: {len(upcoming_games)}")

    feature_columns = load_feature_columns(feature_columns_path)
    future_features = build_future_feature_dataset(
        completed_games=completed_games,
        upcoming_games=upcoming_games,
        feature_columns=feature_columns,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    future_features.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    StorageService().save_file(output_path, "processed")

    rows_skipped = future_features.attrs["rows_skipped"]
    print(f"Future feature rows created: {len(future_features)}")
    print(f"Rows skipped: {rows_skipped}")
    if rows_skipped:
        print("Skipped row details:")
        print(pd.DataFrame(future_features.attrs["skipped_rows"]).to_string(index=False))
    print(f"Output path: {output_path}")
    print("\nSample rows:")
    print(future_features.head(10).to_string(index=False))

    return future_features


if __name__ == "__main__":
    save_future_features()
