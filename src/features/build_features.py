from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DATA_DIR  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402
from src.features.elo_features import ELO_FEATURE_COLUMNS, build_elo_features  # noqa: E402
from src.features.odds_features import (  # noqa: E402
    ODDS_FEATURE_COLUMNS,
    add_odds_features,
)
from src.features.rolling_features import (  # noqa: E402
    ALL_GAMES_FILE,
    build_rolling_features,
    build_team_game_history,
    load_all_games,
)
from src.predictions.prediction_store import PredictionStore  # noqa: E402


FEATURES_FILE = PROCESSED_DATA_DIR / "features_all_seasons.csv"
REST_DAY_CAP = 7
BASE_COLUMNS = [
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "home_points",
    "away_points",
    "season",
    "home_win",
]
REST_FEATURE_COLUMNS = ["rest_days", "back_to_back"]
FEATURE_COLUMNS = [
    "home_last_5_win_pct",
    "home_last_10_point_diff",
    "home_avg_points_scored",
    "home_avg_points_allowed",
    "away_last_5_win_pct",
    "away_last_10_point_diff",
    "away_avg_points_scored",
    "away_avg_points_allowed",
    "home_rest_days",
    "away_rest_days",
    "home_back_to_back",
    "away_back_to_back",
    *ELO_FEATURE_COLUMNS,
]
ODDS_ENHANCED_FEATURE_COLUMNS = [*FEATURE_COLUMNS, *ODDS_FEATURE_COLUMNS]


def build_rest_features(games: pd.DataFrame) -> pd.DataFrame:
    """Build pre-game rest features indexed by game_id and team."""
    team_games = build_team_game_history(games)
    team_games = team_games.sort_values(["team", "game_date", "game_id"]).copy()

    previous_game_date = team_games.groupby("team")["game_date"].shift(1)
    team_games["rest_days"] = (
        team_games["game_date"] - previous_game_date
    ).dt.days
    team_games["rest_days"] = team_games["rest_days"].clip(lower=0, upper=REST_DAY_CAP)
    team_games["back_to_back"] = (team_games["rest_days"] == 1).astype(int)

    return (
        team_games.loc[:, ["game_id", "team", *REST_FEATURE_COLUMNS]]
        .set_index(["game_id", "team"])
        .sort_index()
    )


def _prefix_feature_columns(features: pd.DataFrame, prefix: str) -> pd.DataFrame:
    return features.rename(columns={column: f"{prefix}_{column}" for column in features})


def _join_team_features(
    games: pd.DataFrame,
    team_features: pd.DataFrame,
    team_column: str,
    prefix: str,
) -> pd.DataFrame:
    lookup = _prefix_feature_columns(team_features, prefix).reset_index()

    return games.merge(
        lookup,
        left_on=["game_id", team_column],
        right_on=["game_id", "team"],
        how="left",
    ).drop(columns=["team"])


def build_feature_dataset(
    games: pd.DataFrame,
    odds_predictions: list[dict] | None = None,
    include_odds: bool = False,
) -> pd.DataFrame:
    games = games.loc[:, BASE_COLUMNS].copy()
    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")

    rolling_features = build_rolling_features(games)
    rest_features = build_rest_features(games)
    elo_features = build_elo_features(games)
    team_features = rolling_features.join(rest_features, how="left")

    features = _join_team_features(
        games=games,
        team_features=team_features,
        team_column="home_team",
        prefix="home",
    )
    features = _join_team_features(
        games=features,
        team_features=team_features,
        team_column="away_team",
        prefix="away",
    )
    features = features.merge(
        elo_features.reset_index(),
        on="game_id",
        how="left",
    )

    if include_odds:
        features = add_odds_features(features, odds_predictions)

    features = features.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    rows_before_drop = len(features)
    features = features.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    rows_dropped = rows_before_drop - len(features)

    features["home_points"] = features["home_points"].astype("int64")
    features["away_points"] = features["away_points"].astype("int64")
    features["home_win"] = features["home_win"].astype("int64")
    features["home_rest_days"] = features["home_rest_days"].astype("int64")
    features["away_rest_days"] = features["away_rest_days"].astype("int64")
    features["home_back_to_back"] = features["home_back_to_back"].astype("int64")
    features["away_back_to_back"] = features["away_back_to_back"].astype("int64")

    features.attrs["rows_dropped"] = rows_dropped
    return features


def _load_snapshot_forward_odds_predictions() -> list[dict]:
    try:
        predictions, _ = PredictionStore().load_past()
    except FileNotFoundError:
        return []
    return predictions


def save_feature_dataset(
    input_path: Path = ALL_GAMES_FILE,
    output_path: Path = FEATURES_FILE,
    include_odds: bool = False,
) -> pd.DataFrame:
    print(f"Reading all games from {input_path}")
    games = load_all_games(input_path)
    print(f"Input shape: {games.shape}")

    odds_predictions = (
        _load_snapshot_forward_odds_predictions() if include_odds else None
    )
    features = build_feature_dataset(
        games,
        odds_predictions=odds_predictions,
        include_odds=include_odds,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    StorageService().save_file(output_path, "processed")

    seasons = sorted(features["season"].unique())
    min_date = features["game_date"].min().date()
    max_date = features["game_date"].max().date()
    rows_dropped = features.attrs["rows_dropped"]

    print(f"Input rows: {len(games)}")
    print(f"Output rows: {len(features)}")
    print(f"Rows dropped: {rows_dropped}")
    if include_odds:
        odds_coverage = features.attrs.get("odds_coverage", {})
        print(
            "Odds coverage: "
            f"{odds_coverage.get('odds_available_rows', 0)} / "
            f"{odds_coverage.get('total_rows', len(features))} "
            f"({odds_coverage.get('odds_coverage', 0):.2%})"
        )
    print(f"Seasons included: {', '.join(seasons)}")
    print(f"Date range: {min_date} to {max_date}")
    print(f"Output path: {output_path}")
    print(f"Saved feature dataset to {output_path}")
    print("\nSample output:")
    print(features.head(10).to_string(index=False))

    return features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build historical BetSki feature dataset."
    )
    parser.add_argument(
        "--include-odds",
        action="store_true",
        help="Append snapshot-forward odds features when preserved odds exist.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    save_feature_dataset(include_odds=args.include_odds)
