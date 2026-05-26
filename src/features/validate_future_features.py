from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FEATURE_COLUMNS_PATH, PROCESSED_DATA_DIR  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402


FUTURE_FEATURES_FILE = PROCESSED_DATA_DIR / "future_features.csv"
METADATA_COLUMNS = [
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "season",
    "status",
]
REST_COLUMNS = ["home_rest_days", "away_rest_days"]
BACK_TO_BACK_COLUMNS = ["home_back_to_back", "away_back_to_back"]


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


def validate_future_features(
    input_path: Path = FUTURE_FEATURES_FILE,
    feature_columns_path: Path = FEATURE_COLUMNS_PATH,
) -> None:
    input_path = StorageService().load_file(str(input_path), "processed")
    print(f"Validating future feature dataset: {input_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"future_features.csv does not exist: {input_path}")

    feature_columns = load_feature_columns(feature_columns_path)
    required_columns = [*METADATA_COLUMNS, *feature_columns]

    future_features = pd.read_csv(input_path, dtype={"game_id": str})
    missing_columns = set(required_columns).difference(future_features.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"future_features.csv is missing required columns: {missing}")

    future_features = future_features.loc[:, required_columns].copy()
    future_features["game_date"] = pd.to_datetime(
        future_features["game_date"],
        errors="coerce",
    )

    metadata_required = future_features[["game_id", "game_date", "home_team", "away_team"]]
    if metadata_required.isna().any().any():
        missing_counts = metadata_required.isna().sum()
        missing_counts = missing_counts[missing_counts > 0]
        raise ValueError(
            "future_features.csv contains missing metadata values:\n"
            f"{missing_counts.to_string()}"
        )

    for column in feature_columns:
        future_features[column] = pd.to_numeric(future_features[column], errors="coerce")

    if future_features[feature_columns].isna().any().any():
        missing_counts = future_features[feature_columns].isna().sum()
        missing_counts = missing_counts[missing_counts > 0]
        raise ValueError(
            "future_features.csv contains missing model feature values:\n"
            f"{missing_counts.to_string()}"
        )

    same_team_games = future_features[
        future_features["home_team"] == future_features["away_team"]
    ]
    if not same_team_games.empty:
        raise ValueError(
            f"Found {len(same_team_games)} rows where home_team equals away_team."
        )

    negative_rest = (future_features[REST_COLUMNS] < 0).any(axis=1)
    if negative_rest.any():
        raise ValueError(f"Found {negative_rest.sum()} rows with negative rest days.")

    for column in BACK_TO_BACK_COLUMNS:
        invalid_values = ~future_features[column].isin([0, 1])
        if invalid_values.any():
            raise ValueError(f"Found {invalid_values.sum()} rows with invalid {column}.")

    duplicate_game_ids = future_features["game_id"].duplicated().sum()
    if duplicate_game_ids:
        raise ValueError(f"Found {duplicate_game_ids} duplicate game_id rows.")

    print(f"Rows: {len(future_features)}")
    if not future_features.empty:
        print(
            "Date range: "
            f"{future_features['game_date'].min().date()} "
            f"to {future_features['game_date'].max().date()}"
        )
    print(f"Model feature columns validated: {len(feature_columns)}")
    print("Success: future_features.csv is valid.")


if __name__ == "__main__":
    validate_future_features()
