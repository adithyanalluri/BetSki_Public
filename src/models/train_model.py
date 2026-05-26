from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR, FEATURE_COLUMNS_PATH, MODEL_PATH, PROCESSED_DATA_DIR  # noqa: E402
from src.features.elo_features import ELO_FEATURE_COLUMNS  # noqa: E402
from src.features.odds_features import (  # noqa: E402
    ODDS_FEATURE_COLUMNS,
    impute_missing_odds_features,
    summarize_odds_coverage,
)
from src.models.evaluate_model import evaluate_classifier, format_metrics_table  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402


FEATURES_FILE = PROCESSED_DATA_DIR / "features_all_seasons.csv"
MODEL_METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
ODDS_ENHANCED_MODEL_PATH = ARTIFACTS_DIR / "odds_enhanced_model.pkl"
ODDS_ENHANCED_FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "odds_enhanced_feature_columns.json"
ODDS_ENHANCED_MODEL_METRICS_PATH = ARTIFACTS_DIR / "odds_enhanced_model_metrics.json"
TARGET_COLUMN = "home_win"
BASELINE_FEATURE_COLUMNS = [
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
FEATURE_COLUMNS = BASELINE_FEATURE_COLUMNS
ODDS_ENHANCED_FEATURE_COLUMNS = [*BASELINE_FEATURE_COLUMNS, *ODDS_FEATURE_COLUMNS]
RANDOM_STATE = 42
TRAIN_FRACTION = 0.80
MIN_ODDS_TRAINING_ROWS = 500
MIN_ODDS_TRAINING_COVERAGE = 0.25


def feature_columns_for_set(feature_set: str = "baseline") -> list[str]:
    if feature_set == "baseline":
        return list(BASELINE_FEATURE_COLUMNS)
    if feature_set == "odds-enhanced":
        return list(ODDS_ENHANCED_FEATURE_COLUMNS)
    raise ValueError("feature_set must be 'baseline' or 'odds-enhanced'.")


def should_use_odds_features(
    games: pd.DataFrame,
    min_rows: int = MIN_ODDS_TRAINING_ROWS,
    min_coverage: float = MIN_ODDS_TRAINING_COVERAGE,
) -> bool:
    coverage = summarize_odds_coverage(games)
    return (
        coverage["odds_available_rows"] >= min_rows
        and coverage["odds_coverage"] >= min_coverage
    )


def prepare_feature_dataset(
    games: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load and validate the feature dataset."""
    feature_columns = feature_columns or FEATURE_COLUMNS
    games = games.copy()

    required_columns = {
        "game_id",
        "game_date",
        "season",
        TARGET_COLUMN,
        *[
            column
            for column in feature_columns
            if column not in ODDS_FEATURE_COLUMNS
        ],
    }
    missing_columns = required_columns.difference(games.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Feature dataset is missing required columns: {missing}")

    for column in feature_columns:
        if column in ODDS_FEATURE_COLUMNS and column not in games.columns:
            games[column] = pd.NA

    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")
    games[TARGET_COLUMN] = pd.to_numeric(games[TARGET_COLUMN], errors="coerce")

    for column in feature_columns:
        games[column] = pd.to_numeric(games[column], errors="coerce")

    if set(ODDS_FEATURE_COLUMNS).intersection(feature_columns):
        games = impute_missing_odds_features(games)

    if games.loc[:, ["game_date", TARGET_COLUMN, *feature_columns]].isna().any().any():
        missing_counts = (
            games.loc[:, ["game_date", TARGET_COLUMN, *feature_columns]]
            .isna()
            .sum()
        )
        missing_counts = missing_counts[missing_counts > 0]
        raise ValueError(
            "Feature dataset contains missing model values:\n"
            f"{missing_counts.to_string()}"
        )

    invalid_target = ~games[TARGET_COLUMN].isin([0, 1])
    if invalid_target.any():
        raise ValueError(f"Found {invalid_target.sum()} rows with invalid {TARGET_COLUMN}.")

    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def load_feature_dataset(
    input_path: Path = FEATURES_FILE,
    feature_columns: list[str] | None = None,
    feature_set: str = "baseline",
) -> pd.DataFrame:
    input_path = StorageService().load_file(str(input_path), "processed")
    games = pd.read_csv(input_path, dtype={"game_id": str})
    selected_feature_columns = feature_columns or feature_columns_for_set(feature_set)
    return prepare_feature_dataset(
        games,
        feature_columns=selected_feature_columns,
    )


def split_train_test(games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(games) * TRAIN_FRACTION)
    if split_index <= 0 or split_index >= len(games):
        raise ValueError("Train/test split produced an empty train or test set.")

    train = games.iloc[:split_index]
    test = games.iloc[split_index:]
    return train, test


def build_models() -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1_000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_and_evaluate_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[str, object, dict[str, dict[str, float]]]:
    models = build_models()
    metrics_by_model: dict[str, dict[str, float]] = {}

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        metrics_by_model[model_name] = evaluate_classifier(model, x_test, y_test)

    best_model_name = min(
        metrics_by_model,
        key=lambda model_name: metrics_by_model[model_name]["log_loss"],
    )

    return best_model_name, models[best_model_name], metrics_by_model


def save_artifacts(
    model: object,
    metrics_payload: dict[str, object],
    feature_columns: list[str] | None = None,
    model_path: Path = MODEL_PATH,
    feature_columns_path: Path = FEATURE_COLUMNS_PATH,
    model_metrics_path: Path = MODEL_METRICS_PATH,
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    storage = StorageService()
    joblib.dump(model, model_path)
    storage.save_file(model_path, "artifacts")

    feature_columns = feature_columns or FEATURE_COLUMNS
    with feature_columns_path.open("w", encoding="utf-8") as file:
        json.dump(feature_columns, file, indent=2)
    storage.save_file(feature_columns_path, "artifacts")

    with model_metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2)
    storage.save_file(model_metrics_path, "artifacts")


def _date_range(frame: pd.DataFrame) -> dict[str, str]:
    return {
        "start": frame["game_date"].min().date().isoformat(),
        "end": frame["game_date"].max().date().isoformat(),
    }


def _build_metrics_payload(
    games: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    selected_model: str,
    metrics_by_model: dict[str, dict[str, float]],
    feature_columns: list[str],
    feature_set: str,
) -> dict[str, object]:
    return {
        "input_path": str(FEATURES_FILE),
        "target_column": TARGET_COLUMN,
        "feature_set": feature_set,
        "feature_columns": feature_columns,
        "odds_coverage": summarize_odds_coverage(games),
        "train_fraction": TRAIN_FRACTION,
        "total_rows": int(len(games)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "seasons_included": sorted(games["season"].unique().tolist()),
        "train_date_range": _date_range(train),
        "test_date_range": _date_range(test),
        "selected_model": selected_model,
        "selection_metric": "log_loss",
        "metrics_by_model": metrics_by_model,
    }


def _resolve_feature_set(requested_feature_set: str, games: pd.DataFrame) -> str:
    if requested_feature_set in {"baseline", "odds-enhanced"}:
        return requested_feature_set
    if requested_feature_set == "auto":
        return "odds-enhanced" if should_use_odds_features(games) else "baseline"
    raise ValueError("feature set must be baseline, odds-enhanced, or auto.")


def _artifact_paths_for_feature_set(feature_set: str) -> dict[str, Path]:
    if feature_set == "odds-enhanced":
        return {
            "model_path": ODDS_ENHANCED_MODEL_PATH,
            "feature_columns_path": ODDS_ENHANCED_FEATURE_COLUMNS_PATH,
            "model_metrics_path": ODDS_ENHANCED_MODEL_METRICS_PATH,
        }
    return {
        "model_path": MODEL_PATH,
        "feature_columns_path": FEATURE_COLUMNS_PATH,
        "model_metrics_path": MODEL_METRICS_PATH,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BetSki model artifacts.")
    parser.add_argument(
        "--feature-set",
        choices=["baseline", "odds-enhanced", "auto"],
        default="baseline",
        help=(
            "Feature set to train. Defaults to baseline; auto only uses odds "
            "features when coverage passes the safety threshold."
        ),
    )
    return parser.parse_args()


def main(feature_set: str | None = None) -> None:
    requested_feature_set = feature_set or parse_args().feature_set
    print(f"Reading feature dataset from {FEATURES_FILE}")
    baseline_games = load_feature_dataset(feature_set="baseline")
    selected_feature_set = _resolve_feature_set(requested_feature_set, baseline_games)
    feature_columns = feature_columns_for_set(selected_feature_set)
    games = load_feature_dataset(feature_columns=feature_columns)
    odds_coverage = summarize_odds_coverage(games)

    train, test = split_train_test(games)
    x_train = train.loc[:, feature_columns]
    y_train = train[TARGET_COLUMN].astype(int)
    x_test = test.loc[:, feature_columns]
    y_test = test[TARGET_COLUMN].astype(int)

    print(f"Feature set: {selected_feature_set}")
    print(
        "Odds coverage: "
        f"{odds_coverage['odds_available_rows']} / {odds_coverage['total_rows']} "
        f"({odds_coverage['odds_coverage']:.2%})"
    )
    print(f"Total rows: {len(games)}")
    print(f"Seasons included: {', '.join(sorted(games['season'].unique()))}")
    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(
        "Train date range: "
        f"{train['game_date'].min().date()} to {train['game_date'].max().date()}"
    )
    print(
        "Test date range: "
        f"{test['game_date'].min().date()} to {test['game_date'].max().date()}"
    )

    best_model_name, best_model, metrics_by_model = train_and_evaluate_models(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
    )

    print("\nModel metrics:")
    print(format_metrics_table(metrics_by_model))
    print(f"\nSelected best model: {best_model_name}")

    metrics_payload = _build_metrics_payload(
        games=games,
        train=train,
        test=test,
        selected_model=best_model_name,
        metrics_by_model=metrics_by_model,
        feature_columns=feature_columns,
        feature_set=selected_feature_set,
    )
    artifact_paths = _artifact_paths_for_feature_set(selected_feature_set)
    save_artifacts(
        best_model,
        metrics_payload,
        feature_columns=feature_columns,
        **artifact_paths,
    )
    print(f"Saved model artifact to {artifact_paths['model_path']}")
    print(f"Saved feature columns to {artifact_paths['feature_columns_path']}")
    print(f"Saved model metrics to {artifact_paths['model_metrics_path']}")


if __name__ == "__main__":
    main()
