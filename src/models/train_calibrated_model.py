from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR, CALIBRATED_MODEL_PATH, PROCESSED_DATA_DIR  # noqa: E402
from src.models.train_model import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    feature_columns_for_set,
    load_feature_dataset,
)


FEATURES_FILE = PROCESSED_DATA_DIR / "features_all_seasons.csv"
CALIBRATION_METRICS_PATH = ARTIFACTS_DIR / "calibration_metrics.json"
ODDS_ENHANCED_CALIBRATED_MODEL_PATH = ARTIFACTS_DIR / "odds_enhanced_calibrated_model.pkl"
ODDS_ENHANCED_CALIBRATION_METRICS_PATH = (
    ARTIFACTS_DIR / "odds_enhanced_calibration_metrics.json"
)
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20
TEST_FRACTION = 0.20
CALIBRATION_METHOD = "sigmoid"
PROBABILITY_BINS = np.linspace(0.0, 1.0, 11)
RANDOM_STATE = 42


def split_train_validation_test(
    games: pd.DataFrame,
    train_fraction: float = TRAIN_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split already sorted games into chronological train/validation/test sets."""
    if train_fraction <= 0 or validation_fraction <= 0:
        raise ValueError("Train and validation fractions must be positive.")

    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave room for test rows.")

    sorted_games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    train_end = _whole_date_boundary_index(
        sorted_games,
        int(len(sorted_games) * train_fraction),
    )
    validation_end = _whole_date_boundary_index(
        sorted_games,
        int(len(sorted_games) * (train_fraction + validation_fraction)),
    )

    train = sorted_games.iloc[:train_end].copy()
    validation = sorted_games.iloc[train_end:validation_end].copy()
    test = sorted_games.iloc[validation_end:].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("Chronological split produced an empty train/validation/test set.")

    _validate_split_order(train, validation, test)
    _validate_target_classes(train, "train")
    _validate_target_classes(validation, "validation")
    _validate_target_classes(test, "test")
    return train, validation, test


def build_raw_model() -> Pipeline:
    return Pipeline(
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
    )


def train_raw_model(
    train: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> Pipeline:
    feature_columns = feature_columns or FEATURE_COLUMNS
    model = build_raw_model()
    model.fit(train.loc[:, feature_columns], train[TARGET_COLUMN].astype(int))
    return model


def calibrate_model(
    raw_model: Pipeline,
    validation: pd.DataFrame,
    feature_columns: list[str] | None = None,
    method: str = CALIBRATION_METHOD,
) -> CalibratedClassifierCV:
    feature_columns = feature_columns or FEATURE_COLUMNS
    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(raw_model),
        method=method,
    )
    calibrator.fit(
        validation.loc[:, feature_columns],
        validation[TARGET_COLUMN].astype(int),
    )
    return calibrator


def evaluate_probabilities(
    y_true: pd.Series,
    y_probability: np.ndarray,
) -> dict[str, float]:
    y_true_int = y_true.astype(int)
    y_pred = (y_probability >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true_int, y_pred)),
        "log_loss": float(log_loss(y_true_int, y_probability)),
        "brier_score": float(brier_score_loss(y_true_int, y_probability)),
    }


def probability_bins(
    y_true: pd.Series,
    y_probability: np.ndarray,
    bins: np.ndarray = PROBABILITY_BINS,
) -> list[dict[str, float | int | None | str]]:
    frame = pd.DataFrame(
        {
            "actual": y_true.astype(int).to_numpy(),
            "probability": y_probability,
        }
    )
    frame["bin"] = pd.cut(
        frame["probability"],
        bins=bins,
        include_lowest=True,
        right=True,
    )

    rows = []
    for interval in frame["bin"].cat.categories:
        bucket = frame.loc[frame["bin"] == interval]
        rows.append(
            {
                "bin": str(interval),
                "count": int(len(bucket)),
                "avg_predicted_probability": (
                    None if bucket.empty else float(bucket["probability"].mean())
                ),
                "observed_home_win_rate": (
                    None if bucket.empty else float(bucket["actual"].mean())
                ),
            }
        )
    return rows


def evaluate_model_on_split(
    model: Any,
    split: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> dict[str, object]:
    feature_columns = feature_columns or FEATURE_COLUMNS
    y_true = split[TARGET_COLUMN].astype(int)
    positive_class_index = list(model.classes_).index(1)
    y_probability = model.predict_proba(split.loc[:, feature_columns])[
        :,
        positive_class_index,
    ]
    return {
        "metrics": evaluate_probabilities(y_true, y_probability),
        "probability_bins": probability_bins(y_true, y_probability),
    }


def build_metrics_payload(
    games: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    raw_test_evaluation: dict[str, object],
    calibrated_test_evaluation: dict[str, object],
    feature_columns: list[str] | None = None,
    feature_set: str = "baseline",
) -> dict[str, object]:
    feature_columns = feature_columns or FEATURE_COLUMNS
    raw_metrics = raw_test_evaluation["metrics"]
    calibrated_metrics = calibrated_test_evaluation["metrics"]
    return {
        "input_path": str(FEATURES_FILE),
        "target_column": TARGET_COLUMN,
        "feature_set": feature_set,
        "feature_columns": feature_columns,
        "model_type": "logistic_regression",
        "calibration_method": CALIBRATION_METHOD,
        "split_strategy": "chronological_train_validation_test",
        "split_fractions": {
            "train": TRAIN_FRACTION,
            "validation": VALIDATION_FRACTION,
            "test": TEST_FRACTION,
        },
        "total_rows": int(len(games)),
        "seasons_included": sorted(games["season"].unique().tolist()),
        "splits": {
            "train": _split_summary(train),
            "validation": _split_summary(validation),
            "test": _split_summary(test),
        },
        "leakage_controls": [
            "Rows are sorted by game_date and game_id before splitting.",
            "Raw model is fit only on train rows.",
            "Calibrator is fit only on validation rows using FrozenEstimator.",
            "Raw vs calibrated metrics are reported only on test rows.",
        ],
        "test_evaluation": {
            "raw": raw_test_evaluation,
            "calibrated": calibrated_test_evaluation,
            "delta_calibrated_minus_raw": {
                "accuracy": float(
                    calibrated_metrics["accuracy"] - raw_metrics["accuracy"]
                ),
                "log_loss": float(
                    calibrated_metrics["log_loss"] - raw_metrics["log_loss"]
                ),
                "brier_score": float(
                    calibrated_metrics["brier_score"] - raw_metrics["brier_score"]
                ),
            },
            "calibration_improved": {
                "log_loss": bool(
                    calibrated_metrics["log_loss"] < raw_metrics["log_loss"]
                ),
                "brier_score": bool(
                    calibrated_metrics["brier_score"] < raw_metrics["brier_score"]
                ),
            },
        },
        "artifacts": {
            "calibrated_model_path": str(
                ODDS_ENHANCED_CALIBRATED_MODEL_PATH
                if feature_set == "odds-enhanced"
                else CALIBRATED_MODEL_PATH
            ),
            "metrics_path": str(
                ODDS_ENHANCED_CALIBRATION_METRICS_PATH
                if feature_set == "odds-enhanced"
                else CALIBRATION_METRICS_PATH
            ),
        },
    }


def save_calibration_artifacts(
    calibrated_model: CalibratedClassifierCV,
    metrics_payload: dict[str, object],
    model_path: Path = CALIBRATED_MODEL_PATH,
    metrics_path: Path = CALIBRATION_METRICS_PATH,
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_model, model_path)
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2)


def run_calibration_pipeline(feature_set: str = "baseline") -> dict[str, object]:
    feature_columns = feature_columns_for_set(feature_set)
    games = load_feature_dataset(
        FEATURES_FILE,
        feature_columns=feature_columns,
    )
    train, validation, test = split_train_validation_test(games)

    raw_model = train_raw_model(train, feature_columns=feature_columns)
    calibrated_model = calibrate_model(
        raw_model,
        validation,
        feature_columns=feature_columns,
    )

    raw_test_evaluation = evaluate_model_on_split(
        raw_model,
        test,
        feature_columns=feature_columns,
    )
    calibrated_test_evaluation = evaluate_model_on_split(
        calibrated_model,
        test,
        feature_columns=feature_columns,
    )
    metrics_payload = build_metrics_payload(
        games=games,
        train=train,
        validation=validation,
        test=test,
        raw_test_evaluation=raw_test_evaluation,
        calibrated_test_evaluation=calibrated_test_evaluation,
        feature_columns=feature_columns,
        feature_set=feature_set,
    )
    if feature_set == "odds-enhanced":
        save_calibration_artifacts(
            calibrated_model,
            metrics_payload,
            model_path=ODDS_ENHANCED_CALIBRATED_MODEL_PATH,
            metrics_path=ODDS_ENHANCED_CALIBRATION_METRICS_PATH,
        )
    else:
        save_calibration_artifacts(calibrated_model, metrics_payload)
    return metrics_payload


def _validate_split_order(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    train_max = train["game_date"].max()
    validation_min = validation["game_date"].min()
    validation_max = validation["game_date"].max()
    test_min = test["game_date"].min()
    if train_max >= validation_min or validation_max >= test_min:
        raise ValueError("Chronological split order is invalid.")

    all_ids = pd.concat(
        [train["game_id"], validation["game_id"], test["game_id"]],
        ignore_index=True,
    )
    if all_ids.duplicated().any():
        raise ValueError("Chronological splits contain duplicate game_id values.")


def _whole_date_boundary_index(games: pd.DataFrame, target_index: int) -> int:
    if target_index <= 0:
        return 0
    if target_index >= len(games):
        return len(games)

    dates = pd.Index(games["game_date"])
    boundary_date = dates[target_index - 1]
    return int(dates.searchsorted(boundary_date, side="right"))


def _validate_target_classes(split: pd.DataFrame, split_name: str) -> None:
    classes = set(split[TARGET_COLUMN].astype(int).unique())
    if classes != {0, 1}:
        raise ValueError(
            f"{split_name} split must contain both target classes; found {classes}."
        )


def _date_range(frame: pd.DataFrame) -> dict[str, str]:
    return {
        "start": frame["game_date"].min().date().isoformat(),
        "end": frame["game_date"].max().date().isoformat(),
    }


def _split_summary(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": int(len(frame)),
        "date_range": _date_range(frame),
        "home_win_rate": float(frame[TARGET_COLUMN].astype(int).mean()),
    }


def _format_metrics(metrics: dict[str, float]) -> str:
    return (
        f"accuracy={metrics['accuracy']:.6f}, "
        f"log_loss={metrics['log_loss']:.6f}, "
        f"brier_score={metrics['brier_score']:.6f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train calibrated BetSki model.")
    parser.add_argument(
        "--feature-set",
        choices=["baseline", "odds-enhanced"],
        default="baseline",
    )
    return parser.parse_args()


def main(feature_set: str | None = None) -> None:
    selected_feature_set = feature_set or parse_args().feature_set
    payload = run_calibration_pipeline(feature_set=selected_feature_set)
    test_evaluation = payload["test_evaluation"]
    raw_metrics = test_evaluation["raw"]["metrics"]
    calibrated_metrics = test_evaluation["calibrated"]["metrics"]

    print("Time-series calibration complete.")
    for split_name, split in payload["splits"].items():
        date_range = split["date_range"]
        print(
            f"{split_name}: {split['rows']} games, "
            f"{date_range['start']} to {date_range['end']}"
        )
    print(f"Raw test metrics: {_format_metrics(raw_metrics)}")
    print(f"Calibrated test metrics: {_format_metrics(calibrated_metrics)}")
    model_path = (
        ODDS_ENHANCED_CALIBRATED_MODEL_PATH
        if selected_feature_set == "odds-enhanced"
        else CALIBRATED_MODEL_PATH
    )
    metrics_path = (
        ODDS_ENHANCED_CALIBRATION_METRICS_PATH
        if selected_feature_set == "odds-enhanced"
        else CALIBRATION_METRICS_PATH
    )
    print(f"Feature set: {selected_feature_set}")
    print(f"Saved calibrated model to {model_path}")
    print(f"Saved calibration metrics to {metrics_path}")


if __name__ == "__main__":
    main()
