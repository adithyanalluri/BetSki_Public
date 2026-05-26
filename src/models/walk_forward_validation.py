from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR, CALIBRATED_MODEL_PATH, FEATURE_COLUMNS_PATH, MODEL_PATH  # noqa: E402
from src.features.odds_features import summarize_odds_coverage  # noqa: E402
from src.models.logistic_tuning import (  # noqa: E402
    MAX_ITER,
    build_logistic_model,
    calibrate_model,
    fit_with_convergence_status,
)
from src.models.train_calibrated_model import (  # noqa: E402
    CALIBRATION_METHOD,
    FEATURES_FILE,
    evaluate_model_on_split,
)
from src.models.train_model import (  # noqa: E402
    BASELINE_FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_feature_dataset,
)


EXPERIMENTS_DIR = ARTIFACTS_DIR / "experiments"
WALK_FORWARD_VALIDATION_PATH = EXPERIMENTS_DIR / "walk_forward_validation.json"
CALIBRATION_FRACTION = 0.20
MIN_TRAIN_SEASONS = 2
MIN_WINDOWS_FOR_PROMOTION = 3
ACCURACY_DROP_TOLERANCE = 0.01
BASELINE_PARAMS = {
    "C": 1.0,
    "penalty": "l2",
    "solver": "lbfgs",
    "class_weight": None,
    "max_iter": MAX_ITER,
}
TUNED_PARAMS = {
    "C": 10.0,
    "penalty": "l2",
    "solver": "liblinear",
    "class_weight": None,
    "max_iter": MAX_ITER,
}


def generate_walk_forward_windows(
    games: pd.DataFrame,
    min_train_seasons: int = MIN_TRAIN_SEASONS,
) -> list[dict[str, object]]:
    seasons = sorted(games["season"].astype(str).unique().tolist())
    if len(seasons) <= min_train_seasons:
        raise ValueError("Not enough seasons for walk-forward validation.")

    sorted_games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    windows = []
    for index in range(min_train_seasons, len(seasons)):
        train_seasons = seasons[:index]
        test_season = seasons[index]
        train_pool = sorted_games.loc[
            sorted_games["season"].astype(str).isin(train_seasons)
        ].copy()
        test = sorted_games.loc[
            sorted_games["season"].astype(str) == test_season
        ].copy()
        train, calibration = split_train_calibration(train_pool)
        _validate_window_order(train, calibration, test)
        windows.append(
            {
                "window_id": f"test_{test_season}",
                "train_seasons": train_seasons,
                "test_season": test_season,
                "train": train,
                "calibration": calibration,
                "test": test,
            }
        )
    return windows


def split_train_calibration(
    train_pool: pd.DataFrame,
    calibration_fraction: float = CALIBRATION_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if calibration_fraction <= 0 or calibration_fraction >= 1:
        raise ValueError("Calibration fraction must be between 0 and 1.")

    sorted_pool = train_pool.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    split_index = _whole_date_boundary_index(
        sorted_pool,
        int(len(sorted_pool) * (1 - calibration_fraction)),
    )
    train = sorted_pool.iloc[:split_index].copy()
    calibration = sorted_pool.iloc[split_index:].copy()
    if train.empty or calibration.empty:
        raise ValueError("Walk-forward train/calibration split produced an empty set.")
    _validate_target_classes(train, "train")
    _validate_target_classes(calibration, "calibration")
    return train, calibration


def evaluate_walk_forward_promotion_gate(
    aggregate: dict[str, Any],
    window_count: int,
    leakage_controls_passed: bool = True,
    min_windows: int = MIN_WINDOWS_FOR_PROMOTION,
    accuracy_drop_tolerance: float = ACCURACY_DROP_TOLERANCE,
) -> dict[str, object]:
    average_deltas = aggregate["average_deltas_tuned_minus_baseline"]
    probability_improved = (
        float(average_deltas["log_loss"]) < 0
        or float(average_deltas["brier_score"]) < 0
    )
    accuracy_ok = float(average_deltas["accuracy"]) >= -accuracy_drop_tolerance
    enough_windows = window_count >= min_windows
    wins_more_windows = (
        int(aggregate["tuned_windows_won"]) > int(aggregate["baseline_windows_won"])
    )
    eligible = (
        probability_improved
        and wins_more_windows
        and accuracy_ok
        and leakage_controls_passed
        and enough_windows
    )

    reasons = []
    if not probability_improved:
        reasons.append("no_average_probability_metric_improvement")
    if not wins_more_windows:
        reasons.append("tuned_did_not_win_more_windows")
    if not accuracy_ok:
        reasons.append("average_accuracy_drop_exceeds_tolerance")
    if not leakage_controls_passed:
        reasons.append("leakage_controls_failed")
    if not enough_windows:
        reasons.append("not_enough_windows")
    if eligible:
        reasons.append("passes_conservative_walk_forward_gate")

    return {
        "eligible": bool(eligible),
        "recommendation": (
            "candidate_for_review_do_not_auto_promote" if eligible else "do_not_promote"
        ),
        "probability_metric_improved": bool(probability_improved),
        "tuned_wins_more_windows": bool(wins_more_windows),
        "accuracy_within_tolerance": bool(accuracy_ok),
        "accuracy_drop_tolerance": float(accuracy_drop_tolerance),
        "leakage_controls_passed": bool(leakage_controls_passed),
        "enough_windows": bool(enough_windows),
        "minimum_windows": int(min_windows),
        "reasons": reasons,
    }


def run_walk_forward_validation(
    input_path: Path = FEATURES_FILE,
    feature_columns: list[str] | None = None,
) -> dict[str, object]:
    selected_feature_columns = feature_columns or list(BASELINE_FEATURE_COLUMNS)
    games = load_feature_dataset(input_path, feature_columns=selected_feature_columns)
    windows = generate_walk_forward_windows(games)
    window_results = [
        evaluate_window(window, selected_feature_columns) for window in windows
    ]
    aggregate = aggregate_window_results(window_results)
    promotion_gate = evaluate_walk_forward_promotion_gate(
        aggregate,
        window_count=len(window_results),
    )
    return {
        "input_path": str(input_path),
        "target_column": TARGET_COLUMN,
        "feature_set": "baseline",
        "feature_columns": selected_feature_columns,
        "odds_coverage": summarize_odds_coverage(games),
        "validation_strategy": "expanding_walk_forward_by_season",
        "calibration_method": CALIBRATION_METHOD,
        "calibration_fraction": CALIBRATION_FRACTION,
        "minimum_train_seasons": MIN_TRAIN_SEASONS,
        "baseline_model": {
            "model_name": "logistic_regression_calibrated_baseline",
            "hyperparameters": BASELINE_PARAMS,
        },
        "tuned_model": {
            "model_name": "tuned_logistic_regression_sigmoid",
            "hyperparameters": TUNED_PARAMS,
        },
        "windows": window_results,
        "aggregate": aggregate,
        "promotion_gate": promotion_gate,
        "artifacts": {
            "walk_forward_validation_path": str(WALK_FORWARD_VALIDATION_PATH),
            "production_model_path": str(MODEL_PATH),
            "production_calibrated_model_path": str(CALIBRATED_MODEL_PATH),
            "production_feature_columns_path": str(FEATURE_COLUMNS_PATH),
        },
        "leakage_controls": [
            "Each test window contains one season after all training seasons.",
            "Raw models are fit only on pre-test historical rows.",
            "Calibrators are fit only on the latest chronological slice of pre-test rows.",
            "No test-season rows are used for training, tuning, or calibration.",
            "Only baseline feature columns are used; odds coverage is reported but ignored.",
        ],
    }


def evaluate_window(
    window: dict[str, object],
    feature_columns: list[str],
) -> dict[str, object]:
    train = window["train"]
    calibration = window["calibration"]
    test = window["test"]

    baseline_metrics, baseline_converged = _fit_calibrated_metrics(
        BASELINE_PARAMS,
        train,
        calibration,
        test,
        feature_columns,
    )
    tuned_metrics, tuned_converged = _fit_calibrated_metrics(
        TUNED_PARAMS,
        train,
        calibration,
        test,
        feature_columns,
    )
    deltas = {
        metric: float(tuned_metrics[metric] - baseline_metrics[metric])
        for metric in ["accuracy", "brier_score", "log_loss"]
    }
    winner = _window_winner(deltas)
    train_pool_rows = int(len(train) + len(calibration))
    return {
        "window_id": window["window_id"],
        "train_seasons": window["train_seasons"],
        "test_season": window["test_season"],
        "train_date_range": _date_range(pd.concat([train, calibration])),
        "calibration_date_range": _date_range(calibration),
        "test_date_range": _date_range(test),
        "train_rows": train_pool_rows,
        "raw_train_rows": int(len(train)),
        "calibration_rows": int(len(calibration)),
        "test_rows": int(len(test)),
        "baseline": baseline_metrics,
        "tuned": tuned_metrics,
        "deltas_tuned_minus_baseline": deltas,
        "winner": winner,
        "convergence": {
            "baseline_converged_cleanly": bool(baseline_converged),
            "tuned_converged_cleanly": bool(tuned_converged),
        },
    }


def aggregate_window_results(windows: list[dict[str, object]]) -> dict[str, object]:
    if not windows:
        raise ValueError("Cannot aggregate empty walk-forward results.")

    baseline_average = _average_metrics([window["baseline"] for window in windows])
    tuned_average = _average_metrics([window["tuned"] for window in windows])
    average_deltas = {
        metric: float(tuned_average[metric] - baseline_average[metric])
        for metric in ["accuracy", "brier_score", "log_loss"]
    }
    return {
        "window_count": int(len(windows)),
        "average_baseline_metrics": baseline_average,
        "average_tuned_metrics": tuned_average,
        "average_deltas_tuned_minus_baseline": average_deltas,
        "tuned_windows_won": int(
            sum(window["winner"] == "tuned" for window in windows)
        ),
        "baseline_windows_won": int(
            sum(window["winner"] == "baseline" for window in windows)
        ),
        "tie_windows": int(sum(window["winner"] == "tie" for window in windows)),
    }


def save_walk_forward_results(
    payload: dict[str, object],
    output_path: Path = WALK_FORWARD_VALIDATION_PATH,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def format_walk_forward_summary(payload: dict[str, object]) -> str:
    rows = []
    for window in payload["windows"]:
        rows.append(
            {
                "window": window["window_id"],
                "winner": window["winner"],
                "baseline_log_loss": window["baseline"]["log_loss"],
                "tuned_log_loss": window["tuned"]["log_loss"],
                "baseline_brier": window["baseline"]["brier_score"],
                "tuned_brier": window["tuned"]["brier_score"],
                "baseline_accuracy": window["baseline"]["accuracy"],
                "tuned_accuracy": window["tuned"]["accuracy"],
            }
        )
    table = pd.DataFrame(rows)
    aggregate = payload["aggregate"]
    gate = payload["promotion_gate"]
    lines = [
        "Walk-forward validation complete.",
        "",
        table.round(
            {
                "baseline_log_loss": 6,
                "tuned_log_loss": 6,
                "baseline_brier": 6,
                "tuned_brier": 6,
                "baseline_accuracy": 6,
                "tuned_accuracy": 6,
            }
        ).to_string(index=False),
        "",
        f"Windows tested: {aggregate['window_count']}",
        (
            "Average baseline: "
            f"accuracy={aggregate['average_baseline_metrics']['accuracy']:.6f}, "
            f"brier={aggregate['average_baseline_metrics']['brier_score']:.6f}, "
            f"log_loss={aggregate['average_baseline_metrics']['log_loss']:.6f}"
        ),
        (
            "Average tuned: "
            f"accuracy={aggregate['average_tuned_metrics']['accuracy']:.6f}, "
            f"brier={aggregate['average_tuned_metrics']['brier_score']:.6f}, "
            f"log_loss={aggregate['average_tuned_metrics']['log_loss']:.6f}"
        ),
        (
            "Window wins: "
            f"tuned={aggregate['tuned_windows_won']}, "
            f"baseline={aggregate['baseline_windows_won']}, "
            f"tie={aggregate['tie_windows']}"
        ),
        f"Promotion recommendation: {gate['recommendation']}",
    ]
    return "\n".join(lines)


def _fit_calibrated_metrics(
    params: dict[str, object],
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[dict[str, float], bool]:
    raw_model = build_logistic_model(params)
    raw_model, converged_cleanly, _ = fit_with_convergence_status(
        raw_model,
        train,
        feature_columns,
    )
    calibrated_model = calibrate_model(
        raw_model,
        calibration,
        feature_columns,
        CALIBRATION_METHOD,
    )
    evaluation = evaluate_model_on_split(
        calibrated_model,
        test,
        feature_columns=feature_columns,
    )
    return evaluation["metrics"], converged_cleanly


def _window_winner(deltas: dict[str, float]) -> str:
    tuned_probability_win = deltas["log_loss"] < 0 or deltas["brier_score"] < 0
    baseline_probability_win = deltas["log_loss"] > 0 and deltas["brier_score"] > 0
    if tuned_probability_win:
        return "tuned"
    if baseline_probability_win:
        return "baseline"
    return "tie"


def _average_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        metric: float(sum(row[metric] for row in rows) / len(rows))
        for metric in ["accuracy", "brier_score", "log_loss"]
    }


def _date_range(frame: pd.DataFrame) -> dict[str, str]:
    return {
        "start": frame["game_date"].min().date().isoformat(),
        "end": frame["game_date"].max().date().isoformat(),
    }


def _whole_date_boundary_index(games: pd.DataFrame, target_index: int) -> int:
    if target_index <= 0:
        return 0
    if target_index >= len(games):
        return len(games)

    dates = pd.Index(games["game_date"])
    boundary_date = dates[target_index - 1]
    return int(dates.searchsorted(boundary_date, side="right"))


def _validate_window_order(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    if train["game_date"].max() >= calibration["game_date"].min():
        raise ValueError("Train and calibration windows overlap.")
    if calibration["game_date"].max() >= test["game_date"].min():
        raise ValueError("Calibration and test windows overlap.")

    all_ids = pd.concat(
        [train["game_id"], calibration["game_id"], test["game_id"]],
        ignore_index=True,
    )
    if all_ids.duplicated().any():
        raise ValueError("Walk-forward window contains duplicate game_id values.")


def _validate_target_classes(split: pd.DataFrame, split_name: str) -> None:
    classes = set(split[TARGET_COLUMN].astype(int).unique())
    if classes != {0, 1}:
        raise ValueError(
            f"{split_name} split must contain both target classes; found {classes}."
        )
