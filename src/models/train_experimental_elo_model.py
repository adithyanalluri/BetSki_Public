from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    ARTIFACTS_DIR,
    CALIBRATED_MODEL_PATH,
    FEATURE_COLUMNS_PATH,
)
from src.features.build_features import FEATURE_COLUMNS as ELO_FEATURE_COLUMNS  # noqa: E402
from src.features.build_features import build_feature_dataset  # noqa: E402
from src.features.rolling_features import ALL_GAMES_FILE, load_all_games  # noqa: E402
from src.models.train_calibrated_model import (  # noqa: E402
    CALIBRATION_METHOD,
    TARGET_COLUMN,
    build_raw_model,
    evaluate_probabilities,
    probability_bins,
    split_train_validation_test,
)


EXPERIMENTAL_MODEL_PATH = ARTIFACTS_DIR / "experimental_elo_calibrated_model.pkl"
EXPERIMENTAL_METRICS_PATH = ARTIFACTS_DIR / "experimental_elo_metrics.json"
EXPERIMENTAL_FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "experimental_elo_feature_columns.json"


def _load_feature_columns(path: Path = FEATURE_COLUMNS_PATH) -> list[str]:
    with path.open("r", encoding="utf-8") as file:
        feature_columns = json.load(file)

    if not isinstance(feature_columns, list) or not all(
        isinstance(column, str) for column in feature_columns
    ):
        raise ValueError(f"{path} must contain a list of feature column names.")

    return feature_columns


def _positive_class_probabilities(model: Any, frame: pd.DataFrame) -> pd.Series:
    positive_class_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(frame)[:, positive_class_index]
    return pd.Series(probabilities, index=frame.index)


def _evaluate_model(
    model: Any,
    split: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, object]:
    y_true = split[TARGET_COLUMN].astype(int)
    y_probability = _positive_class_probabilities(model, split.loc[:, feature_columns])
    return {
        "metrics": evaluate_probabilities(y_true, y_probability.to_numpy()),
        "probability_bins": probability_bins(y_true, y_probability.to_numpy()),
    }


def _train_experimental_model(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[Any, CalibratedClassifierCV]:
    raw_model = build_raw_model()
    raw_model.fit(train.loc[:, feature_columns], train[TARGET_COLUMN].astype(int))

    calibrated_model = CalibratedClassifierCV(
        estimator=FrozenEstimator(raw_model),
        method=CALIBRATION_METHOD,
    )
    calibrated_model.fit(
        validation.loc[:, feature_columns],
        validation[TARGET_COLUMN].astype(int),
    )
    return raw_model, calibrated_model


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


def _metric_delta(
    experimental_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
) -> dict[str, float]:
    return {
        "accuracy": float(experimental_metrics["accuracy"] - baseline_metrics["accuracy"]),
        "log_loss": float(experimental_metrics["log_loss"] - baseline_metrics["log_loss"]),
        "brier_score": float(
            experimental_metrics["brier_score"] - baseline_metrics["brier_score"]
        ),
    }


def _improvement_flags(delta: dict[str, float]) -> dict[str, bool]:
    return {
        "accuracy": delta["accuracy"] > 0,
        "log_loss": delta["log_loss"] < 0,
        "brier_score": delta["brier_score"] < 0,
    }


def _promotion_recommendation(improvements: dict[str, bool]) -> str:
    if improvements["log_loss"] and improvements["brier_score"]:
        if improvements["accuracy"]:
            return "candidate_for_promotion_after_review"
        return "candidate_if_calibration_is_prioritized"
    return "do_not_promote_yet"


def build_experimental_payload() -> tuple[CalibratedClassifierCV, dict[str, object]]:
    completed_games = load_all_games(ALL_GAMES_FILE)
    features = build_feature_dataset(completed_games)
    train, validation, test = split_train_validation_test(features)

    baseline_feature_columns = _load_feature_columns()
    missing_baseline_columns = set(baseline_feature_columns).difference(test.columns)
    if missing_baseline_columns:
        missing = ", ".join(sorted(missing_baseline_columns))
        raise ValueError(f"Test split is missing baseline columns: {missing}")

    baseline_model = joblib.load(CALIBRATED_MODEL_PATH)
    baseline_test_evaluation = _evaluate_model(
        model=baseline_model,
        split=test,
        feature_columns=baseline_feature_columns,
    )

    raw_model, calibrated_model = _train_experimental_model(
        train=train,
        validation=validation,
        feature_columns=ELO_FEATURE_COLUMNS,
    )
    raw_test_evaluation = _evaluate_model(
        model=raw_model,
        split=test,
        feature_columns=ELO_FEATURE_COLUMNS,
    )
    experimental_test_evaluation = _evaluate_model(
        model=calibrated_model,
        split=test,
        feature_columns=ELO_FEATURE_COLUMNS,
    )

    baseline_metrics = baseline_test_evaluation["metrics"]
    experimental_metrics = experimental_test_evaluation["metrics"]
    delta = _metric_delta(
        experimental_metrics=experimental_metrics,
        baseline_metrics=baseline_metrics,
    )
    improvements = _improvement_flags(delta)

    payload = {
        "experiment": "experimental_elo_logistic_regression_calibrated",
        "input_path": str(ALL_GAMES_FILE),
        "target_column": TARGET_COLUMN,
        "feature_columns": ELO_FEATURE_COLUMNS,
        "baseline_feature_columns": baseline_feature_columns,
        "model_type": "logistic_regression",
        "calibration_method": CALIBRATION_METHOD,
        "split_strategy": "chronological_train_validation_test",
        "total_rows": int(len(features)),
        "seasons_included": sorted(features["season"].unique().tolist()),
        "splits": {
            "train": _split_summary(train),
            "validation": _split_summary(validation),
            "test": _split_summary(test),
        },
        "leakage_controls": [
            "ELO features are created before each game using only prior game dates.",
            "Rows are sorted by game_date and game_id before splitting.",
            "Raw experimental model is fit only on train rows.",
            "Calibrator is fit only on validation rows using FrozenEstimator.",
            "Baseline and experimental metrics are evaluated only on the same newest test rows.",
        ],
        "test_evaluation": {
            "baseline_calibrated": baseline_test_evaluation,
            "experimental_raw": raw_test_evaluation,
            "experimental_calibrated": experimental_test_evaluation,
            "delta_experimental_calibrated_minus_baseline": delta,
            "experimental_improved": improvements,
        },
        "promotion_recommendation": _promotion_recommendation(improvements),
        "artifacts": {
            "experimental_model_path": str(EXPERIMENTAL_MODEL_PATH),
            "experimental_metrics_path": str(EXPERIMENTAL_METRICS_PATH),
            "experimental_feature_columns_path": str(EXPERIMENTAL_FEATURE_COLUMNS_PATH),
            "baseline_model_path": str(CALIBRATED_MODEL_PATH),
            "baseline_feature_columns_path": str(FEATURE_COLUMNS_PATH),
        },
    }
    return calibrated_model, payload


def save_experimental_artifacts(
    calibrated_model: CalibratedClassifierCV,
    payload: dict[str, object],
) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_model, EXPERIMENTAL_MODEL_PATH)
    with EXPERIMENTAL_METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    with EXPERIMENTAL_FEATURE_COLUMNS_PATH.open("w", encoding="utf-8") as file:
        json.dump(ELO_FEATURE_COLUMNS, file, indent=2)


def _format_metrics(metrics: dict[str, float]) -> str:
    return (
        f"accuracy={metrics['accuracy']:.6f}, "
        f"log_loss={metrics['log_loss']:.6f}, "
        f"brier_score={metrics['brier_score']:.6f}"
    )


def main() -> None:
    calibrated_model, payload = build_experimental_payload()
    save_experimental_artifacts(calibrated_model, payload)

    print("Experimental ELO calibration complete.")
    for split_name, split in payload["splits"].items():
        date_range = split["date_range"]
        print(
            f"{split_name}: {split['rows']} games, "
            f"{date_range['start']} to {date_range['end']}"
        )

    test_evaluation = payload["test_evaluation"]
    baseline_metrics = test_evaluation["baseline_calibrated"]["metrics"]
    experimental_metrics = test_evaluation["experimental_calibrated"]["metrics"]
    print(f"Baseline calibrated test metrics: {_format_metrics(baseline_metrics)}")
    print(f"Experimental ELO calibrated test metrics: {_format_metrics(experimental_metrics)}")
    print(
        "Improved: "
        + ", ".join(
            f"{metric}={improved}"
            for metric, improved in test_evaluation["experimental_improved"].items()
        )
    )
    print(f"Promotion recommendation: {payload['promotion_recommendation']}")
    print(f"Saved experimental model to {EXPERIMENTAL_MODEL_PATH}")
    print(f"Saved experimental metrics to {EXPERIMENTAL_METRICS_PATH}")
    print(f"Saved experimental feature columns to {EXPERIMENTAL_FEATURE_COLUMNS_PATH}")


if __name__ == "__main__":
    main()
