from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR, FEATURE_COLUMNS_PATH, MODEL_PATH  # noqa: E402
from src.features.odds_features import summarize_odds_coverage  # noqa: E402
from src.models.train_calibrated_model import (  # noqa: E402
    CALIBRATION_METHOD,
    FEATURES_FILE,
    RANDOM_STATE,
    evaluate_model_on_split,
    split_train_validation_test,
)
from src.models.train_model import (  # noqa: E402
    BASELINE_FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_feature_dataset,
)


EXPERIMENTS_DIR = ARTIFACTS_DIR / "experiments"
GRADIENT_BOOSTING_MODEL_PATH = EXPERIMENTS_DIR / "gradient_boosting_model.pkl"
MODEL_COMPARISON_PATH = EXPERIMENTS_DIR / "model_comparison.json"
ACCURACY_DROP_TOLERANCE = 0.02


def build_baseline_models() -> dict[str, object]:
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(max_iter=1_000, random_state=RANDOM_STATE),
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


def build_gradient_boosting_model() -> tuple[str, object]:
    if importlib.util.find_spec("xgboost") is not None:
        from xgboost import XGBClassifier

        return (
            "xgboost_experimental",
            XGBClassifier(
                n_estimators=300,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        )

    return (
        "hist_gradient_boosting_experimental",
        HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            l2_regularization=0.01,
            random_state=RANDOM_STATE,
        ),
    )


def calibrate_fitted_model(
    model: object,
    validation: pd.DataFrame,
    feature_columns: list[str],
) -> CalibratedClassifierCV:
    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(model),
        method=CALIBRATION_METHOD,
    )
    calibrator.fit(
        validation.loc[:, feature_columns],
        validation[TARGET_COLUMN].astype(int),
    )
    return calibrator


def compare_metric_key(row: dict[str, Any]) -> tuple[float, float]:
    return float(row["log_loss"]), float(row["brier_score"])


def evaluate_promotion_gate(
    baseline: dict[str, Any],
    experimental: dict[str, Any],
    accuracy_drop_tolerance: float = ACCURACY_DROP_TOLERANCE,
    leakage_controls_passed: bool = True,
) -> dict[str, object]:
    log_loss_improved = float(experimental["log_loss"]) < float(baseline["log_loss"])
    brier_improved = float(experimental["brier_score"]) < float(baseline["brier_score"])
    accuracy_delta = float(experimental["accuracy"]) - float(baseline["accuracy"])
    accuracy_ok = accuracy_delta >= -accuracy_drop_tolerance
    beats_baseline = (
        (log_loss_improved or brier_improved)
        and accuracy_ok
        and leakage_controls_passed
    )

    reasons = []
    if not (log_loss_improved or brier_improved):
        reasons.append("no_probability_metric_improvement")
    if not accuracy_ok:
        reasons.append("accuracy_drop_exceeds_tolerance")
    if not leakage_controls_passed:
        reasons.append("leakage_controls_failed")
    if beats_baseline:
        reasons.append("passes_probability_and_accuracy_gate")

    return {
        "beats_baseline": bool(beats_baseline),
        "recommendation": (
            "candidate_for_review_do_not_auto_promote"
            if beats_baseline
            else "do_not_promote"
        ),
        "log_loss_improved": bool(log_loss_improved),
        "brier_score_improved": bool(brier_improved),
        "accuracy_delta": float(accuracy_delta),
        "accuracy_drop_tolerance": float(accuracy_drop_tolerance),
        "accuracy_within_tolerance": bool(accuracy_ok),
        "leakage_controls_passed": bool(leakage_controls_passed),
        "reasons": reasons,
    }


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


def _model_row(
    model_name: str,
    evaluation: dict[str, object],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    is_experimental: bool,
    selected_feature_set: str = "baseline",
) -> dict[str, object]:
    metrics = evaluation["metrics"]
    return {
        "model_name": model_name,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "accuracy": float(metrics["accuracy"]),
        "brier_score": float(metrics["brier_score"]),
        "log_loss": float(metrics["log_loss"]),
        "calibration_buckets": evaluation["probability_bins"],
        "selected_feature_set": selected_feature_set,
        "is_experimental": bool(is_experimental),
        "eligible_for_promotion": False,
        "eligibility_reason": "not_evaluated_yet",
    }


def _train_evaluate_pair(
    model_name: str,
    model: object,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    is_experimental: bool,
) -> tuple[object, object, list[dict[str, object]]]:
    model.fit(train.loc[:, feature_columns], train[TARGET_COLUMN].astype(int))
    raw_evaluation = evaluate_model_on_split(model, test, feature_columns=feature_columns)
    calibrated_model = calibrate_fitted_model(model, validation, feature_columns)
    calibrated_evaluation = evaluate_model_on_split(
        calibrated_model,
        test,
        feature_columns=feature_columns,
    )

    rows = [
        _model_row(
            model_name=model_name,
            evaluation=raw_evaluation,
            train=train,
            validation=validation,
            test=test,
            is_experimental=is_experimental,
        ),
        _model_row(
            model_name=f"{model_name}_calibrated",
            evaluation=calibrated_evaluation,
            train=train,
            validation=validation,
            test=test,
            is_experimental=is_experimental,
        ),
    ]
    return model, calibrated_model, rows


def build_model_comparison(
    input_path: Path = FEATURES_FILE,
    feature_columns: list[str] | None = None,
) -> tuple[object, dict[str, object]]:
    selected_feature_columns = feature_columns or list(BASELINE_FEATURE_COLUMNS)
    games = load_feature_dataset(input_path, feature_columns=selected_feature_columns)
    train, validation, test = split_train_validation_test(games)

    model_rows: list[dict[str, object]] = []
    for model_name, model in build_baseline_models().items():
        _, _, rows = _train_evaluate_pair(
            model_name=model_name,
            model=model,
            train=train,
            validation=validation,
            test=test,
            feature_columns=selected_feature_columns,
            is_experimental=False,
        )
        model_rows.extend(rows)

    gradient_boosting_name, gradient_boosting_model = build_gradient_boosting_model()
    raw_gb_model, calibrated_gb_model, gb_rows = _train_evaluate_pair(
        model_name=gradient_boosting_name,
        model=gradient_boosting_model,
        train=train,
        validation=validation,
        test=test,
        feature_columns=selected_feature_columns,
        is_experimental=True,
    )
    model_rows.extend(gb_rows)

    baseline_to_beat = min(
        [row for row in model_rows if not row["is_experimental"]],
        key=compare_metric_key,
    )
    experimental_candidate = min(gb_rows, key=compare_metric_key)
    gate = evaluate_promotion_gate(
        baseline=baseline_to_beat,
        experimental=experimental_candidate,
    )

    for row in model_rows:
        if not row["is_experimental"]:
            row["eligibility_reason"] = "baseline_comparator"
            continue
        if row["model_name"] != experimental_candidate["model_name"]:
            row["eligibility_reason"] = "not_best_experimental_variant"
            continue
        row["eligible_for_promotion"] = gate["beats_baseline"]
        row["eligibility_reason"] = (
            "passes_gate_but_requires_manual_review"
            if gate["beats_baseline"]
            else ",".join(gate["reasons"])
        )

    experimental_model = (
        calibrated_gb_model
        if experimental_candidate["model_name"].endswith("_calibrated")
        else raw_gb_model
    )
    payload = {
        "input_path": str(input_path),
        "target_column": TARGET_COLUMN,
        "feature_set": "baseline",
        "feature_columns": selected_feature_columns,
        "odds_coverage": summarize_odds_coverage(games),
        "split_strategy": "chronological_train_validation_test",
        "splits": {
            "train": _split_summary(train),
            "validation": _split_summary(validation),
            "test": _split_summary(test),
        },
        "models": model_rows,
        "baseline_to_beat": _comparison_summary(baseline_to_beat),
        "experimental_candidate": _comparison_summary(experimental_candidate),
        "promotion_gate": gate,
        "artifacts": {
            "gradient_boosting_model_path": str(GRADIENT_BOOSTING_MODEL_PATH),
            "model_comparison_path": str(MODEL_COMPARISON_PATH),
            "production_model_path": str(MODEL_PATH),
            "production_feature_columns_path": str(FEATURE_COLUMNS_PATH),
        },
        "leakage_controls": [
            "Rows are sorted by game_date and game_id before splitting.",
            "Raw models are fit only on train rows.",
            "Calibrators are fit only on validation rows using FrozenEstimator.",
            "Metrics are reported only on the newest chronological test rows.",
            "Only baseline feature columns are used; odds coverage is reported but ignored.",
        ],
    }
    return experimental_model, payload


def _comparison_summary(row: dict[str, Any]) -> dict[str, object]:
    return {
        "model_name": row["model_name"],
        "accuracy": row["accuracy"],
        "brier_score": row["brier_score"],
        "log_loss": row["log_loss"],
        "selected_feature_set": row["selected_feature_set"],
    }


def save_experiment_artifacts(
    experimental_model: object,
    comparison_payload: dict[str, object],
    model_path: Path = GRADIENT_BOOSTING_MODEL_PATH,
    comparison_path: Path = MODEL_COMPARISON_PATH,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(experimental_model, model_path)
    with comparison_path.open("w", encoding="utf-8") as file:
        json.dump(comparison_payload, file, indent=2)


def format_comparison_summary(payload: dict[str, object]) -> str:
    models = pd.DataFrame(payload["models"])
    metrics = models.loc[
        :,
        [
            "model_name",
            "accuracy",
            "brier_score",
            "log_loss",
            "eligible_for_promotion",
        ],
    ].copy()
    metrics = metrics.sort_values(["log_loss", "brier_score"]).reset_index(drop=True)

    baseline = payload["baseline_to_beat"]
    experimental = payload["experimental_candidate"]
    gate = payload["promotion_gate"]
    lines = [
        "Model comparison complete.",
        "",
        metrics.round(
            {
                "accuracy": 6,
                "brier_score": 6,
                "log_loss": 6,
            }
        ).to_string(index=False),
        "",
        f"Baseline to beat: {baseline['model_name']}",
        f"Experimental candidate: {experimental['model_name']}",
        f"Beats baseline: {'yes' if gate['beats_baseline'] else 'no'}",
        f"Promotion recommendation: {gate['recommendation']}",
    ]
    return "\n".join(lines)
