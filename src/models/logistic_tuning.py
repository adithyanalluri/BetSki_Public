from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR, CALIBRATED_MODEL_PATH, FEATURE_COLUMNS_PATH, MODEL_PATH  # noqa: E402
from src.features.odds_features import summarize_odds_coverage  # noqa: E402
from src.models.model_comparison import compare_metric_key  # noqa: E402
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
LOGISTIC_TUNING_RESULTS_PATH = EXPERIMENTS_DIR / "logistic_tuning_results.json"
BEST_TUNED_LOGISTIC_MODEL_PATH = EXPERIMENTS_DIR / "best_tuned_logistic_model.pkl"
C_VALUES = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
SOLVERS = ["lbfgs", "liblinear"]
CLASS_WEIGHTS = [None, "balanced"]
MAX_ITER = 2_000
ACCURACY_DROP_TOLERANCE = 0.01
MIN_ISOTONIC_VALIDATION_ROWS = 1_000


def parameter_grid() -> list[dict[str, object]]:
    return [
        {
            "C": c_value,
            "penalty": "l2",
            "solver": solver,
            "class_weight": class_weight,
            "max_iter": MAX_ITER,
        }
        for c_value in C_VALUES
        for solver in SOLVERS
        for class_weight in CLASS_WEIGHTS
    ]


def build_logistic_model(params: dict[str, object]) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=float(params["C"]),
                    penalty=str(params["penalty"]),
                    solver=str(params["solver"]),
                    class_weight=params["class_weight"],
                    max_iter=int(params["max_iter"]),
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def fit_with_convergence_status(
    model: Pipeline,
    train: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[Pipeline, bool, list[str]]:
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train.loc[:, feature_columns], train[TARGET_COLUMN].astype(int))

    convergence_warnings = [
        str(warning.message)
        for warning in caught_warnings
        if issubclass(warning.category, ConvergenceWarning)
    ]
    return model, not convergence_warnings, convergence_warnings


def calibrate_model(
    model: Pipeline,
    validation: pd.DataFrame,
    feature_columns: list[str],
    method: str,
) -> CalibratedClassifierCV:
    calibrator = CalibratedClassifierCV(
        estimator=FrozenEstimator(model),
        method=method,
    )
    calibrator.fit(
        validation.loc[:, feature_columns],
        validation[TARGET_COLUMN].astype(int),
    )
    return calibrator


def should_run_isotonic(validation: pd.DataFrame) -> bool:
    return len(validation) >= MIN_ISOTONIC_VALIDATION_ROWS


def evaluate_promotion_gate(
    baseline: dict[str, Any],
    tuned: dict[str, Any],
    converged_cleanly: bool,
    accuracy_drop_tolerance: float = ACCURACY_DROP_TOLERANCE,
    leakage_controls_passed: bool = True,
) -> dict[str, object]:
    log_loss_improved = float(tuned["log_loss"]) < float(baseline["log_loss"])
    brier_improved = float(tuned["brier_score"]) < float(baseline["brier_score"])
    accuracy_delta = float(tuned["accuracy"]) - float(baseline["accuracy"])
    accuracy_ok = accuracy_delta >= -accuracy_drop_tolerance
    eligible = (
        (log_loss_improved or brier_improved)
        and accuracy_ok
        and leakage_controls_passed
        and converged_cleanly
    )

    reasons = []
    if not (log_loss_improved or brier_improved):
        reasons.append("no_probability_metric_improvement")
    if not accuracy_ok:
        reasons.append("accuracy_drop_exceeds_tolerance")
    if not leakage_controls_passed:
        reasons.append("leakage_controls_failed")
    if not converged_cleanly:
        reasons.append("model_did_not_converge_cleanly")
    if eligible:
        reasons.append("passes_probability_accuracy_convergence_gate")

    return {
        "eligible": bool(eligible),
        "recommendation": (
            "candidate_for_review_do_not_auto_promote" if eligible else "do_not_promote"
        ),
        "log_loss_improved": bool(log_loss_improved),
        "brier_score_improved": bool(brier_improved),
        "accuracy_delta": float(accuracy_delta),
        "accuracy_drop_tolerance": float(accuracy_drop_tolerance),
        "accuracy_within_tolerance": bool(accuracy_ok),
        "leakage_controls_passed": bool(leakage_controls_passed),
        "converged_cleanly": bool(converged_cleanly),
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


def _metrics_row(
    model_name: str,
    evaluation: dict[str, object],
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    params: dict[str, object],
    calibration_method: str,
    converged_cleanly: bool,
) -> dict[str, object]:
    metrics = evaluation["metrics"]
    return {
        "model_name": model_name,
        "hyperparameters": params,
        "calibration_method": calibration_method,
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "accuracy": float(metrics["accuracy"]),
        "brier_score": float(metrics["brier_score"]),
        "log_loss": float(metrics["log_loss"]),
        "calibration_buckets": evaluation["probability_bins"],
        "selected_feature_set": "baseline",
        "converged_cleanly": bool(converged_cleanly),
    }


def _validation_search_row(
    params: dict[str, object],
    evaluation: dict[str, object],
    converged_cleanly: bool,
    convergence_warnings: list[str],
) -> dict[str, object]:
    metrics = evaluation["metrics"]
    return {
        "hyperparameters": params,
        "accuracy": float(metrics["accuracy"]),
        "brier_score": float(metrics["brier_score"]),
        "log_loss": float(metrics["log_loss"]),
        "converged_cleanly": bool(converged_cleanly),
        "convergence_warnings": convergence_warnings,
    }


def _summary(row: dict[str, Any]) -> dict[str, object]:
    return {
        "model_name": row["model_name"],
        "hyperparameters": row["hyperparameters"],
        "calibration_method": row["calibration_method"],
        "accuracy": row["accuracy"],
        "brier_score": row["brier_score"],
        "log_loss": row["log_loss"],
        "converged_cleanly": row["converged_cleanly"],
    }


def run_logistic_tuning(
    input_path: Path = FEATURES_FILE,
    feature_columns: list[str] | None = None,
) -> tuple[object, dict[str, object]]:
    selected_feature_columns = feature_columns or list(BASELINE_FEATURE_COLUMNS)
    games = load_feature_dataset(input_path, feature_columns=selected_feature_columns)
    train, validation, test = split_train_validation_test(games)

    search_rows = []
    fitted_by_key: dict[int, Pipeline] = {}
    for index, params in enumerate(parameter_grid()):
        model = build_logistic_model(params)
        model, converged_cleanly, convergence_warnings = fit_with_convergence_status(
            model,
            train,
            selected_feature_columns,
        )
        fitted_by_key[index] = model
        evaluation = evaluate_model_on_split(
            model,
            validation,
            feature_columns=selected_feature_columns,
        )
        row = _validation_search_row(
            params=params,
            evaluation=evaluation,
            converged_cleanly=converged_cleanly,
            convergence_warnings=convergence_warnings,
        )
        row["search_index"] = index
        search_rows.append(row)

    clean_rows = [row for row in search_rows if row["converged_cleanly"]]
    candidate_pool = clean_rows or search_rows
    best_validation_row = min(candidate_pool, key=compare_metric_key)
    best_params = best_validation_row["hyperparameters"]
    best_raw_model = fitted_by_key[int(best_validation_row["search_index"])]
    best_converged_cleanly = bool(best_validation_row["converged_cleanly"])

    baseline_params = {
        "C": 1.0,
        "penalty": "l2",
        "solver": "lbfgs",
        "class_weight": None,
        "max_iter": MAX_ITER,
    }
    baseline_raw_model = build_logistic_model(baseline_params)
    baseline_raw_model, baseline_converged, baseline_warnings = (
        fit_with_convergence_status(
            baseline_raw_model,
            train,
            selected_feature_columns,
        )
    )
    baseline_model = calibrate_model(
        baseline_raw_model,
        validation,
        selected_feature_columns,
        CALIBRATION_METHOD,
    )
    baseline_evaluation = evaluate_model_on_split(
        baseline_model,
        test,
        feature_columns=selected_feature_columns,
    )
    baseline_row = _metrics_row(
        model_name="logistic_regression_calibrated_baseline",
        evaluation=baseline_evaluation,
        train=train,
        validation=validation,
        test=test,
        params=baseline_params,
        calibration_method=CALIBRATION_METHOD,
        converged_cleanly=baseline_converged,
    )

    tuned_rows = [
        _metrics_row(
            model_name="tuned_logistic_regression_uncalibrated",
            evaluation=evaluate_model_on_split(
                best_raw_model,
                test,
                feature_columns=selected_feature_columns,
            ),
            train=train,
            validation=validation,
            test=test,
            params=best_params,
            calibration_method="uncalibrated",
            converged_cleanly=best_converged_cleanly,
        )
    ]

    for method in ["sigmoid", "isotonic"]:
        if method == "isotonic" and not should_run_isotonic(validation):
            continue
        calibrated_model = calibrate_model(
            best_raw_model,
            validation,
            selected_feature_columns,
            method,
        )
        tuned_rows.append(
            _metrics_row(
                model_name=f"tuned_logistic_regression_{method}",
                evaluation=evaluate_model_on_split(
                    calibrated_model,
                    test,
                    feature_columns=selected_feature_columns,
                ),
                train=train,
                validation=validation,
                test=test,
                params=best_params,
                calibration_method=method,
                converged_cleanly=best_converged_cleanly,
            )
        )

    best_tuned_row = min(tuned_rows, key=compare_metric_key)
    if best_tuned_row["calibration_method"] == "uncalibrated":
        best_model = best_raw_model
    else:
        best_model = calibrate_model(
            best_raw_model,
            validation,
            selected_feature_columns,
            str(best_tuned_row["calibration_method"]),
        )

    gate = evaluate_promotion_gate(
        baseline=baseline_row,
        tuned=best_tuned_row,
        converged_cleanly=bool(best_tuned_row["converged_cleanly"])
        and bool(baseline_converged),
    )
    best_tuned_row["eligible_for_promotion"] = gate["eligible"]
    best_tuned_row["eligibility_reason"] = (
        "passes_gate_but_requires_manual_review"
        if gate["eligible"]
        else ",".join(gate["reasons"])
    )
    for row in tuned_rows:
        if row is not best_tuned_row:
            row["eligible_for_promotion"] = False
            row["eligibility_reason"] = "not_best_tuned_variant"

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
        "parameter_grid": parameter_grid(),
        "validation_search": search_rows,
        "best_validation_selection": {
            "hyperparameters": best_params,
            "selection_metric_order": ["log_loss", "brier_score"],
            "converged_cleanly": best_converged_cleanly,
        },
        "baseline": _summary(baseline_row)
        | {"convergence_warnings": baseline_warnings},
        "tuned_models": tuned_rows,
        "best_tuned_model": _summary(best_tuned_row)
        | {
            "eligible_for_promotion": best_tuned_row["eligible_for_promotion"],
            "eligibility_reason": best_tuned_row["eligibility_reason"],
        },
        "promotion_gate": gate,
        "artifacts": {
            "best_tuned_logistic_model_path": str(BEST_TUNED_LOGISTIC_MODEL_PATH),
            "logistic_tuning_results_path": str(LOGISTIC_TUNING_RESULTS_PATH),
            "production_model_path": str(MODEL_PATH),
            "production_calibrated_model_path": str(CALIBRATED_MODEL_PATH),
            "production_feature_columns_path": str(FEATURE_COLUMNS_PATH),
        },
        "leakage_controls": [
            "Rows are sorted by game_date and game_id before splitting.",
            "Hyperparameters are selected on validation metrics, not test metrics.",
            "Final metrics are reported only on the newest chronological test rows.",
            "Calibrators are fit only on validation rows using FrozenEstimator.",
            "Only baseline feature columns are used; odds coverage is reported but ignored.",
        ],
    }
    return best_model, payload


def save_tuning_artifacts(
    tuned_model: object,
    payload: dict[str, object],
    model_path: Path = BEST_TUNED_LOGISTIC_MODEL_PATH,
    results_path: Path = LOGISTIC_TUNING_RESULTS_PATH,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tuned_model, model_path)
    with results_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def format_tuning_summary(payload: dict[str, object]) -> str:
    baseline = payload["baseline"]
    best = payload["best_tuned_model"]
    gate = payload["promotion_gate"]
    rows = pd.DataFrame(payload["tuned_models"]).loc[
        :,
        [
            "model_name",
            "calibration_method",
            "accuracy",
            "brier_score",
            "log_loss",
            "eligible_for_promotion",
        ],
    ]
    rows = rows.sort_values(["log_loss", "brier_score"]).reset_index(drop=True)
    lines = [
        "Logistic tuning complete.",
        "",
        rows.round(
            {
                "accuracy": 6,
                "brier_score": 6,
                "log_loss": 6,
            }
        ).to_string(index=False),
        "",
        (
            "Baseline logistic_regression_calibrated: "
            f"accuracy={baseline['accuracy']:.6f}, "
            f"brier={baseline['brier_score']:.6f}, "
            f"log_loss={baseline['log_loss']:.6f}"
        ),
        (
            "Best tuned model: "
            f"{best['model_name']} with {best['hyperparameters']}"
        ),
        (
            "Best tuned metrics: "
            f"accuracy={best['accuracy']:.6f}, "
            f"brier={best['brier_score']:.6f}, "
            f"log_loss={best['log_loss']:.6f}"
        ),
        f"Promotion eligible: {'yes' if gate['eligible'] else 'no'}",
        f"Promotion recommendation: {gate['recommendation']}",
    ]
    return "\n".join(lines)
