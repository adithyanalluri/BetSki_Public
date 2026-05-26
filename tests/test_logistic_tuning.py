from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models import logistic_tuning
from src.models.logistic_tuning import (
    evaluate_promotion_gate,
    parameter_grid,
    save_tuning_artifacts,
)
from src.models.train_model import BASELINE_FEATURE_COLUMNS


def _feature_frame(row_count: int = 90) -> pd.DataFrame:
    index = np.arange(row_count)
    frame = pd.DataFrame(
        {
            "game_id": [f"game-{row:03d}" for row in range(row_count)],
            "game_date": pd.date_range("2021-01-01", periods=row_count, freq="D"),
            "season": ["2020-21"] * row_count,
            "home_win": ((index % 4) < 2).astype(int),
        }
    )
    for offset, column in enumerate(BASELINE_FEATURE_COLUMNS, start=1):
        frame[column] = np.cos(index / (offset + 3)) + (index % (offset + 4)) / 20
    return frame


def _patch_small_grid(monkeypatch) -> None:
    monkeypatch.setattr(
        logistic_tuning,
        "parameter_grid",
        lambda: [
            {
                "C": 0.1,
                "penalty": "l2",
                "solver": "lbfgs",
                "class_weight": None,
                "max_iter": 300,
            },
            {
                "C": 1.0,
                "penalty": "l2",
                "solver": "liblinear",
                "class_weight": "balanced",
                "max_iter": 300,
            },
        ],
    )


def test_parameter_grid_contains_requested_combinations() -> None:
    grid = parameter_grid()

    assert len(grid) == 32
    assert {
        "C": 0.001,
        "penalty": "l2",
        "solver": "lbfgs",
        "class_weight": None,
        "max_iter": logistic_tuning.MAX_ITER,
    } in grid
    assert {
        "C": 10.0,
        "penalty": "l2",
        "solver": "liblinear",
        "class_weight": "balanced",
        "max_iter": logistic_tuning.MAX_ITER,
    } in grid


def test_logistic_tuning_uses_chronological_split(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _patch_small_grid(monkeypatch)
    features_path = tmp_path / "features.csv"
    _feature_frame().to_csv(features_path, index=False)

    _, payload = logistic_tuning.run_logistic_tuning(input_path=features_path)

    train_range = payload["splits"]["train"]["date_range"]
    validation_range = payload["splits"]["validation"]["date_range"]
    test_range = payload["splits"]["test"]["date_range"]
    assert train_range["end"] < validation_range["start"]
    assert validation_range["end"] < test_range["start"]
    assert payload["split_strategy"] == "chronological_train_validation_test"


def test_logistic_tuning_output_json_structure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _patch_small_grid(monkeypatch)
    features_path = tmp_path / "features.csv"
    _feature_frame().to_csv(features_path, index=False)

    _, payload = logistic_tuning.run_logistic_tuning(input_path=features_path)

    assert {
        "input_path",
        "target_column",
        "feature_set",
        "feature_columns",
        "odds_coverage",
        "split_strategy",
        "splits",
        "parameter_grid",
        "validation_search",
        "best_validation_selection",
        "baseline",
        "tuned_models",
        "best_tuned_model",
        "promotion_gate",
        "artifacts",
        "leakage_controls",
    }.issubset(payload)
    assert len(payload["validation_search"]) == 2
    assert payload["baseline"]["model_name"] == "logistic_regression_calibrated_baseline"
    assert {
        "tuned_logistic_regression_uncalibrated",
        "tuned_logistic_regression_sigmoid",
    }.issubset({row["model_name"] for row in payload["tuned_models"]})
    for row in payload["tuned_models"]:
        assert {
            "model_name",
            "hyperparameters",
            "calibration_method",
            "train_rows",
            "validation_rows",
            "test_rows",
            "accuracy",
            "brier_score",
            "log_loss",
            "calibration_buckets",
            "selected_feature_set",
            "converged_cleanly",
        }.issubset(row)
        assert len(row["calibration_buckets"]) == 10


def test_logistic_tuning_promotion_gate() -> None:
    baseline = {"accuracy": 0.70, "log_loss": 0.60, "brier_score": 0.21}
    tuned = {"accuracy": 0.695, "log_loss": 0.59, "brier_score": 0.22}

    gate = evaluate_promotion_gate(baseline, tuned, converged_cleanly=True)

    assert gate["eligible"] is True
    assert gate["log_loss_improved"] is True
    assert gate["accuracy_within_tolerance"] is True
    assert gate["recommendation"] == "candidate_for_review_do_not_auto_promote"


def test_logistic_tuning_promotion_gate_requires_convergence() -> None:
    baseline = {"accuracy": 0.70, "log_loss": 0.60, "brier_score": 0.21}
    tuned = {"accuracy": 0.705, "log_loss": 0.59, "brier_score": 0.20}

    gate = evaluate_promotion_gate(baseline, tuned, converged_cleanly=False)

    assert gate["eligible"] is False
    assert "model_did_not_converge_cleanly" in gate["reasons"]


def test_tuning_artifacts_do_not_overwrite_production_artifacts(
    tmp_path: Path,
) -> None:
    production_dir = tmp_path / "production"
    production_dir.mkdir()
    production_model = production_dir / "model.pkl"
    production_calibrated_model = production_dir / "calibrated_model.pkl"
    production_feature_columns = production_dir / "feature_columns.json"
    production_model.write_text("production model", encoding="utf-8")
    production_calibrated_model.write_text("production calibrated", encoding="utf-8")
    production_feature_columns.write_text('["production"]', encoding="utf-8")

    experiments_dir = tmp_path / "experiments"
    model_path = experiments_dir / "best_tuned_logistic_model.pkl"
    results_path = experiments_dir / "logistic_tuning_results.json"
    payload = {"best_tuned_model": {}, "promotion_gate": {"eligible": False}}

    save_tuning_artifacts(
        tuned_model={"model": "tuned"},
        payload=payload,
        model_path=model_path,
        results_path=results_path,
    )

    assert joblib.load(model_path) == {"model": "tuned"}
    assert json.loads(results_path.read_text(encoding="utf-8")) == payload
    assert production_model.read_text(encoding="utf-8") == "production model"
    assert (
        production_calibrated_model.read_text(encoding="utf-8")
        == "production calibrated"
    )
    assert production_feature_columns.read_text(encoding="utf-8") == '["production"]'
