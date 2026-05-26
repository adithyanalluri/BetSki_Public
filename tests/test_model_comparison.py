from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models import model_comparison
from src.models.model_comparison import (
    evaluate_promotion_gate,
    save_experiment_artifacts,
)
from src.models.train_model import BASELINE_FEATURE_COLUMNS


def _feature_frame(row_count: int = 90) -> pd.DataFrame:
    index = np.arange(row_count)
    frame = pd.DataFrame(
        {
            "game_id": [f"game-{row:03d}" for row in range(row_count)],
            "game_date": pd.date_range("2022-01-01", periods=row_count, freq="D"),
            "season": ["2021-22"] * row_count,
            "home_win": ((index % 5) < 3).astype(int),
        }
    )
    for offset, column in enumerate(BASELINE_FEATURE_COLUMNS, start=1):
        frame[column] = np.sin(index / (offset + 2)) + (index % (offset + 3)) / 10
    return frame


def _patch_fast_models(monkeypatch) -> None:
    monkeypatch.setattr(
        model_comparison,
        "build_baseline_models",
        lambda: {
            "logistic_regression": Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(max_iter=300, random_state=42),
                    ),
                ]
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=10,
                min_samples_leaf=2,
                random_state=42,
            ),
        },
    )
    monkeypatch.setattr(
        model_comparison,
        "build_gradient_boosting_model",
        lambda: (
            "hist_gradient_boosting_experimental",
            HistGradientBoostingClassifier(max_iter=8, random_state=42),
        ),
    )


def test_model_comparison_uses_chronological_split(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _patch_fast_models(monkeypatch)
    features_path = tmp_path / "features.csv"
    _feature_frame().to_csv(features_path, index=False)

    _, payload = model_comparison.build_model_comparison(input_path=features_path)

    train_range = payload["splits"]["train"]["date_range"]
    validation_range = payload["splits"]["validation"]["date_range"]
    test_range = payload["splits"]["test"]["date_range"]
    assert train_range["end"] < validation_range["start"]
    assert validation_range["end"] < test_range["start"]
    assert payload["split_strategy"] == "chronological_train_validation_test"


def test_model_comparison_output_format(tmp_path: Path, monkeypatch) -> None:
    _patch_fast_models(monkeypatch)
    features_path = tmp_path / "features.csv"
    _feature_frame().to_csv(features_path, index=False)

    _, payload = model_comparison.build_model_comparison(input_path=features_path)

    assert {
        "input_path",
        "target_column",
        "feature_set",
        "feature_columns",
        "odds_coverage",
        "split_strategy",
        "splits",
        "models",
        "baseline_to_beat",
        "experimental_candidate",
        "promotion_gate",
        "artifacts",
        "leakage_controls",
    }.issubset(payload)
    model_names = {row["model_name"] for row in payload["models"]}
    assert model_names == {
        "logistic_regression",
        "logistic_regression_calibrated",
        "random_forest",
        "random_forest_calibrated",
        "hist_gradient_boosting_experimental",
        "hist_gradient_boosting_experimental_calibrated",
    }
    for row in payload["models"]:
        assert {
            "model_name",
            "train_rows",
            "validation_rows",
            "test_rows",
            "accuracy",
            "brier_score",
            "log_loss",
            "calibration_buckets",
            "selected_feature_set",
            "eligible_for_promotion",
            "eligibility_reason",
        }.issubset(row)
        assert row["selected_feature_set"] == "baseline"
        assert len(row["calibration_buckets"]) == 10


def test_promotion_gate_passes_for_probability_improvement() -> None:
    baseline = {"accuracy": 0.70, "log_loss": 0.60, "brier_score": 0.21}
    experimental = {"accuracy": 0.69, "log_loss": 0.59, "brier_score": 0.22}

    gate = evaluate_promotion_gate(baseline, experimental)

    assert gate["beats_baseline"] is True
    assert gate["log_loss_improved"] is True
    assert gate["accuracy_within_tolerance"] is True
    assert gate["recommendation"] == "candidate_for_review_do_not_auto_promote"


def test_promotion_gate_fails_for_accuracy_drop() -> None:
    baseline = {"accuracy": 0.70, "log_loss": 0.60, "brier_score": 0.21}
    experimental = {"accuracy": 0.67, "log_loss": 0.59, "brier_score": 0.20}

    gate = evaluate_promotion_gate(baseline, experimental)

    assert gate["beats_baseline"] is False
    assert gate["accuracy_within_tolerance"] is False
    assert "accuracy_drop_exceeds_tolerance" in gate["reasons"]


def test_experiment_artifacts_do_not_overwrite_production_artifacts(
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
    model_path = experiments_dir / "gradient_boosting_model.pkl"
    comparison_path = experiments_dir / "model_comparison.json"
    payload = {"models": [], "promotion_gate": {"beats_baseline": False}}

    save_experiment_artifacts(
        experimental_model={"model": "experiment"},
        comparison_payload=payload,
        model_path=model_path,
        comparison_path=comparison_path,
    )

    assert joblib.load(model_path) == {"model": "experiment"}
    assert json.loads(comparison_path.read_text(encoding="utf-8")) == payload
    assert production_model.read_text(encoding="utf-8") == "production model"
    assert (
        production_calibrated_model.read_text(encoding="utf-8")
        == "production calibrated"
    )
    assert production_feature_columns.read_text(encoding="utf-8") == '["production"]'
