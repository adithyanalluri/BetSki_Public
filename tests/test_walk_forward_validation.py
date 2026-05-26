from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.walk_forward_validation import (
    aggregate_window_results,
    evaluate_walk_forward_promotion_gate,
    generate_walk_forward_windows,
    save_walk_forward_results,
)
from src.models.train_model import BASELINE_FEATURE_COLUMNS


def _feature_frame(seasons: list[str] | None = None, rows_per_season: int = 24) -> pd.DataFrame:
    seasons = seasons or ["2019-20", "2020-21", "2021-22", "2022-23"]
    rows = []
    day_index = 0
    for season in seasons:
        for row_index in range(rows_per_season):
            rows.append(
                {
                    "game_id": f"{season}-{row_index:03d}",
                    "game_date": pd.Timestamp("2019-01-01")
                    + pd.Timedelta(days=day_index),
                    "season": season,
                    "home_win": row_index % 2,
                }
            )
            day_index += 1
    frame = pd.DataFrame(rows)
    index = np.arange(len(frame))
    for offset, column in enumerate(BASELINE_FEATURE_COLUMNS, start=1):
        frame[column] = np.sin(index / (offset + 2)) + (index % (offset + 3)) / 10
    return frame


def test_generate_walk_forward_windows_are_chronological() -> None:
    games = _feature_frame()

    windows = generate_walk_forward_windows(games, min_train_seasons=2)

    assert [window["test_season"] for window in windows] == ["2021-22", "2022-23"]
    for window in windows:
        train = window["train"]
        calibration = window["calibration"]
        test = window["test"]
        assert train["game_date"].max() < calibration["game_date"].min()
        assert calibration["game_date"].max() < test["game_date"].min()


def test_walk_forward_windows_have_no_train_test_overlap() -> None:
    games = _feature_frame()

    windows = generate_walk_forward_windows(games, min_train_seasons=2)

    for window in windows:
        train_ids = set(window["train"]["game_id"])
        calibration_ids = set(window["calibration"]["game_id"])
        test_ids = set(window["test"]["game_id"])
        assert train_ids.isdisjoint(calibration_ids)
        assert train_ids.isdisjoint(test_ids)
        assert calibration_ids.isdisjoint(test_ids)


def test_aggregate_metric_calculation() -> None:
    windows = [
        {
            "baseline": {"accuracy": 0.60, "brier_score": 0.22, "log_loss": 0.64},
            "tuned": {"accuracy": 0.61, "brier_score": 0.21, "log_loss": 0.63},
            "winner": "tuned",
        },
        {
            "baseline": {"accuracy": 0.70, "brier_score": 0.20, "log_loss": 0.60},
            "tuned": {"accuracy": 0.69, "brier_score": 0.205, "log_loss": 0.605},
            "winner": "baseline",
        },
    ]

    aggregate = aggregate_window_results(windows)

    assert aggregate["window_count"] == 2
    assert aggregate["average_baseline_metrics"]["accuracy"] == pytest.approx(0.65)
    assert aggregate["average_tuned_metrics"]["accuracy"] == pytest.approx(0.65)
    assert aggregate["average_deltas_tuned_minus_baseline"][
        "brier_score"
    ] == pytest.approx(-0.0025)
    assert aggregate["tuned_windows_won"] == 1
    assert aggregate["baseline_windows_won"] == 1


def test_conservative_promotion_gate_requires_more_tuned_window_wins() -> None:
    aggregate = {
        "average_deltas_tuned_minus_baseline": {
            "accuracy": 0.0,
            "brier_score": -0.001,
            "log_loss": -0.001,
        },
        "tuned_windows_won": 1,
        "baseline_windows_won": 1,
    }

    gate = evaluate_walk_forward_promotion_gate(aggregate, window_count=4)

    assert gate["eligible"] is False
    assert "tuned_did_not_win_more_windows" in gate["reasons"]


def test_conservative_promotion_gate_passes_when_all_conditions_hold() -> None:
    aggregate = {
        "average_deltas_tuned_minus_baseline": {
            "accuracy": -0.002,
            "brier_score": -0.001,
            "log_loss": 0.001,
        },
        "tuned_windows_won": 3,
        "baseline_windows_won": 1,
    }

    gate = evaluate_walk_forward_promotion_gate(aggregate, window_count=4)

    assert gate["eligible"] is True
    assert gate["recommendation"] == "candidate_for_review_do_not_auto_promote"


def test_walk_forward_output_safety(tmp_path: Path) -> None:
    production_dir = tmp_path / "production"
    production_dir.mkdir()
    production_model = production_dir / "model.pkl"
    production_calibrated_model = production_dir / "calibrated_model.pkl"
    production_feature_columns = production_dir / "feature_columns.json"
    production_model.write_text("production model", encoding="utf-8")
    production_calibrated_model.write_text("production calibrated", encoding="utf-8")
    production_feature_columns.write_text('["production"]', encoding="utf-8")

    output_path = tmp_path / "experiments" / "walk_forward_validation.json"
    payload = {"aggregate": {"window_count": 1}, "promotion_gate": {"eligible": False}}

    save_walk_forward_results(payload, output_path=output_path)

    assert json.loads(output_path.read_text(encoding="utf-8")) == payload
    assert production_model.read_text(encoding="utf-8") == "production model"
    assert (
        production_calibrated_model.read_text(encoding="utf-8")
        == "production calibrated"
    )
    assert production_feature_columns.read_text(encoding="utf-8") == '["production"]'
