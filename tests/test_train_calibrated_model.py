from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.train_calibrated_model import (
    evaluate_probabilities,
    probability_bins,
    split_train_validation_test,
)


def _sample_games(row_count: int = 20) -> pd.DataFrame:
    game_dates = pd.date_range("2024-01-01", periods=row_count, freq="D")
    return pd.DataFrame(
        {
            "game_id": [f"game-{index:03d}" for index in range(row_count)],
            "game_date": game_dates,
            "season": ["2023-24"] * row_count,
            "home_win": [index % 2 for index in range(row_count)],
        }
    )


def test_split_train_validation_test_is_chronological_and_disjoint() -> None:
    games = _sample_games()

    train, validation, test = split_train_validation_test(games)

    assert len(train) == 12
    assert len(validation) == 4
    assert len(test) == 4
    assert train["game_date"].max() < validation["game_date"].min()
    assert validation["game_date"].max() < test["game_date"].min()

    split_game_ids = pd.concat(
        [train["game_id"], validation["game_id"], test["game_id"]],
        ignore_index=True,
    )
    assert split_game_ids.is_unique


def test_evaluate_probabilities_includes_requested_metrics() -> None:
    y_true = pd.Series([0, 0, 1, 1])
    y_probability = np.array([0.1, 0.4, 0.7, 0.9])

    metrics = evaluate_probabilities(y_true, y_probability)

    assert set(metrics) == {"accuracy", "log_loss", "brier_score"}
    assert metrics["accuracy"] == 1.0
    assert metrics["log_loss"] > 0
    assert metrics["brier_score"] > 0


def test_probability_bins_returns_all_bins() -> None:
    y_true = pd.Series([0, 1, 1])
    y_probability = np.array([0.05, 0.55, 0.95])

    rows = probability_bins(y_true, y_probability)

    assert len(rows) == 10
    assert sum(row["count"] for row in rows) == 3
    assert rows[0]["count"] == 1
    assert rows[-1]["count"] == 1
