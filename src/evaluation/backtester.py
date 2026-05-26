from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import config
from src.evaluation.metrics import market_favorite, safe_float
from src.evaluation.model_evaluator import completed_prediction_rows, load_past_predictions
from src.predictions.prediction_store import PredictionStore


EASTERN = ZoneInfo("America/New_York")
BACKTEST_VERSION = "2026-05-19.1"
EVALUATION_DIR = config.DATA_DIR / "evaluation"
BACKTEST_RESULTS_FILE = EVALUATION_DIR / "backtest_results.json"


StrategyPredicate = Callable[[dict[str, Any]], bool]
SideSelector = Callable[[dict[str, Any]], str | None]


def american_odds_profit(odds: Any) -> float | None:
    odds_value = safe_float(odds)
    if odds_value is None or odds_value == 0:
        return None
    if odds_value > 0:
        return odds_value / 100
    return 100 / abs(odds_value)


def side_moneyline(row: dict[str, Any], side: str | None) -> Any:
    if side == row.get("home_team"):
        return row.get("home_odds", row.get("home_moneyline"))
    if side == row.get("away_team"):
        return row.get("away_odds", row.get("away_moneyline"))
    return None


def side_edge(row: dict[str, Any], side: str | None) -> float | None:
    if side == row.get("home_team"):
        return safe_float(row.get("home_edge"))
    if side == row.get("away_team"):
        return safe_float(row.get("away_edge"))
    if side == row.get("value_side"):
        return safe_float(row.get("value_edge", row.get("model_edge")))
    return None


def model_pick(row: dict[str, Any]) -> str | None:
    predicted = row.get("predicted_winner")
    if predicted in {row.get("home_team"), row.get("away_team")}:
        return predicted
    return None


def value_pick(row: dict[str, Any]) -> str | None:
    side = row.get("value_side")
    if side in {row.get("home_team"), row.get("away_team")}:
        return side
    return None


def has_valid_odds_for_side(row: dict[str, Any], side: str | None) -> bool:
    return american_odds_profit(side_moneyline(row, side)) is not None


def is_low_risk(row: dict[str, Any]) -> bool:
    return str(row.get("risk_level") or "").strip().lower() == "low"


def is_low_or_medium_risk(row: dict[str, Any]) -> bool:
    return str(row.get("risk_level") or "").strip().lower() in {
        "low",
        "medium",
        "moderate",
    }


def model_pick_edge_above(threshold: float) -> StrategyPredicate:
    return lambda row: (side_edge(row, model_pick(row)) or 0) > threshold


def model_disagrees_with_market(row: dict[str, Any]) -> bool:
    favorite = market_favorite(row)
    pick = model_pick(row)
    return favorite is not None and pick is not None and favorite != pick


def medium_or_strong_value(row: dict[str, Any]) -> bool:
    rating = str(row.get("value_rating") or "").strip().lower()
    return rating in {
        "medium value",
        "strong value",
        "medium edge",
        "large edge",
    }


STRATEGIES: dict[str, tuple[str, SideSelector, StrategyPredicate]] = {
    "flat_bet_every_model_pick": (
        "Flat bet every model pick",
        model_pick,
        lambda row: True,
    ),
    "low_risk_model_picks": (
        "Bet only Low risk model picks",
        model_pick,
        is_low_risk,
    ),
    "low_or_medium_risk_model_picks": (
        "Bet only Low/Medium risk model picks",
        model_pick,
        is_low_or_medium_risk,
    ),
    "model_pick_edge_over_3_percent": (
        "Bet model picks with edge over 3%",
        model_pick,
        model_pick_edge_above(0.03),
    ),
    "model_pick_edge_over_5_percent": (
        "Bet model picks with edge over 5%",
        model_pick,
        model_pick_edge_above(0.05),
    ),
    "model_disagrees_with_sportsbook": (
        "Bet model picks that disagree with sportsbook favorite",
        model_pick,
        model_disagrees_with_market,
    ),
    "medium_or_strong_value": (
        "Bet Medium/Strong value side",
        value_pick,
        medium_or_strong_value,
    ),
}


def backtest_predictions(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    completed, skipped = completed_prediction_rows(predictions)
    strategy_results = [
        simulate_strategy(
            rows=completed,
            key=key,
            label=label,
            side_selector=side_selector,
            predicate=predicate,
        )
        for key, (label, side_selector, predicate) in STRATEGIES.items()
    ]

    return {
        "status": "success" if completed else "insufficient_data",
        "backtest_version": BACKTEST_VERSION,
        "generated_at": datetime.now(EASTERN).replace(microsecond=0).isoformat(),
        "source": "past_predictions",
        "assumptions": {
            "unit_size": 1,
            "odds_format": "american",
            "missing_odds_policy": "skip bet",
        },
        "total_rows_loaded": len(predictions),
        "total_completed_predictions": len(completed),
        "skipped_rows": skipped,
        "strategies": strategy_results,
    }


def simulate_strategy(
    rows: list[dict[str, Any]],
    key: str,
    label: str,
    side_selector: SideSelector,
    predicate: StrategyPredicate,
) -> dict[str, Any]:
    selected_rows = 0
    skipped_missing_odds = 0
    wins = 0
    losses = 0
    profits = []
    edges = []
    bet_rows = []

    for row in rows:
        try:
            if not predicate(row):
                continue
        except Exception:  # noqa: BLE001
            continue

        selected_rows += 1
        side = side_selector(row)
        if side is None or not has_valid_odds_for_side(row, side):
            skipped_missing_odds += 1
            continue

        odds = side_moneyline(row, side)
        win_profit = american_odds_profit(odds)
        if win_profit is None:
            skipped_missing_odds += 1
            continue

        won = side == row.get("actual_winner")
        profit = win_profit if won else -1.0
        profits.append(profit)
        edge = side_edge(row, side)
        if edge is not None:
            edges.append(edge)
        if won:
            wins += 1
        else:
            losses += 1
        bet_rows.append(
            {
                "game_id": row.get("game_id"),
                "game_date": row.get("game_date"),
                "bet_side": side,
                "actual_winner": row.get("actual_winner"),
                "odds": odds,
                "profit": profit,
                "edge": edge,
            }
        )

    total_bets = len(profits)
    total_profit = sum(profits)
    return {
        "strategy": key,
        "label": label,
        "selected_rows": selected_rows,
        "total_bets": total_bets,
        "skipped_missing_odds": skipped_missing_odds,
        "wins": wins,
        "losses": losses,
        "win_rate": wins / total_bets if total_bets else None,
        "profit_loss_units": total_profit,
        "roi": total_profit / total_bets if total_bets else None,
        "average_edge": sum(edges) / len(edges) if edges else None,
        "max_drawdown": max_drawdown(profits),
        "bets": bet_rows,
    }


def max_drawdown(profits: list[float]) -> float | None:
    if not profits:
        return None
    peak = 0.0
    cumulative = 0.0
    worst_drawdown = 0.0
    for profit in profits:
        cumulative += profit
        peak = max(peak, cumulative)
        worst_drawdown = min(worst_drawdown, cumulative - peak)
    return abs(worst_drawdown)


def backtest_from_store(store: PredictionStore | None = None) -> dict[str, Any]:
    return backtest_predictions(load_past_predictions(store=store))


def save_backtest(
    payload: dict[str, Any],
    output_path: Path = BACKTEST_RESULTS_FILE,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def load_saved_backtest(
    path: Path = BACKTEST_RESULTS_FILE,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Backtest file must contain an object: {path}")
    return payload

