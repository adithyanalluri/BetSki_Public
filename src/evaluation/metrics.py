from __future__ import annotations

import math
from typing import Any, Iterable


CONFIDENCE_BUCKETS = [
    (0.50, 0.55, "50-55%"),
    (0.55, 0.60, "55-60%"),
    (0.60, 0.65, "60-65%"),
    (0.65, 0.70, "65-70%"),
    (0.70, 0.75, "70-75%"),
    (0.75, 0.80, "75-80%"),
    (0.80, 1.01, "80%+"),
]


def safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def safe_probability(value: Any) -> float | None:
    number = safe_float(value)
    if number is None or number < 0 or number > 1:
        return None
    return number


def mean(values: Iterable[float]) -> float | None:
    clean_values = [value for value in values if value is not None]
    if not clean_values:
        return None
    return sum(clean_values) / len(clean_values)


def accuracy(correct_values: Iterable[bool]) -> float | None:
    values = list(correct_values)
    if not values:
        return None
    return sum(1 for value in values if value) / len(values)


def model_pick_probability(row: dict[str, Any]) -> float | None:
    predicted_winner = str(row.get("predicted_winner") or "")
    if predicted_winner == str(row.get("home_team") or ""):
        return safe_probability(row.get("home_win_probability"))
    if predicted_winner == str(row.get("away_team") or ""):
        return safe_probability(row.get("away_win_probability"))

    home_probability = safe_probability(row.get("home_win_probability"))
    away_probability = safe_probability(row.get("away_win_probability"))
    if home_probability is None or away_probability is None:
        return None
    return max(home_probability, away_probability)


def home_outcome(row: dict[str, Any]) -> int | None:
    if row.get("actual_winner") == row.get("home_team"):
        return 1
    if row.get("actual_winner") == row.get("away_team"):
        return 0
    return None


def brier_score(rows: Iterable[dict[str, Any]]) -> float | None:
    scores = []
    for row in rows:
        y_true = home_outcome(row)
        probability = safe_probability(row.get("home_win_probability"))
        if y_true is None or probability is None:
            continue
        scores.append((probability - y_true) ** 2)
    return mean(scores)


def log_loss(rows: Iterable[dict[str, Any]], epsilon: float = 1e-15) -> float | None:
    losses = []
    for row in rows:
        y_true = home_outcome(row)
        probability = safe_probability(row.get("home_win_probability"))
        if y_true is None or probability is None:
            continue
        probability = min(max(probability, epsilon), 1 - epsilon)
        losses.append(
            -(
                y_true * math.log(probability)
                + (1 - y_true) * math.log(1 - probability)
            )
        )
    return mean(losses)


def market_favorite(row: dict[str, Any]) -> str | None:
    home_market = safe_probability(row.get("market_home_probability"))
    away_market = safe_probability(row.get("market_away_probability"))
    if home_market is None or away_market is None:
        return None
    if home_market >= away_market:
        return row.get("home_team")
    return row.get("away_team")


def market_confidence(row: dict[str, Any]) -> float | None:
    home_market = safe_probability(row.get("market_home_probability"))
    away_market = safe_probability(row.get("market_away_probability"))
    if home_market is None or away_market is None:
        return None
    return max(home_market, away_market)


def confidence_bucket(probability: float | None) -> str | None:
    if probability is None:
        return None
    for lower, upper, label in CONFIDENCE_BUCKETS:
        if lower <= probability < upper:
            return label
    return None


def summarize_risk_levels(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        risk_level = str(row.get("risk_level") or "Unknown")
        grouped.setdefault(risk_level, []).append(row)

    summaries = []
    for risk_level in sorted(grouped):
        bucket_rows = grouped[risk_level]
        summaries.append(
            {
                "risk_level": risk_level,
                "count": len(bucket_rows),
                "accuracy": accuracy(
                    row.get("predicted_winner") == row.get("actual_winner")
                    for row in bucket_rows
                ),
                "average_confidence": mean(
                    confidence
                    for row in bucket_rows
                    if (confidence := model_pick_probability(row)) is not None
                ),
            }
        )
    return summaries


def summarize_confidence_buckets(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = {label: [] for _, _, label in CONFIDENCE_BUCKETS}
    unknown_rows = []
    for row in rows:
        probability = model_pick_probability(row)
        bucket = confidence_bucket(probability)
        if bucket is None:
            unknown_rows.append(row)
        else:
            grouped[bucket].append(row)

    summaries = []
    for _, _, label in CONFIDENCE_BUCKETS:
        bucket_rows = grouped[label]
        summaries.append(
            {
                "bucket": label,
                "count": len(bucket_rows),
                "accuracy": accuracy(
                    row.get("predicted_winner") == row.get("actual_winner")
                    for row in bucket_rows
                ),
                "average_predicted_probability": mean(
                    confidence
                    for row in bucket_rows
                    if (confidence := model_pick_probability(row)) is not None
                ),
            }
        )

    if unknown_rows:
        summaries.append(
            {
                "bucket": "Unknown",
                "count": len(unknown_rows),
                "accuracy": accuracy(
                    row.get("predicted_winner") == row.get("actual_winner")
                    for row in unknown_rows
                ),
                "average_predicted_probability": None,
            }
        )
    return summaries

