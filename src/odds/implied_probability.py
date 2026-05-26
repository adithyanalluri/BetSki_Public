from __future__ import annotations


def _validate_numeric(value: int | float, field_name: str) -> None:
    if not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be an int or float")


def american_odds_to_implied_probability(odds: int | float) -> float:
    """Convert American odds into implied probability."""
    _validate_numeric(odds, "odds")

    if odds == 0:
        raise ValueError("odds cannot be 0")

    if odds > 0:
        return float(100 / (odds + 100))

    abs_odds = abs(odds)
    return float(abs_odds / (abs_odds + 100))


def decimal_to_implied_probability(decimal_odds: int | float) -> float:
    """Convert decimal odds into implied probability."""
    _validate_numeric(decimal_odds, "decimal_odds")

    if decimal_odds <= 1:
        raise ValueError("decimal_odds must be greater than 1")

    return float(1 / decimal_odds)

