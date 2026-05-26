from __future__ import annotations

import pytest

from src.odds.implied_probability import (
    american_odds_to_implied_probability,
    decimal_to_implied_probability,
)


def test_positive_american_odds_to_implied_probability() -> None:
    assert american_odds_to_implied_probability(150) == pytest.approx(0.4)


def test_negative_american_odds_to_implied_probability() -> None:
    assert american_odds_to_implied_probability(-200) == pytest.approx(2 / 3)


def test_zero_american_odds_raise_value_error() -> None:
    with pytest.raises(ValueError):
        american_odds_to_implied_probability(0)


@pytest.mark.parametrize("invalid_odds", ["+150", None, object()])
def test_american_odds_invalid_types_raise_type_error(invalid_odds: object) -> None:
    with pytest.raises(TypeError):
        american_odds_to_implied_probability(invalid_odds)  # type: ignore[arg-type]


def test_decimal_odds_to_implied_probability() -> None:
    assert decimal_to_implied_probability(2.5) == pytest.approx(0.4)


@pytest.mark.parametrize("decimal_odds", [1, 0, -1])
def test_decimal_odds_less_than_or_equal_to_one_raise_value_error(
    decimal_odds: int,
) -> None:
    with pytest.raises(ValueError):
        decimal_to_implied_probability(decimal_odds)


@pytest.mark.parametrize("invalid_decimal_odds", ["2.5", None, object()])
def test_decimal_odds_invalid_types_raise_type_error(
    invalid_decimal_odds: object,
) -> None:
    with pytest.raises(TypeError):
        decimal_to_implied_probability(invalid_decimal_odds)  # type: ignore[arg-type]

