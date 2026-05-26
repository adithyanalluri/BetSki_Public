from __future__ import annotations

import pytest

from src.odds import refresh_odds


def test_refresh_latest_odds_fetches_saves_and_returns_raw_odds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_odds = [{"id": "game-1"}, {"id": "game-2"}]
    normalized_odds = [{"game_date": "2026-05-17", "sportsbook": "DraftKings"}]
    calls = []

    monkeypatch.setattr(refresh_odds, "fetch_nba_odds", lambda: raw_odds)
    monkeypatch.setattr(
        refresh_odds,
        "normalize_odds_response",
        lambda odds: normalized_odds,
    )
    monkeypatch.setattr(
        refresh_odds,
        "save_latest_odds",
        lambda odds: calls.append(("latest", odds)),
    )
    monkeypatch.setattr(
        refresh_odds,
        "save_odds_snapshot",
        lambda odds: calls.append(("snapshot", odds)),
    )

    result = refresh_odds.refresh_latest_odds()

    assert result == normalized_odds
    assert calls == [
        ("latest", raw_odds),
        ("snapshot", normalized_odds),
    ]


def test_refresh_latest_odds_fetch_error_bubbles_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_fetch_nba_odds() -> list[dict]:
        raise RuntimeError("fetch failed")

    monkeypatch.setattr(refresh_odds, "fetch_nba_odds", fake_fetch_nba_odds)

    with pytest.raises(RuntimeError, match="fetch failed"):
        refresh_odds.refresh_latest_odds()
