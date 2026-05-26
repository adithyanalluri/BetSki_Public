from __future__ import annotations

from typing import Any

import pytest
import requests

import config
from src.odds.fetch_odds import fetch_nba_odds


class FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:
        return self._payload


def test_fetch_nba_odds_missing_api_key_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "ODDS_API_KEY", "")

    with pytest.raises(RuntimeError, match="ODDS_API_KEY"):
        fetch_nba_odds()


def test_fetch_nba_odds_success_returns_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_payload = [{"id": "game-1"}]
    captured_request = {}

    def fake_get(url: str, **kwargs: Any) -> FakeResponse:
        captured_request["url"] = url
        captured_request.update(kwargs)
        return FakeResponse(200, expected_payload)

    monkeypatch.setattr(config, "ODDS_API_KEY", "test-key")
    monkeypatch.setattr(config, "ODDS_API_BASE_URL", "https://example.test/v4")
    monkeypatch.setattr(config, "ODDS_SPORT_KEY", "basketball_nba")
    monkeypatch.setattr(config, "ODDS_API_REGION", "us")
    monkeypatch.setattr(config, "ODDS_API_MARKETS", "h2h")
    monkeypatch.setattr(config, "ODDS_API_TIMEOUT_SECONDS", 10)
    monkeypatch.setattr("src.odds.fetch_odds.requests.get", fake_get)

    odds = fetch_nba_odds()

    assert odds == expected_payload
    assert captured_request["url"] == (
        "https://example.test/v4/sports/basketball_nba/odds"
    )
    assert captured_request["params"] == {
        "apiKey": "test-key",
        "regions": "us",
        "markets": "h2h",
        "oddsFormat": "american",
    }
    assert captured_request["timeout"] == 10


def test_fetch_nba_odds_non_200_response_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(url: str, **kwargs: Any) -> FakeResponse:
        return FakeResponse(401, {"message": "unauthorized"})

    monkeypatch.setattr(config, "ODDS_API_KEY", "test-key")
    monkeypatch.setattr("src.odds.fetch_odds.requests.get", fake_get)

    with pytest.raises(RuntimeError, match="HTTP 401"):
        fetch_nba_odds()


def test_fetch_nba_odds_request_error_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_get(url: str, **kwargs: Any) -> FakeResponse:
        raise requests.Timeout("request timed out")

    monkeypatch.setattr(config, "ODDS_API_KEY", "test-key")
    monkeypatch.setattr("src.odds.fetch_odds.requests.get", fake_get)

    with pytest.raises(RuntimeError, match="Failed to fetch sportsbook odds"):
        fetch_nba_odds()
