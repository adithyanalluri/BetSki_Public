from __future__ import annotations

import requests

import config


def fetch_nba_odds() -> list[dict]:
    """Fetch NBA moneyline odds from The Odds API."""
    if not config.ODDS_API_KEY:
        raise RuntimeError("ODDS_API_KEY is required to fetch sportsbook odds")

    endpoint = (
        f"{config.ODDS_API_BASE_URL}/sports/{config.ODDS_SPORT_KEY}/odds"
    )
    params = {
        "apiKey": config.ODDS_API_KEY,
        "regions": config.ODDS_API_REGION,
        "markets": config.ODDS_API_MARKETS,
        "oddsFormat": "american",
    }

    try:
        response = requests.get(
            endpoint,
            params=params,
            timeout=config.ODDS_API_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise RuntimeError("Failed to fetch sportsbook odds") from exc

    if response.status_code != 200:
        raise RuntimeError(
            f"Failed to fetch sportsbook odds: HTTP {response.status_code}"
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("Failed to parse sportsbook odds response") from exc

    if not isinstance(payload, list):
        raise RuntimeError("Unexpected sportsbook odds response format")

    return payload
