from __future__ import annotations

from src.odds.fetch_odds import fetch_nba_odds
from src.odds.normalize_odds import normalize_odds_response
from src.odds.odds_store import save_latest_odds, save_odds_snapshot


def refresh_latest_odds() -> list[dict]:
    """Fetch raw sportsbook odds and persist a normalized local snapshot."""
    raw_odds = fetch_nba_odds()
    normalized_odds = normalize_odds_response(raw_odds)
    save_latest_odds(raw_odds)
    save_odds_snapshot(normalized_odds)
    return normalized_odds


if __name__ == "__main__":
    odds = refresh_latest_odds()
    print(f"Saved {len(odds)} sportsbook odds rows.")
