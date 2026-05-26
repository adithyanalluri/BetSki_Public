from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from src.odds.implied_probability import american_odds_to_implied_probability


EASTERN = ZoneInfo("America/New_York")
NBA_TEAM_ABBREVIATIONS = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}

NBA_ABBREVIATIONS = set(NBA_TEAM_ABBREVIATIONS.values())


def normalize_team_name(team_name: str) -> str:
    """Normalize NBA team names from sportsbook data into abbreviations."""
    if not isinstance(team_name, str):
        raise TypeError("team_name must be a string")

    normalized_name = team_name.strip()
    if not normalized_name:
        raise ValueError("team_name cannot be empty")

    for full_name, abbreviation in NBA_TEAM_ABBREVIATIONS.items():
        if normalized_name.casefold() == full_name.casefold():
            return abbreviation

    upper_name = normalized_name.upper()
    if upper_name in NBA_ABBREVIATIONS:
        return upper_name

    return normalized_name


def normalize_game_date(commence_time: str) -> str:
    """Normalize an odds commence timestamp into a YYYY-MM-DD game date."""
    if not isinstance(commence_time, str):
        raise TypeError("commence_time must be a string")

    timestamp = commence_time.strip()
    if not timestamp:
        raise ValueError("commence_time cannot be empty")

    try:
        parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if parsed_timestamp.tzinfo is not None:
            parsed_timestamp = parsed_timestamp.astimezone(EASTERN)
        return parsed_timestamp.date().isoformat()
    except ValueError:
        if "T" in timestamp:
            return timestamp.split("T", maxsplit=1)[0]
        return timestamp


def normalize_odds_response(raw_odds: list[dict]) -> list[dict]:
    """Normalize The Odds API response into internal sportsbook odds rows."""
    if not isinstance(raw_odds, list):
        raise TypeError("raw_odds must be a list")

    normalized_rows = []

    for game in raw_odds:
        if not isinstance(game, dict):
            continue

        try:
            home_team = normalize_team_name(game["home_team"])
            away_team = normalize_team_name(game["away_team"])
            game_date = normalize_game_date(game["commence_time"])
        except (KeyError, TypeError, ValueError):
            continue

        bookmakers = game.get("bookmakers")
        if not isinstance(bookmakers, list):
            continue

        for bookmaker in bookmakers:
            if not isinstance(bookmaker, dict):
                continue

            sportsbook = bookmaker.get("title")
            markets = bookmaker.get("markets")
            if not sportsbook or not isinstance(markets, list):
                continue

            home_moneyline = None
            away_moneyline = None

            for market in markets:
                if not isinstance(market, dict) or market.get("key") != "h2h":
                    continue

                outcomes = market.get("outcomes")
                if not isinstance(outcomes, list):
                    continue

                for outcome in outcomes:
                    if not isinstance(outcome, dict) or "price" not in outcome:
                        continue

                    try:
                        outcome_team = normalize_team_name(outcome["name"])
                    except (KeyError, TypeError, ValueError):
                        continue

                    if outcome_team == home_team:
                        home_moneyline = outcome["price"]
                    elif outcome_team == away_team:
                        away_moneyline = outcome["price"]

            if home_moneyline is None or away_moneyline is None:
                continue

            try:
                home_implied_probability = american_odds_to_implied_probability(
                    home_moneyline
                )
                away_implied_probability = american_odds_to_implied_probability(
                    away_moneyline
                )
            except (TypeError, ValueError):
                continue

            normalized_rows.append(
                {
                    "game_date": game_date,
                    "home_team": home_team,
                    "away_team": away_team,
                    "sportsbook": sportsbook,
                    "home_odds": home_moneyline,
                    "away_odds": away_moneyline,
                    "home_implied_probability": home_implied_probability,
                    "away_implied_probability": away_implied_probability,
                }
            )

    return normalized_rows
