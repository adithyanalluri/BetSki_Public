from __future__ import annotations

import pytest

from src.odds.normalize_odds import (
    normalize_game_date,
    normalize_odds_response,
    normalize_team_name,
)


@pytest.mark.parametrize(
    ("team_name", "expected"),
    [
        ("Atlanta Hawks", "ATL"),
        ("Boston Celtics", "BOS"),
        ("Brooklyn Nets", "BKN"),
        ("Charlotte Hornets", "CHA"),
        ("Chicago Bulls", "CHI"),
        ("Cleveland Cavaliers", "CLE"),
        ("Dallas Mavericks", "DAL"),
        ("Denver Nuggets", "DEN"),
        ("Detroit Pistons", "DET"),
        ("Golden State Warriors", "GSW"),
        ("Houston Rockets", "HOU"),
        ("Indiana Pacers", "IND"),
        ("Los Angeles Clippers", "LAC"),
        ("Los Angeles Lakers", "LAL"),
        ("Memphis Grizzlies", "MEM"),
        ("Miami Heat", "MIA"),
        ("Milwaukee Bucks", "MIL"),
        ("Minnesota Timberwolves", "MIN"),
        ("New Orleans Pelicans", "NOP"),
        ("New York Knicks", "NYK"),
        ("Oklahoma City Thunder", "OKC"),
        ("Orlando Magic", "ORL"),
        ("Philadelphia 76ers", "PHI"),
        ("Phoenix Suns", "PHX"),
        ("Portland Trail Blazers", "POR"),
        ("Sacramento Kings", "SAC"),
        ("San Antonio Spurs", "SAS"),
        ("Toronto Raptors", "TOR"),
        ("Utah Jazz", "UTA"),
        ("Washington Wizards", "WAS"),
    ],
)
def test_normalize_team_name_full_nba_team_names(
    team_name: str,
    expected: str,
) -> None:
    assert normalize_team_name(team_name) == expected


@pytest.mark.parametrize(
    ("team_name", "expected"),
    [
        ("bos", "BOS"),
        ("lal", "LAL"),
        ("gsw", "GSW"),
    ],
)
def test_normalize_team_name_abbreviations_are_uppercased(
    team_name: str,
    expected: str,
) -> None:
    assert normalize_team_name(team_name) == expected


def test_normalize_team_name_strips_whitespace() -> None:
    assert normalize_team_name("  Boston Celtics  ") == "BOS"


def test_normalize_team_name_lowercase_full_name() -> None:
    assert normalize_team_name("golden state warriors") == "GSW"


def test_normalize_game_date_from_iso_timestamp() -> None:
    assert normalize_game_date("2026-05-18T23:00:00Z") == "2026-05-18"


def test_normalize_game_date_uses_eastern_game_date_for_utc_timestamp() -> None:
    assert normalize_game_date("2026-05-18T00:30:00Z") == "2026-05-17"


@pytest.mark.parametrize("invalid_team_name", [None, 123, object()])
def test_normalize_team_name_invalid_types_raise_type_error(
    invalid_team_name: object,
) -> None:
    with pytest.raises(TypeError):
        normalize_team_name(invalid_team_name)  # type: ignore[arg-type]


@pytest.mark.parametrize("empty_team_name", ["", "   "])
def test_normalize_team_name_empty_string_raises_value_error(
    empty_team_name: str,
) -> None:
    with pytest.raises(ValueError):
        normalize_team_name(empty_team_name)


def test_normalize_odds_response_one_game_one_bookmaker() -> None:
    raw_odds = [
        {
            "home_team": "Boston Celtics",
            "away_team": "Los Angeles Lakers",
            "commence_time": "2026-05-18T23:00:00Z",
            "bookmakers": [
                {
                    "title": "DraftKings",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Boston Celtics", "price": -140},
                                {"name": "Los Angeles Lakers", "price": 120},
                            ],
                        }
                    ],
                }
            ],
        }
    ]

    assert normalize_odds_response(raw_odds) == [
        {
            "game_date": "2026-05-18",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "home_odds": -140,
            "away_odds": 120,
            "home_implied_probability": pytest.approx(140 / 240),
            "away_implied_probability": pytest.approx(100 / 220),
        }
    ]


def test_normalize_odds_response_one_game_multiple_bookmakers() -> None:
    raw_odds = [
        {
            "home_team": "Boston Celtics",
            "away_team": "Los Angeles Lakers",
            "commence_time": "2026-05-18T23:00:00Z",
            "bookmakers": [
                {
                    "title": "DraftKings",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Boston Celtics", "price": -140},
                                {"name": "Los Angeles Lakers", "price": 120},
                            ],
                        }
                    ],
                },
                {
                    "title": "FanDuel",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "BOS", "price": -135},
                                {"name": "LAL", "price": 115},
                            ],
                        }
                    ],
                },
            ],
        }
    ]

    assert normalize_odds_response(raw_odds) == [
        {
            "game_date": "2026-05-18",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "home_odds": -140,
            "away_odds": 120,
            "home_implied_probability": pytest.approx(140 / 240),
            "away_implied_probability": pytest.approx(100 / 220),
        },
        {
            "game_date": "2026-05-18",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "FanDuel",
            "home_odds": -135,
            "away_odds": 115,
            "home_implied_probability": pytest.approx(135 / 235),
            "away_implied_probability": pytest.approx(100 / 215),
        },
    ]


def test_normalize_odds_response_skips_non_h2h_markets() -> None:
    raw_odds = [
        {
            "home_team": "Boston Celtics",
            "away_team": "Los Angeles Lakers",
            "commence_time": "2026-05-18T23:00:00Z",
            "bookmakers": [
                {
                    "title": "DraftKings",
                    "markets": [
                        {
                            "key": "spreads",
                            "outcomes": [
                                {"name": "Boston Celtics", "price": -110},
                                {"name": "Los Angeles Lakers", "price": -110},
                            ],
                        }
                    ],
                }
            ],
        }
    ]

    assert normalize_odds_response(raw_odds) == []


def test_normalize_odds_response_skips_malformed_games_safely() -> None:
    raw_odds = [
        {"away_team": "Los Angeles Lakers", "commence_time": "missing-home"},
        None,
        {
            "home_team": "Boston Celtics",
            "away_team": "Los Angeles Lakers",
            "commence_time": "bad-bookmaker",
            "bookmakers": [
                None,
                {
                    "title": "DraftKings",
                    "markets": [
                        None,
                        {"key": "h2h", "outcomes": [None, {"price": -140}]},
                    ],
                },
            ],
        },
    ]

    assert normalize_odds_response(raw_odds) == []


def test_normalize_odds_response_skips_sportsbook_missing_one_side() -> None:
    raw_odds = [
        {
            "home_team": "Boston Celtics",
            "away_team": "Los Angeles Lakers",
            "commence_time": "2026-05-18T23:00:00Z",
            "bookmakers": [
                {
                    "title": "DraftKings",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Boston Celtics", "price": -140},
                            ],
                        }
                    ],
                }
            ],
        }
    ]

    assert normalize_odds_response(raw_odds) == []


@pytest.mark.parametrize("invalid_raw_odds", [None, {}, "not-a-list"])
def test_normalize_odds_response_non_list_input_raises_type_error(
    invalid_raw_odds: object,
) -> None:
    with pytest.raises(TypeError):
        normalize_odds_response(invalid_raw_odds)  # type: ignore[arg-type]
