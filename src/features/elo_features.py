from __future__ import annotations

import pandas as pd

from src.features.rolling_features import _prepare_games


DEFAULT_ELO = 1500.0
ELO_K_FACTOR = 20.0
ELO_FEATURE_COLUMNS = ["home_elo", "away_elo", "elo_diff"]


def expected_score(team_elo: float, opponent_elo: float) -> float:
    """Return the standard ELO expected score for one team."""
    return 1.0 / (1.0 + 10 ** ((opponent_elo - team_elo) / 400.0))


def calculate_elo_update(
    home_elo: float,
    away_elo: float,
    home_win: int,
    k_factor: float = ELO_K_FACTOR,
) -> tuple[float, float]:
    """Update home and away ELO ratings after a completed game."""
    home_expected = expected_score(home_elo, away_elo)
    away_expected = 1.0 - home_expected
    home_actual = float(home_win)
    away_actual = 1.0 - home_actual

    updated_home_elo = home_elo + k_factor * (home_actual - home_expected)
    updated_away_elo = away_elo + k_factor * (away_actual - away_expected)
    return updated_home_elo, updated_away_elo


def _rating_for_team(ratings: dict[str, float], team: str, default_elo: float) -> float:
    return ratings.get(team, default_elo)


def _elo_row(
    game_id: str,
    home_elo: float,
    away_elo: float,
) -> dict[str, float | str]:
    return {
        "game_id": game_id,
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": home_elo - away_elo,
    }


def _apply_completed_games(
    games: pd.DataFrame,
    ratings: dict[str, float],
    default_elo: float,
    k_factor: float,
) -> None:
    for game in games.sort_values("game_id").itertuples(index=False):
        home_elo = _rating_for_team(ratings, game.home_team, default_elo)
        away_elo = _rating_for_team(ratings, game.away_team, default_elo)
        updated_home_elo, updated_away_elo = calculate_elo_update(
            home_elo=home_elo,
            away_elo=away_elo,
            home_win=int(game.home_win),
            k_factor=k_factor,
        )
        ratings[game.home_team] = updated_home_elo
        ratings[game.away_team] = updated_away_elo


def build_elo_features(
    games: pd.DataFrame,
    default_elo: float = DEFAULT_ELO,
    k_factor: float = ELO_K_FACTOR,
) -> pd.DataFrame:
    """Build pre-game ELO features for completed games.

    Games sharing a date all receive ratings from the start of that date. Ratings
    are updated only after those same-day feature rows are emitted, preventing
    results from one game on a date from leaking into another game on that date.
    """
    games = _prepare_games(games).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    ratings: dict[str, float] = {}
    rows: list[dict[str, float | str]] = []

    for _, same_date_games in games.groupby("game_date", sort=True):
        same_date_games = same_date_games.sort_values("game_id")

        for game in same_date_games.itertuples(index=False):
            home_elo = _rating_for_team(ratings, game.home_team, default_elo)
            away_elo = _rating_for_team(ratings, game.away_team, default_elo)
            rows.append(_elo_row(game.game_id, home_elo, away_elo))

        _apply_completed_games(
            games=same_date_games,
            ratings=ratings,
            default_elo=default_elo,
            k_factor=k_factor,
        )

    if not rows:
        return pd.DataFrame(columns=ELO_FEATURE_COLUMNS).rename_axis("game_id")

    return pd.DataFrame(rows).set_index("game_id").sort_index()


def build_current_elos(
    completed_games: pd.DataFrame,
    as_of_date: pd.Timestamp | str | None = None,
    default_elo: float = DEFAULT_ELO,
    k_factor: float = ELO_K_FACTOR,
) -> dict[str, float]:
    """Return team ELO ratings after completed games before as_of_date."""
    games = _prepare_games(completed_games).sort_values(["game_date", "game_id"])
    if as_of_date is not None:
        games = games[games["game_date"] < pd.Timestamp(as_of_date)]

    ratings: dict[str, float] = {}
    for _, same_date_games in games.groupby("game_date", sort=True):
        _apply_completed_games(
            games=same_date_games,
            ratings=ratings,
            default_elo=default_elo,
            k_factor=k_factor,
        )
    return ratings


def build_future_elo_features(
    completed_games: pd.DataFrame,
    upcoming_games: pd.DataFrame,
    default_elo: float = DEFAULT_ELO,
    k_factor: float = ELO_K_FACTOR,
) -> pd.DataFrame:
    """Build ELO features for upcoming games using completed games before each date."""
    completed = _prepare_games(completed_games).sort_values(["game_date", "game_id"])
    upcoming = upcoming_games.copy()
    upcoming["game_id"] = upcoming["game_id"].astype(str)
    upcoming["game_date"] = pd.to_datetime(upcoming["game_date"], errors="coerce")
    upcoming = upcoming.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    completed_by_date = {
        game_date: games
        for game_date, games in completed.groupby("game_date", sort=True)
    }
    completed_dates = list(completed_by_date)
    completed_date_index = 0
    ratings: dict[str, float] = {}
    rows: list[dict[str, float | str]] = []

    for upcoming_date, same_date_upcoming in upcoming.groupby("game_date", sort=True):
        while (
            completed_date_index < len(completed_dates)
            and completed_dates[completed_date_index] < upcoming_date
        ):
            _apply_completed_games(
                games=completed_by_date[completed_dates[completed_date_index]],
                ratings=ratings,
                default_elo=default_elo,
                k_factor=k_factor,
            )
            completed_date_index += 1

        for game in same_date_upcoming.sort_values("game_id").itertuples(index=False):
            home_elo = _rating_for_team(ratings, game.home_team, default_elo)
            away_elo = _rating_for_team(ratings, game.away_team, default_elo)
            rows.append(_elo_row(game.game_id, home_elo, away_elo))

    if not rows:
        return pd.DataFrame(columns=ELO_FEATURE_COLUMNS).rename_axis("game_id")

    return pd.DataFrame(rows).set_index("game_id").sort_index()
