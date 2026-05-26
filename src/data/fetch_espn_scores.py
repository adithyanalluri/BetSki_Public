from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import httpx
import pandas as pd


ESPN_NBA_SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)
ESPN_TIMEOUT_SECONDS = 15
ESPN_MAX_ATTEMPTS = 2


def fetch_espn_nba_scores(date: str) -> list[dict[str, Any]]:
    """Fetch completed NBA scores from ESPN for one YYYY-MM-DD date."""
    game_date = datetime.strptime(date, "%Y-%m-%d").date()
    espn_date = game_date.strftime("%Y%m%d")
    params = {"dates": espn_date}

    for attempt in range(1, ESPN_MAX_ATTEMPTS + 1):
        try:
            response = httpx.get(
                ESPN_NBA_SCOREBOARD_URL,
                params=params,
                timeout=ESPN_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
            return _normalize_espn_scoreboard(payload, game_date.isoformat())
        except Exception as exc:  # noqa: BLE001
            print(
                "Warning: ESPN scoreboard fetch failed "
                f"for {game_date} attempt {attempt}/{ESPN_MAX_ATTEMPTS}: {exc}"
            )

    return []


def fetch_espn_nba_scores_range(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch completed ESPN NBA scores across an inclusive date range."""
    start = datetime.strptime(start_date, "%Y-%m-%d").date()
    end = datetime.strptime(end_date, "%Y-%m-%d").date()
    if start > end:
        return _empty_scores_frame()

    print(f"Fetching ESPN scores from {start.isoformat()} through {end.isoformat()}")
    rows: list[dict[str, Any]] = []
    current = start
    while current <= end:
        rows.extend(fetch_espn_nba_scores(current.isoformat()))
        current += timedelta(days=1)

    if not rows:
        scores = _empty_scores_frame()
    else:
        scores = pd.DataFrame(rows)
        scores = scores.drop_duplicates(subset=["game_id"], keep="last")
        scores = scores.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    print(f"ESPN completed games found: {len(scores)}")
    return scores


def _empty_scores_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "game_id",
            "game_date",
            "home_team",
            "away_team",
            "home_points",
            "away_points",
            "status",
            "actual_winner",
        ]
    )


def _normalize_espn_scoreboard(
    payload: dict[str, Any],
    game_date: str,
) -> list[dict[str, Any]]:
    rows = []
    for event in payload.get("events", []):
        competitions = event.get("competitions") or []
        if not competitions:
            continue

        competition = competitions[0]
        status = competition.get("status") or event.get("status") or {}
        if not _is_final_status(status):
            continue

        competitors = competition.get("competitors") or []
        home = _find_competitor(competitors, "home")
        away = _find_competitor(competitors, "away")
        if not home or not away:
            continue

        try:
            home_points = int(home["score"])
            away_points = int(away["score"])
        except (KeyError, TypeError, ValueError):
            continue

        home_team = _team_abbreviation(home)
        away_team = _team_abbreviation(away)
        if not home_team or not away_team:
            continue

        game_id = competition.get("id") or event.get("id")
        if not game_id:
            continue

        actual_winner = home_team if home_points > away_points else away_team
        rows.append(
            {
                "game_id": str(game_id),
                "game_date": game_date,
                "home_team": home_team,
                "away_team": away_team,
                "home_points": home_points,
                "away_points": away_points,
                "status": _status_text(status),
                "actual_winner": actual_winner,
            }
        )

    return rows


def _is_final_status(status: dict[str, Any]) -> bool:
    status_type = status.get("type") or {}
    state = str(status_type.get("state") or "").strip().lower()
    name = str(status_type.get("name") or "").strip().lower()
    detail = str(status_type.get("detail") or status.get("displayClock") or "")
    return bool(status_type.get("completed")) or state == "post" or name in {
        "status_final",
        "status_final_ot",
    } or detail.strip().lower().startswith("final")


def _status_text(status: dict[str, Any]) -> str:
    status_type = status.get("type") or {}
    return str(
        status_type.get("shortDetail")
        or status_type.get("detail")
        or status_type.get("description")
        or status_type.get("name")
        or "Final"
    )


def _find_competitor(
    competitors: list[dict[str, Any]],
    home_away: str,
) -> dict[str, Any] | None:
    for competitor in competitors:
        if str(competitor.get("homeAway") or "").lower() == home_away:
            return competitor
    return None


def _team_abbreviation(competitor: dict[str, Any]) -> str:
    team = competitor.get("team") or {}
    return str(team.get("abbreviation") or "").strip().upper()
