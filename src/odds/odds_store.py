from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import config


def _validate_odds(odds: list[dict]) -> None:
    if not isinstance(odds, list):
        raise TypeError("odds must be a list")


def ensure_odds_dirs() -> None:
    """Create local odds storage directories if they do not exist."""
    config.ODDS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.ODDS_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)


def save_latest_odds(odds: list[dict]) -> Path:
    """Save the current odds payload to the latest odds file."""
    _validate_odds(odds)
    ensure_odds_dirs()

    config.LATEST_ODDS_FILE.write_text(
        json.dumps(odds, indent=2),
        encoding="utf-8",
    )
    return config.LATEST_ODDS_FILE


def load_latest_odds() -> list[dict]:
    """Load the latest odds payload from local storage."""
    if not config.LATEST_ODDS_FILE.exists():
        return []

    return json.loads(config.LATEST_ODDS_FILE.read_text(encoding="utf-8"))


def save_odds_snapshot(
    odds: list[dict],
    snapshot_date: date | None = None,
) -> Path:
    """Save normalized odds payload to the local raw snapshot file."""
    _validate_odds(odds)
    ensure_odds_dirs()

    snapshot_day = snapshot_date or date.today()
    dated_snapshot_path = config.ODDS_SNAPSHOTS_DIR / f"{snapshot_day.isoformat()}.json"
    snapshot_payload = json.dumps(odds, indent=2)
    config.RAW_ODDS_SNAPSHOT_FILE.write_text(
        snapshot_payload,
        encoding="utf-8",
    )
    dated_snapshot_path.write_text(
        snapshot_payload,
        encoding="utf-8",
    )
    return config.RAW_ODDS_SNAPSHOT_FILE


def load_odds_snapshot() -> list[dict]:
    """Load the normalized odds snapshot from local raw storage."""
    if not config.RAW_ODDS_SNAPSHOT_FILE.exists():
        return []

    payload = json.loads(config.RAW_ODDS_SNAPSHOT_FILE.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(
            f"Odds snapshot file must contain a list: {config.RAW_ODDS_SNAPSHOT_FILE}"
        )
    return payload
