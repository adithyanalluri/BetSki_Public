from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

import config
from src.odds.odds_store import (
    ensure_odds_dirs,
    load_odds_snapshot,
    load_latest_odds,
    save_latest_odds,
    save_odds_snapshot,
)


@pytest.fixture
def odds_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path, Path]:
    odds_data_dir = tmp_path / "odds"
    snapshots_dir = odds_data_dir / "odds_snapshots"
    latest_file = odds_data_dir / "latest_odds.json"
    raw_data_dir = tmp_path / "raw"
    raw_snapshot_file = raw_data_dir / "odds_snapshot.json"

    monkeypatch.setattr(config, "ODDS_DATA_DIR", odds_data_dir)
    monkeypatch.setattr(config, "ODDS_SNAPSHOTS_DIR", snapshots_dir)
    monkeypatch.setattr(config, "LATEST_ODDS_FILE", latest_file)
    monkeypatch.setattr(config, "RAW_DATA_DIR", raw_data_dir)
    monkeypatch.setattr(config, "RAW_ODDS_SNAPSHOT_FILE", raw_snapshot_file)

    return odds_data_dir, snapshots_dir, latest_file


def test_ensure_odds_dirs_creates_expected_folders(
    odds_paths: tuple[Path, Path, Path],
) -> None:
    odds_data_dir, snapshots_dir, _ = odds_paths

    ensure_odds_dirs()

    assert odds_data_dir.is_dir()
    assert snapshots_dir.is_dir()


def test_save_latest_odds_writes_json(
    odds_paths: tuple[Path, Path, Path],
) -> None:
    _, _, latest_file = odds_paths
    odds = [{"id": "game-1", "bookmakers": []}]

    saved_path = save_latest_odds(odds)

    assert saved_path == latest_file
    assert json.loads(latest_file.read_text(encoding="utf-8")) == odds
    assert latest_file.read_text(encoding="utf-8").startswith("[\n  {")


def test_load_latest_odds_returns_saved_data(
    odds_paths: tuple[Path, Path, Path],
) -> None:
    odds = [{"id": "game-1"}, {"id": "game-2"}]
    save_latest_odds(odds)

    assert load_latest_odds() == odds


def test_load_latest_odds_returns_empty_list_when_file_missing(
    odds_paths: tuple[Path, Path, Path],
) -> None:
    assert load_latest_odds() == []


def test_save_odds_snapshot_writes_dated_file(
    odds_paths: tuple[Path, Path, Path],
) -> None:
    _, snapshots_dir, _ = odds_paths
    odds = [{"id": "game-1"}]
    snapshot_day = date(2026, 5, 17)

    saved_path = save_odds_snapshot(odds, snapshot_day)

    assert saved_path == config.RAW_ODDS_SNAPSHOT_FILE
    assert json.loads(saved_path.read_text(encoding="utf-8")) == odds
    dated_path = snapshots_dir / "2026-05-17.json"
    assert json.loads(dated_path.read_text(encoding="utf-8")) == odds


def test_load_odds_snapshot_returns_saved_data(
    odds_paths: tuple[Path, Path, Path],
) -> None:
    odds = [{"game_date": "2026-05-17", "sportsbook": "DraftKings"}]
    save_odds_snapshot(odds)

    assert load_odds_snapshot() == odds


@pytest.mark.parametrize("store_function", [save_latest_odds, save_odds_snapshot])
def test_invalid_odds_input_raises_type_error(
    odds_paths: tuple[Path, Path, Path],
    store_function: object,
) -> None:
    with pytest.raises(TypeError):
        store_function({"id": "not-a-list"})  # type: ignore[operator]
