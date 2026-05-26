from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import config
from src.predictions.prediction_store import (
    load_latest_with_odds,
    save_latest_with_odds,
)
from src.services.s3_service import S3Service
from src.services.storage_service import StorageService


@pytest.fixture
def latest_with_odds_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    path = tmp_path / "predictions" / "latest_with_odds.json"
    monkeypatch.setattr(config, "PREDICTIONS_DIR", path.parent)
    monkeypatch.setattr(config, "LATEST_WITH_ODDS_FILE", path)
    monkeypatch.setattr(config, "S3_PREDICTIONS_PREFIX", "data/predictions")
    return path


@pytest.fixture
def local_storage(latest_with_odds_file: Path) -> StorageService:
    return StorageService(use_s3_storage=False)


def test_save_latest_with_odds_writes_json(
    latest_with_odds_file: Path,
    local_storage: StorageService,
) -> None:
    predictions = [
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "sportsbook": "DraftKings",
        }
    ]

    saved_path = save_latest_with_odds(predictions, storage=local_storage)

    assert saved_path == latest_with_odds_file
    assert json.loads(latest_with_odds_file.read_text(encoding="utf-8")) == predictions
    assert latest_with_odds_file.read_text(encoding="utf-8").startswith("[\n  {")
    assert local_storage.last_save_source == "LOCAL"


def test_load_latest_with_odds_returns_saved_data(
    latest_with_odds_file: Path,
    local_storage: StorageService,
) -> None:
    predictions = [{"game_id": "game-1"}, {"game_id": "game-2"}]
    save_latest_with_odds(predictions, storage=local_storage)

    assert load_latest_with_odds(storage=local_storage) == predictions
    assert local_storage.last_load_source == "LOCAL"


def test_load_latest_with_odds_returns_empty_list_when_file_missing(
    latest_with_odds_file: Path,
    local_storage: StorageService,
) -> None:
    assert load_latest_with_odds(storage=local_storage) == []


def test_save_latest_with_odds_invalid_input_raises_type_error(
    latest_with_odds_file: Path,
) -> None:
    with pytest.raises(TypeError):
        save_latest_with_odds({"game_id": "not-a-list"})  # type: ignore[arg-type]


def test_save_latest_with_odds_uploads_to_prediction_s3_key(
    latest_with_odds_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "S3_BUCKET_NAME", "test-bucket")
    monkeypatch.setattr(S3Service, "_create_client", lambda self: object())
    storage = StorageService(use_s3_storage=True)
    storage.s3_service.upload_file = Mock(return_value=True)
    predictions = [{"game_id": "game-1", "sportsbook": "DraftKings"}]

    saved_path = save_latest_with_odds(predictions, storage=storage)

    assert saved_path == latest_with_odds_file
    storage.s3_service.upload_file.assert_called_once_with(
        latest_with_odds_file,
        "data/predictions/latest_with_odds.json",
    )
    assert storage.last_save_source == "S3"


def test_load_latest_with_odds_downloads_from_prediction_s3_key(
    latest_with_odds_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "S3_BUCKET_NAME", "test-bucket")
    monkeypatch.setattr(S3Service, "_create_client", lambda self: object())
    storage = StorageService(use_s3_storage=True)
    predictions = [{"game_id": "game-1", "sportsbook": "FanDuel"}]

    def download_file(s3_key: str, local_path: Path) -> bool:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text(json.dumps(predictions), encoding="utf-8")
        return True

    storage.s3_service.download_file = Mock(side_effect=download_file)

    loaded = load_latest_with_odds(storage=storage)

    assert loaded == predictions
    storage.s3_service.download_file.assert_called_once_with(
        "data/predictions/latest_with_odds.json",
        latest_with_odds_file,
    )
    assert storage.last_load_source == "S3"
