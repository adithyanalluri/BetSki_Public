from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import config
from config import PREDICTIONS_DIR
from src.services.storage_service import StorageService


LATEST_PREDICTIONS_FILE = PREDICTIONS_DIR / "latest_predictions.json"
PAST_PREDICTIONS_FILE = PREDICTIONS_DIR / "past_predictions.json"
LAST_UPDATED_FILE = PREDICTIONS_DIR / "last_updated.json"


def save_latest_with_odds(
    predictions_with_odds: list[dict],
    storage: StorageService | None = None,
) -> Path:
    if not isinstance(predictions_with_odds, list):
        raise TypeError("predictions_with_odds must be a list")

    storage = storage or StorageService()
    config.LATEST_WITH_ODDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with config.LATEST_WITH_ODDS_FILE.open("w", encoding="utf-8") as file:
        json.dump(predictions_with_odds, file, indent=2)
        file.write("\n")
    storage.save_file(config.LATEST_WITH_ODDS_FILE, "predictions")
    return config.LATEST_WITH_ODDS_FILE


def load_latest_with_odds(storage: StorageService | None = None) -> list[dict]:
    storage = storage or StorageService()

    try:
        path = storage.load_file(str(config.LATEST_WITH_ODDS_FILE), "predictions")
    except FileNotFoundError:
        return []

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, list):
        raise ValueError(
            f"Latest predictions with odds file must contain a list: "
            f"{path}"
        )
    return payload


class PredictionStore:
    """Read/write JSON prediction artifacts with S3 mirroring when enabled."""

    def __init__(self, storage: StorageService | None = None) -> None:
        self.storage = storage or StorageService()

    def save_artifacts(
        self,
        latest_predictions: list[dict[str, Any]],
        past_predictions: list[dict[str, Any]],
        status_payload: dict[str, Any],
    ) -> dict[str, Path]:
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        paths = {
            "latest": LATEST_PREDICTIONS_FILE,
            "past": PAST_PREDICTIONS_FILE,
            "status": LAST_UPDATED_FILE,
        }
        self._write_json(paths["latest"], latest_predictions)
        self._write_json(paths["past"], past_predictions)

        save_sources = []
        for path in (paths["latest"], paths["past"]):
            self.storage.save_file(path, "predictions")
            save_sources.append(self.storage.last_save_source)

        status_payload["source"] = (
            "S3" if save_sources and all(source == "S3" for source in save_sources) else "LOCAL"
        )
        self._write_json(paths["status"], status_payload)
        self.storage.save_file(paths["status"], "predictions")

        return paths

    def load_latest(self) -> tuple[list[dict[str, Any]], str]:
        return self._load_list("latest_predictions.json")

    def load_latest_with_odds(self) -> tuple[list[dict[str, Any]], str]:
        return self._load_list("latest_with_odds.json")

    def load_past(self) -> tuple[list[dict[str, Any]], str]:
        return self._load_list("past_predictions.json")

    def load_status(self) -> tuple[dict[str, Any], str]:
        path = self.storage.load_file("last_updated.json", "predictions")
        if not path.exists():
            raise FileNotFoundError(f"Prediction status file not found: {path}")
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, dict):
            raise ValueError(f"Prediction status file must contain an object: {path}")
        return payload, self.storage.last_load_source

    def _load_list(self, filename: str) -> tuple[list[dict[str, Any]], str]:
        path = self.storage.load_file(filename, "predictions")
        if not path.exists():
            raise FileNotFoundError(f"Prediction file not found: {path}")
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, list):
            raise ValueError(f"Prediction file must contain a list: {path}")
        return payload, self.storage.last_load_source

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        with path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
            file.write("\n")
