from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PREDICTIONS_DIR, USE_S3_STORAGE  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    storage = StorageService()
    storage_mode = "S3" if USE_S3_STORAGE else "LOCAL"
    print(f"Storage mode: {storage_mode}")

    dataset_path = storage.load_file("all_games.csv", "processed")
    dataset_source = storage.last_load_source
    if dataset_path.exists():
        dataset = pd.read_csv(dataset_path, dtype={"game_id": str}, nrows=5)
        print(f"Loaded dataset from {dataset_source}: {dataset_path}")
        print(f"Sample rows loaded: {len(dataset)}")
    else:
        print(f"Dataset not found after {dataset_source} load attempt: {dataset_path}")

    prediction_path = PREDICTIONS_DIR / "storage_service_dummy_prediction.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_prediction = pd.DataFrame(
        [
            {
                "game_id": "storage-service-test",
                "home_win_probability": 0.5,
                "away_win_probability": 0.5,
            }
        ]
    )
    dummy_prediction.to_csv(prediction_path, index=False)
    storage.save_file(prediction_path, "predictions")
    print(f"Saved dummy prediction using {storage.last_save_source}: {prediction_path}")


if __name__ == "__main__":
    main()
