from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CALIBRATED_MODEL_PATH, FEATURE_COLUMNS_PATH, MODEL_PATH  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402


@dataclass(frozen=True)
class LoadedModel:
    model: object
    path: Path
    artifact_name: str


def load_model(model_path: Path = MODEL_PATH):
    """Load a specific trained model artifact."""
    model_path = StorageService().load_file(str(model_path), "artifacts")
    print(f"Prediction model artifact loaded: {model_path.name}")
    return joblib.load(model_path)


def load_preferred_model(
    model_path: Path = MODEL_PATH,
    calibrated_model_path: Path = CALIBRATED_MODEL_PATH,
) -> LoadedModel:
    """Load calibrated_model.pkl when present, otherwise fall back to model.pkl."""
    storage = StorageService()
    try:
        selected_path = storage.load_file(str(calibrated_model_path), "artifacts")
        artifact_name = "calibrated_model"
    except FileNotFoundError:
        selected_path = storage.load_file(str(model_path), "artifacts")
        artifact_name = "raw_model"

    print(
        "Prediction model artifact selected: "
        f"{artifact_name} ({selected_path.name})"
    )
    return LoadedModel(
        model=joblib.load(selected_path),
        path=selected_path,
        artifact_name=artifact_name,
    )


def load_feature_columns(feature_columns_path: Path = FEATURE_COLUMNS_PATH) -> list[str]:
    """Load the ordered feature columns used during training."""
    feature_columns_path = StorageService().load_file(
        str(feature_columns_path),
        "artifacts",
    )
    with feature_columns_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def predict_home_win_probability(
    row: pd.DataFrame | pd.Series,
    model_path: Path = MODEL_PATH,
    calibrated_model_path: Path = CALIBRATED_MODEL_PATH,
    feature_columns_path: Path = FEATURE_COLUMNS_PATH,
) -> float:
    """Predict P(home_team wins) for one game row."""
    loaded_model = load_preferred_model(
        model_path=model_path,
        calibrated_model_path=calibrated_model_path,
    )
    model = loaded_model.model
    feature_columns = load_feature_columns(feature_columns_path)

    if isinstance(row, pd.Series):
        features = row.to_frame().T
    else:
        features = row.copy()

    if len(features) != 1:
        raise ValueError("predict_home_win_probability expects exactly one row.")

    missing_columns = set(feature_columns).difference(features.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Input row is missing required feature columns: {missing}")

    positive_class_index = list(model.classes_).index(1)
    probability = model.predict_proba(features.loc[:, feature_columns])[
        :,
        positive_class_index,
    ][0]
    return float(probability)
