from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    CALIBRATED_MODEL_PATH,
    FEATURE_COLUMNS_PATH,
    MODEL_PATH,
    PROCESSED_DATA_DIR,
)
from src.explain.explanation_engine import (  # noqa: E402
    REQUIRED_EXPLANATION_COLUMNS,
    ExplanationEngine,
)
from src.models.predict import load_preferred_model  # noqa: E402
from src.risk.risk_engine import REQUIRED_CONTEXT_COLUMNS, RiskEngine  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402


FUTURE_FEATURES_FILE = PROCESSED_DATA_DIR / "future_features.csv"
METADATA_COLUMNS = [
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "season",
    "status",
]
RESPONSE_KEYS = [
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "home_win_probability",
    "away_win_probability",
    "predicted_winner",
    "risk_score",
    "risk_level",
    "reasons",
]


class FuturePredictionService:
    """Service for generating predictions for upcoming NBA games."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        calibrated_model_path: Path = CALIBRATED_MODEL_PATH,
        feature_columns_path: Path = FEATURE_COLUMNS_PATH,
        future_features_path: Path = FUTURE_FEATURES_FILE,
        future_features: pd.DataFrame | None = None,
    ) -> None:
        self.model_path = model_path
        self.calibrated_model_path = calibrated_model_path
        self.model_artifact_name = ""
        self.feature_columns_path = feature_columns_path
        self.future_features_path = future_features_path
        self._provided_future_features = future_features
        self.storage = StorageService()

        self._validate_required_files()
        self.model = self._load_model()
        self.feature_columns = self._load_feature_columns()
        self.future_features = self._load_future_features()
        self.risk_engine = RiskEngine()
        self.explanation_engine = ExplanationEngine()

        self._validate_model_feature_columns_present()
        self._validate_risk_fields_present()
        self._validate_explanation_fields_present()

    def predict_by_game_id(self, game_id: str) -> dict[str, Any]:
        """Predict home and away win probabilities for one upcoming game."""
        game = self._get_game_row(game_id)
        model_input = game.loc[self.feature_columns].to_frame().T

        positive_class_index = list(self.model.classes_).index(1)
        home_probability = float(
            self.model.predict_proba(model_input)[:, positive_class_index][0]
        )
        away_probability = 1 - home_probability

        home_team = str(game["home_team"])
        away_team = str(game["away_team"])
        predicted_winner = home_team if home_probability >= 0.5 else away_team

        risk = self.risk_engine.calculate_risk(
            self._build_risk_input(game, home_probability)
        )
        explanation = self.explanation_engine.generate_explanation(
            self._build_explanation_input(
                game=game,
                home_win_probability=home_probability,
                away_win_probability=away_probability,
                predicted_winner=predicted_winner,
                risk_score=risk["risk_score"],
                risk_level=risk["risk_level"],
            )
        )

        response = {
            "game_id": str(game["game_id"]),
            "game_date": str(game["game_date"]),
            "home_team": home_team,
            "away_team": away_team,
            "home_win_probability": home_probability,
            "away_win_probability": away_probability,
            "predicted_winner": predicted_winner,
            "risk_score": risk["risk_score"],
            "risk_level": risk["risk_level"],
            "reasons": explanation["reasons"],
        }
        self._validate_response(response)
        return response

    def _validate_required_files(self) -> None:
        self.feature_columns_path = self.storage.load_file(
            str(self.feature_columns_path),
            "artifacts",
        )
        required_files = {
            "feature columns file": self.feature_columns_path,
        }
        if self._provided_future_features is None:
            self.future_features_path = self.storage.load_file(
                str(self.future_features_path),
                "processed",
            )
            required_files["future feature dataset"] = self.future_features_path

        missing_files = [
            f"{label}: {path}"
            for label, path in required_files.items()
            if not path.exists()
        ]

        if missing_files:
            formatted_files = "\n".join(missing_files)
            raise FileNotFoundError(
                "FuturePredictionService could not find required files:\n"
                f"{formatted_files}\n"
                "Run future feature generation and model training before predicting."
            )

    def _load_model(self) -> Any:
        loaded_model = load_preferred_model(
            model_path=self.model_path,
            calibrated_model_path=self.calibrated_model_path,
        )
        self.model_path = loaded_model.path
        self.model_artifact_name = loaded_model.artifact_name
        return loaded_model.model

    def _load_feature_columns(self) -> list[str]:
        with self.feature_columns_path.open("r", encoding="utf-8") as file:
            feature_columns = json.load(file)

        if not isinstance(feature_columns, list) or not feature_columns:
            raise ValueError(
                "feature_columns.json must contain a non-empty list of model columns."
            )

        if not all(isinstance(column, str) for column in feature_columns):
            raise ValueError("feature_columns.json must contain only string column names.")

        return feature_columns

    def _load_future_features(self) -> pd.DataFrame:
        if self._provided_future_features is None:
            features = pd.read_csv(self.future_features_path, dtype={"game_id": str})
        else:
            features = self._provided_future_features.copy()

        if features.empty:
            raise ValueError(f"Future feature dataset is empty: {self.future_features_path}")

        missing_metadata = set(METADATA_COLUMNS).difference(features.columns)
        if missing_metadata:
            missing = ", ".join(sorted(missing_metadata))
            raise ValueError(f"Future feature dataset is missing metadata columns: {missing}")

        features = features.copy()
        features["game_id"] = features["game_id"].astype(str)
        features["game_date"] = pd.to_datetime(
            features["game_date"],
            errors="coerce",
        ).dt.date.astype(str)

        required_values = features[["game_id", "game_date", "home_team", "away_team"]]
        if required_values.isna().any().any():
            missing_counts = required_values.isna().sum()
            missing_counts = missing_counts[missing_counts > 0]
            raise ValueError(
                "Future feature dataset contains missing required values:\n"
                f"{missing_counts.to_string()}"
            )

        duplicate_game_ids = features["game_id"].duplicated().sum()
        if duplicate_game_ids:
            raise ValueError(
                f"Future feature dataset contains {duplicate_game_ids} duplicate game_id rows."
            )

        return features.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    def _validate_model_feature_columns_present(self) -> None:
        missing_columns = set(self.feature_columns).difference(self.future_features.columns)

        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(
                "Future feature dataset is missing columns required by the model: "
                f"{missing}"
            )

    def _validate_risk_fields_present(self) -> None:
        risk_feature_columns = set(REQUIRED_CONTEXT_COLUMNS) - {"home_win_probability"}
        missing_columns = risk_feature_columns.difference(self.future_features.columns)

        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(
                "Future feature dataset is missing columns required by RiskEngine: "
                f"{missing}"
            )

    def _validate_explanation_fields_present(self) -> None:
        explanation_columns = set(REQUIRED_EXPLANATION_COLUMNS) - {
            "home_win_probability",
        }
        missing_columns = explanation_columns.difference(self.future_features.columns)

        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(
                "Future feature dataset is missing columns required by ExplanationEngine: "
                f"{missing}"
            )

    def _build_risk_input(
        self,
        game: pd.Series,
        home_win_probability: float,
    ) -> dict[str, Any]:
        risk_input: dict[str, Any] = {"home_win_probability": home_win_probability}

        for column in REQUIRED_CONTEXT_COLUMNS:
            if column == "home_win_probability":
                continue
            risk_input[column] = game[column]

        return risk_input

    def _build_explanation_input(
        self,
        game: pd.Series,
        home_win_probability: float,
        away_win_probability: float,
        predicted_winner: str,
        risk_score: int,
        risk_level: str,
    ) -> dict[str, Any]:
        explanation_input: dict[str, Any] = {
            "home_team": str(game["home_team"]),
            "away_team": str(game["away_team"]),
            "home_win_probability": home_win_probability,
            "away_win_probability": away_win_probability,
            "predicted_winner": predicted_winner,
            "risk_score": risk_score,
            "risk_level": risk_level,
        }

        for column in REQUIRED_EXPLANATION_COLUMNS:
            if column in {"home_team", "away_team", "home_win_probability"}:
                continue
            explanation_input[column] = game[column]

        return explanation_input

    def _get_game_row(self, game_id: str) -> pd.Series:
        matches = self.future_features[self.future_features["game_id"] == str(game_id)]

        if matches.empty:
            raise ValueError(
                f"game_id {game_id} was not found in future feature dataset: "
                f"{self.future_features_path}"
            )

        if len(matches) > 1:
            raise ValueError(f"game_id {game_id} matched multiple future feature rows.")

        return matches.iloc[0]

    def _validate_response(self, response: dict[str, Any]) -> None:
        missing_keys = set(RESPONSE_KEYS).difference(response)
        if missing_keys:
            missing = ", ".join(sorted(missing_keys))
            raise ValueError(f"Future prediction response missing keys: {missing}")

        reasons = response["reasons"]
        if not isinstance(reasons, list):
            raise TypeError("Future prediction response reasons must be a list.")


if __name__ == "__main__":
    service = FuturePredictionService()
    sample_game_id = str(service.future_features.iloc[0]["game_id"])
    print(service.predict_by_game_id(sample_game_id))
