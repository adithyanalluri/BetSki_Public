from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.model_evaluator import (  # noqa: E402
    MODEL_EVALUATION_FILE,
    evaluate_from_store,
    save_evaluation,
)


def _format_percent(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def main() -> None:
    payload = evaluate_from_store()
    output_path = save_evaluation(payload)
    metrics = payload["core_metrics"]
    coverage = payload["market_coverage"]

    print("Model evaluation complete.")
    print(f"Completed predictions: {payload['total_completed_predictions']}")
    print(f"Model accuracy: {_format_percent(metrics['model_accuracy'])}")
    print(
        "Sportsbook favorite accuracy: "
        f"{_format_percent(metrics['sportsbook_favorite_accuracy'])}"
    )
    print(f"Brier score: {metrics['brier_score']}")
    print(f"Log loss: {metrics['log_loss']}")
    print(
        "Rows with market probabilities: "
        f"{coverage['rows_with_market_probabilities']}"
    )
    print(f"Saved evaluation JSON to {output_path}")


if __name__ == "__main__":
    main()
