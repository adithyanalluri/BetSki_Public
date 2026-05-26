from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.model_comparison import (  # noqa: E402
    GRADIENT_BOOSTING_MODEL_PATH,
    MODEL_COMPARISON_PATH,
    build_model_comparison,
    format_comparison_summary,
    save_experiment_artifacts,
)


def main() -> None:
    experimental_model, payload = build_model_comparison()
    save_experiment_artifacts(experimental_model, payload)

    print(format_comparison_summary(payload))
    print(f"Saved experimental model to {GRADIENT_BOOSTING_MODEL_PATH}")
    print(f"Saved model comparison to {MODEL_COMPARISON_PATH}")


if __name__ == "__main__":
    main()
