from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.logistic_tuning import (  # noqa: E402
    BEST_TUNED_LOGISTIC_MODEL_PATH,
    LOGISTIC_TUNING_RESULTS_PATH,
    format_tuning_summary,
    run_logistic_tuning,
    save_tuning_artifacts,
)


def main() -> None:
    tuned_model, payload = run_logistic_tuning()
    save_tuning_artifacts(tuned_model, payload)

    print(format_tuning_summary(payload))
    print(f"Saved tuned logistic model to {BEST_TUNED_LOGISTIC_MODEL_PATH}")
    print(f"Saved tuning results to {LOGISTIC_TUNING_RESULTS_PATH}")


if __name__ == "__main__":
    main()
