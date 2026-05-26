from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.walk_forward_validation import (  # noqa: E402
    WALK_FORWARD_VALIDATION_PATH,
    format_walk_forward_summary,
    run_walk_forward_validation,
    save_walk_forward_results,
)


def main() -> None:
    payload = run_walk_forward_validation()
    save_walk_forward_results(payload)

    print(format_walk_forward_summary(payload))
    print(f"Saved walk-forward validation to {WALK_FORWARD_VALIDATION_PATH}")


if __name__ == "__main__":
    main()
