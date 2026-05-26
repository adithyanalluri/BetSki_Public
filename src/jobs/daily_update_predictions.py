from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.update_game_data import update_game_data  # noqa: E402
from src.predictions.generate_predictions import (  # noqa: E402
    generate_and_save_prediction_artifacts,
)


REQUIRED_S3_WORKER_ENV_VARS = [
    "AWS_REGION",
    "S3_BUCKET_NAME",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "NBA_API_TIMEOUT_SECONDS",
    "NBA_API_MAX_ATTEMPTS",
]


def _parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def _env_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def validate_worker_environment() -> None:
    """Fail early when the local/CI S3 update worker is not publish-ready."""
    if not _env_enabled("USE_S3_STORAGE"):
        return

    missing = [
        name
        for name in REQUIRED_S3_WORKER_ENV_VARS
        if not os.getenv(name, "").strip()
    ]
    if missing:
        missing_names = ", ".join(missing)
        raise RuntimeError(
            "USE_S3_STORAGE=true requires local/CI update worker environment "
            f"variables before publishing artifacts: {missing_names}"
        )


def run_daily_update(
    run_date: date | None = None,
    lookahead_days: int = 2,
    skip_data_refresh: bool = False,
) -> dict[str, object]:
    data_summary = None
    if not skip_data_refresh:
        data_summary = update_game_data(
            run_date=run_date,
            lookahead_days=lookahead_days,
        )

    prediction_summary = generate_and_save_prediction_artifacts(
        lookahead_days=lookahead_days,
    )
    return {
        "status": "success",
        "data": data_summary,
        "predictions": prediction_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refresh NBA data, rebuild features, and save prediction JSON artifacts."
    )
    parser.add_argument("--date", type=_parse_date, help="Run date in YYYY-MM-DD format.")
    parser.add_argument(
        "--lookahead-days",
        type=int,
        default=2,
        help="Number of days of upcoming schedule to fetch. Defaults to 2.",
    )
    parser.add_argument(
        "--skip-data-refresh",
        action="store_true",
        help="Regenerate prediction JSON from existing local/S3 data without NBA API fetches.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_worker_environment()
    summary = run_daily_update(
        run_date=args.date,
        lookahead_days=args.lookahead_days,
        skip_data_refresh=args.skip_data_refresh,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
