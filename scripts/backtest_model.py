from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.backtester import backtest_from_store, save_backtest  # noqa: E402


def _format_percent(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def main() -> None:
    payload = backtest_from_store()
    output_path = save_backtest(payload)

    print("Backtest complete.")
    print(f"Completed predictions: {payload['total_completed_predictions']}")
    for strategy in payload["strategies"]:
        print(
            f"- {strategy['label']}: "
            f"bets={strategy['total_bets']}, "
            f"skipped_missing_odds={strategy['skipped_missing_odds']}, "
            f"ROI={_format_percent(strategy['roi'])}, "
            f"P/L={strategy['profit_loss_units']:.3f} units"
        )
    print(f"Saved backtest JSON to {output_path}")


if __name__ == "__main__":
    main()

