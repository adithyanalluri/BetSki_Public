from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR, PREDICTIONS_DIR, PROCESSED_DATA_DIR, USE_S3_STORAGE  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402


DEFAULT_ITERATIONS = 5
RESULTS_PATH = PREDICTIONS_DIR / "benchmark_results.json"
BENCHMARK_TARGETS = [
    {
        "name": "processed_dataset",
        "category": "processed",
        "local_path": PROCESSED_DATA_DIR / "all_games.csv",
    },
    {
        "name": "model_artifact",
        "category": "artifacts",
        "local_path": ARTIFACTS_DIR / "model.pkl",
    },
    {
        "name": "prediction_file",
        "category": "predictions",
        "local_path": PREDICTIONS_DIR / "storage_service_dummy_prediction.csv",
    },
]


def _time_average(operation: Callable[[], object], iterations: int) -> float:
    timings: list[float] = []

    for _ in range(iterations):
        start = time.perf_counter()
        operation()
        timings.append(time.perf_counter() - start)

    return sum(timings) / len(timings)


def _touch_local_path(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)

    return path


def _percent_change(local_avg: float, storage_avg: float) -> float | None:
    if local_avg == 0:
        return None

    return ((local_avg - storage_avg) / local_avg) * 100


def _benchmark_target(
    target: dict[str, object],
    storage: StorageService,
    iterations: int,
) -> dict[str, object]:
    local_path = target["local_path"]
    if not isinstance(local_path, Path):
        raise TypeError("Benchmark target local_path must be a Path.")

    name = str(target["name"])
    category = str(target["category"])

    if not local_path.exists():
        message = f"Skipping {name}: file does not exist at {local_path}"
        print(message)
        return {
            "name": name,
            "category": category,
            "path": str(local_path),
            "skipped": True,
            "message": message,
        }

    print(f"Benchmarking {name}: {local_path}")
    local_avg = _time_average(lambda: _touch_local_path(local_path), iterations)
    storage_avg = _time_average(
        lambda: storage.load_file(str(local_path), category),
        iterations,
    )
    percent_change = _percent_change(local_avg, storage_avg)

    if percent_change is None:
        direction = "unavailable"
    elif percent_change > 0:
        direction = "improved"
    elif percent_change < 0:
        direction = "slowed_down"
    else:
        direction = "no_change"

    result = {
        "name": name,
        "category": category,
        "path": str(local_path),
        "skipped": False,
        "iterations": iterations,
        "local_avg_seconds": local_avg,
        "storage_service_avg_seconds": storage_avg,
        "percent_change": percent_change,
        "result": direction,
    }

    print(
        f"{name}: local_avg_seconds={local_avg:.8f}, "
        f"storage_service_avg_seconds={storage_avg:.8f}, "
        f"percent_change={percent_change if percent_change is not None else 'n/a'}, "
        f"result={direction}"
    )
    return result


def run_benchmark(iterations: int = DEFAULT_ITERATIONS) -> dict[str, object]:
    if iterations <= 0:
        raise ValueError("iterations must be greater than zero.")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    storage = StorageService()
    if USE_S3_STORAGE:
        storage_mode = "S3"
        print("USE_S3_STORAGE=true; StorageService retrieval may include S3 download time.")
    else:
        storage_mode = "LOCAL"
        print("USE_S3_STORAGE=false; benchmarking local path logic only. S3 is disabled.")

    results = {
        "iterations": iterations,
        "use_s3_storage": USE_S3_STORAGE,
        "storage_mode": storage_mode,
        "benchmarks": [
            _benchmark_target(target, storage, iterations)
            for target in BENCHMARK_TARGETS
        ],
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Benchmark results saved to {RESULTS_PATH}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark local file retrieval against StorageService retrieval."
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help=f"Number of retrievals per target. Defaults to {DEFAULT_ITERATIONS}.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(iterations=args.iterations)
