from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import S3_RAW_PREFIX, USE_S3_STORAGE  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not USE_S3_STORAGE:
        print("Skipping S3 service test because USE_S3_STORAGE=false.")
        return

    try:
        from src.services.s3_service import S3Service
    except Exception as exc:
        print(f"Failed to import S3Service: {exc}")
        return

    service = S3Service()
    filename = "betski_s3_service_test.txt"
    s3_key = service._build_s3_key(S3_RAW_PREFIX, filename)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        upload_path = temp_path / filename
        download_path = temp_path / "downloaded" / filename
        upload_path.write_text("BetSki S3 service smoke test\n", encoding="utf-8")

        uploaded = service.upload_file(upload_path, s3_key)
        if not uploaded:
            print("S3 upload failed or was skipped. Check AWS configuration and logs.")
            return

        if not service.file_exists(s3_key):
            print(f"S3 upload completed, but object was not found: {s3_key}")
            return

        downloaded = service.download_file(s3_key, download_path)
        if not downloaded:
            print("S3 download failed. Check AWS configuration and logs.")
            return

        if download_path.read_text(encoding="utf-8") != upload_path.read_text(
            encoding="utf-8"
        ):
            print("S3 download completed, but file contents did not match.")
            return

    print(f"S3 service test succeeded for key: {s3_key}")


if __name__ == "__main__":
    main()
