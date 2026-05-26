from __future__ import annotations

import logging
from pathlib import Path

import config
from src.services.s3_service import S3Service


logger = logging.getLogger(__name__)


class StorageService:
    """Storage wrapper that keeps local file behavior and optionally mirrors S3."""

    VALID_CATEGORIES = {"raw", "processed", "predictions", "artifacts"}

    def __init__(self, use_s3_storage: bool | None = None) -> None:
        self.use_s3_storage = (
            config.USE_S3_STORAGE if use_s3_storage is None else use_s3_storage
        )
        self.last_load_source = "LOCAL"
        self.last_save_source = "LOCAL"
        self.s3_service = S3Service(use_s3_storage=self.use_s3_storage)
        self.local_dirs = {
            "raw": config.RAW_DATA_DIR,
            "processed": config.PROCESSED_DATA_DIR,
            "predictions": config.PREDICTIONS_DIR,
            "artifacts": config.ARTIFACTS_DIR,
        }
        self.s3_prefixes = {
            "raw": config.S3_RAW_PREFIX,
            "processed": config.S3_PROCESSED_PREFIX,
            "predictions": config.S3_PREDICTIONS_PREFIX,
            "artifacts": config.S3_ARTIFACTS_PREFIX,
        }
        self._log_storage_configuration()

    def save_file(self, local_path: Path, category: str) -> Path:
        """Keep a local file and upload it to S3 when S3 storage is enabled."""
        self._validate_category(category)
        local_path = Path(local_path)

        if not self.use_s3_storage:
            self.last_save_source = "LOCAL"
            print(f"Saving file locally: {local_path}")
            logger.info("Saving file locally: %s", local_path)
            return local_path

        if not local_path.exists():
            self.last_save_source = "LOCAL"
            message = f"Cannot upload missing file to S3: {local_path}"
            logger.error(message)
            raise FileNotFoundError(message)

        s3_key = self._s3_key_for_path(local_path, category)
        print(f"Saving file to S3: {self._s3_uri(s3_key)}")
        logger.info("Saving file to S3: %s", self._s3_uri(s3_key))
        uploaded = self.s3_service.upload_file(local_path, s3_key)
        if not uploaded:
            self.last_save_source = "LOCAL"
            message = (
                "S3 upload failed for "
                f"{local_path} -> {self._s3_uri(s3_key)}. "
                "The local file was written, but the published artifact was not updated."
            )
            logger.error(message)
            raise RuntimeError(message)

        self.last_save_source = "S3"

        return local_path

    def load_file(self, filename: str, category: str) -> Path:
        """Return a local path, downloading from S3 first when enabled."""
        self._validate_category(category)
        local_path = self._local_path_for_filename(filename, category)

        if not self.use_s3_storage:
            self.last_load_source = "LOCAL"
            print(f"Loading file from LOCAL: {local_path}")
            logger.info("Loading file from LOCAL: %s", local_path)
            self._raise_if_missing(local_path, category, attempted_s3=False)
            return local_path

        s3_key = self.s3_service._build_s3_key(
            self.s3_prefixes[category],
            self._relative_name(local_path, category),
        )
        print(f"Loading file from S3: {self._s3_uri(s3_key)}")
        logger.info("Loading file from S3: %s", self._s3_uri(s3_key))
        downloaded = self.s3_service.download_file(s3_key, local_path)

        if downloaded:
            self.last_load_source = "S3"
            return local_path

        logger.warning("Falling back to local file after S3 download failure: %s", local_path)
        self.last_load_source = "LOCAL"
        print(f"Loading file from LOCAL: {local_path}")
        logger.info("Loading file from LOCAL: %s", local_path)
        self._raise_if_missing(local_path, category, attempted_s3=True)
        return local_path

    def _validate_category(self, category: str) -> None:
        if category not in self.VALID_CATEGORIES:
            valid_categories = ", ".join(sorted(self.VALID_CATEGORIES))
            raise ValueError(f"Unsupported storage category '{category}'. Use: {valid_categories}.")

    def _local_path_for_filename(self, filename: str, category: str) -> Path:
        path = Path(filename)
        if path.is_absolute() or len(path.parts) > 1:
            return path

        return self.local_dirs[category] / path

    def _relative_name(self, local_path: Path, category: str) -> str:
        try:
            return local_path.relative_to(self.local_dirs[category]).as_posix()
        except ValueError:
            return local_path.name

    def _s3_key_for_path(self, local_path: Path, category: str) -> str:
        return self.s3_service._build_s3_key(
            self.s3_prefixes[category],
            self._relative_name(local_path, category),
        )

    def _s3_uri(self, s3_key: str) -> str:
        return f"s3://{self.s3_service.bucket_name}/{s3_key}"

    def _raise_if_missing(
        self,
        local_path: Path,
        category: str,
        attempted_s3: bool,
    ) -> None:
        if local_path.exists():
            return

        if attempted_s3:
            raise FileNotFoundError(
                "File was unavailable in S3 and no local fallback exists: "
                f"{local_path} (category={category})"
            )

        raise FileNotFoundError(
            f"Local file does not exist: {local_path} (category={category})"
        )

    def _log_storage_configuration(self) -> None:
        mode = "S3" if self.use_s3_storage else "LOCAL"
        print(f"Storage mode: {mode}")
        logger.info("Storage mode: %s", mode)

        if self.use_s3_storage:
            bucket_name = self.s3_service.bucket_name or config.S3_BUCKET_NAME
            print(f"S3 bucket: {bucket_name}")
            logger.info("S3 bucket: %s", bucket_name)
