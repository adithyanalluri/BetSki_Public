from __future__ import annotations

import logging
from pathlib import Path

import config


logger = logging.getLogger(__name__)


class S3Service:
    """Reusable S3 file service for optional cloud storage."""

    def __init__(
        self,
        bucket_name: str | None = None,
        aws_region: str | None = None,
        use_s3_storage: bool | None = None,
    ) -> None:
        self.bucket_name = config.S3_BUCKET_NAME if bucket_name is None else bucket_name
        self.aws_region = config.AWS_REGION if aws_region is None else aws_region
        self.use_s3_storage = (
            config.USE_S3_STORAGE if use_s3_storage is None else use_s3_storage
        )
        self.raw_prefix = config.S3_RAW_PREFIX
        self.processed_prefix = config.S3_PROCESSED_PREFIX
        self.predictions_prefix = config.S3_PREDICTIONS_PREFIX
        self.artifacts_prefix = config.S3_ARTIFACTS_PREFIX
        self.client = self._create_client() if self.use_s3_storage else None

    def upload_file(self, local_path: Path, s3_key: str) -> bool:
        """Upload a local file to S3."""
        local_path = Path(local_path)

        if not self._is_ready():
            return False

        if not local_path.is_file():
            logger.warning("Cannot upload missing local file: %s", local_path)
            return False

        try:
            logger.info("Uploading %s to s3://%s/%s", local_path, self.bucket_name, s3_key)
            self.client.upload_file(str(local_path), self.bucket_name, s3_key)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to upload %s to s3://%s/%s: %s",
                local_path,
                self.bucket_name,
                s3_key,
                exc,
            )
            return False

    def download_file(self, s3_key: str, local_path: Path) -> bool:
        """Download an S3 object to a local path."""
        local_path = Path(local_path)

        if not self._is_ready():
            return False

        try:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading s3://%s/%s to %s", self.bucket_name, s3_key, local_path)
            self.client.download_file(self.bucket_name, s3_key, str(local_path))
            return True
        except Exception as exc:
            logger.warning(
                "Failed to download s3://%s/%s to %s: %s",
                self.bucket_name,
                s3_key,
                local_path,
                exc,
            )
            return False

    def file_exists(self, s3_key: str) -> bool:
        """Return whether an object exists in S3."""
        if not self._is_ready():
            return False

        try:
            self.client.head_object(Bucket=self.bucket_name, Key=s3_key)
            return True
        except Exception as exc:
            error_code = self._get_error_code(exc)
            if error_code in {"404", "NoSuchKey", "NotFound"}:
                return False

            logger.warning(
                "Could not check whether s3://%s/%s exists: %s",
                self.bucket_name,
                s3_key,
                exc,
            )
            return False

    def _build_s3_key(self, prefix: str, filename: str) -> str:
        """Build a normalized S3 object key from a prefix and filename."""
        cleaned_prefix = prefix.strip("/")
        cleaned_filename = filename.strip("/")

        if not cleaned_prefix:
            return cleaned_filename

        return f"{cleaned_prefix}/{cleaned_filename}"

    def _create_client(self):
        try:
            import boto3
            from botocore.config import Config
        except ImportError:
            logger.warning("boto3 is not installed. Run pip install -r requirements.txt.")
            return None

        client_config = Config(
            connect_timeout=config.S3_CONNECT_TIMEOUT_SECONDS,
            read_timeout=config.S3_READ_TIMEOUT_SECONDS,
            retries={
                "max_attempts": config.S3_MAX_ATTEMPTS,
                "mode": "standard",
            },
        )
        return boto3.client(
            "s3",
            region_name=self.aws_region,
            config=client_config,
        )

    def _is_ready(self) -> bool:
        if not self.use_s3_storage:
            logger.info("S3 storage is disabled because USE_S3_STORAGE=false.")
            return False

        if self.client is None:
            logger.warning("S3 client is not available.")
            return False

        if not self.bucket_name:
            logger.warning("S3_BUCKET_NAME is not configured.")
            return False

        return True

    @staticmethod
    def _get_error_code(exc: Exception) -> str | None:
        response = getattr(exc, "response", None)
        if not isinstance(response, dict):
            return None

        error = response.get("Error", {})
        if not isinstance(error, dict):
            return None

        code = error.get("Code")
        return str(code) if code is not None else None
