from __future__ import annotations

import pytest

import config


@pytest.fixture(autouse=True)
def disable_s3_storage_for_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests from touching production S3-backed artifacts."""
    monkeypatch.setenv("USE_S3_STORAGE", "false")
    monkeypatch.setattr(config, "USE_S3_STORAGE", False)

