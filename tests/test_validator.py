"""Minimal tests for data validator utilities."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from src.data.validator import compute_md5, verify_json_format


def test_compute_md5() -> None:
    """
    Ensure MD5 computation runs and returns hex string.

    Example:
        # Minimal usage
        # pytest -q tests/test_validator.py
    """
    with tempfile.TemporaryDirectory() as tmp:
        file_path = Path(tmp) / "sample.txt"
        file_path.write_text("hello", encoding="utf-8")
        checksum = compute_md5(str(file_path))
        assert isinstance(checksum, str)
        assert len(checksum) == 32


def test_verify_json_format() -> None:
    """Ensure JSON validation passes for valid JSON."""
    with tempfile.TemporaryDirectory() as tmp:
        file_path = Path(tmp) / "sample.json"
        file_path.write_text(json.dumps({"a": 1}), encoding="utf-8")
        assert verify_json_format(str(file_path)) is True
