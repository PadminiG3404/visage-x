"""Logging utilities for visage-x."""
from __future__ import annotations

import logging
from logging import Logger
from pathlib import Path
from typing import Optional


def get_logger(name: str, log_file: Optional[str] = None) -> Logger:
    """
    Create or retrieve a configured logger.

    Args:
        name: Logger name.
        log_file: Optional file path to write logs.

    Returns:
        Configured Logger instance.

    Example:
        # Minimal usage
        # from src.utils.logging import get_logger
        # logger = get_logger("visage-x")
        # logger.info("ready")
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
