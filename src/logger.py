"""
Logging configuration for the Email Intelligence Platform.

Design philosophy:
    Every module gets its own named logger via get_logger(__name__).
    This produces logs like:
        2024-01-15 10:23:45 | INFO     | src.trainer                    | Training started
        2024-01-15 10:23:46 | INFO     | src.evaluator                  | Computing ROC-AUC

    Named loggers (vs a single root logger) allow fine-grained control —
    you can silence one module's logs without affecting others. This is
    the pattern used in large production codebases.

    The factory function pattern (get_logger) avoids the common mistake of
    configuring handlers multiple times when a module is imported more than
    once (e.g., in Streamlit's re-run model).

Usage:
    from src.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Model training started")
    logger.warning("Low sample count detected: %d samples", count)
    logger.error("Failed to load dataset: %s", error)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.config import LOG


def get_logger(name: str, *, log_to_file: bool = False) -> logging.Logger:
    """
    Create and return a configured named logger.

    This function is idempotent — calling it multiple times with the same
    name returns a logger with handlers added only once. This prevents
    the common bug of duplicate log output.

    Args:
        name: Logger name. Always pass __name__ from the calling module.
              This creates a logger hierarchy that mirrors the package structure.
        log_to_file: If True, also writes logs to logs/app.log.
                     Disabled by default to keep the console clean during development.

    Returns:
        A fully configured Logger instance.

    Example:
        logger = get_logger(__name__)
        logger.info("Dataset loaded: %d records", len(df))
    """
    logger = logging.getLogger(name)

    # Guard: if this logger already has handlers, it was already configured.
    # Return it as-is to prevent duplicate log entries.
    if logger.handlers:
        return logger

    logger.setLevel(LOG.level)

    # Prevent log messages from propagating to the root logger.
    # Without this, messages would appear twice if a root logger is configured.
    logger.propagate = False

    formatter = logging.Formatter(fmt=LOG.fmt, datefmt=LOG.date_fmt)

    # ─── Console Handler (always active) ──────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(LOG.level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # ─── File Handler (optional) ──────────────────────────────────────────
    if log_to_file:
        log_dir = Path(__file__).resolve().parent.parent / "logs"
        log_dir.mkdir(exist_ok=True)
        log_file = log_dir / "app.log"

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(LOG.level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
