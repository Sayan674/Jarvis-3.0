"""
utils/logger.py
---------------
Centralised logging setup for Jarvis 3.0.
Call `setup_logging()` once at application entry point.
"""

import logging
import sys

from config import LOG_LEVEL, LOG_FORMAT


def setup_logging(level: str = LOG_LEVEL) -> None:
    """Configure root logger with a consistent format."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))

    root = logging.getLogger()
    root.setLevel(numeric_level)
    if not root.handlers:
        root.addHandler(handler)
