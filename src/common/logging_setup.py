"""Structured logging setup with per-agent log files."""

import logging
import sys
from pathlib import Path

from src.common.config import get_settings


def setup_logging(agent_name: str, level: int = logging.INFO) -> logging.Logger:
    """Configure logging for an agent with both console and file output."""
    settings = get_settings()
    log_dir = Path(settings.output.logs_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"rag.{agent_name}")
    logger.setLevel(level)

    # Clear existing handlers
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler
    file_handler = logging.FileHandler(log_dir / f"{agent_name}.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
