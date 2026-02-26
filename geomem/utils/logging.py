"""Logging and IO utilities for geomem experiments."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("geomem")


def setup_logging(level: str = "INFO") -> None:
    """Configure root logger with a readable format.

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR).
    """
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """Save a dictionary as formatted JSON to disk.

    Args:
        data: Dictionary to serialize.
        path: Destination file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON file from disk.

    Args:
        path: Path to JSON file.

    Returns:
        Parsed dictionary.
    """
    with open(Path(path)) as f:
        return json.load(f)
