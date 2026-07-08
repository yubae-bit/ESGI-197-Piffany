"""Miscellaneous helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

RANDOM_SEED = 42


def get_logger(name: str = "piffany") -> logging.Logger:
    """Standard project logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(name)s %(levelname)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def seed_everything(seed: int = RANDOM_SEED) -> None:
    """Set seeds for numpy and (optionally) torch."""
    np.random.seed(seed)
    try:  # noqa: SIM105
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def project_root() -> Path:
    """Absolute path to the project root."""
    return Path(__file__).resolve().parents[2]
