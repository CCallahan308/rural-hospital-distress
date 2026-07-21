"""Shared utility functions: seeding, logging, IO helpers."""

from __future__ import annotations

import hashlib
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np

from src import config

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str = "rhd") -> logging.Logger:
    """Return a configured logger that writes to stdout.

    Parameters
    ----------
    name:
        Logger name; conventionally the module ``__name__``.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, _DATE_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def set_global_seed(seed: int | None = None) -> None:
    """Seed every stochastic source used by the project.

    Must be called at the start of every script/notebook that touches
    randomness so that results are bit-reproducible (given identical
    hardware/threads). Frameworks like XGBoost/LightGBM that accept
    their own ``random_state`` should be passed this same seed.

    Parameters
    ----------
    seed:
        Defaults to :data:`config.SEED` (42).
    """
    if seed is None:
        seed = config.SEED
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    # XGBoost / LightGBM accept ``random_state``/``seed`` directly;
    # there is no global hook, so callers must pass SEED explicitly.


def file_hash(path: str | os.PathLike[str], algorithm: str = "sha256") -> str:
    """Compute the hex digest of a file for integrity checking.

    Parameters
    ----------
    path:
        Path to the file.
    algorithm:
        hashlib algorithm name (default ``"sha256"``).
    """
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_file(path: str | os.PathLike[str]) -> bool:
    """Return *True* if *path* exists and exceeds ``MIN_FILE_SIZE_BYTES``.

    Used by data-acquisition scripts to decide whether to skip a
    re-download.
    """
    p = Path(path)
    if not p.exists():
        return False
    return p.stat().st_size >= config.MIN_FILE_SIZE_BYTES


def save_text(path: str | os.PathLike[str], text: str) -> None:
    """Write *text* to *path*, creating parent dirs as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def read_text(path: str | os.PathLike[str]) -> str:
    """Read and return UTF-8 text from *path*."""
    return Path(path).read_text(encoding="utf-8")
