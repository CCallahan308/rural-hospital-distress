"""Download the UNC Sheps Center Rural Hospital Closures file.

The Sheps Center tracks ~197 rural hospital closures/conversions since
2005. Each record includes state, RUCA code, CBSA, Medicare payment
class, closure year, bed count, and services remaining. The download
endpoint (/download/11619/) 302-redirects to the actual file (Excel or
CSV depending on the current release).

This script is idempotent: if the cached file exists and is valid, the
download is skipped.
"""

from __future__ import annotations

from pathlib import Path

from src import config
from src.data.download import download_file
from src.utils import get_logger, is_valid_file

log = get_logger(__name__)

#: Subdirectory inside /data/raw/ for Sheps data.
SHEPS_DIRNAME = "sheps_closures"


def get_sheps_dir() -> Path:
    """Return the expected directory for Sheps closure data."""
    return config.DATA_RAW_DIR / SHEPS_DIRNAME


def get_sheps_file_path() -> Path:
    """Return the expected path to the cached Sheps closures file.

    Because the Sheps download endpoint redirects to a dynamically-named
    file, the exact filename is not known ahead of time. We scan the
    Sheps directory for an existing valid file; if none is found we
    return a default placeholder name.
    """
    sheps_dir = get_sheps_dir()
    if sheps_dir.exists():
        for f in sorted(sheps_dir.iterdir()):
            if f.is_file() and is_valid_file(f):
                return f
    return sheps_dir / "sheps_rural_closures.xlsx"


def download_sheps(*, overwrite: bool = False) -> Path:
    """Download the Sheps Center rural hospital closures file.

    Idempotent: if the cached file exists and is valid, the download is
    skipped.

    Parameters
    ----------
    overwrite:
        If ``True``, force re-download.

    Returns
    -------
    pathlib.Path
        Path to the downloaded (or cached) Sheps closures file.
    """
    sheps_dir = get_sheps_dir()
    existing = get_sheps_file_path()

    # If a valid cached file already exists, skip.
    if not overwrite and is_valid_file(existing):
        log.info(
            "Cache hit — skipping Sheps download: %s (%.1f KB)",
            existing.name,
            existing.stat().st_size / 1024,
        )
        return existing

    sheps_dir.mkdir(parents=True, exist_ok=True)
    path = download_file(config.SHEPS_URL, dest_dir=sheps_dir, overwrite=overwrite)
    return path


if __name__ == "__main__":
    download_sheps()
