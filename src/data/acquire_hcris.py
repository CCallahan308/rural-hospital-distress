"""Download the HCRIS processed hospital cost-report panel.

The HCRIS processed panel (sacarny.com) contains:
  - Report-level data for fiscal years 1996-2024.
  - Synthetic calendar-year hospital-level data for 1997-2023.
Available in CSV, R, and Stata formats inside a single ZIP.

A single download captures the full 1996-present historical series.
"""

from __future__ import annotations

from pathlib import Path

from src import config
from src.data.download import download_file, extract_zip
from src.utils import get_logger

log = get_logger(__name__)

#: Expected cached ZIP filename in /data/raw/.
HCRIS_ZIP_NAME = "hospital-cost-report.zip"

#: Subdirectory inside /data/raw/ where the unzipped panel lives.
HCRIS_EXTRACT_DIRNAME = "hcris_panel"


def get_hcris_zip_path() -> Path:
    """Return the expected path to the cached HCRIS ZIP."""
    return config.DATA_RAW_DIR / HCRIS_ZIP_NAME


def get_hcris_extract_dir() -> Path:
    """Return the expected directory where the HCRIS ZIP is extracted."""
    return config.DATA_RAW_DIR / HCRIS_EXTRACT_DIRNAME


def download_hcris(*, overwrite: bool = False) -> Path:
    """Download and extract the HCRIS cost-report panel.

    Idempotent: if the ZIP is already cached and valid, and the
    extracted directory exists, the download is skipped.

    Parameters
    ----------
    overwrite:
        If ``True``, force re-download and re-extraction.

    Returns
    -------
    pathlib.Path
        Path to the directory containing the extracted CSV/R/Stata files.
    """
    zip_path = get_hcris_zip_path()
    extract_dir = get_hcris_extract_dir()

    # Download the ZIP (cached by download_file if valid).
    zip_path = download_file(config.HCRIS_URL, dest_path=zip_path, overwrite=overwrite)

    # Extract only if not already extracted (or overwrite requested).
    if overwrite or not extract_dir.exists() or not any(extract_dir.iterdir()):
        extract_zip(zip_path, extract_dir, overwrite=overwrite)
    else:
        log.info("HCRIS panel already extracted → %s", extract_dir)

    # Log what we got for provenance.
    files = sorted(extract_dir.rglob("*"))
    file_summary = [f"  - {f.relative_to(extract_dir)} ({f.stat().st_size:,} bytes)" for f in files if f.is_file()]
    log.info("HCRIS extracted contents (%d files):\n%s", len(file_summary), "\n".join(file_summary[:20]))
    if len(file_summary) > 20:
        log.info("  ... and %d more files", len(file_summary) - 20)

    return extract_dir


if __name__ == "__main__":
    download_hcris()
