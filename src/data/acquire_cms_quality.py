"""Download the CMS Provider Data Catalog hospital quality datasets.

These four public CSVs feed the CAH quality pivot:

  - ``Hospital_General_Information.csv``     — defines the CAH universe
                                               (filter ``Hospital Type`` ==
                                               "Critical Access Hospitals").
  - ``Unplanned_Hospital_Visits-Hospital.csv`` — carries the Hybrid_HWR
                                                 outcome (hospital-wide
                                                 30-day readmission).
  - ``Complications_and_Deaths-Hospital.csv``  — secondary outcomes
                                                 (Hybrid_HWM hospital-wide
                                                 mortality).
  - ``HCAHPS-Hospital.csv``                    — patient-experience measures
                                                 (secondary; audited for
                                                 coverage, not the primary
                                                 outcome).

The CMS Provider Data Catalog (PDC) is the successor to Hospital Compare and
publishes only the *latest* quarterly refresh; historical snapshots must be
pulled separately from the NBER archive. This module therefore acquires the
current cross-sectional snapshot. It reuses :func:`src.data.download.download_file`
(idempotent, size-validated) and mirrors :mod:`src.data.acquire_hcris`.
"""

from __future__ import annotations

from pathlib import Path

from src import config
from src.data.download import download_file
from src.utils import get_logger

log = get_logger(__name__)


def get_cms_quality_dir() -> Path:
    """Return the directory where the CMS quality CSVs are cached."""
    return config.DATA_RAW_DIR / config.CMS_QUALITY_DIRNAME


def get_cms_quality_path(filename: str) -> Path:
    """Return the expected cached path for a single CMS quality CSV."""
    return get_cms_quality_dir() / filename


def download_cms_quality(*, overwrite: bool = False) -> Path:
    """Download all four CMS quality datasets into ``data/raw/cms_quality/``.

    Idempotent: each file is skipped if already cached and valid (size at
    least :data:`config.MIN_FILE_SIZE_BYTES`). Reuses the project's shared
    download primitive so atomic ``.part`` writes, redirects, and size
    validation all behave identically to the HCRIS / Sheps downloads.

    Parameters
    ----------
    overwrite:
        If ``True``, force re-download of every file even if cached.

    Returns
    -------
    pathlib.Path
        Path to the directory containing the cached CSVs.
    """
    dest_dir = get_cms_quality_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in config.CMS_QUALITY_DATASETS.items():
        dest_path = dest_dir / filename
        log.info("CMS quality: acquiring %s", filename)
        download_file(url, dest_path=dest_path, overwrite=overwrite)

    # Log provenance summary.
    files = sorted(dest_dir.glob("*.csv"))
    log.info("CMS quality cached (%d files):", len(files))
    for f in files:
        log.info("  - %s (%s bytes)", f.name, f"{f.stat().st_size:,}")

    return dest_dir


if __name__ == "__main__":  # pragma: no cover
    download_cms_quality()
