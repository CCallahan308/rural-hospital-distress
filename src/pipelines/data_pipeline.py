"""Orchestrate data acquisition: download the three datasets into /data/raw/.

This is the entry point for ``make data``.
"""

from __future__ import annotations

import sys

from src import config
from src.data.acquire_hcris import download_hcris
from src.data.acquire_pos import download_pos
from src.data.acquire_sheps import download_sheps
from src.utils import get_logger, set_global_seed

log = get_logger("data_pipeline")


def run_data_pipeline(*, overwrite: bool = False) -> dict[str, str]:
    """Download all raw datasets, caching where possible.

    Parameters
    ----------
    overwrite:
        Force re-download of everything.

    Returns
    -------
    dict
        Mapping of dataset name → local path string.
    """
    set_global_seed()
    config.ensure_dirs()

    results: dict[str, str] = {}

    # --- HCRIS cost-report panel ---
    log.info("=" * 60)
    log.info("Acquiring HCRIS hospital cost-report panel")
    log.info("=" * 60)
    try:
        hcris_dir = download_hcris(overwrite=overwrite)
        results["hcris"] = str(hcris_dir)
        log.info("HCRIS panel ready: %s", hcris_dir)
    except Exception as exc:  # noqa: BLE001
        log.error("FAILED to acquire HCRIS data: %s", exc)
        results["hcris"] = f"ERROR: {exc}"

    # --- Sheps closures ---
    log.info("=" * 60)
    log.info("Acquiring UNC Sheps Center rural hospital closures")
    log.info("=" * 60)
    try:
        sheps_path = download_sheps(overwrite=overwrite)
        results["sheps"] = str(sheps_path)
        log.info("Sheps closures ready: %s", sheps_path)
    except Exception as exc:  # noqa: BLE001
        log.error("FAILED to acquire Sheps data: %s", exc)
        results["sheps"] = f"ERROR: {exc}"

    # --- CMS Provider of Services ---
    log.info("=" * 60)
    log.info("Acquiring CMS Provider of Services file")
    log.info("=" * 60)
    try:
        pos_path = download_pos(overwrite=overwrite)
        results["pos"] = str(pos_path)
        log.info("Provider of Services ready: %s", pos_path)
    except Exception as exc:  # noqa: BLE001
        log.error("FAILED to acquire Provider of Services data: %s", exc)
        results["pos"] = f"ERROR: {exc}"

    # --- Summary ---
    log.info("=" * 60)
    log.info("Data acquisition summary")
    log.info("=" * 60)
    for name, path in results.items():
        log.info("  %s → %s", name, path)

    return results


def main() -> int:
    """CLI entry point. Returns exit code 0 on success, 1 on any error."""
    import argparse

    parser = argparse.ArgumentParser(description="Download raw datasets for rural-hospital-distress.")
    parser.add_argument("--overwrite", action="store_true", help="Force re-download.")
    args = parser.parse_args()

    results = run_data_pipeline(overwrite=args.overwrite)

    if any(v.startswith("ERROR") for v in results.values()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
