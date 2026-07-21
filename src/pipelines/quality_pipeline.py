"""Orchestrate the CAH quality panel build: download CMS data + build panel.

This is the entry point for ``make quality``. It is **additive** — it does
not touch the closure-prediction panel (``make features``). The pipeline
runs in two stages:

  1. Acquire the four CMS Provider Data Catalog CSVs (idempotent caching).
  2. Build the CAH quality analysis panel with the Hybrid_HWR outcome and
     leakage-safe HCRIS features.

Stages run sequentially within this entry point so ``make quality`` is
self-contained; the Makefile lists ``features`` as a prerequisite so the
closure panel exists before this runs.
"""

from __future__ import annotations

import sys

from src import config
from src.data.acquire_cms_quality import download_cms_quality
from src.utils import get_logger, set_global_seed

log = get_logger("quality_pipeline")


def run_quality_pipeline(*, overwrite: bool = False) -> dict[str, str]:
    """Download CMS quality data and build the CAH quality panel.

    Parameters
    ----------
    overwrite:
        Force re-download of the CMS CSVs. The panel is always rebuilt.

    Returns
    -------
    dict
        Mapping of stage name → local path string.
    """
    set_global_seed()
    config.ensure_dirs()

    results: dict[str, str] = {}

    # --- Stage 1: acquire CMS quality datasets ---
    log.info("=" * 60)
    log.info("Acquiring CMS Provider Data Catalog quality datasets")
    log.info("=" * 60)
    try:
        cms_dir = download_cms_quality(overwrite=overwrite)
        results["cms_quality"] = str(cms_dir)
        log.info("CMS quality data ready: %s", cms_dir)
    except Exception as exc:  # noqa: BLE001
        log.error("FAILED to acquire CMS quality data: %s", exc)
        results["cms_quality"] = f"ERROR: {exc}"
        return results  # cannot build panel without source data

    # --- Stage 2: build the CAH quality panel ---
    log.info("=" * 60)
    log.info("Building CAH quality analysis panel (outcome: Hybrid_HWR)")
    log.info("=" * 60)
    try:
        # Lazy import so a build failure doesn't block the download summary.
        from src.features.build_cah_quality_panel import build_quality_panel

        panel_path = config.CAH_QUALITY_PANEL_PATH
        panel = build_quality_panel(panel_path, cms_dir=cms_dir)
        results["cah_quality_panel"] = str(panel_path)
        log.info(
            "CAH quality panel built: %d rows x %d cols | outcome coverage %.1f%%",
            len(panel),
            panel.shape[1],
            100 * panel["hybrid_hwr"].notna().mean(),
        )
    except Exception as exc:  # noqa: BLE001
        log.error("FAILED to build CAH quality panel: %s", exc)
        results["cah_quality_panel"] = f"ERROR: {exc}"

    # --- Summary ---
    log.info("=" * 60)
    log.info("CAH quality pipeline summary")
    log.info("=" * 60)
    for name, path in results.items():
        log.info("  %s → %s", name, path)

    return results


def main() -> int:
    """CLI entry point. Returns 0 on success, 1 on any error."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Build the CAH quality analysis panel (outcome: Hybrid_HWR)."
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Force re-download of CMS source files."
    )
    args = parser.parse_args()

    results = run_quality_pipeline(overwrite=args.overwrite)

    if any(v.startswith("ERROR") for v in results.values()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
