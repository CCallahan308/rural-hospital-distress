"""Orchestrate feature engineering: build the leakage-safe hospital-year panel.

This is the entry point for ``make features``.
"""

from __future__ import annotations

from src import config
from src.utils import get_logger, set_global_seed

log = get_logger("feature_pipeline")


def run_feature_pipeline() -> str:
    """Build the rural hospital-year panel with lagged features.

    Implements the leakage-safe t-1 feature lag against the t+1..t+K
    outcome window (see config.FEATURE_LAG_YEARS and
    config.PREDICTION_HORIZON_YEARS). The full leakage audit is in
    LEAKAGE.md and is verified by ``verify_leakage.py``.
    """
    set_global_seed()
    config.ensure_dirs()

    from src.features.build_panel import build_panel

    out_path = config.DATA_PROCESSED_DIR / "hospital_year_panel.parquet"
    log.info("Building leakage-safe rural hospital-year panel -> %s", out_path)

    panel = build_panel(out_path)
    log.info(
        "Panel built: %d rows x %d cols | %d hospitals | %d events",
        len(panel), panel.shape[1], panel["pn"].nunique(),
        int(panel["event_observed"].sum()),
    )
    return str(out_path)


if __name__ == "__main__":
    run_feature_pipeline()
