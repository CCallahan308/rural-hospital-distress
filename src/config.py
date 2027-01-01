"""Project-wide configuration and immutable constants.

This module centralizes all configuration so that no magic numbers
are scattered across the pipeline. Import :data:`SEED` everywhere.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

#: Global random seed. Applied to numpy, Python ``random``, and any
#: framework that accepts a seed. **Do not change without re-running
#: the full pipeline** — all reported metrics depend on this value.
SEED: int = 42

# ---------------------------------------------------------------------------
# Project paths (resolved relative to the repository root)
# ---------------------------------------------------------------------------

#: Repository root (the directory that contains ``src/``).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

#: Where raw, unmodified downloads live. Excluded from version control.
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"

#: Where intermediate (cleaned/joined) data lives.
DATA_INTERIM_DIR: Path = PROJECT_ROOT / "data" / "interim"

#: Where final, pipeline-ready datasets live.
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Remote data sources
# ---------------------------------------------------------------------------

#: HCRIS processed hospital cost-report panel (report-level + synthetic
#: calendar-year hospital-level). A single ZIP contains the full
#: 1996-present historical series.
HCRIS_URL: str = (
    "http://sacarny.com/public-files/hospital-cost-report/latest/hospital-cost-report.zip"
)

#: UNC Sheps Center Rural Hospital Closures file (~200 closures/conversions
#: since 2005). Served as an Excel/CSV download.
SHEPS_URL: str = "https://www.shepscenter.unc.edu/download/11619/"

#: CMS Provider of Services file, hospitals and other facilities, 3rd quarter of
#: 2026. Gives the city of every CCN, closed hospitals included. CMS publishes a
#: new file each quarter; a later one works too.
POS_URL: str = (
    "https://data.cms.gov/sites/default/files/2026-10/"
    "e5a8afbb-a1f4-4d3b-bdb9-3968e194da0e/Hospital_and_other.DATA.Q3_2026.csv"
)

#: CMS Provider Data Catalog (PDC) hospital quality datasets used by the CAH
#: quality pivot. Each entry maps a local filename to its current PDC download
#: URL. The PDC only serves the latest refresh; URLs are versioned by a hash
#: and timestamp that change with each quarterly refresh, so when a refresh
#: lands these must be re-resolved from the PDC metadata API. The four
#: datasets are: (1) Hospital General Information — defines the CAH universe;
#: (2) Unplanned Hospital Visits — carries the Hybrid_HWR outcome;
#: (3) Complications and Deaths — secondary outcomes (Hybrid_HWM mortality);
#: (4) HCAHPS — patient experience (secondary outcomes, audited for coverage).
CMS_QUALITY_DATASETS: dict[str, str] = {
    "Hospital_General_Information.csv": (
        "https://data.cms.gov/provider-data/sites/default/files/resources/"
        "893c372430d9d71a1c52737d01239d47_1777413958/Hospital_General_Information.csv"
    ),
    "Unplanned_Hospital_Visits-Hospital.csv": (
        "https://data.cms.gov/provider-data/sites/default/files/resources/"
        "30edc1d0417a34b58affcc2495a02b0a_1777413968/Unplanned_Hospital_Visits-Hospital.csv"
    ),
    "Complications_and_Deaths-Hospital.csv": (
        "https://data.cms.gov/provider-data/sites/default/files/resources/"
        "6af7c44d77436e5a1caac3ce39a83fe9_1777413950/Complications_and_Deaths-Hospital.csv"
    ),
    "HCAHPS-Hospital.csv": (
        "https://data.cms.gov/provider-data/sites/default/files/resources/"
        "78a50346fbe828ea0ce2837847af6a7c_1777413952/HCAHPS-Hospital.csv"
    ),
}

#: Subdirectory under ``DATA_RAW_DIR`` where the CMS quality CSVs live.
CMS_QUALITY_DIRNAME: str = "cms_quality"

#: The CAH quality panel outcome measure ID (CMS PDC measure identifier).
CAH_QUALITY_OUTCOME_MEASURE: str = "Hybrid_HWR"

#: The most recent HCRIS feature year that is safe to pair with the current
#: Hybrid_HWR outcome refresh. The PDC's Hybrid_HWR is computed from a claims
#: window running approximately Jul 2023 – Jun 2024; to prevent the outcome's
#: own claims window from leaking into the features, the feature year must
#: precede that window. HCRIS FY 2022 is fully settled by mid-2024 and its
#: claims window precedes the outcome window, so 2022 is the cutoff. This is
#: the cross-sectional analog of the closure panel's t-1 settlement lag.
#: When NBER historical snapshots are added later, this becomes per-snapshot.
OUTCOME_FEATURE_YEAR_CUTOFF: int = 2022

#: Output path for the CAH quality analysis panel (one row per CAH).
CAH_QUALITY_PANEL_PATH = DATA_PROCESSED_DIR / "cah_quality_panel.parquet"

# ---------------------------------------------------------------------------
# Problem specification (closure-prediction task; unchanged by the pivot)
# ---------------------------------------------------------------------------

#: Prediction horizon in years. A positive label means the hospital
#: closes or converts within the next K years.
PREDICTION_HORIZON_YEARS: int = 2

#: Mandatory feature lag. To predict the outcome in years t+1..t+K we
#: use only features fully settled through year t-1. This prevents
#: settlement-lag leakage (HCRIS final fiscal years are incomplete).
FEATURE_LAG_YEARS: int = 1

#: Earliest year to consider for the analysis window (HCRIS synthetic
#: calendar-year panel starts in 1997).
MIN_YEAR: int = 1997

#: Latest year in the HCRIS synthetic calendar-year panel (2023 as of
#: the 2024 release).
MAX_YEAR: int = 2023

#: HTTP request timeout in seconds for data downloads.
HTTP_TIMEOUT: int = 120

#: Number of parallel jobs for libraries that accept ``n_jobs`` (xgboost,
#: scikit-learn). ``-1`` means "use all cores". Centralized here so models
#: behave consistently across the closure and quality pipelines.
N_JOBS: int = -1

#: Minimum acceptable file size in bytes for cached downloads to be
#: considered "valid" (guards against truncated/partial downloads).
MIN_FILE_SIZE_BYTES: int = 1024  # 1 KB


def ensure_dirs() -> None:
    """Create all data directories if they do not already exist."""
    for d in (DATA_RAW_DIR, DATA_INTERIM_DIR, DATA_PROCESSED_DIR):
        d.mkdir(parents=True, exist_ok=True)


# Auto-create directories on import so downstream code never crashes
# on a missing path. ``exist_ok=True`` makes this idempotent.
ensure_dirs()
