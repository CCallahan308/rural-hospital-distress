"""Generate a board-ready CAH Quality Profile PDF for a single hospital (or a whole state).

Usage::

    # One hospital
    python scripts/generate_cah_profile.py --ccn 281364

    # All Nebraska CAHs (for a state-Flex-program pitch)
    python scripts/generate_cah_profile.py --state NE

    # Custom peer-set size + contact line
    python scripts/generate_cah_profile.py --ccn 281327 --peers 50 \
        --prepared-by "Jane Doe" --contact "jane@example.com"

This is the **sales-pitch entry point** for the CAH quality pivot. The PDFs
it generates are what you send cold to Quality Directors. See
``reports/profiles/README.md`` for the pitch playbook.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src import config
from src.profiles.narrative import (
    hcahps_bottom_line,
    methodology_block,
    mortality_bottom_line,
    readmission_bottom_line,
    reporting_completeness_line,
    top_performer_profile,
)
from src.profiles.pdf_builder import ProfileData, build_profile_pdf
from src.profiles.peer_matching import (
    find_peers,
    load_universe_with_all_quality,
    percentile_rank,
    summarize_top_performers,
)
from src.utils import get_logger

log = get_logger("generate_profile")

PROJECT_ROOT = config.PROJECT_ROOT
OUT_DIR = PROJECT_ROOT / "reports" / "profiles"


def _build_profile_data(
    ccn: str,
    universe: pd.DataFrame,
    *,
    n_peers: int = 50,
    prepared_by: str,
    contact_line: str,
) -> ProfileData | None:
    """Compute every number and narrative the PDF needs for one CCN."""
    if ccn not in set(universe["ccn"]):
        log.error("CCN %s not found in universe — skipping.", ccn)
        return None

    peers, target_rows = find_peers(ccn, universe, k=n_peers)
    t = target_rows.iloc[0]

    period = f"{t['outcome_start_date']} to {t['outcome_end_date']}"

    # --- Target outcomes ----------------------------------------------------
    hwr = float(t["hybrid_hwr"]) if pd.notna(t["hybrid_hwr"]) else float("nan")
    star = float(t["hcahps_star"]) if pd.notna(t["hcahps_star"]) else float("nan")
    hwm = float(t["hybrid_hwm"]) if pd.notna(t["hybrid_hwm"]) else float("nan")

    # --- Peer outcome distributions (reporters only) -----------------------
    peer_hwr = peers["hybrid_hwr"].dropna().to_numpy()
    peer_star = peers["hcahps_star"].dropna()
    peer_hwm = peers["hybrid_hwm"].dropna().to_numpy()

    hwr_pct = percentile_rank(hwr, peer_hwr) if not np.isnan(hwr) else float("nan")
    hwr_peer_med = float(np.median(peer_hwr)) if len(peer_hwr) else float("nan")
    n_peers_hwr_better = (
        int((peer_hwr < hwr).sum()) if not np.isnan(hwr) and len(peer_hwr) else 0
    )

    star_peer_med = float(np.median(peer_star)) if len(peer_star) else float("nan")
    hwm_pct = percentile_rank(hwm, peer_hwm) if not np.isnan(hwm) else float("nan")
    hwm_peer_med = float(np.median(peer_hwm)) if len(peer_hwm) else float("nan")

    # --- Nebraska in-state context -----------------------------------------
    state = str(t["state"])
    state_peers = universe[(universe["state"] == state) & (universe["ccn"] != ccn)]
    state_hwr = state_peers["hybrid_hwr"].dropna()
    n_state_reporting = int(len(state_hwr))
    ne_hwr_med = float(state_hwr.median()) if len(state_hwr) else float("nan")
    ne_hwr_pct = (
        percentile_rank(hwr, state_hwr.to_numpy()) if not np.isnan(hwr) and len(state_hwr)
        else float("nan")
    )

    # --- Top-performer profile ---------------------------------------------
    top_summary = summarize_top_performers(peers, outcome_col="hybrid_hwr")
    all_summary = summarize_top_performers(
        peers, outcome_col="hybrid_hwr", top_q=1.0  # full-group mean
    )

    # --- Narratives --------------------------------------------------------
    hwr_narr = readmission_bottom_line(
        hwr, hwr_pct, len(peer_hwr), n_peers_hwr_better, hwr_peer_med,
    )
    star_narr = hcahps_bottom_line(star, star_peer_med, len(peer_star))
    hwm_narr = mortality_bottom_line(hwm, hwm_pct, len(peer_hwm), hwm_peer_med)
    top_narr = top_performer_profile(top_summary, all_summary)

    criteria = [
        "occupancy rate", "operating margin", "Medicare/Medicaid payer mix",
        "ownership", "Census region",
    ]
    method = methodology_block(
        n_peers=len(peers),
        match_criteria=criteria,
        n_universe_reporting=int(universe["hybrid_hwr"].notna().sum()),
        n_universe_total=int(len(universe)),
        period=period,
    )
    reported_count = sum(not np.isnan(v) for v in (hwr, star, hwm))
    completeness_line = reporting_completeness_line(reported_count)

    return ProfileData(
        ccn=ccn,
        facility_name=str(t["facility_name"]),
        county=str(t["county"]),
        state=state,
        ownership=str(t["ownership"]),
        beds=float(t["beds_feat"]) if pd.notna(t["beds_feat"]) else float("nan"),
        vintage=f"CMS Provider Data Catalog ({period}) + HCRIS through "
                f"FY{config.OUTCOME_FEATURE_YEAR_CUTOFF}",
        generated_date=pd.Timestamp.today().strftime("%Y-%m-%d"),
        hwr_value=hwr,
        hwr_percentile=hwr_pct,
        hwr_peer_median=hwr_peer_med,
        hwr_peer_values=peer_hwr,
        hcahps_star=star,
        hcahps_peer_median=star_peer_med,
        hcahps_n_peer_reporters=len(peer_star),
        hwm_value=hwm,
        hwm_percentile=hwm_pct,
        hwm_peer_median=hwm_peer_med,
        n_ne_cahs_reporting=n_state_reporting,
        ne_hwr_median=ne_hwr_med,
        ne_hwr_percentile=ne_hwr_pct,
        peers_df=peers,
        top_performer_summary=top_summary,
        all_peer_summary=all_summary,
        hwr_narrative=hwr_narr,
        hcahps_narrative=star_narr,
        hwm_narrative=hwm_narr,
        top_performers_narrative=top_narr,
        methodology=method,
        reporting_completeness_line=completeness_line,
        prepared_by=prepared_by,
        contact_line=contact_line,
    )


def _slugify(name: str) -> str:
    """Filesystem-safe slug for a hospital name."""
    import re
    s = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return s[:40] if s else "unknown"


def _generate_one(ccn: str, universe: pd.DataFrame, *, n_peers: int,
                  prepared_by: str, contact_line: str, out_dir: Path) -> Path | None:
    data = _build_profile_data(
        ccn, universe, n_peers=n_peers, prepared_by=prepared_by, contact_line=contact_line,
    )
    if data is None:
        return None
    out_path = out_dir / f"CAH_Profile_{ccn}_{_slugify(data.facility_name)}.pdf"
    build_profile_pdf(data, out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate CAH Quality Profile PDF(s).")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--ccn", help="Single 6-digit CCN to profile.")
    g.add_argument("--state", help="Two-letter state code; profiles all CAHs in that state.")
    parser.add_argument("--peers", type=int, default=50, help="Peer-set size (default 50).")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="Output directory.")
    parser.add_argument("--prepared-by", default="[Your Name]",
                        help="Name to print in the footer.")
    parser.add_argument("--contact", default="[your.email@example.com] · [phone]",
                        help="Contact line for the footer.")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    log.info("Loading CAH universe with all quality measures...")
    universe = load_universe_with_all_quality()

    if args.ccn:
        ccn = args.ccn.zfill(6)
        path = _generate_one(
            ccn, universe, n_peers=args.peers,
            prepared_by=args.prepared_by, contact_line=args.contact, out_dir=args.out,
        )
        if path:
            log.info("Done: %s", path)
            return 0
        return 1

    # State mode
    state = args.state.upper()
    state_ccns = universe[universe["state"] == state]["ccn"].tolist()
    log.info("Generating %d profiles for CAHs in %s...", len(state_ccns), state)
    n_ok = 0
    for ccn in state_ccns:
        path = _generate_one(
            ccn, universe, n_peers=args.peers,
            prepared_by=args.prepared_by, contact_line=args.contact, out_dir=args.out,
        )
        if path:
            n_ok += 1
    log.info("Generated %d / %d profiles for %s.", n_ok, len(state_ccns), state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
