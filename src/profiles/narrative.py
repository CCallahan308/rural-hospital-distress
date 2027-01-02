"""Rules-based narrative generation for the CAH Quality Profile.

Every line of prose on the profile PDF flows through this module. **No LLM,
no hallucination risk** — a sales document has to be defensible word-by-word,
so each sentence is generated from the data via explicit rules.

The narrative functions take numbers (percentiles, counts, means) and return
plain strings. The PDF builder places them; this module decides what they
say. Keeping the two separate means the prose can be reviewed and tweaked
without touching layout, and audited for over-claiming.

Conventions:
  - For readmission and mortality, **lower is better**. A high percentile =
    the hospital is worse than most peers.
  - For HCAHPS star, **higher is better**. The narrative flips accordingly.
  - Every claim cites a number ("at the 58th percentile", "7 of 50 peers do
    better") so a director can verify it against the chart.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from src import config


def _is_nan(v) -> bool:
    try:
        return bool(math.isnan(v))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Bottom-line interpretations
# ---------------------------------------------------------------------------

def readmission_bottom_line(
    target_value: float,
    percentile: float,
    n_peers_reporting: int,
    n_peers_better: int,
    peer_median: float,
) -> str:
    """Plain-English bottom line for the readmission panel.

    Parameters
    ----------
    target_value:
        The hospital's Hybrid_HWR rate.
    percentile:
        Percentile rank among reporting peers (0-100). Higher = worse (more
        peers have lower rates).
    n_peers_reporting, n_peers_better, peer_median:
        Context for the cited numbers.
    """
    if _is_nan(target_value) or _is_nan(percentile):
        return (
            "Your hospital does not report a Hybrid_HWR readmission rate to CMS in "
            "this data refresh — likely because your Medicare fee-for-service "
            "inpatient volume is below the public-reporting threshold. This is "
            "common among the smallest CAHs and is not a quality finding; it is a "
            "data-completeness one. Your peer group below is still valid for "
            "structural comparison."
        )

    n_better = int(n_peers_better)

    if percentile < 25:
        return (
            f"Your readmission rate of {target_value:.1f} is at the {percentile:.0f}th "
            f"percentile of {n_peers_reporting} reporting peers — i.e. only "
            f"{n_better} of your peers have a lower (better) rate. "
            "Among your better-performing peers on this measure. Not a board-level concern."
        )
    if percentile < 75:
        return (
            f"Your readmission rate of {target_value:.1f} is at the {percentile:.0f}th "
            f"percentile of {n_peers_reporting} reporting peers (peer median "
            f"{peer_median:.1f}). Roughly average among your peers. "
            f"{n_better} of {n_peers_reporting} reporting peers do better with similar "
            "patient volume — worth tracking but not a board-level concern."
        )
    if percentile < 90:
        return (
            f"Your readmission rate of {target_value:.1f} is at the {percentile:.0f}th "
            f"percentile of {n_peers_reporting} reporting peers — above the peer median "
            f"({peer_median:.1f}). {n_better} of {n_peers_reporting} peers have lower "
            "(better) rates. Worth investigating which processes differ; may warrant "
            "a quality-committee review."
        )
    # >= 90
    return (
        f"Your readmission rate of {target_value:.1f} is at the {percentile:.0f}th "
        f"percentile of {n_peers_reporting} reporting peers — among the highest in your "
        f"peer group (peer median {peer_median:.1f}). This is a likely board focus area. "
        f"Only {n_peers_reporting - n_better} peer(s) rate higher; {n_better} do better. "
        "The 'top performers' panel on page 2 shows the financial profile of peers "
        "achieving lower rates."
    )


def hcahps_bottom_line(target_star: float, peer_median_star: float, n_reporting_peers: int) -> str:
    """Bottom line for the HCAHPS star panel. Higher star = better."""
    if _is_nan(target_star):
        return (
            "Your hospital does not have a public HCAHPS summary star rating in this "
            "data refresh. HCAHPS reporting for CAHs is voluntary under MBQIP and "
            "requires a minimum completed-survey volume; ~75% of CAHs nationally fall "
            "below the threshold. This is not a quality finding — it is a reporting-"
            "participation one. Of your 50 matched peers, "
            f"{n_reporting_peers} report a star."
        )
    star_int = int(round(target_star))
    if _is_nan(peer_median_star):
        return (
            f"Your HCAHPS summary star rating is {star_int}/5. Too few of your matched "
            f"peers report a star to compute a meaningful peer median."
        )
    peer_med_int = int(round(peer_median_star))
    if target_star > peer_median_star:
        return (
            f"Your HCAHPS summary star rating is {star_int}/5, above the peer median of "
            f"{peer_med_int}/5. A patient-experience strength relative to peers."
        )
    if target_star < peer_median_star:
        return (
            f"Your HCAHPS summary star rating is {star_int}/5, below the peer median of "
            f"{peer_med_int}/5. Patient experience is a area worth attention — it is one "
            "of the most visible measures to the public via Medicare.gov."
        )
    return (
        f"Your HCAHPS summary star rating is {star_int}/5, matching the peer median. "
        "Average among reporting peers."
    )


def mortality_bottom_line(
    target_value: float, percentile: float, n_peers_reporting: int, peer_median: float
) -> str:
    """Bottom line for the Hybrid_HWM mortality panel. Lower = better."""
    if _is_nan(target_value) or _is_nan(percentile):
        return (
            "Your hospital does not report the Hybrid_HWM hospital-wide mortality "
            "measure in this refresh. Mortality requires sufficient inpatient volume "
            "for risk-standardization; non-reporting is common among smaller CAHs and "
            "is not a quality finding."
        )
    if percentile < 25:
        return (
            f"Your hospital-wide mortality measure of {target_value:.2f} is at the "
            f"{percentile:.0f}th percentile of {n_peers_reporting} reporting peers — "
            "lower (better) than most. Strong outcome performance."
        )
    if percentile < 75:
        return (
            f"Your hospital-wide mortality measure of {target_value:.2f} is at the "
            f"{percentile:.0f}th percentile of {n_peers_reporting} reporting peers "
            f"(median {peer_median:.2f}). Roughly average among peers."
        )
    return (
        f"Your hospital-wide mortality measure of {target_value:.2f} is at the "
        f"{percentile:.0f}th percentile of {n_peers_reporting} reporting peers — "
        f"above the peer median ({peer_median:.2f}). Worth a clinical-quality review."
    )


# ---------------------------------------------------------------------------
# Top-performer profile (page 2)
# ---------------------------------------------------------------------------

def top_performer_profile(
    top_summary: dict,
    all_peers_summary: dict,
    *,
    outcome_col_label: str = "readmission rate",
) -> str:
    """Narrative comparing top-quartile peers to the peer-group average.

    ``top_summary`` is from :func:`peer_matching.summarize_top_performers`;
    ``all_peers_summary`` is the same metrics over all peers (for contrast).
    Includes the required correlation-is-not-causation caveat.
    """
    n_top = top_summary.get("n", 0)
    if n_top == 0:
        return (
            "Too few peers report the outcome to compute a meaningful top-performer "
            "profile."
        )

    top_outcome = top_summary.get("mean_outcome", float("nan"))
    all_outcome = all_peers_summary.get("mean_outcome", float("nan"))

    lines = [
        f"The top-quartile peers on {outcome_col_label} (n={n_top}) average "
        f"{top_outcome:.2f} vs {all_outcome:.2f} for the full peer group. "
        "Their average financial profile:"
    ]

    # Build the bullet list of feature comparisons. Use the <bullet> tag in
    # the Paragraph so reportlab renders an actual bullet glyph (the literal
    # "•" character doesn't always render in Helvetica).
    feature_labels = {
        "operating_margin_feat": ("Operating margin", "+1pp = stronger"),
        "occupancy_rate_feat": ("Occupancy rate", "higher = more utilized"),
        "medicare_medicaid_charge_share_feat": ("Medicare/Medicaid charge share", "payer mix"),
        "beds_feat": ("Beds", "size"),
    }
    bullets: list[str] = []
    for col, (label, _) in feature_labels.items():
        top_v = top_summary.get(col, float("nan"))
        all_v = all_peers_summary.get(col, float("nan"))
        if _is_nan(top_v) or _is_nan(all_v):
            continue
        delta = top_v - all_v
        if col in ("operating_margin_feat", "occupancy_rate_feat",
                   "medicare_medicaid_charge_share_feat"):
            bullets.append(
                f"{label}: {top_v*100:.1f}% (peer avg {all_v*100:.1f}%; "
                f"{'+' if delta>=0 else ''}{delta*100:.1f}pp)"
            )
        else:
            bullets.append(f"{label}: {top_v:.1f} (peer avg {all_v:.1f})")

    # Use a real bullet glyph via the bullettext attribute on each Paragraph
    # line. reportlab renders these reliably in Helvetica.
    if bullets:
        lines.append("<br/>".join(
            f'<font color="#1f3a5f">▪</font>&nbsp;&nbsp;{b}' for b in bullets
        ))

    lines.append("")
    lines.append(
        "Caveat: these are correlations, not causation. Top performers may differ on "
        "unobserved factors (clinical processes, staffing, patient mix). Treat these "
        "as hypotheses for your quality committee, not proven levers."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Methodology + reporting-completeness summary
# ---------------------------------------------------------------------------

def methodology_block(
    n_peers: int,
    match_criteria: Iterable[str],
    n_universe_reporting: int,
    n_universe_total: int,
    period: str,
) -> str:
    """The 3-sentence methodology + limits paragraph for page 2.

    Pointing the reader to REPRESENTATIVENESS_REVIEW.md builds trust — it
    shows the analysis is aware of its own limits.
    """
    criteria_str = ", ".join(match_criteria)
    reporting_rate = 100 * n_universe_reporting / max(n_universe_total, 1)
    return (
        f"Peer group: {n_peers} most-similar Critical Access Hospitals nationally, "
        f"matched on {criteria_str} via standardized-distance matching (deterministic; "
        "no random sampling; your hospital is excluded from its own peer set). "
        f"All quality measures come from the CMS Provider Data Catalog (readmission and "
        f"mortality rates for {period}); financial features from HCRIS cost reports settled "
        f"through FY{config.OUTCOME_FEATURE_YEAR_CUTOFF}. "
        f"Nationally {n_universe_reporting} of {n_universe_total} CAHs "
        f"({reporting_rate:.0f}%) report Hybrid_HWR — non-reporting CAHs are "
        "systematically smaller and lower-volume, so conclusions apply to the "
        "reporting subset; see REPRESENTATIVENESS_REVIEW.md for the full caveat."
    )


def reporting_completeness_line(reported: int, total: int = 3) -> str:
    """One-liner for the 'at a glance' panel."""
    return f"{reported} of {total} key quality measures reported to CMS this refresh"
