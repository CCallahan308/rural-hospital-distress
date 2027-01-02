"""PDF generation for the CAH Quality Profile (2-page, board-ready).

Uses reportlab for precise layout control (header bands, two-column panels,
tables) and matplotlib for the percentile-distribution chart embedded as a
PNG. Output is a single PDF per hospital at
``reports/profiles/CAH_Profile_{CCN}_{slug}.pdf``.

Layout (see narrative.py for the prose that fills these slots):

  PAGE 1
    Header band        — hospital name, CCN, county, ownership, vintage
    "At a glance"      — readmission / star / mortality / completeness
    Readmission panel  — percentile chart + bottom-line narrative
    Nebraska panel     — in-state comparison numbers

  PAGE 2
    Top-10 peers table — CCN, name, state, beds, ownership, HWR, star
    Top performers     — narrative comparing top-quartile to peer avg
    Methodology block  — 3-sentence limits paragraph
    Footer             — prepared by + contact
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import HRFlowable

from src.utils import get_logger

log = get_logger(__name__)

# Palette — professional, accessible (red/green not the only signal).
# Keep BOTH the reportlab color objects (for the PDF) and plain hex strings
# (for matplotlib, which doesn't accept reportlab color objects).
NAVY_HEX = "#1f3a5f"
LIGHT_NAVY_HEX = "#3d5a80"
ACCENT_RED_HEX = "#c1432e"
ACCENT_GREEN_HEX = "#2a7a4f"
LIGHT_GREY_HEX = "#f4f4f4"
MID_GREY_HEX = "#888888"
DARK_TEXT_HEX = "#222222"

NAVY = colors.HexColor(NAVY_HEX)
LIGHT_NAVY = colors.HexColor(LIGHT_NAVY_HEX)
ACCENT_RED = colors.HexColor(ACCENT_RED_HEX)
ACCENT_GREEN = colors.HexColor(ACCENT_GREEN_HEX)
LIGHT_GREY = colors.HexColor(LIGHT_GREY_HEX)
MID_GREY = colors.HexColor(MID_GREY_HEX)
DARK_TEXT = colors.HexColor(DARK_TEXT_HEX)


@dataclass
class ProfileData:
    """Everything the PDF needs, pre-computed by the driver script."""

    # Identity
    ccn: str
    facility_name: str
    county: str
    state: str
    ownership: str
    beds: float
    vintage: str  # the period of the rates, e.g. "2024-07-01 to 2025-06-30"
    generated_date: str

    # Outcomes (target + percentile in its 50-peer group)
    hwr_value: float
    hwr_percentile: float  # higher = worse
    hwr_peer_median: float
    hwr_peer_values: np.ndarray  # for the chart
    hcahps_star: float
    hcahps_peer_median: float
    hcahps_n_peer_reporters: int
    hwm_value: float
    hwm_percentile: float
    hwm_peer_median: float

    # Nebraska in-state context
    n_ne_cahs_reporting: int
    ne_hwr_median: float
    ne_hwr_percentile: float  # in-state rank

    # Peer set + top performers (for page 2)
    peers_df: pd.DataFrame  # top-50, sorted nearest-first
    top_performer_summary: dict
    all_peer_summary: dict

    # Pre-written narratives
    hwr_narrative: str
    hcahps_narrative: str
    hwm_narrative: str
    top_performers_narrative: str
    methodology: str
    reporting_completeness_line: str

    # Contact
    prepared_by: str
    contact_line: str


# ---------------------------------------------------------------------------
# Chart helper
# ---------------------------------------------------------------------------

def _percentile_chart(
    target_value: float,
    peer_values: np.ndarray,
    label: str,
    *,
    lower_is_better: bool = True,
) -> bytes:
    """Horizontal distribution chart: peer values as a strip, target highlighted.

    Returns PNG bytes (no temp file needed).
    """
    peers = np.asarray(peer_values, dtype=float)
    peers = peers[~np.isnan(peers)]

    fig, ax = plt.subplots(figsize=(6.5, 1.7))

    if len(peers) == 0 or np.isnan(target_value):
        ax.text(0.5, 0.5, "No peer data available", ha="center", va="center",
                transform=ax.transAxes, color=MID_GREY_HEX)
        ax.axis("off")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        return buf.getvalue()

    # Peer dot strip with light jitter.
    rng = np.random.default_rng(42)
    y_jitter = rng.uniform(-0.18, 0.18, len(peers))
    ax.scatter(peers, y_jitter, color=LIGHT_NAVY_HEX, alpha=0.5, s=32,
               edgecolor="white", linewidth=0.5, label=f"Peers (n={len(peers)})")

    # Peer median tick.
    med = float(np.median(peers))
    ax.axvline(med, color=MID_GREY_HEX, linestyle="--", linewidth=1,
               label=f"Peer median {med:.2f}")

    # Target marker (red, larger).
    ax.axvline(target_value, color=ACCENT_RED_HEX, linewidth=2)
    ax.scatter([target_value], [0], color=ACCENT_RED_HEX, s=130,
               marker="D", zorder=5, label=f"You: {target_value:.2f}", edgecolor="white")

    ax.set_yticks([])
    # X-axis label shortened + padded so it doesn't crowd the tick labels.
    ax.set_xlabel("Hybrid_HWR rate  (risk-standardized 30-day readmission; lower = better)",
                  fontsize=8, labelpad=6, color=DARK_TEXT_HEX)
    ax.set_ylim(-0.5, 0.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(MID_GREY_HEX)
    # Legend below the axis, compact.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.55), ncol=3, fontsize=7.5,
              frameon=False, handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------

def _styles() -> dict[str, ParagraphStyle]:
    ss = getSampleStyleSheet()
    base = ss["Normal"]
    return {
        "title": ParagraphStyle("title", parent=base, fontName="Helvetica-Bold",
                                fontSize=16, textColor=colors.white, leading=19),
        "subtitle": ParagraphStyle("subtitle", parent=base, fontName="Helvetica",
                                   fontSize=9, textColor=colors.white, leading=12),
        "h2": ParagraphStyle("h2", parent=base, fontName="Helvetica-Bold",
                             fontSize=12, textColor=NAVY, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base, fontName="Helvetica",
                               fontSize=9.5, textColor=DARK_TEXT, leading=13),
        "body_small": ParagraphStyle("body_small", parent=base, fontName="Helvetica",
                                     fontSize=8, textColor=DARK_TEXT, leading=11),
        "metric_value": ParagraphStyle("metric_value", parent=base,
                                       fontName="Helvetica-Bold", fontSize=18,
                                       textColor=NAVY, leading=20),
        "metric_label": ParagraphStyle("metric_label", parent=base,
                                       fontName="Helvetica", fontSize=8,
                                       textColor=MID_GREY, leading=10),
        "footer": ParagraphStyle("footer", parent=base, fontName="Helvetica-Oblique",
                                 fontSize=7.5, textColor=MID_GREY, leading=10),
        "methodology": ParagraphStyle("methodology", parent=base, fontName="Helvetica",
                                      fontSize=8, textColor=DARK_TEXT, leading=11),
    }


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_profile_pdf(data: ProfileData, out_path: Path) -> Path:
    """Assemble the 2-page PDF."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path), pagesize=LETTER,
        leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        topMargin=0.55 * inch, bottomMargin=0.55 * inch,
        title=f"CAH Quality Profile — {data.facility_name}",
    )
    s = _styles()
    story: list[Any] = []
    usable_width = LETTER[0] - 1.2 * inch

    # ---- Header band ------------------------------------------------------
    header_left = Paragraph(
        f"{data.facility_name}<br/>"
        f"<font size=9>CCN {data.ccn} · {data.county}, {data.state} · {data.ownership}</font>",
        s["title"],
    )
    header_right = Paragraph(
        f"CAH QUALITY PROFILE<br/>"
        f"<font size=9>{data.generated_date}</font><br/>"
        f"<font size=7>{data.vintage}</font>",
        ParagraphStyle("hdr_r", parent=s["subtitle"], alignment=2),  # right
    )
    header = Table([[header_left, header_right]], colWidths=[usable_width * 0.62,
                                                              usable_width * 0.38])
    header.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story += [header, Spacer(1, 10)]

    # ---- At a glance panel (4 metric tiles) -------------------------------
    story.append(Paragraph("At a glance", s["h2"]))

    def _metric_tile(value: str, label: str, value_color=NAVY) -> Table:
        val_style = ParagraphStyle("v", parent=s["metric_value"], textColor=value_color)
        cell = Table(
            [[Paragraph(value, val_style)], [Paragraph(label, s["metric_label"])]],
            colWidths=[usable_width / 4 - 6],
        )
        cell.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GREY),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.white),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ]))
        return cell

    hwr_str = f"{data.hwr_value:.1f}" if not np.isnan(data.hwr_value) else "N/R"
    star_str = f"{int(data.hcahps_star)}/5" if not np.isnan(data.hcahps_star) else "N/R"
    hwm_str = f"{data.hwm_value:.2f}" if not np.isnan(data.hwm_value) else "N/R"
    # Reporting completeness: count how many of the 3 are reported.
    reported_count = sum(
        not np.isnan(v) for v in (data.hwr_value, data.hcahps_star, data.hwm_value)
    )
    completeness_str = f"{reported_count}/3"

    # Color-code readmission tile by percentile (lower=better so green=low pct).
    hwr_color = NAVY
    if not np.isnan(data.hwr_value):
        if not np.isnan(data.hwr_percentile):
            hwr_color = ACCENT_GREEN if data.hwr_percentile < 25 else (
                ACCENT_RED if data.hwr_percentile >= 90 else NAVY
            )
    # HCAHPS: green if >=4, red if <=2, else navy.
    star_color = NAVY
    if not np.isnan(data.hcahps_star):
        star_color = ACCENT_GREEN if data.hcahps_star >= 4 else (
            ACCENT_RED if data.hcahps_star <= 2 else NAVY
        )

    glance = Table(
        [[
            _metric_tile(hwr_str, "Readmission (Hybrid_HWR)<br/>lower = better", hwr_color),
            _metric_tile(star_str, "HCAHPS summary star<br/>higher = better", star_color),
            _metric_tile(hwm_str, "Mortality (Hybrid_HWM)<br/>lower = better"),
            _metric_tile(completeness_str, "Measures reported<br/>of 3 key measures"),
        ]],
        colWidths=[usable_width / 4] * 4,
    )
    glance.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [glance, Spacer(1, 4),
              Paragraph(data.reporting_completeness_line, s["body_small"]),
              Spacer(1, 12)]

    # ---- Readmission deep-dive -------------------------------------------
    story.append(Paragraph("Readmission (Hybrid_HWR) — primary measure", s["h2"]))
    if not np.isnan(data.hwr_value):
        chart_png = _percentile_chart(
            data.hwr_value, data.hwr_peer_values,
            "Hybrid_HWR rate (risk-standardized 30-day readmission)",
            lower_is_better=True,
        )
        story.append(Image(io.BytesIO(chart_png), width=usable_width, height=1.85 * inch))
        story.append(Spacer(1, 4))
    story.append(Paragraph(data.hwr_narrative, s["body"]))
    story.append(Spacer(1, 8))

    # ---- Nebraska comparison ---------------------------------------------
    if not np.isnan(data.ne_hwr_percentile):
        ne_line = (
            f"In-state context: of {data.n_ne_cahs_reporting} Nebraska CAHs reporting "
            f"Hybrid_HWR, your rate of {data.hwr_value:.1f} is at the "
            f"{data.ne_hwr_percentile:.0f}th percentile (state median "
            f"{data.ne_hwr_median:.1f})."
        )
    else:
        ne_line = (
            f"In-state context: Nebraska has {data.n_ne_cahs_reporting} CAHs reporting "
            "Hybrid_HWR (state median "
            f"{data.ne_hwr_median:.1f}). Your hospital does not report this measure."
        )
    story.append(Paragraph(ne_line, s["body"]))

    # ---- Page 2 ----------------------------------------------------------
    story.append(PageBreak())

    # ---- Top-10 peers table ----------------------------------------------
    story.append(Paragraph("Your 10 nearest peers (matched on size, occupancy, "
                           "payer mix, ownership, region)", s["h2"]))
    top10 = data.peers_df.head(10).copy()
    # Build a compact table. Use Paragraph cells for the long text columns
    # (Hospital name, Ownership) so they wrap instead of truncating mid-word.
    def _fmt(v, fmt="{:.1f}", na="—"):
        try:
            if pd.isna(v):
                return na
            return fmt.format(float(v))
        except (TypeError, ValueError):
            return na

    cell_style = ParagraphStyle("cell", fontName="Helvetica", fontSize=8,
                                 textColor=DARK_TEXT, leading=10)
    cell_nowrap = ParagraphStyle("celln", parent=cell_style, alignment=1)  # center
    header_style = ParagraphStyle("hdr", fontName="Helvetica-Bold", fontSize=8,
                                  textColor=colors.white, leading=10, alignment=1)

    rows = [[Paragraph("Hospital", header_style),
             Paragraph("State", header_style),
             Paragraph("Beds", header_style),
             Paragraph("Ownership", header_style),
             Paragraph("HWR", header_style),
             Paragraph("Star", header_style)]]
    for _, r in top10.iterrows():
        rows.append([
            Paragraph(str(r.get("facility_name", "")), cell_style),
            Paragraph(str(r.get("state", "")), cell_nowrap),
            Paragraph(_fmt(r.get("beds_feat")), cell_nowrap),
            Paragraph(str(r.get("ownership", "")), cell_style),
            Paragraph(_fmt(r.get("hybrid_hwr")), cell_nowrap),
            Paragraph(_fmt(r.get("hcahps_star"), "{:.0f}"), cell_nowrap),
        ])
    peers_table = Table(rows, colWidths=[
        usable_width * 0.30, usable_width * 0.07, usable_width * 0.07,
        usable_width * 0.26, usable_width * 0.09, usable_width * 0.07,
    ], repeatRows=1)
    peers_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_GREY]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [peers_table, Spacer(1, 12)]

    # ---- Top performers panel --------------------------------------------
    story.append(Paragraph("What top-performing peers look like", s["h2"]))
    story.append(Paragraph(data.top_performers_narrative, s["body"]))
    story.append(Spacer(1, 10))

    # ---- Methodology -----------------------------------------------------
    story.append(Paragraph("Methodology &amp; limits", s["h2"]))
    story.append(Paragraph(data.methodology, s["methodology"]))
    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", color=MID_GREY, thickness=0.5))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"Prepared by {data.prepared_by} · {data.contact_line}<br/>"
        "All data from public CMS sources (Provider Data Catalog + HCRIS). "
        "This profile is for benchmarking and discussion; it is not clinical advice.",
        s["footer"],
    ))

    doc.build(story)
    log.info("Profile PDF written → %s", out_path)
    return out_path
