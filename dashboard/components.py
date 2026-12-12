"""
Reusable Glassmorphism 2.0 UI components, playful AI Mascot SVGs,
unique KPI micro-visualizations, and Plotly styling for LeadIQ.
"""

from __future__ import annotations

from urllib.parse import quote
import plotly.graph_objects as go
import streamlit as st

FAVICON_SVG = (
    "data:image/svg+xml,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
    "<rect width='32' height='32' rx='8' fill='%23060918'/>"
    "<path d='M7 21L13 14L18 17L25 9' stroke='%238B5CF6' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round' fill='none'/>"
    "<circle cx='25' cy='9' r='2.5' fill='%2338BDF8'/>"
    "</svg>"
)


def _svg_uri(svg: str) -> str:
    return f"data:image/svg+xml;utf8,{quote(svg)}"


def logo_html(t: dict[str, str], compact: bool = False) -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="34" height="34" viewBox="0 0 34 34" fill="none">'
        f'<defs><linearGradient id="lqG" x1="0" y1="0" x2="34" y2="34" gradientUnits="userSpaceOnUse">'
        f'<stop stop-color="{t["accent"]}"/><stop offset="0.6" stop-color="{t["blue"]}"/><stop offset="1" stop-color="{t["pink"]}"/></linearGradient></defs>'
        f'<rect width="34" height="34" rx="10" fill="url(#lqG)"/>'
        f'<path d="M8 22L14 14.5L19 18L26 9.5" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<circle cx="26" cy="9.5" r="2.5" fill="{t["emerald"]}"/>'
        f'</svg>'
    )
    sub = "" if compact else f'<div style="font-size:0.72rem;color:{t["muted"]};margin-top:2px;">Turn enquiries into enrollments.</div>'
    return (
        f'<div style="display:flex;align-items:center;gap:10px;">'
        f'<img src="{_svg_uri(svg)}" width="34" height="34" alt="LeadIQ Logo" style="border-radius:10px;display:block;" />'
        f'<div><div style="font-weight:800;font-size:1.1rem;color:{t["text"]};letter-spacing:-0.02em;line-height:1.1;">LeadIQ</div>{sub}</div>'
        f'</div>'
    )


def ai_mascot_svg(t: dict[str, str], size: int = 44) -> str:
    """Friendly geometric AI mascot ('IQ-Bot') with glowing eyes and orbital ring."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 64 64" fill="none">'
        f'<defs><linearGradient id="botG" x1="10" y1="10" x2="54" y2="54" gradientUnits="userSpaceOnUse">'
        f'<stop stop-color="{t["accent"]}"/><stop offset="1" stop-color="{t["blue"]}"/></linearGradient></defs>'
        f'<ellipse cx="32" cy="34" rx="26" ry="12" transform="rotate(-18 32 34)" stroke="{t["pink"]}" stroke-opacity="0.45" stroke-width="1.8" stroke-dasharray="4 3"/>'
        f'<rect x="16" y="16" width="32" height="30" rx="12" fill="url(#botG)"/>'
        f'<rect x="21" y="24" width="22" height="12" rx="6" fill="#0F172A"/>'
        f'<circle cx="27" cy="30" r="2.6" fill="{t["emerald"]}"/>'
        f'<circle cx="37" cy="30" r="2.6" fill="{t["blue"]}"/>'
        f'<path d="M32 10V16" stroke="{t["accent"]}" stroke-width="2.4" stroke-linecap="round"/>'
        f'<circle cx="32" cy="9" r="3" fill="{t["coral"]}"/>'
        f'<path d="M52 14L53.5 17.5L57 19L53.5 20.5L52 24L50.5 20.5L47 19L50.5 17.5Z" fill="{t["amber"]}"/>'
        f'</svg>'
    )
    return f'<img src="{_svg_uri(svg)}" width="{size}" height="{size}" alt="IQ-Bot Mascot" style="display:block;" />'


def aurora_illustration_svg(t: dict[str, str], conv_rate: float) -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="236" height="148" viewBox="0 0 236 148" fill="none">'
        f'<defs><linearGradient id="orbG" x1="20" y1="100" x2="210" y2="30" gradientUnits="userSpaceOnUse">'
        f'<stop stop-color="{t["accent"]}"/><stop offset="0.55" stop-color="{t["blue"]}"/><stop offset="1" stop-color="{t["pink"]}"/></linearGradient></defs>'
        f'<rect x="8" y="10" width="220" height="128" rx="22" fill="{t["card_solid"]}" fill-opacity="0.86" stroke="{t["accent"]}" stroke-opacity="0.45"/>'
        f'<circle cx="176" cy="48" r="26" stroke="{t["accent"]}" stroke-opacity="0.28" stroke-dasharray="4 3"/>'
        f'<circle cx="176" cy="48" r="16" fill="url(#orbG)" fill-opacity="0.24" stroke="{t["blue"]}" stroke-opacity="0.6"/>'
        f'<circle cx="176" cy="48" r="6" fill="{t["emerald"]}"/>'
        f'<path d="M24 108 C54 100, 74 64, 102 74 C130 84, 152 44, 176 48" stroke="url(#orbG)" stroke-width="3.2" stroke-linecap="round"/>'
        f'<path d="M24 118 C62 112, 92 92, 124 94 C150 96, 170 76, 206 70" stroke="{t["emerald"]}" stroke-width="2" stroke-dasharray="3 4" stroke-linecap="round"/>'
        f'<text x="24" y="36" fill="{t["muted"]}" font-size="10" font-family="sans-serif" font-weight="700">AURORA INTELLIGENCE</text>'
        f'<text x="24" y="54" fill="{t["text"]}" font-size="14" font-family="sans-serif" font-weight="800">Conv. {conv_rate:.1f}%</text>'
        f'</svg>'
    )
    return f'<img class="aurora-float" src="{_svg_uri(svg)}" width="236" height="148" alt="Aurora Intelligence Orb" style="display:block;max-width:100%;" />'


def circular_ring_svg(t: dict[str, str], pct: float) -> str:
    r = 18
    c = 2 * 3.14159 * r
    offset = c * (1 - max(0.0, min(100.0, pct)) / 100.0)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="46" height="46" viewBox="0 0 46 46">'
        f'<circle cx="23" cy="23" r="{r}" fill="none" stroke="{t["grid"]}" stroke-width="5"/>'
        f'<circle cx="23" cy="23" r="{r}" fill="none" stroke="{t["accent"]}" stroke-width="5" '
        f'stroke-dasharray="{c:.1f}" stroke-dashoffset="{offset:.1f}" stroke-linecap="round" transform="rotate(-90 23 23)"/>'
        f'</svg>'
    )
    return f'<img src="{_svg_uri(svg)}" width="46" height="46" alt="Score Ring" />'


def stacked_cards_svg(t: dict[str, str]) -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="46" height="40" viewBox="0 0 46 40" fill="none">'
        f'<rect x="10" y="2" width="32" height="22" rx="6" fill="{t["blue"]}" fill-opacity="0.24" stroke="{t["blue"]}" stroke-opacity="0.45"/>'
        f'<rect x="6" y="8" width="32" height="22" rx="6" fill="{t["accent"]}" fill-opacity="0.30" stroke="{t["accent"]}" stroke-opacity="0.55"/>'
        f'<rect x="2" y="14" width="32" height="22" rx="6" fill="{t["card_solid"]}" stroke="{t["pink"]}" stroke-opacity="0.65"/>'
        f'<path d="M9 24H25M9 29H19" stroke="{t["text"]}" stroke-width="2" stroke-linecap="round"/>'
        f'</svg>'
    )
    return f'<img src="{_svg_uri(svg)}" width="46" height="40" alt="Enquiries Stack" />'


def mint_sparkline_svg(t: dict[str, str], points: list[float]) -> str:
    if not points:
        points = [30.0, 45.0, 52.0, 54.0]
    mn, mx = min(points), max(points)
    span = max(1.0, mx - mn)
    coords = []
    for idx, val in enumerate(points):
        x = 4 + idx * (72 / max(1, len(points) - 1))
        y = 26 - ((val - mn) / span) * 20
        coords.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(coords)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="80" height="32" viewBox="0 0 80 32" fill="none">'
        f'<polyline points="{poly}" stroke="{t["emerald"]}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
        f'</svg>'
    )
    return f'<img src="{_svg_uri(svg)}" width="80" height="32" alt="Conversion Trend" />'


def empty_score_svg(t: dict[str, str]) -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="120" height="100" viewBox="0 0 120 100" fill="none">'
        f'<circle cx="60" cy="50" r="38" stroke="{t["accent"]}" stroke-opacity="0.3" stroke-dasharray="5 4"/>'
        f'<circle cx="60" cy="50" r="24" fill="{t["accent"]}" fill-opacity="0.14" stroke="{t["blue"]}" stroke-opacity="0.6"/>'
        f'<path d="M52 50L58 56L70 43" stroke="{t["emerald"]}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<path d="M96 20L98 25L103 27L98 29L96 34L94 29L89 27L94 25Z" fill="{t["amber"]}"/>'
        f'</svg>'
    )
    return f'<img class="aurora-float" src="{_svg_uri(svg)}" width="120" height="100" alt="Ready to Analyze" />'


def empty_search_svg(t: dict[str, str]) -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="110" height="90" viewBox="0 0 110 90" fill="none">'
        f'<circle cx="48" cy="42" r="24" stroke="{t["accent"]}" stroke-width="3" fill="{t["accent"]}" fill-opacity="0.10"/>'
        f'<path d="M66 60L84 76" stroke="{t["blue"]}" stroke-width="4" stroke-linecap="round"/>'
        f'<circle cx="42" cy="40" r="2.5" fill="{t["text"]}"/><circle cx="54" cy="40" r="2.5" fill="{t["text"]}"/>'
        f'<path d="M43 49C46 46 50 46 53 49" stroke="{t["muted"]}" stroke-width="2" stroke-linecap="round"/>'
        f'</svg>'
    )
    return f'<img src="{_svg_uri(svg)}" width="110" height="90" alt="No Matching Leads" />'


def style_plotly(fig: go.Figure, t: dict[str, str], height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height,
        autosize=True,
        paper_bgcolor=t["plot_bg"],
        plot_bgcolor=t["plot_bg"],
        font=dict(family="Plus Jakarta Sans, sans-serif", color=t["text"], size=12),
        title=dict(font=dict(color=t["text"], size=14), x=0.02),
        margin=dict(l=20, r=24, t=50, b=28),
        hoverlabel=dict(
            bgcolor=t["card_solid"],
            bordercolor=t["accent"],
            font=dict(color=t["text"], family="Plus Jakarta Sans, sans-serif", size=12),
        ),
        xaxis=dict(
            automargin=True,
            gridcolor=t["grid"],
            linecolor=t["border"],
            tickfont=dict(color=t["muted"], size=11),
            title_font=dict(color=t["muted"], size=11),
        ),
        yaxis=dict(
            automargin=True,
            gridcolor=t["grid"],
            linecolor=t["border"],
            tickfont=dict(color=t["muted"], size=11),
            title_font=dict(color=t["muted"], size=11),
        ),
        legend=dict(
            font=dict(color=t["text"], size=11),
            orientation="h",
            yanchor="bottom",
            y=-0.24,
            xanchor="center",
            x=0.5,
        ),
    )
    # Apply subtle rounded corners on bar traces where supported
    for trace in fig.data:
        if getattr(trace, "type", None) == "bar":
            trace.update(marker_cornerradius=6)
    return fig


def render_radial_gauge(score: int, t: dict[str, str], category: str = "Hot") -> None:
    """Compact full-circle SVG radial progress ring with violet-to-cyan gradient and subtle glow."""
    clamped = max(0, min(100, int(score)))
    size = 168
    stroke = 12
    radius = (size - stroke) / 2
    circ = 2 * 3.14159265 * radius
    offset = circ * (1.0 - clamped / 100.0)

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        f'<defs>'
        f'<linearGradient id="scoreRingG" x1="0" y1="0" x2="{size}" y2="{size}" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{t["accent"]}"/>'
        f'<stop offset="100%" stop-color="{t["blue"]}"/>'
        f'</linearGradient>'
        f'<filter id="ringGlow" x="-20%" y="-20%" width="140%" height="140%">'
        f'<feGaussianBlur stdDeviation="3.5" result="blur"/>'
        f'<feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>'
        f'</filter>'
        f'</defs>'
        f'<circle cx="{size/2}" cy="{size/2}" r="{radius}" fill="none" stroke="{t["gauge_track"]}" stroke-width="{stroke}"/>'
        f'<circle cx="{size/2}" cy="{size/2}" r="{radius}" fill="none" stroke="url(#scoreRingG)" stroke-width="{stroke}" '
        f'stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}" stroke-linecap="round" '
        f'transform="rotate(-90 {size/2} {size/2})" filter="url(#ringGlow)"/>'
        f'</svg>'
    )

    st.html(
        f'<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:4px 0 8px;">'
        f'<div style="position:relative;width:{size}px;height:{size}px;display:flex;align-items:center;justify-content:center;">'
        f'<img src="{_svg_uri(svg)}" width="{size}" height="{size}" alt="Score {clamped} of 100" style="display:block;" />'
        f'<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;">'
        f'<div style="font-size:2.4rem;font-weight:800;line-height:1;letter-spacing:-0.03em;color:{t["text"]};">{clamped}</div>'
        f'<div style="font-size:0.74rem;font-weight:600;color:{t["muted"]};margin-top:4px;">out of 100</div>'
        f'</div></div>'
        f'<div style="margin-top:6px;">{badge_html(category)}</div>'
        f'</div>'
    )


def badge_html(category: str) -> str:
    cls = "badge-hot" if category == "Hot" else ("badge-warm" if category == "Warm" else "badge-cold")
    return f'<span class="{cls}">{category}</span>'


@st.dialog("Lead Intelligence Detail")
def show_lead_detail_dialog(lead: dict) -> None:
    st.markdown(f"### {lead['enquiry_id']} · {lead['course']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Lead Score", f"{int(lead['lead_score'])} / 100")
    c2.metric("Category", lead["lead_category"])
    c3.markdown(f"**Next Action**\n\n{lead['next_action']}")
    st.markdown(
        f"**Source:** `{lead['source']}` · **Location:** `{lead['location']}` · "
        f"**Response Time:** `{lead['response_time_hours']} hrs` · **Follow-ups:** `{int(lead['number_of_followups'])}`"
    )
    st.markdown("**Top 3 Additive Log-Odds Reasons:**")
    for idx, r in enumerate(lead["reasons"], start=1):
        st.markdown(f"{idx}. {r}")
    outcome_label = "Joined (1)" if int(lead["actual_outcome"]) == 1 else "Not Joined (0)"
    st.caption(f"Historical synthetic outcome: {outcome_label}")
