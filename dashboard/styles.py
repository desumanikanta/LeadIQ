"""
LeadIQ — Refined Glassmorphism Stylesheet (Linear / Raycast / macOS aesthetic).

Supports Midnight Aurora (Dark) and Pastel Aurora (Light) themes with a
compact floating glass sidebar, Lucide SVG nav icons, segmented theme toggle,
and restrained micro-interactions.
"""

from __future__ import annotations

from urllib.parse import quote


def get_theme(mode: str = "dark") -> dict[str, str]:
    if mode == "light":
        return {
            "mode": "light",
            "bg": "#F5F3FF",
            "bg_gradient": (
                "radial-gradient(circle at 16% 12%, rgba(167, 139, 250, 0.16), transparent 42%), "
                "radial-gradient(circle at 86% 18%, rgba(56, 189, 248, 0.12), transparent 42%), #F6F5FF"
            ),
            "sidebar_bg": "rgba(255, 255, 255, 0.78)",
            "card_bg": "rgba(255, 255, 255, 0.74)",
            "card_solid": "#FFFFFF",
            "border": "rgba(139, 92, 246, 0.18)",
            "text": "#0F172A",
            "muted": "#475569",
            "accent": "#7C3AED",
            "accent_soft": "rgba(124, 58, 217, 0.12)",
            "blue": "#0284C7",
            "pink": "#EC4899",
            "coral": "#EA580C",
            "emerald": "#059669",
            "amber": "#D97706",
            "rose": "#E11D48",
            "plot_bg": "rgba(255, 255, 255, 0.0)",
            "grid": "rgba(15, 23, 42, 0.07)",
            "gauge_track": "rgba(15, 23, 42, 0.08)",
            "shadow": "0 8px 28px rgba(109, 40, 217, 0.07), inset 0 1px 0 rgba(255, 255, 255, 0.9)",
            "orb1": "rgba(167, 139, 250, 0.18)",
            "orb2": "rgba(56, 189, 248, 0.14)",
        }

    return {
        "mode": "dark",
        "bg": "#060918",
        "bg_gradient": (
            "radial-gradient(circle at 14% 10%, rgba(139, 92, 246, 0.18), transparent 42%), "
            "radial-gradient(circle at 86% 16%, rgba(34, 211, 238, 0.13), transparent 44%), "
            "radial-gradient(circle at 50% 90%, rgba(236, 72, 153, 0.10), transparent 45%), #060918"
        ),
        "sidebar_bg": "rgba(11, 16, 36, 0.72)",
        "card_bg": "rgba(15, 23, 42, 0.64)",
        "card_solid": "#0F172A",
        "border": "rgba(167, 139, 250, 0.22)",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "accent": "#8B5CF6",
        "accent_soft": "rgba(139, 92, 246, 0.18)",
        "blue": "#38BDF8",
        "pink": "#F472B6",
        "coral": "#FB923C",
        "emerald": "#34D399",
        "amber": "#FBBF24",
        "rose": "#FB7185",
        "plot_bg": "rgba(0, 0, 0, 0)",
        "grid": "rgba(148, 163, 184, 0.11)",
        "gauge_track": "rgba(148, 163, 184, 0.16)",
        "shadow": "0 14px 36px rgba(0, 0, 0, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.08)",
        "orb1": "rgba(139, 92, 246, 0.16)",
        "orb2": "rgba(34, 211, 238, 0.12)",
    }


def _lucide_mask(path_d: str) -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" '
        f'fill="none" stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f'{path_d}</svg>'
    )
    return f'url("data:image/svg+xml;utf8,{quote(svg)}")'


NAV_ICONS = {
    "nav_Overview": _lucide_mask('<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>'),
    "nav_Score_a_Lead": _lucide_mask('<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>'),
    "nav_Lead_Management": _lucide_mask('<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>'),
    "nav_Analytics": _lucide_mask('<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/>'),
    "nav_Model_Performance": _lucide_mask('<path d="M12 20v-6M6 20V10M18 20V4"/>'),
}


def build_css(t: dict[str, str]) -> str:
    icon_rules = "\n".join(
        f"""
        .st-key-{key} button::before {{
          content: "";
          width: 15px;
          height: 15px;
          flex-shrink: 0;
          background-color: currentColor;
          -webkit-mask-image: {mask};
          mask-image: {mask};
          -webkit-mask-repeat: no-repeat;
          mask-repeat: no-repeat;
          -webkit-mask-position: center;
          mask-position: center;
          -webkit-mask-size: contain;
          mask-size: contain;
          opacity: 0.88;
        }}
        """
        for key, mask in NAV_ICONS.items()
    )

    return f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

      html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
      }}

      /* Hide Streamlit Deploy button & footer branding cleanly */
      #MainMenu, footer, [data-testid="stAppDeployButton"], [data-testid="stToolbar"] {{
        display: none !important;
      }}
      header[data-testid="stHeader"] {{
        background: transparent !important;
        height: 2.5rem;
      }}

      .stApp {{
        background: {t['bg_gradient']};
        color: {t['text']};
        overflow-x: hidden;
      }}

      /* Restrained Ambient Orbs */
      .stApp::before, .stApp::after {{
        content: "";
        position: fixed;
        border-radius: 50%;
        filter: blur(80px);
        pointer-events: none;
        z-index: 0;
        animation: orbDrift 22s ease-in-out infinite alternate;
      }}
      .stApp::before {{ width: 320px; height: 320px; top: -60px; left: 18%; background: {t['orb1']}; }}
      .stApp::after {{ width: 300px; height: 300px; bottom: -80px; right: 10%; background: {t['orb2']}; animation-delay: -8s; }}

      /* Compact Main Content Padding */
      .block-container {{
        position: relative;
        z-index: 1;
        padding: 1.1rem 1.8rem 2.2rem 1.8rem !important;
        max-width: 1420px;
      }}

      /* Floating Glass Sidebar (242px on desktop) */
      @media (min-width: 769px) {{
        section[data-testid="stSidebar"] {{
          min-width: 242px !important;
          max-width: 242px !important;
          width: 242px !important;
          margin: 12px 0 12px 12px !important;
          height: calc(100vh - 24px) !important;
          border-radius: 20px !important;
          border: 1px solid {t['border']} !important;
          background: {t['sidebar_bg']} !important;
          backdrop-filter: blur(22px);
          -webkit-backdrop-filter: blur(22px);
          box-shadow: {t['shadow']};
        }}
      }}
      @media (max-width: 768px) {{
        section[data-testid="stSidebar"] {{
          background: {t['sidebar_bg']} !important;
          backdrop-filter: blur(22px);
          border-right: 1px solid {t['border']} !important;
        }}
        .block-container {{
          padding: 0.9rem 0.9rem 2rem 0.9rem !important;
        }}
      }}

      section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        padding: 1rem 0.85rem 0.9rem 0.85rem !important;
      }}
      section[data-testid="stSidebar"] .stElementContainer {{
        margin-bottom: 0.15rem !important;
      }}
      section[data-testid="stSidebar"] * {{
        color: {t['text']};
      }}

      /* Compact Left-Aligned Sidebar Nav Rows (no borders on inactive) */
      section[data-testid="stSidebar"] .stButton > button {{
        height: 40px !important;
        min-height: 40px !important;
        padding: 0 12px !important;
        justify-content: flex-start !important;
        gap: 10px !important;
        border-radius: 10px !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        box-shadow: none !important;
        transition: background 0.15s ease, color 0.15s ease, transform 0.15s ease !important;
      }}
      section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
        background: transparent !important;
        border: 1px solid transparent !important;
        color: {t['muted']} !important;
      }}
      section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
        background: rgba(139, 92, 246, 0.10) !important;
        color: {t['text']} !important;
        transform: translateX(2px);
      }}
      section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background: linear-gradient(90deg, rgba(139, 92, 246, 0.22) 0%, rgba(56, 189, 248, 0.10) 100%) !important;
        border: 1px solid rgba(167, 139, 250, 0.30) !important;
        border-left: 3px solid {t['accent']} !important;
        color: {t['text']} !important;
        font-weight: 600 !important;
        box-shadow: 0 0 18px rgba(139, 92, 246, 0.16) !important;
      }}

      /* Compact Segmented Theme Toggle in Sidebar */
      .st-key-theme_seg button {{
        height: 32px !important;
        min-height: 32px !important;
        justify-content: center !important;
        font-size: 0.75rem !important;
        border-radius: 8px !important;
        padding: 0 8px !important;
      }}
      .st-key-theme_light_btn button, .st-key-theme_dark_btn button {{
        height: 32px !important;
        min-height: 32px !important;
        justify-content: center !important;
        font-size: 0.74rem !important;
        border-radius: 8px !important;
        padding: 0 6px !important;
      }}

      {icon_rules}

      /* Native Widget Contrast */
      [data-testid="stWidgetLabel"] p,
      [data-testid="stWidgetLabel"] label,
      .stRadio label,
      .stSlider label,
      .stSelectbox label,
      .stMultiSelect label,
      .stTextInput label,
      .stFileUploader label,
      [data-testid="stMarkdownContainer"] p,
      [data-testid="stMarkdownContainer"] li,
      [data-testid="stMarkdownContainer"] h1,
      [data-testid="stMarkdownContainer"] h2,
      [data-testid="stMarkdownContainer"] h3,
      [data-testid="stMarkdownContainer"] h4,
      [data-testid="stMarkdownContainer"] h5 {{
        color: {t['text']} !important;
      }}

      .stSlider [data-baseweb="slider"] div[role="progressbar"] {{
        background: linear-gradient(90deg, {t['accent']} 0%, {t['blue']} 100%) !important;
      }}

      /* Light/Dark Native Widget Surfaces (Pills, Selectboxes, Inputs, File Uploader) */
      [data-baseweb="select"] > div,
      [data-baseweb="select"] > div > div,
      [data-baseweb="input"] > div,
      [data-baseweb="base-input"],
      [data-testid="stTextInput"] input,
      [data-testid="stFileUploader"] section {{
        background-color: {t['card_solid']} !important;
        color: {t['text']} !important;
        border-color: {t['border']} !important;
      }}
      [data-baseweb="select"] span,
      [data-baseweb="select"] div,
      [data-baseweb="select"] input,
      [data-baseweb="popover"] li,
      [data-baseweb="menu"] li {{
        color: {t['text']} !important;
      }}
      [data-baseweb="popover"],
      [data-baseweb="menu"] {{
        background-color: {t['card_solid']} !important;
        border: 1px solid {t['border']} !important;
      }}
      [data-testid="stPills"] button,
      [data-testid="stBaseButton-pills"],
      button[kind="pills"] {{
        background-color: {t['card_solid']} !important;
        color: {t['text']} !important;
        border: 1px solid {t['border']} !important;
        border-radius: 999px !important;
      }}
      [data-testid="stPills"] button[aria-checked="true"],
      [data-testid="stBaseButton-pillsActive"],
      button[kind="pillsActive"] {{
        background: linear-gradient(135deg, {t['accent']} 0%, {t['blue']} 100%) !important;
        color: #FFFFFF !important;
        border-color: transparent !important;
      }}
      [data-testid="stBaseButton-pillsActive"] p,
      [data-testid="stBaseButton-pillsActive"] span {{
        color: #FFFFFF !important;
      }}

      /* Primary Action Buttons in Main Area */
      .main .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
        background: linear-gradient(135deg, {t['accent']} 0%, {t['blue']} 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        height: 44px;
        font-weight: 700;
        font-size: 0.92rem;
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.30);
        transition: transform 0.16s ease, box-shadow 0.2s ease;
      }}
      .main .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{
        transform: translateY(-1px);
        box-shadow: 0 10px 26px rgba(56, 189, 248, 0.30);
      }}
      .main .stButton > button[kind="secondary"], .stDownloadButton > button {{
        background: {t['card_bg']} !important;
        color: {t['text']} !important;
        border: 1px solid {t['border']} !important;
        border-radius: 12px !important;
        backdrop-filter: blur(14px);
        font-weight: 600 !important;
      }}

      /* Glass Panels (20px radius, refined frosted surface) */
      .aurora-hero, .aurora-card {{
        background: {t['card_bg']};
        border: 1px solid {t['border']};
        border-radius: 20px;
        padding: 20px 22px;
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        box-shadow: {t['shadow']};
      }}
      .aurora-card {{
        transition: transform 0.2s ease, border-color 0.2s ease;
      }}
      .aurora-card:hover {{
        transform: translateY(-2px);
        border-color: {t['accent']};
      }}
      .hot-glow {{
        border-color: rgba(251, 146, 60, 0.45) !important;
        box-shadow: 0 10px 28px rgba(251, 146, 60, 0.14), inset 0 1px 0 rgba(255,255,255,0.10) !important;
      }}

      .breadcrumb-bar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 14px;
        font-size: 0.78rem;
        color: {t['muted']};
      }}
      .gradient-heading {{
        font-size: clamp(1.65rem, 2.8vw, 2.25rem);
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.12;
        background: linear-gradient(135deg, {t['text']} 0%, {t['accent']} 58%, {t['blue']} 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0 0 6px;
      }}
      .aurora-sub {{
        font-size: 0.88rem;
        color: {t['muted']};
        line-height: 1.5;
      }}
      .kpi-lbl {{
        font-size: 0.70rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: {t['muted']};
        font-weight: 700;
      }}
      .kpi-val {{
        font-size: 1.85rem;
        font-weight: 800;
        color: {t['text']};
        margin-top: 4px;
        font-variant-numeric: tabular-nums;
      }}
      .tech-badge {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.71rem;
        font-weight: 600;
        border: 1px solid {t['border']};
        background: {t['accent_soft']};
        color: {t['muted']};
      }}
      .pulse-dot {{
        width: 7px; height: 7px; border-radius: 50%;
        background: {t['emerald']};
        box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7);
        animation: pulseRing 2s infinite;
        display: inline-block;
      }}

      .badge-hot {{ background: rgba(251, 146, 60, 0.16); color: {t['coral']}; border: 1px solid rgba(251, 146, 60, 0.42); padding: 3px 11px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; display: inline-block; }}
      .badge-warm {{ background: rgba(139, 92, 246, 0.16); color: {t['accent']}; border: 1px solid rgba(139, 92, 246, 0.38); padding: 3px 11px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; display: inline-block; }}
      .badge-cold {{ background: rgba(148, 163, 184, 0.16); color: {t['muted']}; border: 1px solid rgba(148, 163, 184, 0.30); padding: 3px 11px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; display: inline-block; }}

      .reason-glass {{
        background: {t['card_bg']};
        border: 1px solid {t['border']};
        border-left: 3px solid {t['accent']};
        border-radius: 12px;
        padding: 10px 13px;
        margin-bottom: 8px;
        font-size: 0.84rem;
        color: {t['text']};
        backdrop-filter: blur(12px);
      }}
      .sparkle-banner {{
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(139, 92, 246, 0.16));
        border: 1px solid rgba(52, 211, 153, 0.40);
        border-radius: 14px;
        padding: 9px 13px;
        margin-bottom: 10px;
        font-size: 0.82rem;
        font-weight: 600;
        color: {t['text']};
      }}

      [data-testid="stSidebarCollapseButton"] svg,
      [data-testid="collapsedControl"] svg {{
        fill: {t['text']} !important;
        color: {t['text']} !important;
      }}

      @keyframes orbDrift {{
        0% {{ transform: translate(0px, 0px) scale(1); }}
        100% {{ transform: translate(24px, 16px) scale(1.06); }}
      }}
      @keyframes pulseRing {{
        0% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.65); }}
        70% {{ box-shadow: 0 0 0 7px rgba(52, 211, 153, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }}
      }}
      @keyframes auroraFloat {{
        0%, 100% {{ transform: translateY(0px); }}
        50% {{ transform: translateY(-5px); }}
      }}
      .aurora-float {{ animation: auroraFloat 5s ease-in-out infinite; }}

      @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{
          animation-duration: 0.01ms !important;
          animation-iteration-count: 1 !important;
          transition-duration: 0.01ms !important;
        }}
      }}
    </style>
    """
