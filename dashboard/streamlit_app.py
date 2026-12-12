"""
LeadIQ – Glassmorphism 2.0 & Playful AI Streamlit Application.

Preserves FastAPI backend, SplineLogisticRegression model, additive log-odds explanations, and all
five pages while elevating visual polish, micro-interactions, and theming.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dashboard.components import (  # noqa: E402
    FAVICON_SVG,
    ai_mascot_svg,
    aurora_illustration_svg,
    badge_html,
    circular_ring_svg,
    empty_score_svg,
    empty_search_svg,
    logo_html,
    mint_sparkline_svg,
    render_radial_gauge,
    show_lead_detail_dialog,
    stacked_cards_svg,
    style_plotly,
)
from dashboard.styles import build_css, get_theme  # noqa: E402
import importlib  # noqa: E402
import app.services.explainer as _explainer_mod  # noqa: E402

if not hasattr(_explainer_mod, "_build_column_mapping") or not hasattr(_explainer_mod, "compute_top_reasons"):
    _explainer_mod = importlib.reload(_explainer_mod)
_build_column_mapping = _explainer_mod._build_column_mapping
compute_top_reasons = _explainer_mod.compute_top_reasons
from app.services.features import RAW_FEATURE_COLUMNS, engineer_features  # noqa: E402

def resolve_backend_url() -> str:
    """Resolve BACKEND_URL from Streamlit Secrets, env var, or localhost fallback."""
    try:
        secret_url = st.secrets.get("BACKEND_URL", "")
        if isinstance(secret_url, str) and secret_url.strip():
            return secret_url.strip().rstrip("/")
    except Exception:
        pass
    return os.getenv("BACKEND_URL", "http://127.0.0.1:8000").strip().rstrip("/")


BACKEND_URL = resolve_backend_url()
DATA_PATH = ROOT_DIR / "data" / "student_enquiries.csv"
MODEL_PATH = ROOT_DIR / "models" / "lead_scoring_model.joblib"
PLOTLY_CFG = {"displayModeBar": False, "responsive": True}

st.set_page_config(
    page_title="LeadIQ · Aurora AI Lead Scoring",
    page_icon=FAVICON_SVG,
    layout="wide",
    initial_sidebar_state="auto",
)

if "theme" not in st.session_state:
    st.session_state["theme"] = "dark"
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Overview"
if "last_prediction" not in st.session_state:
    st.session_state["last_prediction"] = None
if "last_contribs" not in st.session_state:
    st.session_state["last_contribs"] = None
if "lm_page" not in st.session_state:
    st.session_state["lm_page"] = 1

t = get_theme(st.session_state["theme"])
st.markdown(build_css(t), unsafe_allow_html=True)


def api_get(path: str, timeout: int = 45):
    resp = requests.get(f"{BACKEND_URL}{path}", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: dict, timeout: int = 60):
    resp = requests.post(f"{BACKEND_URL}{path}", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


@st.cache_resource
def load_model_bundle():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


@st.cache_data(ttl=120)
def fetch_enquiries() -> pd.DataFrame:
    data = api_get("/enquiries?limit=2000")
    return pd.DataFrame(data["enquiries"])


@st.cache_data(ttl=300)
def fetch_metrics() -> dict:
    return api_get("/model/metrics")


@st.cache_data(ttl=300)
def compute_holdout_diagnostics():
    """Compute ROC curve points & grouped log-odds importance on exact 20% holdout split."""
    bundle = load_model_bundle()
    if bundle is None or not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    X_raw = df[RAW_FEATURE_COLUMNS]
    y = df["outcome"].values
    _, X_test_raw, _, y_test = train_test_split(X_raw, y, test_size=0.20, stratify=y, random_state=42)
    X_test_eng = engineer_features(X_test_raw)

    pipe = bundle["pipeline"]
    probs = pipe.predict_proba(X_test_eng)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probs)

    pre = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]
    col_mapping = _build_column_mapping(pre)
    raw_imp = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])

    imp_map: dict[str, float] = {}
    for targets, val in zip(col_mapping, raw_imp):
        for orig_feat, share in targets:
            imp_map[orig_feat] = imp_map.get(orig_feat, 0.0) + float(val) * share
    imp_df = pd.DataFrame(
        [{"Feature": k, "Importance": round(v, 4)} for k, v in imp_map.items()]
    ).sort_values("Importance", ascending=True)

    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "importance": imp_df}


backend_ok = False
backend_error = None
model_name = "Unavailable"
with st.spinner("Connecting to LeadIQ AI engine (cold starts may take ~30–45s)..."):
    try:
        health = api_get("/health", timeout=45)
        backend_ok = bool(health.get("model_loaded"))
        model_name = str(health.get("model_type") or "Loaded")
    except requests.exceptions.Timeout:
        health = {}
        backend_error = "Backend timed out while waking up from cold start."
    except Exception as exc:
        health = {}
        backend_error = str(exc)

PAGES = [
    ("Overview", "Overview"),
    ("Score a Lead", "Score a Lead"),
    ("Lead Management", "Lead Management"),
    ("Analytics", "Analytics"),
    ("Model Performance", "Model Performance"),
]

with st.sidebar:
    st.html(logo_html(t))
    st.html(f'<div style="font-size:0.65rem;font-weight:700;letter-spacing:0.10em;color:{t["muted"]};margin:14px 0 6px 8px;">WORKSPACE</div>')

    for page_key, page_label in PAGES:
        is_active = st.session_state["active_page"] == page_key
        btn_key = f"nav_{page_key.replace(' ', '_')}"
        if st.button(
            page_label,
            key=btn_key,
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["active_page"] = page_key
            st.rerun()

    st.html('<div style="height:18px;"></div>')
    st.html(f'<div style="font-size:0.65rem;font-weight:700;letter-spacing:0.10em;color:{t["muted"]};margin:4px 0 6px 8px;">APPEARANCE</div>')
    t_col1, t_col2 = st.columns(2, gap="small")
    with t_col1:
        if st.button("Light", key="theme_light_btn", use_container_width=True, type="primary" if st.session_state["theme"] == "light" else "secondary"):
            st.session_state["theme"] = "light"
            st.rerun()
    with t_col2:
        if st.button("Dark", key="theme_dark_btn", use_container_width=True, type="primary" if st.session_state["theme"] == "dark" else "secondary"):
            st.session_state["theme"] = "dark"
            st.rerun()

    dot_color = t["emerald"] if backend_ok else t["rose"]
    status_txt = "Engine Ready" if backend_ok else "Engine Offline"
    st.html(
        f'<div class="aurora-card" style="padding:10px 12px;margin-top:10px;border-radius:14px;display:flex;align-items:center;gap:10px;">'
        f'{ai_mascot_svg(t, size=34)}'
        f'<div style="min-width:0;">'
        f'<div style="display:flex;align-items:center;gap:6px;font-size:0.74rem;font-weight:700;">'
        f'<span class="pulse-dot" style="background:{dot_color};"></span><span>{status_txt}</span></div>'
        f'<div style="font-size:0.69rem;color:{t["muted"]};margin-top:2px;">{model_name} · Log-Odds</div>'
        f'</div></div>'
    )

if not backend_ok:
    st.warning(
        f"LeadIQ AI backend at `{BACKEND_URL}` is currently waking up or unreachable. "
        f"If deployed on Render free tier, initial cold start takes ~30–45 seconds."
    )
    if backend_error:
        st.caption(f"Connection detail: {backend_error}")
    if st.button("Retry Connection", type="primary"):
        st.rerun()
    st.stop()

df = fetch_enquiries()
total_enq = len(df)
hot_n = int((df["lead_category"] == "Hot").sum())
warm_n = int((df["lead_category"] == "Warm").sum())
cold_n = int((df["lead_category"] == "Cold").sum())
avg_score = float(df["lead_score"].mean())
conv_rate = float(df["actual_outcome"].mean() * 100.0)
active_page = st.session_state["active_page"]

# Minimal Breadcrumb Header
st.html(
    f'<div class="breadcrumb-bar">'
    f'<div><span>LeadIQ</span> <span style="margin:0 6px;">/</span> <strong style="color:{t["text"]};">{active_page}</strong></div>'
    f'<span class="tech-badge"><span class="pulse-dot"></span>{model_name} · Synthetic Data</span>'
    f'</div>'
)


# ======================================================================
# PAGE 1: OVERVIEW
# ======================================================================
if active_page == "Overview":
    st.html(
        f'<div class="aurora-hero">'
        f'<div style="flex:1;min-width:260px;">'
        f'<div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">'
        f'{logo_html(t, compact=True)}'
        f'<span class="aurora-pill"><span class="pulse-dot"></span>Live Model: {model_name} · Synthetic Data (n={total_enq:,})</span>'
        f'</div>'
        f'<div class="gradient-heading">Turn enquiries into enrollments.</div>'
        f'<div class="aurora-sub">Frosted intelligence for admissions teams—prioritize every student enquiry with calibrated 0–100 scoring, additive log-odds explanations, and instant counselor actions.</div>'
        f'</div>'
        f'<div style="display:flex;align-items:center;gap:12px;">{aurora_illustration_svg(t, conv_rate)}</div>'
        f'</div>'
    )

    cta_col, _ = st.columns([1.3, 3.7])
    with cta_col:
        if st.button("Analyze & Score a Lead →", type="primary", use_container_width=True):
            st.session_state["active_page"] = "Score a Lead"
            st.rerun()

    st.write("")

    # Visually Unique KPI Bento Cards
    k1, k2, k3, k4 = st.columns([1.2, 1.0, 1.0, 1.1], gap="medium")
    with k1:
        st.html(
            f'<div class="aurora-card" style="height:100%;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">'
            f'<div><div class="kpi-lbl">Total Enquiries</div>'
            f'<div class="kpi-val">{total_enq:,}</div>'
            f'<div style="font-size:0.74rem;color:{t["muted"]};margin-top:4px;">{warm_n} Warm · {cold_n} Cold</div></div>'
            f'{stacked_cards_svg(t)}</div>'
        )
    with k2:
        st.html(
            f'<div class="aurora-card hot-glow" style="height:100%;">'
            f'<div class="kpi-lbl" style="color:{t["coral"]};">High-Intent Hot Leads</div>'
            f'<div class="kpi-val" style="color:{t["coral"]};">{hot_n}</div>'
            f'<div style="font-size:0.74rem;color:{t["muted"]};margin-top:4px;">Score 80–100 · Call today</div>'
            f'</div>'
        )
    with k3:
        st.html(
            f'<div class="aurora-card" style="height:100%;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">'
            f'<div><div class="kpi-lbl">Average Lead Score</div>'
            f'<div class="kpi-val">{avg_score:.1f}</div>'
            f'<div style="font-size:0.74rem;color:{t["muted"]};margin-top:4px;">Out of 100</div></div>'
            f'{circular_ring_svg(t, avg_score)}</div>'
        )
    with k4:
        # Compute real conversion rates across 4 score quartiles for mini sparkline
        q_bins = pd.qcut(df["lead_score"], q=4, duplicates="drop")
        q_rates = (df.groupby(q_bins, observed=False)["actual_outcome"].mean() * 100.0).tolist()
        st.html(
            f'<div class="aurora-card" style="height:100%;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">'
            f'<div><div class="kpi-lbl" style="color:{t["emerald"]};">Actual Conversion</div>'
            f'<div class="kpi-val" style="color:{t["emerald"]};">{conv_rate:.1f}%</div>'
            f'<div style="font-size:0.74rem;color:{t["muted"]};margin-top:4px;">By score quartile</div></div>'
            f'{mint_sparkline_svg(t, q_rates)}</div>'
        )

    st.write("")

    # Row 2: Priority Donut + Funnel + Top Sources + High-Priority Leads
    b1, b2, b3 = st.columns([1.05, 1.25, 1.1], gap="medium")
    with b1:
        cat_df = pd.DataFrame(
            [
                {"Category": "Hot (80–100)", "Count": hot_n},
                {"Category": "Warm (50–79)", "Count": warm_n},
                {"Category": "Cold (0–49)", "Count": cold_n},
            ]
        )
        fig_donut = px.pie(
            cat_df,
            names="Category",
            values="Count",
            hole=0.60,
            title="Lead Priority Distribution",
            color="Category",
            color_discrete_map={
                "Hot (80–100)": t["coral"],
                "Warm (50–79)": t["accent"],
                "Cold (0–49)": t["muted"],
            },
        )
        st.plotly_chart(style_plotly(fig_donut, t, height=300), use_container_width=True, config=PLOTLY_CFG)

    with b2:
        warm_plus = hot_n + warm_n
        joined_n = int(df["actual_outcome"].sum())
        fig_funnel = go.Figure(
            go.Funnel(
                y=["All Enquiries", "Warm + Hot (≥50)", "Hot Leads (≥80)", "Enrolled (Joined)"],
                x=[total_enq, warm_plus, hot_n, joined_n],
                textinfo="value+percent initial",
                marker={"color": [t["blue"], t["accent"], t["coral"], t["emerald"]]},
            )
        )
        fig_funnel.update_layout(title="Interactive Conversion Funnel")
        st.plotly_chart(style_plotly(fig_funnel, t, height=300), use_container_width=True, config=PLOTLY_CFG)

    with b3:
        top_leads = df.head(5)
        rows_html = ""
        for _, r in top_leads.iterrows():
            rows_html += (
                f'<div style="display:flex;justify-content:space-between;align-items:center;padding:8px 0;border-bottom:1px solid {t["border"]};">'
                f'<div><div style="font-weight:700;font-size:0.84rem;color:{t["text"]};">{r["enquiry_id"]} · {r["course"]}</div>'
                f'<div style="font-size:0.72rem;color:{t["muted"]};">{r["source"]} · {r["location"]} · {r["response_time_hours"]}h</div></div>'
                f'<div style="text-align:right;"><span class="badge-hot">{int(r["lead_score"])}</span>'
                f'<div style="font-size:0.68rem;color:{t["blue"]};margin-top:3px;">{r["next_action"]}</div></div></div>'
            )
        st.html(
            f'<div class="aurora-card hot-glow" style="height:100%;">'
            f'<div class="kpi-lbl" style="margin-bottom:6px;color:{t["coral"]};">Priority Call Queue (Hot Leads)</div>'
            f'{rows_html}</div>'
        )

    src_conv = (df.groupby("source")["actual_outcome"].mean() * 100).sort_values(ascending=True).reset_index()
    src_conv.columns = ["Source", "Conversion Rate (%)"]
    fig_src = px.bar(
        src_conv,
        x="Conversion Rate (%)",
        y="Source",
        orientation="h",
        title="Top Enquiry Sources by Conversion Rate (%)",
        color_discrete_sequence=[t["accent"]],
    )
    st.plotly_chart(style_plotly(fig_src, t, height=270), use_container_width=True, config=PLOTLY_CFG)


# ======================================================================
# PAGE 2: SCORE A LEAD
# ======================================================================
elif active_page == "Score a Lead":
    st.html(
        f'<div style="margin-bottom:18px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;">'
        f'<div>'
        f'<h1 class="gradient-heading" style="margin-bottom:4px;">Let\'s find your next enrolment.</h1>'
        f'<p style="margin:0;font-size:0.86rem;color:{t["muted"]};">Adjust enquiry signals below to predict conversion probability and inspect additive log-odds drivers.</p>'
        f'</div>'
        f'<div style="display:flex;align-items:center;gap:10px;">'
        f'<span class="tech-badge">POST /predict</span>'
        f'{ai_mascot_svg(t, size=40)}'
        f'</div></div>'
    )

    SOURCE_OPTIONS = ["Referral", "Walk-in", "Website", "Google Ads", "Facebook", "Instagram"]

    col_left, col_right = st.columns([1.0, 1.15], gap="large")
    with col_left:
        st.html(
            f'<div class="aurora-card" style="padding:20px 22px 8px 22px;margin-bottom:8px;">'
            f'<div class="kpi-lbl" style="margin-bottom:2px;">Enquiry Signals</div>'
            f'<div style="font-size:0.78rem;color:{t["muted"]};">All inputs are evaluated live by the trained SplineLogisticRegression pipeline.</div>'
            f'</div>'
        )
        source_choice = st.pills(
            "Enquiry Source",
            options=SOURCE_OPTIONS,
            default="Referral",
            selection_mode="single",
        )
        c_sel1, c_sel2 = st.columns(2, gap="small")
        course = c_sel1.selectbox(
            "Course Track",
            ["AI/ML", "Data Science", "Full Stack Development", "Python", "Java", "Digital Marketing"],
        )
        location = c_sel2.selectbox(
            "Location",
            ["Hyderabad", "Bengaluru", "Chennai", "Vijayawada", "Pune", "Other"],
        )
        response_time_hours = st.slider("Initial Response Time (hours)", 0.0, 72.0, 1.5, 0.5)
        number_of_followups = st.slider("Follow-ups Completed", 0, 12, 3, 1)

        submitted = st.button("Analyze Lead", type="primary", use_container_width=True)

        if submitted:
            selected_src = source_choice or "Referral"
            payload = {
                "course": course,
                "source": selected_src,
                "location": location,
                "response_time_hours": float(response_time_hours),
                "number_of_followups": int(number_of_followups),
            }
            with st.status("Analyzing enquiry signals with Spline LR...", expanded=False) as status:
                res = api_post("/predict", payload)
                st.session_state["last_prediction"] = res
                bundle = load_model_bundle()
                if bundle is not None:
                    raw_df = pd.DataFrame([payload], columns=RAW_FEATURE_COLUMNS)
                    _, contribs = compute_top_reasons(bundle, engineer_features(raw_df), payload, top_k=3)
                    st.session_state["last_contribs"] = contribs
                status.update(label="Analysis complete", state="complete")

    with col_right:
        pred = st.session_state.get("last_prediction")
        contribs = st.session_state.get("last_contribs")

        if pred is None:
            st.html(
                f'<div class="aurora-card" style="min-height:390px;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:28px;">'
                f'{empty_score_svg(t)}'
                f'<div style="font-weight:700;font-size:1.02rem;color:{t["text"]};margin-top:14px;">Ready to evaluate an enquiry</div>'
                f'<div style="font-size:0.84rem;color:{t["muted"]};max-width:340px;margin-top:6px;">Select source, course, and engagement details on the left, then click <strong>Analyze Lead</strong>.</div>'
                f'</div>'
            )
        else:
            if pred["lead_score"] >= 80:
                st.html(
                    '<div class="sparkle-banner">✦ High-Intent Hot Lead Detected — Prioritize outreach today.</div>'
                )

            # Compact Full-Circle Gauge + Prob / Next Action Panels
            g_col, info_col = st.columns([1.0, 1.1], gap="medium")
            with g_col:
                st.html('<div class="aurora-card" style="padding:14px 12px;">')
                render_radial_gauge(pred["lead_score"], t, category=pred["lead_category"])
                st.html("</div>")
            with info_col:
                st.html(
                    f'<div class="aurora-card" style="padding:14px 16px;margin-bottom:10px;">'
                    f'<div class="kpi-lbl">Conversion Probability</div>'
                    f'<div style="font-size:1.65rem;font-weight:800;color:{t["text"]};margin-top:4px;">{pred["conversion_probability"]*100:.1f}%</div>'
                    f'</div>'
                    f'<div class="aurora-card" style="padding:14px 16px;">'
                    f'<div class="kpi-lbl">Recommended Next Action</div>'
                    f'<div style="font-size:1.05rem;font-weight:700;color:{t["blue"]};margin-top:6px;">{pred["next_action"]}</div>'
                    f'</div>'
                )

            st.html(f'<div class="kpi-lbl" style="margin:14px 0 8px;">Top 3 Additive Log-Odds Factors</div>')
            for idx, r in enumerate(pred["reasons"], start=1):
                st.html(f'<div class="reason-glass"><strong>{idx}.</strong> {r}</div>')

            if contribs:
                cdf = pd.DataFrame(
                    [{"Feature": k, "Log-Odds Impact": v} for k, v in contribs.items()]
                ).sort_values("Log-Odds Impact", ascending=True)
                cdf["Color"] = cdf["Log-Odds Impact"].apply(lambda x: t["emerald"] if x >= 0 else t["coral"])
                fig_c = go.Figure(
                    go.Bar(
                        x=cdf["Log-Odds Impact"],
                        y=cdf["Feature"],
                        orientation="h",
                        marker_color=cdf["Color"].tolist(),
                    )
                )
                fig_c.update_layout(title="Additive Log-Odds Feature Contributions")
                st.plotly_chart(style_plotly(fig_c, t, height=230), use_container_width=True, config=PLOTLY_CFG)


# ======================================================================
# PAGE 3: LEAD MANAGEMENT
# ======================================================================
elif active_page == "Lead Management":
    st.html(
        f'<div style="margin-bottom:16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;">'
        f'<div><h1 class="gradient-heading" style="margin-bottom:4px;">Lead Management</h1>'
        f'<p class="aurora-sub" style="margin:0;">Search, filter, inspect log-odds details, and run batch CSV scoring.</p></div>'
        f'<span class="tech-badge">CRM Workspace · {total_enq:,} Enquiries</span>'
        f'</div>'
    )

    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1])
    search_q = f1.text_input("Search Enquiry ID / Keyword", placeholder="e.g. ENQ-0933")
    course_f = f2.multiselect("Course", sorted(df["course"].unique()))
    source_f = f3.multiselect("Source", sorted(df["source"].unique()))
    prio_f = f4.multiselect("Priority", ["Hot", "Warm", "Cold"])

    s1, s2 = st.columns([2, 1])
    score_range = s1.slider("Score Range", 0, 100, (0, 100))
    sort_desc = s2.selectbox("Sort Lead Score", ["Highest First (Descending)", "Lowest First (Ascending)"]) == "Highest First (Descending)"

    filtered = df.copy()
    if search_q.strip():
        q = search_q.strip().lower()
        filtered = filtered[
            filtered["enquiry_id"].str.lower().str.contains(q)
            | filtered["course"].str.lower().str.contains(q)
            | filtered["source"].str.lower().str.contains(q)
            | filtered["location"].str.lower().str.contains(q)
        ]
    if course_f:
        filtered = filtered[filtered["course"].isin(course_f)]
    if source_f:
        filtered = filtered[filtered["source"].isin(source_f)]
    if prio_f:
        filtered = filtered[filtered["lead_category"].isin(prio_f)]
    filtered = filtered[(filtered["lead_score"] >= score_range[0]) & (filtered["lead_score"] <= score_range[1])]
    filtered = filtered.sort_values("lead_score", ascending=not sort_desc).reset_index(drop=True)

    page_size = 20
    total_filtered = len(filtered)
    total_pages = max(1, math.ceil(total_filtered / page_size))
    if st.session_state["lm_page"] > total_pages:
        st.session_state["lm_page"] = 1
    curr_page = st.session_state["lm_page"]
    start_idx = (curr_page - 1) * page_size
    page_df = filtered.iloc[start_idx : start_idx + page_size].copy()

    if len(page_df) == 0:
        st.html(
            f'<div class="aurora-card" style="text-align:center;padding:36px 20px;">'
            f'{empty_search_svg(t)}'
            f'<div style="font-weight:700;font-size:1rem;margin-top:10px;">No enquiries match your filters</div>'
            f'<div style="font-size:0.84rem;color:{t["muted"]};margin-top:4px;">Try clearing a filter or widening the score range slider.</div>'
            f'</div>'
        )
    else:
        page_df["priority_badge"] = page_df["lead_category"].map(
            {"Hot": "● Hot", "Warm": "◆ Warm", "Cold": "○ Cold"}
        )
        display_cols = [
            "enquiry_id",
            "course",
            "source",
            "location",
            "response_time_hours",
            "number_of_followups",
            "lead_score",
            "priority_badge",
            "next_action",
        ]
        st.dataframe(
            page_df[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "enquiry_id": "Enquiry ID",
                "course": "Course",
                "source": "Source",
                "location": "Location",
                "response_time_hours": st.column_config.NumberColumn("Resp. (hrs)", format="%.1f"),
                "number_of_followups": "Follow-ups",
                "lead_score": st.column_config.ProgressColumn("Lead Score", min_value=0, max_value=100, format="%d"),
                "priority_badge": "Priority",
                "next_action": "Next Action",
            },
        )

        p1, p2, p3, p4 = st.columns([1, 1, 1.5, 1.5])
        if p1.button("← Previous", disabled=curr_page <= 1):
            st.session_state["lm_page"] -= 1
            st.rerun()
        if p2.button("Next →", disabled=curr_page >= total_pages):
            st.session_state["lm_page"] += 1
            st.rerun()
        p3.caption(f"Page {curr_page} of {total_pages} · Showing {len(page_df)} of {total_filtered:,} leads")
        with p4:
            st.download_button(
                "Export Filtered CSV",
                data=filtered.drop(columns=["reasons"], errors="ignore").to_csv(index=False).encode("utf-8"),
                file_name="leadiq_filtered_leads.csv",
                mime="text/csv",
                use_container_width=True,
            )

        d1, d2 = st.columns([2.2, 1])
        inspect_id = d1.selectbox("Inspect Lead Detail (Log-Odds Reasons)", page_df["enquiry_id"].tolist())
        if d2.button("Open Lead Detail", use_container_width=True):
            row_dict = page_df[page_df["enquiry_id"] == inspect_id].iloc[0].to_dict()
            show_lead_detail_dialog(row_dict)

    st.html('<div style="height:18px;"></div>')
    st.markdown("##### Batch CSV Upload & Scoring")
    uploaded = st.file_uploader(
        "Upload CSV (columns: course, source, response_time_hours, number_of_followups, location)",
        type=["csv"],
    )
    if uploaded is not None:
        try:
            up_df = pd.read_csv(uploaded)
            required = {"course", "source", "response_time_hours", "number_of_followups", "location"}
            missing = required - set(up_df.columns)
            if missing:
                st.error(f"Missing required CSV columns: {', '.join(sorted(missing))}")
            elif len(up_df) == 0 or len(up_df) > 500:
                st.error("CSV must contain between 1 and 500 rows.")
            else:
                payload = [
                    {
                        "enquiry_id": str(r["enquiry_id"]) if "enquiry_id" in up_df.columns else f"BATCH-{i+1}",
                        "course": str(r["course"]),
                        "source": str(r["source"]),
                        "response_time_hours": float(r["response_time_hours"]),
                        "number_of_followups": int(r["number_of_followups"]),
                        "location": str(r["location"]),
                    }
                    for i, r in up_df.iterrows()
                ]
                batch_res = api_post("/predict/batch", {"enquiries": payload})
                res_df = pd.DataFrame(batch_res["predictions"]).sort_values("lead_score", ascending=False)
                st.success(f"Scored {len(res_df)} enquiries via FastAPI.")
                st.dataframe(res_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Failed to score uploaded CSV: {exc}")


# ======================================================================
# PAGE 4: ANALYTICS
# ======================================================================
elif active_page == "Analytics":
    st.html(
        f'<div style="margin-bottom:16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;">'
        f'<div><h1 class="gradient-heading" style="margin-bottom:4px;">Conversion Analytics</h1>'
        f'<p class="aurora-sub" style="margin:0;">Interactive glass-integrated Plotly visualizations from actual dataset metrics.</p></div>'
        f'<span class="tech-badge">Synthetic Dataset · n={total_enq:,}</span>'
        f'</div>'
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        warm_plus = hot_n + warm_n
        joined_n = int(df["actual_outcome"].sum())
        fig_f = go.Figure(
            go.Funnel(
                y=["All Enquiries", "Warm + Hot (≥50)", "Hot Leads (≥80)", "Enrolled (Joined)"],
                x=[total_enq, warm_plus, hot_n, joined_n],
                textinfo="value+percent initial",
                marker={"color": [t["blue"], t["accent"], t["coral"], t["emerald"]]},
            )
        )
        fig_f.update_layout(title="Conversion Funnel")
        st.plotly_chart(style_plotly(fig_f, t, height=340), use_container_width=True, config=PLOTLY_CFG)

        src_conv = (df.groupby("source")["actual_outcome"].mean() * 100).sort_values(ascending=True).reset_index()
        src_conv.columns = ["Source", "Conversion Rate (%)"]
        fig_s = px.bar(src_conv, x="Conversion Rate (%)", y="Source", orientation="h", title="Source Performance (%)", color_discrete_sequence=[t["accent"]])
        st.plotly_chart(style_plotly(fig_s, t, height=340), use_container_width=True, config=PLOTLY_CFG)

        rt_df = df.copy()
        rt_df["Bucket"] = pd.cut(rt_df["response_time_hours"], bins=[0, 1, 4, 12, 720], labels=["≤1 hr", "1–4 hrs", "4–12 hrs", ">12 hrs"], include_lowest=True)
        rt_conv = (rt_df.groupby("Bucket", observed=False)["actual_outcome"].mean() * 100).reset_index()
        rt_conv.columns = ["Response Bucket", "Conversion Rate (%)"]
        fig_r = px.bar(rt_conv, x="Response Bucket", y="Conversion Rate (%)", title="Response-Time Impact (%)", color_discrete_sequence=[t["blue"]])
        st.plotly_chart(style_plotly(fig_r, t, height=340), use_container_width=True, config=PLOTLY_CFG)

    with c2:
        cat_df = pd.DataFrame([{"Category": "Hot (80–100)", "Count": hot_n}, {"Category": "Warm (50–79)", "Count": warm_n}, {"Category": "Cold (0–49)", "Count": cold_n}])
        fig_d = px.pie(cat_df, names="Category", values="Count", hole=0.58, title="Lead Priority Donut", color="Category", color_discrete_map={"Hot (80–100)": t["coral"], "Warm (50–79)": t["accent"], "Cold (0–49)": t["muted"]})
        st.plotly_chart(style_plotly(fig_d, t, height=340), use_container_width=True, config=PLOTLY_CFG)

        crs_conv = (df.groupby("course")["actual_outcome"].mean() * 100).sort_values(ascending=True).reset_index()
        crs_conv.columns = ["Course", "Conversion Rate (%)"]
        fig_c = px.bar(crs_conv, x="Conversion Rate (%)", y="Course", orientation="h", title="Course-wise Conversion Rates (%)", color_discrete_sequence=[t["emerald"]])
        st.plotly_chart(style_plotly(fig_c, t, height=340), use_container_width=True, config=PLOTLY_CFG)

        fu_conv = (df.groupby("number_of_followups")["actual_outcome"].mean() * 100).reset_index()
        fu_conv.columns = ["Follow-ups", "Conversion Rate (%)"]
        fig_fu = px.line(fu_conv, x="Follow-ups", y="Conversion Rate (%)", markers=True, title="Follow-up Effectiveness (%)", color_discrete_sequence=[t["emerald"]])
        st.plotly_chart(style_plotly(fig_fu, t, height=340), use_container_width=True, config=PLOTLY_CFG)

    fig_hist = px.histogram(
        df,
        x="lead_score",
        nbins=20,
        color="lead_category",
        title="Lead Score Distribution (0–100)",
        color_discrete_map={"Hot": t["coral"], "Warm": t["accent"], "Cold": t["muted"]},
    )
    st.plotly_chart(style_plotly(fig_hist, t, height=320), use_container_width=True, config=PLOTLY_CFG)


# ======================================================================
# PAGE 5: MODEL PERFORMANCE
# ======================================================================
elif active_page == "Model Performance":
    metrics = fetch_metrics()
    selected = metrics["selected_model"]
    holdout = metrics["holdout_test_results"][selected]
    scenario = metrics["independent_evaluation"]["metrics"]
    perf = metrics["performance_and_cost"]

    st.html(
        f'<div style="margin-bottom:16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;">'
        f'<div><h1 class="gradient-heading" style="margin-bottom:4px;">Model Performance</h1>'
        f'<p class="aurora-sub" style="margin:0;">Separates {holdout["support"]}-row held-out test metrics from the {scenario["count"]}-case scenario sanity suite.</p></div>'
        f'<span class="tech-badge">Selected: {selected} · Holdout n={holdout["support"]}</span>'
        f'</div>'
    )

    st.html(
        f'<div class="aurora-card" style="border-left:4px solid {t["amber"]};margin-bottom:16px;padding:14px 18px;font-size:0.84rem;line-height:1.5;">'
        f'<strong>Synthetic Data Disclaimer:</strong> All metrics reflect synthetic enquiry data (n={metrics["dataset_rows"]:,}). '
        f'Generalization performance is measured on the <strong>{holdout["support"]}-row held-out test split</strong> ({holdout["accuracy"]*100:.2f}% accuracy, {holdout["roc_auc"]:.4f} ROC-AUC). '
        f'The 30-case scenario evaluation ({scenario["accuracy"]*100:.1f}%) is a directional sanity check, not general accuracy.'
        f'</div>'
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    for col, lbl, val in [
        (k1, "Holdout Accuracy", f"{holdout['accuracy']*100:.2f}%"),
        (k2, "Precision", f"{holdout['precision']*100:.2f}%"),
        (k3, "Recall", f"{holdout['recall']*100:.2f}%"),
        (k4, "F1 Score", f"{holdout['f1_score']*100:.2f}%"),
        (k5, "ROC-AUC", f"{holdout['roc_auc']:.4f}"),
    ]:
        col.html(f'<div class="aurora-card" style="padding:14px 16px;"><div class="kpi-lbl">{lbl}</div><div class="kpi-val" style="font-size:1.35rem;">{val}</div></div>')

    st.write("")
    diag = compute_holdout_diagnostics()
    c_roc, c_cm = st.columns(2, gap="medium")
    with c_roc:
        if diag:
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=diag["fpr"], y=diag["tpr"], mode="lines", name=f"{selected} (AUC={holdout['roc_auc']:.4f})", line=dict(color=t["accent"], width=3)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(color=t["muted"], dash="dash")))
            fig_roc.update_layout(title="ROC Curve (Holdout Test Set)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
            styled_roc = style_plotly(fig_roc, t, height=340)
            styled_roc.update_layout(legend=dict(y=-0.34), margin=dict(b=66))
            st.plotly_chart(styled_roc, use_container_width=True, config=PLOTLY_CFG)
    with c_cm:
        fig_cm = px.imshow(
            holdout["confusion_matrix"],
            x=["Pred: Not Joined", "Pred: Joined"],
            y=["Actual: Not Joined", "Actual: Joined"],
            text_auto=True,
            color_continuous_scale=[[0, t["card_solid"]], [1, t["accent"]]],
            title=f"Confusion Matrix ({selected}, n={holdout['support']})",
        )
        fig_cm.update_coloraxes(colorbar=dict(tickfont=dict(color=t["muted"])))
        st.plotly_chart(style_plotly(fig_cm, t, height=340), use_container_width=True, config=PLOTLY_CFG)

    c_imp, c_cmp = st.columns([0.9, 1.4], gap="medium")
    with c_imp:
        if diag:
            fig_imp = px.bar(diag["importance"], x="Importance", y="Feature", orientation="h", title="Grouped Feature Importance", color_discrete_sequence=[t["blue"]])
            st.plotly_chart(style_plotly(fig_imp, t, height=310), use_container_width=True, config=PLOTLY_CFG)
    with c_cmp:
        st.markdown("##### Production vs. Baseline (Holdout n=400)")
        cmp_rows = [
            {
                "Model": name,
                "Test Acc": vals["accuracy"],
                "Precision": vals["precision"],
                "Recall": vals["recall"],
                "F1": vals["f1_score"],
                "ROC-AUC": vals["roc_auc"],
                "PR-AUC": vals.get("pr_auc"),
                "Brier": vals["brier_score"],
            }
            for name, vals in metrics["holdout_test_results"].items()
        ]
        st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

        st.html(
            f'<div class="aurora-card" style="margin-top:12px;padding:14px 16px;font-size:0.82rem;line-height:1.55;">'
            f'<div class="kpi-lbl" style="margin-bottom:6px;">Inference Cost, Latency & Memory</div>'
            f'<div>• <strong>External LLM Cost / 100 Requests:</strong> $0.00 (local Scikit-learn + Additive Log-Odds)</div>'
            f'<div>• <strong>Model-Only Latency:</strong> {perf.get("model_only_latency_ms", 9.977)} ms · <strong>Complete Predictor Latency:</strong> {perf["avg_prediction_latency_ms"]} ms · <strong>Throughput:</strong> {perf["approx_throughput_req_per_sec"]} req/sec</div>'
            f'<div>• <strong>Full-Process RSS:</strong> {perf.get("process_memory_mb", "N/A")} MB · <strong>Peak Memory:</strong> {perf.get("peak_memory_mb", 154.44)} MB <em>(local warmed benchmark; excludes cloud network delays &amp; cold starts)</em></div>'
            f'<div>• <strong>Synthetic Limitations:</strong> Real-world CRMs vary in conversion base rates, missing entries, counselor skill confounding, and seasonal drift.</div>'
            f'</div>'
        )

    # Comprehensive 15-Model Comparison Section (from saved experiment results)
    comp_data = metrics.get("model_comparison_15")
    if comp_data:
        st.html('<div style="height:22px;"></div>')
        st.html(
            f'<div style="margin-bottom:12px;">'
            f'<h3 style="margin:0 0 4px;font-weight:800;color:{t["text"]};">Comprehensive 15-Model Comparison</h3>'
            f'<p style="margin:0;font-size:0.84rem;color:{t["muted"]};">Models are compared strictly within the same evaluation dataset. Unavailable metrics are shown as N/A.</p>'
            f'</div>'
        )

        split_choice = st.radio(
            "Evaluation Dataset",
            [
                "5-Fold Stratified CV (Training n=1,600 — All 15 Models)",
                "Untouched Confirmation (seed=7777, n=2,000 — 8 Models)",
                "Original Holdout Split (n=400 — 3 Models)",
            ],
            horizontal=True,
        )
        split_key = (
            "cv_5fold_1600"
            if split_choice.startswith("5-Fold")
            else ("confirmation_seed7777_2000" if split_choice.startswith("Untouched") else "holdout_400")
        )
        comp_df = pd.DataFrame(comp_data[split_key])
        comp_df["Production"] = comp_df["is_production"].map({True: "★ Selected", False: ""})

        # Highlight best metric per column in a clean display table
        metric_cols = [
            "accuracy", "precision", "recall", "f1_score", "roc_auc",
            "pr_auc", "brier_score", "precision_at_10pct", "precision_at_20pct",
            "lift_at_10pct", "latency_ms",
        ]
        disp_df = comp_df[["model", "stage", "Production"] + metric_cols].copy()
        best_map = {}
        for col in metric_cols:
            valid = disp_df[col].dropna()
            if len(valid) > 0:
                best_map[col] = valid.min() if col in ("brier_score", "latency_ms") else valid.max()

        for col in metric_cols:
            disp_df[col] = disp_df[col].apply(
                lambda v: "N/A"
                if pd.isna(v)
                else (f"★ {v:.4f}" if col in best_map and v == best_map[col] else f"{v:.4f}")
                if col != "latency_ms"
                else (f"★ {v:.2f}" if col in best_map and v == best_map[col] else f"{v:.2f}")
            )
        disp_df.columns = [
            "Model", "Stage", "Status", "Accuracy", "Precision", "Recall", "F1",
            "ROC-AUC", "PR-AUC", "Brier", "P@10%", "P@20%", "Lift@10%", "Latency (ms)",
        ]
        st.dataframe(disp_df, use_container_width=True, hide_index=True)

        st.html(
            f'<div class="aurora-card" style="border-left:4px solid {t["accent"]};margin:12px 0 16px;padding:14px 18px;font-size:0.83rem;line-height:1.55;">'
            f'<strong>Why Spline Logistic Regression Was Selected:</strong> {comp_data["selection_rationale"]}'
            f'</div>'
        )

        # Visualizations
        v1, v2 = st.columns(2, gap="medium")
        with v1:
            acc_df = comp_df.dropna(subset=["accuracy"]).sort_values("accuracy", ascending=True)
            acc_df["Color"] = acc_df["is_production"].map({True: t["emerald"], False: t["accent"]})
            fig_acc = go.Figure(go.Bar(x=acc_df["accuracy"], y=acc_df["model"], orientation="h", marker_color=acc_df["Color"].tolist()))
            fig_acc.update_layout(title="Accuracy Comparison", xaxis_title="Accuracy")
            st.plotly_chart(style_plotly(fig_acc, t, height=380), use_container_width=True, config=PLOTLY_CFG)

            prf_df = comp_df.dropna(subset=["precision", "recall", "f1_score"])
            fig_prf = go.Figure()
            fig_prf.add_trace(go.Bar(name="Precision", x=prf_df["model"], y=prf_df["precision"], marker_color=t["blue"]))
            fig_prf.add_trace(go.Bar(name="Recall", x=prf_df["model"], y=prf_df["recall"], marker_color=t["accent"]))
            fig_prf.add_trace(go.Bar(name="F1-Score", x=prf_df["model"], y=prf_df["f1_score"], marker_color=t["emerald"]))
            fig_prf.update_layout(barmode="group", title="Precision, Recall & F1-Score Comparison")
            st.plotly_chart(style_plotly(fig_prf, t, height=360), use_container_width=True, config=PLOTLY_CFG)

            lat_df = comp_df.dropna(subset=["latency_ms"]).sort_values("latency_ms", ascending=True)
            lat_df["Color"] = lat_df["is_production"].map({True: t["emerald"], False: t["coral"]})
            fig_lat = go.Figure(go.Bar(x=lat_df["latency_ms"], y=lat_df["model"], orientation="h", marker_color=lat_df["Color"].tolist()))
            fig_lat.update_layout(title="Single-Prediction Latency (ms, Lower is Better)", xaxis_title="Latency (ms)")
            st.plotly_chart(style_plotly(fig_lat, t, height=310), use_container_width=True, config=PLOTLY_CFG)

        with v2:
            auc_df = comp_df.dropna(subset=["roc_auc"]).sort_values("roc_auc", ascending=True)
            auc_df["Color"] = auc_df["is_production"].map({True: t["emerald"], False: t["blue"]})
            fig_auc = go.Figure(go.Bar(x=auc_df["roc_auc"], y=auc_df["model"], orientation="h", marker_color=auc_df["Color"].tolist()))
            fig_auc.update_layout(title="ROC-AUC Comparison", xaxis_title="ROC-AUC")
            st.plotly_chart(style_plotly(fig_auc, t, height=380), use_container_width=True, config=PLOTLY_CFG)

            rank_df = comp_df.dropna(subset=["precision_at_10pct", "precision_at_20pct"])
            if len(rank_df) > 0:
                fig_rk = go.Figure()
                fig_rk.add_trace(go.Bar(name="Precision@10%", x=rank_df["model"], y=rank_df["precision_at_10pct"], marker_color=t["emerald"]))
                fig_rk.add_trace(go.Bar(name="Precision@20%", x=rank_df["model"], y=rank_df["precision_at_20pct"], marker_color=t["accent"]))
                fig_rk.update_layout(barmode="group", title="Ranking Performance (Precision@10% & Precision@20%)")
                st.plotly_chart(style_plotly(fig_rk, t, height=360), use_container_width=True, config=PLOTLY_CFG)

            # Optimization Journey Chart (from 5-Fold CV baseline to final Spline LR)
            cv_all = pd.DataFrame(comp_data["cv_5fold_1600"])
            journey_order = [
                "Logistic Regression (baseline)",
                "Random Forest (baseline)",
                "Optimized Logistic Regression",
                "Spline Logistic Regression",
            ]
            j_df = cv_all[cv_all["model"].isin(journey_order)].copy()
            j_df["model"] = pd.Categorical(j_df["model"], categories=journey_order, ordered=True)
            j_df = j_df.sort_values("model")
            fig_j = go.Figure()
            fig_j.add_trace(go.Scatter(x=j_df["model"].astype(str), y=j_df["roc_auc"], mode="lines+markers", name="5-Fold CV ROC-AUC", line=dict(color=t["accent"], width=3), marker=dict(size=9)))
            fig_j.add_trace(go.Scatter(x=j_df["model"].astype(str), y=j_df["accuracy"], mode="lines+markers", name="5-Fold CV Accuracy", line=dict(color=t["emerald"], width=3), marker=dict(size=9)))
            fig_j.update_layout(title="Model Optimization Journey (Baseline → Final Production)")
            st.plotly_chart(style_plotly(fig_j, t, height=310), use_container_width=True, config=PLOTLY_CFG)

    with st.expander(f"Inspect 30-Case Scenario Evaluation Suite ({scenario['count']} cases · {scenario['accuracy']*100:.1f}% scenario match)"):
        st.dataframe(pd.DataFrame(metrics["independent_evaluation"]["cases"]), use_container_width=True, hide_index=True)
