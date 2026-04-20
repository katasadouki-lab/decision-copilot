"""
Decision Intelligence Copilot — Streamlit UI (Home / Dashboard).

Design decisions:
- Multi-page: this file is the main dashboard, pages/ holds the project guide.
- st.cache_data / st.cache_resource to avoid re-loading data on every interaction.
- Three-column layout: left sidebar for input, main area for results.
- Plotly for interactive charts — Streamlit renders them natively.
- All sections collapsible to allow focused reading.
- Color coding: red = problem, amber = warning, green = ok.
- "Plain language" executive report translates technical output for non-technical readers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add project root to path so we can import src modules
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import load_tables
from src.kpi_engine import build_kpi_table, kpi_snapshot
from src.anomaly_detection import AnomalyDetector, KPIDecomposer
from src.decision_engine import DecisionEngine


# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Decision Intelligence Copilot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #7c3aed;
    }
    .critical-badge {
        background: #dc2626;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: bold;
    }
    .warning-badge {
        background: #d97706;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: bold;
    }
    .evidence-box {
        background: #0f172a;
        border: 1px solid #334155;
        border-radius: 6px;
        padding: 12px;
        font-family: monospace;
        font-size: 13px;
    }
    .action-card {
        background: #0f2d1c;
        border-left: 4px solid #16a34a;
        border-radius: 6px;
        padding: 14px;
        margin-bottom: 10px;
    }
    .report-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 20px;
    }
    .report-section {
        border-left: 3px solid #7c3aed;
        padding-left: 16px;
        margin: 14px 0;
    }
    .report-alert {
        background: #7f1d1d55;
        border: 1px solid #dc2626;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
        color: #fecaca;
    }
    .report-ok {
        background: #14532d55;
        border: 1px solid #16a34a;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
        color: #bbf7d0;
    }
    .report-action {
        background: #1e3a5f55;
        border: 1px solid #3b82f6;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
        color: #bfdbfe;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Cached loaders ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading datasets…")
def get_tables():
    return load_tables()


@st.cache_data(show_spinner="Computing KPIs…")
def get_kpis(_tables):
    return build_kpi_table(_tables)


@st.cache_resource(show_spinner="Initializing Decision Engine…")
def get_engine(use_rag: bool, use_llm: bool):
    return DecisionEngine(use_rag=use_rag, use_llm=use_llm)


# ── Plain-language report builder ─────────────────────────────────────────────

def _severity_word(severity: str) -> str:
    return {"critical": "critical", "warning": "moderate"}.get(severity, "minor")


def build_executive_report(report: Any, snapshot: Dict) -> str:
    """Convert the technical decision report into a plain-language narrative."""
    lines: List[str] = []

    # ── Status headline ───────────────────────────────────────────────────────
    n_anomalies = len(report.anomalies_summary or [])
    if n_anomalies == 0:
        lines.append("### ✅ Business Health: Normal\n")
        lines.append(
            "All key performance indicators are within their expected ranges. "
            "No urgent action is required at this time."
        )
        return "\n".join(lines)

    critical_count = sum(1 for a in report.anomalies_summary if a.get("severity") == "critical")
    lines.append(f"### 🚨 Business Health: {'Critical' if critical_count else 'Needs Attention'}\n")

    # ── What happened ────────────────────────────────────────────────────────
    lines.append("**What happened?**\n")

    kpi_names = {
        "revenue": "daily revenue",
        "conversion_rate": "conversion rate (the % of visitors who buy)",
        "CAC": "customer acquisition cost",
        "churn_rate": "customer churn (how many customers stopped)",
        "LTV": "customer lifetime value",
        "AOV": "average order value",
        "avg_page_load_ms": "website page load speed",
    }

    affected_kpis = list({a["kpi"] for a in report.anomalies_summary})[:3]
    readable_kpis = [kpi_names.get(k, k) for k in affected_kpis]

    if len(readable_kpis) == 1:
        lines.append(f"We detected a significant problem with your **{readable_kpis[0]}**.")
    else:
        bullet_kpis = "\n".join(f"- {k}" for k in readable_kpis)
        lines.append(
            f"We detected problems across several business metrics:\n{bullet_kpis}"
        )

    # ── Impact on numbers ─────────────────────────────────────────────────────
    lines.append("\n**Impact on your numbers:**\n")

    impact_lines = []
    for key, label in [
        ("revenue", "Revenue"),
        ("conversion_rate", "Conversion rate"),
        ("CAC", "Customer acquisition cost"),
    ]:
        if key in snapshot:
            d = snapshot[key]["delta_pct"]
            direction = "down" if d < 0 else "up"
            emoji = "🔴" if (d < -10 and key != "CAC") or (d > 10 and key == "CAC") else ("🟡" if abs(d) > 5 else "🟢")
            impact_lines.append(f"{emoji} **{label}** is {direction} **{abs(d):.0f}%** compared to the baseline period.")

    lines.extend(impact_lines)

    # ── Root cause ─────────────────────────────────────────────────────────────
    if report.root_cause and report.root_cause != "No anomalies detected.":
        lines.append("\n**Root cause (what's driving this):**\n")
        # Map technical root cause descriptions to plain language
        rc = report.root_cause.lower()
        if "page load" in rc:
            lines.append(
                "The most likely cause is a **technical slowdown in website performance**. "
                "When pages take too long to load, visitors leave before completing a purchase. "
                "This creates a chain reaction: fewer purchases → lower revenue → wasted ad spend."
            )
        elif "cac" in rc or "marketing" in rc:
            lines.append(
                "The most likely cause is **inefficient marketing spend**. "
                "You are spending more money to acquire each new customer, "
                "which reduces overall profitability."
            )
        elif "churn" in rc:
            lines.append(
                "The most likely cause is an **increase in customer churn**. "
                "More customers than usual are not returning, which reduces "
                "the long-term value of your customer base."
            )
        else:
            lines.append(report.root_cause)

        confidence = report.confidence_score
        confidence_word = (
            "very high" if confidence > 0.85
            else "high" if confidence > 0.65
            else "moderate" if confidence > 0.40
            else "low"
        )
        lines.append(
            f"\n> The system's confidence in this diagnosis is **{confidence_word}** "
            f"({confidence:.0%}). This is based on statistical evidence from your data, "
            f"not assumptions."
        )

    # ── KPI decomposition plain language ──────────────────────────────────────
    if report.raw_decomposition and "factor_attribution" in report.raw_decomposition:
        fa = report.raw_decomposition["factor_attribution"]
        kpi_cmp = report.raw_decomposition.get("kpi_comparison", {})
        cr_delta = kpi_cmp.get("conversion_rate", {}).get("delta_pct", 0)
        aov_delta = kpi_cmp.get("AOV", {}).get("delta_pct", 0)
        sess_delta = kpi_cmp.get("sessions_per_day", {}).get("delta_pct", 0)

        lines.append("\n**Breaking down the revenue drop:**\n")
        lines.append(
            "Revenue depends on three things: how many people visit your site, "
            "how many of them buy, and how much they spend per order. "
            "Here is how each factor changed:"
        )

        def factor_line(name: str, delta: float, unit: str = "%") -> str:
            if abs(delta) < 1:
                return f"- **{name}**: essentially unchanged ({delta:+.1f}{unit})"
            direction = "fell" if delta < 0 else "rose"
            emoji = "🔴" if delta < -5 else "🟢" if delta > 5 else "🟡"
            return f"{emoji} **{name}** {direction} by {abs(delta):.1f}{unit}"

        lines.append(factor_line("Conversion rate", cr_delta))
        lines.append(factor_line("Average order value", aov_delta))
        lines.append(factor_line("Daily site sessions", sess_delta))

        li = report.raw_decomposition.get("leading_indicator", {})
        if li:
            bl = li.get("avg_page_load_ms_baseline", 0)
            inc = li.get("avg_page_load_ms_incident", 0)
            lines.append(
                f"\n⚡ **Page load time** went from **{bl:.0f}ms** (normal) to **{inc:.0f}ms** — "
                f"that is **{inc/bl:.1f}×** slower than usual. "
                f"Studies show that every extra second of load time reduces conversions by ~7%."
            )

    # ── What to do ────────────────────────────────────────────────────────────
    if report.actions:
        lines.append("\n**What should you do? (Ranked by priority)**\n")
        urgency = {0: "🔴 Urgent", 1: "🟠 This week", 2: "🟡 Soon", 3: "🟢 Planned"}
        for i, action in enumerate(report.actions[:4]):
            tag = urgency.get(i, "🔵 Later")
            lines.append(
                f"**{tag} — {action.get('action', '')}**\n"
                f"{action.get('rationale', '')}\n"
            )

    # ── Bottom line ───────────────────────────────────────────────────────────
    lines.append("\n---\n")
    lines.append(
        "_This report was generated automatically by the Decision Intelligence Copilot. "
        "All findings are grounded in your actual data — no guesswork._"
    )

    return "\n".join(lines)


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("🧠 Decision Copilot")
    st.caption("Production-grade decision intelligence system")

    st.divider()

    st.subheader("🔧 Configuration")
    use_rag = st.toggle("Enable RAG (business context)", value=True)
    use_llm = st.toggle("Enable LLM synthesis (Ollama)", value=True)

    st.divider()

    st.subheader("🔍 Query")
    query = st.text_area(
        "Describe the business problem:",
        value="Why is our revenue dropping and what should we do?",
        height=100,
    )

    run_btn = st.button("▶ Run Analysis", type="primary", use_container_width=True)

    st.divider()
    st.caption("Data: 6-month synthetic enterprise dataset with injected performance incident")
    st.page_link("pages/2_🏗️_Project_Guide.py", label="📖 How this system works →", icon=None)


# ── Main content ───────────────────────────────────────────────────────────────

st.title("Decision Intelligence Copilot")
st.caption("Transforms business KPI data into validated, ranked decisions.")

# Load data
with st.spinner("Loading data…"):
    tables = get_tables()
    kpis = get_kpis(tables)
    snapshot = kpi_snapshot(kpis)

# ── Section 1: KPI Dashboard ──────────────────────────────────────────────────

st.header("📊 KPI Summary")

kpi_display = {
    "revenue": ("Daily Revenue (€)", "€"),
    "conversion_rate": ("Conversion Rate", "%"),
    "CAC": ("Customer Acquisition Cost (€)", "€"),
    "churn_rate": ("Churn Rate", "%"),
    "LTV": ("Customer LTV (€)", "€"),
    "AOV": ("Avg Order Value (€)", "€"),
}

cols = st.columns(3)
for i, (key, (label, unit)) in enumerate(kpi_display.items()):
    if key not in snapshot:
        continue
    s = snapshot[key]
    delta = s["delta_pct"]
    current = s["current"]
    col = cols[i % 3]

    positive_is_good = key not in ("CAC", "churn_rate")
    delta_good = (delta > 0) == positive_is_good

    with col:
        if unit == "%":
            st.metric(
                label=label,
                value=f"{current * 100:.2f}%" if current < 10 else f"{current:.2f}%",
                delta=f"{delta:+.1f}% vs baseline",
                delta_color="normal" if delta_good else "inverse",
            )
        else:
            st.metric(
                label=label,
                value=f"{unit}{current:,.1f}",
                delta=f"{delta:+.1f}% vs baseline",
                delta_color="normal" if delta_good else "inverse",
            )


# ── KPI Time Series Chart ──────────────────────────────────────────────────────

st.subheader("KPI Time Series")
kpi_to_plot = st.selectbox(
    "Select KPI to visualize:",
    options=[k for k in kpi_display.keys() if k in kpis.columns],
    index=0,
)

fig = go.Figure()
series = kpis[kpi_to_plot].dropna()
fig.add_trace(
    go.Scatter(
        x=series.index,
        y=series.values,
        mode="lines",
        name=kpi_to_plot,
        line=dict(color="#7c3aed", width=2),
    )
)

rolling_mean = series.rolling(window=30, min_periods=14).mean()
fig.add_trace(
    go.Scatter(
        x=rolling_mean.index,
        y=rolling_mean.values,
        mode="lines",
        name="30-day rolling avg",
        line=dict(color="#94a3b8", width=1, dash="dot"),
    )
)

fig.update_layout(
    template="plotly_dark",
    height=350,
    margin=dict(l=0, r=0, t=20, b=0),
    legend=dict(orientation="h"),
)
st.plotly_chart(fig, use_container_width=True)


# ── Section 2: Analysis Results ───────────────────────────────────────────────

if run_btn:
    st.divider()

    with st.spinner("Running full decision pipeline…"):
        engine = get_engine(use_rag, use_llm)
        report = engine.run(kpis=kpis, tables=tables, query=query)

    # ── Tab layout: Executive Report | Technical Details ──────────────────────
    tab_exec, tab_tech = st.tabs(["📋 Executive Report", "🔬 Technical Details"])

    # ════════════════════════════════════════════════════════════════════════════
    # TAB 1 — EXECUTIVE REPORT (plain language for non-technical readers)
    # ════════════════════════════════════════════════════════════════════════════
    with tab_exec:
        st.header("📋 What the Data Is Telling You")
        st.caption(
            "Plain-language summary of findings — no technical knowledge required."
        )

        # Confidence badge
        confidence = report.confidence_score
        color = "#16a34a" if confidence > 0.7 else ("#d97706" if confidence > 0.4 else "#dc2626")
        conf_label = "High confidence" if confidence > 0.7 else ("Medium confidence" if confidence > 0.4 else "Low confidence")

        col_badge, col_spacer = st.columns([1, 3])
        with col_badge:
            st.markdown(
                f"""<div style='text-align:center; padding:20px; background:{color}33;
                border:2px solid {color}; border-radius:10px; margin-bottom:16px;'>
                <div style='font-size:36px; font-weight:bold; color:{color}'>{confidence:.0%}</div>
                <div style='font-size:13px; color:#cbd5e1'>{conf_label}</div>
                <div style='font-size:11px; color:#94a3b8; margin-top:4px'>in diagnosis</div>
                </div>""",
                unsafe_allow_html=True,
            )

        # The narrative — render as native Streamlit markdown (not inside HTML div)
        narrative = build_executive_report(report, snapshot)
        with st.container(border=True):
            st.markdown(narrative)

        # Action cards (styled for non-technical)
        if report.actions:
            st.subheader("🎯 Recommended Actions")
            urgency_colors = ["#dc2626", "#d97706", "#ca8a04", "#16a34a"]
            urgency_labels = ["🔴 Do this now", "🟠 This week", "🟡 Soon", "🟢 Plan it"]

            for i, action in enumerate(report.actions[:4]):
                priority = action.get("priority_score", 0)
                confidence_pct = action.get("confidence", 0)
                ac = urgency_colors[min(i, 3)]
                al = urgency_labels[min(i, 3)]

                st.markdown(
                    f"""<div style='background:{ac}2a; border-left:5px solid {ac};
                    border-radius:8px; padding:16px 20px; margin-bottom:12px;'>
                    <div style='font-size:12px; color:{ac}; font-weight:bold; margin-bottom:4px'>{al}</div>
                    <div style='font-size:16px; font-weight:bold; color:#f1f5f9; margin-bottom:6px'>{action.get('action', '')}</div>
                    <div style='color:#cbd5e1; font-size:14px; margin-bottom:8px'>{action.get('rationale', '')}</div>
                    <div style='font-size:12px; color:#94a3b8'>
                      Expected impact: <b style='color:#f1f5f9'>{action.get('impact', '')}</b>
                      &nbsp;&nbsp;·&nbsp;&nbsp;
                      Confidence: <b style='color:#f1f5f9'>{confidence_pct:.0%}</b>
                    </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

        # Glossary
        with st.expander("📚 Glossary — what do these terms mean?"):
            st.markdown("""
| Term | Plain-language meaning |
|---|---|
| **Conversion rate** | The % of website visitors who actually make a purchase |
| **CAC** (Customer Acquisition Cost) | How much you spend on marketing per new customer gained |
| **LTV** (Lifetime Value) | How much revenue one customer brings over their entire relationship with you |
| **AOV** (Average Order Value) | The average amount spent per transaction |
| **Churn rate** | The % of customers who stop buying from you in a given period |
| **Z-score** | A statistical measure of how unusual a value is (above ±2 = noteworthy) |
| **Anomaly** | A data point that is significantly different from what is expected |
| **Root cause** | The single underlying reason behind multiple symptoms |
| **RAG** | A technique that gives the AI access to your company documents before answering |
            """)

    # ════════════════════════════════════════════════════════════════════════════
    # TAB 2 — TECHNICAL DETAILS (for data/engineering teams)
    # ════════════════════════════════════════════════════════════════════════════
    with tab_tech:
        st.header("🔬 Technical Analysis")

        # ── Anomaly Detection ──────────────────────────────────────────────────
        st.subheader("⚠️ Anomalies Detected")

        if not report.anomalies_summary:
            st.success("✅ No significant anomalies detected. KPIs are within normal range.")
        else:
            anomaly_df = pd.DataFrame(report.anomalies_summary)
            critical_count = len(anomaly_df[anomaly_df["severity"] == "critical"])
            warning_count = len(anomaly_df[anomaly_df["severity"] == "warning"])

            col1, col2 = st.columns(2)
            col1.metric("Critical Anomalies", critical_count, delta=None)
            col2.metric("Warnings", warning_count, delta=None)

            display_df = anomaly_df[["kpi", "date", "value", "z_score", "severity", "direction", "deviation_pct"]].head(8)
            st.dataframe(
                display_df.style.apply(
                    lambda row: [
                        "background-color: #7f1d1d" if row["severity"] == "critical" else "background-color: #78350f"
                        for _ in row
                    ],
                    axis=1,
                ),
                use_container_width=True,
            )

        # ── Root Cause ────────────────────────────────────────────────────────
        st.subheader("🎯 Root Cause Analysis")

        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**Problem:** {report.problem}")
            st.markdown(f"**Root Cause:** {report.root_cause}")
        with col2:
            confidence = report.confidence_score
            color = "#16a34a" if confidence > 0.7 else ("#d97706" if confidence > 0.4 else "#dc2626")
            st.markdown(
                f"""<div style='text-align:center; padding:16px; background:{color}33;
                border:2px solid {color}; border-radius:8px;'>
                <div style='font-size:28px; font-weight:bold; color:{color}'>{confidence:.0%}</div>
                <div style='font-size:12px; color:#cbd5e1'>Confidence Score</div>
                </div>""",
                unsafe_allow_html=True,
            )

        # ── KPI Decomposition ─────────────────────────────────────────────────
        if report.raw_decomposition and "factor_attribution" in report.raw_decomposition:
            with st.expander("📐 KPI Decomposition (Revenue = Sessions × CR × AOV)", expanded=True):
                fa = report.raw_decomposition["factor_attribution"]
                kpi_comp = report.raw_decomposition.get("kpi_comparison", {})

                dcol1, dcol2, dcol3 = st.columns(3)

                def delta_card(col, label, delta_pct, attribution):
                    color = "#dc2626" if delta_pct < -5 else ("#16a34a" if delta_pct > 5 else "#94a3b8")
                    col.markdown(
                        f"""<div style='padding:12px; background:#1e293b; border-radius:8px; border-left:3px solid {color}'>
                        <b style='color:#f1f5f9'>{label}</b><br>
                        <span style='font-size:20px; color:{color}'>{delta_pct:+.1f}%</span><br>
                        <span style='font-size:12px; color:#94a3b8'>Attribution: {attribution:.1f}%</span>
                        </div>""",
                        unsafe_allow_html=True,
                    )

                conv_delta = kpi_comp.get("conversion_rate", {}).get("delta_pct", 0)
                aov_delta = kpi_comp.get("AOV", {}).get("delta_pct", 0)
                sess_delta = kpi_comp.get("sessions_per_day", {}).get("delta_pct", 0)

                delta_card(dcol1, "Conversion Rate", conv_delta, abs(fa.get("conversion_rate_change", 0)))
                delta_card(dcol2, "Avg Order Value", aov_delta, abs(fa.get("aov_change", 0)))
                delta_card(dcol3, "Daily Sessions", sess_delta, abs(fa.get("sessions_change", 0)))

                attribution_data = {
                    "Factor": ["Conversion Rate", "AOV", "Sessions"],
                    "Attribution %": [
                        abs(fa.get("conversion_rate_change", 0)),
                        abs(fa.get("aov_change", 0)),
                        abs(fa.get("sessions_change", 0)),
                    ],
                }
                fig_attr = px.bar(
                    attribution_data,
                    x="Factor",
                    y="Attribution %",
                    title="Revenue Drop Attribution",
                    color="Factor",
                    color_discrete_sequence=["#7c3aed", "#2563eb", "#059669"],
                    template="plotly_dark",
                )
                fig_attr.update_layout(height=280, margin=dict(l=0, r=0, t=30, b=0), showlegend=False)
                st.plotly_chart(fig_attr, use_container_width=True)

                li = report.raw_decomposition.get("leading_indicator", {})
                if li:
                    st.info(
                        f"**Leading Indicator:** Avg page load "
                        f"{li.get('avg_page_load_ms_baseline', 0):.0f}ms (baseline) → "
                        f"{li.get('avg_page_load_ms_incident', 0):.0f}ms (incident) "
                        f"({li.get('page_load_delta_pct', 0):+.1f}%)"
                    )

        # ── Evidence ──────────────────────────────────────────────────────────
        with st.expander("🔬 Supporting Evidence", expanded=False):
            if report.evidence:
                for ev in report.evidence:
                    st.json(ev)
            else:
                st.info("No structured evidence available.")

            if report.context_passages:
                st.markdown("**Retrieved Business Context:**")
                for p in report.context_passages:
                    st.markdown(
                        f"""<div class='evidence-box'>
                        <b>[{p['source']}]</b> relevance: {p['score']:.3f}<br>
                        {p['text'][:500]}
                        </div>""",
                        unsafe_allow_html=True,
                    )
                    st.markdown("")

        # ── Recommended Actions ───────────────────────────────────────────────
        st.subheader("🎬 Recommended Actions")

        if report.actions:
            for action in report.actions:
                priority = action.get("priority_score", 0)
                rank = action.get("rank", "")
                impact = action.get("impact", "")
                confidence = action.get("confidence", 0)

                border_color = (
                    "#16a34a" if priority > 1.0
                    else "#d97706" if priority > 0.5
                    else "#94a3b8"
                )

                st.markdown(
                    f"""<div style='background:{border_color}1a; border-left:4px solid {border_color};
                    border-radius:6px; padding:14px; margin-bottom:10px;'>
                    <b style='color:#f1f5f9'>{'#' + str(rank) + ' ' if rank else ''}{action.get('action', '')}</b><br>
                    <span style='color:#cbd5e1; font-size:13px'>{action.get('rationale', '')}</span><br>
                    <span style='font-size:12px; color:#94a3b8'>
                      Impact: <b style='color:#f1f5f9'>{impact}</b> &nbsp;|&nbsp;
                      Confidence: <b style='color:#f1f5f9'>{confidence:.0%}</b> &nbsp;|&nbsp;
                      Priority Score: <b style='color:{border_color}'>{priority:.3f}</b>
                    </span>
                    </div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No actions generated. Check if anomalies were detected.")

        # ── Raw JSON ──────────────────────────────────────────────────────────
        with st.expander("📄 Full Report (JSON)", expanded=False):
            st.json(report.to_dict())

else:
    st.info("👈 Configure your query in the sidebar and click **Run Analysis** to start.")

    st.markdown("### What this system does:")
    cols = st.columns(4)
    cols[0].markdown("**1. Detects**\nAnomalies in KPI time series using rolling z-scores")
    cols[1].markdown("**2. Decomposes**\nRevenue = Sessions × CR × AOV attribution")
    cols[2].markdown("**3. Validates**\nHypotheses against actual data (no hallucination)")
    cols[3].markdown("**4. Recommends**\nRanked actions with confidence scores")

    st.markdown("---")
    st.page_link("pages/2_🏗️_Project_Guide.py", label="📖 Learn how this system was built →")
