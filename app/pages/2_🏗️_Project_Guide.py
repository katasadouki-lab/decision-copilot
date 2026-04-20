"""
Project Guide — Complete explanation of the Decision Intelligence Copilot.

Covers: what it is, why it exists, architecture, data, analytics, AI/LLM stack,
reasoning pipeline, deployment, monitoring, and how to go further.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="Project Guide — Decision Copilot",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .guide-section {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #475569;
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 24px;
        color: #e2e8f0;
    }
    .guide-section b, .guide-section strong { color: #f8fafc; }
    .guide-section table { width: 100%; }
    .guide-section td, .guide-section th { color: #e2e8f0; padding: 6px 10px; }
    .guide-pill {
        display: inline-block;
        background: #7c3aed44;
        color: #c4b5fd;
        border: 1px solid #7c3aed;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: bold;
        margin: 2px;
    }
    .tech-badge {
        display: inline-block;
        background: #1e293b;
        border: 1px solid #64748b;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 12px;
        margin: 3px;
        font-family: monospace;
        color: #e2e8f0;
    }
    .step-card {
        border-left: 3px solid #7c3aed;
        padding: 10px 16px;
        margin: 8px 0;
        background: #1e293b;
        border-radius: 0 8px 8px 0;
        color: #e2e8f0;
    }
    .step-card b, .step-card strong { color: #f8fafc; }
    .principle-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
        color: #e2e8f0;
    }
    .principle-card b, .principle-card strong { color: #f8fafc; }
    h2 { color: #a78bfa; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Navigation ────────────────────────────────────────────────────────────────

st.markdown("← [Back to Dashboard](../streamlit_app)")

st.title("🏗️ Project Guide")
st.caption(
    "Everything you need to understand this system — from the first line of code to production deployment."
)

# ── Table of contents ─────────────────────────────────────────────────────────

with st.expander("📋 Table of Contents", expanded=True):
    st.markdown("""
1. [What is this project?](#what-is-this-project)
2. [Why not just use a dashboard or a chatbot?](#why-not-a-dashboard-or-chatbot)
3. [System Architecture](#system-architecture)
4. [The Data Layer](#the-data-layer)
5. [Analytics Engine (KPIs & Anomaly Detection)](#analytics-engine)
6. [The RAG System (Business Context)](#the-rag-system)
7. [The Decision Engine (Reasoning Pipeline)](#the-decision-engine)
8. [The LLM Layer](#the-llm-layer)
9. [The Full Tech Stack](#the-full-tech-stack)
10. [How the System "Thinks" — Step by Step](#how-the-system-thinks)
11. [Deployment Guide](#deployment-guide)
12. [Monitoring & Observability](#monitoring-and-observability)
13. [How to Extend & Improve](#how-to-extend-and-improve)
14. [Learning Path (for the curious)](#learning-path)
    """)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# 1. WHAT IS THIS PROJECT
# ══════════════════════════════════════════════════════════════════════════════

st.header("1. What Is This Project?")

st.markdown(
    """
<div class='guide-section'>

This is a **Decision Intelligence Copilot** — a system that continuously watches your business KPIs,
automatically diagnoses problems when they occur, and presents ranked, evidence-backed actions.

Think of it as three systems fused together:

| Layer | Role |
|---|---|
| **Analytics engine** | Detects what is wrong and measures how bad it is |
| **Business context AI (RAG)** | Retrieves why it might be happening, using your own documents |
| **Decision synthesizer (LLM)** | Explains the diagnosis and generates ranked recommendations |

### Who is it for?
- **Business executives** — get a plain-language alert with the top 3 actions before their morning coffee
- **Data analysts** — see the full statistical breakdown and evidence chain
- **Engineers** — understand exactly where in the technical stack the problem originates

### What problem does it solve?
Most companies have dashboards full of numbers, but no one to *interpret* them 24/7.
This system does that interpretation automatically, at scale, with zero hallucination.

</div>
""",
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# 2. WHY NOT DASHBOARD / CHATBOT
# ══════════════════════════════════════════════════════════════════════════════

st.header("2. Why Not a Dashboard or a Chatbot?")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class='principle-card'>
        <b>📊 Traditional Dashboard</b><br><br>
        <span style='color:#cbd5e1'>Shows you numbers.<br>
        You must spot the anomaly.<br>
        You must know what caused it.<br>
        You must decide what to do.</span><br><br>
        <span style='color:#f87171; font-weight:600'>❌ Requires human interpretation 24/7</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class='principle-card'>
        <b>💬 Chatbot / Generic LLM</b><br><br>
        <span style='color:#cbd5e1'>Answers questions in natural language.<br>
        May hallucinate numbers.<br>
        Has no access to your actual data.<br>
        Cannot validate its own answers.</span><br><br>
        <span style='color:#f87171; font-weight:600'>❌ Not grounded in your reality</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
        <div class='principle-card'>
        <b>🧠 Decision Copilot (this system)</b><br><br>
        <span style='color:#cbd5e1'>Detects anomalies automatically.<br>
        Validates root causes with data.<br>
        Retrieves business context (your docs).<br>
        Generates ranked, confidence-scored actions.</span><br><br>
        <span style='color:#4ade80; font-weight:600'>✅ Grounded, validated, actionable</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# 3. SYSTEM ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

st.header("3. System Architecture")

st.markdown("""
The system is a **sequential pipeline** where each stage adds more context and certainty.
No stage passes guesswork to the next — every output is either data-backed or explicitly flagged.
""")

st.code("""
┌─────────────────────────────────────────────────────────────────────┐
│                    DECISION INTELLIGENCE COPILOT                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ① DATA LAYER                                                        │
│     synthetic_data.py → users, sessions, orders, marketing           │
│     Causal injection: page_load_time → conversion_rate drop          │
│                                  │                                   │
│  ② ANALYTICS ENGINE              ▼                                   │
│     kpi_engine.py  → daily KPIs (revenue, CR, CAC, LTV…)            │
│     anomaly_detection.py → rolling z-scores → anomaly list           │
│     KPIDecomposer → Revenue = Sessions × CR × AOV attribution        │
│                                  │                                   │
│  ③ BUSINESS CONTEXT (RAG)        ▼                                   │
│     strategy.md + constraints.md + product_changes.md                │
│     BGE-small embeddings → FAISS vector index                        │
│     Query → top-k relevant passages                                  │
│                                  │                                   │
│  ④ DECISION ENGINE               ▼                                   │
│     HypothesisGenerator → rule-based hypothesis candidates           │
│     HypothesisValidator → validate each with actual data             │
│     ActionGenerator → concrete actions from supported hypotheses     │
│     ActionRanker → score = (impact × confidence) / cost              │
│                                  │                                   │
│  ⑤ LLM SYNTHESIS                 ▼                                   │
│     Mistral 7B via Ollama → structured JSON prompt                   │
│     Hallucination guard: only LLM-confirmed data passes              │
│                                  │                                   │
│  ⑥ OUTPUT                        ▼                                   │
│     DecisionReport → problem + root_cause + evidence + actions       │
│     Streamlit UI → Executive tab (plain) + Technical tab (detailed)  │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘
""", language="text")

st.markdown("""
**Core design principle:** deterministic logic runs first. The LLM only sees validated facts.
It explains and synthesizes — it never invents data.
""")

# ══════════════════════════════════════════════════════════════════════════════
# 4. DATA LAYER
# ══════════════════════════════════════════════════════════════════════════════

st.header("4. The Data Layer")

with st.expander("📂 What data does this system use?", expanded=True):
    st.markdown("""
Since this is a portfolio/learning project, the data is **100% synthetic** but designed to mirror real business data.

### Schema (5 tables)

```
users(user_id, segment, region, signup_date)
  → "premium" and "standard" segments, multiple regions

sessions(session_id, user_id, device, page_load_time_ms, session_date)
  → key field: page_load_time_ms — this is where the incident is injected

orders(order_id, user_id, product_id, revenue, timestamp)
  → linked to sessions to compute conversion rate

marketing(channel, campaign, cost, impressions, clicks, date)
  → used to compute CAC (Customer Acquisition Cost)

kpis(date, revenue, conversion_rate, churn, CAC, LTV, AOV)
  → derived from the above tables, computed daily
```

### The Causal Incident (ground truth)

Between **day 120 and day 145** (configurable), a simulated deployment causes:
- Page load time to increase from ~1,200ms to ~4,500ms
- Conversion rate drops proportionally (visitors abandon slow pages)
- Revenue follows (fewer conversions at same session volume)
- CAC rises (same ad spend, fewer new customers)

This lets us **test the system against known ground truth** — we know what the root cause is,
and we verify the system finds it.

### Why synthetic data?

| Reason | Explanation |
|---|---|
| **Privacy** | No real customer data needed |
| **Reproducibility** | Fixed random seed → same results every run |
| **Controlled experiments** | Inject exactly one root cause, verify detection |
| **Portfolio-safe** | Can share the codebase publicly |
    """)

# ══════════════════════════════════════════════════════════════════════════════
# 5. ANALYTICS ENGINE
# ══════════════════════════════════════════════════════════════════════════════

st.header("5. Analytics Engine — KPIs & Anomaly Detection")

tab_kpi, tab_anom, tab_decomp = st.tabs(["KPI Formulas", "Anomaly Detection", "Decomposition"])

with tab_kpi:
    st.markdown("""
### KPI Formulas

All KPIs are computed as **daily time series** — not as single numbers, but as trends over 180 days.

```python
# Revenue — total money earned each day
revenue = orders.groupby('date')['revenue'].sum()

# Conversion rate — % of sessions that result in an order
conversion_rate = orders_per_day / sessions_per_day

# CAC — how much marketing spend per new customer acquired
CAC = marketing_cost / new_customers_that_day

# Churn rate — % of users who haven't returned in 30 days
churn_rate = churned_users / total_active_users

# LTV — expected long-term revenue per customer
LTV = ARPU / churn_rate   # (classic formula)

# AOV — average basket size
AOV = revenue / num_orders
```

**Why daily?** Because anomalies happen on specific days. A monthly average hides the problem.
    """)

with tab_anom:
    st.markdown("""
### Anomaly Detection — Rolling Z-Score

A simple but powerful technique:

```
Z-score = (today's value - 30-day rolling mean) / 30-day rolling std
```

If Z > 2.5 → **critical anomaly** (very unusual)
If Z > 2.0 → **warning** (notable deviation)

**Why rolling instead of global?** Because KPIs have trends and seasonality.
A global mean would flag normal seasonal peaks as anomalies.
The rolling window adapts to recent patterns.

**Why not machine learning?** For anomaly detection on business KPIs,
rolling statistics are:
- More interpretable (you can explain WHY it's an anomaly)
- More robust with small datasets (no training needed)
- Faster to iterate

ML-based anomaly detection (Isolation Forest, LSTMAD) makes sense when you have
thousands of metrics and can't set rules manually.
    """)

with tab_decomp:
    st.markdown("""
### KPI Decomposition — Multiplicative Attribution

Revenue can be decomposed as:

```
Revenue = Sessions × Conversion Rate × AOV
```

When revenue drops, we compare the incident period to baseline for each factor:

```python
# Multiplicative contribution of each factor
cr_contribution  = incident_CR / baseline_CR      # e.g. 0.60 → -40% CR
aov_contribution = incident_AOV / baseline_AOV    # e.g. 0.98 → -2% AOV
sess_contribution= incident_sessions / baseline_sessions  # e.g. 1.01 → +1%

# Total revenue change ≈ product of all three
revenue_change ≈ cr_contribution × aov_contribution × sess_contribution
```

This tells us **which lever caused most of the revenue drop** without any machine learning.
In our injected incident: conversion rate accounts for ~80% of the drop.

This technique comes from **growth accounting** — used by Meta, Airbnb, etc.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# 6. RAG SYSTEM
# ══════════════════════════════════════════════════════════════════════════════

st.header("6. The RAG System — Business Context")

st.markdown("""
**RAG = Retrieval-Augmented Generation.** Instead of asking the LLM to answer from memory (and risk hallucination),
we first retrieve the most relevant passages from your company documents, then pass those to the LLM as context.
""")

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
### Documents indexed

| File | What it contains |
|---|---|
| `strategy.md` | Company goals, target KPIs, premium user focus |
| `constraints.md` | CAC budget limits, SLA for page load, regulatory rules |
| `product_changes.md` | Deployment history — what changed and when |

### The RAG pipeline

```
1. Documents → split into 512-token chunks
2. Each chunk → embed with BGE-small-en (local, free, fast)
3. Embeddings stored in FAISS (vector database, runs in memory/disk)

At query time:
4. Query → embed with same BGE-small model
5. FAISS → cosine similarity → top-3 most relevant chunks
6. Chunks passed to LLM as grounding context
```

### Why FAISS over a cloud vector DB?

- Zero cost (runs locally, no API keys)
- Fast enough for this scale (~100 document chunks)
- Persistent to disk — no need to re-embed on every run
- Trivial to swap to Pinecone / Weaviate in production

### Why BGE-small?

- Best-in-class open-source embedding model for retrieval tasks
- Only 33M parameters → runs fast on CPU
- Specifically trained on retrieval (not just next-token prediction)
    """)

with col2:
    st.markdown("""
<div style='background:#1e293b; border:1px solid #475569; border-radius:8px; padding:16px; color:#e2e8f0;'>
<b style='color:#f8fafc'>RAG vs Fine-tuning</b><br><br>

<b style='color:#f8fafc'>Fine-tuning:</b><br>
<span style='color:#4ade80'>✓</span> Encodes knowledge into model weights<br>
<span style='color:#f87171'>✗</span> Expensive to retrain when docs change<br>
<span style='color:#f87171'>✗</span> May still hallucinate details<br><br>

<b style='color:#f8fafc'>RAG (what we use):</b><br>
<span style='color:#4ade80'>✓</span> Always uses latest documents<br>
<span style='color:#4ade80'>✓</span> Can cite sources<br>
<span style='color:#4ade80'>✓</span> No retraining needed<br>
<span style='color:#4ade80'>✓</span> Zero hallucination on facts in docs<br><br>

<b style='color:#a78bfa'>When RAG wins:</b> <span style='color:#cbd5e1'>company-specific knowledge that changes frequently (product changes, strategy shifts, constraints).</span>
</div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# 7. DECISION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

st.header("7. The Decision Engine — Reasoning Pipeline")

st.markdown("""
This is the core innovation. Most AI systems jump straight from "there's an anomaly" to "here's what to do."
This system reasons through a structured pipeline that mirrors how a senior analyst thinks.
""")

steps = [
    ("🔍 Step 1: Anomaly Detection", "Identify which KPIs are significantly out of range and when."),
    ("🧩 Step 2: KPI Decomposition", "For revenue drops: decompose into Sessions × CR × AOV to isolate which factor drove the change."),
    ("💡 Step 3: Hypothesis Generation", "Rule-based library of hypotheses. Each is tagged with KPI triggers and causal priority (e.g. H1=page load has priority 1, H2=CAC has priority 3). No LLM involved yet."),
    ("✅ Step 4: Hypothesis Validation", "Each hypothesis is validated against actual data:\n- H1 (page load): Did avg_page_load_ms exceed threshold during anomaly window?\n- H2 (CAC): Did CAC increase >40% vs baseline?\n- H5 (churn): Did churn increase >50% vs baseline?\nOnly supported hypotheses advance."),
    ("🏆 Step 5: Hypothesis Ranking", "Supported hypotheses sorted by: confidence (desc) then causal_priority (asc). This ensures root causes (upstream) are listed before downstream symptoms."),
    ("🎬 Step 6: Action Generation", "Deterministic action library: each validated hypothesis maps to pre-defined actions with estimated impact and cost scores."),
    ("📊 Step 7: Action Ranking", "score = (impact × confidence) / cost\nThis is the ICE framework (Impact, Confidence, Ease) used by product teams."),
    ("🤖 Step 8: LLM Synthesis", "The top hypothesis, evidence, decomposition, and RAG context are passed to Mistral 7B. It writes the explanation in plain English and optionally adds LLM-generated actions."),
    ("🛡️ Step 9: Hallucination Guard", "Any LLM output referencing metrics or facts not in the provided evidence is flagged and discarded."),
]

for title, desc in steps:
    st.markdown(
        f"""<div class='step-card'>
        <b>{title}</b><br>
        <span style='color:#94a3b8; font-size:14px'>{desc}</span>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("""
### Why this hybrid approach?

| Pure LLM | Pure Statistics | This System |
|---|---|---|
| ✓ Flexible reasoning | ✓ 100% verifiable | ✓ Both |
| ✗ Can hallucinate numbers | ✗ Can't explain causality in plain English | ✓ LLM explains data-proven facts |
| ✗ No access to your data | ✗ Can't retrieve document context | ✓ RAG brings business context |
""")

# ══════════════════════════════════════════════════════════════════════════════
# 8. LLM LAYER
# ══════════════════════════════════════════════════════════════════════════════

st.header("8. The LLM Layer")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
### Model: Mistral 7B Instruct (via Ollama)

**Why Mistral 7B?**
- Best open-source model in the 7B parameter class
- Instruction-tuned: follows structured prompts reliably
- Runs on a consumer GPU (or slowly on CPU)
- Free, private, local — no API keys, no data leaves your machine

**Why Ollama?**
- One-line install (`ollama run mistral`)
- Manages model downloads and serving
- Compatible with OpenAI API format → easy to swap models

**Why not GPT-4 / Claude?**
- Cost (paid per token)
- Data privacy (your business data goes to a third party)
- Dependency on internet/API availability

### Prompt structure

The LLM receives a carefully structured prompt:

```
SYSTEM: You are a business analyst. You ONLY use the facts provided.
        Return a JSON object. Never invent numbers.

USER:
  Context from documents (RAG passages):
  <strategy.md excerpt>
  <product_changes.md excerpt>

  Validated hypotheses (from data):
  [{"id": "H1", "confidence": 1.0, "evidence": {...}}]

  KPI decomposition:
  {"conversion_rate_change": -57.3, "aov_change": -1.2, ...}

  KPI snapshot:
  {"revenue": {"delta_pct": -43.2, ...}}

  Question: Why is our revenue dropping and what should we do?
```

The LLM's output is parsed as JSON and merged with the deterministic results.
    """)

with col2:
    st.markdown("""
### Hallucination Guard

```python
def hallucination_check(llm_output, evidence, context_passages):
    # 1. Extract all numeric claims from LLM output
    # 2. Check each against evidence and context
    # 3. If claim has no data source → flag as hallucination
    # 4. Return status: "pass" | "warning" | "fail"
```

**Example of what gets blocked:**
- LLM says "revenue dropped 67%" but data shows 43% → flagged
- LLM mentions "competitor pricing" (not in any document) → flagged
- LLM invents a deployment date not in product_changes.md → flagged

**What passes:**
- "Page load increased to 4,500ms" → in evidence → ✅
- "CAC limit is €50" → in constraints.md → ✅
- "Checkout redesign deployed in Q3" → in product_changes.md → ✅

### Structured output (JSON)

```json
{
  "root_cause": "Page load regression post-deployment",
  "confidence": 0.92,
  "evidence": [
    {"metric": "avg_page_load_ms", "baseline": 1200, "incident": 4500}
  ],
  "actions": [
    {"action": "Rollback v2.4.1", "impact": "high", "confidence": 0.9}
  ]
}
```
    """)

# ══════════════════════════════════════════════════════════════════════════════
# 9. TECH STACK
# ══════════════════════════════════════════════════════════════════════════════

st.header("9. The Full Tech Stack")

st.markdown("""
<div class='guide-section'>

### Data & Analytics
<span class='tech-badge'>pandas</span>
<span class='tech-badge'>numpy</span>
<span class='tech-badge'>scipy</span>
<span class='tech-badge'>scikit-learn</span>
<span class='tech-badge'>faker</span>
<span class='tech-badge'>sdv</span>

### Vector Search & RAG
<span class='tech-badge'>llama-index</span>
<span class='tech-badge'>faiss-cpu</span>
<span class='tech-badge'>sentence-transformers (BGE-small)</span>
<span class='tech-badge'>llama-index-vector-stores-faiss</span>
<span class='tech-badge'>llama-index-embeddings-huggingface</span>

### LLM Serving
<span class='tech-badge'>ollama</span>
<span class='tech-badge'>mistral:7b-instruct</span>
<span class='tech-badge'>llama-index-llms-ollama</span>

### UI & Visualization
<span class='tech-badge'>streamlit</span>
<span class='tech-badge'>plotly</span>

### Infrastructure & Code Quality
<span class='tech-badge'>pydantic</span>
<span class='tech-badge'>python-dotenv</span>
<span class='tech-badge'>loguru</span>
<span class='tech-badge'>rich</span>
<span class='tech-badge'>typer</span>
<span class='tech-badge'>pathlib</span>

</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
### Architecture Patterns Used

| Pattern | Where | Why |
|---|---|---|
| **Dataclass** | All data models | Typed, serializable, IDE-friendly |
| **Single Responsibility** | One class per module | Easy to test, replace, extend |
| **Strategy Pattern** | Hypothesis library | Add new hypotheses without modifying engine |
| **Cache-aside** | Streamlit loaders | Avoid recomputing on every UI interaction |
| **Pipeline** | Decision engine | Each step is independently testable |
| **Fallback degradation** | RAG + LLM | System works even if Ollama is offline |
    """)

with col2:
    st.markdown("""
### File Structure

```
decision-copilot/
├── data/
│   ├── raw/               # Original generated tables
│   └── processed/         # Cached CSV files
├── src/
│   ├── data_loader.py     # Synthetic data generation
│   ├── kpi_engine.py      # KPI formulas + snapshots
│   ├── anomaly_detection.py # Z-score + decomposition
│   ├── decision_engine.py # Full reasoning pipeline
│   ├── ranking.py         # Action scoring
│   ├── pipeline.py        # CLI runner
│   ├── rag/
│   │   └── retriever.py   # LlamaIndex + FAISS
│   └── evaluation/
│       └── evaluator.py   # Evaluation suite
├── app/
│   ├── streamlit_app.py   # Dashboard (page 1)
│   └── pages/
│       └── 2_🏗️_Project_Guide.py  # This page
├── docs/
│   └── business_context/
│       ├── strategy.md
│       ├── constraints.md
│       └── product_changes.md
└── README.md
```
    """)

# ══════════════════════════════════════════════════════════════════════════════
# 10. HOW THE SYSTEM THINKS — WALKTHROUGH
# ══════════════════════════════════════════════════════════════════════════════

st.header("10. How the System 'Thinks' — Step by Step Walkthrough")

st.markdown("Let's trace exactly what happens when you click **Run Analysis** with the query *'Why is our revenue dropping?'*")

walkthrough_steps = [
    {
        "num": "① 2ms",
        "title": "Load pre-computed KPIs",
        "desc": "The system loads 180 days of daily KPI data from `data/processed/kpis.csv`. No SQL, no database — pandas DataFrame in memory.",
        "color": "#2563eb"
    },
    {
        "num": "② 50ms",
        "title": "Detect anomalies",
        "desc": "AnomalyDetector computes a 30-day rolling mean and std for each KPI. Days where Z-score > 2.0 become anomaly events. Revenue shows a critical anomaly around day 125–145.",
        "color": "#7c3aed"
    },
    {
        "num": "③ 10ms",
        "title": "Find anomaly window",
        "desc": "The system finds the 30-day window with the highest concentration of anomalies. This avoids reporting a 3-month range when the actual incident was 3 weeks.",
        "color": "#7c3aed"
    },
    {
        "num": "④ 20ms",
        "title": "Decompose revenue drop",
        "desc": "KPIDecomposer computes Revenue = Sessions × CR × AOV for baseline vs incident period. Conversion rate accounts for ~80% of the drop. AOV is stable. Sessions are slightly up (ads were still running).",
        "color": "#0891b2"
    },
    {
        "num": "⑤ 5ms",
        "title": "Generate hypotheses",
        "desc": "HypothesisGenerator creates 5 candidates: H1 (page load), H2 (CAC/marketing), H3 (product), H4 (seasonality), H5 (churn). All are candidates, none are confirmed yet.",
        "color": "#d97706"
    },
    {
        "num": "⑥ 30ms",
        "title": "Validate each hypothesis",
        "desc": "HypothesisValidator runs data checks:\n- H1: avg_page_load during incident = 4,450ms > 2,000ms threshold → supported (confidence: 1.0)\n- H2: CAC delta = 35% — below 40% threshold → not supported\n- H5: churn delta = 15% — below 50% threshold → not supported\nOnly H1 survives.",
        "color": "#dc2626"
    },
    {
        "num": "⑦ 5ms",
        "title": "Rank hypotheses",
        "desc": "H1 has confidence=1.0 and causal_priority=1 (highest upstream cause). It becomes the primary root cause.",
        "color": "#16a34a"
    },
    {
        "num": "⑧ 5ms",
        "title": "Generate actions",
        "desc": "ActionGenerator maps H1 to its action library: investigate deployment, rollback if needed, pause marketing spend during incident, audit third-party scripts.",
        "color": "#16a34a"
    },
    {
        "num": "⑨ 10ms",
        "title": "Rank actions",
        "desc": "score = (impact × confidence) / cost. Rollback deployment scores highest (high impact, high confidence, low cost). Pause marketing scores second.",
        "color": "#16a34a"
    },
    {
        "num": "⑩ 300ms",
        "title": "RAG retrieval",
        "desc": "The query is embedded with BGE-small. FAISS retrieves top-3 passages from business docs. product_changes.md passage about the v2.4.1 deployment scores 0.82 relevance — directly confirms H1.",
        "color": "#0891b2"
    },
    {
        "num": "⑪ 5–60s",
        "title": "LLM synthesis (optional)",
        "desc": "Mistral 7B receives: validated hypotheses + evidence + decomposition + RAG passages. Returns structured JSON with plain-language explanation. If Ollama is offline, the system returns the deterministic results without LLM.",
        "color": "#7c3aed"
    },
    {
        "num": "⑫ 5ms",
        "title": "Build final report",
        "desc": "DecisionReport dataclass is populated. Two tabs are rendered: Executive Report (plain language) and Technical Details (full stats).",
        "color": "#2563eb"
    },
]

for step in walkthrough_steps:
    st.markdown(
        f"""<div style='display:flex; gap:16px; margin-bottom:10px; align-items:flex-start;'>
        <div style='min-width:80px; background:{step["color"]}44; border:1px solid {step["color"]};
        border-radius:6px; padding:6px 10px; text-align:center; font-size:12px;
        font-weight:bold; color:{step["color"]}'>{step["num"]}</div>
        <div style='flex:1; background:#1e293b; border-radius:8px; padding:12px 16px;'>
        <b style='color:#f1f5f9'>{step["title"]}</b><br>
        <span style='color:#cbd5e1; font-size:13px'>{step["desc"]}</span>
        </div></div>""",
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# 11. DEPLOYMENT GUIDE
# ══════════════════════════════════════════════════════════════════════════════

st.header("11. Deployment Guide")

tab_local, tab_docker, tab_cloud = st.tabs(["Local (current)", "Docker", "Cloud (production)"])

with tab_local:
    st.markdown("""
### Running locally (current setup)

```bash
# 1. Activate your virtual environment
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start Ollama + pull Mistral (one-time, ~4GB download)
ollama serve &
ollama pull mistral

# 4. Generate synthetic data + build RAG index
python src/pipeline.py run

# 5. Launch the Streamlit app
streamlit run app/streamlit_app.py

# 6. Open http://localhost:8501
```

### Running evaluation
```bash
python src/pipeline.py evaluate
```
    """)

with tab_docker:
    st.markdown("""
### Docker deployment

Create a `Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-generate data and build FAISS index at build time
RUN python src/pipeline.py run

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py",
     "--server.port=8501",
     "--server.address=0.0.0.0"]
```

```bash
# Build
docker build -t decision-copilot .

# Run (mount Ollama socket if using LLM)
docker run -p 8501:8501 \\
  -v ollama:/root/.ollama \\
  decision-copilot
```

**Note:** For the LLM, run Ollama as a separate service and pass `OLLAMA_HOST=http://ollama:11434`
as an environment variable.
    """)

with tab_cloud:
    st.markdown("""
### Production cloud deployment

#### Recommended architecture

```
Internet
    │
    ▼
[Load Balancer]
    │
    ├── [Streamlit App Container]  ← multiple replicas
    │       - Stateless
    │       - No LLM or FAISS inside
    │
    ├── [Decision Engine API]      ← FastAPI wrapper around src/decision_engine.py
    │       - Exposes POST /analyze
    │       - Horizontally scalable
    │
    ├── [Vector DB Service]        ← Qdrant or Weaviate (production FAISS replacement)
    │       - Persistent vector storage
    │       - Managed updates when docs change
    │
    └── [LLM Service]              ← vLLM or Ollama cluster, or Mistral API
            - Batched inference
            - GPU optimized
```

#### Checklist for production

- [ ] Replace synthetic data with real data pipeline (dbt + warehouse)
- [ ] Add authentication to Streamlit (Streamlit Cloud or reverse proxy)
- [ ] Set up scheduled KPI recomputation (Airflow / cron)
- [ ] Add alerting (PagerDuty / Slack webhook when critical anomaly detected)
- [ ] Replace FAISS with managed vector DB (Qdrant, Weaviate, Pinecone)
- [ ] Add model versioning for the FAISS index
- [ ] Set up A/B testing for recommendation quality
- [ ] Add user feedback loop (thumbs up/down on recommendations)
    """)

# ══════════════════════════════════════════════════════════════════════════════
# 12. MONITORING & OBSERVABILITY
# ══════════════════════════════════════════════════════════════════════════════

st.header("12. Monitoring & Observability")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
### What to monitor in production

#### System health
| Metric | Alert threshold |
|---|---|
| Pipeline latency p99 | > 30 seconds |
| LLM response time | > 60 seconds |
| FAISS query time | > 500ms |
| RAG retrieval score | < 0.5 (low relevance) |
| Error rate | > 1% of runs |

#### Model/AI quality
| Metric | Alert threshold |
|---|---|
| Hallucination rate | > 5% |
| Root cause accuracy (vs eval) | < 80% |
| Confidence calibration (ECE) | > 0.15 |
| Hypothesis support rate | < 10% (nothing supported = bug) |

#### Business metrics (the system itself)
| Metric | Why |
|---|---|
| Actions taken by users | Are recommendations being followed? |
| Time to resolution | Is the system faster than manual diagnosis? |
| False positive rate | Is it crying wolf too often? |
    """)

with col2:
    st.markdown("""
### Logging strategy

The system uses `loguru` with structured logs:

```python
# Every pipeline step logs its inputs and outputs
logger.info("AnomalyDetector found 12 anomalies", extra={
    "step": "anomaly_detection",
    "kpis_checked": ["revenue", "conversion_rate"],
    "anomaly_count": 12,
    "max_z_score": 4.2
})

# Hypothesis validation logs evidence
logger.info("H1 validated", extra={
    "hypothesis": "H1",
    "confidence": 1.0,
    "evidence": {"avg_page_load": 4450, "threshold": 2000}
})
```

**In production:** ship these logs to Datadog, Grafana, or CloudWatch.
Use them to build dashboards that answer:
- "Is the system detecting known incidents?"
- "Are the LLM responses getting shorter over time? (model drift)"
- "Which hypotheses are always unsupported? (hypothesis library needs update)"

### Evaluation suite (built-in)

```bash
python src/pipeline.py evaluate
```

Runs 4 automated checks:
1. **Root cause correctness** — did we find H1 (page load)?
2. **Evidence traceability** — is every claim backed by data?
3. **Hallucination guard** — did LLM invent any numbers?
4. **Confidence calibration** — is 90% confidence correct ~90% of the time?
    """)

# ══════════════════════════════════════════════════════════════════════════════
# 13. HOW TO EXTEND
# ══════════════════════════════════════════════════════════════════════════════

st.header("13. How to Extend & Improve")

extensions = [
    {
        "title": "Add a new KPI",
        "difficulty": "Easy",
        "steps": "1. Add formula in `kpi_engine.py`\n2. Add to `kpi_display` in `streamlit_app.py`\n3. Add anomaly detection automatically picks it up"
    },
    {
        "title": "Add a new hypothesis",
        "difficulty": "Easy",
        "steps": "1. Add entry to `HYPOTHESIS_LIBRARY` in `decision_engine.py`\n2. Implement `_validate_hN_*` method in `HypothesisValidator`\n3. Add action mapping in `ActionGenerator`"
    },
    {
        "title": "Connect real data",
        "difficulty": "Medium",
        "steps": "1. Replace `src/data_loader.py` with a connector to your warehouse (BigQuery, Snowflake, Redshift)\n2. Keep the same DataFrame schema\n3. Schedule with Airflow/cron"
    },
    {
        "title": "Add Slack/email alerts",
        "difficulty": "Medium",
        "steps": "1. Add a `src/notifier.py` module\n2. Call it from `pipeline.py` after `engine.run()`\n3. Send executive report text via webhook"
    },
    {
        "title": "Upgrade to GPT-4 / Claude",
        "difficulty": "Easy",
        "steps": "1. Replace `OllamaLLM` with `OpenAI` in `decision_engine.py`\n2. Add `OPENAI_API_KEY` to `.env`\n3. No other changes needed (same prompt structure)"
    },
    {
        "title": "Add multi-tenant support",
        "difficulty": "Hard",
        "steps": "1. Parameterize data paths and KPI configs per tenant\n2. Build per-tenant FAISS indexes\n3. Add auth layer in front of Streamlit\n4. Store reports in a database (PostgreSQL)"
    },
    {
        "title": "Replace FAISS with production vector DB",
        "difficulty": "Medium",
        "steps": "1. Install `qdrant-client` or `weaviate-client`\n2. Swap `FaissVectorStore` for `QdrantVectorStore` in `retriever.py`\n3. LlamaIndex handles the rest — same interface"
    },
    {
        "title": "Add ML-based anomaly detection",
        "difficulty": "Hard",
        "steps": "1. Train `IsolationForest` or `LSTMAD` on historical KPIs\n2. Use as a second layer alongside z-scores\n3. Only flag anomalies confirmed by both methods"
    },
]

cols = st.columns(2)
for i, ext in enumerate(extensions):
    color = {"Easy": "#16a34a", "Medium": "#d97706", "Hard": "#dc2626"}[ext["difficulty"]]
    cols[i % 2].markdown(
        f"""<div style='background:#1e293b; border:1px solid #334155; border-radius:8px;
        padding:14px 18px; margin-bottom:12px;'>
        <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;'>
        <b style='color:#f1f5f9'>{ext["title"]}</b>
        <span style='background:{color}33; color:{color}; border:1px solid {color};
        border-radius:12px; padding:2px 8px; font-size:11px'>{ext["difficulty"]}</span>
        </div>
        <pre style='background:transparent; color:#cbd5e1; font-size:12px;
        margin:0; white-space:pre-wrap'>{ext["steps"]}</pre>
        </div>""",
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# 14. LEARNING PATH
# ══════════════════════════════════════════════════════════════════════════════

st.header("14. Learning Path")

st.markdown("If this project sparked your curiosity, here is what to study next:")

learning = {
    "📊 Analytics Engineering": [
        "dbt (data build tool) — the industry standard for KPI computation",
        "The Modern Data Stack (Fivetran → Snowflake → dbt → Looker)",
        "Growth accounting frameworks (Meta/Airbnb decomposition models)",
        "Causal inference in business analytics (Judea Pearl's framework)",
    ],
    "🔍 Anomaly Detection": [
        "Prophet (Facebook) — time series with seasonality",
        "Isolation Forest — unsupervised anomaly detection",
        "ADTK library — anomaly detection toolkit for time series",
        "Changepoint detection (PELT algorithm)",
    ],
    "🤖 LLM Systems": [
        "LlamaIndex documentation — advanced RAG patterns",
        "LangChain — alternative orchestration framework",
        "RAG evaluation (RAGAS library)",
        "Prompt engineering for structured outputs",
        "vLLM — production LLM serving",
    ],
    "🏗️ Production ML Systems": [
        "MLflow — experiment tracking and model registry",
        "Evidently AI — ML monitoring and data drift",
        "Great Expectations — data quality validation",
        "FastAPI — building ML APIs",
        "Airflow — workflow orchestration",
    ],
    "🧠 Decision Intelligence": [
        "'Designing Data-Intensive Applications' by Martin Kleppmann",
        "Causal AI (Microsoft DoWhy, EconML)",
        "Multi-armed bandit algorithms for action recommendation",
        "Bayesian A/B testing for confidence calibration",
    ],
}

for topic, resources in learning.items():
    with st.expander(topic):
        for r in resources:
            st.markdown(f"- {r}")

# ── Footer ────────────────────────────────────────────────────────────────────

st.divider()
st.markdown(
    """
    <div style='text-align:center; color:#94a3b8; font-size:13px; padding:20px;'>
    Decision Intelligence Copilot &nbsp;·&nbsp;
    Built with Python 3.10 · pandas · LlamaIndex · FAISS · Mistral 7B · Streamlit<br>
    All logic is deterministic first. LLM explains, data decides.
    </div>
    """,
    unsafe_allow_html=True,
)
