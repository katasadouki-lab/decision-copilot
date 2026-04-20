# Decision Intelligence Copilot

> A **production-grade AI system** that detects business KPI anomalies, identifies root causes through deterministic analytics, retrieves business context via RAG, and generates ranked, evidence-backed decisions — all with zero hallucination tolerance.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG-7C3AED?style=flat)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-0078D4?style=flat)
![Mistral](https://img.shields.io/badge/Mistral_7B-Local_LLM-F97316?style=flat)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat)

---

## What This System Does

Most companies have dashboards full of numbers. No one interprets them 24/7. This system does.

Given a business question like *"Why is our revenue dropping?"*, the copilot:

1. **Detects** which KPIs are anomalous (rolling z-score, statistically significant)
2. **Decomposes** the revenue drop into `Sessions × Conversion Rate × AOV` attribution
3. **Validates** hypotheses against actual data — discards anything unsupported
4. **Retrieves** relevant business context from company documents (RAG)
5. **Generates** ranked recommended actions with confidence scores
6. **Explains** everything in plain language for non-technical stakeholders

**Core principle:** deterministic analytics runs first. The LLM only explains facts that have already been proven by data.

---

## Architecture

```
Business Data
     │
     ▼
┌──────────────────┐
│  Data Layer      │  Synthetic data: users, sessions, orders, marketing
│  data_loader.py  │  + causal incident injection (page load → conversion drop)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  KPI Engine      │  Daily time-series: revenue, conversion_rate, CAC, LTV, churn, AOV
│  kpi_engine.py   │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Anomaly Detection│  Rolling z-score  |  KPI decomposition: Revenue = Sessions × CR × AOV
└────────┬─────────┘
         │
         ▼
┌─────────────────────────────────┐
│         Decision Engine          │
│  ① Hypothesis generation        │  Rule-based library, domain knowledge
│  ② Hypothesis validation        │  Deterministic data checks (hallucination guard)
│  ③ RAG retrieval                │  LlamaIndex + FAISS + BGE-small-en
│  ④ LLM synthesis                │  Mistral 7B via Ollama — structured JSON output
│  ⑤ Action ranking               │  score = (impact × confidence) / cost
└─────────────────────────────────┘
         │
         ▼
┌──────────────────┐
│  Evaluation      │  Root cause accuracy · evidence traceability · hallucination check
└──────────────────┘
         │
         ▼
┌──────────────────┐
│  Streamlit UI    │  Executive report (plain language) + Technical details tab
└──────────────────┘
```

---

## Skills Demonstrated

| Domain | What is implemented |
|---|---|
| **Data Engineering** | Synthetic relational schema, causal event injection, seed-controlled reproducibility |
| **Analytics Engineering** | KPI computation (daily time series), multiplicative decomposition, rolling statistics |
| **LLM Systems** | RAG pipeline (LlamaIndex + FAISS + BGE-small), local LLM (Ollama), structured prompting, hallucination guard |
| **Decision Intelligence** | Rule-based hypothesis generation, data-validated hypothesis testing, ICE-score action ranking |
| **Software Engineering** | Modular architecture, typed dataclasses, single-responsibility principle, pipeline pattern |
| **Evaluation** | Root cause validation, evidence traceability checks, confidence calibration |

---

## Project Structure

```
decision-copilot/
├── app/
│   ├── streamlit_app.py          # Main dashboard — Executive + Technical tabs
│   └── pages/
│       └── 2_🏗️_Project_Guide.py # Full architecture guide (in-app)
├── src/
│   ├── data_loader.py            # Synthetic data generation + causal injection
│   ├── kpi_engine.py             # KPI computation (revenue, CAC, LTV, churn, CR, AOV)
│   ├── anomaly_detection.py      # Rolling z-score + KPI decomposition
│   ├── decision_engine.py        # Full decision pipeline orchestration
│   ├── ranking.py                # Action ranking: score = (impact × conf) / cost
│   ├── pipeline.py               # CLI runner
│   ├── rag/
│   │   └── retriever.py          # LlamaIndex + FAISS + BGE-small-en RAG
│   └── evaluation/
│       └── evaluator.py          # Root cause validation + hallucination guard
├── docs/
│   └── business_context/
│       ├── strategy.md           # Company strategy, KPI targets, seasonal context
│       ├── constraints.md        # CAC limits, page-load SLA, financial guardrails
│       └── product_changes.md    # Deployment history (RAG ground truth)
├── data/
│   ├── raw/                      # Placeholder — connect your own data source here
│   ├── processed/                # Generated at runtime (parquet + FAISS index)
│   └── models/                   # Downloaded at runtime (BGE-small ~130MB)
├── notebooks/                    # Exploration notebooks
├── requirements.txt
└── README.md
```

---

## Quickstart

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai) (optional — system works without LLM)

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/decision-copilot.git
cd decision-copilot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate data and build RAG index

```bash
python src/pipeline.py run
```

This generates the synthetic dataset, computes KPIs, and builds the FAISS vector index.
BGE-small (~130MB) downloads automatically on first run.

### 3. (Optional) Enable LLM synthesis

```bash
# Install Ollama: https://ollama.ai
ollama pull mistral
```

### 4. Launch the UI

```bash
streamlit run app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501)

### 5. Run evaluation

```bash
python src/pipeline.py evaluate
```

---

## CLI Usage

```bash
# Full pipeline with LLM
python src/pipeline.py run --query "Why is our revenue dropping?"

# Deterministic mode (no LLM required)
python src/pipeline.py run --query "What is causing the conversion rate drop?" --no-llm

# Run evaluation suite
python src/pipeline.py evaluate
```

---

## The Simulated Incident (Ground Truth)

The synthetic dataset injects a realistic production incident between days 120–145:

```
bad_deployment
    → page_load_time ↑  (1,200ms → 4,500ms)
    → conversion_rate ↓ (−65%)
    → revenue ↓         (−60%)
    → churn ↑           (×2.5)
    → LTV ↓
    → CAC ↑             (×1.8)  ← same ad spend, far fewer conversions
```

The system detects this chain deterministically (no LLM needed) and recommends:
1. Rollback the deployment
2. Audit third-party scripts on the checkout page
3. Fix CDN caching configuration
4. Pause paid acquisition until load time is resolved

---

## Output Schema

```json
{
  "problem": "Critical revenue drop: −60% vs 30-day baseline",
  "root_cause": "Page load regression (4,500ms vs 1,200ms baseline) caused 65% conversion drop",
  "confidence_score": 1.0,
  "evidence": [
    {
      "metric": "avg_page_load_ms",
      "baseline": 1200,
      "incident": 4500,
      "delta_pct": 275
    }
  ],
  "actions": [
    {
      "action": "Rollback deployment causing page load regression",
      "impact": "high",
      "confidence": 0.90,
      "priority_score": 3.825,
      "rationale": "Direct causal link between deployment and load time spike"
    }
  ]
}
```

---

## KPI Formulas

| KPI | Formula |
|---|---|
| Revenue | `SUM(orders.revenue)` per day |
| Conversion Rate | `COUNT(orders) / COUNT(sessions)` per day |
| CAC | `SUM(marketing.cost) / COUNT(new_customers)` |
| Churn Rate | `lost_customers / total_customers` (rolling 14-day proxy) |
| LTV | `ARPU_30d / churn_rate` |
| AOV | `AVG(orders.revenue)` per day |

---

## Action Ranking Formula

```
priority_score = (impact × confidence) / cost
```

Adapted from the ICE framework (Impact, Confidence, Ease) used in product management.

---

## Design Principles

**1. Deterministic logic first**
All computation uses statistics and SQL-style aggregations. The LLM is never the source of numbers.

**2. Hallucination guard**
Every hypothesis is validated against data before it reaches the LLM. Unsupported hypotheses are silently discarded.

**3. Evidence traceability**
Every claim in the output is traced to a specific metric + value. The evaluation layer verifies this automatically.

**4. Graceful degradation**
If Ollama is unavailable, the system returns a fully deterministic report. The LLM is augmentation, not a dependency.

**5. Reproducibility**
All synthetic data is seed-controlled. Same seed → same data → same results every run.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data | `pandas`, `numpy`, `faker`, `sdv` |
| Analytics | `scipy`, `scikit-learn` |
| Vector DB | `faiss-cpu` |
| RAG | `llama-index`, `llama-index-vector-stores-faiss` |
| Embeddings | `sentence-transformers` (BGE-small-en-v1.5) |
| LLM | Mistral 7B via `ollama` |
| UI | `streamlit`, `plotly` |
| Validation | `pydantic` |
| Logging | `loguru` |

All components run **fully locally** — no paid APIs, no data leaves your machine.

---

## License

MIT
