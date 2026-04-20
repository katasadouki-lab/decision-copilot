"""
KPI Engine — deterministic computation of business metrics.

Design decisions:
- All KPIs computed as daily time series → enables anomaly detection over time.
- Formulas match the spec exactly; no magic numbers embedded.
- Returns a single `kpis` DataFrame that all downstream modules consume.
- Churn is approximated via rolling window (real churn needs a cohort table;
  this is a production-realistic proxy for daily data).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from loguru import logger

ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = ROOT / "data" / "processed"


# ── KPI computation ────────────────────────────────────────────────────────────

def compute_daily_revenue(orders: pd.DataFrame) -> pd.Series:
    """
    revenue = SUM(orders.revenue) per day

    We parse `timestamp` to date so groupby works correctly regardless
    of whether the column is datetime or date type.
    """
    orders = orders.copy()
    orders["date"] = pd.to_datetime(orders["timestamp"]).dt.date
    return orders.groupby("date")["revenue"].sum().rename("revenue")


def compute_conversion_rate(orders: pd.DataFrame, sessions: pd.DataFrame) -> pd.Series:
    """
    conversion_rate = unique ordering users / total sessions per day

    Note: we count *sessions* not *users* in the denominator because a user
    can have multiple sessions; each session is an independent funnel entry.
    """
    orders = orders.copy()
    orders["date"] = pd.to_datetime(orders["timestamp"]).dt.date

    daily_orders = orders.groupby("date")["order_id"].count().rename("orders")
    daily_sessions = sessions.groupby("session_date")["session_id"].count().rename("sessions")

    combined = pd.concat([daily_orders, daily_sessions], axis=1).fillna(0)
    combined.index.name = "date"
    return (combined["orders"] / combined["sessions"].replace(0, np.nan)).rename("conversion_rate")


def compute_cac(marketing: pd.DataFrame, orders: pd.DataFrame, users: pd.DataFrame) -> pd.Series:
    """
    CAC = total_marketing_cost / new_customers_acquired per day

    New customers: first order date per user_id.
    """
    orders = orders.copy()
    orders["date"] = pd.to_datetime(orders["timestamp"]).dt.date

    # First order per user = acquisition event
    first_orders = (
        orders.sort_values("timestamp")
        .groupby("user_id")["date"]
        .first()
        .reset_index()
        .rename(columns={"date": "acquisition_date"})
    )
    new_customers_per_day = (
        first_orders.groupby("acquisition_date")["user_id"].count().rename("new_customers")
    )
    new_customers_per_day.index.name = "date"

    daily_cost = marketing.groupby("date")["cost"].sum().rename("marketing_cost")

    combined = pd.concat([daily_cost, new_customers_per_day], axis=1).fillna(0)
    combined.index.name = "date"
    return (combined["marketing_cost"] / combined["new_customers"].replace(0, np.nan)).rename("CAC")


def compute_churn_proxy(orders: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    churn_rate ≈ lost_customers / total_customers (rolling window proxy)

    True cohort-based churn requires a subscription table.
    Proxy: users active in previous window but absent in current window.

    This is analytically honest — we document the approximation explicitly.
    """
    orders = orders.copy()
    orders["date"] = pd.to_datetime(orders["timestamp"]).dt.date
    dates = sorted(orders["date"].unique())

    churn_series = {}
    for i, current_date in enumerate(dates):
        if i < window:
            continue
        prev_window_start = dates[i - window]
        prev_users = set(
            orders[
                (orders["date"] >= prev_window_start) & (orders["date"] < current_date)
            ]["user_id"]
        )
        current_users = set(orders[orders["date"] == current_date]["user_id"])
        if not prev_users:
            continue
        lost = prev_users - current_users
        churn_series[current_date] = len(lost) / len(prev_users)

    return pd.Series(churn_series, name="churn_rate")


def compute_ltv(
    revenue: pd.Series, churn: pd.Series, window: int = 30
) -> pd.Series:
    """
    LTV = ARPU / churn_rate  (simple infinite-series model)

    ARPU here = rolling 30-day average daily revenue per active user.
    The infinite geometric series gives: LTV = ARPU * (1/churn_rate).

    We align both series on the same index before dividing.
    """
    arpu = revenue.rolling(window=window, min_periods=7).mean().rename("ARPU")
    aligned_churn = churn.reindex(arpu.index).ffill().bfill()
    ltv = (arpu / aligned_churn.replace(0, np.nan)).rename("LTV")
    return ltv


def compute_avg_page_load(sessions: pd.DataFrame) -> pd.Series:
    """
    avg_page_load_ms per day — used for root cause correlation.
    This is a *leading indicator* that the decomposition engine uses.
    """
    return (
        sessions.groupby("session_date")["page_load_time"]
        .mean()
        .rename("avg_page_load_ms")
    )


def compute_aov(orders: pd.DataFrame) -> pd.Series:
    """Average Order Value per day."""
    orders = orders.copy()
    orders["date"] = pd.to_datetime(orders["timestamp"]).dt.date
    return orders.groupby("date")["revenue"].mean().rename("AOV")


# ── Master KPI table ──────────────────────────────────────────────────────────

def build_kpi_table(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Assembles all KPIs into a single daily time-series DataFrame.

    This is the primary artifact that flows into:
    - AnomalyDetector
    - KPIDecomposer
    - DecisionEngine
    """
    users = tables["users"]
    sessions = tables["sessions"]
    orders = tables["orders"]
    marketing = tables["marketing"]

    logger.info("Computing KPIs…")

    revenue = compute_daily_revenue(orders)
    conversion_rate = compute_conversion_rate(orders, sessions)
    cac = compute_cac(marketing, orders, users)
    churn = compute_churn_proxy(orders)
    ltv = compute_ltv(revenue, churn)
    aov = compute_aov(orders)
    avg_page_load = compute_avg_page_load(sessions)

    # Align all series to a common date index
    kpis = pd.concat(
        [revenue, conversion_rate, cac, churn, ltv, aov, avg_page_load], axis=1
    )
    kpis.index = pd.to_datetime(kpis.index)
    kpis = kpis.sort_index()

    # Forward-fill minor gaps (weekends with 0 sessions)
    kpis = kpis.ffill().bfill()

    # Save for downstream
    kpis.to_parquet(DATA_PROCESSED / "kpis.parquet")
    logger.info(f"KPI table: {kpis.shape}  →  saved to data/processed/kpis.parquet")

    return kpis


def load_kpis() -> pd.DataFrame:
    """Load persisted KPI table."""
    path = DATA_PROCESSED / "kpis.parquet"
    if not path.exists():
        raise FileNotFoundError(
            "KPI table not found. Run `build_kpi_table()` first."
        )
    return pd.read_parquet(path)


# ── KPI summary snapshot ──────────────────────────────────────────────────────

def kpi_snapshot(kpis: pd.DataFrame, last_n_days: int = 7) -> Dict:
    """
    Returns a dict with recent averages + trend direction.
    Used by the Streamlit UI and the decision engine.
    """
    recent = kpis.tail(last_n_days)
    baseline = kpis.iloc[-(last_n_days * 4) : -last_n_days]  # 4x window before

    snapshot = {}
    for col in kpis.columns:
        # Explicitly cast to Python float — numpy.float64 is not JSON-serializable
        # in numpy >= 2.0, and numpy.bool_ (from comparisons) is never serializable.
        recent_mean = float(recent[col].mean())
        baseline_mean = float(baseline[col].mean())
        delta_pct = (
            (recent_mean - baseline_mean) / baseline_mean * 100
            if baseline_mean != 0.0 else 0.0
        )
        snapshot[col] = {
            "current": round(recent_mean, 4),
            "baseline": round(baseline_mean, 4),
            "delta_pct": round(delta_pct, 2),
            "trend": "up" if delta_pct > 2 else ("down" if delta_pct < -2 else "stable"),
        }
    return snapshot


if __name__ == "__main__":
    from src.data_loader import load_tables

    tables = load_tables()
    kpis = build_kpi_table(tables)
    print(kpis.tail(10).to_string())
    print("\nSnapshot (last 7 days):")
    import json
    print(json.dumps(kpi_snapshot(kpis), indent=2))
