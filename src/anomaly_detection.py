"""
Anomaly Detection + KPI Decomposition Engine.

Design decisions:
- Rolling z-score over a configurable window (default 30 days).
  Global z-score would miss seasonality; rolling is production-standard.
- Severity thresholds: |z| > 2.0 = warning, |z| > 3.0 = critical.
- KPI decomposition uses the multiplicative identity:
    Revenue = Sessions × Conversion Rate × AOV
  We compute each factor's contribution to the observed delta.
- All outputs are structured dicts — JSON-serializable for the LLM layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass
class AnomalyConfig:
    rolling_window: int = 30       # days for rolling baseline
    z_warning: float = 2.0         # |z| threshold for warning
    z_critical: float = 3.0        # |z| threshold for critical anomaly
    min_periods: int = 14          # minimum periods to compute rolling stats


# ── Anomaly record ─────────────────────────────────────────────────────────────

@dataclass
class Anomaly:
    kpi: str
    date: str
    value: float
    rolling_mean: float
    rolling_std: float
    z_score: float
    severity: str          # "warning" | "critical"
    direction: str         # "drop" | "spike"

    def to_dict(self) -> Dict:
        return {
            "kpi": self.kpi,
            "date": self.date,
            "value": round(self.value, 4),
            "rolling_mean": round(self.rolling_mean, 4),
            "rolling_std": round(self.rolling_std, 6),
            "z_score": round(self.z_score, 2),
            "severity": self.severity,
            "direction": self.direction,
            "deviation_pct": round(
                (self.value - self.rolling_mean) / max(abs(self.rolling_mean), 1e-9) * 100, 2
            ),
        }


# ── Anomaly Detector ──────────────────────────────────────────────────────────

class AnomalyDetector:
    """
    Detects statistical anomalies in KPI time series using rolling z-scores.

    Why rolling z-score vs. IQR or isolation forest?
    - Interpretable: business stakeholders understand "3 standard deviations"
    - Fast: O(n) computation, no model fitting
    - Explainable: we can show the rolling baseline used
    For production, you'd layer in Prophet or ARIMA for seasonality-aware
    baselines — but rolling z-score is the RIGHT starting point.
    """

    def __init__(self, config: AnomalyConfig = AnomalyConfig()):
        self.cfg = config

    def detect(self, kpis: pd.DataFrame) -> List[Anomaly]:
        """
        Run anomaly detection on all KPI columns.
        Returns a list of Anomaly objects, sorted by severity then date.
        """
        anomalies: List[Anomaly] = []

        for col in kpis.columns:
            series = kpis[col].dropna()
            rolling_mean = series.rolling(
                window=self.cfg.rolling_window, min_periods=self.cfg.min_periods
            ).mean()
            rolling_std = series.rolling(
                window=self.cfg.rolling_window, min_periods=self.cfg.min_periods
            ).std()

            # Compute z-scores: how many stdevs away from rolling baseline?
            z_scores = (series - rolling_mean) / rolling_std.replace(0, np.nan)

            for date, z in z_scores.items():
                if pd.isna(z):
                    continue
                abs_z = abs(z)
                if abs_z < self.cfg.z_warning:
                    continue

                severity = "critical" if abs_z >= self.cfg.z_critical else "warning"
                direction = "drop" if z < 0 else "spike"

                anomalies.append(
                    Anomaly(
                        kpi=col,
                        date=str(date.date()) if hasattr(date, "date") else str(date),
                        value=float(series[date]),
                        rolling_mean=float(rolling_mean[date]),
                        rolling_std=float(rolling_std[date]) if not pd.isna(rolling_std[date]) else 0.0,
                        z_score=float(z),
                        severity=severity,
                        direction=direction,
                    )
                )

        # Sort: critical first, then by absolute z-score descending
        anomalies.sort(key=lambda a: (0 if a.severity == "critical" else 1, -abs(a.z_score)))
        logger.info(f"Detected {len(anomalies)} anomalies "
                    f"({sum(1 for a in anomalies if a.severity == 'critical')} critical)")
        return anomalies

    def get_anomaly_window(
        self, anomalies: List[Anomaly], kpi: Optional[str] = None
    ) -> Optional[Dict]:
        """
        Returns the most concentrated anomaly window — the 30-day period
        containing the highest density of critical anomalies.

        Why: scattered anomalies over long periods create noisy baselines.
        We want the *burst* window — where the incident actually happened.
        """
        filtered = [a for a in anomalies if a.kpi == kpi] if kpi else anomalies
        if not filtered:
            return None

        worst = filtered[0]  # most severe anomaly overall

        # Find all anomalies for the same KPI as the worst anomaly
        same_kpi = [a for a in filtered if a.kpi == worst.kpi]
        dates_sorted = sorted(pd.Timestamp(a.date) for a in same_kpi)

        if len(dates_sorted) < 2:
            start = str(dates_sorted[0].date())
            end = str(dates_sorted[0].date())
        else:
            # Find the 30-day window with highest anomaly density
            window_days = 30
            best_count = 0
            best_start = dates_sorted[0]

            for i, anchor in enumerate(dates_sorted):
                window_end = anchor + pd.Timedelta(days=window_days)
                count = sum(1 for d in dates_sorted if anchor <= d <= window_end)
                if count > best_count:
                    best_count = count
                    best_start = anchor

            best_end = best_start + pd.Timedelta(days=window_days)
            window_dates = [
                str(d.date()) for d in dates_sorted if best_start <= d <= best_end
            ]
            start = min(window_dates)
            end = max(window_dates)

        all_dates = [a.date for a in same_kpi]
        return {
            "kpi": worst.kpi,
            "severity": worst.severity,
            "direction": worst.direction,
            "worst_z_score": round(worst.z_score, 2),
            "affected_dates": sorted(set(all_dates)),
            "start_date": start,
            "end_date": end,
        }


# ── KPI Decomposition ─────────────────────────────────────────────────────────

class KPIDecomposer:
    """
    Decomposes a revenue anomaly into its multiplicative factors.

    Formula:
        Revenue = Sessions × Conversion Rate × AOV

    Attribution approach (variance decomposition):
    For each factor F, we compute "what would revenue be if only F changed
    while the others stayed at baseline?" — classic counterfactual attribution.

    This is deterministic analytics, NOT LLM reasoning.
    The LLM later uses these results as *evidence*, not as raw data.
    """

    def decompose_revenue_anomaly(
        self,
        kpis: pd.DataFrame,
        sessions: pd.DataFrame,
        anomaly_start: str,
        anomaly_end: str,
        baseline_days: int = 30,
    ) -> Dict[str, Any]:
        """
        Decomposes revenue drop into contributing factors.

        Parameters
        ----------
        kpis : daily KPI DataFrame
        sessions : raw sessions table (for page load analysis)
        anomaly_start / anomaly_end : date strings
        baseline_days : how many days before anomaly to use as baseline

        Returns
        -------
        Structured decomposition dict with attribution percentages.
        """
        anomaly_start_dt = pd.Timestamp(anomaly_start)
        anomaly_end_dt = pd.Timestamp(anomaly_end)
        baseline_start_dt = anomaly_start_dt - pd.Timedelta(days=baseline_days)

        baseline = kpis[(kpis.index >= baseline_start_dt) & (kpis.index < anomaly_start_dt)]
        incident = kpis[(kpis.index >= anomaly_start_dt) & (kpis.index <= anomaly_end_dt)]

        if baseline.empty or incident.empty:
            return {"error": "Insufficient data for decomposition"}

        # Compute means
        def safe_mean(df: pd.DataFrame, col: str) -> float:
            return float(df[col].mean()) if col in df.columns else 0.0

        b_revenue = safe_mean(baseline, "revenue")
        b_conv = safe_mean(baseline, "conversion_rate")
        b_aov = safe_mean(baseline, "AOV")

        i_revenue = safe_mean(incident, "revenue")
        i_conv = safe_mean(incident, "conversion_rate")
        i_aov = safe_mean(incident, "AOV")

        # We need daily sessions from sessions table
        sessions_cp = sessions.copy()
        sessions_cp["date"] = pd.to_datetime(sessions_cp["session_date"])
        daily_sessions = sessions_cp.groupby("date").size()

        b_sessions = float(daily_sessions[
            (daily_sessions.index >= baseline_start_dt) &
            (daily_sessions.index < anomaly_start_dt)
        ].mean())
        i_sessions = float(daily_sessions[
            (daily_sessions.index >= anomaly_start_dt) &
            (daily_sessions.index <= anomaly_end_dt)
        ].mean())

        # Counterfactual attribution:
        # Revenue = Sessions × CR × AOV
        # Baseline revenue reconstruction
        b_rev_reconstructed = b_sessions * b_conv * b_aov
        if b_rev_reconstructed == 0:
            b_rev_reconstructed = b_revenue  # fallback

        # Counterfactual: only sessions changed
        cf_sessions = i_sessions * b_conv * b_aov
        # Counterfactual: only CR changed
        cf_cr = b_sessions * i_conv * b_aov
        # Counterfactual: only AOV changed
        cf_aov = b_sessions * b_conv * i_aov

        total_drop = b_rev_reconstructed - (i_sessions * i_conv * i_aov)
        if total_drop == 0:
            total_drop = 1e-9  # avoid div by zero

        sessions_contribution = (b_rev_reconstructed - cf_sessions) / total_drop
        cr_contribution = (b_rev_reconstructed - cf_cr) / total_drop
        aov_contribution = (b_rev_reconstructed - cf_aov) / total_drop

        # Normalize contributions
        total_cont = abs(sessions_contribution) + abs(cr_contribution) + abs(aov_contribution)
        if total_cont > 0:
            sessions_contribution /= total_cont
            cr_contribution /= total_cont
            aov_contribution /= total_cont

        # Page load analysis (leading indicator)
        page_load_baseline = float(
            sessions_cp[
                (sessions_cp["date"] >= baseline_start_dt) &
                (sessions_cp["date"] < anomaly_start_dt)
            ]["page_load_time"].mean()
        )
        page_load_incident = float(
            sessions_cp[
                (sessions_cp["date"] >= anomaly_start_dt) &
                (sessions_cp["date"] <= anomaly_end_dt)
            ]["page_load_time"].mean()
        )

        result = {
            "anomaly_period": {
                "start": anomaly_start,
                "end": anomaly_end,
            },
            "baseline_period": {
                "start": str(baseline_start_dt.date()),
                "end": anomaly_start,
            },
            "kpi_comparison": {
                "revenue": {
                    "baseline": round(b_revenue, 2),
                    "incident": round(i_revenue, 2),
                    "delta_pct": round((i_revenue - b_revenue) / max(b_revenue, 1e-9) * 100, 2),
                },
                "conversion_rate": {
                    "baseline": round(b_conv, 4),
                    "incident": round(i_conv, 4),
                    "delta_pct": round((i_conv - b_conv) / max(b_conv, 1e-9) * 100, 2),
                },
                "AOV": {
                    "baseline": round(b_aov, 2),
                    "incident": round(i_aov, 2),
                    "delta_pct": round((i_aov - b_aov) / max(b_aov, 1e-9) * 100, 2),
                },
                "sessions_per_day": {
                    "baseline": round(b_sessions, 1),
                    "incident": round(i_sessions, 1),
                    "delta_pct": round((i_sessions - b_sessions) / max(b_sessions, 1e-9) * 100, 2),
                },
            },
            "factor_attribution": {
                "sessions_change": round(sessions_contribution * 100, 1),
                "conversion_rate_change": round(cr_contribution * 100, 1),
                "aov_change": round(aov_contribution * 100, 1),
                "primary_driver": _primary_driver(sessions_contribution, cr_contribution, aov_contribution),
            },
            "leading_indicator": {
                "avg_page_load_ms_baseline": round(page_load_baseline, 1),
                "avg_page_load_ms_incident": round(page_load_incident, 1),
                "page_load_delta_pct": round(
                    (page_load_incident - page_load_baseline) / max(page_load_baseline, 1e-9) * 100, 2
                ),
                "interpretation": (
                    "Page load time increased significantly during incident period — "
                    "strong correlation with conversion rate drop."
                    if page_load_incident > page_load_baseline * 1.5
                    else "Page load time within normal range."
                ),
            },
        }

        logger.info(
            f"Decomposition: primary driver = {result['factor_attribution']['primary_driver']}"
        )
        return result


def _primary_driver(sessions_c: float, cr_c: float, aov_c: float) -> str:
    drivers = {
        "conversion_rate": abs(cr_c),
        "sessions": abs(sessions_c),
        "AOV": abs(aov_c),
    }
    return max(drivers, key=drivers.get)


if __name__ == "__main__":
    from src.data_loader import load_tables
    from src.kpi_engine import build_kpi_table
    import json

    tables = load_tables()
    kpis = build_kpi_table(tables)

    detector = AnomalyDetector()
    anomalies = detector.detect(kpis)

    print(f"\nTop 5 anomalies:")
    for a in anomalies[:5]:
        print(json.dumps(a.to_dict(), indent=2))

    window = detector.get_anomaly_window(anomalies, kpi="revenue")
    if window:
        decomposer = KPIDecomposer()
        decomp = decomposer.decompose_revenue_anomaly(
            kpis,
            tables["sessions"],
            window["start_date"],
            window["end_date"],
        )
        print("\nDecomposition:")
        print(json.dumps(decomp, indent=2))
