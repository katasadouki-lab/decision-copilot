"""
Data Layer — Synthetic enterprise dataset generator.

Design decisions:
- Seed-controlled randomness → reproducible experiments.
- Causal injection layer → simulates realistic business cause-effect chains
  (slow pages → lower conversion, churn spike → LTV drop, etc.).
- All tables follow a strict relational schema so the KPI engine can run
  pure SQL-style pandas operations on them.
- Data is persisted to data/processed/ so downstream modules don't re-generate.
"""

from __future__ import annotations

import os
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from loguru import logger

# ── Project paths ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"


# ── Schema contracts (pydantic-style dataclasses for documentation) ───────────

@dataclass
class DataConfig:
    """Controls dataset size and causal injection parameters."""
    n_users: int = 2_000
    n_days: int = 180          # 6 months of daily data
    seed: int = 42
    start_date: str = "2024-01-01"

    # Causal injection: which day-range to inject the "bad event"
    incident_start_day: int = 120   # day index where incident begins
    incident_end_day: int = 145     # day index where incident ends

    # Thresholds
    page_load_slow_threshold_ms: float = 3000.0   # above this → conversion drops
    churn_spike_factor: float = 2.5               # churn multiplier during incident
    cac_spike_factor: float = 1.8                 # CAC multiplier during incident


# ── Generator ─────────────────────────────────────────────────────────────────

class DataGenerator:
    """
    Generates all enterprise tables with injected causal anomalies.

    The injected incident simulates:
      - A slow page-load regression (e.g. after a bad deployment)
      - Which causes conversion_rate to drop
      - Which causes revenue to drop
      - Which causes churn to increase (users frustrated)
      - Which causes LTV to drop and CAC to spike

    This is the DATA TRUTH we want our analytics engine to *discover*.
    """

    def __init__(self, config: DataConfig = DataConfig()):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.dates = pd.date_range(
            start=config.start_date, periods=config.n_days, freq="D"
        )
        # Clamp incident window to available days
        self.cfg.incident_start_day = min(config.incident_start_day, config.n_days - 10)
        self.cfg.incident_end_day = min(config.incident_end_day, config.n_days)
        self._incident_mask = self._build_incident_mask()

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _build_incident_mask(self) -> np.ndarray:
        """Boolean mask: True on days inside the incident window."""
        mask = np.zeros(self.cfg.n_days, dtype=bool)
        mask[self.cfg.incident_start_day : self.cfg.incident_end_day] = True
        return mask

    # ── Table generators ─────────────────────────────────────────────────────

    def generate_users(self) -> pd.DataFrame:
        """
        users(user_id, segment, region, signup_date)

        Segments: premium / standard / trial
        Regions: Île-de-France / PACA / Bretagne / Nouvelle-Aquitaine
        """
        n = self.cfg.n_users
        segments = self.rng.choice(
            ["premium", "standard", "trial"], size=n, p=[0.2, 0.5, 0.3]
        )
        regions = self.rng.choice(
            ["Île-de-France", "PACA", "Bretagne", "Nouvelle-Aquitaine"],
            size=n,
            p=[0.45, 0.25, 0.15, 0.15],
        )
        signup_offsets = self.rng.integers(0, self.cfg.n_days, size=n)
        signup_dates = [
            (datetime.strptime(self.cfg.start_date, "%Y-%m-%d") - timedelta(days=int(d))).date()
            for d in signup_offsets
        ]
        return pd.DataFrame(
            {
                "user_id": [f"U{i:05d}" for i in range(n)],
                "segment": segments,
                "region": regions,
                "signup_date": signup_dates,
            }
        )

    def generate_sessions(self, users: pd.DataFrame) -> pd.DataFrame:
        """
        sessions(session_id, user_id, device, page_load_time, session_date)

        Causal injection:
          During the incident window, page_load_time spikes from ~1200ms to ~4500ms.
          This is the ROOT CAUSE of the revenue drop.
        """
        rows = []
        session_counter = 0

        for day_idx, date in enumerate(self.dates):
            # ~40-80 sessions per day depending on weekday
            n_sessions = self.rng.integers(50, 120)
            user_ids = self.rng.choice(users["user_id"].values, size=n_sessions)
            devices = self.rng.choice(
                ["mobile", "desktop", "tablet"], size=n_sessions, p=[0.55, 0.35, 0.10]
            )

            # Causal injection: slow page load during incident
            if self._incident_mask[day_idx]:
                base_load = self.rng.normal(4500, 800, size=n_sessions)
            else:
                base_load = self.rng.normal(1200, 300, size=n_sessions)

            page_load_times = np.clip(base_load, 200, 12000)

            for i in range(n_sessions):
                rows.append(
                    {
                        "session_id": f"S{session_counter:07d}",
                        "user_id": user_ids[i],
                        "device": devices[i],
                        "page_load_time": round(float(page_load_times[i]), 1),
                        "session_date": date.date(),
                    }
                )
                session_counter += 1

        return pd.DataFrame(rows)

    def generate_orders(self, sessions: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
        """
        orders(order_id, user_id, product_id, revenue, timestamp)

        Causal injection:
          During the incident, conversion probability drops from ~18% to ~6%
          because slow pages frustrate users. Premium users are slightly
          more resilient but still affected.
        """
        user_segment = users.set_index("user_id")["segment"].to_dict()
        rows = []
        order_counter = 0

        for day_idx, date in enumerate(self.dates):
            day_sessions = sessions[sessions["session_date"] == date.date()]

            for _, sess in day_sessions.iterrows():
                segment = user_segment.get(sess["user_id"], "standard")

                # Base conversion probability
                if segment == "premium":
                    base_prob = 0.28
                elif segment == "standard":
                    base_prob = 0.18
                else:
                    base_prob = 0.08

                # Causal effect: slow page → lower conversion
                if self._incident_mask[day_idx]:
                    conversion_prob = base_prob * 0.35  # -65% conversion
                else:
                    conversion_prob = base_prob

                if self.rng.random() < conversion_prob:
                    # AOV varies by segment
                    if segment == "premium":
                        aov = self.rng.normal(120, 30)
                    elif segment == "standard":
                        aov = self.rng.normal(65, 20)
                    else:
                        aov = self.rng.normal(35, 10)

                    rows.append(
                        {
                            "order_id": f"O{order_counter:08d}",
                            "user_id": sess["user_id"],
                            "product_id": f"P{self.rng.integers(1, 50):03d}",
                            "revenue": round(max(float(aov), 5.0), 2),
                            "timestamp": date,
                        }
                    )
                    order_counter += 1

        return pd.DataFrame(rows)

    def generate_marketing(self) -> pd.DataFrame:
        """
        marketing(channel, campaign, cost, impressions, clicks, date)

        During the incident, marketing keeps spending (CAC spikes because
        fewer users convert despite same ad spend — classic efficiency trap).
        """
        channels = ["google_ads", "meta", "email", "organic", "influencer"]
        rows = []

        for day_idx, date in enumerate(self.dates):
            for channel in channels:
                base_cost = {
                    "google_ads": 800,
                    "meta": 600,
                    "email": 50,
                    "organic": 0,
                    "influencer": 200,
                }[channel]

                # Slight increase during incident (team tries to compensate)
                if self._incident_mask[day_idx] and channel in ["google_ads", "meta"]:
                    cost_multiplier = self.cfg.cac_spike_factor * 0.6
                else:
                    cost_multiplier = 1.0

                cost = max(0.0, float(self.rng.normal(base_cost * cost_multiplier, base_cost * 0.1)))
                impressions = int(self.rng.normal(cost * 8, cost * 0.5)) if cost > 0 else 0
                clicks = int(impressions * self.rng.uniform(0.02, 0.05)) if impressions > 0 else 0

                rows.append(
                    {
                        "channel": channel,
                        "campaign": f"camp_{channel}_{date.strftime('%Y%m')}",
                        "cost": round(cost, 2),
                        "impressions": max(0, impressions),
                        "clicks": max(0, clicks),
                        "date": date.date(),
                    }
                )

        return pd.DataFrame(rows)

    # ── Main entry point ──────────────────────────────────────────────────────

    def generate_all(self, save: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Generate all tables, optionally persist to parquet.

        Returns a dict keyed by table name for easy downstream access.
        Parquet is preferred over CSV: typed, compressed, fast.
        """
        logger.info("Generating users…")
        users = self.generate_users()

        logger.info("Generating sessions…")
        sessions = self.generate_sessions(users)

        logger.info("Generating orders…")
        orders = self.generate_orders(sessions, users)

        logger.info("Generating marketing…")
        marketing = self.generate_marketing()

        tables = {
            "users": users,
            "sessions": sessions,
            "orders": orders,
            "marketing": marketing,
        }

        if save:
            DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
            for name, df in tables.items():
                path = DATA_PROCESSED / f"{name}.parquet"
                df.to_parquet(path, index=False)
                logger.info(f"Saved {name} → {path}  ({len(df):,} rows)")

            # Save incident metadata for reference
            meta = {
                "incident_start_day": self.cfg.incident_start_day,
                "incident_end_day": self.cfg.incident_end_day,
                "incident_start_date": str(self.dates[self.cfg.incident_start_day].date()),
                "incident_end_date": str(self.dates[self.cfg.incident_end_day - 1].date()),
                "ground_truth_root_cause": "page_load_time_regression",
                "causal_chain": [
                    "bad_deployment → page_load_time↑",
                    "page_load_time↑ → conversion_rate↓",
                    "conversion_rate↓ → revenue↓",
                    "revenue↓ + frustrated_users → churn↑",
                    "churn↑ → LTV↓",
                    "same_ad_spend + fewer_conversions → CAC↑",
                ],
            }
            with open(DATA_PROCESSED / "incident_metadata.json", "w") as f:
                json.dump(meta, f, indent=2)
            logger.info("Saved incident metadata.")

        return tables


def load_tables() -> Dict[str, pd.DataFrame]:
    """
    Load persisted parquet tables, generating them if not present.
    This is the single entry point for all downstream modules.
    """
    required = ["users", "sessions", "orders", "marketing"]
    all_present = all((DATA_PROCESSED / f"{t}.parquet").exists() for t in required)

    if not all_present:
        logger.info("Processed data not found. Generating…")
        generator = DataGenerator()
        return generator.generate_all(save=True)

    tables = {}
    for name in required:
        tables[name] = pd.read_parquet(DATA_PROCESSED / f"{name}.parquet")
        logger.info(f"Loaded {name}: {len(tables[name]):,} rows")
    return tables


# ── CLI entrypoint ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import typer

    app = typer.Typer()

    @app.command()
    def generate(force: bool = False):
        """Generate synthetic datasets."""
        if force:
            for f in DATA_PROCESSED.glob("*.parquet"):
                f.unlink()
        tables = load_tables()
        for name, df in tables.items():
            print(f"{name}: {df.shape}  |  columns: {list(df.columns)}")

    app()
