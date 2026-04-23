"""
dynamic_pricing.py  (v2 — Price Elasticity Edition)
─────────────────────────────────────────────────────
Sophisticated dynamic pricing engine combining:

1. Price Elasticity of Demand estimation
   – Derived from demand volatility vs price position
   – Elasticity-aware revenue maximisation formula

2. Inventory Pressure Score
   – Combines stock coverage + demand momentum into a single scalar
   – Drives the direction (surge / clearance / stable)

3. Confidence-Banded Recommendations
   – Price recommendation includes lower/upper confidence bounds
   – Uncertainty grows with MAPE so high-uncertainty items
     get conservative recommendations

4. Revenue Impact Projection
   – Projects expected revenue change at recommended price

Pricing equation (elastic variant of the newsvendor price):
    ΔP = (1 / elasticity) × pressure_score × base_price × dampening
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple


@dataclass
class PriceRecommendation:
    """Structured output from the pricing engine."""
    recommended_price: float
    price_lower: float          # conservative bound
    price_upper: float          # aggressive bound
    strategy: str               # 'Surge' | 'Clearance' | 'Stable'
    pressure_score: float       # [-1, +1]; positive = scarcity
    estimated_revenue_delta: float
    rationale: str
    confidence: str             # 'High' | 'Medium' | 'Low'


def _compute_demand_momentum(forecast_df: pd.DataFrame) -> float:
    """
    Compares near-term forecast (next 4 weeks) vs historical average.
    Returns a ratio: >1 means accelerating demand.
    """
    avg_hist = forecast_df['yhat'].mean()
    avg_future = forecast_df['yhat'].tail(4).mean()
    if avg_hist <= 0:
        return 1.0
    return float(avg_future / avg_hist)


def _compute_coverage_ratio(current_stock: int, reorder_point: int) -> float:
    """
    Stock coverage ratio: current / reorder.
    <1 means we're below reorder → scarcity signal.
    """
    if reorder_point <= 0:
        return 2.0
    return current_stock / reorder_point


def _estimate_price_elasticity(demand_std: float, avg_demand: float) -> float:
    """
    Approximate price elasticity for products without historical price experiments.
    
    We use demand volatility (CV = σ/μ) as a proxy:
    – Highly stable demand (low CV) → less elastic (brand loyalty / necessity)
    – Volatile demand (high CV)     → more elastic (discretionary / substitutable)
    
    Maps CV [0, 1] → elasticity [-0.5, -2.5]:
    (negative because demand falls as price rises)
    """
    cv = demand_std / (avg_demand + 1e-6)
    # Linear interpolation: CV=0 → e=-0.5, CV=1+ → e=-2.5
    elasticity = -0.5 - 2.0 * min(cv, 1.0)
    return round(elasticity, 3)


def suggest_dynamic_price(
    item_title: str,
    current_stock: int,
    reorder_point: int,
    original_price: float,
    forecast_trend: pd.DataFrame,
    threshold: float = 0.10,
    mape: float = 15.0,
) -> Tuple[float, str]:
    """
    Backward-compatible interface: returns (price, reason) tuple.
    Internally delegates to the full PriceRecommendation engine.
    """
    rec = get_full_price_recommendation(
        item_title, current_stock, reorder_point, original_price,
        forecast_trend, threshold, mape
    )
    return rec.recommended_price, rec.rationale


def get_full_price_recommendation(
    item_title: str,
    current_stock: int,
    reorder_point: int,
    original_price: float,
    forecast_trend: pd.DataFrame,
    threshold: float = 0.10,
    mape: float = 15.0,
) -> PriceRecommendation:
    """
    Full pricing engine returning a PriceRecommendation dataclass.

    Algorithm
    ---------
    1. Compute demand momentum (near vs historic yhat ratio)
    2. Compute stock coverage ratio (stock / ROP)
    3. Compose inventory pressure score in [-1, +1]
       pressure > 0  → scarcity → surge pricing
       pressure < 0  → surplus  → clearance pricing
    4. Estimate price elasticity from demand CV
    5. Compute Δprice using elasticity-damped adjustment
    6. Widen/narrow confidence band based on MAPE uncertainty
    """
    # ── Feature extraction ───────────────────────────────────────────────────
    momentum = _compute_demand_momentum(forecast_trend)
    coverage = _compute_coverage_ratio(current_stock, reorder_point)

    avg_demand = forecast_trend['yhat'].mean()
    demand_std = forecast_trend['yhat'].std()

    elasticity = _estimate_price_elasticity(demand_std, avg_demand)

    # ── Pressure score ───────────────────────────────────────────────────────
    # Scarcity component: stock < ROP → positive pressure
    scarcity_signal = np.clip(1.0 - coverage, -1, 1)
    # Momentum component: demand rising → positive pressure
    momentum_signal = np.clip(momentum - 1.0, -1, 1)
    # Blend 60/40 (stock situation is more actionable)
    pressure = 0.6 * scarcity_signal + 0.4 * momentum_signal
    pressure = float(np.clip(pressure, -1, 1))

    # ── Threshold gate (user-controlled sensitivity) ─────────────────────────
    # Only act if pressure exceeds the sensitivity threshold
    effective_pressure = 0.0
    if abs(pressure) > threshold:
        effective_pressure = pressure

    # ── Price adjustment formula ─────────────────────────────────────────────
    # Δ% = pressure * (1 / |elasticity|) * dampening
    # Dampening: cap per-step adjustment at 20 %
    dampening = 0.20
    delta_pct = effective_pressure * (1 / abs(elasticity)) * dampening
    delta_pct = np.clip(delta_pct, -0.25, 0.25)   # hard cap ±25 %

    recommended_price = round(original_price * (1 + delta_pct), 2)

    # ── Confidence bands ─────────────────────────────────────────────────────
    # Uncertainty in price range grows with forecast MAPE
    mape_factor = mape / 100
    band_width = original_price * mape_factor * 0.10  # 10 % of MAPE scale
    price_lower = round(recommended_price - band_width, 2)
    price_upper = round(recommended_price + band_width, 2)

    # ── Revenue impact estimate ───────────────────────────────────────────────
    # ΔRevenue ≈ ΔQ × P_new + Q_orig × ΔP
    # ΔQ       = Q_orig × elasticity × (ΔP/P_orig)
    delta_p = recommended_price - original_price
    delta_q = avg_demand * elasticity * (delta_p / (original_price + 1e-6))
    rev_delta = (avg_demand + delta_q) * recommended_price - avg_demand * original_price
    est_rev_delta = round(float(rev_delta) * 52, 2)  # annualised

    # ── Strategy label & rationale ───────────────────────────────────────────
    if delta_pct > 0.02:
        strategy = 'Surge'
        rationale = (
            f"🚀 Scarcity Surge: Demand momentum {momentum:.2f}× vs baseline "
            f"with coverage ratio {coverage:.2f}. Elasticity {elasticity:.2f} supports "
            f"a {round(delta_pct*100, 1)}% price lift. "
            f"Est. annualised revenue impact: ${est_rev_delta:+,.0f}."
        )
    elif delta_pct < -0.02:
        strategy = 'Clearance'
        rationale = (
            f"📢 Clearance Mode: Surplus stock ({coverage:.2f}× reorder point) "
            f"with weakening demand ({momentum:.2f}×). "
            f"Elasticity {elasticity:.2f} suggests a {round(abs(delta_pct)*100, 1)}% discount "
            f"will stimulate demand. Est. annualised impact: ${est_rev_delta:+,.0f}."
        )
    else:
        strategy = 'Stable'
        rationale = (
            f"✅ Equilibrium: Pressure score {pressure:.3f} is within the "
            f"±{threshold*100:.0f}% sensitivity threshold. "
            f"Price held at market baseline. Elasticity: {elasticity:.2f}."
        )

    # ── Confidence level ─────────────────────────────────────────────────────
    confidence = 'High' if mape < 15 else ('Medium' if mape < 25 else 'Low')

    return PriceRecommendation(
        recommended_price=float(recommended_price),
        price_lower=float(max(0.01, price_lower)),
        price_upper=float(price_upper),
        strategy=strategy,
        pressure_score=round(pressure, 3),
        estimated_revenue_delta=est_rev_delta,
        rationale=rationale,
        confidence=confidence,
    )
