"""
inventory_optimizer.py  (v2 — Operations Research Edition)
────────────────────────────────────────────────────────────
Provides three complementary inventory decision frameworks:

1. Safety Stock + Reorder Point  (classic service-level approach)
   – Uses forecast uncertainty (CI width as σ proxy)
   – Applies the z-score for the requested service confidence level

2. Economic Order Quantity (EOQ)  (Wilson 1913, still industry standard)
   – Balances ordering cost vs holding cost
   – Returns optimal order batch size

3. Newsvendor Model              (stochastic operations research)
   – Optimal order quantity when demand is uncertain and
     overage / underage costs are asymmetric
   – Critical ratio = Cu / (Cu + Co)

All three are blended into a single recommendation dict so the
dashboard can surface whichever is most relevant.
"""

import pandas as pd
import numpy as np
from scipy import stats


# ─── 1. Safety Stock + Reorder Point ─────────────────────────────────────────

def calculate_reorder_and_safety_stock(
    forecasted_df: pd.DataFrame,
    lead_time: int = 2,
    service_factor: float = 1.65,
) -> dict:
    """
    Classic safety stock / reorder point calculation.

    Safety Stock  = z × σ_demand × √lead_time
    Reorder Point = μ_demand_during_LT + Safety Stock

    σ_demand is estimated from the Prophet 95 % CI:
        CI_width ≈ 4σ  →  σ ≈ CI_width / 4
    """
    uncertainty = (forecasted_df['yhat_upper'] - forecasted_df['yhat_lower']).mean()
    sigma = uncertainty / 4  # approximate per-week σ

    avg_demand = forecasted_df['yhat'].tail(lead_time).mean()

    safety_stock = service_factor * sigma * np.sqrt(lead_time)
    reorder_point = (avg_demand * lead_time) + safety_stock

    return {
        'Reorder Point': max(1, round(reorder_point)),
        'Safety Stock':  max(1, round(safety_stock)),
        'Avg Weekly Demand': round(avg_demand, 2),
        'Demand Sigma': round(sigma, 2),
    }


# ─── 2. Economic Order Quantity (EOQ) ─────────────────────────────────────────

def calculate_eoq(
    annual_demand: float,
    ordering_cost: float = 25.0,   # $ per order (default assumption)
    holding_cost_rate: float = 0.20,  # 20 % of item value per year
    unit_price: float = 10.0,
) -> dict:
    """
    Wilson EOQ formula: Q* = √(2DS / H)
      D = annual demand units
      S = cost per order (setup/ordering cost)
      H = holding cost per unit per year = holding_cost_rate × unit_price

    Returns
    -------
    dict with:
        eoq           – optimal order quantity (units)
        annual_orders – how many orders per year at this batch size
        total_cost    – total annual inventory cost at EOQ
    """
    H = holding_cost_rate * unit_price
    if H <= 0 or annual_demand <= 0:
        return {'eoq': 0, 'annual_orders': 0, 'total_cost': 0}

    eoq = np.sqrt((2 * annual_demand * ordering_cost) / H)
    annual_orders = annual_demand / eoq
    total_cost = (annual_demand / eoq) * ordering_cost + (eoq / 2) * H

    return {
        'eoq': max(1, round(eoq)),
        'annual_orders': round(annual_orders, 1),
        'total_cost': round(total_cost, 2),
        'ordering_cost_pa': round((annual_demand / eoq) * ordering_cost, 2),
        'holding_cost_pa':  round((eoq / 2) * H, 2),
    }


# ─── 3. Newsvendor Model ──────────────────────────────────────────────────────

def newsvendor_order_quantity(
    avg_demand: float,
    sigma_demand: float,
    underage_cost: float,    # Cu – cost of stocking out (lost margin)
    overage_cost: float,     # Co – cost of overstock (holding + markdown)
) -> dict:
    """
    Single-period newsvendor model.

    Critical ratio  CR = Cu / (Cu + Co)
    Optimal quantity Q* = μ + σ × Φ⁻¹(CR)

    This is the theoretically optimal order quantity when you can only
    order once and demand is normally distributed.

    Returns
    -------
    dict with:
        critical_ratio     – the threshold service level implied by costs
        optimal_qty        – Q*
        expected_profit    – E[profit] at Q*
        expected_leftover  – E[unsold units]
        expected_stockout  – E[units short]
    """
    if sigma_demand <= 0 or avg_demand <= 0:
        return {
            'critical_ratio': 0.5,
            'optimal_qty': round(avg_demand),
            'expected_profit': 0,
            'expected_leftover': 0,
            'expected_stockout': 0,
        }

    cr = underage_cost / (underage_cost + overage_cost)
    z_cr = stats.norm.ppf(cr)
    q_star = avg_demand + z_cr * sigma_demand

    # Expected leftover  = σ × φ(z_cr) - avg_demand × (1 - CR) + q_star × (1-CR)
    # Simplified via L(z) – standard normal loss function
    phi_z = stats.norm.pdf(z_cr)
    L_z = phi_z - z_cr * (1 - cr)  # standard normal loss function at z_cr
    expected_stockout = sigma_demand * L_z
    expected_leftover = q_star - avg_demand + expected_stockout
    expected_profit = (
        underage_cost * (avg_demand - expected_stockout)
        - overage_cost * expected_leftover
    )

    return {
        'critical_ratio': round(cr, 3),
        'optimal_qty': max(1, round(q_star)),
        'expected_profit': round(expected_profit, 2),
        'expected_leftover': round(max(0, expected_leftover), 2),
        'expected_stockout': round(max(0, expected_stockout), 2),
    }


# ─── Master Recommendation ───────────────────────────────────────────────────

def get_inventory_recommendation(
    forecasted_df: pd.DataFrame,
    current_stock: int,
    unit_price: float = 10.0,
    lead_time: int = 2,
    service_factor: float = 1.65,
    ordering_cost: float = 25.0,
    holding_cost_rate: float = 0.20,
    margin_rate: float = 0.30,
) -> dict:
    """
    Master function: runs all three models and returns a unified
    recommendation with all supporting metrics for display.
    """
    # --- Core metrics ---
    base = calculate_reorder_and_safety_stock(forecasted_df, lead_time, service_factor)

    avg_weekly = base['Avg Weekly Demand']
    sigma = base['Demand Sigma']
    annual_demand = avg_weekly * 52

    # --- EOQ ---
    eoq_result = calculate_eoq(annual_demand, ordering_cost, holding_cost_rate, unit_price)

    # --- Newsvendor ---
    underage_cost = unit_price * margin_rate   # opportunity cost of a stockout
    overage_cost  = unit_price * holding_cost_rate / 52  # weekly holding cost
    nv_result = newsvendor_order_quantity(
        avg_demand=avg_weekly,
        sigma_demand=sigma,
        underage_cost=underage_cost,
        overage_cost=overage_cost,
    )

    # --- Days of cover ---
    daily_demand = avg_weekly / 7
    days_cover = round(current_stock / daily_demand) if daily_demand > 0 else 999

    # --- Status flag ---
    is_critical = current_stock <= base['Reorder Point']

    return {
        **base,
        'EOQ': eoq_result,
        'Newsvendor': nv_result,
        'Days of Cover': days_cover,
        'Is Critical': is_critical,
        'Current Stock': current_stock,
    }


# ─── Stock simulator (unchanged logic, documented) ───────────────────────────

def get_current_stock(item_title: str) -> int:
    """
    Deterministic pseudo-random stock level seeded by item title hash.
    Produces values in [5, 50) — intentionally overlapping with typical
    reorder points (≈20-30) to create a realistic mix of critical/healthy SKUs.
    """
    np.random.seed(abs(hash(item_title)) % (10 ** 8))
    return int(np.random.randint(5, 50))
