"""
forecasting.py  (v2 — Ensemble Edition)
────────────────────────────────────────
Production-grade demand forecasting using a weighted ensemble of:
  1. Facebook Prophet  (trend + seasonality, handles missing data)
  2. Exponential Smoothing / Holt-Winters  (fast, reliable baseline)

The two forecasts are blended using inverse-MAPE weighting:
  weight_i = (1 / MAPE_i) / sum(1 / MAPE_j)

This means the more accurate model on historical data automatically
receives a higher weight — a classic model-selection technique used
in production ML pipelines.

Also exposes a lightweight in-memory cache so re-running the same
item in the same session doesn't re-train the models from scratch.
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
import functools

warnings.filterwarnings("ignore")

# Simple in-memory LRU-style cache (item title → forecast DataFrame)
_FORECAST_CACHE: dict = {}


# ─── MAPE helper ─────────────────────────────────────────────────────────────

def _mape(actual: pd.Series, predicted: pd.Series) -> float:
    mask = actual > 0
    if mask.sum() == 0:
        return 99.0
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


# ─── Individual model trainers ────────────────────────────────────────────────

def _prophet_forecast(item_df: pd.DataFrame, periods: int = 8) -> pd.DataFrame:
    """
    Trains Prophet and returns a merged forecast+actuals DataFrame.
    Prophet columns used downstream: ds, yhat, yhat_upper, yhat_lower, y
    """
    df = item_df.rename(columns={'week': 'ds', 'demand': 'y'}).copy()
    df['ds'] = pd.to_datetime(df['ds'])
    df['floor'] = 0.0

    model = Prophet(
        growth='linear',
        interval_width=0.95,
        seasonality_mode='additive',
        yearly_seasonality=True,
        weekly_seasonality=False,
        changepoint_prior_scale=0.05,   # regularise to avoid over-fitting
    )
    model.fit(df[['ds', 'y', 'floor']])

    future = model.make_future_dataframe(periods=periods, freq='W')
    future['floor'] = 0.0
    forecast = model.predict(future)

    merged = forecast[['ds', 'yhat', 'yhat_upper', 'yhat_lower',
                        'trend', 'yearly', 'additive_terms']].copy()
    merged = merged.merge(df[['ds', 'y']], on='ds', how='left')
    merged['yhat'] = merged['yhat'].clip(lower=0)
    merged['yhat_upper'] = merged['yhat_upper'].clip(lower=0)
    merged['yhat_lower'] = merged['yhat_lower'].clip(lower=0)
    return merged


def _hw_forecast(item_df: pd.DataFrame, periods: int = 8) -> pd.DataFrame:
    """
    Trains Holt-Winters (additive trend + additive seasonality) and
    returns a DataFrame with the same schema as _prophet_forecast.
    Seasonal period = 52 weeks (annual).
    """
    df = item_df.copy()
    df['week'] = pd.to_datetime(df['week'])
    y = df.set_index('week')['demand'].astype(float)

    # Need at least 2 full seasons for multiplicative; fall back to additive
    seasonal_periods = min(52, max(2, len(y) // 2))

    model = ExponentialSmoothing(
        y,
        trend='add',
        seasonal='add',
        seasonal_periods=seasonal_periods,
        initialization_method='estimated',
    )
    fit = model.fit(optimized=True, use_brute=False)

    future_idx = pd.date_range(
        start=y.index[-1] + pd.DateOffset(weeks=1),
        periods=periods,
        freq='W',
    )
    hw_pred = fit.forecast(periods)
    hw_in_sample = fit.fittedvalues

    # Combine in-sample fit + future forecast
    all_dates = y.index.tolist() + future_idx.tolist()
    all_yhat = hw_in_sample.tolist() + hw_pred.tolist()
    all_y = y.tolist() + [np.nan] * periods

    result = pd.DataFrame({
        'ds': all_dates,
        'yhat_hw': np.clip(all_yhat, 0, None),
        'y': all_y,
    })
    return result


# ─── Ensemble ────────────────────────────────────────────────────────────────

def forecast_demand(
    item_title: str,
    input_csv: str = 'data/demand_data.csv',
    periods: int = 8,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Runs the full ensemble pipeline for one SKU.

    Returns a DataFrame with columns:
        ds, y, yhat, yhat_upper, yhat_lower,
        yhat_prophet, yhat_hw,
        prophet_weight, hw_weight,
        trend, yearly, additive_terms   (from Prophet decomposition)

    Caches results in _FORECAST_CACHE by item_title.
    """
    cache_key = f"{item_title}::{periods}"
    if use_cache and cache_key in _FORECAST_CACHE:
        return _FORECAST_CACHE[cache_key]

    # ── Load item data ───────────────────────────────────────────────────────
    df = pd.read_csv(input_csv)
    item_df = df[df['title'] == item_title][['week', 'demand']].copy()
    item_df['demand'] = item_df['demand'].clip(lower=0)

    # ── Train models ─────────────────────────────────────────────────────────
    prophet_df = _prophet_forecast(item_df, periods)
    hw_df = _hw_forecast(item_df, periods)

    # ── Compute weights from in-sample MAPE ──────────────────────────────────
    in_sample = prophet_df.dropna(subset=['y'])

    prophet_mape = _mape(in_sample['y'], in_sample['yhat'])
    hw_in = hw_df[hw_df['y'].notna()].copy()
    merged_hw = in_sample[['ds', 'y']].merge(hw_df[['ds', 'yhat_hw']], on='ds', how='left')
    hw_mape = _mape(merged_hw['y'], merged_hw['yhat_hw'])

    # Inverse-MAPE weighting: better model gets higher weight
    inv_p = 1 / (prophet_mape + 1e-6)
    inv_hw = 1 / (hw_mape + 1e-6)
    total = inv_p + inv_hw
    w_prophet = inv_p / total
    w_hw = inv_hw / total

    # ── Merge and blend ───────────────────────────────────────────────────────
    ensemble = prophet_df.merge(hw_df[['ds', 'yhat_hw']], on='ds', how='left')
    ensemble['yhat_hw'] = ensemble['yhat_hw'].clip(lower=0)
    ensemble.rename(columns={'yhat': 'yhat_prophet'}, inplace=True)

    ensemble['yhat'] = (
        w_prophet * ensemble['yhat_prophet'] + w_hw * ensemble['yhat_hw']
    ).clip(lower=0)

    # Blend the confidence interval too (prophet has it; widen by hw residual std)
    hw_residual_std = (merged_hw['y'] - merged_hw['yhat_hw']).std()
    ensemble['yhat_upper'] = (ensemble['yhat_upper'] + hw_residual_std * w_hw).clip(lower=0)
    ensemble['yhat_lower'] = (ensemble['yhat_lower'] - hw_residual_std * w_hw).clip(lower=0)

    ensemble['prophet_weight'] = round(w_prophet, 3)
    ensemble['hw_weight'] = round(w_hw, 3)

    _FORECAST_CACHE[cache_key] = ensemble
    return ensemble


def clear_cache():
    """Clears the in-memory forecast cache (useful for testing)."""
    _FORECAST_CACHE.clear()
