"""
anomaly_detection.py
────────────────────
Dual-method demand anomaly detection engine.
Methods:
  1. Modified Z-Score  (robust, outlier-resistant)
  2. IQR fence         (non-parametric, distribution-free)

Returns a scored DataFrame for every data point so the dashboard
can overlay anomaly flags directly on the forecast chart.
"""

import pandas as pd
import numpy as np
from typing import Tuple


def _modified_z_score(series: pd.Series) -> pd.Series:
    """Iglewicz & Hoaglin (1993) robust z-score via median absolute deviation."""
    median = series.median()
    mad = (series - median).abs().median()
    # scale factor 0.6745 converts MAD to σ estimate
    mad_score = 0.6745 * (series - median) / (mad + 1e-9)
    return mad_score.abs()


def _iqr_flags(series: pd.Series, k: float = 1.5) -> pd.Series:
    """Returns True for each point that lies outside [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)


def detect_anomalies(
    forecast_df: pd.DataFrame,
    z_threshold: float = 3.5,
    iqr_k: float = 1.5,
) -> pd.DataFrame:
    """
    Finds anomalous demand weeks using a two-vote consensus system.

    Parameters
    ----------
    forecast_df : DataFrame with columns ['ds', 'y', 'yhat', 'yhat_upper', 'yhat_lower']
    z_threshold : Modified z-score cut-off (default 3.5 per Iglewicz & Hoaglin)
    iqr_k       : IQR fence multiplier (default 1.5 = standard Tukey fence)

    Returns
    -------
    DataFrame with extra columns:
        residual        – actual – forecast
        z_score         – modified z-score of residuals
        iqr_flag        – IQR-based boolean flag
        z_flag          – z-score-based boolean flag
        is_anomaly      – True if BOTH methods agree (conservative consensus)
        severity        – 'High' / 'Medium' / 'Low' / 'Normal'
        anomaly_pct     – how far outside the 95 % CI the point sits (%)
    """
    df = forecast_df.copy()

    # Work only on rows that have actual observations
    actual_mask = df['y'].notna()
    residuals = df.loc[actual_mask, 'y'] - df.loc[actual_mask, 'yhat']

    df['residual'] = np.nan
    df.loc[actual_mask, 'residual'] = residuals

    df['z_score'] = np.nan
    df.loc[actual_mask, 'z_score'] = _modified_z_score(residuals)

    df['iqr_flag'] = False
    df.loc[actual_mask, 'iqr_flag'] = _iqr_flags(residuals, iqr_k)

    df['z_flag'] = df['z_score'] > z_threshold

    # Consensus: flag only if BOTH methods agree → fewer false positives
    df['is_anomaly'] = df['iqr_flag'] & df['z_flag']

    # Severity bucketing
    def _severity(row):
        if not row['is_anomaly']:
            return 'Normal'
        z = row['z_score']
        if z > 6:
            return 'High'
        elif z > 4:
            return 'Medium'
        return 'Low'

    df['severity'] = df.apply(_severity, axis=1)

    # How far outside CI (%) – useful for tooltip text
    ci_width = (df['yhat_upper'] - df['yhat_lower']).replace(0, np.nan)
    df['anomaly_pct'] = ((df['residual'].abs() / (ci_width / 2)) * 100).round(1)

    return df


def rolling_baseline_drift(
    forecast_df: pd.DataFrame,
    window: int = 4,
    drift_threshold: float = 0.20,
) -> pd.DataFrame:
    """
    Detects gradual demand regime shifts by comparing the rolling mean
    of actuals vs the rolling mean of the Prophet baseline.

    A 'drift' is flagged when the rolling gap exceeds `drift_threshold`
    fraction of the rolling forecast mean.

    Returns the forecast_df with added columns:
        rolling_actual      – rolling mean of actuals (window weeks)
        rolling_forecast    – rolling mean of yhat (window weeks)
        drift_ratio         – (rolling_actual - rolling_forecast) / rolling_forecast
        drift_flag          – True where |drift_ratio| > drift_threshold
    """
    df = forecast_df.copy()
    df['rolling_forecast'] = df['yhat'].rolling(window, min_periods=window).mean()

    actual_series = df['y'].copy()
    df['rolling_actual'] = actual_series.rolling(window, min_periods=window).mean()

    df['drift_ratio'] = (
        (df['rolling_actual'] - df['rolling_forecast'])
        / df['rolling_forecast'].replace(0, np.nan)
    )

    df['drift_flag'] = df['drift_ratio'].abs() > drift_threshold
    return df


def get_anomaly_summary(anomaly_df: pd.DataFrame) -> dict:
    """Returns a concise summary dict for display in the dashboard."""
    actual_rows = anomaly_df[anomaly_df['y'].notna()]
    n_obs = len(actual_rows)
    n_anomaly = anomaly_df['is_anomaly'].sum()

    high = (anomaly_df['severity'] == 'High').sum()
    medium = (anomaly_df['severity'] == 'Medium').sum()
    low_sev = (anomaly_df['severity'] == 'Low').sum()

    return {
        'total_observations': n_obs,
        'anomalies_detected': int(n_anomaly),
        'anomaly_rate_pct': round(n_anomaly / n_obs * 100, 1) if n_obs > 0 else 0,
        'high_severity': int(high),
        'medium_severity': int(medium),
        'low_severity': int(low_sev),
        'latest_anomaly_date': (
            anomaly_df[anomaly_df['is_anomaly']]['ds'].max()
            if n_anomaly > 0 else None
        ),
    }
