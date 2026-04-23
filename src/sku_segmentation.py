"""
sku_segmentation.py
────────────────────
ABC-XYZ portfolio segmentation powered by K-Means clustering.

ABC  = revenue contribution (Pareto / cumulative revenue share)
  A  → top 70 % of revenue
  B  → next 20 %
  C  → bottom 10 %

XYZ  = demand variability (Coefficient of Variation on weekly demand)
  X  → CV < 0.25   – highly predictable
  Y  → CV < 0.50   – moderate variability
  Z  → CV ≥ 0.50   – unpredictable / intermittent

K-Means clusters on 3 features:
  • avg_weekly_demand   (velocity)
  • demand_std          (variability)
  • revenue_potential   (price × avg demand)

PCA projection down to 2D is returned for the scatter-plot visualisation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from typing import Tuple, Dict


# ─── ABC Classification ───────────────────────────────────────────────────────

def abc_classify(
    items_df: pd.DataFrame,
    revenue_col: str = 'revenue_potential',
    a_thresh: float = 0.70,
    b_thresh: float = 0.90,
) -> pd.DataFrame:
    """
    Adds an 'ABC' column based on cumulative revenue share (Pareto principle).

    Parameters
    ----------
    items_df     : DataFrame with at least a 'revenue_potential' column
    revenue_col  : Column used for sorting / cumulative sum
    a_thresh     : Cumulative revenue fraction that defines 'A' boundary
    b_thresh     : Cumulative revenue fraction that defines 'B' boundary

    Returns
    -------
    items_df with added 'ABC' column ('A', 'B', or 'C')
    """
    df = items_df.copy().sort_values(revenue_col, ascending=False)
    total = df[revenue_col].sum()
    df['cum_share'] = df[revenue_col].cumsum() / total
    df['ABC'] = 'C'
    df.loc[df['cum_share'] <= a_thresh + 1e-9, 'ABC'] = 'A'
    df.loc[(df['cum_share'] > a_thresh) & (df['cum_share'] <= b_thresh + 1e-9), 'ABC'] = 'B'
    return df.drop(columns=['cum_share'])


# ─── XYZ Classification ───────────────────────────────────────────────────────

def xyz_classify(
    items_df: pd.DataFrame,
    demand_col: str = 'avg_weekly_demand',
    std_col: str = 'demand_std',
    x_thresh: float = 0.25,
    y_thresh: float = 0.50,
) -> pd.DataFrame:
    """
    Adds an 'XYZ' column based on Coefficient of Variation (CV = σ / μ).
    """
    df = items_df.copy()
    df['cv'] = df[std_col] / df[demand_col].replace(0, np.nan)
    df['XYZ'] = 'Z'
    df.loc[df['cv'] < x_thresh, 'XYZ'] = 'X'
    df.loc[(df['cv'] >= x_thresh) & (df['cv'] < y_thresh), 'XYZ'] = 'Y'
    return df.drop(columns=['cv'])


# ─── K-Means Clustering ───────────────────────────────────────────────────────

def _optimal_k(X_scaled: np.ndarray, k_range=range(2, 7)) -> int:
    """
    Picks the best k using silhouette score (higher = better separation).
    Falls back to k=3 if the dataset is too small.
    """
    if X_scaled.shape[0] < max(k_range):
        return min(3, X_scaled.shape[0] - 1)

    best_k, best_score = 3, -1
    for k in k_range:
        if k >= X_scaled.shape[0]:
            break
        labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        if score > best_score:
            best_score, best_k = score, k
    return best_k


def cluster_skus(
    items_df: pd.DataFrame,
    features: list = None,
    n_clusters: int = None,
    auto_k: bool = True,
) -> Tuple[pd.DataFrame, float, int]:
    """
    Applies K-Means clustering and PCA 2-D projection.

    Parameters
    ----------
    items_df   : DataFrame from `build_segmentation_table()`
    features   : List of feature column names. Defaults to
                 ['avg_weekly_demand', 'demand_std', 'revenue_potential']
    n_clusters : Override k (ignored if auto_k=True)
    auto_k     : Whether to auto-select k via silhouette score

    Returns
    -------
    (df_out, silhouette_score, best_k)
    df_out has extra columns: cluster, pca_x, pca_y, cluster_label
    """
    if features is None:
        features = ['avg_weekly_demand', 'demand_std', 'revenue_potential']

    df = items_df.copy()
    feature_data = df[features].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feature_data)

    k = _optimal_k(X_scaled) if auto_k else (n_clusters or 3)
    k = max(2, min(k, len(df) - 1))

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    df['cluster'] = kmeans.fit_predict(X_scaled).astype(str)

    sil = silhouette_score(X_scaled, kmeans.labels_) if k > 1 else 0.0

    # PCA → 2-D for visualisation
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_scaled)
    df['pca_x'] = coords[:, 0]
    df['pca_y'] = coords[:, 1]

    # Human-readable cluster labels ranked by revenue potential
    cluster_rank = (
        df.groupby('cluster')['revenue_potential']
        .mean()
        .rank(ascending=False)
        .astype(int)
    )
    rank_labels = {str(c): f"Cluster {r}" for c, r in cluster_rank.items()}
    df['cluster_label'] = df['cluster'].map(rank_labels)

    return df, round(sil, 3), k


# ─── Master Builder ───────────────────────────────────────────────────────────

def build_segmentation_table(
    items: list,
    forecast_fn,
    get_stock_fn,
    prices_df: pd.DataFrame,
    lead_time: int = 2,
) -> pd.DataFrame:
    """
    High-level function: builds the full segmentation DataFrame
    by running forecasts and computing all required metrics.

    Parameters
    ----------
    items        : List of product titles (str)
    forecast_fn  : Callable → forecast DataFrame (from forecasting.py)
    get_stock_fn : Callable → int current stock
    prices_df    : DataFrame with columns ['title', 'price']
    lead_time    : Weeks used for velocity calculation

    Returns
    -------
    DataFrame ready for abc_classify → xyz_classify → cluster_skus pipeline
    """
    rows = []
    for item in items:
        try:
            fc = forecast_fn(item)
            stock = get_stock_fn(item)
            price_row = prices_df[prices_df['title'] == item]['price'].values
            price = float(price_row[0]) if len(price_row) > 0 else 10.0

            avg_d = fc['yhat'].mean()
            std_d = fc['yhat'].std()
            revenue = avg_d * price * 52  # annualised revenue estimate

            rows.append({
                'title': item,
                'avg_weekly_demand': round(avg_d, 2),
                'demand_std': round(std_d, 2),
                'current_stock': stock,
                'unit_price': price,
                'revenue_potential': round(revenue, 2),
            })
        except Exception:
            continue

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = abc_classify(df)
    df = xyz_classify(df)
    df['segment'] = df['ABC'] + df['XYZ']
    return df


# ─── Segment Descriptions ─────────────────────────────────────────────────────

SEGMENT_DESCRIPTIONS: Dict[str, str] = {
    'AX': '🏆 Star – High value, highly predictable. Prioritise availability.',
    'AY': '⚡ Workhorse – High value, moderate variability. Buffer stock recommended.',
    'AZ': '🔥 Problem Child – High value but erratic. Investigate root cause.',
    'BX': '📦 Reliable – Medium value, predictable. Standard reorder policy.',
    'BY': '📊 Stable – Medium value, moderate variability. Monitor seasonality.',
    'BZ': '⚠️ Volatile B – Medium value, unpredictable. Consider safety stock uplift.',
    'CX': '🧊 Slow Mover – Low value, predictable. Consolidate orders.',
    'CY': '📉 Marginal – Low value, moderate variability. Review necessity.',
    'CZ': '🗄️ Dead Stock Risk – Low value, erratic. Consider discontinuation.',
}
