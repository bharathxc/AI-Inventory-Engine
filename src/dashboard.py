import streamlit as st
import os
import pathlib

# Resolve paths relative to this file so the app works from any CWD
_SRC_DIR  = pathlib.Path(__file__).parent
_DATA_DIR = _SRC_DIR.parent / "data"
RAW_CSV    = str(_DATA_DIR / "raw_data.csv")
DEMAND_CSV = str(_DATA_DIR / "demand_data.csv")
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from forecasting import forecast_demand
from inventory_optimizer import (
    calculate_reorder_and_safety_stock,
    get_current_stock,
    calculate_eoq,
    newsvendor_order_quantity,
    get_inventory_recommendation,
)
from dynamic_pricing import suggest_dynamic_price, get_full_price_recommendation
from negotiation_agent import draft_negotiation_email, send_negotiation_email
from ai_advisor import get_strategic_advice
from anomaly_detection import detect_anomalies, rolling_baseline_drift, get_anomaly_summary
from sku_segmentation import (
    build_segmentation_table,
    cluster_skus,
    SEGMENT_DESCRIPTIONS,
)

# ─────────────────────────────────────────────────────────────────────────────
# Theme & Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Warehouse AI Engine",
    layout="wide",
    page_icon="📦",
    initial_sidebar_state="expanded",
)

# Premium dark glassmorphism CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Dark gradient background */
.stApp {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%);
    color: #e6edf3;
}

/* Glassmorphism metric cards */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 16px !important;
    backdrop-filter: blur(8px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(99,110,250,0.2);
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: rgba(13,17,23,0.95);
    border-right: 1px solid rgba(255,255,255,0.06);
}

/* Tab styling */
[data-testid="stTabs"] button {
    font-weight: 500;
    font-size: 0.875rem;
    letter-spacing: 0.02em;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #7c6aff;
    border-bottom-color: #7c6aff !important;
}

/* Info/warning/error boxes */
[data-testid="stAlert"] {
    border-radius: 10px;
    border-left-width: 3px;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}

/* Buttons */
.stButton > button {
    border-radius: 8px;
    font-weight: 500;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(99,110,250,0.3);
}

/* Title gradient */
.hero-title {
    color: #e6edf3;
    font-size: 5rem !important;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    padding-bottom: 10px;
}
.hero-subtitle {
    color: #8b949e;
    font-size: 0.95rem;
    margin-top: 4px;
}
.kpi-badge {
    display: inline-block;
    background: rgba(124,106,255,0.15);
    border: 1px solid rgba(124,106,255,0.3);
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.78rem;
    color: #a78bfa;
    margin-right: 8px;
    font-weight: 500;
}
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #e6edf3;
    border-left: 3px solid #7c6aff;
    padding-left: 10px;
    margin: 1rem 0 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Hero Header
# ─────────────────────────────────────────────────────────────────────────────
col_logo, col_title = st.columns([1, 11])
with col_title:
    st.markdown('<h1 class="hero-title">📦 Warehouse AI Engine</h1>', unsafe_allow_html=True)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar Controls
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.markdown("## ⚙️ Supply Chain Parameters")
st.sidebar.caption("Recalibrates Bayesian safety buffers in real-time.")

sim_lead_time = st.sidebar.slider("Supplier Lead Time (Weeks)", 1, 6, 2)
sim_service_level = st.sidebar.select_slider(
    "Service Level (Confidence)",
    options=[0.80, 0.90, 0.95, 0.99],
    value=0.95,
)
pricing_threshold = st.sidebar.slider(
    "Pricing Sensitivity Threshold",
    min_value=0.05, max_value=0.30, value=0.10, step=0.05,
    help="How much demand must shift before dynamic pricing triggers.",
)
ordering_cost = st.sidebar.number_input(
    "Ordering Cost per PO ($)", min_value=5.0, max_value=200.0, value=25.0, step=5.0,
    help="Fixed cost every time you place a purchase order — used in EOQ.",
)
holding_rate = st.sidebar.slider(
    "Annual Holding Cost Rate (%)", min_value=10, max_value=40, value=20, step=5,
    help="% of item value to hold one unit for a year (storage, capital, shrinkage).",
) / 100.0

st.sidebar.divider()
st.sidebar.markdown("## 📧 Vendor Settings")
vendor_email = st.sidebar.text_input("Default Vendor Email", value="vendor@supplier.com")

service_map = {0.80: 0.84, 0.90: 1.28, 0.95: 1.65, 0.99: 2.33}
z_score = service_map[sim_service_level]

# ─────────────────────────────────────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────────────────────────────────────
try:
    df = pd.read_csv(DEMAND_CSV)
    items = df['title'].unique()
    raw_data = pd.read_csv(RAW_CSV)
except FileNotFoundError:
    st.error(f"Data files not found. Looking in: {_DATA_DIR}. Ensure 'raw_data.csv' and 'demand_data.csv' exist there.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Helper: MAPE
# ─────────────────────────────────────────────────────────────────────────────
def compute_mape(forecast_df: pd.DataFrame) -> float:
    actuals = forecast_df.dropna(subset=['y'])
    actuals = actuals[actuals['y'] > 0]
    if actuals.empty:
        return 15.0
    return round(float(np.mean(np.abs((actuals['y'] - actuals['yhat']) / actuals['y'])) * 100), 2)

# ─────────────────────────────────────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────────────────────────────────────
for key, default in [
    ('audit_df', None),
    ('critical_items', []),
    ('email_sent', {}),
    ('seg_df', None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Single Item Deep Dive",
    "📋 Global Risk Leaderboard",
    "🧩 Portfolio Intelligence",
    "🔬 Demand Lab",
    "📧 Vendor Negotiation",
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Item Deep Dive
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    item = st.selectbox("Select Product to Analyse", items, key="tab1_item")

    if st.button("🚀 Run Full AI Analysis", type="primary"):
        with st.spinner("Running Prophet + Holt-Winters ensemble forecast…"):
            forecast = forecast_demand(item, input_csv=DEMAND_CSV)

        mape = compute_mape(forecast)
        w_p = forecast['prophet_weight'].iloc[0]
        w_hw = forecast['hw_weight'].iloc[0]

        # ── Ensemble weights badge ────────────────────────────────────────
        st.markdown(
            f'<p style="color:#8b949e;font-size:0.82rem;">'
            f'Ensemble weights — Prophet: <b style="color:#7c6aff">{w_p:.0%}</b> '
            f'| Holt-Winters: <b style="color:#60a5fa">{w_hw:.0%}</b> '
            f'(auto-calibrated by inverse-MAPE weighting)</p>',
            unsafe_allow_html=True,
        )

        # ── Anomaly detection ─────────────────────────────────────────────
        anomaly_df = detect_anomalies(forecast)
        drift_df = rolling_baseline_drift(forecast)
        anomaly_summary = get_anomaly_summary(anomaly_df)

        # ── Inventory & pricing ───────────────────────────────────────────
        result = calculate_reorder_and_safety_stock(forecast, lead_time=sim_lead_time, service_factor=z_score)
        current_inventory = get_current_stock(item)
        try:
            original_price = float(raw_data[raw_data['title'] == item]['price'].values[0])
        except Exception:
            original_price = 19.99

        rec = get_full_price_recommendation(
            item, current_inventory, result['Reorder Point'],
            original_price, forecast, threshold=pricing_threshold, mape=mape,
        )
        eoq_res = calculate_eoq(
            result['Avg Weekly Demand'] * 52,
            ordering_cost, holding_rate, original_price,
        )
        nv_res = newsvendor_order_quantity(
            avg_demand=result['Avg Weekly Demand'],
            sigma_demand=result['Demand Sigma'],
            underage_cost=original_price * 0.30,
            overage_cost=original_price * holding_rate / 52,
        )

        avg_weekly_demand = forecast['yhat'].mean()
        days_cover = round(current_inventory / (avg_weekly_demand / 7)) if avg_weekly_demand > 0 else 0
        is_critical = current_inventory <= result['Reorder Point']

        # ─────────────────────────────────────────────────────────────────
        # SECTION A: Forecast Chart with Anomaly Overlay
        # ─────────────────────────────────────────────────────────────────
        st.markdown('<p class="section-header">📈 Demand Forecast — Ensemble Model</p>', unsafe_allow_html=True)

        fig = go.Figure()

        # Confidence band
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast['ds'], forecast['ds'][::-1]]),
            y=pd.concat([forecast['yhat_upper'], forecast['yhat_lower'][::-1]]),
            fill='toself', fillcolor='rgba(124,106,255,0.10)',
            line=dict(color='rgba(0,0,0,0)'),
            hoverinfo="skip", name="95% CI Band",
        ))

        # Actuals
        if 'y' in forecast.columns:
            normal_points = anomaly_df[~anomaly_df['is_anomaly'] & anomaly_df['y'].notna()]
            anomaly_points = anomaly_df[anomaly_df['is_anomaly']]

            fig.add_trace(go.Scatter(
                x=normal_points['ds'], y=normal_points['y'],
                name="Actual Sales", mode='markers',
                marker=dict(color='#00CC96', size=5, opacity=0.8),
            ))
            if not anomaly_points.empty:
                fig.add_trace(go.Scatter(
                    x=anomaly_points['ds'], y=anomaly_points['y'],
                    name=f"⚠️ Anomaly ({len(anomaly_points)})",
                    mode='markers',
                    marker=dict(color='#FF6B6B', size=12, symbol='x',
                                line=dict(color='#FF0000', width=2)),
                    customdata=anomaly_points[['severity', 'anomaly_pct']].values,
                    hovertemplate=(
                        "<b>%{x|%b %d %Y}</b><br>"
                        "Actual: %{y:.1f}<br>"
                        "Severity: %{customdata[0]}<br>"
                        "CI Breach: %{customdata[1]:.0f}%<extra></extra>"
                    ),
                ))

        # Ensemble forecast
        fig.add_trace(go.Scatter(
            x=forecast['ds'], y=forecast['yhat'],
            name="Ensemble Forecast", line=dict(color='#7c6aff', width=2.5),
        ))

        # Prophet component
        fig.add_trace(go.Scatter(
            x=forecast['ds'], y=forecast['yhat_prophet'],
            name="Prophet", line=dict(color='#60a5fa', width=1, dash='dot'),
            visible='legendonly',
        ))

        # HW component
        fig.add_trace(go.Scatter(
            x=forecast['ds'], y=forecast['yhat_hw'],
            name="Holt-Winters", line=dict(color='#f59e0b', width=1, dash='dot'),
            visible='legendonly',
        ))

        fig.add_hline(y=result['Reorder Point'], line_dash="dash", line_color="#FF6B6B",
                      annotation_text=f"Reorder Point: {result['Reorder Point']}")
        fig.add_hline(y=current_inventory, line_dash="dot", line_color="#FFD700",
                      annotation_text=f"Current Stock: {current_inventory}")

        fig.update_layout(
            template="plotly_dark", height=430,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            yaxis_title="Units", xaxis_title="Week",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ─────────────────────────────────────────────────────────────────
        # SECTION B: KPI Metrics Row
        # ─────────────────────────────────────────────────────────────────
        st.markdown('<p class="section-header">📊 Inventory Health Metrics</p>', unsafe_allow_html=True)
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Current Stock", current_inventory,
                  delta=f"{current_inventory - result['Reorder Point']} vs ROP",
                  delta_color="inverse")
        m2.metric("Reorder Point", result['Reorder Point'])
        m3.metric("Safety Stock", result['Safety Stock'])
        m4.metric("EOQ (Optimal Batch)", eoq_res['eoq'],
                  help="Wilson EOQ — minimises ordering + holding costs")
        m5.metric("Days of Cover", f"{days_cover}d",
                  delta="⚠️ Critical" if days_cover < 7 else ("Low" if days_cover < 14 else "Healthy"),
                  delta_color="inverse" if days_cover < 7 else ("off" if days_cover < 14 else "normal"))
        m6.metric("Forecast MAPE", f"{mape}%",
                  delta="High uncertainty" if mape > 20 else "Good accuracy",
                  delta_color="inverse" if mape > 20 else "normal")

        # ─────────────────────────────────────────────────────────────────
        # SECTION C: OR Decision Models
        # ─────────────────────────────────────────────────────────────────
        st.markdown('<p class="section-header">🔢 Operations Research Decision Models</p>', unsafe_allow_html=True)
        or1, or2, or3 = st.columns(3)

        with or1:
            st.markdown("**📦 Safety Stock Model**")
            st.markdown(f"""
| Metric | Value |
|--------|-------|
| Avg Weekly Demand | {result['Avg Weekly Demand']} units |
| Demand Sigma (σ) | {result['Demand Sigma']} |
| Safety Stock | **{result['Safety Stock']} units** |
| Reorder Point | **{result['Reorder Point']} units** |
""")

        with or2:
            st.markdown("**📐 Economic Order Quantity (EOQ)**")
            st.markdown(f"""
| Metric | Value |
|--------|-------|
| Optimal Batch | **{eoq_res['eoq']} units** |
| Orders / Year | {eoq_res['annual_orders']} |
| Ordering Cost p.a. | ${eoq_res['ordering_cost_pa']:,.2f} |
| Holding Cost p.a. | ${eoq_res['holding_cost_pa']:,.2f} |
| Total Min Cost | **${eoq_res['total_cost']:,.2f}** |
""")

        with or3:
            st.markdown("**🎲 Newsvendor Optimal Qty**")
            st.markdown(f"""
| Metric | Value |
|--------|-------|
| Critical Ratio | {nv_res['critical_ratio']} |
| Optimal Order | **{nv_res['optimal_qty']} units** |
| Exp. Stockout | {nv_res['expected_stockout']} units |
| Exp. Leftover | {nv_res['expected_leftover']} units |
""")

        # ─────────────────────────────────────────────────────────────────
        # SECTION D: Dynamic Pricing
        # ─────────────────────────────────────────────────────────────────
        st.markdown('<p class="section-header">💰 AI Dynamic Pricing Engine</p>', unsafe_allow_html=True)
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Base Price", f"${original_price:.2f}")
        p2.metric("AI Recommended", f"${rec.recommended_price:.2f}",
                  delta=f"${rec.recommended_price - original_price:+.2f}")
        p3.metric("Range", f"${rec.price_lower:.2f} – ${rec.price_upper:.2f}",
                  help="Confidence band based on forecast MAPE")
        p4.metric("Strategy", rec.strategy)
        p5.metric("Confidence", rec.confidence,
                  delta=f"Pressure: {rec.pressure_score:+.2f}",
                  delta_color="normal" if rec.pressure_score >= 0 else "inverse")

        st.info(f"**Pricing Rationale:** {rec.rationale}")

        # ─────────────────────────────────────────────────────────────────
        # SECTION E: AI Strategic Advisor
        # ─────────────────────────────────────────────────────────────────
        st.markdown('<p class="section-header">🤖 AI Strategic Advisor (Llama 3)</p>', unsafe_allow_html=True)
        with st.spinner("Connecting to Llama 3 via Ollama…"):
            risk_val = 85 if is_critical else 15
            advice = get_strategic_advice(item, current_inventory, result['Reorder Point'],
                                          mape=mape, risk_level=risk_val)
        st.info(f"**Consultant Note:** {advice}")

        # ─────────────────────────────────────────────────────────────────
        # SECTION F: Stockout Alert or Health Banner
        # ─────────────────────────────────────────────────────────────────
        if is_critical:
            st.divider()
            shortfall = result['Reorder Point'] - current_inventory
            rev_risk = round(shortfall * original_price, 2)
            col_alert, col_action = st.columns([2, 1])
            with col_alert:
                st.error(
                    f"**🚨 {item}** is in CRITICAL condition.\n\n"
                    f"- Shortfall: **{shortfall} units** | Revenue at Risk: **${rev_risk}**\n"
                    f"- EOQ recommends ordering **{eoq_res['eoq']} units** per batch\n"
                    f"- Days of Cover Remaining: **{days_cover} days**"
                )
            with col_action:
                st.info("Go to the **📧 Vendor Negotiation** tab to auto-draft a restock email.")
                if st.button("📧 Open Negotiation Center", type="primary"):
                    st.session_state['negotiation_preselect'] = item
                    st.rerun()
        else:
            weeks_of_cover = round(days_cover / 7, 1)
            st.success(f"### ✅ Optimal Stock Levels\nCurrent inventory covers **{weeks_of_cover} weeks** of forecast demand.")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — Global Risk Leaderboard
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("## 🌐 Warehouse-Wide Risk Audit")
    st.caption("Runs forecasts across the top 20 SKUs, ranks by revenue at risk.")

    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        run_audit = st.button("🔍 Run Full Warehouse Audit", type="primary")
    with col_info:
        if st.session_state.audit_df is not None:
            crit = len(st.session_state.critical_items)
            st.info(f"Last audit: **{crit} CRITICAL** items found. Re-run to refresh.")

    if run_audit:
        report_list = []
        critical_items_found = []
        with st.spinner("Auditing all SKUs with ensemble forecasts…"):
            progress = st.progress(0)
            audit_items = list(items[:20])
            for idx, i in enumerate(audit_items):
                try:
                    f = forecast_demand(i, input_csv=DEMAND_CSV)
                    res = calculate_reorder_and_safety_stock(f, sim_lead_time, z_score)
                    curr = get_current_stock(i)
                    mape_val = compute_mape(f)
                    price_row = raw_data[raw_data['title'] == i]['price'].values
                    price = float(price_row[0]) if len(price_row) > 0 else 10.0
                    is_crit = curr <= res['Reorder Point']
                    shortfall = max(0, res['Reorder Point'] - curr)
                    loss = round(shortfall * price, 2)
                    avg_demand = round(f['yhat'].mean(), 1)
                    days = round(curr / (avg_demand / 7)) if avg_demand > 0 else 0

                    # Anomaly check
                    adf = detect_anomalies(f)
                    n_anomalies = int(adf['is_anomaly'].sum())
                    w_p = round(f['prophet_weight'].iloc[0], 2)

                    report_list.append({
                        "Product": i,
                        "Status": "🔴 CRITICAL" if is_crit else "🟢 HEALTHY",
                        "Current Stock": curr,
                        "Reorder Point": res['Reorder Point'],
                        "Safety Stock": res['Safety Stock'],
                        "EOQ": calculate_eoq(avg_demand * 52, ordering_cost, holding_rate, price)['eoq'],
                        "Shortfall": shortfall,
                        "Avg Weekly Demand": avg_demand,
                        "Days of Cover": days,
                        "Anomalies": n_anomalies,
                        "MAPE %": mape_val,
                        "Prophet Weight": w_p,
                        "Price": f"${price:.2f}",
                        "Revenue at Risk": f"${loss:.2f}",
                        "raw_loss": loss,
                    })
                    if is_crit:
                        critical_items_found.append({
                            "title": i, "shortfall": shortfall,
                            "revenue_at_risk": loss, "price": price,
                        })
                except Exception:
                    continue
                progress.progress((idx + 1) / len(audit_items))

        st.session_state.audit_df = pd.DataFrame(report_list).sort_values("raw_loss", ascending=False)
        st.session_state.critical_items = critical_items_found
        progress.empty()
        st.success(f"Audit complete — {len(report_list)} SKUs analysed, {len(critical_items_found)} CRITICAL.")

    if st.session_state.audit_df is not None:
        adf = st.session_state.audit_df
        display_df = adf.drop(columns=['raw_loss'])
        st.dataframe(display_df, use_container_width=True, height=400)

        # Revenue-at-risk bar chart
        fig_bar = go.Figure(go.Bar(
            x=adf['Product'].str[:30],
            y=adf['raw_loss'],
            marker=dict(
                color=adf['raw_loss'],
                colorscale='RdYlGn_r',
                showscale=True,
                colorbar=dict(title="Revenue<br>at Risk ($)"),
            ),
            hovertemplate="<b>%{x}</b><br>Revenue at Risk: $%{y:,.2f}<extra></extra>",
        ))
        fig_bar.update_layout(
            template='plotly_dark', height=320,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(tickangle=-35, tickfont=dict(size=10)),
            yaxis_title="Revenue at Risk ($)",
            margin=dict(t=20, b=80),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.divider()
        total = len(adf)
        crit_count = len(st.session_state.critical_items)
        total_risk = adf['raw_loss'].sum()
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("SKUs Audited", total)
        s2.metric("Critical SKUs", crit_count,
                  delta=f"{round(crit_count/total*100)}% of portfolio" if total else "")
        s3.metric("Healthy SKUs", total - crit_count)
        s4.metric("Total Revenue at Risk", f"${total_risk:,.2f}")

        if st.session_state.critical_items:
            st.warning(f"**{crit_count} items need immediate attention.** Head to **📧 Vendor Negotiation** to send restock emails.")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — Portfolio Intelligence (ABC-XYZ + Clustering)
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("## 🧩 Portfolio Intelligence — ABC-XYZ & Clustering")
    st.caption(
        "ABC = Pareto revenue contribution. XYZ = demand predictability (Coefficient of Variation). "
        "K-Means clusters SKUs by velocity, variability, and revenue potential."
    )

    n_seg_items = st.slider("Number of SKUs to segment", 10, min(40, len(items)), 20, 5)

    if st.button("🔬 Run Portfolio Segmentation", type="primary"):
        with st.spinner("Building segmentation table (running ensemble forecasts)…"):
            _forecast_fn = lambda title: forecast_demand(title, input_csv=DEMAND_CSV)
            seg_df = build_segmentation_table(
                list(items[:n_seg_items]),
                _forecast_fn,
                get_current_stock,
                raw_data[['title', 'price']],
                lead_time=sim_lead_time,
            )
            if not seg_df.empty:
                seg_df, sil_score, best_k = cluster_skus(seg_df)
                st.session_state.seg_df = seg_df
                st.session_state.sil_score = sil_score
                st.session_state.best_k = best_k
                st.success(
                    f"Segmented {len(seg_df)} SKUs into {best_k} clusters "
                    f"(Silhouette Score: **{sil_score:.3f}** — higher is better)"
                )

    if st.session_state.seg_df is not None:
        seg_df = st.session_state.seg_df
        sil_score = st.session_state.get('sil_score', 0)
        best_k = st.session_state.get('best_k', 3)

        col_scatter, col_matrix = st.columns([3, 2])

        with col_scatter:
            st.markdown('<p class="section-header">🗺️ PCA Cluster Map (K-Means, k={best_k})</p>'.format(best_k=best_k), unsafe_allow_html=True)
            fig_pca = px.scatter(
                seg_df, x='pca_x', y='pca_y',
                color='cluster_label',
                symbol='ABC',
                size='revenue_potential',
                hover_name='title',
                hover_data={
                    'avg_weekly_demand': ':.1f',
                    'demand_std': ':.2f',
                    'unit_price': ':.2f',
                    'ABC': True, 'XYZ': True, 'segment': True,
                    'pca_x': False, 'pca_y': False,
                },
                color_discrete_sequence=px.colors.qualitative.Vivid,
                labels={'pca_x': 'PC1 (velocity/revenue)', 'pca_y': 'PC2 (variability)'},
            )
            fig_pca.update_layout(
                template='plotly_dark', height=420,
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', 
                legend=dict(orientation='h', y=-0.2),
            )
            st.plotly_chart(fig_pca, use_container_width=True)

        with col_matrix:
            st.markdown('<p class="section-header">📊 ABC-XYZ Matrix</p>', unsafe_allow_html=True)
            matrix = seg_df.groupby(['ABC', 'XYZ']).size().unstack(fill_value=0)
            for xyz in ['X', 'Y', 'Z']:
                if xyz not in matrix.columns:
                    matrix[xyz] = 0
            matrix = matrix[['X', 'Y', 'Z']]

            fig_heat = go.Figure(go.Heatmap(
                z=matrix.values,
                x=['X (Predictable)', 'Y (Moderate)', 'Z (Erratic)'],
                y=matrix.index.tolist(),
                text=matrix.values,
                texttemplate="%{text} SKUs",
                colorscale='Viridis',
                hovertemplate="ABC: %{y} | XYZ: %{x}<br>Count: %{z}<extra></extra>",
            ))
            fig_heat.update_layout(
                template='plotly_dark', height=250,
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                xaxis_title="Demand Predictability →",
                yaxis_title="Revenue Value →",
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig_heat, use_container_width=True)

            st.metric("Silhouette Score", f"{sil_score:.3f}",
                      help="Cluster separation quality. >0.5 = strong, >0.3 = reasonable.")
            st.metric("Optimal K (auto)", best_k, help="Selected via silhouette scoring across k=2..6")

        # Segment table
        st.markdown('<p class="section-header">📋 SKU Segment Details</p>', unsafe_allow_html=True)
        display_cols = ['title', 'ABC', 'XYZ', 'segment', 'cluster_label',
                        'avg_weekly_demand', 'demand_std', 'unit_price', 'revenue_potential', 'current_stock']
        st.dataframe(seg_df[display_cols].sort_values('revenue_potential', ascending=False),
                     use_container_width=True, height=380)

        st.markdown("### 📘 Segment Strategy Guide")
        for seg, desc in SEGMENT_DESCRIPTIONS.items():
            count = len(seg_df[seg_df['segment'] == seg])
            if count > 0:
                st.markdown(f"**{seg}** ({count} SKUs) — {desc}")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — Demand Laboratory (Anomaly + Decomposition)
# ═════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("## 🔬 Demand Intelligence Laboratory")
    st.caption(
        "Deep-dive into a single SKU's demand signal: "
        "trend decomposition, anomaly detection (IQR + Modified Z-Score consensus), "
        "and rolling baseline drift detection."
    )

    lab_item = st.selectbox("Select SKU for Deep Analysis", items, key="lab_item")

    if st.button("🧬 Run Deep Demand Analysis", type="primary"):
        with st.spinner("Running ensemble model + anomaly detection…"):
            fc = forecast_demand(lab_item, input_csv=DEMAND_CSV)
            adf = detect_anomalies(fc)
            ddf = rolling_baseline_drift(fc)
            asummary = get_anomaly_summary(adf)

        mape_lab = compute_mape(fc)
        w_p_lab = fc['prophet_weight'].iloc[0]

        # ── Row 1: Anomaly overview metrics ──────────────────────────────
        st.markdown('<p class="section-header">🚨 Anomaly Detection Summary</p>', unsafe_allow_html=True)
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Total Observations", asummary['total_observations'])
        a2.metric("Anomalies Detected", asummary['anomalies_detected'],
                  delta=f"{asummary['anomaly_rate_pct']}% of history",
                  delta_color="inverse" if asummary['anomalies_detected'] > 0 else "normal")
        a3.metric("High Severity", asummary['high_severity'], delta_color="inverse")
        a4.metric("Medium Severity", asummary['medium_severity'])
        a5.metric("Forecast MAPE", f"{mape_lab}%")

        # ── Anomaly chart ─────────────────────────────────────────────────
        normal_pts = adf[~adf['is_anomaly'] & adf['y'].notna()]
        anomaly_pts = adf[adf['is_anomaly']]

        fig_anom = go.Figure()
        fig_anom.add_trace(go.Scatter(
            x=pd.concat([adf['ds'], adf['ds'][::-1]]),
            y=pd.concat([adf['yhat_upper'], adf['yhat_lower'][::-1]]),
            fill='toself', fillcolor='rgba(124,106,255,0.08)',
            line=dict(color='rgba(0,0,0,0)'), name="95% CI",
        ))
        fig_anom.add_trace(go.Scatter(
            x=normal_pts['ds'], y=normal_pts['y'], name="Normal",
            mode='markers', marker=dict(color='#00CC96', size=5),
        ))
        if not anomaly_pts.empty:
            fig_anom.add_trace(go.Scatter(
                x=anomaly_pts['ds'], y=anomaly_pts['y'],
                name=f"Anomaly ({len(anomaly_pts)})", mode='markers',
                marker=dict(color='#FF6B6B', size=14, symbol='x',
                            line=dict(color='#FF0000', width=2)),
            ))
        fig_anom.add_trace(go.Scatter(
            x=adf['ds'], y=adf['yhat'], name="Ensemble Forecast",
            line=dict(color='#7c6aff', width=2),
        ))
        fig_anom.update_layout(
            template='plotly_dark', height=380,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            yaxis_title="Units", margin=dict(t=30, b=30),
        )
        st.plotly_chart(fig_anom, use_container_width=True)

        # ── Decomposition chart ───────────────────────────────────────────
        st.markdown('<p class="section-header">📉 Prophet Decomposition (Trend + Seasonality)</p>', unsafe_allow_html=True)
        if 'trend' in fc.columns and 'yearly' in fc.columns:
            fig_dec = make_subplots(rows=3, cols=1, shared_xaxes=True,
                                    subplot_titles=("Ensemble Forecast", "Trend Component", "Annual Seasonality"),
                                    vertical_spacing=0.08)
            fig_dec.add_trace(go.Scatter(x=fc['ds'], y=fc['yhat'], name="Ensemble",
                                         line=dict(color='#7c6aff')), row=1, col=1)
            fig_dec.add_trace(go.Scatter(x=fc['ds'], y=fc['trend'], name="Trend",
                                         line=dict(color='#60a5fa')), row=2, col=1)
            fig_dec.add_trace(go.Scatter(x=fc['ds'], y=fc['yearly'], name="Seasonality",
                                         line=dict(color='#34d399'), fill='tozeroy',
                                         fillcolor='rgba(52,211,153,0.1)'), row=3, col=1)
            fig_dec.update_layout(
                template='plotly_dark', height=500,
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                showlegend=False, margin=dict(t=50, b=30),
            )
            st.plotly_chart(fig_dec, use_container_width=True)

        # ── Drift detection chart ─────────────────────────────────────────
        st.markdown('<p class="section-header">📡 Rolling Baseline Drift Detection</p>', unsafe_allow_html=True)
        drift_data = ddf[ddf['rolling_actual'].notna()]
        fig_drift = go.Figure()
        fig_drift.add_trace(go.Scatter(
            x=drift_data['ds'], y=drift_data['rolling_forecast'],
            name="Rolling Forecast (4W MA)", line=dict(color='#7c6aff', dash='dot'),
        ))
        fig_drift.add_trace(go.Scatter(
            x=drift_data['ds'], y=drift_data['rolling_actual'],
            name="Rolling Actuals (4W MA)", line=dict(color='#34d399'),
        ))
        drift_pts = drift_data[drift_data['drift_flag'] == True]
        if not drift_pts.empty:
            fig_drift.add_trace(go.Scatter(
                x=drift_pts['ds'], y=drift_pts['rolling_actual'],
                name="Drift Detected 🚩", mode='markers',
                marker=dict(color='#f59e0b', size=12, symbol='triangle-up'),
            ))
        fig_drift.update_layout(
            template='plotly_dark', height=300,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            yaxis_title="4-Week Rolling Avg Demand", margin=dict(t=30, b=30),
        )
        st.plotly_chart(fig_drift, use_container_width=True)

        # ── Z-Score table ─────────────────────────────────────────────────
        if asummary['anomalies_detected'] > 0:
            st.markdown('<p class="section-header">📋 Anomaly Detail Table</p>', unsafe_allow_html=True)
            anomaly_table = adf[adf['is_anomaly']][
                ['ds', 'y', 'yhat', 'residual', 'z_score', 'severity', 'anomaly_pct']
            ].copy()
            anomaly_table.columns = [
                'Date', 'Actual', 'Forecast', 'Residual', 'Z-Score', 'Severity', 'CI Breach %'
            ]
            anomaly_table['Date'] = anomaly_table['Date'].dt.strftime('%Y-%m-%d')
            for col in ['Actual', 'Forecast', 'Residual']:
                anomaly_table[col] = anomaly_table[col].round(1)
            anomaly_table['Z-Score'] = anomaly_table['Z-Score'].round(2)
            st.dataframe(anomaly_table, use_container_width=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 5 — Vendor Negotiation Center
# ═════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("## 📧 Vendor Negotiation Center")
    st.caption(
        "Auto-drafts and sends restock request emails for CRITICAL items. "
        "Run the **Global Risk Audit** first to populate the critical items list."
    )

    if not st.session_state.critical_items:
        st.warning("⚠️ No critical items found yet. Run the **Global Risk Audit** in the Leaderboard tab first.")
        st.info("Or use Manual mode below to select any item.")

    st.divider()
    mode = st.radio("Select Mode", ["📋 From Audit — Critical Only", "🔍 Manual — Any Item"], horizontal=True)
    st.divider()

    neg_ready = False
    neg_item = neg_shortfall = neg_revenue = neg_price = None

    if mode == "📋 From Audit — Critical Only":
        if not st.session_state.critical_items:
            st.info("Run the **Global Risk Audit** first.")
        else:
            critical_labels = {
                f"{c['title']} — ⚠️ ${c['revenue_at_risk']} at risk": c
                for c in st.session_state.critical_items
            }
            preselect = st.session_state.get('negotiation_preselect', None)
            default_idx = 0
            if preselect:
                for idx, label in enumerate(critical_labels.keys()):
                    if preselect in label:
                        default_idx = idx
                        break
                st.session_state.pop('negotiation_preselect', None)

            selected_label = st.selectbox("Select Critical SKU", list(critical_labels.keys()), index=default_idx)
            sel = critical_labels[selected_label]
            neg_item, neg_shortfall = sel['title'], sel['shortfall']
            neg_revenue, neg_price = sel['revenue_at_risk'], sel['price']
            neg_ready = True
    else:
        neg_item = st.selectbox("Select Any Product", items, key="neg_manual_item")
        with st.spinner("Loading inventory data…"):
            try:
                neg_forecast = forecast_demand(neg_item, input_csv=DEMAND_CSV)
                neg_result = calculate_reorder_and_safety_stock(neg_forecast, sim_lead_time, z_score)
                neg_stock = get_current_stock(neg_item)
                neg_price_row = raw_data[raw_data['title'] == neg_item]['price'].values
                neg_price = float(neg_price_row[0]) if len(neg_price_row) > 0 else 10.0
                neg_shortfall = max(0, neg_result['Reorder Point'] - neg_stock)
                neg_revenue = round(neg_shortfall * neg_price, 2)
                neg_ready = True
            except Exception as e:
                st.error(f"Could not load data: {e}")

    if not neg_ready:
        st.stop()

    st.subheader(f"✉️ Drafting Email for: {neg_item}")
    ic1, ic2, ic3 = st.columns(3)
    ic1.metric("Shortfall", f"{neg_shortfall} units")
    ic2.metric("Revenue at Risk", f"${neg_revenue:.2f}")
    ic3.metric("Unit Price", f"${neg_price:.2f}")

    st.divider()
    email_body = draft_negotiation_email(neg_item, neg_shortfall, neg_revenue, neg_price)

    col_draft, col_send = st.columns([3, 2])
    with col_draft:
        st.subheader("📝 Email Draft")
        st.caption("Auto-generated. Edit before sending.")
        edited_body = st.text_area("Email Body", value=email_body, height=280, key=f"email_body_{neg_item}")

    with col_send:
        st.subheader("🚀 Send Settings")
        recipient = st.text_input("Recipient Email", value=vendor_email, key=f"recipient_{neg_item}")
        send_copy = st.checkbox("Send me a copy", value=False)
        st.divider()
        email_key = neg_item[:30]
        if email_key in st.session_state.email_sent:
            last = st.session_state.email_sent[email_key]
            st.success(f"✅ Previously sent to **{last['recipient']}**")
            st.caption(f"Sent at: {last['time']}")

        if st.button("📤 Send Restock Email", type="primary", use_container_width=True):
            if not recipient or "@" not in recipient:
                st.error("Please enter a valid email address.")
            else:
                with st.spinner("Dispatching via SMTP…"):
                    success, message = send_negotiation_email(recipient_email=recipient, body=edited_body)
                if success:
                    import datetime
                    st.session_state.email_sent[email_key] = {
                        "recipient": recipient,
                        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    st.success(f"✅ {message}")
                    st.balloons()
                else:
                    st.error(f"❌ {message}")
                    st.info("Ensure your Gmail App Password is configured in `negotiation_agent.py`.")

    # Bulk Send
    if mode == "📋 From Audit — Critical Only" and len(st.session_state.critical_items) > 1:
        st.divider()
        st.subheader("⚡ Bulk Send — All Critical Items")
        st.warning(f"Will send **{len(st.session_state.critical_items)} emails** — one per critical SKU.")
        bulk_recipient = st.text_input("Bulk Recipient", value=vendor_email, key="bulk_recipient")
        if st.button("📤 Send All Critical Emails", type="secondary"):
            if not bulk_recipient or "@" not in bulk_recipient:
                st.error("Please enter a valid email address.")
            else:
                results = []
                prog = st.progress(0)
                for idx, crit in enumerate(st.session_state.critical_items):
                    body = draft_negotiation_email(crit['title'], crit['shortfall'],
                                                   crit['revenue_at_risk'], crit['price'])
                    success, msg = send_negotiation_email(bulk_recipient, body)
                    results.append({"Item": crit['title'], "Status": "✅ Sent" if success else f"❌ {msg}"})
                    prog.progress((idx + 1) / len(st.session_state.critical_items))
                prog.empty()
                st.dataframe(pd.DataFrame(results), use_container_width=True)