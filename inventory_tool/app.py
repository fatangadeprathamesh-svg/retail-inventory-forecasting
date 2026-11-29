"""
app.py
======
Retail Inventory & Demand Forecasting Web Dashboard (Project P7 - Group G07)
Interactive Web Application built using Python and Streamlit.

Features:
  - Executive KPI cards (Total Stock, Valuation, Alerts, Revenue, Turnover)
  - Tab 1: Real-Time Alerts & Stockout Monitor with One-Click Quick Reorders
  - Tab 2: Interactive Demand Forecasting (NumPy SMA, configurable window & horizon)
  - Tab 3: Financial Analytics & Category Inventory Turnover (COGS, DSI, Rankings)
  - Tab 4: Free-Text Note Parser & Live Transaction Studio (Regex engine)
  - Tab 5: Master Product Catalog & Transaction Ledger with CSV Export
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import alerts
import analysis
import forecast
import generate_data
import inventory
import regex_utils


# ============================================================================
# Page Configuration & Styling
# ============================================================================

st.set_page_config(
    page_title="RetailFlow | Inventory & Demand Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean enterprise typography, KPI cards, and badges
st.markdown(
    """
    <style>
    /* Global layout enhancements */
    .main-header {
        font-size: 2.1rem;
        font-weight: 800;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background-color: #FFFFFF;
        padding: 1.1rem 1.2rem;
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.04);
        border: 1px solid #E2E8F0;
        text-align: center;
    }
    .kpi-title {
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #64748B;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #0F172A;
        margin-top: 0.2rem;
    }
    .badge-stockout {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .badge-reorder {
        background-color: #FFEDD5;
        color: #9A3412;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .badge-low {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .badge-overstock {
        background-color: #E0E7FF;
        color: #3730A3;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .badge-ok {
        background-color: #DCFCE7;
        color: #166534;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================================
# Session State Initialization
# ============================================================================

def init_app_state() -> None:
    """Initialize persistent session data for live transactions and catalog."""
    if "data_loaded" not in st.session_state:
        inventory.reset_inventory()
        sales_df, tx_df = generate_data.load_dataset()
        st.session_state["sales_df"] = sales_df
        st.session_state["tx_df"] = tx_df
        st.session_state["data_loaded"] = True
        st.session_state["last_refresh"] = datetime.now().strftime("%H:%M:%S")

init_app_state()


# ============================================================================
# Sidebar Controls & Parameters
# ============================================================================

st.sidebar.image("https://img.icons8.com/isometric/100/warehouse.png", width=70)
st.sidebar.title("Configuration")

# Dynamic Parameter Controls
sma_window = st.sidebar.slider(
    "SMA Rolling Window (Days)",
    min_value=3,
    max_value=14,
    value=7,
    step=1,
    help="Size of historical rolling window used by NumPy convolution to smooth sales volatility.",
)

forecast_horizon = st.sidebar.slider(
    "Forecast Horizon (Days)",
    min_value=3,
    max_value=14,
    value=7,
    step=1,
    help="Number of days forward to project demand and evaluate stock runout.",
)

safety_multiplier = st.sidebar.slider(
    "Safety Stock Buffer Multiplier",
    min_value=1.0,
    max_value=3.5,
    value=2.0,
    step=0.5,
    help="Multiple of daily demand held as buffer against supply volatility (SS = multiplier * avg_demand).",
)

st.sidebar.markdown("---")
category_filter = st.sidebar.selectbox(
    "Filter by Category",
    options=["All Categories", "Electronics", "Grocery", "Clothing", "Home"],
    index=0,
)

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Reset to Default Catalog & State", use_container_width=True):
    inventory.reset_inventory()
    sales_df, tx_df = generate_data.generate_sales_data(days=75, seed=42, save_csv=True)
    st.session_state["sales_df"] = sales_df
    st.session_state["tx_df"] = tx_df
    st.session_state["last_refresh"] = datetime.now().strftime("%H:%M:%S")
    st.sidebar.success("State successfully reset!")
    st.rerun()

st.sidebar.caption(f"Last updated: {st.session_state.get('last_refresh', 'Just now')}")
st.sidebar.caption("Group G07 - PG Python & Supply Chain Analytics")


# ============================================================================
# Core Data Pipeline Execution
# ============================================================================

sales_df: pd.DataFrame = st.session_state["sales_df"]
inv_dict = inventory.get_inventory()

# Apply Category Filter if selected
if category_filter != "All Categories":
    filtered_inv = {k: v for k, v in inv_dict.items() if v["category"] == category_filter}
    filtered_sales = sales_df[sales_df["category"] == category_filter].copy()
else:
    filtered_inv = inv_dict
    filtered_sales = sales_df.copy()

# Generate real-time forecasts
forecasts = forecast.forecast_all_skus(
    sales_df=filtered_sales if not filtered_sales.empty else sales_df,
    current_inventory=filtered_inv,
    window=sma_window,
    horizon_days=forecast_horizon,
)

# Custom ROP and alert evaluation with user-defined safety multiplier
alert_rows = []
for sku, fcast in forecasts.items():
    daily_demand = fcast["forecast_daily_rate"]
    lead_time = fcast["lead_time_days"]
    stock = fcast["current_stock"]
    forecast_sum = fcast["total_forecast_demand"]

    custom_ss = daily_demand * safety_multiplier
    dynamic_rop = alerts.compute_reorder_point(
        avg_daily_demand=daily_demand,
        lead_time_days=lead_time,
        safety_stock=custom_ss,
    )

    eval_res = alerts.evaluate_stock_alert(
        current_stock=stock,
        reorder_point=dynamic_rop,
        forecast_7day_demand=forecast_sum,
    )

    alert_rows.append({
        "sku": sku,
        "name": fcast["name"],
        "category": fcast["category"],
        "stock": stock,
        "rop": dynamic_rop,
        "forecast_horizon_demand": round(forecast_sum, 1),
        "days_of_stock": fcast["days_of_stock"],
        "status": eval_res["status"],
        "priority": eval_res["priority"],
        "suggested_qty": eval_res["suggested_reorder_qty"],
        "message": eval_res["message"],
    })

alert_rows.sort(key=lambda x: (x["priority"], x["days_of_stock"]))

# Turnover and Financial Metrics
cat_summary, sku_summary = analysis.calculate_turnover_metrics(filtered_sales if not filtered_sales.empty else sales_df)


# ============================================================================
# Header & Executive KPI Summary Cards
# ============================================================================

st.markdown('<div class="main-header">RetailFlow: Inventory & Demand Forecasting</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Live supply chain intelligence, moving-average demand smoothing, and automated replenishment alerts.</div>', unsafe_allow_html=True)

# Compute KPI aggregates
total_units = sum(item["stock"] for item in filtered_inv.values())
total_val = sum(item["stock"] * item["unit_cost"] for item in filtered_inv.values())
critical_alerts = sum(1 for a in alert_rows if a["status"] in ("STOCKOUT", "REORDER NOW"))
low_alerts = sum(1 for a in alert_rows if a["status"] == "LOW STOCK")
total_revenue = filtered_sales["units_sold"].mul(filtered_sales["unit_price"]).sum()
avg_turnover = cat_summary["turnover_ratio"].mean() if not cat_summary.empty else 0.0

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-title">Total On-Hand Stock</div>
            <div class="kpi-value">{total_units:,}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-title">Inventory Valuation</div>
            <div class="kpi-value">${total_val:,.2f}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-title">Critical Alerts</div>
            <div class="kpi-value" style="color: {'#DC2626' if critical_alerts > 0 else '#166534'};">
                {critical_alerts} <span style="font-size: 0.9rem; font-weight: 500;">({low_alerts} low)</span>
            </div>
        </div>""",
        unsafe_allow_html=True,
    )
with col4:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-title">Historical Sales</div>
            <div class="kpi-value">${total_revenue:,.2f}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with col5:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-title">Avg Turnover Ratio</div>
            <div class="kpi-value" style="color: #0284C7;">{avg_turnover:.2f}x</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.write("")


# ============================================================================
# Main Multi-Tab Navigation
# ============================================================================

tab_alerts, tab_forecast, tab_turnover, tab_transactions, tab_catalog = st.tabs([
    "🚨 Live Alerts & Reorder Studio",
    "📈 Demand Forecasting & Trends",
    "💰 Category Turnover & Financials",
    "📝 Note Parser & Quick Entry",
    "📦 Inventory Master & Data Export",
])


# ----------------------------------------------------------------------------
# TAB 1: Real-Time Alerts & Stockout Prevention
# ----------------------------------------------------------------------------
with tab_alerts:
    st.subheader("Inventory Replenishment & Stock Alert Monitor")
    st.caption("Evaluated continuously against dynamic Reorder Points (ROP) and short-term projected sales velocity.")

    badge_map = {
        "STOCKOUT": "badge-stockout",
        "REORDER NOW": "badge-reorder",
        "LOW STOCK": "badge-low",
        "OVERSTOCK": "badge-overstock",
        "OK": "badge-ok",
    }

    # Render interactive alert table with inline reorder buttons
    for alert_item in alert_rows:
        sku = alert_item["sku"]
        status = alert_item["status"]
        badge_cls = badge_map.get(status, "badge-ok")
        days_str = f"{alert_item['days_of_stock']:.1f} days" if alert_item["days_of_stock"] < 900 else ">90 days"

        with st.container():
            c1, c2, c3, c4, c5, c6 = st.columns([1.8, 3.2, 1.2, 1.2, 1.5, 2.0])
            with c1:
                st.markdown(f'<span class="{badge_cls}">[{status}]</span><br><strong>{sku}</strong>', unsafe_allow_html=True)
            with c2:
                st.write(f"**{alert_item['name']}**")
                st.caption(f"Category: {alert_item['category']} | {alert_item['message']}")
            with c3:
                st.metric("Stock", f"{alert_item['stock']} u")
            with c4:
                st.metric("ROP", f"{alert_item['rop']} u")
            with c5:
                st.metric("Runout", days_str)
            with c6:
                suggested = alert_item["suggested_qty"]
                if suggested > 0:
                    if st.button(f"🛒 Order +{suggested} u", key=f"reorder_{sku}", use_container_width=True):
                        today_str = datetime.now().strftime("%Y-%m-%d")
                        inventory.record_restock(sku, suggested, today_str)
                        st.session_state["last_refresh"] = datetime.now().strftime("%H:%M:%S")
                        st.success(f"Ordered +{suggested} units for {sku}!")
                        st.rerun()
                else:
                    st.caption("✅ Optimal Stock Level")
            st.divider()


# ----------------------------------------------------------------------------
# TAB 2: Interactive Demand Forecasting & Trends
# ----------------------------------------------------------------------------
with tab_forecast:
    st.subheader("Statistical Demand Forecasting Engine (NumPy)")
    st.caption("Visualise empirical daily sales, rolling Simple Moving Average smoothing, and future projection horizons.")

    available_skus = list(filtered_inv.keys())
    if not available_skus:
        st.warning("No SKUs available for the selected category filter.")
    else:
        selected_sku = st.selectbox(
            "Select SKU to Inspect:",
            options=available_skus,
            format_func=lambda x: f"{x} - {filtered_inv[x]['name']} ({filtered_inv[x]['category']})",
        )

        sku_meta = filtered_inv[selected_sku]
        sku_sales_data = sales_df[sales_df["sku"] == selected_sku].sort_values("date")

        # Metric Highlights for Selected SKU
        f_info = forecasts[selected_sku]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Current Stock Level", f"{f_info['current_stock']} units")
        m2.metric("Historical Daily Average", f"{f_info['historical_avg_daily']:.1f} units/day")
        m3.metric(f"Latest {sma_window}-Day SMA Rate", f"{f_info['latest_sma']:.1f} units/day")
        m4.metric(f"{forecast_horizon}-Day Forecast Demand", f"{f_info['total_forecast_demand']:.1f} units")

        # Visual Matplotlib Chart for Selected SKU
        dates = pd.to_datetime(sku_sales_data["date"]).to_numpy()
        actual_sales = sku_sales_data["units_sold"].to_numpy(dtype=np.float64)
        stock_levels = sku_sales_data["stock_level"].to_numpy(dtype=np.float64)
        sma_curve = forecast.simple_moving_average(actual_sales, window=sma_window, mode="same")

        fig, (ax_sales, ax_stock) = plt.subplots(nrows=2, ncols=1, figsize=(14, 8), sharex=True)
        fig.patch.set_facecolor("#FFFFFF")

        # 1. Sales & Forecast Subplot
        ax_sales.set_facecolor("#F8FAFC")
        ax_sales.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1")
        ax_sales.bar(dates, actual_sales, color="#93C5FD", alpha=0.6, width=0.8, label="Actual Daily Sales")
        ax_sales.plot(dates, sma_curve, color="#1D4ED8", linewidth=2.5, label=f"{sma_window}-Day SMA Trend")

        # Future forecast projection
        last_dt = pd.to_datetime(sku_sales_data["date"]).max()
        future_dts = [last_dt + pd.Timedelta(days=i) for i in range(1, forecast_horizon + 1)]
        proj_dates = [last_dt] + future_dts
        proj_values = [sma_curve[-1]] + list(f_info["daily_forecast"])

        ax_sales.plot(
            proj_dates,
            proj_values,
            color="#EA580C",
            linewidth=2.5,
            linestyle="--",
            marker="o",
            markersize=5,
            label=f"Projected Next {forecast_horizon} Days ({f_info['total_forecast_demand']:.1f} units)",
        )
        ax_sales.axvspan(last_dt, proj_dates[-1], color="#FFEDD5", alpha=0.45, label="Forecast Horizon")
        ax_sales.set_ylabel("Daily Sales (Units)", fontweight="bold", color="#334155")
        ax_sales.set_title(f"Demand Velocity & {forecast_horizon}-Day Projection for {selected_sku}", fontweight="bold", color="#0F172A")
        ax_sales.legend(loc="upper left", framealpha=0.9, fontsize=9)

        # 2. Stock Trajectory Subplot
        ax_stock.set_facecolor("#F8FAFC")
        ax_stock.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1")
        ax_stock.plot(dates, stock_levels, color="#0D9488", linewidth=2.0, label="On-Hand Inventory Level")
        ax_stock.axhline(
            y=sku_meta["reorder_point"],
            color="#DC2626",
            linestyle="--",
            linewidth=1.8,
            label=f"Configured ROP ({sku_meta['reorder_point']} units)",
        )
        ax_stock.set_ylabel("Available Stock (Units)", fontweight="bold", color="#334155")
        ax_stock.set_title("Historical Inventory Depletion & Replenishment Trajectory", fontweight="bold", color="#0F172A")
        ax_stock.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax_stock.legend(loc="upper right", framealpha=0.9, fontsize=9)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ----------------------------------------------------------------------------
# TAB 3: Category Inventory Turnover & Financial Health
# ----------------------------------------------------------------------------
with tab_turnover:
    st.subheader("Financial Performance & Category Turnover Analysis")
    st.caption("Formula: Inventory Turnover = Cost of Goods Sold (COGS) / Average Inventory Value")

    col_tbl, col_chart = st.columns([1.1, 0.9])

    with col_tbl:
        st.markdown("**Category-Wise Performance Breakdown**")
        styled_cat = cat_summary[[
            "category", "total_units_sold", "total_revenue", "cogs", "avg_inventory_value", "turnover_ratio", "dsi_days", "velocity_rank"
        ]].copy()

        styled_cat["total_revenue"] = styled_cat["total_revenue"].apply(lambda x: f"${x:,.2f}")
        styled_cat["cogs"] = styled_cat["cogs"].apply(lambda x: f"${x:,.2f}")
        styled_cat["avg_inventory_value"] = styled_cat["avg_inventory_value"].apply(lambda x: f"${x:,.2f}")
        styled_cat["turnover_ratio"] = styled_cat["turnover_ratio"].apply(lambda x: f"{x:.2f}x")
        styled_cat["dsi_days"] = styled_cat["dsi_days"].apply(lambda x: f"{x:.1f} days")

        styled_cat.columns = [
            "Category", "Units Sold", "Total Revenue", "COGS", "Avg Inventory", "Turnover", "DSI", "Velocity"
        ]
        st.dataframe(styled_cat, use_container_width=True, hide_index=True)

    with col_chart:
        st.markdown("**Category Turnover Ratio Comparison**")
        fig_bar, ax_bar = plt.subplots(figsize=(6, 4))
        colors = ["#059669" if r == "Fast-Moving" else "#D97706" for r in cat_summary["velocity_rank"]]
        bars = ax_bar.bar(cat_summary["category"], cat_summary["turnover_ratio"], color=colors, width=0.5)

        for bar in bars:
            height = bar.get_height()
            ax_bar.annotate(f"{height:.2f}x", xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontweight="bold")

        ax_bar.set_ylabel("Turnover Ratio (x)", fontweight="bold")
        ax_bar.set_ylim(0, max(cat_summary["turnover_ratio"]) * 1.3)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    st.write("")
    st.markdown("**Top SKU Velocity Ranking**")
    st.dataframe(
        sku_summary[["sku", "name", "category", "total_units_sold", "cogs", "turnover_ratio", "velocity_rank"]],
        use_container_width=True,
        hide_index=True,
    )


# ----------------------------------------------------------------------------
# TAB 4: Free-Text Note Parser & Live Transaction Studio
# ----------------------------------------------------------------------------
with tab_transactions:
    st.subheader("Regex-Powered Free-Text Movement Parser & Quick Ledger")
    st.caption("Parse messy warehouse communications (e.g. 'Sold 8 units of ele-42', 'Restock +40') and execute live updates.")

    col_note, col_manual = st.columns(2)

    with col_note:
        st.markdown("#### Mode A: Free-Text Unstructured Note")
        sample_prompts = [
            "Sold 8 units of ele-42",
            "Restock +40 for SKU-ELE-0042",
            "sold 15 units of gro-5",
            "Returned 2 units for hom-77",
            "Restocked 50 units for clo-100",
        ]
        selected_sample = st.selectbox("Load Sample Messy Note:", ["-- Select or Type Below --"] + sample_prompts)
        default_val = selected_sample if selected_sample != "-- Select or Type Below --" else "Sold 8 units of ele-42"

        user_note = st.text_input("Enter Warehouse Movement Note:", value=default_val)
        parsed_note = regex_utils.parse_movement_note(user_note)

        if parsed_note:
            st.success(f"**Successfully Parsed Note!**")
            st.json(parsed_note)

            target_sku = parsed_note["sku"]
            tx_type = parsed_note["type"]
            qty = parsed_note["qty"]

            if target_sku not in inv_dict:
                st.error(f"Parsed SKU '{target_sku}' does not exist in active catalog.")
            else:
                curr_stock = inv_dict[target_sku]["stock"]
                st.info(f"Target: **{target_sku}** ({inv_dict[target_sku]['name']}) | Current Stock: **{curr_stock}** units")

                if st.button("🚀 Commit Parsed Transaction to Live Inventory", type="primary", use_container_width=True):
                    today = datetime.now().strftime("%Y-%m-%d")
                    if tx_type == "SALE":
                        ok = inventory.record_sale(target_sku, qty, today)
                    elif tx_type == "RESTOCK":
                        ok = inventory.record_restock(target_sku, qty, today)
                    else:
                        ok = inventory.record_return(target_sku, qty, today)

                    if ok:
                        st.session_state["last_refresh"] = datetime.now().strftime("%H:%M:%S")
                        st.success(f"Transaction recorded! Updated stock for {target_sku}: {inventory.get_inventory()[target_sku]['stock']} units.")
                        st.rerun()
                    else:
                        st.error(f"Transaction rejected by inventory business constraints.")
        else:
            st.warning("Could not parse action and quantity from text. Ensure note mentions keywords like 'Sold', 'Restock', or 'Returned' and a valid number.")

    with col_manual:
        st.markdown("#### Mode B: Manual Standardised Entry")
        with st.form("manual_tx_form"):
            man_sku = st.selectbox("Select SKU:", options=list(inv_dict.keys()), format_func=lambda x: f"{x} - {inv_dict[x]['name']}")
            man_type = st.selectbox("Transaction Type:", ["SALE", "RESTOCK", "RETURN"])
            man_qty = st.number_input("Quantity:", min_value=1, max_value=5000, value=10, step=1)
            submitted = st.form_submit_button("Record Transaction", use_container_width=True)

            if submitted:
                today = datetime.now().strftime("%Y-%m-%d")
                if man_type == "SALE":
                    ok = inventory.record_sale(man_sku, int(man_qty), today)
                elif man_type == "RESTOCK":
                    ok = inventory.record_restock(man_sku, int(man_qty), today)
                else:
                    ok = inventory.record_return(man_sku, int(man_qty), today)

                if ok:
                    st.session_state["last_refresh"] = datetime.now().strftime("%H:%M:%S")
                    st.success(f"Manual {man_type} processed! New stock for {man_sku}: {inventory.get_inventory()[man_sku]['stock']}")
                    st.rerun()
                else:
                    st.error("Transaction failed inventory guardrails.")


# ----------------------------------------------------------------------------
# TAB 5: Master Product Catalog & Transaction Ledger with CSV Export
# ----------------------------------------------------------------------------
with tab_catalog:
    st.subheader("Live Master Catalog & Audit Ledger")
    st.caption("Inspect live in-memory stock records, download updated CSV snapshots, and review transaction history.")

    col_cat_tbl, col_tx_tbl = st.columns([1.1, 0.9])

    with col_cat_tbl:
        st.markdown("**Live Inventory Store**")
        inv_rows = []
        for sku, meta in inv_dict.items():
            inv_rows.append({
                "SKU": sku,
                "Name": meta["name"],
                "Category": meta["category"],
                "Stock": meta["stock"],
                "ROP": meta["reorder_point"],
                "Lead Time": f"{meta['lead_time_days']}d",
                "Unit Cost": f"${meta['unit_cost']:.2f}",
                "Price": f"${meta['unit_price']:.2f}",
            })
        inv_df = pd.DataFrame(inv_rows)
        st.dataframe(inv_df, use_container_width=True, hide_index=True)

        # CSV Export button for inventory
        csv_inv = inv_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Current Inventory CSV",
            data=csv_inv,
            file_name="current_inventory_snapshot.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_tx_tbl:
        st.markdown("**Recent Transaction Ledger**")
        tx_history_df = inventory.get_transactions_df()
        if tx_history_df.empty:
            st.info("No in-memory live transactions recorded yet in this session.")
        else:
            st.dataframe(tx_history_df.tail(15), use_container_width=True, hide_index=True)
            csv_tx = tx_history_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Transaction Ledger CSV",
                data=csv_tx,
                file_name="transaction_ledger.csv",
                mime="text/csv",
                use_container_width=True,
            )
