"""
dashboard.py
============
Retail Inventory & Demand Forecasting Tool (Project P7 - Group G07)

Visualisation dashboard built strictly with Matplotlib.
Generates a multi-panel visual overview saved to `dashboard.png`:
  - Panel 1: Stock-level trends over time with horizontal dashed Reorder Point (ROP) lines.
  - Panel 2: Actual daily sales vs 7-day Simple Moving Average (SMA) forecast & 7-day future projection.
  - Panel 3: Category inventory turnover ratio bar chart with Fast/Slow-Moving velocity badges.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import calculate_turnover_metrics
from forecast import forecast_sku, simple_moving_average
from generate_data import load_dataset


# Output path configuration
CURRENT_DIR = Path(__file__).resolve().parent
DEFAULT_DASHBOARD_PATH = CURRENT_DIR / "dashboard.png"


def generate_dashboard(
    sales_df: Optional[pd.DataFrame] = None,
    output_path: Optional[Path] = None,
    target_sku: str = "SKU-GRO-0005",
    secondary_sku: str = "SKU-ELE-0042",
) -> Path:
    """Generate the unified 3-panel inventory analytics dashboard and save to PNG.

    Parameters:
        sales_df: Historical daily sales DataFrame. If None, loaded via generate_data.
        output_path: Path where `dashboard.png` will be saved.
        target_sku: Primary SKU to spotlight in panels 1 and 2 (default Almonds, displays stockout & restock).
        secondary_sku: Comparative SKU for panel 1 (default Wireless Mouse).

    Returns:
        Path to the saved dashboard image.
    """
    if sales_df is None:
        sales_df, _ = load_dataset()

    save_target = Path(output_path) if output_path else DEFAULT_DASHBOARD_PATH
    save_target.parent.mkdir(parents=True, exist_ok=True)

    # Compute category turnover metrics
    cat_summary, _ = calculate_turnover_metrics(sales_df)

    # Convert date strings to datetime objects for clean temporal plotting
    sales_df = sales_df.copy()
    sales_df["dt"] = pd.to_datetime(sales_df["date"])

    # Prepare figure canvas with 3 subplots stacked vertically
    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(15, 14), constrained_layout=True)
    fig.patch.set_facecolor("#FAFAFC")

    # Overall Super Title
    fig.suptitle(
        "Retail Inventory Tracking & Demand Forecasting Dashboard\nGroup G07 - Enterprise Supply Chain Tool",
        fontsize=16,
        fontweight="bold",
        color="#1E293B",
        y=1.02,
    )

    # ========================================================================
    # PANEL 1: Stock-Level Trend Over Time with Reorder Point (ROP) Line
    # ========================================================================
    ax1 = axes[0]
    ax1.set_facecolor("#FFFFFF")
    ax1.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1")

    # Filter target SKU series
    sku1_data = sales_df[sales_df["sku"] == target_sku].sort_values("dt")
    sku2_data = sales_df[sales_df["sku"] == secondary_sku].sort_values("dt")

    # Plot SKU 1 (Grocery - Stockout & Restock)
    rop1 = int(sku1_data["reorder_point"].iloc[0])
    ax1.plot(
        sku1_data["dt"],
        sku1_data["stock_level"],
        color="#2563EB",
        linewidth=2.2,
        label=f"{target_sku} ({sku1_data['name'].iloc[0]}) Stock",
    )
    ax1.axhline(
        y=rop1,
        color="#DC2626",
        linestyle="--",
        linewidth=1.8,
        label=f"{target_sku} Reorder Point (ROP = {rop1})",
    )

    # Plot SKU 2 (Electronics)
    rop2 = int(sku2_data["reorder_point"].iloc[0])
    ax1.plot(
        sku2_data["dt"],
        sku2_data["stock_level"],
        color="#0D9488",
        linewidth=1.8,
        linestyle="-.",
        label=f"{secondary_sku} ({sku2_data['name'].iloc[0]}) Stock",
    )
    ax1.axhline(
        y=rop2,
        color="#D97706",
        linestyle=":",
        linewidth=1.6,
        label=f"{secondary_sku} Reorder Point (ROP = {rop2})",
    )

    # Annotate Stockout event on SKU 1 if reached 0
    zero_stock_dates = sku1_data[sku1_data["stock_level"] == 0]
    if not zero_stock_dates.empty:
        stockout_dt = zero_stock_dates["dt"].iloc[0]
        ax1.annotate(
            "STOCKOUT EVENT\n(Stock = 0)",
            xy=(stockout_dt, 0),
            xytext=(stockout_dt, 35),
            arrowprops=dict(facecolor="#DC2626", shrink=0.08, width=1.5, headwidth=7),
            fontsize=9,
            fontweight="bold",
            color="#DC2626",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEE2E2", edgecolor="#DC2626", alpha=0.9),
        )

    ax1.set_title(
        f"Chart 1: Stock-Level Trajectories vs Reorder Thresholds ({target_sku} & {secondary_sku})",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax1.set_ylabel("Available Stock (Units)", fontsize=10, fontweight="bold", color="#334155")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax1.legend(loc="upper right", framealpha=0.95, edgecolor="#E2E8F0", fontsize=9)

    # ========================================================================
    # PANEL 2: Demand Forecast vs Actual Daily Sales (SMA Overlaid)
    # ========================================================================
    ax2 = axes[1]
    ax2.set_facecolor("#FFFFFF")
    ax2.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1")

    # Prepare actual sales and SMA for target SKU
    dates = sku1_data["dt"].to_numpy()
    actual_sales = sku1_data["units_sold"].to_numpy(dtype=np.float64)
    sma_7 = simple_moving_average(actual_sales, window=7, mode="same")

    # Bar chart for actual daily sales
    ax2.bar(
        dates,
        actual_sales,
        color="#93C5FD",
        alpha=0.6,
        width=0.7,
        label="Actual Daily Sales (Units)",
    )

    # Trailing 7-day SMA line
    ax2.plot(
        dates,
        sma_7,
        color="#1D4ED8",
        linewidth=2.5,
        label="7-Day Simple Moving Average (SMA Trend)",
    )

    # Next 7-Day Forecast Horizon projection
    last_dt = sku1_data["dt"].max()
    future_dates = [last_dt + pd.Timedelta(days=i) for i in range(1, 8)]
    forecast_info = forecast_sku(target_sku, actual_sales, current_stock=int(sku1_data["stock_level"].iloc[-1]))
    forecast_projections = forecast_info["daily_forecast"]

    # Connect latest actual to first forecast point
    proj_dates = [last_dt] + future_dates
    proj_values = [sma_7[-1]] + list(forecast_projections)

    ax2.plot(
        proj_dates,
        proj_values,
        color="#EA580C",
        linewidth=2.5,
        linestyle="--",
        marker="o",
        markersize=4,
        label=f"Next 7-Day Forecast Projection ({forecast_info['total_forecast_demand']:.1f} total units)",
    )

    # Highlight forecast zone
    ax2.axvspan(last_dt, proj_dates[-1], color="#FFEDD5", alpha=0.45, label="Forecast Horizon (Future 7 Days)")

    ax2.set_title(
        f"Chart 2: Demand Forecast vs Actual Sales for {target_sku} ({sku1_data['name'].iloc[0]})",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax2.set_ylabel("Sales Volume (Units/Day)", fontsize=10, fontweight="bold", color="#334155")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.legend(loc="upper left", framealpha=0.95, edgecolor="#E2E8F0", fontsize=9)

    # ========================================================================
    # PANEL 3: Category Inventory Turnover Ratio Bar Chart
    # ========================================================================
    ax3 = axes[2]
    ax3.set_facecolor("#FFFFFF")
    ax3.grid(True, linestyle="--", alpha=0.5, color="#CBD5E1", axis="y")

    categories = cat_summary["category"].tolist()
    turnovers = cat_summary["turnover_ratio"].tolist()
    ranks = cat_summary["velocity_rank"].tolist()

    # Color bars according to velocity status
    bar_colors = ["#059669" if r == "Fast-Moving" else "#D97706" for r in ranks]

    bars = ax3.bar(categories, turnovers, color=bar_colors, width=0.45, edgecolor="#334155", linewidth=0.8)

    # Add data labels on bars
    for bar, turnover, rank, dsi in zip(bars, turnovers, ranks, cat_summary["dsi_days"]):
        height = bar.get_height()
        ax3.annotate(
            f"{turnover:.2f}x\n({rank})\nDSI: {dsi:.1f}d",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )

    # Add benchmark reference line (median turnover)
    median_val = float(cat_summary["turnover_ratio"].median())
    ax3.axhline(
        y=median_val,
        color="#475569",
        linestyle=":",
        linewidth=1.5,
        label=f"Median Turnover Benchmark ({median_val:.2f}x)",
    )

    ax3.set_title(
        "Chart 3: Category-Wise Inventory Turnover Ratio & Velocity Classification (COGS / Avg Inv)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=8,
    )
    ax3.set_ylabel("Turnover Ratio (x)", fontsize=10, fontweight="bold", color="#334155")
    ax3.set_ylim(0, max(turnovers) * 1.35)
    ax3.legend(loc="upper right", framealpha=0.95, edgecolor="#E2E8F0", fontsize=9)

    # Save figure to disk
    plt.savefig(save_target, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"[DASHBOARD] High-resolution dashboard successfully saved to '{save_target}'")
    return save_target


# ============================================================================
# Standalone Execution and Verification
# ============================================================================

def main() -> None:
    """Run standalone dashboard generation and assert output file exists and is non-empty."""
    print("=" * 70)
    print("RETAIL INVENTORY TOOL - DASHBOARD MODULE VALIDATION")
    print("=" * 70)

    saved_path = generate_dashboard()

    assert saved_path.exists(), f"Dashboard image was not created at {saved_path}"
    file_size_kb = saved_path.stat().st_size / 1024
    assert file_size_kb > 50, f"Dashboard file size unexpectedly small: {file_size_kb:.1f} KB"

    print(f"\n[PASS] Dashboard verified: '{saved_path.name}' ({file_size_kb:.1f} KB)")
    print("Subplots included:")
    print("  1. Stock-Level Trend with Reorder Point (ROP) & Stockout Callout")
    print("  2. Demand Forecast vs Actual Daily Sales with 7-Day SMA Projection")
    print("  3. Category Inventory Turnover Ratio with Velocity Color-Coding")
    print("\nAll dashboard tests passed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
