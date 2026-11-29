"""
analysis.py
===========
Retail Inventory & Demand Forecasting Tool (Project P7 - Group G07)

Inventory turnover and financial performance analysis module using Pandas.
Calculates:
  - Cost of Goods Sold (COGS)
  - Average Inventory Value
  - Inventory Turnover Ratio = COGS / Average Inventory Value
  - Days Sales of Inventory (DSI)
  - Category-level grouping and velocity ranking (Fast-Moving vs Slow-Moving).
"""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd


# ============================================================================
# 1. Turnover and Financial Metric Calculations
# ============================================================================

def calculate_turnover_metrics(sales_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute financial and turnover metrics at both Category and SKU granularities.

    Formulas:
        COGS (Cost of Goods Sold) = sum(units_sold * unit_cost)
        Revenue                   = sum(units_sold * unit_price)
        Gross Profit              = Revenue - COGS
        Gross Margin %            = (Gross Profit / Revenue) * 100
        Daily Inventory Value     = stock_level * unit_cost
        Average Inventory Value   = mean(Daily Inventory Value across all days)
        Inventory Turnover Ratio  = COGS / Average Inventory Value
        Days Sales of Inventory   = (Total Days in Period) / Turnover Ratio

    Parameters:
        sales_df: DataFrame with columns:
                  ['date', 'sku', 'category', 'units_sold', 'stock_level', 'unit_cost', 'unit_price']

    Returns:
        Tuple of (category_summary_df, sku_summary_df).
    """
    df = sales_df.copy()

    # Derived daily financial columns
    df["cogs"] = df["units_sold"] * df["unit_cost"]
    df["revenue"] = df["units_sold"] * df["unit_price"]
    df["inv_value"] = df["stock_level"] * df["unit_cost"]

    total_days = df["date"].nunique()
    if total_days == 0:
        total_days = 1

    # ------------------------------------------------------------------------
    # A. Category-Level Aggregation
    # ------------------------------------------------------------------------
    # Daily category inventory value is the sum of inventory values for all SKUs in that category on each date
    daily_cat_inv = df.groupby(["date", "category"])["inv_value"].sum().reset_index()
    avg_cat_inv = daily_cat_inv.groupby("category")["inv_value"].mean().rename("avg_inventory_value")

    cat_totals = df.groupby("category").agg(
        total_units_sold=("units_sold", "sum"),
        total_revenue=("revenue", "sum"),
        cogs=("cogs", "sum"),
        sku_count=("sku", "nunique"),
    )

    cat_summary = cat_totals.join(avg_cat_inv)

    # Compute Turnover Ratio: COGS / Avg Inventory Value
    cat_summary["turnover_ratio"] = cat_summary["cogs"] / cat_summary["avg_inventory_value"].replace(0, np.nan)
    cat_summary["turnover_ratio"] = cat_summary["turnover_ratio"].fillna(0.0)

    # Days Sales of Inventory (DSI): days it takes to turn inventory into sales
    cat_summary["dsi_days"] = np.where(
        cat_summary["turnover_ratio"] > 0,
        total_days / cat_summary["turnover_ratio"],
        999.0,
    )

    # Gross Margin %
    cat_summary["gross_margin_pct"] = np.where(
        cat_summary["total_revenue"] > 0,
        ((cat_summary["total_revenue"] - cat_summary["cogs"]) / cat_summary["total_revenue"]) * 100.0,
        0.0,
    )

    # Velocity Ranking:
    # Categories with turnover above the median are 'Fast-Moving', otherwise 'Slow-Moving'
    median_turnover = cat_summary["turnover_ratio"].median()
    cat_summary["velocity_rank"] = np.where(
        cat_summary["turnover_ratio"] >= median_turnover,
        "Fast-Moving",
        "Slow-Moving",
    )

    # Sort descending by turnover
    cat_summary = cat_summary.sort_values(by="turnover_ratio", ascending=False).reset_index()

    # ------------------------------------------------------------------------
    # B. SKU-Level Aggregation
    # ------------------------------------------------------------------------
    daily_sku_inv = df.groupby(["date", "sku"])["inv_value"].sum().reset_index()
    avg_sku_inv = daily_sku_inv.groupby("sku")["inv_value"].mean().rename("avg_inventory_value")

    sku_totals = df.groupby(["sku", "name", "category"]).agg(
        total_units_sold=("units_sold", "sum"),
        total_revenue=("revenue", "sum"),
        cogs=("cogs", "sum"),
        unit_cost=("unit_cost", "first"),
        unit_price=("unit_price", "first"),
    ).reset_index().set_index("sku")

    sku_summary = sku_totals.join(avg_sku_inv)
    sku_summary["turnover_ratio"] = sku_summary["cogs"] / sku_summary["avg_inventory_value"].replace(0, np.nan)
    sku_summary["turnover_ratio"] = sku_summary["turnover_ratio"].fillna(0.0)

    sku_summary["velocity_rank"] = np.where(
        sku_summary["turnover_ratio"] >= sku_summary["turnover_ratio"].median(),
        "Fast-Moving",
        "Slow-Moving",
    )

    sku_summary = sku_summary.sort_values(by="turnover_ratio", ascending=False).reset_index()

    return cat_summary, sku_summary


# ============================================================================
# 2. Report Formatter and Printer
# ============================================================================

def print_turnover_analysis(cat_summary: pd.DataFrame, sku_summary: Optional[pd.DataFrame] = None) -> None:
    """Print beautifully aligned analytical tables for Category & SKU turnover."""
    print("\n" + "=" * 95)
    print("               CATEGORY-WISE INVENTORY TURNOVER & PERFORMANCE REPORT")
    print("=" * 95)
    print(
        f"{'CATEGORY':<14} {'UNITS SOLD':<12} {'REVENUE ($)':<14} {'COGS ($)':<12} "
        f"{'AVG INV ($)':<14} {'TURNOVER':<10} {'DSI (DAYS)':<12} {'VELOCITY':<12}"
    )
    print("-" * 95)

    for _, row in cat_summary.iterrows():
        print(
            f"{row['category']:<14} "
            f"{int(row['total_units_sold']):<12,d} "
            f"${row['total_revenue']:<13,.2f} "
            f"${row['cogs']:<11,.2f} "
            f"${row['avg_inventory_value']:<13,.2f} "
            f"{row['turnover_ratio']:<10.2f} "
            f"{row['dsi_days']:<12.1f} "
            f"[{row['velocity_rank']}]"
        )
    print("=" * 95)

    if sku_summary is not None:
        print("\n" + "=" * 95)
        print("                        TOP 5 FAST-MOVING SKUs")
        print("=" * 95)
        print(f"{'SKU':<14} {'PRODUCT NAME':<30} {'CATEGORY':<13} {'COGS ($)':<12} {'TURNOVER':<10} {'RANK':<12}")
        print("-" * 95)
        for _, row in sku_summary.head(5).iterrows():
            print(
                f"{row['sku']:<14} "
                f"{row['name'][:28]:<30} "
                f"{row['category']:<13} "
                f"${row['cogs']:<11,.2f} "
                f"{row['turnover_ratio']:<10.2f} "
                f"[{row['velocity_rank']}]"
            )
        print("=" * 95)


# ============================================================================
# Standalone Verification and Demonstration
# ============================================================================

def run_tests() -> None:
    """Execute validation tests for turnover analysis against synthetic dataset."""
    print("=" * 70)
    print("RETAIL INVENTORY TOOL - ANALYSIS MODULE VALIDATION")
    print("=" * 70)

    from generate_data import load_dataset

    sales_df, _ = load_dataset()
    cat_summary, sku_summary = calculate_turnover_metrics(sales_df)

    # 1. Assertions on Category Summary
    assert not cat_summary.empty, "Category summary must not be empty"
    assert len(cat_summary) == 4, f"Expected 4 categories, found {len(cat_summary)}"
    assert "Fast-Moving" in cat_summary["velocity_rank"].values, "Must have Fast-Moving categories"
    assert "Slow-Moving" in cat_summary["velocity_rank"].values, "Must have Slow-Moving categories"

    # Mathematical consistency checks
    for _, row in cat_summary.iterrows():
        expected_turnover = row["cogs"] / row["avg_inventory_value"]
        assert np.isclose(row["turnover_ratio"], expected_turnover, rtol=1e-3), "Turnover formula mismatch!"

    print("\n1. Mathematical Consistency Check: COGS / Avg Inv Value matches turnover ratio [PASS]")

    # 2. Print Analysis
    print_turnover_analysis(cat_summary, sku_summary)

    print("\nAll turnover analysis tests passed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
