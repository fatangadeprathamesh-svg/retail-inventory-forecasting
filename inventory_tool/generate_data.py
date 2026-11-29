"""
generate_data.py
================
Retail Inventory & Demand Forecasting Tool (Project P7 - Group G07)

Synthetic sales data generator that creates realistic historical transactions across
60-90 days, 9 SKUs, and 4 categories (Electronics, Grocery, Clothing, Home).
Features:
  - Reproducible generation with seeded NumPy random generator (seed=42)
  - Weekly seasonality (weekend sales boost)
  - Explicit simulated stockout event (stock reaches 0)
  - Explicit simulated supplier restock event (+80 units)
  - Export to CSV in the `data/` directory for analytical pipelines.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from inventory import DEFAULT_CATALOG, reset_inventory


# Directory configuration
CURRENT_DIR = Path(__file__).resolve().parent
DATA_DIR = CURRENT_DIR / "data"


def generate_sales_data(
    days: int = 75,
    start_date_str: str = "2026-01-01",
    seed: int = 42,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic daily sales and transaction history for retail SKUs.

    Parameters:
        days: Duration of historical simulation (between 60 and 90 days recommended).
        start_date_str: Starting date in 'YYYY-MM-DD' format.
        seed: Random seed for reproducibility.
        save_csv: If True, saves outputs to `data/sales_history.csv` and `data/transactions.csv`.

    Returns:
        Tuple of (sales_df, transactions_df):
            - sales_df: Daily aggregated sales and stock levels per SKU.
            - transactions_df: Granular event ledger (SALE, RESTOCK, STOCKOUT).
    """
    np.random.seed(seed)
    start_date = datetime.strptime(start_date_str, "%Y-%m-%d")

    # Catalog baseline configuration with base daily demand
    # Fast-moving items: USB Cable, Almonds, T-Shirt
    # Medium-moving: Mouse, Water Bottle, Olive Oil
    # Slow-moving: Keyboard, Jeans, Bed Sheet
    catalog_config: Dict[str, Dict[str, Any]] = {
        "SKU-ELE-0042": {**DEFAULT_CATALOG["SKU-ELE-0042"], "base_demand": 6.5, "init_stock": 120},
        "SKU-ELE-0105": {**DEFAULT_CATALOG["SKU-ELE-0105"], "base_demand": 3.0, "init_stock": 80},
        "SKU-ELE-0210": {**DEFAULT_CATALOG["SKU-ELE-0210"], "base_demand": 14.0, "init_stock": 250},
        "SKU-GRO-0005": {**DEFAULT_CATALOG["SKU-GRO-0005"], "base_demand": 11.0, "init_stock": 90},
        "SKU-GRO-0012": {**DEFAULT_CATALOG["SKU-GRO-0012"], "base_demand": 4.5, "init_stock": 70},
        "SKU-CLO-0100": {**DEFAULT_CATALOG["SKU-CLO-0100"], "base_demand": 8.0, "init_stock": 140},
        "SKU-CLO-0155": {**DEFAULT_CATALOG["SKU-CLO-0155"], "base_demand": 2.5, "init_stock": 50},
        "SKU-HOM-0077": {**DEFAULT_CATALOG["SKU-HOM-0077"], "base_demand": 5.0, "init_stock": 100},
        "SKU-HOM-0120": {**DEFAULT_CATALOG["SKU-HOM-0120"], "base_demand": 2.0, "init_stock": 45},
    }

    # Tracking states
    current_stocks = {sku: cfg["init_stock"] for sku, cfg in catalog_config.items()}
    sales_records: List[Dict[str, Any]] = []
    transaction_records: List[Dict[str, Any]] = []

    # Target designated SKUs for explicit simulated events:
    # 1. Stockout SKU: SKU-GRO-0005 (Almonds) runs out of stock around Day 30-33
    # 2. Restock SKU: SKU-GRO-0005 receives a large emergency shipment of +100 units on Day 34
    stockout_sku = "SKU-GRO-0005"
    stockout_day = 30
    restock_day = 34
    restock_qty = 100

    for day_idx in range(days):
        current_date = start_date + timedelta(days=day_idx)
        date_str = current_date.strftime("%Y-%m-%d")
        weekday = current_date.weekday()  # Monday=0, Sunday=6

        # Weekly Seasonality: Friday(4), Saturday(5), Sunday(6) experience higher footfall (+40%)
        # Mid-week (Tue/Wed) is slightly calmer (0.85x)
        if weekday in (4, 5, 6):
            seasonality_factor = 1.40
        elif weekday in (1, 2):
            seasonality_factor = 0.85
        else:
            seasonality_factor = 1.00

        # Handle explicit restock event for stockout_sku
        if day_idx == restock_day:
            current_stocks[stockout_sku] += restock_qty
            transaction_records.append({
                "date": date_str,
                "sku": stockout_sku,
                "type": "RESTOCK",
                "qty": restock_qty,
                "stock_after": current_stocks[stockout_sku],
            })

        for sku, meta in catalog_config.items():
            base = meta["base_demand"]
            # Generate demand from Poisson distribution modulated by seasonality
            lambda_param = max(0.5, base * seasonality_factor)
            raw_demand = int(np.random.poisson(lam=lambda_param))

            # Simulate stockout conditions for stockout_sku leading up to stockout_day
            if sku == stockout_sku and (stockout_day - 3 <= day_idx < stockout_day):
                raw_demand = int(raw_demand * 2.2)  # High demand surge

            available_stock = current_stocks[sku]

            # Regular automated supplier replenishment when stock drops below 60% of reorder point
            # (Suppressed for stockout_sku around the stockout window to allow the stockout to manifest)
            allow_regular_restock = not (sku == stockout_sku and day_idx < restock_day)
            if allow_regular_restock and available_stock <= int(meta["reorder_point"] * 0.7):
                supplier_batch = int(meta["base_demand"] * meta["lead_time_days"] * 3.5)
                current_stocks[sku] += supplier_batch
                available_stock = current_stocks[sku]
                transaction_records.append({
                    "date": date_str,
                    "sku": sku,
                    "type": "RESTOCK",
                    "qty": supplier_batch,
                    "stock_after": available_stock,
                })

            # Determine actual units sold vs stock availability
            if available_stock <= 0:
                units_sold = 0
                actual_stock = 0
            elif raw_demand >= available_stock:
                # Stock is completely depleted today
                units_sold = available_stock
                actual_stock = 0
                current_stocks[sku] = 0
            else:
                units_sold = raw_demand
                actual_stock = available_stock - units_sold
                current_stocks[sku] = actual_stock

            # Log sale transaction if units were sold
            if units_sold > 0:
                transaction_records.append({
                    "date": date_str,
                    "sku": sku,
                    "type": "SALE",
                    "qty": units_sold,
                    "stock_after": actual_stock,
                })

            # Record daily aggregated snapshot
            sales_records.append({
                "date": date_str,
                "sku": sku,
                "name": meta["name"],
                "category": meta["category"],
                "units_sold": units_sold,
                "stock_level": actual_stock,
                "unit_cost": meta["unit_cost"],
                "unit_price": meta["unit_price"],
                "reorder_point": meta["reorder_point"],
            })

    sales_df = pd.DataFrame(sales_records)
    transactions_df = pd.DataFrame(transaction_records)

    # Save to CSV files if requested
    if save_csv:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        sales_path = DATA_DIR / "sales_history.csv"
        tx_path = DATA_DIR / "transactions.csv"
        catalog_path = DATA_DIR / "catalog.csv"

        sales_df.to_csv(sales_path, index=False)
        transactions_df.to_csv(tx_path, index=False)

        # Also write catalog summary table
        catalog_rows = []
        for sku, meta in catalog_config.items():
            catalog_rows.append({
                "sku": sku,
                "name": meta["name"],
                "category": meta["category"],
                "unit_cost": meta["unit_cost"],
                "unit_price": meta["unit_price"],
                "reorder_point": meta["reorder_point"],
                "lead_time_days": meta["lead_time_days"],
                "initial_stock": meta["init_stock"],
            })
        pd.DataFrame(catalog_rows).to_csv(catalog_path, index=False)

        print(f"[DATA GENERATOR] Saved {len(sales_df)} daily records to '{sales_path}'")
        print(f"[DATA GENERATOR] Saved {len(transactions_df)} transactions to '{tx_path}'")
        print(f"[DATA GENERATOR] Saved catalog reference to '{catalog_path}'")

    return sales_df, transactions_df


def load_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load sales history and transactions from CSV, or generate fresh if not found."""
    sales_path = DATA_DIR / "sales_history.csv"
    tx_path = DATA_DIR / "transactions.csv"

    if sales_path.exists() and tx_path.exists():
        sales_df = pd.read_csv(sales_path)
        tx_df = pd.read_csv(tx_path)
        return sales_df, tx_df

    return generate_sales_data(days=75, seed=42, save_csv=True)


# ============================================================================
# Standalone Execution and Verification
# ============================================================================

def main() -> None:
    """Generate datasets and print diagnostic confirmation of required features."""
    print("=" * 70)
    print("RETAIL INVENTORY TOOL - DATA GENERATION VALIDATION")
    print("=" * 70)

    sales_df, tx_df = generate_sales_data(days=75, seed=42, save_csv=True)

    print(f"\n1. Generated sales records: {len(sales_df):,} rows across {sales_df['sku'].nunique()} SKUs")
    print(f"   Date range: {sales_df['date'].min()} to {sales_df['date'].max()} (75 days)")
    print(f"   Categories: {list(sales_df['category'].unique())}")

    # Verify Stockout Event
    stockouts = sales_df[sales_df["stock_level"] == 0]
    print(f"\n2. Stockout Events Detected: {len(stockouts)} instances")
    assert len(stockouts) > 0, "At least one stockout event must be present"
    sample_stockout = stockouts.iloc[0]
    print(f"   [PASS] Stockout verified for {sample_stockout['sku']} ({sample_stockout['name']}) on {sample_stockout['date']}")

    # Verify Restock Event
    restocks = tx_df[tx_df["type"] == "RESTOCK"]
    print(f"\n3. Restock Events Detected: {len(restocks)} instances")
    assert len(restocks) > 0, "At least one restock event must be present"
    sample_restock = restocks.iloc[0]
    print(f"   [PASS] Restock verified: +{sample_restock['qty']} units for {sample_restock['sku']} on {sample_restock['date']}")

    # Verify Weekly Seasonality
    sales_df["day_name"] = pd.to_datetime(sales_df["date"]).dt.day_name()
    weekend_mean = sales_df[sales_df["day_name"].isin(["Friday", "Saturday", "Sunday"])]["units_sold"].mean()
    weekday_mean = sales_df[~sales_df["day_name"].isin(["Friday", "Saturday", "Sunday"])]["units_sold"].mean()
    print(f"\n4. Weekly Seasonality Verification:")
    print(f"   Weekend Mean Daily Sales: {weekend_mean:.2f} units")
    print(f"   Weekday Mean Daily Sales: {weekday_mean:.2f} units")
    print(f"   Weekend Surge: +{((weekend_mean / weekday_mean) - 1) * 100:.1f}%")
    assert weekend_mean > weekday_mean, "Weekend sales should reflect higher seasonality"
    print("   [PASS] Weekly cyclical seasonality confirmed.")

    print("\nDataset generation completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
