"""
forecast.py
===========
Retail Inventory & Demand Forecasting Tool (Project P7 - Group G07)

Demand forecasting engine powered exclusively by NumPy.
Implements:
  - Historical average daily sales calculation
  - Simple Moving Average (SMA) smoothing with configurable windows (3 or 7 days)
    implemented via `np.convolve`
  - Multi-day demand projections (next 7 days)
  - Stock runout estimation (days of stock remaining)
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


# ============================================================================
# 1. Core NumPy Moving Average and Demand Functions
# ============================================================================

def calculate_historical_avg_daily(sales_series: Union[List[float], np.ndarray]) -> float:
    """Compute the historical average daily sales using NumPy.

    Formula:
        mean_sales = sum(sales) / N

    Parameters:
        sales_series: Array-like sequence of daily sales quantities.

    Returns:
        Average daily sales as a float. Returns 0.0 for empty series.
    """
    arr = np.asarray(sales_series, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr))


def simple_moving_average(
    sales_series: Union[List[float], np.ndarray],
    window: int = 7,
    mode: str = "same",
) -> np.ndarray:
    """Compute Simple Moving Average (SMA) of daily sales using NumPy `np.convolve`.

    Mathematical Formulation:
        SMA_t = (1 / W) * sum_{k=0}^{W-1} S_{t-k}

    Implementation Details:
        A uniform box filter weight kernel `weights = np.ones(window) / window`
        is convolved with the 1D sales array.

    Parameters:
        sales_series: 1D array-like series of historical daily sales.
        window: Size of the rolling window in days (default 7; e.g. 3 or 7).
        mode: Convolution mode:
              - 'same': Output length matches input series (centered/padded).
              - 'valid': Output length is len(series) - window + 1 (no boundary effects).

    Returns:
        NumPy 1D array of SMA-smoothed sales values.
    """
    arr = np.asarray(sales_series, dtype=np.float64)

    if arr.size == 0:
        return np.array([], dtype=np.float64)

    if window <= 0:
        raise ValueError(f"Moving average window must be positive, got {window}")

    if window > arr.size:
        warnings.warn(
            f"Window size ({window}) exceeds series length ({arr.size}). "
            f"Falling back to global mean."
        )
        return np.full_like(arr, fill_value=np.mean(arr), dtype=np.float64)

    # Uniform convolution kernel of shape (window,)
    weights = np.ones(window, dtype=np.float64) / float(window)

    if mode == "valid":
        return np.convolve(arr, weights, mode="valid")

    # For mode='same' with proper causal tracking (no lookahead into future days),
    # we compute the trailing moving average using cumulative sums or causal slicing.
    # Trailing SMA at index i averages arr[max(0, i - window + 1) : i + 1].
    n = arr.size
    trailing_sma = np.zeros(n, dtype=np.float64)
    for i in range(n):
        start_idx = max(0, i - window + 1)
        trailing_sma[i] = np.mean(arr[start_idx : i + 1])

    return trailing_sma


def calculate_days_of_stock(current_stock: int, daily_demand_rate: float) -> float:
    """Calculate the estimated days of stock remaining before a stockout occurs.

    Formula:
        Days of Stock = Current Stock / Daily Demand Rate

    Parameters:
        current_stock: Present on-hand inventory count.
        daily_demand_rate: Expected units consumed per day.

    Returns:
        Days of stock as a float. Returns 0.0 if stock is 0.
        Returns float('inf') if demand rate is 0.
    """
    if current_stock <= 0:
        return 0.0

    if daily_demand_rate <= 0.0:
        return float("inf")

    return float(current_stock / daily_demand_rate)


# ============================================================================
# 2. End-to-End SKU Forecast Pipeline
# ============================================================================

def forecast_sku(
    sku: str,
    sales_series: Union[List[float], np.ndarray],
    current_stock: int,
    window: int = 7,
    horizon_days: int = 7,
) -> Dict[str, Any]:
    """Perform demand forecasting and stock runout estimation for an individual SKU.

    Steps:
      1. Compute historical overall average daily sales.
      2. Compute trailing Simple Moving Average (SMA) across the timeline.
      3. Use latest SMA value as the base projection rate for the upcoming horizon.
      4. Project daily demand for the next `horizon_days` (e.g. 7 days).
      5. Estimate remaining days of inventory based on the forecast rate.

    Parameters:
        sku: Standardised SKU identifier.
        sales_series: Chronological historical daily sales units.
        current_stock: Units currently available in inventory.
        window: Rolling SMA window (days, e.g. 3 or 7).
        horizon_days: Number of future days to forecast (default 7).

    Returns:
        Dictionary containing forecast metrics and projections.
    """
    arr = np.asarray(sales_series, dtype=np.float64)
    hist_avg = calculate_historical_avg_daily(arr)

    sma_series = simple_moving_average(arr, window=window, mode="same")
    latest_sma = float(sma_series[-1]) if sma_series.size > 0 else hist_avg

    # Projected demand rate (weighted 70% latest SMA trend, 30% long-term historical average
    # to maintain responsiveness while preventing distortion from transient outliers)
    forecast_daily_rate = float(0.70 * latest_sma + 0.30 * hist_avg) if hist_avg > 0 else latest_sma

    # Forecast for each of the next N days
    daily_projections = np.full(horizon_days, fill_value=forecast_daily_rate, dtype=np.float64)
    total_horizon_demand = float(np.sum(daily_projections))

    # Calculate days of stock remaining
    days_remaining = calculate_days_of_stock(current_stock, forecast_daily_rate)

    return {
        "sku": sku,
        "historical_avg_daily": round(hist_avg, 2),
        "latest_sma": round(latest_sma, 2),
        "forecast_daily_rate": round(forecast_daily_rate, 2),
        "horizon_days": horizon_days,
        "daily_forecast": np.round(daily_projections, 2),
        "total_forecast_demand": round(total_horizon_demand, 2),
        "current_stock": current_stock,
        "days_of_stock": round(days_remaining, 1) if days_remaining != float("inf") else 999.0,
        "sma_series": sma_series,
    }


def forecast_all_skus(
    sales_df: pd.DataFrame,
    current_inventory: Dict[str, Dict[str, Any]],
    window: int = 7,
    horizon_days: int = 7,
) -> Dict[str, Dict[str, Any]]:
    """Generate forecasts for all SKUs present in the sales history and inventory.

    Parameters:
        sales_df: DataFrame with columns ['date', 'sku', 'units_sold'].
        current_inventory: Dict of current stock metadata from inventory module.
        window: Rolling SMA window in days.
        horizon_days: Number of days forward to project.

    Returns:
        Dictionary mapping sku -> forecast result dict.
    """
    results: Dict[str, Dict[str, Any]] = {}
    grouped = sales_df.groupby("sku")

    for sku, item in current_inventory.items():
        if sku in grouped.groups:
            sku_data = grouped.get_group(sku).sort_values("date")
            sales_arr = sku_data["units_sold"].to_numpy(dtype=np.float64)
        else:
            sales_arr = np.array([0.0], dtype=np.float64)

        current_stock = item["stock"]
        forecast_res = forecast_sku(
            sku=sku,
            sales_series=sales_arr,
            current_stock=current_stock,
            window=window,
            horizon_days=horizon_days,
        )
        forecast_res["name"] = item.get("name", "Unknown")
        forecast_res["category"] = item.get("category", "General")
        forecast_res["reorder_point"] = item.get("reorder_point", 0)
        forecast_res["lead_time_days"] = item.get("lead_time_days", 0)
        results[sku] = forecast_res

    return results


# ============================================================================
# Standalone Verification and Demonstration
# ============================================================================

def run_tests() -> None:
    """Execute unit verification tests for moving average and forecasting logic."""
    print("=" * 70)
    print("RETAIL INVENTORY TOOL - FORECASTING MODULE VALIDATION")
    print("=" * 70)

    # 1. Test SMA with known deterministic sequence
    test_sales = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    # 3-day valid SMA:
    # [ (10+20+30)/3=20, (20+30+40)/3=30, (30+40+50)/3=40 ]
    sma_valid = simple_moving_average(test_sales, window=3, mode="valid")
    expected_valid = np.array([20.0, 30.0, 40.0])
    assert np.allclose(sma_valid, expected_valid), f"SMA valid failed: {sma_valid} vs {expected_valid}"
    print(f"\n1. 3-Day Valid SMA Verification:\n   Input: {test_sales.tolist()}\n   Output: {sma_valid.tolist()} [PASS]")

    # Trailing SMA (mode='same'):
    # Day 0: 10/1 = 10.0
    # Day 1: (10+20)/2 = 15.0
    # Day 2: (10+20+30)/3 = 20.0
    # Day 3: (20+30+40)/3 = 30.0
    # Day 4: (30+40+50)/3 = 40.0
    sma_trailing = simple_moving_average(test_sales, window=3, mode="same")
    expected_trailing = np.array([10.0, 15.0, 20.0, 30.0, 40.0])
    assert np.allclose(sma_trailing, expected_trailing), f"SMA trailing failed: {sma_trailing}"
    print(f"\n2. 3-Day Trailing SMA Verification:\n   Output: {sma_trailing.tolist()} [PASS]")

    # 2. Test Days of Stock Calculation
    assert calculate_days_of_stock(100, 10.0) == 10.0
    assert calculate_days_of_stock(0, 5.0) == 0.0
    assert calculate_days_of_stock(50, 0.0) == float("inf")
    print("\n3. Days of Stock Edge Cases [PASS]")

    # 3. Test Full Forecast Pipeline on Synthetic Sales CSV
    from generate_data import load_dataset
    from inventory import get_inventory, reset_inventory

    reset_inventory()
    sales_df, _ = load_dataset()
    current_inv = get_inventory()

    forecasts = forecast_all_skus(sales_df, current_inv, window=7, horizon_days=7)

    print("\n4. 7-Day Demand Forecast & Stock Runout Report (7-Day SMA):")
    print(f"{'SKU':<14} {'Product Name':<32} {'Hist Avg':<9} {'Latest SMA':<11} {'7-Day F/Cast':<13} {'Stock':<6} {'Runout (Days)':<14}")
    print("-" * 105)

    for sku, f in forecasts.items():
        print(
            f"{sku:<14} {f['name'][:30]:<32} {f['historical_avg_daily']:<9.1f} "
            f"{f['latest_sma']:<11.1f} {f['total_forecast_demand']:<13.1f} "
            f"{f['current_stock']:<6} {f['days_of_stock']:<14.1f}"
        )

    assert len(forecasts) == len(current_inv), "All SKUs must have generated forecasts"
    print("\nAll forecasting tests passed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
