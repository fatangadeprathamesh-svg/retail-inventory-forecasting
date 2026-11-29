"""
alerts.py
=========
Retail Inventory & Demand Forecasting Tool (Project P7 - Group G07)

Automated inventory alert rule engine.
Evaluates stock levels against dynamic Reorder Points (ROP) and forecast demand
using plain, beginner-friendly control structures (if/elif/else, for loops).

Alert Rules:
  - stock == 0                    -> "STOCKOUT"
  - stock <= reorder_point        -> "REORDER NOW"
  - stock <= 1.5 * reorder_point  -> "LOW STOCK"
  - stock far above forecast      -> "OVERSTOCK"
  - otherwise                     -> "OK"
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


# ============================================================================
# 1. Dynamic Reorder Point (ROP) Calculation
# ============================================================================

def compute_reorder_point(
    avg_daily_demand: float,
    lead_time_days: int,
    safety_stock: Optional[float] = None,
) -> int:
    """Calculate the operational Reorder Point (ROP).

    Formula:
        ROP = (Average Daily Demand * Lead Time Days) + Safety Stock

    If safety_stock is not explicitly provided, a standard buffer of
    2 days of average demand is assumed:
        Safety Stock = Average Daily Demand * 2.0

    Parameters:
        avg_daily_demand: Expected units consumed per day.
        lead_time_days: Supplier transit/fulfillment delay in days.
        safety_stock: Buffer stock held against demand volatility.

    Returns:
        Integer Reorder Point threshold (rounded up, minimum 1).
    """
    if avg_daily_demand < 0:
        avg_daily_demand = 0.0

    if lead_time_days < 0:
        lead_time_days = 0

    if safety_stock is None:
        # Default safety stock = 2 days of buffer demand
        buffer = avg_daily_demand * 2.0
    else:
        buffer = max(0.0, float(safety_stock))

    lead_time_demand = avg_daily_demand * float(lead_time_days)
    rop = int(round(lead_time_demand + buffer))

    return max(1, rop)


# ============================================================================
# 2. Alert Classification Rule Engine (Plain Control Structures)
# ============================================================================

def evaluate_stock_alert(
    current_stock: int,
    reorder_point: int,
    forecast_7day_demand: float,
) -> Dict[str, Any]:
    """Evaluate inventory condition and determine alert level and replenishment advice

    using plain control structures (if / elif / else).

    Rules:
        1. stock == 0:
           Status: 'STOCKOUT' -> Urgent replenishment needed immediately.
        2. stock <= reorder_point:
           Status: 'REORDER NOW' -> Below safety replenishment threshold.
        3. stock <= 1.5 * reorder_point:
           Status: 'LOW STOCK' -> Approaching threshold; place purchase orders soon.
        4. stock > 3.0 * reorder_point and stock > 2.5 * forecast_7day_demand:
           Status: 'OVERSTOCK' -> Working capital tied up; consider discount/promotion.
        5. Otherwise:
           Status: 'OK' -> Healthy inventory level.

    Parameters:
        current_stock: Units currently on-hand.
        reorder_point: Calculated or configured ROP threshold.
        forecast_7day_demand: Total forecasted demand over next 7 days.

    Returns:
        Dictionary with keys:
            - status (str): Alert classification label
            - priority (int): Numeric severity (1=highest, 5=lowest)
            - suggested_reorder_qty (int): Recommended order quantity
            - message (str): Clear plain-language explanation
    """
    status: str
    priority: int
    suggested_reorder_qty: int
    message: str

    # Explicit control structures as required by project specification
    if current_stock == 0:
        status = "STOCKOUT"
        priority = 1
        # Order enough to cover 2 cycles of ROP
        suggested_reorder_qty = max(20, int(round(2.0 * reorder_point)))
        message = "CRITICAL: Stock is completely exhausted! Place emergency reorder immediately."

    elif current_stock <= reorder_point:
        status = "REORDER NOW"
        priority = 2
        # Replenish back to target level (2.0 * ROP)
        target_stock = int(round(2.0 * reorder_point))
        suggested_reorder_qty = max(10, target_stock - current_stock)
        message = f"URGENT: Stock ({current_stock}) is at or below reorder point ({reorder_point}). Order replenishment."

    elif current_stock <= int(round(1.5 * reorder_point)):
        status = "LOW STOCK"
        priority = 3
        # Suggested buffer order
        target_stock = int(round(1.5 * reorder_point))
        suggested_reorder_qty = max(0, target_stock - current_stock)
        message = f"WARNING: Stock ({current_stock}) is within 1.5x of reorder point ({reorder_point}). Monitor closely."

    elif (current_stock > int(round(3.0 * reorder_point))) and (current_stock > int(round(2.5 * forecast_7day_demand))):
        status = "OVERSTOCK"
        priority = 4
        suggested_reorder_qty = 0
        message = f"NOTICE: Stock ({current_stock}) is significantly above demand. Risk of obsolescence/holding costs."

    else:
        status = "OK"
        priority = 5
        suggested_reorder_qty = 0
        message = f"HEALTHY: Stock level ({current_stock}) is optimal."

    return {
        "status": status,
        "priority": priority,
        "suggested_reorder_qty": suggested_reorder_qty,
        "message": message,
    }


# ============================================================================
# 3. Batch Evaluation and Report Generator
# ============================================================================

def generate_alert_report(forecast_dict: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Generate comprehensive alert evaluations for all forecasted SKUs.

    Parameters:
        forecast_dict: Dictionary returned from forecast_all_skus().

    Returns:
        List of alert dictionaries, sorted by priority (most urgent first).
    """
    report_rows: List[Dict[str, Any]] = []

    # Iteration via plain for loop
    for sku, fcast in forecast_dict.items():
        stock = fcast["current_stock"]
        lead_time = fcast.get("lead_time_days", 5)
        daily_demand = fcast.get("forecast_daily_rate", 5.0)
        forecast_7d = fcast.get("total_forecast_demand", daily_demand * 7)

        # Dynamic ROP calculation
        dynamic_rop = compute_reorder_point(
            avg_daily_demand=daily_demand,
            lead_time_days=lead_time,
        )

        alert_info = evaluate_stock_alert(
            current_stock=stock,
            reorder_point=dynamic_rop,
            forecast_7day_demand=forecast_7d,
        )

        report_rows.append({
            "sku": sku,
            "name": fcast.get("name", "Unknown"),
            "category": fcast.get("category", "General"),
            "stock": stock,
            "rop": dynamic_rop,
            "forecast_7d": round(forecast_7d, 1),
            "days_left": fcast.get("days_of_stock", 0.0),
            "status": alert_info["status"],
            "priority": alert_info["priority"],
            "suggested_qty": alert_info["suggested_reorder_qty"],
            "message": alert_info["message"],
        })

    # Sort primarily by priority (1=STOCKOUT first), secondarily by days_left
    report_rows.sort(key=lambda x: (x["priority"], x["days_left"]))
    return report_rows


def print_alert_report(report_rows: List[Dict[str, Any]]) -> None:
    """Print an eye-catching, formatted console alert report."""
    print("\n" + "=" * 105)
    print("                    AUTOMATED INVENTORY ALERT & REORDER REPORT")
    print("=" * 105)
    print(
        f"{'STATUS':<14} {'PRI':<5} {'SKU':<14} {'PRODUCT NAME':<28} "
        f"{'STOCK':<7} {'ROP':<6} {'7D-DEMAND':<11} {'DAYS':<7} {'ORDER QTY':<10}"
    )
    print("-" * 105)

    status_badges = {
        "STOCKOUT": "[STOCKOUT]  ",
        "REORDER NOW": "[REORDER]   ",
        "LOW STOCK": "[LOW STOCK] ",
        "OVERSTOCK": "[OVERSTOCK] ",
        "OK": "[OK]        ",
    }

    # Plain for loop
    for item in report_rows:
        badge = status_badges.get(item["status"], item["status"])
        days_str = f"{item['days_left']:.1f}" if item["days_left"] < 999 else ">90"
        print(
            f"{badge:<14} {item['priority']:<5} {item['sku']:<14} {item['name'][:26]:<28} "
            f"{item['stock']:<7} {item['rop']:<6} {item['forecast_7d']:<11.1f} "
            f"{days_str:<7} {item['suggested_qty']:<10}"
        )
    print("=" * 105)


# ============================================================================
# Standalone Verification and Demonstration
# ============================================================================

def run_tests() -> None:
    """Execute unit verification tests for alert classification rules."""
    print("=" * 70)
    print("RETAIL INVENTORY TOOL - ALERTS MODULE VALIDATION")
    print("=" * 70)

    # 1. Test Reorder Point calculation
    # Lead time = 5 days, Daily demand = 6.0, buffer = 12.0 -> ROP = (6*5) + 12 = 42
    rop = compute_reorder_point(avg_daily_demand=6.0, lead_time_days=5)
    assert rop == 42, f"Expected ROP 42, got {rop}"
    print(f"\n1. Dynamic ROP Test (demand=6.0, lead_time=5d): ROP = {rop} [PASS]")

    # 2. Test Rule Engine Branches with pure control structures
    print("\n2. Testing Alert Rule Branches:")

    # Case A: Stockout
    res_stockout = evaluate_stock_alert(current_stock=0, reorder_point=40, forecast_7day_demand=50)
    assert res_stockout["status"] == "STOCKOUT"
    assert res_stockout["suggested_reorder_qty"] > 0
    print(f"   [PASS] Stock=0           -> {res_stockout['status']} (Order: {res_stockout['suggested_reorder_qty']})")

    # Case B: Reorder Now (stock <= rop)
    res_reorder = evaluate_stock_alert(current_stock=35, reorder_point=40, forecast_7day_demand=50)
    assert res_reorder["status"] == "REORDER NOW"
    assert res_reorder["suggested_reorder_qty"] == 45  # (2 * 40) - 35 = 45
    print(f"   [PASS] Stock=35, ROP=40  -> {res_reorder['status']} (Order: {res_reorder['suggested_reorder_qty']})")

    # Case C: Low Stock (stock <= 1.5 * rop)
    res_low = evaluate_stock_alert(current_stock=55, reorder_point=40, forecast_7day_demand=50)
    assert res_low["status"] == "LOW STOCK"
    print(f"   [PASS] Stock=55, ROP=40  -> {res_low['status']} (Order: {res_low['suggested_reorder_qty']})")

    # Case D: Overstock (stock > 3 * rop and stock > 2.5 * forecast)
    res_over = evaluate_stock_alert(current_stock=300, reorder_point=40, forecast_7day_demand=50)
    assert res_over["status"] == "OVERSTOCK"
    assert res_over["suggested_reorder_qty"] == 0
    print(f"   [PASS] Stock=300, ROP=40 -> {res_over['status']} (Order: {res_over['suggested_reorder_qty']})")

    # Case E: OK (Healthy)
    res_ok = evaluate_stock_alert(current_stock=85, reorder_point=40, forecast_7day_demand=50)
    assert res_ok["status"] == "OK"
    assert res_ok["suggested_reorder_qty"] == 0
    print(f"   [PASS] Stock=85, ROP=40  -> {res_ok['status']} (Order: {res_ok['suggested_reorder_qty']})")

    # 3. Test End-to-End Alert Report Generation with Forecasts
    from forecast import forecast_all_skus
    from generate_data import load_dataset
    from inventory import get_inventory, reset_inventory

    reset_inventory()
    sales_df, _ = load_dataset()
    current_inv = get_inventory()
    forecasts = forecast_all_skus(sales_df, current_inv, window=7)

    report = generate_alert_report(forecasts)
    print_alert_report(report)

    assert len(report) == len(current_inv), "Report must cover every inventory item"
    print("\nAll alert tests passed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
