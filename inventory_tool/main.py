"""
main.py
=======
Retail Inventory & Demand Forecasting Tool (Project P7 - Group G07)

Master orchestrator and menu-driven CLI application.
Integrates all modules:
  - regex_utils   : SKU standardisation & free-text movement note parser
  - inventory     : In-memory live stock dictionary & transaction ledger
  - generate_data : Synthetic realistic retail sales generation
  - forecast      : NumPy Simple Moving Average & 7-day demand projections
  - alerts        : Dynamic Reorder Point & alert classification engine
  - analysis      : Pandas inventory turnover & COGS performance analysis
  - dashboard     : Matplotlib multi-panel visualisation saved to dashboard.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

import alerts
import analysis
import dashboard
import forecast
import generate_data
import inventory
import regex_utils


# ============================================================================
# 1. End-to-End Pipeline Execution
# ============================================================================

def run_end_to_end_pipeline(verbose: bool = True) -> Dict[str, Any]:
    """Execute the entire retail inventory pipeline end-to-end:

    1. Initialize live inventory state & catalog
    2. Load or generate 75-day synthetic sales dataset
    3. Run NumPy 7-day Simple Moving Average demand forecasts
    4. Evaluate Dynamic Reorder Point alerts and restock advice
    5. Calculate Pandas category turnover & velocity metrics
    6. Generate and save Matplotlib visual dashboard to dashboard.png
    7. Execute automated assertion tests.
    """
    if verbose:
        print("\n" + "=" * 90)
        print("          RETAIL INVENTORY & DEMAND FORECASTING TOOL (GROUP G07)")
        print("                        END-TO-END SYSTEM PIPELINE")
        print("=" * 90)

    # Step 1: Initialize in-memory inventory
    if verbose:
        print("\n[STEP 1/6] Initialising live inventory dictionary & default catalog...")
    inventory.reset_inventory()
    inv_state = inventory.get_inventory()
    if verbose:
        print(f"  -> Initialised {len(inv_state)} SKUs across 4 product categories.")

    # Step 2: Load / Generate Data
    if verbose:
        print("\n[STEP 2/6] Loading 75-day sales history with seasonality & stockout events...")
    sales_df, tx_df = generate_data.load_dataset()
    if verbose:
        print(f"  -> Loaded {len(sales_df):,} daily records and {len(tx_df):,} transaction events.")

    # Step 3: Run NumPy Demand Forecasts
    if verbose:
        print("\n[STEP 3/6] Computing NumPy Simple Moving Average (SMA) demand forecasts...")
    forecast_results = forecast.forecast_all_skus(sales_df, inv_state, window=7, horizon_days=7)
    if verbose:
        print(f"  -> Generated 7-day demand forecasts and stock runout horizons for all {len(forecast_results)} SKUs.")

    # Step 4: Evaluate Alerts
    if verbose:
        print("\n[STEP 4/6] Evaluating Dynamic Reorder Points & stock alert rules...")
    alert_report = alerts.generate_alert_report(forecast_results)
    if verbose:
        alerts.print_alert_report(alert_report)

    # Step 5: Pandas Inventory Turnover Analysis
    if verbose:
        print("\n[STEP 5/6] Calculating Category-wise Cost of Goods Sold (COGS) & Inventory Turnover...")
    cat_summary, sku_summary = analysis.calculate_turnover_metrics(sales_df)
    if verbose:
        analysis.print_turnover_analysis(cat_summary, sku_summary)

    # Step 6: Render Dashboard
    if verbose:
        print("\n[STEP 6/6] Generating Matplotlib multi-panel visual dashboard...")
    dashboard_img = dashboard.generate_dashboard(sales_df=sales_df)
    if verbose:
        print(f"  -> Dashboard successfully saved to: {dashboard_img}")

    if verbose:
        print("\n" + "=" * 90)
        print("                  END-TO-END PIPELINE EXECUTED SUCCESSFULLY")
        print("=" * 90 + "\n")

    return {
        "inventory": inv_state,
        "sales_df": sales_df,
        "forecasts": forecast_results,
        "alerts": alert_report,
        "category_summary": cat_summary,
        "sku_summary": sku_summary,
        "dashboard_path": dashboard_img,
    }


# ============================================================================
# 2. Automated Assert-Based System Tests
# ============================================================================

def run_system_tests() -> None:
    """Execute integrated unit and sanity tests with assertion checks."""
    print("\n" + "=" * 70)
    print("           RUNNING AUTOMATED SYSTEM INTEGRATION TESTS")
    print("=" * 70)

    # 1. Regex SKU Standardisation Tests
    print("[TEST 1/4] Testing SKU Standardisation patterns...")
    assert regex_utils.standardize_sku("sku ele 42") == "SKU-ELE-0042"
    assert regex_utils.standardize_sku("SKU_ELE_0042") == "SKU-ELE-0042"
    assert regex_utils.standardize_sku("ele-42") == "SKU-ELE-0042"
    assert regex_utils.standardize_sku(" SKU-ele-042 ") == "SKU-ELE-0042"
    assert regex_utils.standardize_sku("gro_5") == "SKU-GRO-0005"
    assert regex_utils.standardize_sku("invalid_sku") is None
    print("  -> SKU standardisation assertions passed [PASS]")

    # 2. Free-Text Note Parser Tests
    print("\n[TEST 2/4] Testing Free-Text Movement Note Parser...")
    parsed_sale = regex_utils.parse_movement_note("Sold 8 units", default_sku="ele-42")
    assert parsed_sale == {"sku": "SKU-ELE-0042", "type": "SALE", "qty": 8}

    parsed_restock = regex_utils.parse_movement_note("Restock +40", default_sku="SKU-ELE-0042")
    assert parsed_restock == {"sku": "SKU-ELE-0042", "type": "RESTOCK", "qty": 40}

    parsed_return = regex_utils.parse_movement_note("Returned 2", default_sku="SKU-ELE-0042")
    assert parsed_return == {"sku": "SKU-ELE-0042", "type": "RETURN", "qty": 2}

    unparseable = regex_utils.parse_movement_note("Random warehouse note without numbers")
    assert unparseable is None
    print("  -> Free-text note parsing assertions passed [PASS]")

    # 3. NumPy Moving Average Forecast Tests
    print("\n[TEST 3/4] Testing NumPy Simple Moving Average (SMA)...")
    sample_series = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    sma_res = forecast.simple_moving_average(sample_series, window=3, mode="valid")
    assert np.allclose(sma_res, np.array([20.0, 30.0, 40.0]))
    print("  -> NumPy convolution SMA assertions passed [PASS]")

    # 4. Inventory Constraint Tests
    print("\n[TEST 4/4] Testing Inventory Transaction Constraints...")
    inventory.reset_inventory()
    initial_stock = inventory.get_inventory()["SKU-ELE-0042"]["stock"]
    # Sale within stock succeeds
    assert inventory.record_sale("SKU-ELE-0042", 10, "2026-02-01") is True
    assert inventory.get_inventory()["SKU-ELE-0042"]["stock"] == initial_stock - 10
    # Oversell is rejected
    assert inventory.record_sale("SKU-ELE-0042", 9999, "2026-02-01") is False
    # Restock updates correctly
    assert inventory.record_restock("SKU-ELE-0042", 20, "2026-02-02") is True
    print("  -> Inventory transaction constraint assertions passed [PASS]")

    print("\n" + "=" * 70)
    print("              ALL SYSTEM ASSERTION TESTS PASSED [100%]")
    print("=" * 70 + "\n")


def launch_web_dashboard() -> None:
    """Launch the interactive Streamlit web dashboard in the default browser."""
    import subprocess
    app_path = Path(__file__).resolve().parent / "app.py"
    print(f"\n[WEB LAUNCHER] Starting Streamlit Web Dashboard on http://localhost:8501 ...")
    print("Press Ctrl+C in this terminal window to stop the web server.\n")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=True)
    except KeyboardInterrupt:
        print("\n[WEB LAUNCHER] Web dashboard stopped.")
    except Exception as e:
        print(f"\n[ERROR] Could not start web dashboard: {e}")
        print("You can manually run: python -m streamlit run inventory_tool/app.py")


# ============================================================================
# 3. Interactive CLI Menu
# ============================================================================

def run_interactive_menu() -> None:
    """Run interactive text-based console menu for live testing and demonstrations."""
    # Ensure baseline state is ready
    inventory.reset_inventory()
    sales_df, _ = generate_data.load_dataset()

    while True:
        print("\n" + "=" * 55)
        print("   RETAIL INVENTORY TOOL - INTERACTIVE MENU (G07)")
        print("=" * 55)
        print(" 1. Run Complete Pipeline (End-to-End Demo)")
        print(" 2. View Automated Inventory Alert Report")
        print(" 3. View Category Turnover & Financial Summary")
        print(" 4. Test Regex SKU Standardiser & Note Parser")
        print(" 5. Record Live Transaction (Sale / Restock)")
        print(" 6. 🌐 Launch Streamlit Web Dashboard (Browser)")
        print(" 7. Regenerate Matplotlib Dashboard (dashboard.png)")
        print(" 8. Run Automated System Self-Tests (assert checks)")
        print(" 9. Exit")
        print("=" * 55)

        choice = input("Enter option [1-9]: ").strip()

        if choice == "1":
            run_end_to_end_pipeline(verbose=True)

        elif choice == "2":
            inv_state = inventory.get_inventory()
            forecasts = forecast.forecast_all_skus(sales_df, inv_state, window=7)
            alert_report = alerts.generate_alert_report(forecasts)
            alerts.print_alert_report(alert_report)

        elif choice == "3":
            cat_summary, sku_summary = analysis.calculate_turnover_metrics(sales_df)
            analysis.print_turnover_analysis(cat_summary, sku_summary)

        elif choice == "4":
            print("\n--- Regex SKU & Note Parser Testing ---")
            raw_sku = input("Enter messy SKU (e.g. 'sku ele 42', 'ele-42'): ").strip()
            std_sku = regex_utils.standardize_sku(raw_sku)
            print(f"Standardised SKU: {std_sku}")

            raw_note = input("Enter free-text note (e.g. 'Sold 8 units', 'Restock +40'): ").strip()
            parsed = regex_utils.parse_movement_note(raw_note, default_sku=std_sku)
            print(f"Parsed Result: {parsed}")

        elif choice == "5":
            print("\n--- Record Live Transaction ---")
            sku_input = input("Enter SKU (e.g. 'ele-42' or 'SKU-ELE-0042'): ").strip()
            tx_type = input("Transaction Type (SALE / RESTOCK): ").strip().upper()
            try:
                qty = int(input("Quantity: ").strip())
                date_str = input("Date [YYYY-MM-DD] (Press Enter for 2026-03-17): ").strip() or "2026-03-17"
                if tx_type == "SALE":
                    success = inventory.record_sale(sku_input, qty, date_str)
                elif tx_type == "RESTOCK":
                    success = inventory.record_restock(sku_input, qty, date_str)
                else:
                    print("Invalid transaction type.")
                    continue

                if success:
                    std = regex_utils.standardize_sku(sku_input)
                    current_stock = inventory.get_inventory()[std]["stock"]
                    print(f"[SUCCESS] Transaction processed. New stock for {std}: {current_stock}")
            except ValueError:
                print("[ERROR] Quantity must be an integer.")

        elif choice == "6":
            launch_web_dashboard()

        elif choice == "7":
            path = dashboard.generate_dashboard(sales_df=sales_df)
            print(f"[SUCCESS] Dashboard refreshed and saved to '{path}'.")

        elif choice == "8":
            run_system_tests()

        elif choice == "9":
            print("\nExiting Retail Inventory Tool. Thank you, Group G07!\n")
            break

        else:
            print("Invalid option. Please enter a number between 1 and 9.")


# ============================================================================
# 4. Entry Point & CLI Argument Parsing
# ============================================================================

def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Retail Inventory & Demand Forecasting Tool (Project P7 - Group G07)"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the complete end-to-end pipeline and exit.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run automated system assertion tests and exit.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch the interactive menu-driven CLI interface.",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the interactive Streamlit web dashboard in your browser.",
    )

    args = parser.parse_args()

    # Determine execution mode:
    if args.web:
        launch_web_dashboard()
    elif args.test:
        run_system_tests()
    elif args.interactive:
        run_interactive_menu()
    elif args.demo:
        run_end_to_end_pipeline(verbose=True)
    else:
        # Default behavior: run the complete pipeline demo, run tests
        run_end_to_end_pipeline(verbose=True)
        run_system_tests()


if __name__ == "__main__":
    main()
