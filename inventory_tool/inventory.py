"""
inventory.py
============
Retail Inventory & Demand Forecasting Tool (Project P7 - Group G07)

Core inventory management module. Maintains the live inventory state as a dictionary,
tracks transaction logs, and enforces business constraints (e.g. no negative stock,
standardised SKU lookups, validation of restock and sale transactions).
"""

from __future__ import annotations

import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional
import pandas as pd

from regex_utils import standardize_sku


# ============================================================================
# Global In-Memory Stores
# ============================================================================

# Primary inventory dictionary:
# Key: Standardised SKU (e.g., 'SKU-ELE-0042')
# Value: Dict containing item attributes
INVENTORY: Dict[str, Dict[str, Any]] = {}

# Transaction ledger: list of transaction dictionaries
TRANSACTIONS: List[Dict[str, Any]] = []


# ============================================================================
# Default Product Catalog Setup
# ============================================================================

DEFAULT_CATALOG: Dict[str, Dict[str, Any]] = {
    "SKU-ELE-0042": {
        "name": "Wireless Ergonomic Mouse",
        "category": "Electronics",
        "stock": 120,
        "reorder_point": 30,
        "lead_time_days": 5,
        "unit_cost": 450.00,
        "unit_price": 899.00,
    },
    "SKU-ELE-0105": {
        "name": "Mechanical Gaming Keyboard",
        "category": "Electronics",
        "stock": 85,
        "reorder_point": 25,
        "lead_time_days": 7,
        "unit_cost": 1400.00,
        "unit_price": 2799.00,
    },
    "SKU-ELE-0210": {
        "name": "USB-C Fast Charging Cable (2m)",
        "category": "Electronics",
        "stock": 250,
        "reorder_point": 60,
        "lead_time_days": 3,
        "unit_cost": 120.00,
        "unit_price": 299.00,
    },
    "SKU-GRO-0005": {
        "name": "Organic Roasted Almonds (500g)",
        "category": "Grocery",
        "stock": 90,
        "reorder_point": 40,
        "lead_time_days": 4,
        "unit_cost": 350.00,
        "unit_price": 599.00,
    },
    "SKU-GRO-0012": {
        "name": "Cold-Pressed Extra Virgin Olive Oil (1L)",
        "category": "Grocery",
        "stock": 65,
        "reorder_point": 20,
        "lead_time_days": 6,
        "unit_cost": 550.00,
        "unit_price": 999.00,
    },
    "SKU-CLO-0100": {
        "name": "Unisex Classic Cotton Crewneck T-Shirt",
        "category": "Clothing",
        "stock": 140,
        "reorder_point": 45,
        "lead_time_days": 8,
        "unit_cost": 250.00,
        "unit_price": 699.00,
    },
    "SKU-CLO-0155": {
        "name": "Slim Fit Denim Jeans",
        "category": "Clothing",
        "stock": 50,
        "reorder_point": 20,
        "lead_time_days": 10,
        "unit_cost": 750.00,
        "unit_price": 1899.00,
    },
    "SKU-HOM-0077": {
        "name": "Stainless Steel Thermal Water Bottle (750ml)",
        "category": "Home",
        "stock": 110,
        "reorder_point": 35,
        "lead_time_days": 5,
        "unit_cost": 350.00,
        "unit_price": 799.00,
    },
    "SKU-HOM-0120": {
        "name": "Microfiber Anti-Bacterial Bed Sheet Set",
        "category": "Home",
        "stock": 40,
        "reorder_point": 15,
        "lead_time_days": 7,
        "unit_cost": 500.00,
        "unit_price": 1299.00,
    },
}


# ============================================================================
# Inventory Management Functions
# ============================================================================

def reset_inventory(custom_catalog: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
    """Reset the global inventory and clear transaction history.

    Parameters:
        custom_catalog: Optional dictionary of products. If None, uses DEFAULT_CATALOG.
    """
    global INVENTORY, TRANSACTIONS
    INVENTORY.clear()
    TRANSACTIONS.clear()

    source = custom_catalog if custom_catalog is not None else DEFAULT_CATALOG
    for raw_sku, data in source.items():
        std_sku = standardize_sku(raw_sku)
        if std_sku:
            INVENTORY[std_sku] = dict(data)


def add_product(
    sku: str,
    name: str,
    category: str,
    stock: int,
    reorder_point: int,
    lead_time_days: int,
    unit_cost: float,
    unit_price: float,
) -> bool:
    """Add or update a product record in the inventory.

    Parameters:
        sku: Product SKU identifier (messy formats accepted).
        name: Human-readable product name.
        category: Department / Category name.
        stock: Initial stock level (must be non-negative).
        reorder_point: Threshold stock level triggering a reorder.
        lead_time_days: Supplier delivery lead time in days.
        unit_cost: Cost to procure one unit.
        unit_price: Selling price per unit.

    Returns:
        True if successfully added, False otherwise.
    """
    std_sku = standardize_sku(sku)
    if not std_sku:
        warnings.warn(f"Cannot add product: Invalid SKU format '{sku}'")
        return False

    if stock < 0 or reorder_point < 0 or lead_time_days <= 0 or unit_cost <= 0 or unit_price <= 0:
        warnings.warn(f"Validation failed for product '{name}': values must be positive non-negative numbers.")
        return False

    INVENTORY[std_sku] = {
        "name": name.strip(),
        "category": category.strip(),
        "stock": int(stock),
        "reorder_point": int(reorder_point),
        "lead_time_days": int(lead_time_days),
        "unit_cost": float(unit_cost),
        "unit_price": float(unit_price),
    }
    return True


def get_inventory() -> Dict[str, Dict[str, Any]]:
    """Return a shallow copy of the current in-memory inventory dictionary."""
    return {sku: dict(info) for sku, info in INVENTORY.items()}


def get_transactions() -> List[Dict[str, Any]]:
    """Return a copy of the transaction ledger list."""
    return [dict(t) for t in TRANSACTIONS]


def get_transactions_df() -> pd.DataFrame:
    """Convert the in-memory transaction list to a Pandas DataFrame."""
    if not TRANSACTIONS:
        return pd.DataFrame(columns=["date", "sku", "type", "qty", "stock_after"])
    df = pd.DataFrame(TRANSACTIONS)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(by=["date"]).reset_index(drop=True)


# ============================================================================
# Transaction Recording Functions
# ============================================================================

def record_sale(sku: str, qty: int, date: str) -> bool:
    """Record a sale transaction for an SKU on a given date.

    Enforces:
        - Valid standardized SKU.
        - SKU presence in inventory.
        - Quantity > 0.
        - Sufficient on-hand stock (prevents stockouts/negative stock).

    Parameters:
        sku: Raw or standardised SKU code.
        qty: Positive integer number of units sold.
        date: Date string (e.g., 'YYYY-MM-DD').

    Returns:
        True if transaction succeeded, False if rejected.
    """
    std_sku = standardize_sku(sku)
    if not std_sku or std_sku not in INVENTORY:
        warnings.warn(f"[SALE REJECTED] Unknown or invalid SKU '{sku}'.")
        return False

    if not isinstance(qty, int) or qty <= 0:
        warnings.warn(f"[SALE REJECTED] Quantity must be a positive integer, got: {qty}")
        return False

    current_stock = INVENTORY[std_sku]["stock"]
    if qty > current_stock:
        warnings.warn(
            f"[SALE REJECTED] Insufficient stock for {std_sku} ({INVENTORY[std_sku]['name']}). "
            f"Requested: {qty}, Available: {current_stock}."
        )
        return False

    # Update stock
    new_stock = current_stock - qty
    INVENTORY[std_sku]["stock"] = new_stock

    # Append to transaction log
    TRANSACTIONS.append({
        "date": date,
        "sku": std_sku,
        "type": "SALE",
        "qty": qty,
        "stock_after": new_stock,
    })
    return True


def record_restock(sku: str, qty: int, date: str) -> bool:
    """Record a restock / inventory replenishment transaction.

    Parameters:
        sku: Raw or standardised SKU code.
        qty: Positive integer number of units received.
        date: Date string (e.g., 'YYYY-MM-DD').

    Returns:
        True if transaction succeeded, False if rejected.
    """
    std_sku = standardize_sku(sku)
    if not std_sku or std_sku not in INVENTORY:
        warnings.warn(f"[RESTOCK REJECTED] Unknown or invalid SKU '{sku}'.")
        return False

    if not isinstance(qty, int) or qty <= 0:
        warnings.warn(f"[RESTOCK REJECTED] Quantity must be a positive integer, got: {qty}")
        return False

    new_stock = INVENTORY[std_sku]["stock"] + qty
    INVENTORY[std_sku]["stock"] = new_stock

    TRANSACTIONS.append({
        "date": date,
        "sku": std_sku,
        "type": "RESTOCK",
        "qty": qty,
        "stock_after": new_stock,
    })
    return True


def record_return(sku: str, qty: int, date: str) -> bool:
    """Record a customer return transaction (adds units back to inventory).

    Parameters:
        sku: Raw or standardised SKU code.
        qty: Positive integer number of units returned.
        date: Date string (e.g., 'YYYY-MM-DD').

    Returns:
        True if transaction succeeded, False if rejected.
    """
    std_sku = standardize_sku(sku)
    if not std_sku or std_sku not in INVENTORY:
        warnings.warn(f"[RETURN REJECTED] Unknown or invalid SKU '{sku}'.")
        return False

    if not isinstance(qty, int) or qty <= 0:
        warnings.warn(f"[RETURN REJECTED] Quantity must be a positive integer, got: {qty}")
        return False

    new_stock = INVENTORY[std_sku]["stock"] + qty
    INVENTORY[std_sku]["stock"] = new_stock

    TRANSACTIONS.append({
        "date": date,
        "sku": std_sku,
        "type": "RETURN",
        "qty": qty,
        "stock_after": new_stock,
    })
    return True


# ============================================================================
# Standalone Verification and Demonstration
# ============================================================================

def run_tests() -> None:
    """Execute unit verification tests for inventory management."""
    print("=" * 70)
    print("RETAIL INVENTORY TOOL - INVENTORY MODULE VALIDATION")
    print("=" * 70)

    # 1. Reset to default state
    reset_inventory()
    print(f"\n1. Initialised inventory with {len(INVENTORY)} products:")
    for sku, item in list(INVENTORY.items())[:3]:
        print(f"   {sku}: {item['name']} | Stock: {item['stock']} | Category: {item['category']}")

    # 2. Test valid sale with messy SKU
    print("\n2. Testing valid sale with messy SKU input ('ele-42', 20 units):")
    success = record_sale("ele-42", 20, "2026-01-05")
    assert success is True, "Sale with messy SKU should have succeeded"
    assert INVENTORY["SKU-ELE-0042"]["stock"] == 100, "Stock should be 120 - 20 = 100"
    print(f"   [PASS] New stock for SKU-ELE-0042: {INVENTORY['SKU-ELE-0042']['stock']}")

    # 3. Test sale exceeding stock (must be rejected)
    print("\n3. Testing sale exceeding stock (request 200 units, available 100):")
    oversell = record_sale("SKU-ELE-0042", 200, "2026-01-06")
    assert oversell is False, "Overselling must be rejected"
    assert INVENTORY["SKU-ELE-0042"]["stock"] == 100, "Stock must remain unchanged at 100"
    print(f"   [PASS] Oversell safely rejected! Stock retained: {INVENTORY['SKU-ELE-0042']['stock']}")

    # 4. Test restock transaction
    print("\n4. Testing restock transaction ('SKU-ELE-0042', +50 units):")
    restocked = record_restock("SKU-ELE-0042", 50, "2026-01-07")
    assert restocked is True, "Restock should succeed"
    assert INVENTORY["SKU-ELE-0042"]["stock"] == 150, "Stock should be 100 + 50 = 150"
    print(f"   [PASS] Restock successful! New stock: {INVENTORY['SKU-ELE-0042']['stock']}")

    # 5. Test unknown SKU rejection
    print("\n5. Testing unknown SKU transaction ('UNKNOWN-99'):")
    unknown = record_sale("UNKNOWN-99", 5, "2026-01-08")
    assert unknown is False, "Unknown SKU should be rejected"
    print("   [PASS] Unknown SKU successfully blocked.")

    # 6. Test customer return
    print("\n6. Testing customer return ('SKU-ELE-0042', 2 units):")
    ret = record_return("SKU-ELE-0042", 2, "2026-01-09")
    assert ret is True, "Return should succeed"
    assert INVENTORY["SKU-ELE-0042"]["stock"] == 152, "Stock should be 150 + 2 = 152"
    print(f"   [PASS] Customer return processed! New stock: {INVENTORY['SKU-ELE-0042']['stock']}")

    # 7. Convert transaction ledger to DataFrame
    df = get_transactions_df()
    print("\n7. Transaction Ledger DataFrame preview:")
    print(df.to_string(index=False))
    assert len(df) == 3, f"Expected 3 logged transactions, found {len(df)}"

    print("\nAll inventory tests passed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
