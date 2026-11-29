"""
regex_utils.py
==============
Retail Inventory & Demand Forecasting Tool (Project P7 - Group G07)

Module for SKU code standardisation and free-text inventory movement note parsing
using Python's built-in `re` module.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, Optional, Tuple


# ============================================================================
# 1. SKU Standardisation
# ============================================================================

def standardize_sku(raw_sku: str) -> Optional[str]:
    """Standardise diverse and messy SKU inputs to the canonical format 'SKU-XXX-0000'.

    Canonical format:
        - Prefix: Exactly 'SKU-'
        - Category Code: 3 uppercase letters (e.g., 'ELE', 'GRO', 'CLO', 'HOM')
        - Delimiter: '-'
        - Product Number: 4 digits, zero-padded (e.g., '0042')

    Supported messy formats:
        - 'sku ele 42'      -> 'SKU-ELE-0042'
        - 'SKU_ELE_0042'    -> 'SKU-ELE-0042'
        - 'ele-42'          -> 'SKU-ELE-0042'
        - ' SKU-ele-042 '   -> 'SKU-ELE-0042'
        - 'gro_5'           -> 'SKU-GRO-0005'
        - 'SKU CLO 100'     -> 'SKU-CLO-0100'

    Parameters:
        raw_sku: The raw SKU string to clean and standardise.

    Returns:
        The canonical SKU string if valid, or None if the input does not match
        the required structure.
    """
    if not isinstance(raw_sku, str):
        warnings.warn(f"SKU input must be a string, got {type(raw_sku).__name__}: {raw_sku}")
        return None

    cleaned = raw_sku.strip()
    if not cleaned:
        warnings.warn("Empty SKU string provided.")
        return None

    # Pattern breakdown:
    #   ^                  : start of string
    #   (?:sku[\s_\-]*)?   : optional 'sku' prefix with optional space, underscore, or hyphen
    #   ([a-zA-Z]{3})      : Group 1 -> exactly 3 alphabetic characters (category code)
    #   [\s_\-]*           : optional separator between category and digits
    #   (\d{1,4})          : Group 2 -> 1 to 4 numeric digits
    #   $                  : end of string
    pattern = r"^(?:sku[\s_\-]*)?([a-zA-Z]{3})[\s_\-]*(\d{1,4})$"

    match = re.match(pattern, cleaned, re.IGNORECASE)
    if not match:
        warnings.warn(f"Unable to standardise invalid SKU code: '{raw_sku}'")
        return None

    category = match.group(1).upper()
    number = int(match.group(2))

    return f"SKU-{category}-{number:04d}"


# ============================================================================
# 2. Free-Text Note Parsing
# ============================================================================

def extract_sku_from_text(text: str) -> Tuple[Optional[str], str]:
    """Scan free-form text for an embedded SKU, standardise it, and return

    the standard SKU along with the text masked to prevent digit confusion.

    Parameters:
        text: Input string that may contain an embedded SKU.

    Returns:
        Tuple of (standardized_sku or None, cleaned_text_with_sku_masked).
    """
    # Embedded SKU pattern:
    # Matches optional 'sku' prefix followed by 3 letters, separator, and 1-4 digits
    embedded_pattern = r"\b(?:sku[\s_\-]*)?([a-zA-Z]{3})[\s_\-](\d{1,4})\b"
    match = re.search(embedded_pattern, text, re.IGNORECASE)

    if match:
        raw_match = match.group(0)
        category = match.group(1).upper()
        number = int(match.group(2))
        std_sku = f"SKU-{category}-{number:04d}"
        # Mask out the matched SKU so its digits don't interfere with quantity extraction
        masked_text = text[:match.start()] + " __SKU__ " + text[match.end():]
        return std_sku, masked_text

    return None, text


def parse_movement_note(text: str, default_sku: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Parse a free-text inventory movement note and extract movement type,

    quantity, and SKU code.

    Recognised movement types:
        - SALE    : keywords 'sold', 'sell', 'sale', 'sales'
        - RESTOCK : keywords 'restock', 'restocked', 'received', 'replenish', or leading '+'
        - RETURN  : keywords 'return', 'returned', 'returns', 'refund', 'refunded'

    Quantity:
        - Positive integer associated with the movement.

    Parameters:
        text: Free-text description (e.g. 'Sold 8 units', 'Restock +40', 'sold 3').
        default_sku: Optional fallback SKU if not embedded in text.

    Returns:
        Dictionary with keys {'sku', 'type', 'qty'} or None with a warning if
        the note cannot be parsed.
    """
    if not isinstance(text, str) or not text.strip():
        warnings.warn(f"Invalid note input: {text}")
        return None

    # Step 1: Detect and extract embedded SKU (if present), masking it in text
    extracted_sku, working_text = extract_sku_from_text(text)
    sku_candidate = extracted_sku or default_sku

    final_sku: Optional[str] = None
    if sku_candidate:
        final_sku = standardize_sku(sku_candidate)

    # Step 2: Identify Movement Type
    movement_type: Optional[str] = None
    working_lower = working_text.lower()

    if re.search(r"\b(sold|sale|sales|sell)\b", working_lower):
        movement_type = "SALE"
    elif re.search(r"\b(restock|restocked|restocking|received|replenish|replenished)\b", working_lower) or re.search(r"\+\s*\d+", working_lower):
        movement_type = "RESTOCK"
    elif re.search(r"\b(return|returned|returns|refund|refunded)\b", working_lower):
        movement_type = "RETURN"
    else:
        warnings.warn(f"Could not determine movement type from text: '{text}'")
        return None

    # Step 3: Extract Quantity
    # Looks for a number optionally preceded by '+' and optionally followed by unit indicators
    # Examples: '8 units', '+40', 'sold 3', '25 items'
    qty_match = re.search(r"(?:[+\s]|^)(\d+)(?:\s*(?:units?|items?|pcs?|pieces?|qty))?", working_text, re.IGNORECASE)

    if not qty_match:
        # Fallback: search for any standalone positive integer in working text
        qty_match = re.search(r"\b(\d+)\b", working_text)

    if not qty_match:
        warnings.warn(f"Could not extract valid numeric quantity from text: '{text}'")
        return None

    qty = int(qty_match.group(1))
    if qty <= 0:
        warnings.warn(f"Parsed non-positive quantity ({qty}) from text: '{text}'")
        return None

    return {
        "sku": final_sku if final_sku else "UNKNOWN",
        "type": movement_type,
        "qty": qty,
    }


# ============================================================================
# 3. Demonstration & Unit Validation (10+ Test Strings)
# ============================================================================

def run_tests() -> None:
    """Execute automated validation tests for SKU standardisation and note parsing."""
    print("=" * 70)
    print("RETAIL INVENTORY TOOL - REGEX UTILS VALIDATION")
    print("=" * 70)

    # ------------------------------------------------------------------------
    # Test Suite 1: SKU Standardisation
    # ------------------------------------------------------------------------
    print("\n[TEST SUITE 1] SKU Standardisation Tests:")
    sku_test_cases = [
        ("sku ele 42", "SKU-ELE-0042"),
        ("SKU_ELE_0042", "SKU-ELE-0042"),
        ("ele-42", "SKU-ELE-0042"),
        (" SKU-ele-042 ", "SKU-ELE-0042"),
        ("gro_5", "SKU-GRO-0005"),
        ("SKU CLO 100", "SKU-CLO-0100"),
        ("hom-077", "SKU-HOM-0077"),
        ("SKU-ELE-9999", "SKU-ELE-9999"),
        ("invalid-sku-123", None),
        ("ele-12345", None),         # 5 digits exceeds 4-digit limit
        ("", None),                   # Empty string
    ]

    for raw, expected in sku_test_cases:
        actual = standardize_sku(raw)
        status = "PASS" if actual == expected else "FAIL"
        print(f"  [{status}] {raw!r:>20}  -->  {actual} (Expected: {expected})")
        assert actual == expected, f"Failed on '{raw}': got {actual}, expected {expected}"

    # ------------------------------------------------------------------------
    # Test Suite 2: Free-Text Note Parsing (12 Test Strings)
    # ------------------------------------------------------------------------
    print("\n[TEST SUITE 2] Free-Text Movement Parsing Tests (12 Test Cases):")
    note_test_cases = [
        # (note_text, default_sku, expected_result)
        ("Sold 8 units", "ele-42", {"sku": "SKU-ELE-0042", "type": "SALE", "qty": 8}),
        ("Restock +40", "SKU-ELE-0042", {"sku": "SKU-ELE-0042", "type": "RESTOCK", "qty": 40}),
        ("sold 3", "SKU-ELE-0042", {"sku": "SKU-ELE-0042", "type": "SALE", "qty": 3}),
        ("Restocked 25 units", "SKU-ELE-0042", {"sku": "SKU-ELE-0042", "type": "RESTOCK", "qty": 25}),
        ("Returned 2", "SKU-ELE-0042", {"sku": "SKU-ELE-0042", "type": "RETURN", "qty": 2}),
        ("Customer return 5 items", "SKU-ELE-0042", {"sku": "SKU-ELE-0042", "type": "RETURN", "qty": 5}),
        ("Sold 12 units of sku ele 42", None, {"sku": "SKU-ELE-0042", "type": "SALE", "qty": 12}),
        ("Restock +100 for gro-5", None, {"sku": "SKU-GRO-0005", "type": "RESTOCK", "qty": 100}),
        ("Returned 3 units for hom-77", None, {"sku": "SKU-HOM-0077", "type": "RETURN", "qty": 3}),
        ("+50 units received", "SKU-CLO-0100", {"sku": "SKU-CLO-0100", "type": "RESTOCK", "qty": 50}),
        ("Damaged carton delivered without item count", "SKU-ELE-0042", None),
        ("Supplier meeting scheduled for tomorrow", None, None),
    ]

    passed_count = 0
    for note, def_sku, expected in note_test_cases:
        result = parse_movement_note(note, default_sku=def_sku)
        status = "PASS" if result == expected else "FAIL"
        if status == "PASS":
            passed_count += 1
        print(f"  [{status}] Note: {note!r:<42} | Default SKU: {str(def_sku):<12} -> {result}")
        assert result == expected, f"Failed on note '{note}': got {result}, expected {expected}"

    print(f"\nAll {len(sku_test_cases)} SKU tests and {len(note_test_cases)} note tests passed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    run_tests()
