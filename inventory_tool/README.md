# Retail Inventory & Demand Forecasting Tool (Project P7)
**Group G07 | Postgraduate Python & Supply Chain Analytics**

Prathamesh Fatangade FM1201

Manas Chavan FM1120

An enterprise-inspired, beginner-friendly retail inventory management and demand forecasting tool built in Python. The system tracks on-hand stock via transaction ledgers, standardises unstructured SKU inputs with regular expressions, forecasts near-term demand using NumPy-powered Simple Moving Averages (SMA), fires automated reorder alerts using pure control structures, and computes financial inventory turnover ratios using Pandas.

---

## 1. Problem Statement
Retailers frequently suffer from two opposing operational pitfalls:
1. **Stockouts**: Running out of stock leads to missed sales, dissatisfied customers, and tarnished brand equity.
2. **Overstocking**: Excessive inventory ties up working capital, increases warehousing/holding costs, and risks obsolescence or spoilage.

This tool solves these issues by establishing a continuous transaction ledger, calculating dynamic Reorder Points (ROP), forecasting short-term demand trends, and proactively alerting inventory planners before stockouts or overstocks occur.

---

## 2. Tech Stack
- **Python**: 3.10+
- **NumPy**: Time-series convolution (`np.convolve`), historical averages, and statistical runout horizons.
- **Pandas**: Group-by aggregations, Cost of Goods Sold (COGS), inventory valuation, and turnover analytics.
- **Matplotlib**: 3-panel analytics dashboard (`dashboard.png`).
- **`re` (Standard Library)**: Regular expression SKU normalization and free-text warehouse movement parser.

---

## 3. Project File Structure

```text
inventory_tool/
├── main.py             # Menu-driven CLI & automated end-to-end pipeline runner
├── app.py              # Interactive Streamlit Web Dashboard application
├── inventory.py        # In-memory dictionary store, record_sale, record_restock
├── forecast.py         # NumPy Simple Moving Average & 7-day demand projections
├── alerts.py           # Dynamic ROP formula & rule engine (if/elif/else)
├── analysis.py         # Pandas category-wise inventory turnover & velocity ranking
├── regex_utils.py      # SKU standardisation ('SKU-XXX-0000') & text parsing
├── dashboard.py        # 3-panel Matplotlib visualization saved to dashboard.png
├── generate_data.py    # Seeded 75-day synthetic data generator with seasonality
├── requirements.txt    # Project dependencies
├── README.md           # Documentation, viva guide, and instructions
└── data/               # Auto-generated CSV files
    ├── sales_history.csv
    ├── transactions.csv
    └── catalog.csv
```

---

## 4. Key Features & Implementation Details

### Feature 1: Live Inventory via Transactions (`inventory.py`)
- Maintains in-memory inventory as a nested dictionary:
  ```python
  {
      "SKU-ELE-0042": {
          "name": "Wireless Ergonomic Mouse",
          "category": "Electronics",
          "stock": 120,
          "reorder_point": 30,
          "lead_time_days": 5,
          "unit_cost": 450.00,
          "unit_price": 899.00
      }
  }
  ```
- **Business Guardrails**:
  - `record_sale(sku, qty, date)`: Validates input, standardises SKU, checks availability, rejects overselling, and updates stock.
  - `record_restock(sku, qty, date)`: Increments stock and logs replenishment.
  - Every transaction is logged to `TRANSACTIONS` with an audit trail: `{"date": date, "sku": sku, "type": type, "qty": qty, "stock_after": stock}`.

### Feature 2: Demand Forecasting with NumPy (`forecast.py`)
- **Historical Average Daily Demand**:
  $$\bar{d} = \frac{1}{N} \sum_{i=1}^N S_i$$
- **Simple Moving Average (SMA)**:
  Computed using NumPy's box-filter convolution kernel:
  $$\text{SMA}_t = \frac{1}{W} \sum_{k=0}^{W-1} S_{t-k}$$
  Implemented via:
  ```python
  weights = np.ones(window) / window
  sma = np.convolve(arr, weights, mode='valid')
  ```
- **Forward 7-Day Horizon Demand**:
  $$D_{7\text{-day}} = \sum_{h=1}^7 \hat{d}_{t+h}$$
- **Days of Stock Remaining**:
  $$\text{Days of Stock} = \frac{\text{Current Available Stock}}{\text{Projected Daily Demand Rate}}$$

### Feature 3: Automatic Alert Engine (`alerts.py`)
- **Dynamic Reorder Point (ROP)**:
  $$\text{ROP} = (\bar{d} \times L) + \text{SS}$$
  Where $\bar{d}$ is average daily demand, $L$ is lead time in days, and $\text{SS}$ is safety stock buffer (default: $2 \times \bar{d}$).
- **Classification Rules (Pure Control Structures)**:
  - `stock == 0` $\rightarrow$ **`STOCKOUT`** (Emergency order: $2 \times \text{ROP}$)
  - `stock <= ROP` $\rightarrow$ **`REORDER NOW`** (Order: $(2 \times \text{ROP}) - \text{Stock}$)
  - `stock <= 1.5 * ROP` $\rightarrow$ **`LOW STOCK`** (Order: $(1.5 \times \text{ROP}) - \text{Stock}$)
  - `stock > 3 * ROP` and `stock > 2.5 * Forecast` $\rightarrow$ **`OVERSTOCK`** (Order: 0)
  - Otherwise $\rightarrow$ **`OK`** (Healthy stock level, Order: 0)

### Feature 4: Category Turnover Analysis (`analysis.py`)
- **Cost of Goods Sold (COGS)**:
  $$\text{COGS} = \sum (\text{units sold} \times \text{unit cost})$$
- **Average Inventory Value**:
  $$\text{Average Inventory Value} = \frac{1}{T} \sum_{t=1}^T (\text{stock}_t \times \text{unit cost})$$
- **Inventory Turnover Ratio**:
  $$\text{Turnover Ratio} = \frac{\text{COGS}}{\text{Average Inventory Value}}$$
- **Days Sales of Inventory (DSI)**:
  $$\text{DSI} = \frac{\text{Total Days}}{\text{Turnover Ratio}}$$
- Categorised into **Fast-Moving** vs **Slow-Moving** using median turnover velocity.

### Feature 5: Matplotlib Visual Dashboard (`dashboard.py`)
Saves a 3-panel figure to `dashboard.png`:
1. **Chart 1**: Stock-level depletion & restock trajectory over time with dashed horizontal ROP lines and visual callouts for stockout events.
2. **Chart 2**: Actual daily sales bars overlaid with a 7-day Simple Moving Average trendline and a 7-day future forecast projection cone.
3. **Chart 3**: Category inventory turnover comparison bar chart, color-coded by velocity rank with DSI badges.

### Feature 6: Regular Expressions Task (`regex_utils.py`)
- Canonical standardisation to `SKU-XXX-0000` via pattern:
  `r"^(?:sku[\s_\-]*)?([a-zA-Z]{3})[\s_\-]*(\d{1,4})$"`
  - Handles `"sku ele 42"`, `"SKU_ELE_0042"`, `"ele-42"`, `" SKU-ele-042 "`.
- Free-text warehouse movement parser extracts movement type (`SALE`, `RESTOCK`, `RETURN`), quantity, and SKU, returning `{"sku": ..., "type": ..., "qty": ...}` or `None` with a descriptive warning for invalid text.

---

## 5. How to Run

### Step 1: Install Dependencies
```powershell
pip install -r inventory_tool/requirements.txt
```

### Step 2: Run the Application

#### Option A: Interactive Streamlit Web Dashboard (Browser)
```powershell
# Launch directly via Python:
python inventory_tool/main.py --web

# Or directly via Streamlit:
python -m streamlit run inventory_tool/app.py
```
This opens the live web application in your browser at `http://localhost:8501`.

#### Option B: Terminal CLI & Pipeline
```powershell
# Run end-to-end demo and generate dashboard.png
python inventory_tool/main.py --demo

# Run automated system integration assertion tests
python inventory_tool/main.py --test

# Launch the interactive menu CLI
python inventory_tool/main.py --interactive
```

### Step 3: Run Any Module Standalone
Each module includes self-contained verification logic:
```powershell
python inventory_tool/regex_utils.py
python inventory_tool/inventory.py
python inventory_tool/generate_data.py
python inventory_tool/forecast.py
python inventory_tool/alerts.py
python inventory_tool/analysis.py
python inventory_tool/dashboard.py
```

---

## 6. Sample Output

### Alert & Reorder Report
```text
=========================================================================================================
                    AUTOMATED INVENTORY ALERT & REORDER REPORT
=========================================================================================================
STATUS         PRI   SKU            PRODUCT NAME                 STOCK   ROP    7D-DEMAND   DAYS    ORDER QTY 
---------------------------------------------------------------------------------------------------------
[LOW STOCK]    3     SKU-GRO-0012   Cold-Pressed Extra Virgin    65      46     39.9        11.4    4         
[LOW STOCK]    3     SKU-CLO-0155   Slim Fit Denim Jeans         50      37     21.7        16.1    6         
[OK]           5     SKU-GRO-0005   Organic Roasted Almonds (5   90      58     68.3        9.2     0         
[OK]           5     SKU-ELE-0042   Wireless Ergonomic Mouse     120     52     52.5        16.0    0         
[OK]           5     SKU-ELE-0210   USB-C Fast Charging Cable    250     73     102.8       17.0    0         
[OK]           5     SKU-CLO-0100   Unisex Classic Cotton Crew   140     79     55.4        17.7    0         
[OK]           5     SKU-HOM-0077   Stainless Steel Thermal Wa   110     38     38.5        20.0    0         
[OK]           5     SKU-ELE-0105   Mechanical Gaming Keyboard   85      37     28.7        20.7    0         
[OK]           5     SKU-HOM-0120   Microfiber Anti-Bacterial    40      15     11.3        24.8    0         
=========================================================================================================
```

### Category Turnover Report
```text
===============================================================================================
               CATEGORY-WISE INVENTORY TURNOVER & PERFORMANCE REPORT
===============================================================================================
CATEGORY       UNITS SOLD   REVENUE (₹)      COGS (₹)       AVG INV (₹)      TURNOVER   DSI (DAYS)   VELOCITY    
-----------------------------------------------------------------------------------------------
Grocery        988          ₹751,812.00      ₹425,800.00    ₹50,930.67       8.36       9.0          [Fast-Moving]
Electronics    1,899        ₹1,573,401.00    ₹754,740.00    ₹117,003.47      6.45       11.6         [Fast-Moving]
Home           554          ₹519,646.00      ₹217,000.00    ₹38,948.67       5.57       13.5         [Slow-Moving]
Clothing       903          ₹901,197.00      ₹338,250.00    ₹75,036.67       4.51       16.6         [Slow-Moving]
===============================================================================================
```

---

## 7. Viva Examination Cheat-Sheet

### Q1: Why do we use Simple Moving Average (SMA) instead of just taking the entire historical average?
> **Answer**: Overall historical averages are static and fail to capture shifting trends, promotions, and changing consumer habits. An SMA applies a sliding time window (e.g. 7 days), giving full weight to recent velocity while filtering out random daily noise. In our tool, `np.convolve` applies a uniform weight kernel $1/W$ over recent sales to smooth volatility efficiently.

### Q2: Why is Inventory Turnover calculated using COGS instead of Sales Revenue?
> **Answer**: Inventory on balance sheets is carried at acquisition cost, not retail selling price. If we divide Revenue by Inventory Value, the numerator contains the retail markup margin, which falsely inflates the turnover ratio. Using $\text{COGS} / \text{Average Inventory Value}$ ensures a consistent cost-to-cost comparison.

### Q3: What is the relationship between Reorder Point (ROP) and Lead Time?
> **Answer**: Reorder Point must cover expected customer demand during the time it takes the supplier to ship and deliver goods (Lead Time), plus an additional safety stock buffer to guard against demand spikes:
> $$\text{ROP} = (\bar{d} \times L) + \text{SS}$$
> If on-hand stock reaches ROP, placing an order immediately ensures new goods arrive just as inventory approaches safety stock levels.

---

## 8. Suggestions for Future Improvements
1. **Exponential Smoothing (Holt-Winters / SES)**:
   - Moving average assigns equal weight to all $W$ days in the window. Exponential smoothing assigns geometrically decreasing weights, reacting faster to recent trend changes.
2. **Service-Level Statistical Safety Stock**:
   - Calculate safety stock using the standard normal distribution $Z$-score for a target fill rate (e.g. 95% service level $\rightarrow Z=1.65$):
     $$\text{SS} = Z \times \sigma_d \times \sqrt{L}$$
     where $\sigma_d$ is standard deviation of daily sales and $L$ is lead time.
3. **Interactive Web Interface (Streamlit / Dash)**:
   - Replace the CLI menu with a web dashboard with real-time sliders for lead times, interactive Plotly charts, and one-click purchase order exports.

---

## 9. Recommended Resume Bullet Point
> **Built an inventory management tool with a moving-average demand forecasting module using NumPy/Pandas, automated reorder alerts, and Matplotlib-based stock trend dashboards.**
