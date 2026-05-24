# FUTURE_ML_01: Rossmann Store Sales Forecasting

## Project Overview

This project focuses on building a high-precision predictive model to forecast daily sales for Rossmann stores. Retail sales forecasting is inherently challenging due to extreme volatility caused by promotions, seasonal shifts, school holidays, and localized store dynamics.

The core objective was to move past a simple smoothed baseline and engineer a robust Machine Learning pipeline using **XGBoost** capable of tracking sharp market spikes and demand drops.

---

## Complete Project Workflow

### 1. Data Collection & Merging

- **Source Files:** Handled two primary datasets: `train.csv` (historical sales transaction records) and `store.csv` (structural location metadata).
- **Integration:** Merged the two datasets using a left-join on the `Store` column identifier to create a single master dataframe, consolidating historical sales records with structural store attributes.

### 2. Data Cleaning & Preprocessing

- **Operational Filtering:** Filtered out all instances where stores were closed (`df['Open'] == 1`), removing structural zero-sales days that would skew data patterns.
- **Handling Missing Values:** Cleaned structural missing data points (such as missing competition distances or promotional intervals) dynamically using a clean zero-fill strategy (`df.fillna(0)`).
- **Data Type Standardization:** Parsed the raw textual `Date` string column directly into a proper native Python `datetime64` format to prepare the pipeline for sequential tracking.

### 3. Feature Engineering & Optimizations

- **Temporal Component Extraction:** Extracted clear granular elements (`Year`, `Month`, `Day`, and `Weekday`) from the master timestamp records.
- **Categorical Feature Encoding:** Converted object text sequences (`StoreType`, `Assortment`, `StateHoliday`) into unified numeric category indices, preparing them for the gradient boosting algorithms.
- **Corrected Store-Level Historical Aggregation:** Resolved a critical ordering issue by explicitly partitioning history with `.groupby('Store')` prior to applying calculations. This ensured that time-series `Lag_1`, `Lag_7`, `Lag_30` values, as well as 7-day and 30-day moving averages, were built strictly on localized store realities rather than mixed data noise.

### 4. Model Architecture & Training

- **Data Partitioning:** Utilized a strict chronological $80:20$ train-to-test dataset boundary split. This mirrors an actual live production deployment layout and guarantees zero futuristic data leakage during evaluation.
- **Algorithm Optimization:** Selected a powerful tree-based gradient boosting regressor framework (**XGBoost**) tuned with explicit parameters:
  - `n_estimators=300`
  - `learning_rate=0.05`
  - `max_depth=8`
  - `subsample=0.8`
  - `colsample_bytree=0.8`

### 5. Evaluation & Performance Interpretation

- **Error Diagnostics:** Evaluated predictions via rigorous metrics including Mean Absolute Error ($MAE$), Root Mean Squared Error ($RMSE$), and the overall Fit coefficient ($R^2$ Score).
- **Variance Alignment:** The post-optimization results confirm that the regressor tightly tracks extreme market changes—accurately modeling high-revenue promotional spikes (hitting up to 14,000+ units) and localized demand troughs with high precision.

---

## Repository Structure

```text
FUTURE_ML_01/
│
├── Rossmann_Sales_Forecasting.ipynb   # Fully updated, optimized Jupyter Notebook
├── README.md                          # Project documentation and performance summary
└── plots/                             # Directory containing all high-resolution evaluation figures
    ├── actual_vs_predicted.png        # Final model accuracy line plot
    ├── monthly_sales.png              # EDA: Seasonal trends across months
    ├── yearly_sales.png               # EDA: Annual baseline sales trajectory
    ├── weekday_sales.png              # EDA: Weekly sales distribution patterns
    ├── top_stores.png                 # EDA: High-performing retail location rankings
    └── feature_importance.png         # Post-Training: XGBoost feature weight analysis
```
