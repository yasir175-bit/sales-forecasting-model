# generate_sales_data.py
import numpy as np
import pandas as pd

np.random.seed(42)

# Generate 36 months of monthly sales data (Jan 2022 to Dec 2024)
dates = pd.date_range(start="2022-01-01", end="2024-12-01", freq="MS")
n_months = len(dates)

# 1. Base linear upward growth trend
trend = np.linspace(20000, 48000, n_months)

# 2. Yearly retail seasonality (Jan dip, Q4 holiday surges in Nov & Dec)
seasonality_pattern = np.array(
    [-3000, -2500, 500, 1200, 1500, 1800, 1000, 1200, 2500, 4000, 7500, 11000]
)
seasonality = np.tile(seasonality_pattern, 3)

# 3. Random noise
noise = np.random.normal(0, 1500, n_months)

# Final revenue computation
revenue = np.maximum(5000, trend + seasonality + noise).round(2)

df = pd.DataFrame({"Order_Date": dates, "Revenue": revenue})

df.to_csv("monthly_sales.csv", index=False)
print("Created 'monthly_sales.csv' with 36 months of historical data.")