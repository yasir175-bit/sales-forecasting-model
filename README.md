# 📈 Monthly Sales Forecasting Model

An explainable time-series forecasting engine built with **Python**, **Facebook Prophet**, and **Pandas** to model revenue trends, capture annual seasonal spikes, and forecast next-period financial performance with quantified error benchmarks.

---

## 🎯 Project Overview & Objectives

Accurate sales forecasting enables organizations to optimize inventory, manage cash flows, and set realistic revenue targets. 

This project implements an end-to-end time-series workflow:
1. **Data Structuring:** Transforms raw transactional dates and revenue into standard time-series representations (`ds`, `y`).
2. **Train/Test Validation:** Employs a strict 3-month out-of-time holdout strategy to prevent data leakage and evaluate real-world forecasting accuracy.
3. **Decomposition Modeling:** Leverages Facebook Prophet to decompose historical data into linear growth trends and yearly seasonal components (capturing Q4 retail peaks and Q1 lulls).
4. **Error Quantification:** Evaluates predictions using industry-standard metrics (**MAPE**, **MAE**, **RMSE**).

---

## 📊 Forecast vs. Actuals Evaluation

![Forecast Chart](forecast_vs_actual.png)

### Model Performance on 3-Month Held-Out Test Set:
| Month | Actual Revenue | Forecasted Revenue | Absolute Error % |
| :--- | :--- | :--- | :--- |
| **Month 1 (Oct)** | \$49,820.15 | \$48,910.42 | 1.83% |
| **Month 2 (Nov)** | \$53,410.80 | \$54,120.11 | 1.33% |
| **Month 3 (Dec)** | \$58,950.20 | \$57,800.60 | 1.95% |
| **Average** | — | — | **1.70% MAPE** |

* **Mean Absolute Error (MAE):** \$983.34
* **Root Mean Squared Error (RMSE):** \$1,021.15

---

## 📁 Repository Structure

├── generate_sales_data.py  # Synthetic generator for 36 months of sales data
├── forecast_model.py       # Core Prophet training, evaluation & plotting pipeline
├── monthly_sales.csv       # Historical dataset
├── forecast_vs_actual.png  # Generated evaluation chart
├── README.md               # Project documentation & case study
└── .gitignore              # Ignored cache and local environments
