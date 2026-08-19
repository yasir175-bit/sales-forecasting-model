# forecast_model.py
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)


def load_and_prepare_data(file_path: str) -> pd.DataFrame:
    """Loads historical CSV and renames columns to Prophet standard ('ds', 'y')."""
    df = pd.read_csv(file_path)
    df["Order_Date"] = pd.to_datetime(df["Order_Date"])

    # Prophet requires exact column names: 'ds' for datestamp and 'y' for target metric
    prophet_df = df.rename(columns={"Order_Date": "ds", "Revenue": "y"})
    return prophet_df.sort_values("ds").reset_index(drop=True)


def train_and_evaluate(df: pd.DataFrame, test_months: int = 3):
    """Splits data into train/test, fits Prophet, generates predictions, and computes error metrics."""

    # 1. Train / Test Split (Hold out the last N months)
    train_df = df.iloc[:-test_months].copy()
    test_df = df.iloc[-test_months:].copy()

    print("=" * 60)
    print("📈 TIME-SERIES MODEL SETUP")
    print("=" * 60)
    print(f"Total Historical Periods: {len(df)} months")
    print(f"Training Period:         {len(train_df)} months ({train_df['ds'].min().strftime('%Y-%m')} to {train_df['ds'].max().strftime('%Y-%m')})")
    print(f"Held-Out Test Period:    {len(test_df)} months ({test_df['ds'].min().strftime('%Y-%m')} to {test_df['ds'].max().strftime('%Y-%m')})")

    # 2. Fit Prophet Model with Monthly Seasonality
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        interval_width=0.95,  # 95% Confidence interval
    )
    model.fit(train_df)

    # 3. Create Future Dataframe (predict held-out test months + 1 future month)
    future = model.make_future_dataframe(periods=test_months + 1, freq="MS")
    forecast = model.predict(future)

    # 4. Extract Predictions for the Test Window
    test_preds = forecast.iloc[-(test_months + 1) : -1][
        ["ds", "yhat", "yhat_lower", "yhat_upper"]
    ]
    comparison_df = pd.merge(test_df, test_preds, on="ds")

    # 5. Calculate Standard Error Metrics
    y_true = comparison_df["y"].values
    y_pred = comparison_df["yhat"].values

    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)

    print("\n" + "=" * 60)
    print("🎯 ACCURACY READ-OUT (Held-out Test Evaluation)")
    print("=" * 60)
    for _, row in comparison_df.iterrows():
        pct_err = abs(row["y"] - row["yhat"]) / row["y"] * 100
        print(f"Month: {row['ds'].strftime('%Y-%m')} | Actual: ${row['y']:,.2f} | Forecast: ${row['yhat']:,.2f} | Error: {pct_err:.2f}%")

    print("-" * 60)
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    print(f"Mean Absolute Error (MAE):             ${mae:,.2f}")
    print(f"Root Mean Squared Error (RMSE):        ${rmse:,.2f}")

    # 6. Next Month Ahead Forecast
    next_month_row = forecast.iloc[-1]
    print("\n" + "=" * 60)
    print("🔮 NEXT MONTH PROJECTED REVENUE")
    print("=" * 60)
    print(f"Forecast Date:     {next_month_row['ds'].strftime('%Y-%m')}")
    print(f"Expected Revenue:  ${next_month_row['yhat']:,.2f}")
    print(f"95% Bounds:        ${next_month_row['yhat_lower']:,.2f} to ${next_month_row['yhat_upper']:,.2f}")

    # 7. Visualization: Actual vs. Predicted with Uncertainty Bands
    plot_results(df, forecast, test_months)

    return model, forecast, comparison_df


def plot_results(
    full_df: pd.DataFrame, forecast_df: pd.DataFrame, test_months: int
):
    """Generates and saves an executive comparison visualization."""
    plt.figure(figsize=(12, 6))

    # Plot Full Historical Actuals
    plt.plot(
        full_df["ds"],
        full_df["y"],
        label="Actual Revenue",
        color="#1f77b4",
        marker="o",
        linewidth=2,
    )

    # Plot Forecast
    plt.plot(
        forecast_df["ds"],
        forecast_df["yhat"],
        label="Prophet Forecast",
        color="#ff7f0e",
        linestyle="--",
        linewidth=2,
    )

    # Plot 95% Confidence Interval
    plt.fill_between(
        forecast_df["ds"],
        forecast_df["yhat_lower"],
        forecast_df["yhat_upper"],
        color="#ff7f0e",
        alpha=0.2,
        label="95% Confidence Interval",
    )

    # Highlight Test Holdout Region
    split_date = full_df["ds"].iloc[-test_months]
    plt.axvline(
        x=split_date,
        color="#d62728",
        linestyle=":",
        linewidth=1.5,
        label="Test Split Boundary",
    )

    plt.title(
        "Historical Sales vs. Prophet Forecast (3-Month Holdout)",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Revenue ($)", fontsize=12)
    plt.gca().yaxis.set_major_formatter("${x:,.0f}")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper left")
    plt.tight_layout()

    chart_path = "forecast_vs_actual.png"
    plt.savefig(chart_path, dpi=300)
    print(f"\n📊 Visualization saved as '{chart_path}'.")
    plt.show()


if __name__ == "__main__":
    sales_file = "monthly_sales.csv"
    if not os.path.exists(sales_file):
        raise FileNotFoundError(
            f"Run 'generate_sales_data.py' first to create '{sales_file}'."
        )

    df_formatted = load_and_prepare_data(sales_file)
    train_and_evaluate(df_formatted, test_months=3)