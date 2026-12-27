"""Streamlit dashboard for Gold Price exploration, model evaluation, and forecasting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_prep import FEATURE_COLUMNS, PROJECT_ROOT, build_features, load_and_clean_data
from src.predict import load_model_bundle

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

st.set_page_config(
    page_title="Gold Price Forecasting",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
)


@st.cache_data
def get_clean_data() -> pd.DataFrame:
    return load_and_clean_data()


@st.cache_data
def get_metrics() -> dict:
    with open(ARTIFACTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def get_test_predictions() -> pd.DataFrame:
    df = pd.read_csv(ARTIFACTS_DIR / "test_predictions.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def main() -> None:
    st.title("Gold Price Forecasting (2013 - 2022)")
    st.caption(
        "End-to-end next-day closing price prediction using leakage-free technical indicators "
        "and chronological train/test validation."
    )

    if not (ARTIFACTS_DIR / "best_model.joblib").exists():
        st.error("Trained model artifacts not found. Run `python -m src.train` first.")
        st.stop()

    raw_df = get_clean_data()
    metrics_data = get_metrics()
    test_preds = get_test_predictions()
    bundle = load_model_bundle()

    tab_overview, tab_eval, tab_predict = st.tabs(
        ["Market Overview", "Model Evaluation", "Next-Day Forecast"]
    )

    with tab_overview:
        min_date = raw_df["Date"].min().date()
        max_date = raw_df["Date"].max().date()
        start_date, end_date = st.slider(
            "Select Date Range",
            min_value=min_date,
            max_value=max_date,
            value=(min_date, max_date),
        )

        mask = (raw_df["Date"].dt.date >= start_date) & (raw_df["Date"].dt.date <= end_date)
        filtered = raw_df.loc[mask].copy()
        filtered["MA_30"] = filtered["Price"].rolling(30).mean()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Trading Days", f"{len(filtered):,}")
        col2.metric("Latest Close", f"${filtered['Price'].iloc[-1]:,.2f}")
        col3.metric("Period High", f"${filtered['High'].max():,.2f}")
        col4.metric("Period Low", f"${filtered['Low'].min():,.2f}")

        st.subheader("Closing Price & 30-Day Moving Average")
        chart_df = filtered.set_index("Date")[["Price", "MA_30"]]
        st.line_chart(chart_df)

        st.subheader("Recent Trading Sessions")
        st.dataframe(
            filtered.sort_values("Date", ascending=False).head(15),
            use_container_width=True,
            hide_index=True,
        )

    with tab_eval:
        st.subheader(f"Best Model: {metrics_data['best_model']}")
        st.write(
            f"Train window: `{metrics_data['train_range']}` ({metrics_data['train_rows']} rows) | "
            f"Test window: `{metrics_data['test_range']}` ({metrics_data['test_rows']} rows)"
        )

        metrics_df = pd.DataFrame(metrics_data["metrics"]).T
        st.dataframe(metrics_df, use_container_width=True)

        st.subheader("Actual vs Predicted (Chronological Test Set)")
        eval_chart = test_preds.set_index("Date")[["Actual_Next_Price", "Predicted_Next_Price"]]
        st.line_chart(eval_chart)

        feat_img = FIGURES_DIR / "feature_importance.png"
        if feat_img.exists():
            st.subheader("Feature Importance / Coefficients")
            st.image(str(feat_img), use_container_width=True)

    with tab_predict:
        st.subheader("Simulate Next-Day Closing Price")
        st.write(
            "Pre-filled with the last available session (`2022-12-30`). "
            "Adjust today's OHLC or Volume to test how the model reacts."
        )

        last_row = raw_df.iloc[-1]
        c1, c2, c3 = st.columns(3)
        open_val = c1.number_input("Open (USD)", value=float(last_row["Open"]), step=1.0)
        high_val = c2.number_input("High (USD)", value=float(last_row["High"]), step=1.0)
        low_val = c3.number_input("Low (USD)", value=float(last_row["Low"]), step=1.0)

        c4, c5 = st.columns(2)
        close_val = c4.number_input("Today's Close / Price (USD)", value=float(last_row["Price"]), step=1.0)
        vol_val = c5.number_input("Volume", value=float(last_row["Volume"]), step=1000.0)

        if st.button("Predict Next-Day Close", type="primary"):
            sim_df = raw_df.copy()
            prev_close = float(sim_df.iloc[-2]["Price"])
            sim_df.iloc[-1, sim_df.columns.get_loc("Open")] = open_val
            sim_df.iloc[-1, sim_df.columns.get_loc("High")] = max(high_val, open_val, close_val)
            sim_df.iloc[-1, sim_df.columns.get_loc("Low")] = min(low_val, open_val, close_val)
            sim_df.iloc[-1, sim_df.columns.get_loc("Price")] = close_val
            sim_df.iloc[-1, sim_df.columns.get_loc("Volume")] = vol_val
            sim_df.iloc[-1, sim_df.columns.get_loc("Change_Pct")] = ((close_val - prev_close) / prev_close) * 100.0

            featured = build_features(sim_df, drop_na=False)
            latest_X = featured.iloc[[-1]][FEATURE_COLUMNS]
            pred_price = float(bundle["model"].predict(latest_X)[0])
            delta = pred_price - close_val
            delta_pct = (delta / close_val) * 100.0

            st.metric(
                label=f"Predicted Next-Day Close ({bundle['model_name']})",
                value=f"${pred_price:,.2f}",
                delta=f"{delta:+.2f} USD ({delta_pct:+.3f}%)",
            )


if __name__ == "__main__":
    main()
