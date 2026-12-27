# Gold Price Forecasting (2013–2022)

End-to-end machine learning pipeline and interactive Streamlit app for forecasting **next-day gold closing prices** from historical OHLCV data (`Gold Price (2013-2023).csv`, 2,583 trading sessions from Jan 2013 to Dec 2022).

## Why This Framing Matters

A common pitfall in stock/commodity datasets is predicting today's `Price` using today's `Open`, `High`, and `Low`, which introduces target leakage and inflates R² artificially.

Instead, this project frames the task as **next-day forecasting** (`Target_Next_Price = Price[t+1]`):
- Every feature at row `t` uses only information available at or before market close on day `t` (lagged prices, moving averages, EMA-12, rolling volatility, RSI-14, intraday range, volume ratio, and calendar signals).
- Train/test evaluation uses a **strict chronological 80/20 split** (no random shuffling) and compares ML models against a **Naive Persistence baseline** (`y_hat[t+1] = Price[t]`).

## Project Structure

```text
├── Gold Price (2013-2023).csv        # Raw Investing.com historical dataset
├── app.py                            # Interactive Streamlit dashboard
├── notebooks/
│   └── 01_eda_and_baseline.ipynb     # Exploratory analysis & correlations
├── src/
│   ├── data_prep.py                  # Cleaning, parsing & leakage-free features
│   ├── train.py                      # Chronological training, evaluation & plots
│   └── predict.py                    # Inference helper & CLI
├── tests/
│   └── test_pipeline.py              # Unit tests for pipeline & inference
├── artifacts/                        # Saved model (.joblib), metrics.json & test preds
├── reports/figures/                  # Generated evaluation & feature plots
└── requirements.txt
```

## Model Results (Chronological Test Set: 2021-01-12 to 2022-12-29)

- **Best Model:** `Ridge_Regression`
- **Price Accuracy (`100 - MAPE`):** **99.32%** (MAPE: `0.677%`)
- **R² Score:** `0.9477`
- **MAE / RMSE:** `$12.21` / `$16.66`
- **Directional Accuracy (Up/Down):** `52.45%`

| Model | MAE (USD) | RMSE (USD) | MAPE (%) | R² | Directional Accuracy (%) |
|---|---:|---:|---:|---:|---:|
| Naive Persistence | 12.134 | 16.652 | 0.673 | 0.9477 | 1.37 |
| **Ridge Regression** | **12.206** | **16.660** | **0.677** | **0.9477** | **52.45** |
| XGBoost | 15.438 | 20.576 | 0.862 | 0.9202 | 51.27 |
| Random Forest | 17.254 | 22.492 | 0.968 | 0.9047 | 52.25 |
| Gradient Boosting | 17.688 | 22.920 | 0.992 | 0.9010 | 51.66 |

> **Key takeaway:** Because daily gold prices behave closely to a random walk with a strong autoregressive anchor (`Price[t]`), regularized linear regression (`Ridge`) outperforms tree ensembles on continuous price levels while achieving 52.45% directional accuracy.

## Setup & Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models and generate artifacts + evaluation charts
python3 -m src.train

# 3. Run CLI prediction for the next trading day
python3 -m src.predict

# 4. Launch the interactive dashboard
streamlit run app.py

# 5. Run tests
pytest -v
```
