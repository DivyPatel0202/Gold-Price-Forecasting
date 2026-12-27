"""Data loading, cleaning, and time-series feature engineering."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "Gold Price (2013-2023).csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "gold_features.csv"

FEATURE_COLUMNS = [
    "Price",
    "Open",
    "High",
    "Low",
    "Volume",
    "Change_Pct",
    "Intraday_Range_Pct",
    "Open_Close_Pct",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_5",
    "Lag_10",
    "MA_7",
    "MA_14",
    "MA_30",
    "EMA_12",
    "Price_to_MA7",
    "Price_to_MA30",
    "Volatility_7",
    "Volatility_14",
    "RSI_14",
    "Volume_Ratio_7",
    "DayOfWeek",
    "Month",
]

TARGET_COLUMN = "Target_Next_Price"


def _parse_volume(val: object) -> float:
    """Convert Investing.com style volume strings (e.g. '107.50K', '1.2M') to floats."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().upper().replace(",", "")
    if not s or s == "-":
        return np.nan
    if s.endswith("K"):
        return float(s[:-1]) * 1_000.0
    if s.endswith("M"):
        return float(s[:-1]) * 1_000_000.0
    return float(s)


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder-style Relative Strength Index without future leakage."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def load_and_clean_data(csv_path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw CSV, parse numeric/date columns, and sort chronologically."""
    df = pd.read_csv(csv_path)

    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    for col in ["Price", "Open", "High", "Low"]:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
            .astype(float)
        )

    df["Volume"] = df["Vol."].apply(_parse_volume)
    df["Change_Pct"] = (
        df["Change %"]
        .astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
        .astype(float)
    )

    df = df.drop(columns=["Vol.", "Change %"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    # A few holiday sessions lack reported volume; forward-fill from the prior session
    df["Volume"] = df["Volume"].ffill().bfill()
    return df


def build_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """Create leakage-free technical and lag features to predict next-day closing price."""
    out = df.copy()

    # Intraday price action (known at market close on day t)
    out["Intraday_Range_Pct"] = ((out["High"] - out["Low"]) / out["Open"]) * 100.0
    out["Open_Close_Pct"] = ((out["Price"] - out["Open"]) / out["Open"]) * 100.0

    # Lagged closing prices
    for lag in (1, 2, 3, 5, 10):
        out[f"Lag_{lag}"] = out["Price"].shift(lag)

    # Moving averages & trend ratios
    out["MA_7"] = out["Price"].rolling(window=7).mean()
    out["MA_14"] = out["Price"].rolling(window=14).mean()
    out["MA_30"] = out["Price"].rolling(window=30).mean()
    out["EMA_12"] = out["Price"].ewm(span=12, adjust=False).mean()

    out["Price_to_MA7"] = out["Price"] / out["MA_7"]
    out["Price_to_MA30"] = out["Price"] / out["MA_30"]

    # Rolling volatility on daily % returns
    out["Volatility_7"] = out["Change_Pct"].rolling(window=7).std()
    out["Volatility_14"] = out["Change_Pct"].rolling(window=14).std()

    # Momentum & volume context
    out["RSI_14"] = _compute_rsi(out["Price"], window=14)
    vol_ma7 = out["Volume"].rolling(window=7).mean().replace(0.0, np.nan)
    out["Volume_Ratio_7"] = out["Volume"] / vol_ma7

    # Calendar signals
    out["DayOfWeek"] = out["Date"].dt.dayofweek
    out["Month"] = out["Date"].dt.month

    # Target: next trading day's closing price
    out[TARGET_COLUMN] = out["Price"].shift(-1)

    if drop_na:
        out = out.dropna().reset_index(drop=True)

    return out


def prepare_dataset(
    csv_path: Path | str = RAW_DATA_PATH,
    save_processed: bool = True,
) -> pd.DataFrame:
    """Run full cleaning + feature pipeline and optionally persist processed CSV."""
    cleaned = load_and_clean_data(csv_path)
    featured = build_features(cleaned, drop_na=True)

    if save_processed:
        PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        featured.to_csv(PROCESSED_DATA_PATH, index=False)

    return featured


if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"Prepared dataset shape: {dataset.shape}")
    print(f"Date range: {dataset['Date'].min().date()} -> {dataset['Date'].max().date()}")
