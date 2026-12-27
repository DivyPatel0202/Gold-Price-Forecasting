"""Inference helper and CLI for next-day gold price prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.data_prep import PROJECT_ROOT, RAW_DATA_PATH, build_features, load_and_clean_data

DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "best_model.joblib"


def load_model_bundle(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict:
    """Load persisted model bundle from disk."""
    return joblib.load(model_path)


def predict_next_day(
    latest_features: pd.DataFrame,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> float:
    """Predict next trading day's gold price from a single-row feature DataFrame."""
    bundle = load_model_bundle(model_path)
    cols = bundle["feature_columns"]
    pred = bundle["model"].predict(latest_features[cols])[0]
    return float(pred)


def predict_from_history(
    csv_path: Path | str = RAW_DATA_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, object]:
    """Build features on the full history and predict the day after the last recorded date."""
    cleaned = load_and_clean_data(csv_path)
    featured = build_features(cleaned, drop_na=False)

    # Last row has Target_Next_Price = NaN, but all day-t features are valid
    last_row = featured.iloc[[-1]].copy()
    bundle = load_model_bundle(model_path)
    cols = bundle["feature_columns"]

    pred_price = float(bundle["model"].predict(last_row[cols])[0])
    last_close = float(last_row["Price"].iloc[0])
    expected_change_pct = ((pred_price - last_close) / last_close) * 100.0

    return {
        "last_date": str(last_row["Date"].iloc[0].date()),
        "last_close": round(last_close, 2),
        "predicted_next_close": round(pred_price, 2),
        "expected_change_pct": round(expected_change_pct, 3),
        "model_name": bundle["model_name"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict next-day gold closing price.")
    parser.add_argument("--csv", type=Path, default=RAW_DATA_PATH, help="Path to historical CSV")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to trained .joblib bundle")
    args = parser.parse_args()

    result = predict_from_history(csv_path=args.csv, model_path=args.model)
    print(f"Model               : {result['model_name']}")
    print(f"Last trading date   : {result['last_date']}")
    print(f"Last closing price  : ${result['last_close']:,.2f}")
    print(f"Predicted next close: ${result['predicted_next_close']:,.2f} ({result['expected_change_pct']:+.3f}%)")


if __name__ == "__main__":
    main()
