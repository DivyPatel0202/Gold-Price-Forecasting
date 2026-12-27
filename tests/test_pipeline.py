"""Unit tests for data cleaning, feature engineering, and inference."""

from __future__ import annotations

import unittest
import pandas as pd

from src.data_prep import FEATURE_COLUMNS, TARGET_COLUMN, build_features, load_and_clean_data
from src.predict import predict_from_history


class TestGoldPricePipeline(unittest.TestCase):
    def test_load_and_clean_data_is_sorted_and_complete(self) -> None:
        df = load_and_clean_data()
        self.assertFalse(df.empty)
        self.assertTrue(df["Date"].is_monotonic_increasing)
        self.assertEqual(df["Volume"].isna().sum(), 0)
        for col in ("Price", "Open", "High", "Low", "Volume", "Change_Pct"):
            self.assertTrue(pd.api.types.is_numeric_dtype(df[col]))

    def test_build_features_has_no_target_leakage(self) -> None:
        df = load_and_clean_data()
        featured = build_features(df, drop_na=True)

        self.assertGreater(len(featured), 2500)
        self.assertEqual(featured[FEATURE_COLUMNS].isna().sum().sum(), 0)
        # Target at row i must equal next row's Price (t+1)
        self.assertEqual(featured[TARGET_COLUMN].iloc[0], featured["Price"].iloc[1])

    def test_predict_from_history_returns_valid_output(self) -> None:
        result = predict_from_history()
        self.assertEqual(result["last_date"], "2022-12-30")
        self.assertIsInstance(result["predicted_next_close"], float)
        self.assertGreater(result["predicted_next_close"], 0.0)


if __name__ == "__main__":
    unittest.main()
