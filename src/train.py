"""Model training, chronological evaluation, and artifact generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.data_prep import FEATURE_COLUMNS, PROJECT_ROOT, TARGET_COLUMN, prepare_dataset

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prev_close: np.ndarray,
) -> dict[str, float]:
    """Compute regression and directional-accuracy metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    r2 = float(r2_score(y_true, y_pred))

    actual_dir = np.sign(y_true - prev_close)
    pred_dir = np.sign(y_pred - prev_close)
    dir_acc = float(np.mean(actual_dir == pred_dir) * 100.0)

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MAPE_pct": round(mape, 3),
        "R2": round(r2, 4),
        "Directional_Accuracy_pct": round(dir_acc, 2),
    }


def _build_models() -> dict[str, Any]:
    return {
        "Ridge_Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Random_Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient_Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            random_state=42,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        ),
    }


def _save_plots(
    results_df: pd.DataFrame,
    test_dates: pd.Series,
    y_test: np.ndarray,
    best_preds: np.ndarray,
    best_name: str,
    best_model: Any,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Model RMSE comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ordered = results_df.sort_values("RMSE")
    colors = ["#2b7bba" if m == best_name else "#95a5a6" for m in ordered.index]
    ax.barh(ordered.index, ordered["RMSE"], color=colors)
    ax.set_xlabel("Test RMSE (USD)")
    ax.set_title("Model Comparison (Chronological Test Set)")
    for i, v in enumerate(ordered["RMSE"]):
        ax.text(v + 0.3, i, f"${v:.2f}", va="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted over time
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(test_dates, y_test, label="Actual Next-Day Price", color="#1f2937", linewidth=1.6)
    ax.plot(test_dates, best_preds, label=f"Predicted ({best_name})", color="#d97706", linewidth=1.4, alpha=0.9)
    ax.set_title(f"Gold Price Forecast vs Actual ({best_name})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 3. Feature importance or standardized coefficients
    importances = None
    label = "Importance"
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    elif isinstance(best_model, Pipeline) and hasattr(best_model.named_steps["model"], "coef_"):
        importances = np.abs(best_model.named_steps["model"].coef_)
        label = "|Standardized Coefficient|"

    if importances is not None:
        imp_series = pd.Series(importances, index=FEATURE_COLUMNS).sort_values(ascending=True).tail(12)
        fig, ax = plt.subplots(figsize=(8, 5))
        imp_series.plot(kind="barh", ax=ax, color="#b45309")
        ax.set_title(f"Top 12 Features ({best_name})")
        ax.set_xlabel(label)
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150)
        plt.close(fig)


def train_and_evaluate(test_ratio: float = 0.20) -> dict[str, Any]:
    """Train candidate models on chronological split and save the best pipeline."""
    df = prepare_dataset(save_processed=True)

    split_idx = int(len(df) * (1.0 - test_ratio))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].values
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].values
    prev_close_test = test_df["Price"].values

    metrics_by_model: dict[str, dict[str, float]] = {}
    predictions_by_model: dict[str, np.ndarray] = {}

    # Financial baseline: tomorrow's price == today's price
    naive_preds = prev_close_test.copy()
    metrics_by_model["Naive_Persistence"] = evaluate_predictions(y_test, naive_preds, prev_close_test)
    predictions_by_model["Naive_Persistence"] = naive_preds

    models = _build_models()
    best_name = ""
    best_rmse = float("inf")
    best_model = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        scores = evaluate_predictions(y_test, preds, prev_close_test)
        metrics_by_model[name] = scores
        predictions_by_model[name] = preds

        if scores["RMSE"] < best_rmse:
            best_rmse = scores["RMSE"]
            best_name = name
            best_model = model

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": FEATURE_COLUMNS,
        },
        ARTIFACTS_DIR / "best_model.joblib",
    )

    test_out = pd.DataFrame({
        "Date": test_df["Date"].dt.strftime("%Y-%m-%d"),
        "Current_Price": prev_close_test,
        "Actual_Next_Price": y_test,
        "Predicted_Next_Price": predictions_by_model[best_name],
        "Naive_Baseline": naive_preds,
    })
    test_out.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False)

    summary = {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_range": f"{train_df['Date'].min().date()} to {train_df['Date'].max().date()}",
        "test_range": f"{test_df['Date'].min().date()} to {test_df['Date'].max().date()}",
        "best_model": best_name,
        "metrics": metrics_by_model,
    }
    with open(ARTIFACTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    results_df = pd.DataFrame(metrics_by_model).T
    _save_plots(
        results_df=results_df,
        test_dates=test_df["Date"],
        y_test=y_test,
        best_preds=predictions_by_model[best_name],
        best_name=best_name,
        best_model=best_model,
    )

    return summary


if __name__ == "__main__":
    report = train_and_evaluate()
    print(f"Train: {report['train_range']} ({report['train_rows']} rows)")
    print(f"Test : {report['test_range']} ({report['test_rows']} rows)")
    print(f"Best model: {report['best_model']}\n")
    print(pd.DataFrame(report["metrics"]).T.to_string())
