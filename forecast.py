"""Forecast future sales with the trained model.

Usage:
    python forecast.py --periods 30
Outputs: outputs/forecast.csv and outputs/forecast.png
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from features import build_features


def make_forecast(bundle, periods):
    """Predict `periods` steps after the last date seen in training."""
    date_col = bundle["date_col"]
    dates = pd.date_range(bundle["last_date"], periods=periods + 1, freq=bundle["freq"])[1:]
    future = pd.DataFrame({date_col: dates})
    if bundle["group_cols"]:
        future = future.merge(bundle["groups"], how="cross")
    X, _ = build_features(future, date_col, bundle["group_cols"], bundle["country"],
                          bundle["weekend_days"], encoder=bundle["encoder"])
    future["forecast"] = bundle["model"].predict(X[bundle["feature_names"]]).clip(min=0)  # sales >= 0
    return future


def main():
    p = argparse.ArgumentParser(description="Sales forecast")
    p.add_argument("--periods", type=int, default=30)
    p.add_argument("--model", default="outputs/best_model.joblib")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    if not Path(args.model).exists():
        raise SystemExit("Model not found. Train first: python train.py --data data/sales.csv")
    bundle = joblib.load(args.model)
    forecast = make_forecast(bundle, args.periods)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    forecast.to_csv(out / "forecast.csv", index=False)

    date_col = bundle["date_col"]
    total = forecast.groupby(date_col)["forecast"].sum()
    hist = bundle["history_tail"].set_index(date_col)["value"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(hist.index, hist.values, label="History", color="#1f77b4")
    ax.plot(total.index, total.values, label="Forecast", color="#d62728", linestyle="--")
    ax.set_title(f"Sales forecast - next {args.periods} periods ({bundle['model_name']})")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "forecast.png", dpi=150)
    print(f"Saved: {out / 'forecast.csv'} and {out / 'forecast.png'}")
    print(forecast.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
