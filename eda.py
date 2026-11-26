"""Exploratory analysis of the sales history.

Usage:
    python eda.py --data data/sales.csv --date-col date --target-col sales
Outputs (outputs/): eda_sales_over_time.png, eda_seasonality.png, eda_outliers.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data_utils import fill_missing, load_data


def main():
    p = argparse.ArgumentParser(description="Sales EDA")
    p.add_argument("--data", required=True)
    p.add_argument("--date-col", default="date")
    p.add_argument("--target-col", default="sales")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    df = load_data(args.data, args.date_col, args.target_col, [])
    df, _ = fill_missing(df, args.target_col, [])
    df = df.set_index(args.date_col)
    y = df[args.target_col]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(y.index, y.values, alpha=0.5, label="Daily")
    ax.plot(y.rolling(30, min_periods=1).mean(), color="#d62728", label="30-period average")
    ax.set_title("Sales over time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "eda_sales_over_time.png", dpi=150)
    plt.close(fig)

    table = (df.assign(month=df.index.month, dayofweek=df.index.dayofweek)
             .pivot_table(index="month", columns="dayofweek", values=args.target_col, aggfunc="mean"))
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(table, cmap="YlGnBu", annot=True, fmt=".0f", ax=ax)
    ax.set_title("Average sales: month x day of week (Mon=0)")
    fig.tight_layout()
    fig.savefig(out / "eda_seasonality.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.boxplot(x=df.index.month, y=y.values, ax=ax)
    ax.set_xlabel("Month")
    ax.set_ylabel(args.target_col)
    ax.set_title("Sales distribution by month (outliers shown as points)")
    fig.tight_layout()
    fig.savefig(out / "eda_outliers.png", dpi=150)
    plt.close(fig)
    print(f"Saved 3 charts to {out}/")


if __name__ == "__main__":
    main()
