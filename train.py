"""Train and compare sales-forecasting models.

Usage:
    python train.py --data data/sales.csv --date-col date --target-col sales
    python train.py --data data/sales.csv --group-cols store --country EG --weekend-days 4 5

The CSV needs a date column and a numeric sales column (daily data by default).
Optional: --group-cols (e.g. store, product) and --country (official holidays).

Outputs (outputs/): best_model.joblib, model_comparison.csv/.png,
actual_vs_predicted.png, feature_importance.png, metrics.json
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

from data_utils import cap_outliers, fill_missing, load_data, time_split
from features import build_features

RANDOM_STATE = 42


def parse_args():
    p = argparse.ArgumentParser(description="Sales forecasting")
    p.add_argument("--data", required=True)
    p.add_argument("--date-col", default="date")
    p.add_argument("--target-col", default="sales")
    p.add_argument("--group-cols", nargs="*", default=[], help="optional, e.g. store product")
    p.add_argument("--country", default=None, help="country code for holidays, e.g. EG, US")
    p.add_argument("--weekend-days", nargs="+", type=int, default=[5, 6],
                   help="Monday=0 ... Sunday=6 (Egypt: 4 5)")
    p.add_argument("--freq", default="D", help="data frequency used for forecasting (D, W, M)")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--iqr-k", type=float, default=1.5, help="outlier cap: Q1-k*IQR, Q3+k*IQR")
    p.add_argument("--out", default="outputs")
    return p.parse_args()


def build_models():
    """name -> (estimator, hyperparameter grid)."""
    return {
        "Baseline (train mean)": (DummyRegressor(strategy="mean"), {}),
        "Linear Regression": (LinearRegression(), {}),
        "Random Forest": (RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
                          {"n_estimators": [200, 400], "max_depth": [None, 12],
                           "min_samples_leaf": [1, 3]}),
        "XGBoost": (XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1,
                                 objective="reg:squarederror"),
                    {"n_estimators": [200, 400], "learning_rate": [0.03, 0.1],
                     "max_depth": [3, 6]}),
    }


def evaluate(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    nonzero = y_true != 0
    mape = (np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
            if nonzero.any() else None)
    return {
        "test_mae": float(mean_absolute_error(y_true, y_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "test_mape_pct": None if mape is None else float(mape),
        "test_r2": float(r2_score(y_true, y_pred)),
    }


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    date_col, target_col, groups = args.date_col, args.target_col, args.group_cols

    # 1) load + clean
    df = load_data(args.data, date_col, target_col, groups)
    df, n_filled = fill_missing(df, target_col, groups)
    print(f"Rows: {len(df)} | {df[date_col].min().date()} -> {df[date_col].max().date()}")
    print(f"Missing target values filled by interpolation: {n_filled}")

    # 2) chronological split (no shuffling: the model must not see the future)
    cutoff, train_mask = time_split(df, date_col, args.test_size)
    if train_mask.sum() < 30 or (~train_mask).sum() < 5:
        raise SystemExit("Not enough data for a train/test split.")
    print(f"Train: before {pd.Timestamp(cutoff).date()} ({train_mask.sum()} rows) | "
          f"Test: from {pd.Timestamp(cutoff).date()} ({(~train_mask).sum()} rows)")

    # 3) outliers: cap them in the TRAIN part only; the test set stays untouched
    train_df, n_capped = cap_outliers(df[train_mask], target_col, groups, args.iqr_k)
    print(f"Outliers capped in training data (IQR rule): {n_capped}\n")

    # 4) date features
    X_all, encoder = build_features(df, date_col, groups, args.country, args.weekend_days)
    X_train, X_test = X_all[train_mask], X_all[~train_mask]
    y_train, y_test = train_df[target_col], df.loc[~train_mask, target_col]

    # 5) train / tune / compare (time-series cross-validation inside the training period)
    cv = TimeSeriesSplit(n_splits=3)
    rows, fitted = [], {}
    for name, (estimator, grid) in build_models().items():
        print(f"Training {name} ...")
        search = GridSearchCV(estimator, grid, scoring="neg_mean_absolute_error", cv=cv, n_jobs=1)
        search.fit(X_train, y_train)
        preds = search.predict(X_test)
        fitted[name] = (search.best_estimator_, preds)
        rows.append({"model": name, "cv_mae": float(-search.best_score_),
                     **evaluate(y_test, preds),
                     "best_params": json.dumps(search.best_params_)})

    results = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    results.to_csv(out / "model_comparison.csv", index=False)
    show = results.drop(columns="best_params").round(3)
    print("\n" + show.to_string(index=False))

    best = results.iloc[0]
    best_name = best["model"]
    best_est, best_preds = fitted[best_name]
    print(f"\nBest model (lowest cross-validated MAE): {best_name}")
    if best_name.startswith("Baseline"):
        print("Warning: no model beat the simple baseline. Check the data/features.")

    # 6) plots
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(results["model"][::-1], results["test_mae"][::-1], color="#3b82f6")
    ax.set_xlabel("MAE on test period (lower is better)")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=150)
    plt.close(fig)

    compare = (pd.DataFrame({date_col: df.loc[~train_mask, date_col].values,
                             "Actual": y_test.values, "Predicted": best_preds})
               .groupby(date_col).sum())
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(compare.index, compare["Actual"], label="Actual", color="#1f77b4")
    ax.plot(compare.index, compare["Predicted"], label="Predicted", color="#d62728")
    ax.set_title(f"Actual vs Predicted sales (test period) - {best_name}")
    ax.set_ylabel(target_col)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    if hasattr(best_est, "feature_importances_"):
        imp = pd.Series(best_est.feature_importances_, index=X_all.columns).sort_values()
        fig, ax = plt.subplots(figsize=(7, 5))
        imp.plot.barh(ax=ax, color="#10b981")
        ax.set_title(f"Feature importance - {best_name}")
        fig.tight_layout()
        fig.savefig(out / "feature_importance.png", dpi=150)
        plt.close(fig)

    # 7) final model: same settings, refit on ALL the data so forecasts use the latest history
    final = clone(best_est)
    final.fit(X_all, pd.concat([y_train, y_test]).loc[X_all.index])
    history = (df.groupby(date_col)[target_col].sum().tail(120)
               .rename("value").reset_index())
    bundle = {
        "model": final, "model_name": best_name, "feature_names": list(X_all.columns),
        "date_col": date_col, "target_col": target_col, "group_cols": groups,
        "encoder": encoder, "country": args.country, "weekend_days": args.weekend_days,
        "freq": args.freq, "last_date": df[date_col].max(),
        "groups": df[groups].drop_duplicates() if groups else None,
        "history_tail": history,
    }
    joblib.dump(bundle, out / "best_model.joblib")

    summary = {k: (v if not isinstance(v, float) else round(v, 4)) for k, v in best.to_dict().items()}
    summary.update({"rows": len(df), "train_rows": int(train_mask.sum()),
                    "test_rows": int((~train_mask).sum()),
                    "date_from": str(df[date_col].min().date()),
                    "date_to": str(df[date_col].max().date()),
                    "missing_filled": n_filled, "outliers_capped": n_capped})
    (out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                      encoding="utf-8")
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
