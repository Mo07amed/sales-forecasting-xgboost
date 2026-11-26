# Sales & Demand Forecasting with XGBoost
### نموذج تعلم آلة للتنبؤ بحجم المبيعات المستقبلية

A machine-learning project that learns from historical sales data and forecasts future sales / demand, to help teams plan logistics and finances and reduce waste. Several regression models are compared on a **chronological** train/test split; the best one is saved and used to forecast the coming periods.

![Pipeline](pipeline.png)

## Features
- Cleaning: missing values (interpolation) and outliers (IQR capping, computed on training data only)
- Date feature engineering: year, month, day, weekday, week of year, quarter, season, weekend, month start/end, official holidays
- Optional grouping columns (e.g. `store`, `product`)
- Compares a baseline, Linear Regression, Random Forest and XGBoost
- Hyperparameter tuning with `GridSearchCV` + `TimeSeriesSplit`
- Metrics: MAE, RMSE, MAPE, R²
- Forecast of future periods (CSV + chart) and a Streamlit app

## Tech Stack
Python · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · Seaborn · Streamlit

## Project Structure
```
.
├── data_utils.py      # loading, missing values, outliers, time split
├── features.py        # date / season / holiday features
├── eda.py             # exploratory charts
├── train.py           # train, tune, compare, evaluate, save best model
├── forecast.py        # forecast future periods
├── app.py             # Streamlit app
├── requirements.txt
└── README.md
```

## Installation
```bash
pip install -r requirements.txt
```

## Dataset format
A CSV file with a date column and a numeric sales column (daily data by default):

| date | sales | store (optional) |
|---|---|---|
| 2024-01-01 | 1250.5 | A |
| 2024-01-02 | 980.0 | A |

If there are several rows per date, they are summed per date (and per group).

## Usage

**1. Explore the data** (optional)
```bash
python eda.py --data data/sales.csv --date-col date --target-col sales
```

**2. Train and compare models**
```bash
python train.py --data data/sales.csv --date-col date --target-col sales
python train.py --data data/sales.csv --group-cols store --country EG --weekend-days 4 5
```
- `--country` adds an official-holiday feature (country code, e.g. `EG`, `US`).
- `--weekend-days` uses Monday = 0 ... Sunday = 6 (default `5 6`; Egypt: `4 5`).
- `--freq` is the data frequency used for forecasting (`D` daily, `W` weekly, `M` monthly).

Saved to `outputs/`: `best_model.joblib`, `model_comparison.csv/.png`,
`actual_vs_predicted.png`, `feature_importance.png`, `metrics.json`.

**3. Forecast the future**
```bash
python forecast.py --periods 30
```

**4. Run the app**
```bash
streamlit run app.py
```

## Method notes
- **Chronological split:** the last 20% of the timeline is the test set. A random split would let the model learn from the future.
- **Model selection:** by cross-validated MAE inside the training period; the test set is used once for reporting.
- **Outliers** are capped in the training data only; the test data stays untouched.
- **Final model:** same settings, refit on all the data so forecasts use the latest history.
- **Limitation:** the features come from the calendar, so tree models forecast seasonality and weekly patterns well, but they cannot extrapolate a strong long-term trend.

## Results
> Fill this in with the numbers printed by `train.py` on your own dataset
> (see `outputs/model_comparison.csv`). Do not publish numbers you did not measure.

| Item | Value |
|---|---|
| Dataset size / period | _TODO_ |
| Best model | _TODO_ |
| Test MAE | _TODO_ |
| Test RMSE | _TODO_ |
| Test MAPE | _TODO_ |
