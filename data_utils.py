"""Loading and cleaning of the historical sales data."""
import pandas as pd


def load_data(path, date_col, target_col, group_cols):
    """Read the CSV and return one row per date (and per group), sorted by date."""
    df = pd.read_csv(path)
    missing = [c for c in [date_col, target_col, *group_cols] if c not in df.columns]
    if missing:
        raise SystemExit(f"Columns not found: {missing}. Available: {list(df.columns)}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[date_col])

    # Several rows on the same date (e.g. many transactions) -> total per date/group
    df = df.groupby([date_col, *group_cols], as_index=False)[target_col].sum(min_count=1)
    return df.sort_values(date_col).reset_index(drop=True)


def fill_missing(df, target_col, group_cols):
    """Fill missing target values by linear interpolation (per group)."""
    n_missing = int(df[target_col].isna().sum())
    if group_cols:
        df[target_col] = df.groupby(group_cols)[target_col].transform(
            lambda s: s.interpolate(limit_direction="both"))
    else:
        df[target_col] = df[target_col].interpolate(limit_direction="both")
    return df.dropna(subset=[target_col]).reset_index(drop=True), n_missing


def cap_outliers(train, target_col, group_cols, k=1.5):
    """Cap outliers with the IQR rule. Bounds come from the TRAIN data only."""
    train = train.copy()
    key = (train[group_cols].astype(str).agg("|".join, axis=1)
           if group_cols else pd.Series(0, index=train.index))
    grouped = train.groupby(key)[target_col]
    q1 = grouped.transform(lambda s: s.quantile(0.25))
    q3 = grouped.transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    capped = train[target_col].clip(lower=q1 - k * iqr, upper=q3 + k * iqr)
    n_capped = int((capped != train[target_col]).sum())
    train[target_col] = capped
    return train, n_capped


def time_split(df, date_col, test_size):
    """Chronological split: the last part of the timeline is the test set."""
    dates = df[date_col].drop_duplicates().sort_values().to_numpy()
    cutoff = dates[int(len(dates) * (1 - test_size))]
    return cutoff, df[date_col] < cutoff
