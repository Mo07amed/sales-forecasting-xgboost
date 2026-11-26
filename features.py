"""Date-based feature engineering (calendar, season, holidays)."""
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

DATE_FEATURES = ["year", "month", "day", "dayofweek", "weekofyear", "quarter",
                 "season", "is_weekend", "is_month_start", "is_month_end", "is_holiday"]


def season_of(month: pd.Series) -> pd.Series:
    """1 = winter (Dec-Feb), 2 = spring, 3 = summer, 4 = autumn."""
    return (month % 12 // 3) + 1


def holiday_dates(dates: pd.Series, country):
    """Official holidays of `country` (needs the optional 'holidays' package)."""
    if not country:
        return pd.DatetimeIndex([])
    try:
        import holidays
    except ImportError:
        print("Package 'holidays' is not installed - skipping the holiday feature.")
        return pd.DatetimeIndex([])
    years = range(dates.min().year, dates.max().year + 1)
    return pd.DatetimeIndex(list(holidays.country_holidays(country, years=years).keys()))


def build_features(df, date_col, group_cols, country=None, weekend_days=(5, 6), encoder=None):
    """Return (X, encoder). Weekday numbers: Monday = 0 ... Sunday = 6."""
    d = df[date_col]
    X = pd.DataFrame(index=df.index)
    X["year"] = d.dt.year
    X["month"] = d.dt.month
    X["day"] = d.dt.day
    X["dayofweek"] = d.dt.dayofweek
    X["weekofyear"] = d.dt.isocalendar().week.astype(int)
    X["quarter"] = d.dt.quarter
    X["season"] = season_of(X["month"])
    X["is_weekend"] = X["dayofweek"].isin(list(weekend_days)).astype(int)
    X["is_month_start"] = d.dt.is_month_start.astype(int)
    X["is_month_end"] = d.dt.is_month_end.astype(int)
    X["is_holiday"] = d.dt.normalize().isin(holiday_dates(d, country)).astype(int)
    X = X[DATE_FEATURES]

    if group_cols:  # e.g. store / product columns -> numeric codes
        values = df[group_cols].astype(str)
        if encoder is None:
            encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            codes = encoder.fit_transform(values)
        else:
            codes = encoder.transform(values)
        for i, col in enumerate(group_cols):
            X[f"group_{col}"] = codes[:, i].astype(int)
    return X, encoder
