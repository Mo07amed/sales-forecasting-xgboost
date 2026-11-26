"""Streamlit demo: forecast future sales with the trained model.

Run:
    streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from forecast import make_forecast

MODEL_PATH = Path("outputs/best_model.joblib")
METRICS_PATH = Path("outputs/metrics.json")

st.set_page_config(page_title="Sales Forecasting", page_icon="📈")
st.title("Sales Forecasting | توقع المبيعات")

if not MODEL_PATH.exists():
    st.error("Model not found. Train it first: `python train.py --data data/sales.csv`")
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


bundle = load_bundle()

if METRICS_PATH.exists():
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Model", m["model"])
    c2.metric("Test MAE", f"{m['test_mae']:,.2f}")
    c3.metric("Test RMSE", f"{m['test_rmse']:,.2f}")

periods = st.slider("Number of periods to forecast", 7, 180, 30)
forecast = make_forecast(bundle, periods)

date_col = bundle["date_col"]
chart = pd.concat([
    bundle["history_tail"].set_index(date_col)["value"].rename("history"),
    forecast.groupby(date_col)["forecast"].sum().rename("forecast"),
], axis=1)
st.line_chart(chart)
st.dataframe(forecast, use_container_width=True)
st.download_button("Download forecast (CSV)", forecast.to_csv(index=False).encode("utf-8-sig"),
                   "forecast.csv", "text/csv")
