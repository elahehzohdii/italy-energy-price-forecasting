"""
Streamlit dashboard: Italian day-ahead electricity prices, LEAR vs XGBoost
forecasts, and an AI-generated daily market narrative.

Run: streamlit run app.py
"""

import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.data_fetch import build_dataset
from src.features import build_feature_matrix, train_test_split_by_time
from src.models import fit_lear, fit_xgboost, predict, lear_feature_importance
from src.evaluate import summarize, diebold_mariano_test
from src.ai_narrative import generate_market_narrative, compute_daily_stats

load_dotenv()

st.set_page_config(page_title="Italy Energy Price Intelligence", layout="wide")
st.title("🔌 Italy Day-Ahead Electricity Price Intelligence")
st.caption(
    "Day-ahead prices, a benchmarked forecast comparison (LEAR vs XGBoost), "
    "and an AI-generated plain-English market summary."
)


@st.cache_data(show_spinner="Pulling ENTSO-E data...")
def load_data(days_back: int, use_mock: bool):
    if use_mock:
        return _synthetic_dataset(days_back)
    end = pd.Timestamp.now(tz="Europe/Rome").floor("h")
    start = end - pd.Timedelta(days=days_back)
    return build_dataset(start, end)


def _synthetic_dataset(days_back: int) -> pd.DataFrame:
    """Fallback so the app is demoable without an ENTSO-E key — clearly labeled as synthetic."""
    import numpy as np
    idx = pd.date_range(end=pd.Timestamp.now().floor("h"), periods=days_back * 24, freq="h")
    hour = idx.hour.values
    dow = idx.dayofweek.values
    base = 70 + 15 * np.sin(2 * np.pi * (hour - 8) / 24) + np.where(dow >= 5, -10, 0)
    noise = np.random.default_rng(42).normal(0, 8, len(idx))
    price = np.clip(base + noise, 5, None)
    renewable_share = np.clip(0.3 + 0.2 * np.sin(2 * np.pi * hour / 24) + np.random.default_rng(1).normal(0, 0.05, len(idx)), 0, 1)
    load_mw = 20000 + 5000 * np.sin(2 * np.pi * (hour - 9) / 24) + np.random.default_rng(2).normal(0, 500, len(idx))
    df = pd.DataFrame({"price_eur_mwh": price, "renewable_share": renewable_share, "load_mw": load_mw}, index=idx)
    df.index.name = "timestamp"
    return df


with st.sidebar:
    st.header("Settings")
    use_mock = st.checkbox("Use synthetic demo data (no API key needed)", value=True)
    days_back = st.slider("Days of history to pull", 60, 365, 120)
    test_days = st.slider("Hold-out test window (days)", 7, 60, 30)
    use_ai_mock = st.checkbox("Mock AI narrative (no Anthropic key needed)", value=True)
    run_button = st.button("Run pipeline", type="primary")

if run_button:
    data = load_data(days_back, use_mock)
    features = build_feature_matrix(data)
    train_df, test_df = train_test_split_by_time(features, test_days=test_days)

    with st.spinner("Training LEAR and XGBoost..."):
        lear_model = fit_lear(train_df)
        xgb_model = fit_xgboost(train_df)
        lear_preds = predict(lear_model, test_df)
        xgb_preds = predict(xgb_model, test_df)

    y_true = test_df["price_eur_mwh"]
    y_train = train_df["price_eur_mwh"]

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Actual vs Forecast (hold-out period)")
        chart_df = pd.DataFrame({
            "Actual": y_true,
            "LEAR": lear_preds,
            "XGBoost": xgb_preds,
        })
        st.line_chart(chart_df)

    with col2:
        st.subheader("Model comparison")
        summary = summarize(y_true, y_train, {"LEAR": lear_preds, "XGBoost": xgb_preds})
        st.dataframe(summary.style.format("{:.2f}"))

        dm_stat, p_value = diebold_mariano_test(y_true, lear_preds, xgb_preds)
        st.caption(
            f"Diebold-Mariano test (LEAR vs XGBoost): stat={dm_stat:.2f}, p={p_value:.3f}. "
            + ("Difference is statistically significant (p<0.05)." if p_value < 0.05
               else "Difference is NOT statistically significant — could be noise.")
        )

    st.subheader("What the LEAR model is actually using")
    feature_names = [c for c in train_df.columns if c != "price_eur_mwh"]
    importance = lear_feature_importance(lear_model, feature_names)
    st.bar_chart(importance)

    st.subheader("AI market summary")
    stats = compute_daily_stats(features)
    narrative = generate_market_narrative(
        stats, api_key=os.getenv("ANTHROPIC_API_KEY"), mock=use_ai_mock
    )
    st.info(narrative)

else:
    st.write("Set your options in the sidebar and click **Run pipeline**.")
