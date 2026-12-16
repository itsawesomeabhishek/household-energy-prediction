"""Streamlit demo: predict appliance energy for one 10-minute interval.

    streamlit run app/app.py
"""

import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import BEST_MODEL, INDOOR_HUMIDITY, INDOOR_TEMPS, MODEL_CARD, REPORTS  # noqa: E402
from src.explain import inner_model  # noqa: E402

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = {"January": 1, "February": 2, "March": 3, "April": 4, "May": 5}

st.set_page_config(page_title="Appliance energy predictor", page_icon="⚡", layout="wide")


@st.cache_resource
def load_model():
    if not BEST_MODEL.exists():
        st.error("No saved model found. Run `python main.py` first.")
        st.stop()
    card = json.loads(MODEL_CARD.read_text(encoding="utf-8"))
    return joblib.load(BEST_MODEL), card


@st.cache_resource
def load_explainer(_model):
    import shap

    pipeline, estimator = inner_model(_model)
    return shap.TreeExplainer(estimator) if pipeline is None else None


def build_row(card, inputs):
    """Start from typical training values, then apply the slider inputs."""
    row = pd.Series(card["feature_median"], dtype=float)[card["features"]]

    hour = inputs["hour"] + 0.5  # middle of the hour for the cyclic encoding
    row["hour"] = inputs["hour"]
    row["hour_sin"], row["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    row["day_of_week"] = inputs["day"]
    row["is_weekend"] = int(inputs["day"] >= 5)
    row["month"] = inputs["month"]

    row["T_out"] = inputs["outdoor_temp"]
    row["RH_out"] = inputs["outdoor_rh"]
    row["T_in_out_diff"] = inputs["indoor_temp"] - inputs["outdoor_temp"]
    # One slider moves every room by the same amount against its own 24-hour mean.
    row[[f"{name}_vs_24h" for name in INDOOR_TEMPS]] = inputs["indoor_temp_change"]
    row[[f"{name}_vs_24h" for name in INDOOR_HUMIDITY]] = inputs["indoor_rh_change"]
    row["lights"] = inputs["lights"]

    recent = [inputs["previous"], inputs["twenty_ago"]]
    row["lag_10min"], row["lag_20min"] = recent
    row["lag_1h"] = inputs["hour_ago"]
    row["roll_mean_1h"] = inputs["last_hour_mean"]
    row["roll_mean_3h"] = row["lag_3h"] = inputs["last_3h_mean"]  # 3 h lag approximated by the 3 h mean
    row["roll_std_1h"] = float(np.std([*recent, inputs["hour_ago"], inputs["last_hour_mean"]], ddof=1))
    row["lag_24h"] = inputs["yesterday"]
    return row.to_frame().T


def slider(label, card, feature, default=None, step=1.0, fmt=None):
    low, high = float(card["feature_min"][feature]), float(card["feature_max"][feature])
    value = float(card["feature_median"][feature] if default is None else default)
    return st.slider(label, low, high, value, step=step, format=fmt)


model, card = load_model()
st.title("⚡ Household appliance energy predictor")
st.caption(
    f"{card['model']} trained on UCI Appliances Energy Prediction data "
    f"({card['training_period'][0][:10]} to {card['training_period'][1][:10]}). "
    "Predicts appliance energy used in the next 10-minute interval."
)

with st.sidebar:
    st.header("Conditions")
    hour = st.slider("Hour of day", 0, 23, 18)
    day = DAYS.index(st.selectbox("Day of week", DAYS, index=2))
    month = MONTHS[st.selectbox("Month", list(MONTHS), index=2)]
    indoor_temp = st.slider("Average indoor temperature (°C)", 16.0, 27.0, 21.5, 0.1)
    outdoor_temp = slider("Outdoor temperature (°C)", card, "T_out", step=0.1)
    indoor_temp_change = st.slider("Indoor temperature change vs last 24 h (°C)", -3.0, 3.0, 0.0, 0.1,
                                   help="Positive when rooms are warmer than their 24-hour average, "
                                        "for example while cooking.")
    indoor_rh_change = st.slider("Indoor humidity change vs last 24 h (%)", -10.0, 15.0, 0.0, 0.5,
                                 help="Positive when the air is damper than usual, for example after a shower.")
    outdoor_rh = slider("Outdoor humidity (%)", card, "RH_out", step=0.5)
    lights = st.select_slider("Lighting energy (Wh)", options=[0, 10, 20, 30, 40, 50], value=0)

    st.header("Recent appliance use (Wh)")
    previous = st.slider("Previous 10 minutes", 10, 800, 60, 10)
    twenty_ago = st.slider("20 minutes ago", 10, 800, 60, 10)
    hour_ago = st.slider("One hour ago", 10, 800, 60, 10)
    last_hour_mean = st.slider("Average over the last hour", 10, 800, 60, 10)
    last_3h_mean = st.slider("Average over the last 3 hours", 10, 600, 70, 10)
    yesterday = st.slider("Same time yesterday", 10, 800, 60, 10)

inputs = dict(hour=hour, day=day, month=month, indoor_temp=indoor_temp, outdoor_temp=outdoor_temp,
              indoor_temp_change=indoor_temp_change, indoor_rh_change=indoor_rh_change,
              outdoor_rh=outdoor_rh, lights=lights, previous=previous, twenty_ago=twenty_ago,
              hour_ago=hour_ago, last_hour_mean=last_hour_mean, last_3h_mean=last_3h_mean,
              yesterday=yesterday)
row = build_row(card, inputs)
prediction = float(model.predict(row)[0])

predict_tab, compare_tab, drivers_tab, data_tab = st.tabs(
    ["Prediction", "Model comparison", "Drivers (SHAP)", "Data patterns"]
)

with predict_tab:
    left, middle, right = st.columns(3)
    left.metric("Predicted appliance energy", f"{prediction:.0f} Wh",
                delta=f"{prediction - previous:+.0f} Wh vs previous 10 min", delta_color="off")
    middle.metric("Average power over the interval", f"{prediction * 6:.0f} W")
    right.metric("Model test RMSE", f"{card['test_scores']['RMSE']:.1f} Wh",
                 help="Root mean squared error on the held-out final 20% of the timeline.")

    explainer = load_explainer(model)
    if explainer is not None:
        contribution = pd.Series(explainer.shap_values(row)[0], index=card["features"])
        top = contribution.reindex(contribution.abs().sort_values(ascending=False).index).head(10)
        st.subheader("What pushed this prediction up or down")
        st.caption("SHAP contributions on the log-Wh scale. Positive values raise the prediction.")
        chart = pd.DataFrame({"feature": top.index, "contribution": top.values,
                              "effect": np.where(top.values >= 0, "raises", "lowers")})
        bars = alt.Chart(chart).mark_bar(cornerRadius=3).encode(
            x=alt.X("contribution:Q", title="SHAP contribution (log Wh)"),
            y=alt.Y("feature:N", sort=list(top.index), title=None),
            color=alt.Color("effect:N", scale=alt.Scale(domain=["raises", "lowers"],
                                                        range=["#257de0", "#f47230"]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["feature", alt.Tooltip("contribution:Q", format="+.3f"), "effect"],
        )
        st.altair_chart(bars, width="stretch")
    with st.expander("Feature values sent to the model"):
        st.dataframe(row.T.rename(columns={row.index[0]: "value"}).style.format("{:.2f}"))

with compare_tab:
    scores = pd.read_csv(REPORTS / "test_scores.csv")
    st.subheader("Test-period scores (final 20% of the timeline)")
    st.dataframe(
        scores[["model", "RMSE", "MAE", "R2", "MAPE", "cv_rmse", "setting"]]
        .rename(columns={"cv_rmse": "CV RMSE"})
        .style.format({"RMSE": "{:.2f}", "MAE": "{:.2f}", "R2": "{:.3f}", "MAPE": "{:.1%}",
                       "CV RMSE": "{:.2f}"}, na_rep="–"),
        hide_index=True, width="stretch",
    )
    st.image(str(REPORTS / "07_model_comparison.png"))
    st.image(str(REPORTS / "08_actual_vs_predicted.png"))
    st.image(str(REPORTS / "09_residuals.png"))

with drivers_tab:
    st.image(str(REPORTS / "11_shap_summary.png"))
    shap_table = pd.read_csv(REPORTS / "shap_importance.csv").head(10)
    st.dataframe(shap_table.style.format({"mean_abs_shap": "{:.4f}", "share": "{:.1%}",
                                          "value_shap_correlation": "{:+.2f}"}),
                 hide_index=True, width="stretch")
    st.image(str(REPORTS / "10_feature_importance.png"))

with data_tab:
    for name in ["01_target_distribution", "02_daily_weekly_pattern", "06_time_split", "03_target_correlation"]:
        st.image(str(REPORTS / f"{name}.png"))
