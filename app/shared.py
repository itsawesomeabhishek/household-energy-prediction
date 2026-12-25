"""What the landing page and the predictor share: the model, its inputs and the ready-made moments."""

import ast
import base64
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import BEST_MODEL, INDOOR_HUMIDITY, INDOOR_TEMPS, MODEL_CARD  # noqa: E402

ROOMS = {"1": "kitchen", "2": "living room", "3": "laundry room", "4": "office", "5": "bathroom",
         "7": "ironing room", "8": "teenager's room", "9": "parents' room"}
FEATURE_HELP = {
    "lag_10min": "Energy used in the previous 10 minutes",
    "lag_20min": "Energy used 20 minutes ago",
    "lag_1h": "Energy used one hour ago",
    "lag_3h": "Energy used three hours ago",
    "lag_24h": "Energy used at the same time yesterday",
    "roll_mean_1h": "Average use over the last hour",
    "roll_mean_3h": "Average use over the last 3 hours",
    "roll_std_1h": "How much use jumped around in the last hour",
    "hour": "Hour of the day, 0 to 23",
    "hour_sin": "Time of day placed on a 24-hour circle (sine)",
    "hour_cos": "Time of day placed on a 24-hour circle (cosine)",
    "day_of_week": "Day of the week, Monday = 0",
    "is_weekend": "1 on Saturday and Sunday, otherwise 0",
    "month": "Month of the year",
    "lights": "Energy used by the lights",
    "T_out": "Outdoor temperature",
    "RH_out": "Outdoor humidity",
    "Windspeed": "Wind speed outside",
    "Visibility": "Visibility outside",
    "Tdewpoint": "Dew point outside",
    "Press_mm_hg": "Air pressure",
    "T_in_out_diff": "Indoor minus outdoor temperature",
    **{f"T{n}_vs_24h": f"Temperature change in the {room} against its last 24 hours" for n, room in ROOMS.items()},
    **{f"RH_{n}_vs_24h": f"Humidity change in the {room} against its last 24 hours" for n, room in ROOMS.items()},
}
SITUATIONS = {
    "Normal evening": dict(hour=18, previous=60, twenty_ago=60, hour_ago=60),
    "Quiet night": dict(hour=3, previous=50, twenty_ago=50, hour_ago=50),
    "Cooking dinner": dict(hour=18, previous=400, twenty_ago=350, hour_ago=90),
    "Burst just ended": dict(hour=20, previous=80, twenty_ago=400, hour_ago=350),
}
STORIES = {  # said by the character of each situation
    "Normal evening": "It is 18:00 and only small things are running. Nothing has jumped recently, so I expect use to stay about the same.",
    "Quiet night": "It is 3:00 and everyone is asleep. Only small loads such as the fridge are running, so use stays low.",
    "Cooking dinner": "The cooker has been on for about 20 minutes. Use stays high, but bursts usually fade, so I expect less than the last 400 Wh.",
    "Burst just ended": "A big appliance has just switched off. Use fell from 400 to 80 Wh, and I expect it to stay low.",
}
VIEWS = ["Prediction", "Model comparison", "Drivers (SHAP)", "Data patterns", "Dataset", "Q&A", "About"]
TYPICAL_3H = 70  # typical 3-hour average in Wh, the original starting value


def python_source(file, name):
    """Read one function from the project's real source file."""
    source = (ROOT / file).read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if getattr(n, "name", None) == name)
    return ast.get_source_segment(source, node)


def asset(name):
    return (ROOT / "app/assets" / name).read_text(encoding="utf-8")


def picture(name):
    """One character from app/assets as a data URI, so it works in HTML and in CSS."""
    art = (ROOT / "app/assets" / f"{name.lower().replace(' ', '-')}.svg").read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(art).decode()


def with_averages(inputs):
    """Work out the averages from the three readings, unless they were set by hand."""
    if not inputs["auto"]:
        return inputs
    hour = np.interp(range(10, 70, 10), [10, 20, 60], [inputs["previous"], inputs["twenty_ago"], inputs["hour_ago"]]).mean()
    return {**inputs, "last_hour_mean": hour, "last_3h_mean": (hour + 2 * TYPICAL_3H) / 3}


@st.cache_resource
def load_model():
    if not BEST_MODEL.exists():
        st.error("No saved model found. Run `python main.py` first.")
        st.stop()
    card = json.loads(MODEL_CARD.read_text(encoding="utf-8"))
    return joblib.load(BEST_MODEL), card


def start_values(card):
    """Every control on a quiet Wednesday evening."""
    return dict(hour=18, day=2, month=3, previous=60, twenty_ago=60, hour_ago=60, last_hour_mean=60, last_3h_mean=70,
                yesterday=60, lights=0, indoor_temp=21.5, indoor_temp_change=0.0, indoor_rh_change=0.0, auto=True,
                outdoor_temp=float(card["feature_median"]["T_out"]), outdoor_rh=float(card["feature_median"]["RH_out"]))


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


@st.cache_data
def preview(name):
    """Prediction for one ready-made moment."""
    model, card = load_model()
    return float(model.predict(moment_row(card, name))[0])


def moment_row(card, name):
    return build_row(card, with_averages({**start_values(card), **SITUATIONS[name]}))
