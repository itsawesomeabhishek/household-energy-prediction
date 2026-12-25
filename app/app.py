"""Streamlit demo: predict appliance energy for one 10-minute interval.

    streamlit run app/app.py
"""

import ast
import base64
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
METRIC_HELP = {
    "RMSE": "Root mean squared error, in Wh. The typical size of an error, with big misses counted extra. Lower is better.",
    "MAE": "Mean absolute error, in Wh. How far off a prediction is on average. Lower is better.",
    "R2": "Share of the ups and downs in energy use that the model explains. 1 is perfect, 0 is no better than always guessing the average.",
    "MAPE": "Mean absolute percentage error. The average error as a percentage of the real value. Lower is better.",
    "CV RMSE": "RMSE from 5 cross-validation rounds inside the training period. The best model is chosen with this, not with the test score.",
}
MODEL_HELP = {
    "Naive (previous value)": "Repeats the last reading. Every real model should beat this.",
    "Linear Regression": "Adds up the features, each with a fixed weight.",
    "Ridge": "Linear Regression that keeps its weights small to avoid overfitting.",
    "Random Forest": "Averages 152 decision trees, each trained on a random part of the data.",
    "Gradient Boosting": "Builds small trees one after another, each correcting the errors so far.",
    "XGBoost": "A faster, more regularized version of gradient boosting.",
}
CONTROLS = {  # name on screen, unit, why it matters
    "hour": ("Hour of day", ":00", "The home is quiet at night and busiest around 18:00."),
    "day": ("Day of week", "", "The daily routine changes at the weekend, but the day alone has a small effect."),
    "month": ("Month", "", "The month has very little effect on the next 10 minutes."),
    "previous": ("Previous 10 minutes", " Wh", "Appliances run in bursts, so the latest reading is the strongest clue."),
    "twenty_ago": ("20 minutes ago", " Wh", "It shows whether a burst has just started or has already been going on."),
    "hour_ago": ("One hour ago", " Wh", "It helps show whether the whole hour was busy or only the last few minutes."),
    "last_hour_mean": ("Average over the last hour", " Wh", "A high average means a long busy session, not just one spike."),
    "last_3h_mean": ("Average over the last 3 hours", " Wh", "It is a longer memory of how busy the home has been."),
    "yesterday": ("Same time yesterday", " Wh", "Habits repeat, but recent use matters much more."),
    "lights": ("Lighting energy", " Wh", "Lights suggest that someone is at home, but the effect is small."),
    "indoor_temp": ("Average indoor temperature", " °C", "Only the gap between indoors and outdoors is used, and its effect is small."),
    "outdoor_temp": ("Outdoor temperature", " °C", "Weather changes slowly, so it hardly affects the next 10 minutes."),
    "outdoor_rh": ("Outdoor humidity", " %", "Weather changes slowly, so it hardly affects the next 10 minutes."),
    "indoor_temp_change": ("Indoor temperature change", " °C", "It is an indirect clue about activity at home, so the model can move either way."),
    "indoor_rh_change": ("Indoor humidity change", " %", "It is an indirect clue about activity at home, so the model can move either way."),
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
TOUR = [  # character, title, words, part to point at, tab to open, situation to set up
    ("guide-calm", "Hi, I am your guide", "This number is the answer: the energy a home's appliances will use in the next 10 minutes.",
     ".st-key-answer", "Prediction", "Normal evening"),
    ("cooking-dinner", "Pick a moment", "Each card is a ready-made situation. I picked <b>Cooking dinner</b>, and the prediction is now <b>{prediction:.0f} Wh</b>.",
     ".st-key-pick", "Prediction", "Cooking dinner"),
    ("guide-calm", "Or set it yourself", "Recent use matters most. Move a slider and I will tell you what changed and why.",
     ".st-key-recent", "Prediction", None),
    ("guide-up", "See every possible answer", "The orange dot is your setting. The blue line shows every other value. Its explanation and Python code are under the chart.",
     ".st-key-diagram-what-happens-when-you-change-it", "Prediction", None),
    ("drivers", "Why this answer?", "Blue bars push the prediction up and orange bars pull it down. The longest bar matters most.",
     ".st-key-diagram-what-pushed-this-prediction-up-or-down", "Prediction", None),
    ("models", "Is the model any good?", "Five models took the same test. Random Forest won: its error is 13% lower than just repeating the last reading.",
     ".st-key-diagram-which-model-predicts-best", "Model comparison", None),
    ("drivers", "What matters overall?", "The previous 10 minutes give 55% of the total effect. The weather hardly matters.",
     ".st-key-diagram-which-features-matter-most-overall", "Drivers (SHAP)", None),
    ("data", "Where does the data come from?", "One home in Belgium, 19,735 readings. This tab shows real rows and explains every column.",
     ".st-key-facts", "Dataset", None),
    ("guide-down", "Any questions?", "Short answers to common questions are here. Type a word such as <b>leakage</b> to find one quickly.",
     ".st-key-ask", "Q&A", None),
]
TYPICAL_3H = 70  # typical 3-hour average in Wh, the original starting value
BLUE, ORANGE, LIGHT_BLUE, GRAY = "#257de0", "#f47230", "#a9c9ee", "#9c9c9c"


def python_source(file, name):
    """Read one function from the project's real source file."""
    source = (ROOT / file).read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if getattr(n, "name", None) == name)
    return ast.get_source_segment(source, node)


def picture(name):
    """One character from app/assets as a data URI, so it works in HTML and in CSS."""
    art = (ROOT / "app/assets" / f"{name.lower().replace(' ', '-')}.svg").read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(art).decode()


def speak(character, title, text, live=False):
    """A character with a speech bubble."""
    st.html(f"<div class='speak'><img src='{picture(character)}' alt=''>"
            f"<div class='bubble'{' role=status' if live else ''}><h3>{title}</h3>{text}</div></div>")


def diagram(title, summary, draw, happening, reading, code_does, file, name):
    """One diagram with its summary, explanation and the Python that draws it."""
    with st.container(key=f"diagram-{title.lower().replace(' ', '-').strip('?')}"):
        st.header(title)
        st.markdown(summary)
        if callable(draw):
            draw()
        else:
            st.image(str(REPORTS / f"{draw}.png"))
        what, how, code = st.tabs(["What is happening", "How to read it", "Python code"])
        what.markdown(happening)
        how.markdown(reading)
        with code:
            st.markdown(f"{code_does} This is `{name}()` in `{file}`.")
            st.code(python_source(file, name), language="python", height=330)


def read_questions():
    """Read app/questions.md into {group: {question: answer}}."""
    groups = {}
    for block in (ROOT / "app/questions.md").read_text(encoding="utf-8").split("\n## ")[1:]:
        group, *questions = block.split("\n### ")
        groups[group.strip()] = {question.strip(): answer.strip()
                                 for question, _, answer in (text.partition("\n") for text in questions)}
    return groups


def with_averages(inputs):
    """Work out the averages from the three readings, unless they were set by hand."""
    if not inputs["auto"]:
        return inputs
    hour = np.interp(range(10, 70, 10), [10, 20, 60], [inputs["previous"], inputs["twenty_ago"], inputs["hour_ago"]]).mean()
    return {**inputs, "last_hour_mean": hour, "last_3h_mean": (hour + 2 * TYPICAL_3H) / 3}


def show_value(key, value):
    if key == "day":
        return DAYS[value]
    if key == "month":
        return next(name for name, number in MONTHS.items() if number == value)
    return f"{value:g}{CONTROLS[key][1]}".replace(" ", "\u00a0")


def what_if_table(model, card, inputs, key):
    """Predict again for every value of one control, keeping the others fixed."""
    low, high = RANGES[key]
    values = range(low, high + 1) if key in ("hour", "day", "month") else np.linspace(low, high, 40)
    rows = [build_row(card, with_averages({**inputs, key: value})) for value in values]
    return pd.DataFrame({"value": list(values), "prediction": model.predict(pd.concat(rows))})


def axis_title(key):
    name, unit, _ = CONTROLS[key]
    return f"{name} ({unit.strip()})" if unit.strip(" :0") else name


def what_if_chart(table, key, value, prediction):
    """Line: prediction for every value. Dot: where the control is now."""
    x = alt.X("value:Q", title=axis_title(key), scale=alt.Scale(nice=False))
    y = alt.Y("prediction:Q", title="Predicted Wh", scale=alt.Scale(zero=True))
    tips = [alt.Tooltip("value:Q", title=CONTROLS[key][0], format=".4~g"), alt.Tooltip("prediction:Q", title="Predicted Wh", format=".0f")]
    now = pd.DataFrame({"value": [value], "prediction": [prediction]})
    line = alt.Chart(table).mark_line(color=BLUE, strokeWidth=3).encode(x=x, y=y)
    near = alt.selection_point(fields=["value"], on="pointerover", nearest=True, empty=False, clear="pointerout")
    hover = alt.Chart(table).mark_circle(size=130, color=BLUE).encode(
        x=x, y=y, tooltip=tips, opacity=alt.condition(near, alt.value(1), alt.value(0))).add_params(near)
    dot = alt.Chart(now).mark_circle(color=ORANGE, size=220, opacity=1).encode(x=x, y=y, tooltip=tips)
    return (line + hover + dot).properties(height=280, background="white")


def fade_others(chart):
    """Point at a bar and the other bars fade."""
    pointed = alt.selection_point(fields=["name"], on="pointerover", clear="pointerout")
    return chart.encode(opacity=alt.condition(pointed, alt.value(1), alt.value(0.3))).add_params(pointed)


def names_axis(order):
    return alt.Y("name:N", sort=list(order), title=None,
                 axis=alt.Axis(labelLimit=240, labelOverlap=False, labelFontSize=13))


def prediction_chart(contributions):
    """Draw how far each feature pushed this one prediction."""
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(10)
    table = pd.DataFrame({"name": top.index, "contribution": top.to_numpy(),
                          "meaning": [FEATURE_HELP[feature] for feature in top.index],
                          "effect": np.where(top >= 0, "raises", "lowers")})
    return fade_others(alt.Chart(table).mark_bar(cornerRadius=2).encode(
        x=alt.X("contribution:Q", title="SHAP contribution (log Wh)", axis=alt.Axis(tickCount=7)),
        y=names_axis(top.index),
        color=alt.Color("effect:N", scale=alt.Scale(domain=["raises", "lowers"], range=[BLUE, ORANGE]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=["name", "meaning", alt.Tooltip("contribution:Q", format="+.3f"), "effect"],
    )).properties(height=alt.Step(32), background="white", padding={"left": 12, "right": 12, "top": 12, "bottom": 12})


def model_chart(scores, metric, best):
    """Compare every model on one score, best at the top."""
    order = scores.sort_values(metric, ascending=metric != "R2").rename(columns={"model": "name"})
    order["about"] = order["name"].map(MODEL_HELP)
    order["kind"] = np.where(order["name"] == best, "chosen model",
                             np.where(order["name"].str.startswith("Naive"), "simple guess", "other models"))
    number = {"R2": ".3f", "MAPE": ".1%"}.get(metric, ".1f")
    base = alt.Chart(order).encode(
        x=alt.X(f"{metric}:Q", axis=alt.Axis(format=number, tickCount=6)), y=names_axis(order["name"]),
        tooltip=["name", "about", alt.Tooltip(f"{metric}:Q", format=number), "setting"])
    bars = fade_others(base.mark_bar(cornerRadius=2).encode(color=alt.Color(
        "kind:N", legend=alt.Legend(title=None, orient="top"),
        scale=alt.Scale(domain=["chosen model", "other models", "simple guess"], range=[BLUE, LIGHT_BLUE, GRAY]))))
    values = base.mark_text(align="left", dx=6, fontSize=13).encode(text=alt.Text(f"{metric}:Q", format=number))
    return (bars + values).properties(height=alt.Step(40), background="white", padding={"left": 12, "right": 12, "top": 12, "bottom": 12})


def driver_chart(shap_table):
    """Rank features by their average effect on the predictions."""
    table = shap_table.rename(columns={"feature": "name"})
    table["meaning"] = table["name"].map(FEATURE_HELP)
    return fade_others(alt.Chart(table).mark_bar(cornerRadius=2, color=BLUE).encode(
        x=alt.X("share:Q", title="Share of the total effect", axis=alt.Axis(format=".0%", tickCount=7)),
        y=names_axis(table["name"]),
        tooltip=["name", "meaning", alt.Tooltip("share:Q", format=".1%")],
    )).properties(height=alt.Step(32), background="white", padding={"left": 12, "right": 12, "top": 12, "bottom": 12})


STYLE = """<style>
[data-testid="stMainBlockContainer"]{max-width:1120px;padding-top:4.5rem}
h1.title{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:clamp(2.5rem,5.6vw,4.4rem);line-height:1;letter-spacing:-.05em;margin:0 0 .4rem;padding:0;color:#1A1A1A}
h1.title span{display:block;color:#7A7A7A}
[data-testid="stMain"] h2{letter-spacing:-.035em;line-height:1.1}
[data-testid="stSidebar"] h2{letter-spacing:-.03em}
.intro{max-width:62ch;color:#5A5A5A}
[class*="st-key-diagram-"]{background:#FFF;border-radius:20px;padding:clamp(1.1rem,3vw,2.25rem);margin-top:1rem}
[data-testid="stMetric"]{min-height:175px;background:#FFF;border:0;border-radius:20px;padding:1.25rem 1.5rem}
[data-testid="stMetricValue"]{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:2.6rem;letter-spacing:-.04em}
.st-key-answer [data-testid="stMetric"]{background:#1A1A1A}
.st-key-answer [data-testid="stMetric"] *{color:#FAFAFA}
.st-key-answer [data-testid="stMetric"] [data-testid="stTooltipIcon"] svg *{stroke:#FAFAFA !important}
.st-key-answer [data-testid="stMetricDelta"]{background:#343434}
.st-key-views [data-testid="stTab"]{height:auto;padding:.5rem 1.1rem;border-radius:100px}
.st-key-views [data-testid="stTab"] p{font-weight:700}
.st-key-views [data-testid="stTab"][aria-selected="true"]{background:#1A1A1A}
.st-key-views [data-testid="stTab"][aria-selected="true"] p{color:#FAFAFA}
.st-key-views [class*="st-key-diagram-"] [data-testid="stTab"]{padding:.4rem .1rem;margin-right:1rem;border-radius:0;background:none}
.st-key-views [class*="st-key-diagram-"] [data-testid="stTab"] p{color:#686868;font-weight:600}
.st-key-views [class*="st-key-diagram-"] [data-testid="stTab"][aria-selected="true"] p{color:#1A1A1A}
button[data-variant="segmented_control"][aria-checked="true"],button[data-variant="segmented_control"][aria-checked="true"] *{background:#1A1A1A !important;color:#FAFAFA !important}
.st-key-views [role="tablist"]{flex-wrap:wrap;gap:.25rem .5rem}
.st-key-views [role="tablist"]::after{display:none}
.st-key-views [data-testid="stTab"] .react-aria-SelectionIndicator{display:none}
.st-key-views [class*="st-key-diagram-"] [data-testid="stTab"] .react-aria-SelectionIndicator{display:block}
[data-testid="stSidebarHeader"]{height:2.75rem;margin:0}
[data-testid="stSidebarUserContent"]{padding-bottom:2rem}
[data-testid="stSidebar"] :has(> .st-key-live){position:sticky;top:0;z-index:20}
.st-key-live{background:#F8F8F8;padding:.25rem 0 .6rem}
.live{display:flex;align-items:center;justify-content:space-between;gap:.75rem;background:#1A1A1A;color:#FAFAFA;border-radius:16px;padding:.8rem 1.1rem;font-size:.85rem;line-height:1.35}
.live strong{display:flex;align-items:baseline;font:800 1.9rem/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.04em;white-space:nowrap}
.live div span{color:#C9C9C9;display:block}
.st-key-pick{display:grid;grid-template-columns:1fr 1fr;gap:.6rem}
.st-key-pick>*{width:100%!important;min-width:0}
.st-key-pick button{width:100%;min-height:150px;align-items:flex-end;padding:100px .3rem .55rem;background:#FFF no-repeat center 8px/auto 94px;border:1.5px solid #DADADA;border-radius:16px;transition:border-color .15s,background-color .15s}
.st-key-pick button:hover{border-color:#1A1A1A}
.st-key-pick button p{font-size:.86rem;line-height:1.3;white-space:normal}
.st-key-pick button p strong{display:block;font-weight:700}
.st-key-recent,.st-key-when{background:#FFF;border:1px solid #E4E4E4;border-radius:16px;padding:1.1rem 1.1rem .9rem}
[data-testid="stSidebar"] h2{padding:.4rem 0 .7rem}
[data-testid="stSidebar"] h3{padding:0 0 .6rem}
[data-testid="stSidebar"] [data-testid="stSliderTickBar"]{opacity:1;visibility:visible}
[data-testid="stSidebar"] [data-testid="stSliderTickBar"] p{font-size:.72rem;color:#767676}
[data-testid="stSliderThumbValue"] p{font-weight:700}
[data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]){background:#f47230}
.speak{display:flex;align-items:flex-end;gap:1.6rem;background:#FFF;border-radius:20px;padding:1.4rem clamp(1.1rem,3vw,2.25rem) 0;overflow:hidden}
.speak img{width:clamp(120px,19vw,200px);flex:none;display:block}
.bubble{position:relative;flex:1;background:#F3F3F3;border-radius:18px;padding:1.1rem 1.35rem;margin-bottom:1.4rem;align-self:center;line-height:1.55}
.bubble::before{content:"";position:absolute;left:-13px;bottom:30px;border:solid transparent;border-width:9px 14px 9px 0;border-right-color:#F3F3F3}
.bubble h3{font:800 1.35rem/1.2 'Bricolage Grotesque',sans-serif;letter-spacing:-.03em;margin:0 0 .35rem;padding:0}
.bubble p{margin:.3rem 0 0}.bubble .hint{color:#686868;font-size:.92rem}
.live strong span{font-size:0}
.live strong span::after{counter-reset:n var(--n);content:counter(n) / "";font-size:1.9rem;--n:var(--to);animation:count .7s ease-out}
.speak img{animation:arrive .55s cubic-bezier(.3,1.5,.5,1)}
.bubble{transform-origin:0 80%;animation:pop .4s .08s cubic-bezier(.3,1.35,.5,1) backwards}
[data-testid="stTabPanel"]{animation:show .35s ease-out}
[class*="st-key-diagram-"],[data-testid="stMetric"]{transition:box-shadow .25s}
[class*="st-key-diagram-"]:hover,[data-testid="stMetric"]:hover{box-shadow:0 10px 30px rgba(20,20,20,.09)}
.st-key-pick button{transition:translate .2s,scale .12s,box-shadow .2s,border-color .15s,background-size .25s,background-position .25s}
.st-key-pick button:hover{translate:0 -3px;box-shadow:0 8px 18px rgba(20,20,20,.12);background-size:auto 100px;background-position:center 2px}
.stButton button:active{scale:.96}
.stButton button,.stTooltipIcon svg,[data-testid="stSelectbox"] [role="group"],[data-testid="stExpander"] summary svg{transition:translate .2s,scale .15s,box-shadow .2s,background-color .15s}
.stTooltipIcon button:hover svg{scale:1.2}
[data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]){transition:scale .15s,box-shadow .15s}
[data-testid="stSlider"] div:has(> [data-testid="stSliderThumbValue"]):hover{scale:1.2;box-shadow:0 0 0 6px rgba(244,114,48,.2)}
.st-key-views [data-testid="stTab"]{transition:background-color .2s,scale .12s}
.st-key-views [data-testid="stTab"]:active{scale:.96}
.st-key-views [data-testid="stTab"]:not([aria-selected="true"]):hover{background:#DEDEDE}
.st-key-views [class*="st-key-diagram-"] [data-testid="stTab"]:not([aria-selected="true"]):hover{background:none}
.st-key-views [class*="st-key-diagram-"] [data-testid="stTab"]:hover p{color:#1A1A1A}
.steps{display:flex;flex-wrap:wrap;gap:.6rem;margin:.2rem 0 .4rem!important;padding:0!important;list-style:none;counter-reset:step}
.steps li{flex:1 1 230px;margin:0!important;background:#F3F3F3;border-radius:14px;padding:.9rem 1rem;line-height:1.4;font-size:.9rem;counter-increment:step;transition:translate .2s,background-color .2s}
.steps li:hover{translate:0 -3px;background:#E7F0FC}
.steps li::before{content:counter(step);display:grid;place-items:center;width:1.6rem;height:1.6rem;border-radius:99px;background:#1A1A1A;color:#FFF;font-weight:700;font-size:.8rem;margin-bottom:.5rem}
.steps b{display:block;font-size:1rem}
.steps strong{display:block;font:800 1.7rem/1.1 'Bricolage Grotesque',sans-serif;letter-spacing:-.04em;color:#257de0;margin:.15rem 0 .4rem}
.steps strong small{font:600 .85rem Manrope,sans-serif;letter-spacing:0;color:#5A5A5A}
.steps.limits li::before{content:"!";background:#f47230}
.steps.limits li{flex-basis:40%}
.steps.limits li:hover{background:#FEEFE7}
.about{display:flex;align-items:flex-end;gap:1.8rem;flex-wrap:wrap}
.about dl{flex:1 1 320px;display:grid;grid-template-columns:auto 1fr;gap:.55rem 1.4rem;margin:0 0 .4rem}
.about dt{color:#686868}.about dd{margin:0;font-weight:600}
.st-key-questions [data-testid="stExpander"] details{background:#FFF;border-color:#E4E4E4;transition:border-color .2s}
.st-key-questions [data-testid="stExpander"] details:hover{border-color:#1A1A1A}
.st-key-questions [data-testid="stExpander"] summary p{font-weight:600;font-size:1rem}
.st-key-questions [data-testid="stExpander"] em{color:#686868}
.st-key-ask{background:#FFF;border-radius:20px;padding:1.1rem 1.4rem}
@supports(animation-timeline:view()){[class*="st-key-diagram-"] h2{animation:rise linear both;animation-timeline:view();animation-range:entry 0% entry 260%}}
@property --n{syntax:"\\3c integer>";inherits:false;initial-value:0}
@keyframes count{from{--n:var(--from)}}
@keyframes arrive{from{translate:0 45%}}
@keyframes pop{from{opacity:0;scale:.92}}
@keyframes show{from{opacity:0}}
@keyframes rise{from{opacity:.2;translate:0 14px}}
@keyframes hop-0{40%{scale:1.09}}@keyframes hop-1{40%{scale:1.09}}
#tour-spot{position:fixed;z-index:1000000;pointer-events:none;border-radius:24px;opacity:0;outline:3px solid #f47230;box-shadow:0 0 0 200vmax rgba(20,20,20,.42);transition:opacity .3s}
body:has(.st-key-tour) [data-testid="stMainBlockContainer"]{padding-bottom:22rem}
[class*="st-key-diagram-"],.st-key-answer,.st-key-facts,.st-key-ask{scroll-margin-top:4.5rem}
.st-key-pick,.st-key-recent{scroll-margin-top:7rem}
.st-key-tour{position:fixed;right:1.25rem;bottom:1.25rem;z-index:1000001;width:min(500px,calc(100vw - 1.5rem))!important;background:#FFF;border-radius:20px;padding:1rem 1.1rem;box-shadow:0 18px 50px rgba(20,20,20,.35);gap:.7rem;animation:pop .4s cubic-bezier(.3,1.35,.5,1)}
.tour{display:flex;gap:1rem;align-items:flex-end}
.tour img{width:112px;flex:none;margin-bottom:-.2rem;animation:arrive .5s cubic-bezier(.3,1.5,.5,1)}
.tour h3{font:800 1.25rem/1.2 'Bricolage Grotesque',sans-serif;letter-spacing:-.03em;margin:0 0 .3rem;padding:0}
.tour p{margin:0;line-height:1.5}.tour .note{display:none;color:#686868;font-size:.88rem;margin-top:.35rem}.tour.folded .note{display:block}
.tour>div{align-self:center;animation:pop .35s ease-out}
.dots{display:flex;gap:5px;margin-top:.7rem}.dots i{width:7px;height:7px;border-radius:9px;background:#D3D3D3}.dots i.on{width:22px;background:#f47230}
@media(max-width:640px){[data-testid="stMetric"]{min-height:0}.speak{gap:1rem;padding-left:.8rem;padding-right:.9rem}.speak img{width:104px;margin-left:-.3rem}.bubble{padding:.85rem 1rem}.bubble h3{font-size:1.12rem}.st-key-tour{right:.75rem;bottom:.75rem;padding:.8rem .9rem}.tour img{width:78px}.tour h3{font-size:1.1rem}.tour p{font-size:.92rem}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>"""


st.set_page_config(page_title="Appliance energy predictor", page_icon="⚡", layout="wide", initial_sidebar_state=350)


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


model, card = load_model()
st.html(STYLE)
st.html('<h1 class="title">Household appliance<span>energy predictor.</span></h1>')
st.markdown(
    f"Predicts how much energy a home's appliances will use in the next 10 minutes, using a "
    f"{card['model']} model in Python. Point at any :material/help: or bar for an explanation."
)

st.button("Take the 1-minute tour", key="tour-start", icon=":material/tour:", type="primary",
          on_click=lambda: go_to(0), help="The guide shows you each part of the app.")

RANGES = {
    "hour": (0, 23), "day": (0, 6), "month": (1, 5), "previous": (10, 800), "twenty_ago": (10, 800),
    "hour_ago": (10, 800), "last_hour_mean": (10, 800), "last_3h_mean": (10, 600), "yesterday": (10, 800),
    "lights": (0, 50), "indoor_temp": (16.0, 27.0), "indoor_temp_change": (-3.0, 3.0), "indoor_rh_change": (-10.0, 15.0),
    "outdoor_temp": (float(card["feature_min"]["T_out"]), float(card["feature_max"]["T_out"])),
    "outdoor_rh": (float(card["feature_min"]["RH_out"]), float(card["feature_max"]["RH_out"])),
}
START = dict(hour=18, day=2, month=3, previous=60, twenty_ago=60, hour_ago=60, last_hour_mean=60, last_3h_mean=70,
             yesterday=60, lights=0, indoor_temp=21.5, indoor_temp_change=0.0, indoor_rh_change=0.0, auto=True,
             outdoor_temp=float(card["feature_median"]["T_out"]), outdoor_rh=float(card["feature_median"]["RH_out"]))
state = st.session_state
for name, value in START.items():
    state.setdefault(name, value)


def use_situation(name):
    state.update({**START, **SITUATIONS[name], "situation": name})


def go_to(step):
    """Open one tour step; None ends the tour."""
    state.tour = step
    state.view = VIEWS[0] if step is None else TOUR[step][4]
    if step is not None and TOUR[step][5]:
        use_situation(TOUR[step][5])


def show_tour(step):
    character, title, words, target, _, _ = TOUR[step]
    dots = "".join(f"<i{' class=on' if number == step else ''}></i>" for number in range(len(TOUR)))
    with st.container(key="tour"):
        st.html(f"<div class='tour' data-target='{target}'><img src='{picture(character)}' alt=''>"
                f"<div role='status'><h3>{title}</h3><p>{words.format(prediction=prediction)}</p>"
                f"<p class='note'>Open the control panel with the » button to see this.</p>"
                f"<div class='dots' role='img' aria-label='Step {step + 1} of {len(TOUR)}'>{dots}</div></div></div>")
        with st.container(horizontal=True, horizontal_alignment="right", gap="small"):
            st.button("End tour", key="tour-end", type="tertiary", on_click=go_to, args=[None])
            st.button("Back", key="tour-back", disabled=step == 0, on_click=go_to, args=[step - 1])
            last_step = step == len(TOUR) - 1
            st.button("Finish" if last_step else "Next", key="tour-next", type="primary",
                      on_click=go_to, args=[None if last_step else step + 1])
        st.html(f"<script>{(ROOT / 'app/assets/tour.js').read_text(encoding='utf-8')}</script>", unsafe_allow_javascript=True)


@st.cache_data
def preview(name):
    """Prediction shown on a situation's card."""
    return float(model.predict(build_row(card, with_averages({**START, **SITUATIONS[name]})))[0])


def control(key, step, fmt=None, note=""):
    low, high = RANGES[key]
    return st.slider(CONTROLS[key][0], low, high, step=step, format=fmt, key=key,
                     help=f"{CONTROLS[key][2]} {note}".strip())


current = next((name for name in SITUATIONS
                if all(abs(state[key] - value) < 0.05 for key, value in {**START, **SITUATIONS[name]}.items())), None)
st.html("<style>" + "".join(
    f".st-key-pick .st-key-{name.replace(' ', '-')} button{{background-image:url({picture(name)})"
    + (";border-color:#1A1A1A;box-shadow:inset 0 0 0 1px #1A1A1A" if name == current else "") + "}"
    for name in SITUATIONS) + "</style>")

with st.sidebar:
    live = st.container(key="live")
    st.header("Pick a moment")
    with st.container(key="pick"):
        for name in SITUATIONS:
            st.button(f"**{name}** {preview(name):.0f} Wh", key=name, on_click=use_situation, args=[name])

    st.header("Or set it yourself")
    with st.container(key="recent"):
        st.subheader("Recent use", help="This matters most. 60 Wh is a normal quiet reading, and big bursts go above 400 Wh.")
        control("previous", 10, "%d Wh")
        control("twenty_ago", 10, "%d Wh")
        control("hour_ago", 10, "%d Wh")
    with st.container(key="when"):
        st.subheader("Time", help="This matters a little.")
        control("hour", 1, "%d:00")
        st.selectbox("Day of week", range(7), format_func=DAYS.__getitem__, key="day", help=CONTROLS["day"][2])
        st.selectbox("Month", list(MONTHS.values()), format_func=lambda number: list(MONTHS)[number - 1], key="month",
                     help="The data runs from January to May 2016. " + CONTROLS["month"][2])

    with st.expander("More settings (small effect)"):
        st.toggle("Work out averages for me", key="auto",
                  help="Calculates the 1-hour and 3-hour averages from the readings above, so they always agree. "
                       "Turn this off to set them yourself.")
        if not state.auto:
            control("last_hour_mean", 10, "%d Wh")
            control("last_3h_mean", 10, "%d Wh")
        control("yesterday", 10, "%d Wh")
        st.select_slider("Lighting energy", options=[0, 10, 20, 30, 40, 50], key="lights", format_func="{} Wh".format,
                         help=CONTROLS["lights"][2])
        control("indoor_temp", 0.1, "%.1f °C")
        control("outdoor_temp", 0.1, "%.1f °C")
        control("indoor_temp_change", 0.1, "%.1f °C", "Compared with the last 24 hours.")
        control("indoor_rh_change", 0.5, "%.1f %%", "Compared with the last 24 hours.")
        control("outdoor_rh", 0.5, "%.1f %%")

choices = {name: state[name] for name in START}
inputs = with_averages(choices)
row = build_row(card, inputs)
prediction = float(model.predict(row)[0])

# Compare with the previous run to explain what the last change did.
last, situation = state.get("last"), state.pop("situation", None)
if last and last["choices"] != choices:
    moved = [name for name in choices if choices[name] != last["choices"][name]]
    state.change = dict(moved=moved, before=last["choices"], was=last["prediction"], now=prediction,
                        situation=situation)
    state.hops = state.get("hops", 0) + 1
    if len(moved) == 1 and moved[0] in CONTROLS:
        state.focus = moved[0]
state.last = dict(choices=choices, prediction=prediction)
focus = state.get("focus", "previous")
if focus in ("last_hour_mean", "last_3h_mean") and choices["auto"]:
    focus = "previous"

change = state.get("change")
gap = round(change["now"]) - round(change["was"]) if change else 0
movement = f"{'Up' if gap > 0 else 'Down'} {abs(gap)} Wh" if gap else "No change"
live.html(f"<div class='live'><div>Next 10 minutes<span>{movement if change else 'Prediction'}</span></div>"
          f"<strong><span style='--from:{round(change['was'] if change else 0)};--to:{prediction:.0f}'>{prediction:.0f}</span>"
          "&nbsp;Wh</strong></div>")
# A new animation name makes the big number hop again after every change.
st.html(f"<style>.st-key-answer [data-testid='stMetricValue']{{transform-origin:0 60%;animation:hop-{state.get('hops', 0) % 2} .45s}}</style>")


def explain_change():
    """The situation's own character speaks first; after a manual change the guide explains it."""
    if current and (not change or change["situation"]):
        speak(current, f"{current}: {prediction:.0f}\u00a0Wh",
              f"<p>{STORIES[current]}</p><p class='hint'>Move a control and I will explain what it does.</p>", live=True)
        return
    result = ("The prediction <b>stayed the same</b>" if gap == 0 else
              f"The prediction went <b>{'up' if gap > 0 else 'down'} by {abs(gap)} Wh</b>")
    result += f" ({change['was']:.0f} → {change['now']:.0f} Wh)."
    if len(change["moved"]) == 1 and change["moved"][0] in CONTROLS:
        key = change["moved"][0]
        title = f"{CONTROLS[key][0]}: {show_value(key, change['before'][key])} → {show_value(key, choices[key])}"
        why = (CONTROLS[key][2] if abs(gap) >= 3 else
               "Right now the most recent reading decides almost everything, so this control hardly matters.")
    elif change["moved"] == ["auto"]:
        title, why = "You changed how the averages are set", "Averages show whether the whole hour was busy."
    else:
        title, why = "You changed several controls", "Their effects are combined in one new prediction."
    mood = "up" if gap >= 3 else "down" if gap <= -3 else "calm"
    speak(f"guide-{mood}", title, f"<p>{result}</p><p>{why}</p>", live=True)


tour_place = st.container()  # always here, so opening the tour does not rebuild the page below
if state.get("tour") is not None:
    with tour_place:
        show_tour(state.tour)

tabs = st.container(key="views").tabs(VIEWS, key="view", on_change="rerun")


def show_predict():
    explain_change()
    left, middle, right = st.columns(3)
    left.container(key="answer").metric("Predicted appliance energy", f"{prediction:.0f} Wh",
                  delta=f"{prediction - choices['previous']:+.0f} Wh vs previous 10 min", delta_color="off", border=True,
                  help="Energy the appliances are expected to use in the next 10 minutes.")
    middle.metric("Average power", f"{prediction * 6:.0f} W", border=True,
                  help="Power is the rate of using energy. There are six 10-minute intervals in an hour, so W = Wh × 6.")
    right.metric("Model test RMSE", f"{card['test_scores']['RMSE']:.1f} Wh", border=True,
                 help=METRIC_HELP["RMSE"] + " Measured on the final 20% of the timeline, which the model never saw.")

    table = what_if_table(model, card, choices, focus)
    lowest, highest = table["prediction"].min(), table["prediction"].max()
    diagram(
        "What happens when you change it",
        f"**{CONTROLS[focus][0]}** can move the prediction between **{lowest:.0f}** and **{highest:.0f} Wh** "
        "while everything else stays as you set it.",
        lambda: st.altair_chart(what_if_chart(table, focus, choices[focus], prediction), width="stretch"),
        f"{CONTROLS[focus][2]} The model is asked again for every possible value of this one control. "
        "Move a different control on the left and this chart switches to it.",
        "- The **orange dot** is where the control is now.\n- A steep line means the control matters a lot there.\n"
        "- A flat line means changing it makes almost no difference.",
        "Repeats the prediction for each value of one control while the others stay fixed.",
        "app/app.py", "what_if_table",
    )

    explainer = load_explainer(model)
    if explainer is not None:
        contribution = pd.Series(explainer.shap_values(row)[0], index=card["features"])
        strongest = contribution.abs().idxmax()
        effect = "raised" if contribution[strongest] >= 0 else "lowered"
        diagram(
            "What pushed this prediction up or down",
            f"The strongest push came from `{strongest}` ({FEATURE_HELP[strongest].lower()}). It **{effect}** the prediction.",
            lambda: st.altair_chart(prediction_chart(contribution), width="stretch"),
            "The model starts from its average prediction. Each feature then pushes the answer up or down, "
            "and all the pushes together give the final number. **SHAP** is the method that measures each push. "
            "Move a slider on the left and the bars change.",
            "- **Blue** raised the prediction and **orange** lowered it.\n- A longer bar mattered more.\n"
            "- The scale is log Wh because the model learns the log of the energy.",
            "Keeps the 10 biggest SHAP values, labels each one as raising or lowering, and draws the bars.",
            "app/app.py", "prediction_chart",
        )
    with st.expander("Feature values sent to the model", icon=":material/table_rows:"):
        st.dataframe(pd.DataFrame({"feature": row.columns, "value": row.iloc[0].to_numpy(),
                                   "meaning": [FEATURE_HELP[f] for f in row.columns]}),
                     hide_index=True, column_config={"value": st.column_config.NumberColumn(format="%.2f")})
    with st.expander("Python code that builds these features", icon=":material/code:"):
        st.code(python_source("src/features.py", "build_features"), language="python")


def show_compare():
    speak("models", "Which model wins?", "<p>Five models learned from the same data. I picked the one with the smallest "
          "error in cross-validation, then gave all of them a final test on weeks they had never seen.</p>")
    scores = pd.read_csv(REPORTS / "test_scores.csv").rename(columns={"cv_rmse": "CV RMSE"})

    def draw_models():
        metric = st.segmented_control("Score to compare", ["RMSE", "MAE", "R2", "MAPE"], default="RMSE", required=True)
        st.markdown(f"**{metric}:** {METRIC_HELP[metric]}")
        st.altair_chart(model_chart(scores, metric, card["model"]), width="stretch")
        st.dataframe(scores[["model", "RMSE", "MAE", "R2", "MAPE", "CV RMSE", "setting"]].style.format(
            {"RMSE": "{:.2f}", "MAE": "{:.2f}", "R2": "{:.3f}", "MAPE": "{:.1%}", "CV RMSE": "{:.2f}"}, na_rep="–"),
            hide_index=True, width="stretch",
            column_config={name: st.column_config.Column(help=text) for name, text in METRIC_HELP.items()})

    diagram(
        "Which model predicts best?",
        "**Random Forest** was chosen. Its RMSE is 13% lower than the simple guess, and XGBoost is almost tied with it.",
        draw_models,
        "Five models learned from the same training data. Each then predicted the final 20% of the timeline, "
        "which none of them had seen. The **simple guess** just repeats the last reading, so a useful model must beat it. "
        "The two linear models do not beat it on RMSE, because they cannot combine clues such as "
        "\"high use\" and \"at 18:00\".",
        "- The best model is at the top.\n- For RMSE, MAE and MAPE a shorter bar is better.\n- For R2 a longer bar is better.",
        "Sorts the models by the chosen score, marks the chosen model and the simple guess, and writes the value beside each bar.",
        "app/app.py", "model_chart",
    )
    with st.expander("Python code that defines the five models", icon=":material/code:"):
        st.code(python_source("src/models.py", "model_candidates"), language="python")
    diagram(
        "Actual against predicted",
        "The model follows normal use closely, but it underestimates the tallest spikes.",
        "08_actual_vs_predicted",
        "Each prediction is placed beside what really happened. Appliances switch on without warning, so the model "
        "usually notices a spike one interval (10 minutes) late and predicts a lower peak.",
        "- **Left:** each dot is one 10-minute interval. A dot on the dashed line is a perfect prediction, "
        "and a dot below it was predicted too low.\n- **Right:** grey is real use and blue is the prediction, for one week.",
        "Draws a scatter plot of all test intervals, then a line chart of the first test week.",
        "src/charts.py", "plot_actual_vs_predicted",
    )
    diagram(
        "Where the model makes mistakes",
        "Most errors are close to zero. The big errors come from sudden bursts of use.",
        "09_residuals",
        "A **residual** is the real value minus the prediction. For quiet intervals (60 Wh or less) the average error is "
        "about 8 Wh. Above 400 Wh it is about 250 Wh, because large bursts are rare and hard to see coming.",
        "- **Left:** a dot above the line was predicted too low, and a dot below it too high.\n"
        "- **Right:** the tall bars around zero show that most predictions are close.",
        "Subtracts the prediction from the real value, then draws a scatter plot and a histogram of the errors.",
        "src/charts.py", "plot_residuals",
    )


def show_drivers():
    speak("drivers", "What does the model look at?", "<p>I look for the clues behind each prediction. "
          "The biggest clue is simple: how much energy was used 10 minutes ago.</p>")
    shap_table = pd.read_csv(REPORTS / "shap_importance.csv").head(10)
    diagram(
        "Which features matter most overall?",
        "Energy used in the **previous 10 minutes** gives 55% of the total effect. Weather hardly matters.",
        lambda: st.altair_chart(driver_chart(shap_table), width="stretch"),
        "SHAP was calculated for 1,000 test predictions, and the size of each feature's push was averaged. Appliances run "
        "in bursts, so what happened a moment ago is the best clue to what happens next.",
        "- A longer bar means the feature changed predictions more.\n- Point at a bar to see what its name means.",
        "Reads the saved SHAP ranking and draws one bar per feature.",
        "app/app.py", "driver_chart",
    )
    with st.expander("Python code that calculates the SHAP values", icon=":material/code:"):
        st.code(python_source("src/explain.py", "shap_explanation"), language="python")
    diagram(
        "Effect of high and low values",
        "High recent use pushes the prediction up strongly. Low recent use pulls it down a little.",
        "11_shap_summary",
        "This shows the same 1,000 predictions without averaging them, so you can see the direction of each effect. "
        "In the `lag_10min` row, the red dots (high recent use) sit far to the right.",
        "- Each dot is one prediction.\n- A dot on the right raised the prediction, and one on the left lowered it.\n"
        "- Red means the feature's value was high and blue means it was low.",
        "Uses the `shap` library's summary plot for the top 15 features.",
        "src/explain.py", "plot_shap",
    )
    diagram(
        "The forest's own ranking",
        "A second method agrees on the top four features, which makes the result easier to trust.",
        "10_feature_importance",
        "A Random Forest splits the data again and again. A feature scores higher when its splits reduce the error more. "
        "This is calculated from training, while SHAP is calculated from test predictions.",
        "- A longer bar means the forest relied on the feature more.\n- All 38 shares add up to 1, and the top 15 are shown.",
        "Takes the 15 highest importances from the trained forest and draws them as bars.",
        "src/charts.py", "plot_feature_importance",
    )


def show_data():
    speak("data", "What is in the data?", "<p>Before building any model, I studied 19,735 readings from one home in Belgium, "
          "taken every 10 minutes for four and a half months.</p>")
    diagram(
        "How much energy is normal?",
        "Half of all readings are 60 Wh or less, but a few reach over 1,000 Wh.",
        "01_target_distribution",
        "Most of the time only small loads such as a fridge are running. A few large bursts stretch the chart to the right, "
        "which is called **skew**. Taking the log pulls these bursts in, so they do not dominate the training.",
        "- **Left:** the original values, with a long tail to the right.\n"
        "- **Right:** after the log, the shape is more balanced (skew falls from 3.39 to 1.19).",
        "Draws one histogram of the energy values and one of `log(1 + Wh)`.",
        "src/charts.py", "plot_target_distribution",
    )
    diagram(
        "When is energy used?",
        "Use peaks around **18:00** every day. Weekend mornings are busier than weekday mornings.",
        "02_daily_weekly_pattern",
        "The home follows a routine: quiet at night, busier in the morning, and a peak in the early evening. "
        "Because time carries a pattern, the hour and the day are given to the model as features.",
        "- **Left:** average use for each hour, blue for weekdays and orange for weekends.\n"
        "- **Right:** average use for each day of the week.",
        "Groups the readings by hour and by day, then plots the average of each group.",
        "src/charts.py", "plot_time_patterns",
    )
    diagram(
        "Are the spikes errors?",
        "About **10.8%** of readings are unusually high. They are real events, so they are kept.",
        "05_outliers",
        "An **outlier** is a value far from the rest. Here the limit is 175 Wh, found with the IQR rule: the upper quartile "
        "plus 1.5 times the middle range. Removing them would hide the bursts the model needs to learn.",
        "- **Left:** each box holds the middle half of the readings for that hour, and the dots above are spikes.\n"
        "- **Right:** the average for each day of the study.",
        "Calculates the IQR limit, then draws a box plot by hour and a line of daily averages.",
        "src/charts.py", "plot_outliers",
    )
    diagram(
        "Which readings move with energy use?",
        "No single sensor explains energy use. The strongest link is only about 0.3.",
        "03_target_correlation",
        "**Correlation** measures whether two things rise and fall together. Living-room temperature (`T2`) and lights have "
        "the strongest positive links. `rv1` and `rv2` are random numbers in the dataset. Their bars are near zero, "
        "so they were removed.",
        "- Blue bars: the reading tends to rise when energy use rises.\n- Orange bars: it tends to fall.\n"
        "- Near 0: almost no link.",
        "Calculates the Spearman correlation of every reading with energy use. The same function also draws the next diagram.",
        "src/charts.py", "plot_correlations",
    )
    diagram(
        "Which sensors repeat each other?",
        "Room temperatures rise and fall together, so many sensors carry the same information.",
        "04_correlation_heatmap",
        "Every reading is compared with every other one. `T6` and `T_out` match almost exactly because `T6` is also outside "
        "the house. The model therefore uses each room's change against its last 24 hours instead of the raw temperature.",
        "- Red squares: the two readings move together.\n- Blue squares: they move in opposite directions.\n"
        "- The diagonal is always 1, because each reading is compared with itself.",
        "Builds a Pearson correlation table and colours it with `seaborn.heatmap` (second half of the function).",
        "src/charts.py", "plot_correlations",
    )
    diagram(
        "Training and testing",
        "The model learns from the first **80%** of the timeline and is tested on the last **20%**.",
        "06_time_split",
        "The data is split by date and never shuffled. Shuffling would let the model learn from the future, "
        "which is called **data leakage**, and its scores would look better than they really are.",
        "- Blue is the training period: 15,672 readings.\n- Orange is the test period: 3,919 readings.\n"
        "- The dashed line marks where testing starts.",
        "Averages the energy per day and draws the two periods in different colours.",
        "src/charts.py", "plot_time_split",
    )
    with st.expander("Python code that splits the data", icon=":material/code:"):
        st.code(python_source("src/features.py", "time_split"), language="python")


def show_dataset():
    speak("data", "Meet the dataset", "<p>Sensors in one low-energy house in Stambruges, Belgium, saved a reading every 10 minutes. "
          "Each row below is one of those readings.</p>")
    with st.container(key="facts"):
        for place, (name, value, text) in zip(st.columns(4), [
            ("Readings", "19,735", "Rows in the dataset. There are no missing values, repeated times or gaps."),
            ("One every", "10 min", "That gives 144 readings per day."),
            ("Days", "137", "From 11 January 2016 at 17:00 to 27 May 2016 at 18:00."),
            ("Columns", "29", "The time, the target, lights, 18 room readings, 6 weather readings and 2 random numbers."),
        ]):
            place.metric(name, value, border=True, help=text)
    with st.container(key="diagram-rows"):
        st.header("What does the data look like?")
        st.markdown("These are the first 2 hours. **Appliances** is the target: the number the model learns to predict.")
        st.dataframe(pd.read_csv(ROOT / "data/sample_rows.csv"), hide_index=True, height=300,
                     column_config={"Appliances": st.column_config.NumberColumn("Appliances (target)")})
        with st.expander("Python code that loads and checks the data", icon=":material/code:"):
            st.code(python_source("src/data.py", "load_data"), language="python")
    with st.container(key="diagram-columns"):
        st.header("What does each column mean?")
        st.markdown("Lowest, typical (median) and highest values come from all 19,735 readings.")
        columns = pd.read_csv(ROOT / "data/columns.csv", keep_default_na=False, na_values={name: "" for name in ["lowest", "typical", "highest"]})
        group = st.pills("Show", list(columns["group"].unique()), key="column-group", help="Pick a group, or leave it empty to see all columns.")
        st.dataframe(columns[columns["group"] == group] if group else columns, hide_index=True, width="stretch")
    with st.container(key="diagram-source"):
        st.header("Source and licence")
        st.markdown(
            "- **Dataset:** L. M. Candanedo, [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction), "
            "UCI Machine Learning Repository, 2017.\n"
            "- **Paper:** L. M. Candanedo, V. Feldheim and D. Deramaix, *Energy and Buildings* 140 (2017), pages 81–97.\n"
            "- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It may be shared and adapted if the authors are credited.\n"
            "- **How it was measured:** wireless (ZigBee) room sensors, energy meters, and the weather station at Chièvres airport.")


def show_questions():
    speak("guide-calm", "Ask me anything", "<p>These are questions people often ask about a project like this. "
          "Each answer is short, and some tell you which chart to show.</p>")
    with st.container(key="ask"):
        search = st.text_input("Find a question", placeholder="Type a word, such as overfitting, SHAP or outliers", key="search").strip().lower()
    found = 0
    with st.container(key="questions"):
        for group, questions in read_questions().items():
            matches = {question: answer for question, answer in questions.items() if search in f"{question} {answer}".lower()}
            found += len(matches)
            if matches:
                st.subheader(group)
            for question, answer in matches.items():
                with st.expander(question):
                    st.markdown(answer)
        if not found:
            st.info(f"No question mentions “{search}”. Try a shorter word.")


def show_about():
    speak("guide-calm", "The whole project on one page", "<p>How I was built, what I cannot do, and who made me.</p>")
    with st.container(key="diagram-built"):
        st.header("How the model was built")
        st.markdown("Six steps, from raw readings to this app.")
        st.html("""<ol class="steps">
            <li><b>Explore</b><strong>6 <small>charts</small></strong>To see when energy is used and which readings move with it.</li>
            <li><b>Clean</b><strong>19,591 <small>rows kept</small></strong>Checked for gaps. Two random columns and the first day were removed.</li>
            <li><b>Create clues</b><strong>38 <small>features</small></strong>Recent use, time, rooms and weather, turned into numbers the model can use.</li>
            <li><b>Train</b><strong>5 <small>models</small></strong>All learned from the older 80% of the readings. Random Forest had the lowest error.</li>
            <li><b>Test</b><strong>13% <small>better</small></strong>Smaller error (RMSE) than repeating the last reading, on 3,919 newer readings it had never seen.</li>
            <li><b>Use</b><strong>1 <small>app</small></strong>The winning model makes every prediction you see here, and SHAP explains it.</li></ol>""")
        with st.expander("Python code that runs all the steps", icon=":material/code:"):
            st.code(python_source("main.py", "main"), language="python")
    with st.container(key="diagram-limits"):
        st.header("What it cannot do")
        st.markdown("Every model has limits. These are the honest ones.")
        st.html("""<ul class="steps limits">
            <li><b>Know other homes</b>It learned from one house, from January to May only.</li>
            <li><b>Catch big bursts</b>Above 400 Wh it guesses too low, by about 250 Wh on average, because such bursts are rare.</li>
            <li><b>Look far ahead</b>It predicts the next 10 minutes, not tomorrow.</li>
            <li><b>Be exact</b>It gives an estimate. In the test, 78% of predictions were within 20 Wh of the real value.</li></ul>""")
    with st.container(key="diagram-about"):
        st.header("About")
        st.html("""<div class="about"><dl>
            <dt>Built by</dt><dd>Abhishek</dd>
            <dt>University</dt><dd>Lovely Professional University</dd>
            <dt>Programme</dt><dd>B.Tech Data Science</dd>
            <dt>Course</dt><dd>INT234 Predictive Analytics</dd>
            <dt>Data</dt><dd>Appliances Energy Prediction, UCI Machine Learning Repository</dd>
            <dt>Made with</dt><dd>Python, scikit-learn, XGBoost, SHAP and Streamlit</dd></dl></div>""")


# Only the open tab is built, which keeps the sliders quick.
for tab, show in zip(tabs, [show_predict, show_compare, show_drivers, show_data, show_dataset, show_questions, show_about]):
    if tab.open:
        with tab:
            show()
