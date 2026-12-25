"""Checks for leakage, lag correctness, the saved model and the Streamlit app.

    python -m pytest -v
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import BEST_MODEL, CV_SPLITS, MODEL_CARD, NOISE, TARGET, TIME  # noqa: E402
from src.data import load_data  # noqa: E402
from src.features import BASELINE, FEATURES, LAGS, build_features, time_split  # noqa: E402
from src.models import scores  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def frame(data):
    return build_features(data)


@pytest.fixture(scope="module")
def split(frame):
    return time_split(frame)


def test_training_period_precedes_test_period(split):
    training, test = split
    assert training[TIME].max() < test[TIME].min()
    assert training[TIME].is_monotonic_increasing and test[TIME].is_monotonic_increasing


def test_cross_validation_folds_are_forward_in_time(split):
    training, _ = split
    for train_rows, validation_rows in TimeSeriesSplit(n_splits=CV_SPLITS).split(training):
        assert train_rows.max() < validation_rows.min()


def test_no_missing_values_after_lags(frame):
    assert not frame[FEATURES + [TARGET]].isna().any().any()
    assert len(frame) == 19_735 - LAGS["lag_24h"]  # only the first day is dropped


def test_lags_only_look_back(data, frame):
    source = data.set_index(TIME)[TARGET]
    for name, steps in LAGS.items():
        expected = source.shift(steps).loc[frame[TIME]].to_numpy()
        assert np.array_equal(frame[name].to_numpy(), expected), name
    # The rolling windows end at the previous reading, never the current one.
    expected = source.shift(1).rolling(6).mean().loc[frame[TIME]].to_numpy()
    assert np.allclose(frame["roll_mean_1h"].to_numpy(), expected)


def test_random_variables_are_dropped(frame):
    assert not set(NOISE) & set(frame.columns)
    assert not set(NOISE) & set(FEATURES)


def test_best_model_beats_previous_value_baseline(split):
    assert BEST_MODEL.exists(), "Run python main.py first"
    _, test = split
    model = joblib.load(BEST_MODEL)
    model_scores = scores(test[TARGET], model.predict(test[FEATURES]))
    baseline_scores = scores(test[TARGET], test[BASELINE])
    assert model_scores["RMSE"] < baseline_scores["RMSE"]
    assert model_scores["MAE"] < baseline_scores["MAE"]
    card = json.loads(MODEL_CARD.read_text(encoding="utf-8"))
    assert card["features"] == FEATURES


def test_streamlit_app_starts():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app" / "predictor.py"), default_timeout=120).run()
    assert not app.exception, app.exception
    assert any("Wh" in metric.value for metric in app.metric)
    app.slider(key="hour").set_value(8).run()  # change the hour and predict again
    assert not app.exception


def test_streamlit_app_explains_changes():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app" / "predictor.py"), default_timeout=120).run()
    before = app.metric[0].value
    app.slider(key="previous").set_value(800).run()
    assert not app.exception, app.exception
    change = app.session_state["change"]
    assert change["moved"] == ["previous"]
    assert f"{change['was']:.0f} Wh" == before and f"{change['now']:.0f} Wh" == app.metric[0].value
    assert change["now"] > change["was"]
    # Each situation card must predict exactly what it shows, and reset every control.
    for name in ["Quiet night", "Cooking dinner", "Burst just ended", "Normal evening"]:
        app.button(key=name).click().run()
        assert not app.exception, app.exception
        assert app.button(key=name).label.endswith(app.metric[0].value)
    assert app.metric[0].value == before


@pytest.mark.parametrize(
    "view", ["Model comparison", "Drivers (SHAP)", "Data patterns", "Dataset", "Q&A", "About"])
def test_streamlit_tab_opens(view):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app" / "predictor.py"), default_timeout=120)
    app.session_state["view"] = view
    app.run()
    assert not app.exception, app.exception
    assert len(app.expander) > 1  # the tab was built, not only the control panel


def test_streamlit_tour_visits_every_step():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app" / "predictor.py"), default_timeout=120).run()
    app.button(key="tour-start").click().run()
    steps = 0
    while app.session_state["tour"] is not None:
        assert not app.exception, app.exception
        assert app.session_state["tour"] == steps
        steps += 1
        app.button(key="tour-next").click().run()
    assert steps >= 5
    assert app.session_state["view"] == "Prediction"
    # Searching the questions narrows the list.
    app.session_state["view"] = "Q&A"
    app.run()
    everything = len(app.expander)
    app.text_input(key="search").set_value("overfitting").run()
    assert not app.exception, app.exception
    assert 0 < len(app.expander) < everything


def test_dataset_tab_matches_the_data(data):
    columns = pd.read_csv(ROOT / "data" / "columns.csv").set_index("column")
    assert list(columns.index) == list(data.columns)
    assert columns.loc[TARGET, "typical"] == data[TARGET].median()
    assert columns.loc[TARGET, "highest"] == data[TARGET].max()
    sample = pd.read_csv(ROOT / "data" / "sample_rows.csv")
    assert sample[TARGET].tolist() == data[TARGET].head(len(sample)).tolist()


def test_landing_page_opens_and_the_game_keeps_score():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not app.exception
    first = pd.read_csv(ROOT / "data" / "rounds.csv").iloc[0]
    app.slider[0].set_value(300).run()
    app.button(key="lock").click().run()
    assert not app.exception
    assert app.session_state.guesses == [300]
    said = " ".join(html.proto.body for html in app.get("html"))
    assert f"You were {abs(first.actual - 300)} Wh away and the model was {abs(first.actual - first.model)} Wh away" in said


@pytest.mark.parametrize("asked,expected", [({"start_tour": True}, 0), ({}, None)])
def test_tour_can_start_from_the_landing_page(asked, expected):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app" / "predictor.py"), default_timeout=120)
    for key, value in asked.items():
        app.session_state[key] = value
    app.run()
    assert not app.exception
    assert (app.session_state.tour if "tour" in app.session_state else None) == expected


def test_landing_page_numbers_match_the_data(data, split):
    hours = pd.read_csv(ROOT / "data" / "hourly.csv")
    weekend = data["date"].dt.dayofweek >= 5
    for column, rows in [("weekday", data[~weekend]), ("weekend", data[weekend])]:
        assert hours[column].tolist() == rows.groupby(rows["date"].dt.hour)[TARGET].mean().round(1).tolist()

    rounds = pd.read_csv(ROOT / "data" / "rounds.csv", parse_dates=["time"])
    readings = data.set_index("date")[TARGET]
    _, test = split
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    for moment in rounds.itertuples():
        row = test[test["date"] == moment.time]
        assert len(row) == 1 and readings[moment.time] == moment.actual
        assert abs(model.predict(row[FEATURES])[0] - moment.model) <= 0.5
        for minutes in range(10, 70, 10):
            assert readings[moment.time - pd.Timedelta(minutes=minutes)] == getattr(moment, f"minus_{minutes}")


def test_the_drawn_trees_add_up_to_the_prediction():
    sys.path.insert(0, str(ROOT / "app"))
    from landing import preview, question, tree_votes

    for name, votes in tree_votes().items():
        assert np.expm1(np.mean([np.log1p(vote) for vote, _, _ in votes])) == pytest.approx(preview(name), abs=0.01)
    last_reading = {question for _, asked, _ in tree_votes()["Cooking dinner"] for question, yes in asked if yes}
    assert "Was the last reading above 85 Wh?" in last_reading  # it was 400 Wh
    assert question("hour", 6.5) == "Is it 7:00 or later?"
    assert question("hour_sin", 0.5) == "Is it between 2:00 and 10:00?"
    assert question("hour_cos", 0.5) == "Is it between 20:00 and 4:00?"
