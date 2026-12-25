"""The landing page. Every number comes from the saved model or from the dataset."""

import calendar
import json

import numpy as np
import pandas as pd
import streamlit as st

from shared import FEATURE_HELP, ROOMS, ROOT, SITUATIONS, VIEWS, asset, load_model, moment_row, picture, preview, python_source
from src.explain import inner_model

SLUG = {name: name.lower().replace(" ", "-") for name in SITUATIONS}
SAID = {  # Wattson, about each moment
    "Normal evening": "Tea, a lamp and the fridge. Nothing has jumped, so I expect more of the same.",
    "Quiet night": "Everyone is asleep. Only the fridge keeps humming.",
    "Cooking dinner": "The cooker is on! Bursts fade, so I expect less than the last 400 Wh.",
    "Burst just ended": "The wash is done. Use fell from 400 to 80 Wh, and I expect it to stay low.",
}
HOW = [
    ("Explore", "6 charts", "To see when energy is used and which readings move with it."),
    ("Clean", "19,591 rows kept", "Checked for gaps. Two random columns and the first day were removed."),
    ("Create clues", "38 features", "Recent use, time, rooms and weather, turned into numbers."),
    ("Train", "5 models", "All learned from the older 80% of the readings. Random Forest had the lowest error."),
    ("Test", "13% better", "Smaller error (RMSE) than repeating the last reading, on 3,919 newer readings."),
]
INSIDE = [  # one per tab, in the same order as VIEWS
    ("guide-calm", "Set the moment, get the answer, and see what pushed it up or down."),
    ("models", "Five models take the same test."),
    ("drivers", "Which clues matter most."),
    ("data", "The Python charts: habits, spikes and links."),
    ("sensor", "Real rows, and every column explained."),
    ("chat", "Short answers to likely questions."),
    ("logo", "How it was built, and what it cannot do."),
]


RECENT = {
    "lag_10min": "Was the last reading above {} Wh?", "lag_20min": "Was the reading 20 minutes ago above {} Wh?",
    "lag_1h": "Was the reading one hour ago above {} Wh?", "lag_3h": "Was the reading 3 hours ago above {} Wh?",
    "lag_24h": "Was the reading at this time yesterday above {} Wh?", "roll_mean_1h": "Was the last hour's average above {} Wh?",
    "roll_mean_3h": "Was the last 3 hours' average above {} Wh?", "roll_std_1h": "Did the last hour jump around by more than {} Wh?",
}


def question(feature, limit):
    """One split of a tree in plain words; "Yes" always means the value is above the limit."""
    clock = lambda hours: f"{int(round(hours * 6) // 6 % 24)}:{int(round(hours * 6) % 6)}0"  # to the nearest 10 minutes
    if feature in RECENT:
        return RECENT[feature].format(f"{limit:.0f}")
    if feature == "hour":
        return f"Is it {int(limit) + 1}:00 or later?"
    if feature == "hour_sin":  # the sine is highest at 6:00, the cosine at midnight
        start = np.arcsin(limit) * 12 / np.pi
        return f"Is it between {clock(start)} and {clock(12 - start)}?"
    if feature == "hour_cos":
        width = np.arccos(limit) * 12 / np.pi
        return f"Is it between {clock(24 - width)} and {clock(width)}?"
    if feature == "month":
        return f"Is it {calendar.month_name[int(limit) + 1]} or later?"
    if feature.endswith("_vs_24h"):
        kind, room, unit = ("Humidity", feature[3], "%") if feature.startswith("RH") else ("Temperature", feature[1], "°C")
        return f"{kind} in the {ROOMS[room]}, against its last 24 hours: above {limit:+.1f} {unit}?"
    return f"{FEATURE_HELP[feature]}: above {limit:.1f}?"


@st.cache_data
def tree_votes():
    """For every moment and tree: its guess in Wh, its first four questions with the answers, and how many more it asks."""
    model, card = load_model()
    _, forest = inner_model(model)
    votes = {}
    for name in SITUATIONS:
        row = moment_row(card, name)
        values = row.to_numpy(dtype=np.float32)
        votes[name] = []
        for estimator in forest.estimators_:
            tree, node, asked = estimator.tree_, 0, []
            while tree.children_left[node] != -1:
                feature, limit = tree.feature[node], tree.threshold[node]
                yes = bool(values[0, feature] > limit)
                asked.append([question(row.columns[feature], limit), yes])
                node = tree.children_right[node] if yes else tree.children_left[node]
            votes[name].append([float(np.expm1(tree.value[node].item())), asked[:4], len(asked) - 4])
    return votes


def day():
    hours = pd.read_csv(ROOT / "data/hourly.csv")
    top = hours[["weekday", "weekend"]].to_numpy().max()
    bars = "".join(
        f'<button type="button" data-hour="{row.hour}" data-weekday="{row.weekday:.0f}" data-weekend="{row.weekend:.0f}" '
        f'style="--weekday:{100 * row.weekday / top:.1f}%;--weekend:{100 * row.weekend / top:.1f}%" '
        f'aria-label="{row.hour}:00, {row.weekday:.0f} Wh on weekdays, {row.weekend:.0f} Wh at weekends"><i></i></button>'
        for row in hours.itertuples())
    st.html(f"""<section class="wrap" id="day">
      <h2>A day in this home</h2>
      <p class="intro">Every column is one hour. Point at it, or tap it, to see how much energy the appliances used in an average 10 minutes.</p>
      <div class="sky" data-kind="weekday">
        <div class="sun" aria-hidden="true"></div>
        <div class="now" role="status"><strong>195 Wh</strong><span>Weekdays at 18:00. The busiest hour of the day.</span></div>
        <div class="kind"><button type="button" data-kind="weekday" aria-pressed="true">Weekdays</button><button type="button" data-kind="weekend" aria-pressed="false">Weekends</button></div>
        <div class="hours">{bars}</div>
        <div class="clock" aria-hidden="true"><span>0:00</span><span>6:00</span><span>12:00</span><span>18:00</span><span>23:00</span></div>
      </div></section>""")


def forest():
    _, card = load_model()
    results = facts = ""
    for name, votes in tree_votes().items():
        answer = preview(name)
        near = sum(abs(vote - answer) <= 20 for vote, _, _ in votes)
        share = near / len(votes)
        mood = "The trees agree, so this moment is easy." if share > 0.8 else \
            "Most trees agree." if share > 0.5 else "The trees disagree, so this moment is hard to predict."
        results += (f'<div class="for-{SLUG[name]}"><strong data-answer="{answer:.1f}">{answer:.0f} Wh</strong>'
                    f"<p>{near} of {len(votes)} trees are within 20 Wh of this. {mood}</p></div>")
        now = moment_row(card, name).iloc[0]
        facts += (f'<p class="for-{SLUG[name]}">It is {now.hour:.0f}:00. The last reading was <b>{now.lag_10min:.0f} Wh</b>, '
                  f"and the last hour's average was <b>{now.roll_mean_1h:.0f} Wh</b>.</p>")
    ticks = "".join(f'<span style="left:{100 * value / 600:.2f}%">{value}</span>' for value in range(0, 601, 100))
    st.html(f"""<section class="woods" id="forest"><div class="wrap">
      <h2>How does it decide?</h2>
      <p class="intro">The model is a Random Forest, a group of {len(tree_votes()["Quiet night"])} decision trees. Pick a moment and follow it from the first question to the answer.</p>
      {moments()}
      <div class="decide">
        <article class="one"><h3>1. One tree asks yes or no questions</h3>
          <div class="facts">{facts}</div>
          <ol class="asks"></ol>
          <div class="guess"><img src="{picture("tree")}" alt=""><p role="status"></p></div>
          <button type="button" class="another">Ask another tree</button></article>
        <article class="everyone"><h3>2. All the trees make a guess</h3>
          <p>Each bar counts the trees that guessed that amount. The orange bar holds the tree from step 1.</p>
          <div class="bars-area"><div class="counts"></div><div class="mark"><b>Average</b></div><div class="ticks" aria-hidden="true">{ticks}</div></div>
          <p class="unit">Guess, in Wh</p></article>
        <article class="result"><h3>3. The average is the answer</h3>{results}</article>
      </div>
      <p class="small">The average is taken on a log scale, so a few very high guesses cannot pull it up too far.</p>
    </div></section>""")


def moments():
    return '<div class="moments" role="group" aria-label="Pick a moment">' + "".join(
        f'<button type="button" class="{SLUG[name]}" data-moment="{SLUG[name]}">{name}</button>' for name in SITUATIONS) + "</div>"


@st.fragment
def game():
    rounds = pd.read_csv(ROOT / "data/rounds.csv", parse_dates=["time"])
    state = st.session_state
    guesses = state.setdefault("guesses", [])
    number = min(state.get("round", 0), len(rounds) - 1)
    now = rounds.iloc[number]
    past = now[[f"minus_{m}" for m in (60, 50, 40, 30, 20, 10)]].astype(int).tolist()
    shown = len(guesses) > number
    done = shown and number == len(rounds) - 1
    scale = max(*past, now.actual, now.model, *(guesses[number:] or [0]), 200)
    bar = lambda value, label, kind="": (f'<li class="{kind}"><b>{value}</b><i style="--h:{max(100 * value / scale, 3):.0f}%"></i>'
                                         f'<span>{label}</span></li>')
    bars = "".join(bar(value, f"−{60 - 10 * n} min") for n, value in enumerate(past))
    if shown:
        bars += bar(now.actual, "Real", "real") + bar(now.model, "Model", "model") + bar(guesses[number], "You", "you")
    else:
        bars += '<li class="unknown"><b>?</b><i style="--h:60%"></i><span>Next</span></li>'

    played = rounds.head(len(guesses))
    you, machine = [int((played.actual - other).abs().sum()) for other in (np.array(guesses, dtype=float), played.model)]
    if not shown:
        mood, line = "calm", "What comes next? Look at the last hour, then set your guess."
    else:
        mine, its = abs(now.actual - guesses[number]), abs(now.actual - now.model)
        mood = "up" if mine < its else "down" if its < mine else "calm"
        line = (f"You were {mine:.0f} Wh away and the model was {its:.0f} Wh away. "
                + ("You win this one!" if mine < its else "The model wins this one." if its < mine else "It is a tie."))
        if now.actual > 2 * now.model:
            line += " Something was switched on, and nothing in the last hour could show it coming."
    with st.container(key="game"):
        st.html(f"""<div id="game"><h2>Can you beat the model?</h2>
          <p class="intro">These are real moments from the test weeks, which the model never saw while learning. Guess the next 10 minutes and compare.</p></div>""")
        with st.container(key="board"):
            st.html(f"""<div class="score"><p>Moment {number + 1} of {len(rounds)}<span>{now.time:%A, %d %B %Y, %H:%M}</span></p>
              <p>Total Wh missed<span>You <b>{you}</b> · Model <b>{machine}</b></span></p></div>
              <div class="play"><ol class="bars">{bars}</ol>
              <div class="says"><img src="{picture(f"guide-{mood}")}" alt=""><p role="status">{line}</p></div></div>""")
            if done:
                st.html(f'<p class="end">{"You beat the model" if you < machine else "The model wins" if machine < you else "It is a tie"}: '
                        f"you missed {you} Wh in total and the model {machine} Wh. On all 3,919 test readings the model misses by 22.8 Wh on average.</p>")
            with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
                if done:
                    if st.button("Play again", key="again", type="primary"):
                        state.update(round=0, guesses=[])
                        st.rerun(scope="fragment")
                elif shown:
                    if st.button("Next moment", key="next", type="primary"):
                        state.round = number + 1
                        st.rerun(scope="fragment")
                else:
                    guess = st.slider("Your guess (Wh)", 0, 600, 100, step=10, key=f"guess-{number}")
                    if st.button("Lock it in", key="lock", type="primary"):
                        state.guesses = [*guesses, guess]
                        st.rerun(scope="fragment")
            st.html('<p class="small">The six moments were drawn at random: two after a quiet hour, two after a usual hour and two after a busy one.</p>')


def landing(predictor):
    st.html(f"<style>{asset('landing.css')}</style>")
    st.html(f"""<div class="hero" id="top">
      <nav><a class="logo" href="#top"><img src="{picture("logo")}" alt="">Next 10 Minutes</a>
        <a href="#day">A day</a><a href="#forest">How it decides</a><a href="#game">Play</a><a href="#how">How it was built</a><a href="#inside">What’s inside</a>
        <a class="btn small" href="predictor" data-press="open-0">Open the predictor</a></nav>
      <div class="pitch"><h1>What will your home use next?</h1>
        <p class="lead">I trained a model on 19,735 real readings from one home. It predicts the energy the appliances will use in the next 10 minutes.</p>
        <p class="actions"><a class="btn" href="predictor" data-press="open-0">Try it yourself</a><a class="btn white" href="predictor" data-press="open-tour">Take the tour</a></p></div>
      <div class="scene"><span data-drawing="house"></span>
        <div class="bubble" role="status">{"".join(f'<p class="for-{SLUG[name]}"><strong>{preview(name):.0f} Wh</strong><small>in the next 10 minutes</small>{SAID[name]}</p>' for name in SITUATIONS)}</div></div>
      <div class="ground"><p>Pick a moment</p>{moments()}</div>
    </div>""")
    day()
    forest()
    steps = "".join(f"<li><h3>{name}</h3><b>{number}</b><p>{text}</p></li>" for name, number, text in HOW)
    st.html(f"""<section class="wrap" id="how"><h2>From raw readings to a working model</h2>
      <p class="intro">Five steps, in this order. The home’s sensors saved a reading every 10 minutes for four and a half months.</p>
      <ol class="cable">{steps}</ol></section>""")
    with st.container(key="how-code"), st.expander("Python code that runs all the steps", icon=":material/code:"):
        st.code(python_source("main.py", "main"), language="python")
    game()
    tiles = "".join(
        f'<a class="tile-{n}" href="predictor" data-press="open-{n}"><h3>{view}</h3><p>{text}</p>'
        + (f'<img src="{picture(art)}" alt="">' if art else "") + "</a>" for n, (view, (art, text)) in enumerate(zip(VIEWS, INSIDE)))
    st.html(f"""<section class="wrap" id="inside"><h2>What’s inside</h2><div class="tiles">{tiles}</div></section>
      <footer><div class="wrap"><h2>Your turn. What happens at your place?</h2><a class="btn" href="predictor" data-press="open-0">Open the predictor</a></div>
        <img class="street" src="{picture("street")}" alt="">
        <div class="credits"><p>The house is a drawing. The data has one total for all appliances, not one for each.</p>
          <p>Data: L. M. Candanedo, <a href="https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction">Appliances Energy Prediction</a>, UCI, CC BY 4.0.</p>
          <p>Built by Abhishek. <a href="https://github.com/itsawesomeabhishek/household-energy-prediction">See the code on GitHub</a>.</p></div></footer>""")

    with st.container(key="doors"):  # hidden buttons; the drawn links above press them
        for n, view in enumerate(VIEWS):
            if st.button(view, key=f"open-{n}"):
                st.session_state.view = view
                st.switch_page(predictor)
        if st.button("Tour", key="open-tour"):
            st.session_state.start_tour = True
            st.switch_page(predictor)
    drawing = json.dumps(asset("house.svg")).replace("<", "\\u003c")  # st.html drops a script that contains tags
    trees = json.dumps({SLUG[name]: votes for name, votes in tree_votes().items()})
    st.html(f"<script>window.house = {drawing}; window.trees = {trees};\n{asset('landing.js')}</script>", unsafe_allow_javascript=True)
