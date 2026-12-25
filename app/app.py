"""Household appliance energy: a landing page and the predictor.

    streamlit run app/app.py

shared.py has the model and the ready-made moments, landing.py the first page and predictor.py the seven tabs.
"""

import streamlit as st

from landing import landing

st.set_page_config(page_icon="⚡", layout="wide", initial_sidebar_state=350)

predictor = st.Page("predictor.py", title="Appliance energy predictor", url_path="predictor")
home = st.Page(lambda: landing(predictor), title="What will your home use next?", url_path="home", default=True)
page = st.navigation([home, predictor], position="hidden")

if page == predictor:
    with st.container(key="go-home"):  # pressed by the drawn Home link
        st.page_link(home, label="Home")
page.run()
