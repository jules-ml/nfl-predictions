"""Line Desk. Loads precomputed outputs only. No training at startup."""

from pathlib import Path

import streamlit as st

from app_pages.ui import data, inject_css, masthead, sidebar

st.set_page_config(
    page_title="Line Desk · NFL",
    page_icon=":material/scoreboard:",
    layout="wide",
    initial_sidebar_state="auto",
)

inject_css()
bundle = data()
sidebar(bundle)
masthead(bundle)

root = Path(__file__).parent
navigation = st.navigation(
    [
        st.Page(root / "app_pages/overview.py", title="Overview", default=True, icon=":material/dashboard:"),
        st.Page(root / "app_pages/board.py", title="This Week", url_path="board", icon=":material/scoreboard:"),
        st.Page(root / "app_pages/projections.py", title="Projections", url_path="projections", icon=":material/leaderboard:"),
        st.Page(root / "app_pages/playoffs.py", title="Playoffs", url_path="playoffs", icon=":material/trophy:"),
        st.Page(root / "app_pages/backtest.py", title="Backtest", url_path="backtest", icon=":material/monitoring:"),
        st.Page(root / "app_pages/team.py", title="Team Explorer", url_path="team", icon=":material/groups:"),
        st.Page(root / "app_pages/methodology.py", title="Methodology", url_path="methodology", icon=":material/menu_book:"),
    ],
    position="sidebar",
)
navigation.run()
