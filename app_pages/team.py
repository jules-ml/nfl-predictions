"""Team drill-down, reached directly from the NFL team logos."""
import pandas as pd
import streamlit as st
from app_pages.ui import data, mark_uris, section, kpi_grid, render_tickets, pct

bundle = data()
teams = bundle["teams"].set_index("team_abbr")
clubs = sorted(teams.index.unique())
requested = st.query_params.get("club", "")
club = st.selectbox("Team", clubs, index=clubs.index(requested) if requested in clubs else 0,
                    format_func=lambda t: teams.loc[t, "team_name"])
row = bundle["standings"].set_index("team").loc[club]
section("TEAM PROFILE", teams.loc[club, "team_name"])
logo = mark_uris()["logo"].get(club, "")
if logo:
    st.html(f'<img src="{logo}" width="100" alt="{club}">')
kpi_grid([
    {"label": "Record", "value": f"{int(row.wins)}–{int(row.losses)}–{int(row.ties)}", "sub": row.team_division},
    {"label": "Projected wins", "value": f"{row.proj_wins:.1f}", "sub": "Model projection"},
    {"label": "Playoffs", "value": pct(row.p_playoffs), "sub": "Simulation probability"},
    {"label": "Division", "value": pct(row.p_division), "sub": "Simulation probability"},
    {"label": "Super Bowl win", "value": pct(row.p_champion), "sub": "Simulation probability"},
])
section("UPCOMING", "Remaining matchups")
future = bundle["remaining"]
future = future[future.home_team.eq(club) | future.away_team.eq(club)]
render_tickets(future, bundle["standings"], bundle["teams"])
section("HISTORY", "Completed games")
past = bundle["backtest_2026"]
past = past[(past.home_team.eq(club) | past.away_team.eq(club)) & past.margin.notna()].copy()
cols = ["week", "gameday", "away_team", "away_score", "home_team", "home_score", "spread_line", "mu_xgb"]
st.dataframe(past[cols].sort_values("week", ascending=False).rename(columns={"mu_xgb": "Model margin", "spread_line": "Market margin"}), hide_index=True)
