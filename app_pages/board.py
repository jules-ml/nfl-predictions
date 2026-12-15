import streamlit as st

from app_pages.ui import callout, data, render_tickets, section

bundle = data()
metrics = bundle["metrics"]
week = bundle["this_week"].copy()
teams = sorted(set(week["home_team"]) | set(week["away_team"]))

section("THIS WEEK", f"Week {int(metrics['current_week'])} board")
callout(
    "HOW TO READ THE BADGE",
    "STRONG, PLAY, and LEAN are precommitted cover-probability cuts at 62%, 58%, and 55%. "
    "PASS means the model is within a coin flip of the close. "
    "In the 2026 walk-forward, the higher cuts lost more, not less. "
    "Weeks 16–18 do not have posted spreads yet.",
)

filters = st.columns([2, 2])
with filters[0]:
    picked = st.multiselect("Team", teams, placeholder="All clubs")
with filters[1]:
    tiers = st.multiselect("Badge", ["strong", "play", "lean", "pass", ""], default=["strong", "play", "lean", "pass", ""], format_func=lambda value: value.upper() or "NO LINE")

view = week
if picked:
    view = view[view["home_team"].isin(picked) | view["away_team"].isin(picked)]
view = view[view["tier"].isin(tiers)]
view = view.assign(_gap=view["edge"].abs()).sort_values(["_gap", "gameday"], ascending=[False, True])
render_tickets(view, bundle["standings"], bundle["teams"], sort=False)
