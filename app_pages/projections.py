import streamlit as st

from app_pages.ui import callout, data, render_tickets, section, standings_board

bundle = data()
metrics = bundle["metrics"]
standings = bundle["standings"]
remaining = bundle["remaining"].copy()

section("REST OF SEASON", "Projected records")
callout(
    "WHAT IS PROJECTED",
    "Projected wins are current wins plus the model's P(win) on every remaining game. "
    "Team strength is frozen through week "
    f"{int(metrics['last_completed_week'])}. It does not update inside the remaining schedule. "
    "The market column on the backtest is the close. Weeks 16–18 have no posted line, so those cards show the fair number and the straight-up probability only. "
    f"Market expected wins through the posted week are on each club as a cross-check in the data file; "
    "the board below is the model's full-season projection.",
)

conference = st.segmented_control("Conference", ["AFC", "NFC", "Both"], default="Both") or "Both"
if conference == "Both":
    standings_board(standings, bundle["teams"], None)
else:
    standings_board(standings, bundle["teams"], conference)

section("SCHEDULE", "Remaining games")
teams = sorted(set(remaining["home_team"]) | set(remaining["away_team"]))
picked = st.multiselect("Filter clubs", teams, placeholder="All clubs")
view = remaining
if picked:
    view = view[view["home_team"].isin(picked) | view["away_team"].isin(picked)]
weeks = sorted(int(w) for w in view["week"].unique())
for week in weeks:
    part = view[view["week"] == week]
    posted = int(part["has_spread"].fillna(False).sum()) if "has_spread" in part else 0
    label = f"Week {week} · {len(part)} games"
    if posted == 0:
        label += " · line not posted"
    with st.expander(label, expanded=(week == int(metrics["current_week"]))):
        render_tickets(part, standings, bundle["teams"])
