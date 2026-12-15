import plotly.graph_objects as go
import streamlit as st

from app_pages.ui import (
    BLUE,
    GOLD,
    MAGENTA,
    MUTED,
    apply_layout,
    callout,
    chart,
    data,
    desk_table,
    kpi_grid,
    pct,
    render_spotlight,
    render_tickets,
    section,
    signed_units,
    tone_hit,
    tone_signed,
)

bundle = data()
metrics = bundle["metrics"]
block = metrics["seasons"]["2026_walkforward"]
breakeven = metrics["breakeven_hit_rate"]
all_bets = block["model"]["all"]
cover = block["cover"]
margin = block["margin"]

callout("THE NUMBER", metrics["headline"])

lo, hi = all_bets["hit_ci"]
kpi_grid(
    [
        {
            "label": "ATS hit rate",
            "value": pct(all_bets["hit_rate"]),
            "tone": tone_hit(all_bets, breakeven),
            "sub": f"Wilson {pct(lo)}–{pct(hi)} · {all_bets['decided']} decided · {all_bets['pushes']} pushes",
        },
        {
            "label": "ROI at the close",
            "value": pct(all_bets["roi"]),
            "tone": tone_signed(all_bets["roi"]),
            "sub": f"Flat −110 sensitivity {pct(all_bets['flat_110_roi'])} · break-even 52.38%",
        },
        {
            "label": "Units",
            "value": signed_units(all_bets["units"]),
            "tone": tone_signed(all_bets["units"]),
            "sub": "1 unit risked per game, closing spread price",
        },
        {
            "label": "Margin RMSE",
            "value": f"{margin['rmse_model']:.2f}",
            "tone": "bad" if margin["rmse_model"] > margin["rmse_market"] else "good",
            "sub": f"Close {margin['rmse_market']:.2f} · ridge {margin['rmse_ridge']:.2f}",
        },
        {
            "label": "Cover Brier",
            "value": f"{cover['brier_model']:.3f}",
            "tone": "bad" if cover["brier_model"] > cover["brier_market"] else "good",
            "sub": f"Market baseline {cover['brier_market']:.3f} · lower is sharper",
        },
        {
            "label": "Edge vs close",
            "value": f"{block['closing_residual']['corr_edge_vs_residual']:+.2f}",
            "tone": tone_signed(block["closing_residual"]["slope_points_per_point_of_edge"]),
            "sub": "Correlation of model disagreement with the closing residual",
        },
    ]
)

render_spotlight()

section("SCOREBOARD", "Who beat the number")
home = block["baselines"]["home"]
fav = block["baselines"]["favorite"]
ridge = block["baselines"]["ridge"]

def row(label, summary, extra=""):
    return [
        label,
        pct(summary["hit_rate"]),
        pct(summary["roi"]),
        signed_units(summary["units"]),
        str(summary["decided"]),
        extra,
    ]

st.html(
    desk_table(
        ["Rule", "Hit", "ROI", "Units", "Decided", "Note"],
        [
            row("Power rating, every close", all_bets, "Primary desk model"),
            row("Power rating ≥ 55%", block["model"]["p55"], "Precommitted"),
            row("Power rating ≥ 58%", block["model"]["p58"], "Precommitted"),
            row("Power rating ≥ 62%", block["model"]["p62"], "Precommitted"),
            row("Ridge, every close", ridge, "Same features, linear"),
            row("Always home", home, "Baseline"),
            row("Always favorite", fav, "Baseline"),
        ],
    )
)
st.caption("Hit rate excludes pushes. ROI includes pushes as zero. Higher confidence was worse in 2026, which is what overconfident noise looks like.")

section("PATH", "Cumulative units, 2026")
frame = bundle["backtest_2026"]
frame = frame[frame["has_spread"] & frame["margin"].notna()].sort_values(["gameday", "game_id"]).copy()
frame["xgb"] = frame["units_model"].cumsum()
frame["lean"] = frame["units_model"].where(frame["bet_prob"] >= 0.55, 0).cumsum()
frame["ridge_c"] = frame["units_ridge"].cumsum()
frame["home_c"] = frame["units_home"].cumsum()
frame["fav_c"] = frame["units_fav"].fillna(0).cumsum()
fig = go.Figure()
fig.add_trace(go.Scatter(x=frame["gameday"], y=frame["xgb"], name="Power rating", line=dict(color=GOLD, width=2.6)))
fig.add_trace(go.Scatter(x=frame["gameday"], y=frame["lean"], name="≥ 55%", line=dict(color=BLUE, width=1.8)))
fig.add_trace(go.Scatter(x=frame["gameday"], y=frame["ridge_c"], name="Ridge", line=dict(color=MAGENTA, width=1.5)))
fig.add_trace(go.Scatter(x=frame["gameday"], y=frame["home_c"], name="Home", line=dict(color=MUTED, width=1.2, dash="dash")))
fig.add_trace(go.Scatter(x=frame["gameday"], y=frame["fav_c"], name="Favorite", line=dict(color="#F3EFE4", width=1.2, dash="dot")))
fig.add_hline(y=0, line_color="#5c574e", line_width=1)
apply_layout(fig, 440)
fig.update_layout(yaxis_title="Units", xaxis_title="")
chart(fig)

left, right = st.columns(2)
with left:
    labels = ["Every game", "≥ 55%", "≥ 58%", "≥ 62%"]
    keys = ["all", "p55", "p58", "p62"]
    rates = [block["model"][k]["hit_rate"] for k in keys]
    fig = go.Figure(go.Bar(x=labels, y=rates, marker_color=[GOLD, BLUE, "#7fd0ff", MAGENTA],
                           text=[f"{r:.1%}<br>n={block['model'][k]['decided']}" for r, k in zip(rates, keys)],
                           textposition="outside"))
    fig.add_hline(y=breakeven, line_dash="dash", line_color=MAGENTA, annotation_text="52.38%")
    apply_layout(fig, 380)
    fig.update_layout(title=dict(text="Hit rate by confidence", font=dict(color=GOLD, size=16), x=0),
                      yaxis_title="Hit rate", yaxis_range=[0, 0.85], margin=dict(l=56, r=12, t=56, b=36))
    chart(fig)
with right:
    fig = go.Figure(go.Bar(
        x=["Closing line", "Ridge", "Power rating"],
        y=[margin["rmse_market"], margin["rmse_ridge"], margin["rmse_model"]],
        marker_color=[BLUE, MAGENTA, GOLD],
        text=[f"{margin['rmse_market']:.2f}", f"{margin['rmse_ridge']:.2f}", f"{margin['rmse_model']:.2f}"],
        textposition="outside",
    ))
    apply_layout(fig, 380)
    fig.update_layout(title=dict(text="Margin RMSE, points", font=dict(color=GOLD, size=16), x=0),
                      yaxis_rangemode="tozero", margin=dict(l=48, r=12, t=56, b=36))
    chart(fig)

section("BOARD", f"Largest model disagreements, week {int(metrics['current_week'])}")
st.caption("These are the model's strongest leans against the current number. The 2026 backtest lost money on leans like these. The badge is model confidence, not a recommendation.")
week = bundle["this_week"].sort_values("bet_prob", ascending=False)
clubs = sorted(set(week["home_team"]) | set(week["away_team"]))
names = bundle["teams"].set_index("team_abbr")["team_name"].to_dict()
selected = st.selectbox("Explore a team", ["All teams"] + clubs,
                        format_func=lambda t: names.get(t, t), key="overview_team")
if selected != "All teams":
    week = week[week["home_team"].eq(selected) | week["away_team"].eq(selected)]
render_tickets(week, bundle["standings"], bundle["teams"], limit=3, sort=False)

callout("LINE SETTING", metrics["book_reading"])
