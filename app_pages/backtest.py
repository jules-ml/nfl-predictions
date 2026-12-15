import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_pages.ui import (
    BLUE,
    GOLD,
    MAGENTA,
    apply_layout,
    callout,
    chart,
    data,
    desk_table,
    kpi_grid,
    pct,
    render_spotlight,
    section,
    signed_units,
    tone_hit,
    tone_signed,
)

SEASONS = {
    "2026 walk-forward": ("backtest_2026", "2026_walkforward"),
    "2025 frozen": ("backtest_2025_frozen", "2025_frozen"),
    "2025 walk-forward": ("backtest_2025_walkforward", "2025_walkforward"),
}

bundle = data()
metrics = bundle["metrics"]
choice = st.segmented_control("Sample", list(SEASONS), default="2026 walk-forward") or "2026 walk-forward"
frame_key, block_key = SEASONS[choice]
block = metrics["seasons"][block_key]
frame = bundle[frame_key].copy()
all_bets = block["model"]["all"]
breakeven = metrics["breakeven_hit_rate"]

section("BACKTEST", choice)
if block_key != "2026_walkforward":
    st.caption("2025 is the robustness check. The model was not chosen because it won 2025, and 2025 was not used to pick the 2026 thresholds.")

lo, hi = all_bets["hit_ci"]
kpi_grid(
    [
        {"label": "Hit rate", "value": pct(all_bets["hit_rate"]), "tone": tone_hit(all_bets, breakeven),
         "sub": f"{pct(lo)}–{pct(hi)} · n={all_bets['decided']}"},
        {"label": "ROI", "value": pct(all_bets["roi"]), "tone": tone_signed(all_bets["roi"]),
         "sub": f"Units {signed_units(all_bets['units'])}"},
        {"label": "RMSE vs close", "value": f"{block['margin']['rmse_model']:.2f}",
         "tone": "bad" if block["margin"]["rmse_model"] > block["margin"]["rmse_market"] else "good",
         "sub": f"Close {block['margin']['rmse_market']:.2f} · ridge {block['margin']['rmse_ridge']:.2f}"},
    ]
)

scored = frame[frame["has_spread"] & frame["margin"].notna()].sort_values(["gameday", "game_id"]).copy()
scored["xgb"] = scored["units_model"].cumsum()
scored["home_c"] = scored["units_home"].cumsum()
scored["ridge_c"] = scored["units_ridge"].cumsum()
fig = go.Figure()
fig.add_trace(go.Scatter(x=scored["gameday"], y=scored["xgb"], name="XGBoost", line=dict(color=GOLD, width=2.4)))
fig.add_trace(go.Scatter(x=scored["gameday"], y=scored["ridge_c"], name="Ridge", line=dict(color=MAGENTA, width=1.5)))
fig.add_trace(go.Scatter(x=scored["gameday"], y=scored["home_c"], name="Home", line=dict(color="#9A9488", width=1.2, dash="dash")))
fig.add_hline(y=0, line_color="#5c574e")
apply_layout(fig, 400)
fig.update_layout(yaxis_title="Units")
chart(fig)

weekly = scored.groupby("week", as_index=False)["units_model"].sum()
fig = go.Figure(go.Bar(
    x=weekly["week"].astype(str),
    y=weekly["units_model"],
    marker_color=[GOLD if v >= 0 else MAGENTA for v in weekly["units_model"]],
))
apply_layout(fig, 320)
fig.update_layout(title=dict(text="Units by week", font=dict(color=GOLD, size=16), x=0), xaxis_title="Week", yaxis_title="Units")
chart(fig)

section("CALIBRATION", "Predicted probability against what happened")
cover = scored.loc[~np.isclose(scored["margin"] - scored["spread_line"], 0)].copy()
cover["y"] = (cover["margin"] > cover["spread_line"]).astype(float)
cover["bin"] = pd.qcut(cover["p_home_cover"], q=min(8, cover["p_home_cover"].nunique()), duplicates="drop")
cal = cover.groupby("bin", observed=True).agg(p=("p_home_cover", "mean"), y=("y", "mean"), n=("y", "size")).reset_index(drop=True)
fig = go.Figure()
fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(color="#9A9488", dash="dash")))
fig.add_trace(go.Scatter(x=cal["p"], y=cal["y"], mode="lines+markers", name="Model",
                         marker=dict(size=np.sqrt(cal["n"]) * 1.4, color=GOLD), line=dict(color=BLUE)))
apply_layout(fig, 420)
fig.update_layout(xaxis_title="Predicted P(home covers)", yaxis_title="Observed frequency",
                  xaxis_range=[0, 1], yaxis_range=[0, 1])
chart(fig)

su = frame[frame["margin"].notna() & ~np.isclose(frame["margin"], 0) & frame["p_home_win_market"].notna()].copy()
st.html(
    desk_table(
        ["Market", "Model Brier", "Market Brier", "Model log loss", "Market log loss"],
        [[
            "Home covers",
            f"{block['cover']['brier_model']:.3f}",
            f"{block['cover']['brier_market']:.3f}",
            f"{block['cover']['logloss_model']:.3f}",
            f"{block['cover']['logloss_market']:.3f}",
        ], [
            "Home wins",
            f"{block['win']['brier_model']:.3f}",
            f"{block['win']['brier_market']:.3f}",
            f"{block['win']['logloss_model']:.3f}",
            f"{block['win']['logloss_market']:.3f}",
        ]],
    )
)
st.caption(f"Straight-up comparison uses {block['win']['n']} non-tied games with a moneyline. Cover comparison uses {block['cover']['n']} non-push games.")

if block_key == "2026_walkforward":
    section("DISAGREEMENT", "Precommitted edge buckets")
    rows = []
    for bucket in metrics["edge_buckets_2026"]:
        rows.append([
            bucket["bucket"],
            str(bucket["decided"]),
            pct(bucket["hit_rate"]),
            pct(bucket["roi"]),
            signed_units(bucket["units"]),
        ])
    st.html(desk_table(["Bucket", "Decided", "Hit", "ROI", "Units"], rows))
    callout("LINE SETTING", metrics["book_reading"])

render_spotlight()

section("SCREEN", "What was allowed into the model")
screen_path = __import__("pathlib").Path(__file__).resolve().parents[1] / "outputs" / "feature_selection.json"
if screen_path.exists():
    screen = json.loads(screen_path.read_text())
    rows = []
    for group in screen["groups"]:
        mark = "kept" if group["kept"] else ("ineligible" if not group["eligible"] else "dropped")
        rows.append([
            group["group"].replace("_", " "),
            f"{group['delta_logloss']:+.4f}",
            mark,
            group["note"],
        ])
    st.html(desk_table(["Group", "Δ log loss", "Decision", "What it is"], rows, numeric_from=1))
    st.caption(
        f"Baseline mean log loss {screen['baseline_logloss_mean']:.4f} on {', '.join(str(y) for y in screen['selection_seasons'])}. "
        f"A group had to improve that by at least {screen['keep_margin']:.3f}. {screen['combination_note']} "
        "2026 was not used to choose."
    )
    kept = [c for c in screen["final_features"]]
    st.markdown("**Final model features:** " + ", ".join(f"`{name}`" for name in kept))
    fig = go.Figure(go.Bar(
        x=[g["delta_logloss"] for g in screen["groups"]],
        y=[g["group"].replace("_", " ") for g in screen["groups"]],
        orientation="h",
        marker_color=["#3EE0FF" if g["kept"] else "#FF4D6D" for g in screen["groups"]],
    ))
    apply_layout(fig, 460)
    fig.add_vline(x=-screen["keep_margin"], line_dash="dash", line_color="#E0B23A")
    fig.update_layout(
        title=dict(text="2024–25 log loss versus EPA only. Left of the gold line would have been kept.", font=dict(color="#F6E3A4", size=14), x=0),
        xaxis_title="Change in mean log loss (negative would help)",
        margin=dict(l=140, r=16, t=48, b=40),
    )
    chart(fig)
else:
    st.caption("Feature screen has not been written yet.")

section("DRIVERS", "What was added on top of the rating")
rich_path = __import__("pathlib").Path(__file__).resolve().parents[1] / "outputs" / "rich_feature_study.json"
if rich_path.exists():
    rich = json.loads(rich_path.read_text())
    base_mae = next(row["mae_model"] for row in rich if row["name"] == "power_w3_decay_cont")
    rows = []
    for row in rich:
        rows.append([
            row["name"].replace("_", " "),
            f"{row['mae_model']:.2f}",
            f"{row['mae_model'] - base_mae:+.2f}",
            f"{row['hit_rate']:.1%}",
        ])
    st.html(desk_table(["Model, 2024–25", "MAE", "Vs power rating", "ATS"], rows))
    st.caption("Negative MAE difference would mean the extra features beat the shrunk rating. None did. The XGBoost row is depth 2, heavy regularization, monotone constraints, and early stopping on the last 180 training games.")

section("DRIVERS", "Earlier tree importances")
shap = bundle["shap"].sort_values("mean_abs_shap", ascending=True)
fig = go.Figure(go.Bar(
    x=shap["mean_abs_shap"],
    y=shap["label"],
    orientation="h",
    marker_color=GOLD,
))
apply_layout(fig, 460)
fig.update_layout(xaxis_title="Mean |SHAP|, points of home margin", margin=dict(l=180, r=20, t=30, b=40))
chart(fig)
st.caption("SHAP is on the forward model, trained through the last completed week, explained on a sample of that training window. Positive SHAP on a game card pushes the fair margin toward the home team.")

section("LOG", "Game results")
clubs = sorted(set(frame["home_team"]) | set(frame["away_team"]))
picked = st.multiselect("Team", clubs, placeholder="All clubs")
weeks = sorted(int(w) for w in frame["week"].dropna().unique())
span = st.slider("Weeks", min_value=min(weeks), max_value=max(weeks), value=(min(weeks), max(weeks)))
view = frame[frame["week"].between(span[0], span[1])]
if picked:
    view = view[view["home_team"].isin(picked) | view["away_team"].isin(picked)]
logos = bundle["teams"].set_index("team_abbr")["logo_espn"].to_dict()
show = view.copy()
show["Away"] = show["away_team"].map(lambda t: logos.get(t, ""))
show["Home"] = show["home_team"].map(lambda t: logos.get(t, ""))
show["Close"] = show["spread_line"]
show["Fair"] = show["mu_xgb"]
show["Pick"] = show["bet_team"]
show["Cover %"] = show["bet_prob"]
show["Units"] = show["units_model"]
show["Result"] = show["outcome_model"].map({1: "W", -1: "L", 0: "P"})
cols = ["week", "gameday", "Away", "away_team", "Home", "home_team", "Close", "Fair", "Pick", "Cover %", "Result", "Units"]
styled = show[cols].rename(columns={"week": "Wk", "gameday": "Date", "away_team": "Away club", "home_team": "Home club"})
st.dataframe(
    styled,
    hide_index=True,
    height=520,
    column_config={
        "Away": st.column_config.ImageColumn("Away", width="small"),
        "Home": st.column_config.ImageColumn("Home", width="small"),
        "Close": st.column_config.NumberColumn(format="%.1f"),
        "Fair": st.column_config.NumberColumn(format="%.1f"),
        "Cover %": st.column_config.NumberColumn(format="%.0%"),
        "Units": st.column_config.NumberColumn(format="%+.2f"),
    },
)
st.caption(f"{len(show)} games in view. Sort any column. Logos are the nflverse ESPN marks.")
