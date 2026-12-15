import json

import streamlit as st

from app_pages.ui import callout, data, desk_table, section

bundle = data()
m = bundle["metrics"]
b = m["seasons"]["2026_walkforward"]
frozen = m["seasons"]["2025_frozen"]
walk = m["seasons"]["2025_walkforward"]

section("METHOD", "What this is")
st.markdown(
    f"""
This is a fundamental margin model for NFL games. It predicts the home team's margin from team strength that was already on the tape, then converts that margin into a cover probability against the closing spread.

The question a trading desk actually asks is not "can a model fit last year." It is whether the number the model wants is better than the number already posted. On the 2026 season through week {int(m['last_completed_week'])}, it is not.

**Headline.** {m['headline']}
"""
)

section("DATA", "Public, current, and time-stamped")
st.markdown(
    f"""
Schedules, closing spreads, moneylines, and rest come from nflverse (`games.csv`, closing line sourced from Pro Football Reference). Offensive EPA is `passing_epa + rushing_epa` from nflverse team-week stats. Defensive EPA allowed is the opponent's offensive EPA in that same game. Plays are dropbacks plus rushes (attempts + sacks + carries). Median game in this build has about 63 scrimmage plays.

History starts in 2021 so that 2022 week 1 has a prior. Training targets start in 2022. The file is current through **{m['data_through']}**. Week {int(m['current_week'])} is the live board. Weeks 16–18 are on the schedule without a posted spread.

Closing-line value against an earlier number is **not** estimated. {m['clv']['reason']}
"""
)

section("LINE", "An odds-maker, not a copy of the spread")
st.markdown(
    """
The number on the board is a shrunk opponent-adjusted point rating. It never sees the closing spread. Home field is estimated from the games in the fit and kept between 1.5 and 3.2 points. Last year's rating carries forward at 60 percent, and only when the club is continuous: the week-1 head coach matches last year's coach, the quarterbacks who have already started match last year's primary passer, and the share of last year's snaps belongs to players who have already played this season. A new head coach zeros that carryover, which is why a week-1 line can no longer be two touchdowns. Week 1 itself cannot post a spread past ±7.5; the cap widens toward ±14 as the season goes on.

On 2023–2025 the best of the precommitted window grid was a 3-year sample with a 4-season half-life and continuity turned on. Longer windows were slightly worse. Continuity helped a little on error and is what pulls a rebuilt roster back to the league average. Matchup EPA, pass-versus-rush splits, success rate, quarterback EPA and CPOE, and turnover luck were then added on top of that rating, in a ridge and in a depth-2 XGBoost with early stopping and monotone constraints. None of them beat the rating's own error on 2024–2025, so they are not in the published line.
"""
)

section("FEATURES", "What the earlier EPA screen found")
screen_path = __import__("pathlib").Path(__file__).resolve().parents[1] / "outputs" / "feature_selection.json"
screen = json.loads(screen_path.read_text()) if screen_path.exists() else None
if screen:
    final = ", ".join(f"`{name}`" for name in screen["final_features"])
    st.markdown(
        f"""
This table is an earlier experiment, not the published line. An EPA-only core ({final}) was the best of that screen. Last-four form, rest, division, neutral site, dome, surface, travel, time zone, primetime, altitude, key numbers, quarterback availability, and observed weather were each added and scored on 2024–2025. A group had to cut mean log loss by at least {screen['keep_margin']:.3f}. None did. {screen['combination_note']}

Team names are not features. The closing spread is not a feature, except the key-number indicator if that group was kept. Observed temperature and wind were scored as an upper bound and are not in the final model: the historical file is the observation, not a forecast, and no free forecast archive is wired in. A retractable roof's open/closed state is not used, because that is a game-day call. Quarterback availability, when tested, is the previous starter listed Out on a report dated on or before kickoff, not the quarterback who happened to play.
"""
    )
    rows = []
    for group in screen["groups"]:
        decision = "kept" if group["kept"] else ("not eligible" if not group["eligible"] else "dropped")
        rows.append([group["group"].replace("_", " "), f"{group['delta_logloss']:+.4f}", decision])
    st.html(desk_table(["Group added to the baseline", "Δ log loss, 2024–25", "Decision"], rows))
else:
    st.markdown(
        """
Ratings are season-to-date EPA per play and a last-four-game form, from earlier games only. The situational screen has not been written into this checkout yet.
"""
    )
rows = [{"feature": k, "label": v} for k, v in m["feature_labels"].items()]
st.html(desk_table(["Feature", "Meaning"], [[r["feature"], r["label"]] for r in rows], numeric_from=99))

section("MODEL", "One distribution for the spread and the moneyline")
st.markdown(
    f"""
XGBoost regresses the home margin. Depth 3, 300 trees, learning rate 0.05, minimum child weight 8. Those choices were fixed before looking at 2026. A ridge regression on the same features is the linear comparison. The market baseline predicts the margin with the closing line itself.

Home win probability is the probability the margin is positive. Cover probability is the probability the margin beats `spread_line`, where a positive `spread_line` means the home team is favored (the nflverse convention, checked against moneylines: correlation of spread and margin on 2022–2025 is about 0.45, and home moneyline favorites have a positive line).

The residual scale is **not** the in-sample training error, which would look too sure of itself. For 2026 it is the 2025 residual of a model trained only on 2022–2024: **{m['sigma_xgb_2026']:.2f} points**. The forward model that prices week {int(m['current_week'])} and the rest of the year was fit on **{m['forward_train_n']:,}** completed games through week {int(m['last_completed_week'])}.

Ridge's 2026 RMSE is {b['margin']['rmse_ridge']:.2f}, better than XGBoost's {b['margin']['rmse_model']:.2f} and still worse than the close at {b['margin']['rmse_market']:.2f}. XGBoost stays the desk model because that was the model under test. It is not the best forecast in the set. The close is.
"""
)

section("TEST", "Walk-forward, then a second season")
st.markdown(
    f"""
For each 2026 week, the model is trained only on games before that week, including 2022–2025 and the earlier weeks of 2026, and scored only on that week. Bets are graded at the **closing** spread price when one is posted, otherwise −110. A flat −110 version is reported beside it. Pushes return the stake and drop out of the hit rate.

Confidence cuts at 55%, 58%, and 62% were written down before the season was scored. All of them are reported. None was picked because it looked good.

2025 is the holdout from the other side of the calendar. A model frozen on 2022–2024 went {frozen['model']['all']['hit_rate']:.1%} ATS, ROI {frozen['model']['all']['roi']:+.1%}, margin RMSE {frozen['margin']['rmse_model']:.2f} against the close at {frozen['margin']['rmse_market']:.2f}. The 2025 walk-forward, which is allowed to learn as that season unfolded, went {walk['model']['all']['hit_rate']:.1%}, ROI {walk['model']['all']['roi']:+.1%}. Same conclusion in both designs: the close is sharper.

Break-even at −110 is {m['breakeven_hit_rate']:.2%}. A balanced book holds about {m['hold_balanced_110']:.2%} of handle.
"""
)

section("BOOK", "What a desk should do with this")
callout("DO NOT SHADE THE NUMBER", m["book_reading"])
st.markdown(
    """
The useful artifact is the audit, not a bet slip. The fair line says where a fundamental view differs from the close, and by how many points. In this sample that difference is large, about 3.9 points on average, and it has the wrong sign relative to how games actually missed the number. Moving the posted line toward the model would have made the close worse.

Public ticket and handle percentages are not in the nflverse extract, so this desk does not invent a "public side." Disagreement with the close is not the same thing as fading the public.
"""
)

section("LIMITS", "What would change the conclusion")
st.markdown(
    """
- One public closing number, not a Caesars or BetMGM open-to-close path. True CLV needs the line at the time of the bet.
- No injuries, inactives, weather forecast, or quarterback change. The biggest real edges in a season often live there.
- Team EPA is shrunk, but the margin forecast is not shrunk toward the market. A desk blend would sit closer to the number. That blend was not fit, because the test was whether the fundamentals beat the close alone.
- The normal distribution has no probability on ties. Ties are rare and are dropped from the straight-up scores.
- Playoff tie-breaks are a short version of the NFL procedure. Seeding in a tight division can be wrong by a coin-flip rule the league would break differently.
- 2026 probabilities on the futures board inherit a model that is already too far from the close. They are scenarios.
- Sample size: about 200 decided bets. The Wilson interval is the right way to read a hit rate. It is entirely below break-even here, which is stronger than "we were unlucky for a month," and it is still one season.
"""
)

section("RUN", "Rebuild from a clean checkout")
st.code(
    "pip install -r requirements-train.txt\npython run_backtest.py\npytest\nstreamlit run streamlit_app.py",
    language="bash",
)
st.markdown(
    """
`requirements.txt` is the Streamlit Cloud set (pandas, numpy, plotly, streamlit). Training libraries live in `requirements-train.txt` so the hosted app does not install XGBoost. The app only reads `outputs/`.

Cloud settings: main file `streamlit_app.py`, Python 3.12 from `runtime.txt`, no secrets.
"""
)
callout("CREDIT", "Giulio Piccinonna. The original notebook is archived in legacy/nfl.ipynb. It did not contain the data it tried to read, and it never graded a 2025 or 2026 season against the spread.")
