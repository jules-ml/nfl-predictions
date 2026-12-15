# Line Desk

A walk-forward NFL margin model, graded the way a sportsbook would grade it: against the closing number, with the juice included.

On the 2026 regular season through week 14 (201 decided bets), the shrunk power rating covered **49.8%** (95% Wilson interval **42.9–56.6%**), **ROI −4.6%**, **−9.5 units**. The interval includes 50% and includes the 52.38% break-even, so this is not a demonstrated edge. Mean absolute error is **10.14** points against **9.42** for the closing line. That is in the range of a serious public power rating, and it is still a bit behind the market. It is not a betting card.

The previous four-feature XGBoost was at 41.3% ATS with lines like Miami −13.7 in week 1. That was overconfidence, not a flipped spread sign. The grading on Chicago–Miami, Miami–Las Vegas, and the Chargers–Seattle push was checked by hand. The fix is shrinkage, a cap on early-season lines, and continuity.

## Final model

The published line is an opponent-adjusted point rating. It does not take the closing spread as an input.

- Home field is fit from the training games and clipped to 1.5–3.2 points.
- Last year's rating is multiplied by 0.6, then by a continuity score, before it is used as a prior.
- Continuity is the week-1 head coach (known before kickoff), whether the quarterbacks who have already started are last year's primary passer, and the share of last year's snaps by players who have already played this season. Week 1 has no snaps yet, so a new coach zeros the carryover.
- The fit uses three prior seasons, with a four-season half-life.
- Week 1 lines are capped at ±7.5 points.

On 2023–2025 that specification had the lowest error of the window grid (3, 5, and 10 seasons, with and without decay, with and without continuity). Longer windows were slightly worse. Continuity lowered error by about 0.01 point and is what stops a rebuilt club from keeping its old rating.

Week 1, 2026, Miami at Las Vegas: the old model posted Miami −13.7. With continuity and the cap, the line is about Miami −1.3 (home margin −1.34) against a close of Las Vegas −3. Las Vegas won by 14. The new line is still on the wrong side, and it is no longer an absurd number. Kansas City, same coach, keeps its prior.

## What did not help out of sample

These were added on top of the power rating and scored on 2024–2025. The baseline MAE was 10.66. A lower number would have been kept.

| Addition | 2024–25 MAE | ATS |
| --- | --- | --- |
| Power rating alone | 10.66 | 49.9% |
| Ridge on the rating | 11.14 | 47.3% |
| Plus overall matchup (off vs def) | 11.15 | 47.3% |
| Plus pass and rush matchups | 11.19 | 46.4% |
| Plus success rate | 11.14 | 47.7% |
| Plus QB EPA and CPOE | 10.96 | 48.5% |
| Plus turnover luck | 11.15 | 47.3% |
| All of the above, ridge | 11.00 | 46.4% |
| All of the above, depth-2 XGBoost, early stopping, monotone constraints | 10.89 | 50.0% |

Quarterback EPA was the least harmful add-on and was still 0.3 points worse than the rating alone. The regularized tree got back to a coin-flip cover rate and was still worse on error. None of them replaced the rating.

An earlier screen of raw EPA levels, form, rest, dome, travel, primetime, altitude, key numbers, and observed weather is in `outputs/feature_selection.json`. Those also failed a pre-2026 log-loss test. Observed temperature is not a forecast, so it was never eligible.

## Edge spotlight

Nobody beats the close overall. The model line was closer to the final margin in **45.7%** of 208 games (mean absolute error **10.14** versus **9.42** for the close). On disagreements of at least 3 points, the model was closer in **40.7%** of games and those sides covered **47.4%** (−7.2 units, 78 decided). Disagreements of at least 1.5 points covered **45.8%** (−15.9 units).

The spotlight cards are the three largest gaps of 3+ points where the model line was closer, shown next to the three largest gaps where it was not. One win: week 14, Chicago at Miami. The close was CHI −16.5. The model line was CHI −2.2. Miami lost by 6. The model missed by 3.8 points; the close missed by 10.5, and Miami covered. One miss: week 7, Carolina at Philadelphia. The model had Philadelphia −9.8 against a close of Carolina −3.0 and was much farther from the final margin than the market.

There is no opening line in the public schedule, so these cards are not closing-line value. They do not show the number moving toward the model. They show whose number finished closer to the score.

## 2026 scoreboard

| Rule | Hit rate | ROI | Units | Decided |
| --- | --- | --- | --- | --- |
| Power rating, every close | 49.8% | −4.6% | −9.5 | 201 |
| Edge of at least 1.5 points | 45.8% | | −15.9 | 131 |
| Edge of at least 3 points | 47.4% | | −7.2 | 78 |
| Flat 2.4-point home field | see the app | | | |
| Closing line, mean absolute error | 9.42 points | | | |
| Model line, mean absolute error | 10.14 points | | | |

Root mean squared error is 12.83 for the model and 11.98 for the close, so the market is still sharper on a squared-error basis even though absolute error is close. The model line was closer on 45.7% of games. When it disagrees, it is not a reliable fade of the close.

The same rating, walked forward through 2025, is in `outputs/backtest_2025_walkforward.csv`. The 2023–2025 window grid that selected this specification is in `outputs/power_study.json`. The matchup test is in `outputs/rich_feature_study.json`.

Closing-line value against an earlier number is not estimated. nflverse publishes one closing spread. Betting the close has CLV of zero by construction.

## Run

```bash
pip install -r requirements-train.txt
python run_backtest.py
pytest
streamlit run streamlit_app.py
```

`requirements.txt` is what Streamlit Community Cloud should install. Main file `streamlit_app.py`. Python 3.12 (`runtime.txt`). No secrets. The app reads `outputs/` and does not train on startup.

The original notebook is in `legacy/nfl.ipynb`. It pointed at CSV files that were not in the repo, and it never graded a season against the spread.
