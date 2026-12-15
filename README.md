# Line Desk

A walk-forward NFL margin model, graded the way a sportsbook would grade it: against the closing number, with the juice included.

On the 2026 regular season through week 14 (201 decided bets), the model covered **41.3%** (95% Wilson interval **34.7–48.2%**), **ROI −20.3%**, **−42.3 units**. The entire interval is below the 52.38% break-even at −110. The closing line is still the better margin forecast (**RMSE 11.98** versus the model's **13.51**). That is the result. It is not a betting card.

## Final model

Exactly four features, all pregame, none of them a team name:

| Feature | Meaning |
| --- | --- |
| `home_off` | Home offense EPA per play, season to date, prior games only |
| `away_off` | Away offense EPA per play, same construction |
| `home_def` | Home defense EPA allowed per play |
| `away_def` | Away defense EPA allowed per play |

Each rating is shrunk toward last season with 150 plays of prior, so week 1 is last year's team and week 14 is mostly this year. The current game is not in its own rating. XGBoost regresses the home margin. Cover probability is the normal probability that the margin beats the close, with the scale taken from the previous season's residuals (13.35 points for 2026).

SHAP on the model that prices week 15, mean absolute contribution in points of margin:

| Feature | Mean \|SHAP\| |
| --- | --- |
| Home offense | 3.13 |
| Away offense | 3.08 |
| Home defense | 2.15 |
| Away defense | 1.32 |

## Edge spotlight

Nobody beats the close overall. The model line was closer to the final margin in **36.1%** of 208 games (mean absolute error **10.71** versus **9.42** for the close). On disagreements of at least 3 points, the model was closer in **33%** of games and those sides covered **40.4%** (−24.9 units, 109 decided). Disagreements of at least 1.5 points covered **39.5%** (−37.3 units).

The spotlight cards are the three largest gaps of 3+ points where the model line was closer, shown next to the three largest gaps where it was not. One win: week 14, Chicago at Miami. The close was CHI −16.5. The model line was CHI −4.9. Miami lost by 6. The model missed the margin by 1.1 points; the close missed by 10.5, and Miami covered. One miss: week 1, Miami at Las Vegas. The model had Miami much too strong. Vegas was closer by a wide margin.

There is no opening line in the public schedule, so these cards are not closing-line value. They do not show the number moving toward the model. They show whose number finished closer to the score.

## What was tested and left out

Every other candidate was added, alone, to those four ratings and scored on a 2024–2025 walk-forward. A group had to cut mean log loss (straight-up and against the spread, averaged) by at least 0.002. 2026 was not used to choose. None cleared the bar. The screen used 80 trees and a fixed 13.5-point scale so the comparison is about the features, not a retune.

| Group | Δ log loss | In the final model |
| --- | --- | --- |
| Recent form (last 4 games) | +0.0087 | No |
| Rest difference | +0.0020 | No |
| Division game | +0.0040 | No |
| Neutral site | +0.0025 | No |
| Dome and surface | +0.0054 | No |
| Short week and bye | +0.0015 | No |
| Travel miles and time zone | +0.0072 | No |
| Primetime | +0.0029 | No |
| Altitude (Denver, Mexico City) | +0.0022 | No |
| Key number (3 or 7) | +0.0019 | No |
| Previous starter listed Out | +0.0056 | No |
| Observed temperature and wind | +0.0105 | No, and not eligible |

Observed weather is the actual game temperature and wind. That is an upper bound on a forecast, and it still made the probabilities worse. There is no free historical forecast feed in this build, so weather never enters the model. A retractable roof's open or closed state is not used either: that is a game-day decision. The dome flag is only a fixed dome. Quarterback availability is the previous starter on an injury report dated on or before kickoff, not the quarterback who happened to play. 2025 and 2026 injury files have no timestamp, so those seasons use the weekly report as published.

![Feature screen](outputs/figs/feature_screen.png)

## 2026 scoreboard

| Rule | Hit rate | ROI | Units | Decided |
| --- | --- | --- | --- | --- |
| XGBoost, every close | 41.3% | −20.3% | −42.3 | 201 |
| XGBoost, cover probability ≥ 55% | 39.7% | −23.2% | −35.1 | 146 |
| Ridge, same four features | 44.8% | −14.0% | −29.1 | 201 |
| Always home | 47.8% | −8.4% | −17.6 | 201 |
| Always favorite | 51.7% | −1.5% | −3.2 | 201 |
| Closing line as a margin forecast | RMSE 11.98 | | | |

Ridge RMSE on the same games is 12.70. It beats XGBoost and loses to the close. Disagreement with the close is negatively correlated with the closing residual (−0.14): when the model wants the number moved, the close has been the side that was right. Cover Brier is 0.289 against 0.249 for the no-vig close. Home-win Brier is 0.243 against 0.209 for the no-vig moneyline.

2025, for robustness: a model frozen on 2022–2024 covered 48.0% (ROI −8.4%). The 2025 walk-forward covered 50.2% (ROI −4.2%). Same conclusion.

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
