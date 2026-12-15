"""Paths, model constants, and feature names.

Nothing in this module is tuned on the 2026 season. Thresholds, shrinkage,
and tree parameters are fixed before the 2026 walk-forward is scored.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIGS = OUT / "figs"
ASSETS = ROOT / "assets"
LOGOS = ASSETS / "logos"
WORDMARKS = ASSETS / "wordmarks"

# 2021 is history only, so 2022 week 1 has a prior. It is not a training target.
HISTORY_SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]
TRAIN_FIRST = 2022
HOLDOUT_SEASON = 2025
EVAL_SEASON = 2026

# Plays of previous-season strength mixed into the current rating.
# About two to three games. Fixed, not cross-validated on 2026.
PRIOR_PLAYS = 150
FORM_GAMES = 4
FORM_PLAYS = 40

# Break-even win rate staking 1 unit at -110 to win 100/110.
BREAKEVEN = 110 / 210
DEFAULT_ODDS = -110
# Balanced -110/-110 book keeps 10 of every 220 units handled.
HOLD_110 = 10 / 220

N_SIMS = 8000
SEED = 2026

# Precommitted bet tiers. Reported in full. Not chosen by scanning 2026.
TIER_CUTS = (0.55, 0.58, 0.62)

# Kept by the 2024–2025 screen in outputs/feature_selection.json.
# Form, rest, division, neutral site, and every situational group failed that screen.
FEATURES = [
    "home_off",
    "away_off",
    "home_def",
    "away_def",
]

FEATURE_LABELS = {
    "home_off": "Home offense EPA/play",
    "away_off": "Away offense EPA/play",
    "home_def": "Home defense EPA allowed",
    "away_def": "Away defense EPA allowed",
    "home_off_l4": "Home offense, last 4",
    "away_off_l4": "Away offense, last 4",
    "home_def_l4": "Home defense, last 4",
    "away_def_l4": "Away defense, last 4",
    "rest_diff": "Rest days, home minus away",
    "div_game": "Division game",
    "neutral": "Neutral site",
}

GAMES_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"
)
STATS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "stats_team/stats_team_week_{year}.csv"
)
TEAMS_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "teams/teams_colors_logos.csv"
)

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 8,
    "reg_lambda": 1.5,
    "objective": "reg:squarederror",
    "random_state": SEED,
    "n_jobs": 2,
}

RIDGE_ALPHA = 10.0
