"""Pregame team strength from prior games only.

Ratings for a game are computed before that game's EPA is added to the
running totals. Unplayed games receive the rating as of the last played
game, plus schedule facts already known (rest, division, neutral site).
The closing spread is never a feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_ats.config import FEATURES, FORM_GAMES, FORM_PLAYS, PRIOR_PLAYS
from nfl_ats.situational import add_situational


def _blend(total: float, plays: float, prior_rate: float, prior_plays: int) -> float:
    return (total + prior_rate * prior_plays) / (plays + prior_plays)


def _form(history: list[tuple[float, float]], prior_rate: float) -> float:
    last = history[-FORM_GAMES:]
    if not last:
        return prior_rate
    epa = sum(item[0] for item in last)
    plays = sum(item[1] for item in last)
    return _blend(epa, plays, prior_rate, FORM_PLAYS)


def add_prior_rates(team_games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-played-game prior rates and the rating a team carries forward.

    `team_games` must contain team, season, week, game_id, off_epa, off_plays,
    def_epa, def_plays. The current game is not included in its own features.
    """
    required = {
        "team",
        "season",
        "week",
        "game_id",
        "off_epa",
        "off_plays",
        "def_epa",
        "def_plays",
    }
    missing = required - set(team_games.columns)
    if missing:
        raise ValueError(f"team_games missing columns: {sorted(missing)}")

    played_rows: list[dict] = []
    latest_rows: list[dict] = []

    for team, group in team_games.groupby("team", sort=False):
        group = group.sort_values(["season", "week", "game_id"])
        prev_off = 0.0
        prev_def = 0.0
        current_season = None
        sum_off_e = sum_off_p = 0.0
        sum_def_e = sum_def_p = 0.0
        hist_off: list[tuple[float, float]] = []
        hist_def: list[tuple[float, float]] = []

        for row in group.itertuples(index=False):
            if row.season != current_season:
                if current_season is not None:
                    prev_off = _blend(sum_off_e, sum_off_p, prev_off, PRIOR_PLAYS)
                    prev_def = _blend(sum_def_e, sum_def_p, prev_def, PRIOR_PLAYS)
                current_season = int(row.season)
                sum_off_e = sum_off_p = 0.0
                sum_def_e = sum_def_p = 0.0
                hist_off = []
                hist_def = []

            played_rows.append(
                {
                    "team": team,
                    "game_id": row.game_id,
                    "off_rate": _blend(sum_off_e, sum_off_p, prev_off, PRIOR_PLAYS),
                    "def_rate": _blend(sum_def_e, sum_def_p, prev_def, PRIOR_PLAYS),
                    "off_l4": _form(hist_off, prev_off),
                    "def_l4": _form(hist_def, prev_def),
                }
            )
            sum_off_e += float(row.off_epa)
            sum_off_p += float(row.off_plays)
            sum_def_e += float(row.def_epa)
            sum_def_p += float(row.def_plays)
            hist_off.append((float(row.off_epa), float(row.off_plays)))
            hist_def.append((float(row.def_epa), float(row.def_plays)))

        latest_rows.append(
            {
                "team": team,
                "off_rate": _blend(sum_off_e, sum_off_p, prev_off, PRIOR_PLAYS),
                "def_rate": _blend(sum_def_e, sum_def_p, prev_def, PRIOR_PLAYS),
                "off_l4": _form(hist_off, prev_off),
                "def_l4": _form(hist_def, prev_def),
            }
        )

    played = pd.DataFrame(played_rows)
    latest = pd.DataFrame(latest_rows)
    return played, latest


def _with_defense(stats: pd.DataFrame) -> pd.DataFrame:
    """Defense allowed is the opponent's offensive EPA in the same game."""
    defense = stats[["game_id", "team", "off_epa", "off_plays"]].rename(
        columns={"team": "opponent_team", "off_epa": "def_epa", "off_plays": "def_plays"}
    )
    return stats.merge(defense, on=["game_id", "opponent_team"], how="inner", validate="1:1")


def build_modeling_frame(games: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """One row per game with pregame features. Spread is kept for scoring only."""
    team_games = _with_defense(stats)
    prior, latest = add_prior_rates(team_games)
    latest_map = latest.set_index("team")

    base = games.copy()
    base["played"] = base["home_score"].notna() & base["away_score"].notna()
    base["margin"] = np.where(base["played"], base["home_score"] - base["away_score"], np.nan)
    base["neutral"] = (base["location"].fillna("").str.lower() == "neutral").astype(float)
    div = base["div_game"]
    if div.dtype == object:
        base["div_game"] = div.astype(str).str.lower().isin(["1", "true", "t", "yes"]).astype(float)
    else:
        base["div_game"] = pd.to_numeric(div, errors="coerce").fillna(0).astype(float)
    base["home_rest"] = base["home_rest"].fillna(7)
    base["away_rest"] = base["away_rest"].fillna(7)
    base["rest_diff"] = base["home_rest"] - base["away_rest"]

    home_prior = prior.rename(
        columns={
            "team": "home_team",
            "off_rate": "home_off",
            "def_rate": "home_def",
            "off_l4": "home_off_l4",
            "def_l4": "home_def_l4",
        }
    )
    away_prior = prior.rename(
        columns={
            "team": "away_team",
            "off_rate": "away_off",
            "def_rate": "away_def",
            "off_l4": "away_off_l4",
            "def_l4": "away_def_l4",
        }
    )
    feat_cols_h = ["game_id", "home_team", "home_off", "home_def", "home_off_l4", "home_def_l4"]
    feat_cols_a = ["game_id", "away_team", "away_off", "away_def", "away_off_l4", "away_def_l4"]
    merged = base.merge(home_prior[feat_cols_h], on=["game_id", "home_team"], how="left")
    merged = merged.merge(away_prior[feat_cols_a], on=["game_id", "away_team"], how="left")

    # Future games have no stat row. Stamp the rating after the last played game.
    need = merged["home_off"].isna() | merged["away_off"].isna()
    for idx in merged.index[need]:
        home = merged.at[idx, "home_team"]
        away = merged.at[idx, "away_team"]
        if home not in latest_map.index or away not in latest_map.index:
            continue
        h = latest_map.loc[home]
        a = latest_map.loc[away]
        merged.at[idx, "home_off"] = float(h.off_rate)
        merged.at[idx, "home_def"] = float(h.def_rate)
        merged.at[idx, "home_off_l4"] = float(h.off_l4)
        merged.at[idx, "home_def_l4"] = float(h.def_l4)
        merged.at[idx, "away_off"] = float(a.off_rate)
        merged.at[idx, "away_def"] = float(a.def_rate)
        merged.at[idx, "away_off_l4"] = float(a.off_l4)
        merged.at[idx, "away_def_l4"] = float(a.def_l4)

    merged = add_situational(merged)
    for col in FEATURES:
        if col not in merged.columns:
            merged[col] = np.nan
    merged["features_ok"] = merged[FEATURES].notna().all(axis=1)
    return merged


def train_test_masks(df: pd.DataFrame, season: int, week: int) -> tuple[pd.Series, pd.Series]:
    """Training rows are strictly earlier than the test week. Both are played games."""
    played = df["played"] & df["features_ok"] & df["margin"].notna()
    train = played & (df["season"] >= 2022) & (
        (df["season"] < season) | ((df["season"] == season) & (df["week"] < week))
    )
    test = played & (df["season"] == season) & (df["week"] == week) & df["game_type"].eq("REG")
    return train, test
