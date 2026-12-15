"""Shrunk power ratings. The market spread is never an input.

Ratings come from past margins and, when we have it, past offensive EPA.
A new head coach zeros the preseason carryover. Later weeks also shrink
when the quarterback or the snap-weighted roster has turned over.
Early-season lines are capped so week 1 cannot post a 14-point number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_ats.config import RAW

HFA_FLOOR = 1.5
HFA_CEIL = 3.2
PRIOR_N_STABLE = 8.0
PRIOR_N_REBUILD = 18.0
MEMORY = 0.6  # even a stable club keeps only 60% of last year's rating
HALF_LIFE = 4.0


def cap_margin(mu: np.ndarray, week: np.ndarray) -> np.ndarray:
    """Week 1 stays inside ±7.5. The cap widens to ±14 by midseason."""
    cap = np.minimum(14.0, 6.5 + 0.55 * np.asarray(week, dtype=float))
    return np.clip(np.asarray(mu, dtype=float), -cap, cap)


def coach_continuity(games: pd.DataFrame) -> pd.DataFrame:
    """1 if the week-1 head coach matches last year's primary coach.

    The week-1 coach is the coach on that game, which is known before kickoff.
    Last year's coach is already history. A blank prior season is continuity 0,
    so the rating starts at the league average.
    """
    home = games[["season", "week", "game_type", "home_team", "home_coach"]].rename(
        columns={"home_team": "team", "home_coach": "coach"}
    )
    away = games[["season", "week", "game_type", "away_team", "away_coach"]].rename(
        columns={"away_team": "team", "away_coach": "coach"}
    )
    long = pd.concat([home, away], ignore_index=True)
    long = long[long["game_type"].eq("REG") & long["coach"].notna()]
    long["season"] = long["season"].astype(int)
    long["week"] = long["week"].astype(int)
    rows = []
    for (team, season), group in long.groupby(["team", "season"]):
        week1 = group.sort_values("week").iloc[0]["coach"]
        prev = long[(long["team"] == team) & (long["season"] == season - 1)]
        if prev.empty or pd.isna(week1):
            same = 0.0
            prior_coach = None
        else:
            prior_coach = prev["coach"].mode().iloc[0]
            same = float(week1 == prior_coach)
        rows.append(
            {
                "team": team,
                "season": int(season),
                "coach_same": same,
                "week1_coach": week1,
                "prior_coach": prior_coach,
            }
        )
    return pd.DataFrame(rows)


def _snap_tables() -> pd.DataFrame | None:
    files = sorted(RAW.glob("snap_counts_*.csv"))
    if not files:
        return None
    frames = []
    for path in files:
        frame = pd.read_csv(
            path,
            usecols=["season", "week", "game_type", "team", "pfr_player_id", "offense_snaps", "defense_snaps"],
        )
        frames.append(frame)
    snaps = pd.concat(frames, ignore_index=True)
    snaps = snaps[snaps["game_type"].eq("REG")]
    snaps["snaps"] = snaps["offense_snaps"].fillna(0) + snaps["defense_snaps"].fillna(0)
    snaps = snaps[snaps["snaps"] > 0]
    return snaps


def snap_return_share(snaps: pd.DataFrame, team: str, season: int, before_week: int) -> float:
    """Share of last year's snaps by players who have already played this season.

    Week 1 has no prior snap this year, so the caller should not treat a 0
    here as evidence of a teardown.
    """
    prior = snaps[(snaps["team"] == team) & (snaps["season"] == season - 1)]
    if prior.empty:
        return np.nan
    totals = prior.groupby("pfr_player_id")["snaps"].sum()
    seen = set(
        snaps[(snaps["team"] == team) & (snaps["season"] == season) & (snaps["week"] < before_week)][
            "pfr_player_id"
        ]
    )
    if not len(totals):
        return np.nan
    return float(totals[totals.index.isin(seen)].sum() / totals.sum())


def primary_qb(games: pd.DataFrame) -> pd.DataFrame:
    home = games[["season", "week", "game_type", "home_team", "home_qb_id"]].rename(
        columns={"home_team": "team", "home_qb_id": "qb"}
    )
    away = games[["season", "week", "game_type", "away_team", "away_qb_id"]].rename(
        columns={"away_team": "team", "away_qb_id": "qb"}
    )
    long = pd.concat([home, away], ignore_index=True)
    long = long[long["game_type"].eq("REG") & long["qb"].notna()]
    long["season"] = long["season"].astype(int)
    rows = []
    for (team, season), group in long.groupby(["team", "season"]):
        rows.append({"team": team, "season": int(season), "primary_qb": group["qb"].mode().iloc[0]})
    return pd.DataFrame(rows)


def qb_same_before(games: pd.DataFrame, primaries: pd.DataFrame, team: str, season: int, before_week: int) -> float:
    """Whether the quarterbacks who have already started match last year's primary.

    Before anyone has played, this follows the coach: a new coach does not
    inherit the old quarterback's rating.
    """
    prior = primaries[(primaries["team"] == team) & (primaries["season"] == season - 1)]
    if prior.empty:
        return 0.0
    last = prior.iloc[0]["primary_qb"]
    home = games[
        (games["season"] == season)
        & (games["week"] < before_week)
        & (games["home_team"] == team)
        & games["home_qb_id"].notna()
    ]["home_qb_id"]
    away = games[
        (games["season"] == season)
        & (games["week"] < before_week)
        & (games["away_team"] == team)
        & games["away_qb_id"].notna()
    ]["away_qb_id"]
    seen = pd.concat([home, away], ignore_index=True)
    if seen.empty:
        return np.nan
    return float((seen == last).mean())


def continuity_for_week(
    coaches: pd.DataFrame,
    games: pd.DataFrame,
    primaries: pd.DataFrame,
    snaps: pd.DataFrame | None,
    team: str,
    season: int,
    week: int,
) -> float:
    row = coaches[(coaches["team"] == team) & (coaches["season"] == season)]
    coach_same = float(row.iloc[0]["coach_same"]) if len(row) else 0.0
    qb = qb_same_before(games, primaries, team, season, week)
    if not np.isfinite(qb):
        qb = coach_same
    if snaps is None or week <= 1:
        snap = coach_same
    else:
        snap = snap_return_share(snaps, team, season, week)
        if not np.isfinite(snap):
            snap = coach_same
    return float(0.45 * coach_same + 0.25 * qb + 0.30 * snap)


def fit_ratings(
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    margin: np.ndarray,
    weights: np.ndarray,
    prior: np.ndarray,
    prior_n: np.ndarray,
    n_iter: int = 12,
) -> tuple[np.ndarray, float]:
    """Opponent-adjusted ratings with a prior toward `prior` (usually 0, or a carried rating)."""
    n_teams = len(prior)
    rating = prior.astype(float).copy()
    hfa = 2.4
    for _ in range(n_iter):
        num = prior * prior_n
        den = prior_n.astype(float).copy()
        obs_home = margin - hfa + rating[away_idx]
        obs_away = -margin + hfa + rating[home_idx]
        np.add.at(num, home_idx, weights * obs_home)
        np.add.at(den, home_idx, weights)
        np.add.at(num, away_idx, weights * obs_away)
        np.add.at(den, away_idx, weights)
        rating = num / np.maximum(den, 1e-6)
        rating -= rating.mean()
        hfa = float(np.average(margin - rating[home_idx] + rating[away_idx], weights=weights))
        hfa = float(np.clip(hfa, HFA_FLOOR, HFA_CEIL))
    return rating, hfa


def _indexes(teams: list[str]) -> dict[str, int]:
    return {team: i for i, team in enumerate(teams)}


def predict_week(
    history: pd.DataFrame,
    upcoming: pd.DataFrame,
    teams: list[str],
    last_rating: dict[str, float],
    continuity: dict[str, float],
    decay: bool,
    test_season: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    index = _indexes(teams)
    hist = history[history["home_team"].isin(index) & history["away_team"].isin(index)]
    if hist.empty:
        mu = np.full(len(upcoming), 2.4)
        return cap_margin(mu, upcoming["week"].to_numpy()), mu, 2.4
    home = hist["home_team"].map(index).to_numpy()
    away = hist["away_team"].map(index).to_numpy()
    margin = hist["margin"].to_numpy(dtype=float)
    if decay:
        age = test_season - hist["season"].to_numpy(dtype=float)
        weights = np.power(0.5, np.maximum(age, 0) / HALF_LIFE)
    else:
        weights = np.ones(len(hist))
    prior = np.zeros(len(teams))
    prior_n = np.full(len(teams), PRIOR_N_REBUILD)
    for team, i in index.items():
        cont = float(continuity.get(team, 0.0))
        prior[i] = cont * MEMORY * float(last_rating.get(team, 0.0))
        prior_n[i] = PRIOR_N_STABLE + (1.0 - cont) * (PRIOR_N_REBUILD - PRIOR_N_STABLE)
    rating, hfa = fit_ratings(home, away, margin, weights, prior, prior_n)
    home_u = upcoming["home_team"].map(index).to_numpy()
    away_u = upcoming["away_team"].map(index).to_numpy()
    mu = hfa + rating[home_u] - rating[away_u]
    capped = cap_margin(mu, upcoming["week"].to_numpy())
    return capped, rating, hfa


def end_of_season_ratings(season_games: pd.DataFrame, teams: list[str], prior: dict[str, float], continuity: dict[str, float]) -> dict[str, float]:
    if season_games.empty:
        return {team: continuity.get(team, 0.0) * MEMORY * prior.get(team, 0.0) for team in teams}
    index = _indexes(teams)
    home = season_games["home_team"].map(index).to_numpy()
    away = season_games["away_team"].map(index).to_numpy()
    margin = season_games["margin"].to_numpy(dtype=float)
    weights = np.ones(len(season_games))
    prior_vec = np.zeros(len(teams))
    prior_n = np.full(len(teams), PRIOR_N_REBUILD)
    for team, i in index.items():
        cont = float(continuity.get(team, 0.0))
        prior_vec[i] = cont * MEMORY * float(prior.get(team, 0.0))
        prior_n[i] = PRIOR_N_STABLE + (1.0 - cont) * (PRIOR_N_REBUILD - PRIOR_N_STABLE)
    rating, _ = fit_ratings(home, away, margin, weights, prior_vec, prior_n)
    return {team: float(rating[i]) for team, i in index.items()}
