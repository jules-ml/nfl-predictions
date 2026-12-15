"""Betting math, probability scores, and interval estimates.

Units are stake-normalized: a loss costs 1 unit, a win at American odds -110
returns 100/110 units, a push returns the stake. ROI is profit divided by
the number of bets, including pushes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from nfl_ats.config import BREAKEVEN, DEFAULT_ODDS


def american_to_implied(odds: float) -> float:
    if odds < 0:
        return (-odds) / ((-odds) + 100.0)
    return 100.0 / (odds + 100.0)


def devig(odds_a: float, odds_b: float) -> tuple[float, float]:
    pa = american_to_implied(odds_a)
    pb = american_to_implied(odds_b)
    total = pa + pb
    return pa / total, pb / total


def profit_per_unit(odds: float, outcome: int) -> float:
    """outcome is 1 (win), -1 (loss), or 0 (push)."""
    if outcome == 0:
        return 0.0
    if outcome < 0:
        return -1.0
    if odds < 0:
        return 100.0 / (-odds)
    return odds / 100.0


def units_from_american(odds: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    odds = np.asarray(odds, dtype=float)
    outcome = np.asarray(outcome, dtype=int)
    out = np.zeros(len(odds), dtype=float)
    win = outcome == 1
    lose = outcome == -1
    neg = odds < 0
    out[win & neg] = 100.0 / (-odds[win & neg])
    out[win & ~neg] = odds[win & ~neg] / 100.0
    out[lose] = -1.0
    return out


def cover_probability(mu: np.ndarray, sigma: float, spread_line: np.ndarray) -> np.ndarray:
    """P(home margin > spread_line). spread_line is home-favored-by, matching nflverse."""
    sigma = max(float(sigma), 1e-3)
    return norm.sf(spread_line, loc=mu, scale=sigma)


def win_probability(mu: np.ndarray, sigma: float) -> np.ndarray:
    """P(home margin > 0). Ties have no mass under the continuous model."""
    sigma = max(float(sigma), 1e-3)
    return norm.sf(0.0, loc=mu, scale=sigma)


def wilson_interval(wins: int, decided: int, z: float = 1.96) -> tuple[float, float]:
    if decided <= 0:
        return (float("nan"), float("nan"))
    phat = wins / decided
    z2 = z * z
    denom = 1.0 + z2 / decided
    center = (phat + z2 / (2 * decided)) / denom
    half = z * np.sqrt((phat * (1 - phat) + z2 / (4 * decided)) / decided) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def grade_spread(margin: np.ndarray, spread_line: np.ndarray, bet_home: np.ndarray, odds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return outcome in {1, -1, 0} and unit profit. Push when margin equals the line."""
    margin = np.asarray(margin, dtype=float)
    spread_line = np.asarray(spread_line, dtype=float)
    bet_home = np.asarray(bet_home, dtype=bool)
    diff = margin - spread_line
    push = np.isclose(diff, 0.0)
    home_covers = diff > 0
    win = np.where(bet_home, home_covers, ~home_covers)
    outcome = np.where(push, 0, np.where(win, 1, -1)).astype(int)
    units = units_from_american(odds, outcome)
    return outcome, units


def summarize_bets(df: pd.DataFrame, outcome_col: str, units_col: str, n_boot: int = 2000, seed: int = 2026) -> dict:
    """Hit rate, ROI, Wilson interval, and a week-block bootstrap of ROI."""
    if df.empty:
        return _empty_summary()
    outcome = df[outcome_col].to_numpy(dtype=int)
    units = df[units_col].to_numpy(dtype=float)
    decided_mask = outcome != 0
    wins = int((outcome == 1).sum())
    losses = int((outcome == -1).sum())
    pushes = int((outcome == 0).sum())
    decided = wins + losses
    n_bets = int(len(df))
    hit = wins / decided if decided else float("nan")
    lo, hi = wilson_interval(wins, decided)
    roi = float(units.sum() / n_bets) if n_bets else float("nan")
    boot_lo, boot_hi = _bootstrap_roi(df, outcome_col, units_col, n_boot=n_boot, seed=seed)
    return {
        "n": n_bets,
        "decided": decided,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "hit_rate": hit,
        "hit_ci": [lo, hi],
        "units": float(units.sum()),
        "roi": roi,
        "roi_ci": [boot_lo, boot_hi],
    }


def _empty_summary() -> dict:
    return {
        "n": 0,
        "decided": 0,
        "wins": 0,
        "losses": 0,
        "pushes": 0,
        "hit_rate": float("nan"),
        "hit_ci": [float("nan"), float("nan")],
        "units": 0.0,
        "roi": float("nan"),
        "roi_ci": [float("nan"), float("nan")],
    }


def _bootstrap_roi(df: pd.DataFrame, outcome_col: str, units_col: str, n_boot: int, seed: int) -> tuple[float, float]:
    if df.empty or "week" not in df.columns:
        return (float("nan"), float("nan"))
    grouped = []
    for _, part in df.groupby("week", sort=True):
        grouped.append(
            (
                part[units_col].to_numpy(dtype=float),
                part[outcome_col].to_numpy(dtype=int),
            )
        )
    n_weeks = len(grouped)
    if n_weeks == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    rois = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        draw = rng.integers(0, n_weeks, size=n_weeks)
        units = np.concatenate([grouped[j][0] for j in draw])
        outcome = np.concatenate([grouped[j][1] for j in draw])
        rois[i] = units.sum() / len(units)
    return float(np.quantile(rois, 0.025)), float(np.quantile(rois, 0.975))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fill_odds(odds: pd.Series) -> np.ndarray:
    values = pd.to_numeric(odds, errors="coerce").to_numpy(dtype=float)
    values = np.where(np.isfinite(values), values, DEFAULT_ODDS)
    return values


def probability_block(y: np.ndarray, p_model: np.ndarray, p_market: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "brier_model": brier_score(y, p_model),
        "brier_market": brier_score(y, p_market),
        "logloss_model": log_loss(y, p_model),
        "logloss_market": log_loss(y, p_market),
    }


def breakeven_hit_rate() -> float:
    return BREAKEVEN
