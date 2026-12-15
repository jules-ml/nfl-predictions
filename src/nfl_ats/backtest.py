"""Walk-forward margin models. The spread is a scoring line, not a feature."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from nfl_ats.config import (
    FEATURES,
    HOLDOUT_SEASON,
    RIDGE_ALPHA,
    TIER_CUTS,
    TRAIN_FIRST,
    XGB_PARAMS,
)
from nfl_ats.features import train_test_masks
from nfl_ats.metrics import (
    cover_probability,
    devig,
    fill_odds,
    grade_spread,
    probability_block,
    summarize_bets,
    win_probability,
)


def fit_xgb(x: pd.DataFrame, y: pd.Series) -> XGBRegressor:
    model = XGBRegressor(**XGB_PARAMS)
    model.fit(x[FEATURES], y)
    return model


def fit_ridge(x: pd.DataFrame, y: pd.Series) -> Pipeline:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=RIDGE_ALPHA)),
        ]
    )
    model.fit(x[FEATURES], y)
    return model


def out_of_sample_sigma(df: pd.DataFrame, cal_season: int, kind: str) -> float:
    """Residual scale from `cal_season`, fit only on earlier seasons.

    For a 2026 test, this is the 2025 residual of a model trained on 2022–2024.
    The evaluation season never enters the scale.
    """
    train = df["played"] & df["features_ok"] & df["margin"].notna() & df["season"].between(TRAIN_FIRST, cal_season - 1)
    cal = df["played"] & df["features_ok"] & df["margin"].notna() & df["season"].eq(cal_season)
    if train.sum() < 200 or cal.sum() < 50:
        raise RuntimeError(f"Not enough rows to calibrate sigma on {cal_season}")
    y_train = df.loc[train, "margin"]
    x_train = df.loc[train]
    if kind == "xgb":
        model = fit_xgb(x_train, y_train)
    elif kind == "ridge":
        model = fit_ridge(x_train, y_train)
    else:
        raise ValueError(kind)
    pred = model.predict(df.loc[cal, FEATURES])
    resid = df.loc[cal, "margin"].to_numpy(dtype=float) - pred
    sigma = float(np.std(resid, ddof=1))
    if not np.isfinite(sigma) or sigma < 5:
        raise RuntimeError(f"Implausible sigma {sigma} for {kind} on {cal_season}")
    return sigma


def _market_probs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Devigged P(home cover) from the spread price and P(home win) from the moneyline."""
    p_cover = np.full(len(frame), 0.5)
    p_win = np.full(len(frame), np.nan)
    for i, row in enumerate(frame.itertuples(index=False)):
        hs = row.home_spread_odds
        as_ = row.away_spread_odds
        if np.isfinite(hs) and np.isfinite(as_) and hs != 0 and as_ != 0:
            p_cover[i], _ = devig(float(hs), float(as_))
        hm = row.home_moneyline
        am = row.away_moneyline
        if np.isfinite(hm) and np.isfinite(am) and hm != 0 and am != 0:
            p_win[i], _ = devig(float(hm), float(am))
    return p_cover, p_win


def _score_frame(frame: pd.DataFrame, mu_x: np.ndarray, mu_r: np.ndarray, sigma_x: float, sigma_r: float) -> pd.DataFrame:
    out = frame.copy()
    out["mu_xgb"] = mu_x
    out["mu_ridge"] = mu_r
    out["sigma_xgb"] = sigma_x
    out["sigma_ridge"] = sigma_r
    spread = out["spread_line"].to_numpy(dtype=float)
    has_spread = np.isfinite(spread)
    out["has_spread"] = has_spread
    out["p_home_win"] = win_probability(mu_x, sigma_x)
    out["p_away_win"] = 1.0 - out["p_home_win"]
    out["p_home_cover"] = np.where(has_spread, cover_probability(mu_x, sigma_x, spread), np.nan)
    out["p_away_cover"] = np.where(has_spread, 1.0 - out["p_home_cover"], np.nan)
    out["p_home_cover_ridge"] = np.where(has_spread, cover_probability(mu_r, sigma_r, spread), np.nan)
    out["edge"] = np.where(has_spread, mu_x - spread, np.nan)
    out["edge_ridge"] = np.where(has_spread, mu_r - spread, np.nan)
    p_mkt_cover, p_mkt_win = _market_probs(out)
    out["p_home_cover_market"] = p_mkt_cover
    out["p_home_win_market"] = p_mkt_win

    bet_home = out["p_home_cover"].to_numpy(dtype=float) >= 0.5
    # If cover prob is missing, do not bet.
    bet_home = np.where(has_spread, bet_home, False)
    out["bet_side"] = np.where(~has_spread, "", np.where(bet_home, "home", "away"))
    out["bet_team"] = np.where(out["bet_side"].eq("home"), out["home_team"], np.where(out["bet_side"].eq("away"), out["away_team"], ""))
    out["bet_prob"] = np.where(out["bet_side"].eq("home"), out["p_home_cover"], np.where(out["bet_side"].eq("away"), out["p_away_cover"], np.nan))
    out["tier"] = [_tier(p) for p in out["bet_prob"]]

    odds_home = fill_odds(out["home_spread_odds"])
    odds_away = fill_odds(out["away_spread_odds"])
    model_odds = np.where(bet_home, odds_home, odds_away)
    margin = out["margin"].to_numpy(dtype=float)
    scored = has_spread & np.isfinite(margin)
    outcome = np.zeros(len(out), dtype=int)
    units = np.zeros(len(out), dtype=float)
    if scored.any():
        oc, un = grade_spread(margin[scored], spread[scored], bet_home[scored], model_odds[scored])
        outcome[scored] = oc
        units[scored] = un
    out["outcome_model"] = np.where(scored, outcome, np.nan)
    out["units_model"] = np.where(scored, units, np.nan)

    # Flat -110 sensitivity, same sides.
    if scored.any():
        flat_odds = np.full(scored.sum(), -110.0)
        _, flat_units = grade_spread(margin[scored], spread[scored], bet_home[scored], flat_odds)
        full_flat = np.full(len(out), np.nan)
        full_flat[scored] = flat_units
        out["units_model_flat110"] = full_flat
    else:
        out["units_model_flat110"] = np.nan

    # Always home.
    home_outcome = np.zeros(len(out), dtype=int)
    home_units = np.zeros(len(out), dtype=float)
    if scored.any():
        oc, un = grade_spread(margin[scored], spread[scored], np.ones(scored.sum(), dtype=bool), odds_home[scored])
        home_outcome[scored] = oc
        home_units[scored] = un
    out["outcome_home"] = np.where(scored, home_outcome, np.nan)
    out["units_home"] = np.where(scored, home_units, np.nan)

    # Favorite. Pick'ems are not bets.
    fav_home = spread > 0
    fav_bet = has_spread & (spread != 0) & np.isfinite(margin)
    fav_odds = np.where(fav_home, odds_home, odds_away)
    fav_outcome = np.zeros(len(out), dtype=int)
    fav_units = np.zeros(len(out), dtype=float)
    if fav_bet.any():
        oc, un = grade_spread(margin[fav_bet], spread[fav_bet], fav_home[fav_bet], fav_odds[fav_bet])
        fav_outcome[fav_bet] = oc
        fav_units[fav_bet] = un
    out["outcome_fav"] = np.where(fav_bet, fav_outcome, np.nan)
    out["units_fav"] = np.where(fav_bet, fav_units, np.nan)

    ridge_home = out["edge_ridge"].to_numpy(dtype=float) >= 0
    ridge_home = np.where(has_spread, ridge_home, False)
    ridge_odds = np.where(ridge_home, odds_home, odds_away)
    ridge_outcome = np.zeros(len(out), dtype=int)
    ridge_units = np.zeros(len(out), dtype=float)
    if scored.any():
        oc, un = grade_spread(margin[scored], spread[scored], ridge_home[scored], ridge_odds[scored])
        ridge_outcome[scored] = oc
        ridge_units[scored] = un
    out["outcome_ridge"] = np.where(scored, ridge_outcome, np.nan)
    out["units_ridge"] = np.where(scored, ridge_units, np.nan)
    out["bet_side_ridge"] = np.where(~has_spread, "", np.where(ridge_home, "home", "away"))
    return out


def _tier(prob: float) -> str:
    if prob is None or not np.isfinite(prob):
        return ""
    if prob >= TIER_CUTS[2]:
        return "strong"
    if prob >= TIER_CUTS[1]:
        return "play"
    if prob >= TIER_CUTS[0]:
        return "lean"
    return "pass"


def walk_forward(df: pd.DataFrame, season: int, sigma_x: float, sigma_r: float) -> pd.DataFrame:
    """Retrain before each regular-season week. Test rows are that week only."""
    weeks = sorted(int(w) for w in df.loc[(df["season"] == season) & df["game_type"].eq("REG") & df["played"], "week"].unique())
    pieces = []
    for week in weeks:
        train, test = train_test_masks(df, season, week)
        if test.sum() == 0 or train.sum() < 200:
            continue
        y = df.loc[train, "margin"]
        xgb = fit_xgb(df.loc[train], y)
        ridge = fit_ridge(df.loc[train], y)
        test_x = df.loc[test, FEATURES]
        mu_x = xgb.predict(test_x)
        mu_r = ridge.predict(test_x)
        scored = _score_frame(df.loc[test].copy(), mu_x, mu_r, sigma_x, sigma_r)
        scored["model_train_n"] = int(train.sum())
        pieces.append(scored)
    if not pieces:
        raise RuntimeError(f"No walk-forward rows for {season}")
    return pd.concat(pieces, ignore_index=True)


def frozen_predict(df: pd.DataFrame, train_through: int, test_season: int, sigma_x: float, sigma_r: float) -> pd.DataFrame:
    """One model fit on seasons train_first..train_through, scored on a full season."""
    train = df["played"] & df["features_ok"] & df["margin"].notna() & df["season"].between(TRAIN_FIRST, train_through)
    test = df["played"] & df["features_ok"] & df["margin"].notna() & df["season"].eq(test_season) & df["game_type"].eq("REG")
    y = df.loc[train, "margin"]
    xgb = fit_xgb(df.loc[train], y)
    ridge = fit_ridge(df.loc[train], y)
    mu_x = xgb.predict(df.loc[test, FEATURES])
    mu_r = ridge.predict(df.loc[test, FEATURES])
    scored = _score_frame(df.loc[test].copy(), mu_x, mu_r, sigma_x, sigma_r)
    scored["model_train_n"] = int(train.sum())
    return scored


def fit_forward(df: pd.DataFrame, through_season: int, through_week: int) -> tuple[XGBRegressor, Pipeline, int]:
    """Desk model used for upcoming games: every completed game before the next week."""
    train, _ = train_test_masks(df, through_season, through_week + 1)
    # train_test_masks with week+1 includes the last completed week and excludes anything later.
    y = df.loc[train, "margin"]
    return fit_xgb(df.loc[train], y), fit_ridge(df.loc[train], y), int(train.sum())


def predict_games(df: pd.DataFrame, model: XGBRegressor, ridge: Pipeline, sigma_x: float, sigma_r: float) -> pd.DataFrame:
    mu_x = model.predict(df[FEATURES])
    mu_r = ridge.predict(df[FEATURES])
    return _score_frame(df.copy(), mu_x, mu_r, sigma_x, sigma_r)


def metrics_from_predictions(pred: pd.DataFrame) -> dict:
    scored = pred[pred["has_spread"] & pred["margin"].notna()].copy()
    for col in ("outcome_model", "outcome_home", "outcome_ridge"):
        scored[col] = scored[col].astype(int)
    scored["outcome_fav"] = scored["outcome_fav"]
    fav = scored[scored["outcome_fav"].notna()].copy()
    fav["outcome_fav"] = fav["outcome_fav"].astype(int)

    def _tier_slice(label: str, part: pd.DataFrame) -> dict:
        summary = summarize_bets(part, "outcome_model", "units_model")
        flat = summarize_bets(part, "outcome_model", "units_model_flat110")
        summary["flat_110_roi"] = flat["roi"]
        summary["flat_110_units"] = flat["units"]
        summary["tier"] = label
        return summary

    model = {
        "all": _tier_slice("all", scored),
        "p55": _tier_slice("p55", scored[scored["bet_prob"] >= 0.55]),
        "p58": _tier_slice("p58", scored[scored["bet_prob"] >= 0.58]),
        "p62": _tier_slice("p62", scored[scored["bet_prob"] >= 0.62]),
    }
    baselines = {
        "home": summarize_bets(scored, "outcome_home", "units_home"),
        "favorite": summarize_bets(fav, "outcome_fav", "units_fav") if len(fav) else summarize_bets(fav, "outcome_fav", "units_fav"),
        "ridge": summarize_bets(scored, "outcome_ridge", "units_ridge"),
    }

    # Cover probability scores, pushes removed.
    cover_diff = scored["margin"] - scored["spread_line"]
    decided_cover = scored.loc[~np.isclose(cover_diff, 0)].copy()
    y_cover = (decided_cover["margin"] > decided_cover["spread_line"]).astype(float).to_numpy()
    cover_probs = probability_block(
        y_cover,
        decided_cover["p_home_cover"].to_numpy(dtype=float),
        decided_cover["p_home_cover_market"].to_numpy(dtype=float),
    )
    # Straight-up, ties removed.
    su = pred[pred["margin"].notna() & ~np.isclose(pred["margin"], 0) & pred["p_home_win_market"].notna()].copy()
    y_win = (su["margin"] > 0).astype(float).to_numpy()
    win_probs = probability_block(
        y_win,
        su["p_home_win"].to_numpy(dtype=float),
        su["p_home_win_market"].to_numpy(dtype=float),
    )
    # Constant home-rate baseline on the same games.
    # Use the prediction file's own base rate only as a reference, not as a feature.
    p_const = np.full(len(su), float(y_win.mean()) if len(su) else 0.5)
    from nfl_ats.metrics import brier_score, log_loss

    win_probs["brier_home_rate"] = brier_score(y_win, p_const) if len(su) else float("nan")
    win_probs["logloss_home_rate"] = log_loss(y_win, p_const) if len(su) else float("nan")

    margin = scored["margin"].to_numpy(dtype=float)
    rmse = {
        "n": int(len(scored)),
        "rmse_model": float(np.sqrt(np.mean((margin - scored["mu_xgb"]) ** 2))),
        "rmse_ridge": float(np.sqrt(np.mean((margin - scored["mu_ridge"]) ** 2))),
        "rmse_market": float(np.sqrt(np.mean((margin - scored["spread_line"]) ** 2))),
        "mae_model": float(np.mean(np.abs(margin - scored["mu_xgb"]))),
        "mae_ridge": float(np.mean(np.abs(margin - scored["mu_ridge"]))),
        "mae_market": float(np.mean(np.abs(margin - scored["spread_line"]))),
    }
    edge = scored["edge"].to_numpy(dtype=float)
    residual = (scored["margin"] - scored["spread_line"]).to_numpy(dtype=float)
    if len(scored) > 5 and np.std(edge) > 0:
        corr = float(np.corrcoef(edge, residual)[0, 1])
        slope = float(np.polyfit(edge, residual, 1)[0])
    else:
        corr, slope = float("nan"), float("nan")

    return {
        "n_games": int(len(pred)),
        "n_with_spread": int(scored.shape[0]),
        "model": model,
        "baselines": baselines,
        "cover": cover_probs,
        "win": win_probs,
        "margin": rmse,
        "closing_residual": {
            "corr_edge_vs_residual": corr,
            "slope_points_per_point_of_edge": slope,
            "mean_abs_edge": float(np.mean(np.abs(edge))) if len(edge) else float("nan"),
        },
    }


def edge_buckets(pred: pd.DataFrame) -> list[dict]:
    """Precommitted disagreement buckets. Not searched to maximize 2026 ROI."""
    scored = pred[pred["has_spread"] & pred["margin"].notna()].copy()
    scored["outcome_model"] = scored["outcome_model"].astype(int)
    rows = []
    for name, mask in (
        ("|edge| < 1.5", scored["edge"].abs() < 1.5),
        ("|edge| >= 1.5", scored["edge"].abs() >= 1.5),
        ("|edge| >= 3", scored["edge"].abs() >= 3),
    ):
        part = scored.loc[mask]
        summary = summarize_bets(part, "outcome_model", "units_model")
        summary["bucket"] = name
        rows.append(summary)
    return rows


def calibration_table(pred: pd.DataFrame, prob_col: str, y: pd.Series, bins: int = 8) -> pd.DataFrame:
    frame = pd.DataFrame({"p": pred[prob_col].to_numpy(dtype=float), "y": y.to_numpy(dtype=float)})
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame.empty:
        return pd.DataFrame(columns=["bin_left", "bin_right", "n", "p_mean", "y_rate"])
    frame["bin"] = pd.qcut(frame["p"], q=min(bins, max(2, frame["p"].nunique())), duplicates="drop")
    rows = []
    for interval, part in frame.groupby("bin", observed=True):
        rows.append(
            {
                "bin_left": float(interval.left),
                "bin_right": float(interval.right),
                "n": int(len(part)),
                "p_mean": float(part["p"].mean()),
                "y_rate": float(part["y"].mean()),
            }
        )
    return pd.DataFrame(rows)


def holdout_season() -> int:
    return HOLDOUT_SEASON
