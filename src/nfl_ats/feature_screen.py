"""Out-of-sample screen for situational features.

Each group is added alone to the baseline and scored on 2024 and 2025
walk-forward games. 2026 is not used to decide. A group is kept only when it
cuts average log loss by at least KEEP_MARGIN. Observed weather is never kept.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from nfl_ats.config import XGB_PARAMS
from nfl_ats.features import train_test_masks
from nfl_ats.metrics import cover_probability, log_loss, win_probability
from nfl_ats.situational import (
    ABLATION_SIGMA,
    ABLATION_TREES,
    CORE_FEATURES,
    GROUPS,
    GROUP_NOTES,
    INELIGIBLE,
    KEEP_MARGIN,
)


def _fit_predict(frame: pd.DataFrame, features: list[str], season: int) -> pd.DataFrame:
    params = dict(XGB_PARAMS)
    params["n_estimators"] = ABLATION_TREES
    weeks = sorted(
        int(w)
        for w in frame.loc[(frame["season"] == season) & frame["game_type"].eq("REG") & frame["played"], "week"].unique()
    )
    pieces = []
    for week in weeks:
        train, test = train_test_masks(frame, season, week)
        if int(test.sum()) == 0 or int(train.sum()) < 200:
            continue
        model = XGBRegressor(**params)
        model.fit(frame.loc[train, features], frame.loc[train, "margin"])
        part = frame.loc[test, ["game_id", "margin", "spread_line"]].copy()
        part["mu"] = model.predict(frame.loc[test, features])
        pieces.append(part)
    if not pieces:
        return pd.DataFrame(columns=["game_id", "margin", "spread_line", "mu"])
    return pd.concat(pieces, ignore_index=True)


def _score(pred: pd.DataFrame) -> dict:
    sigma = ABLATION_SIGMA
    mu = pred["mu"].to_numpy(dtype=float)
    margin = pred["margin"].to_numpy(dtype=float)
    spread = pred["spread_line"].to_numpy(dtype=float)
    su = pred.loc[~np.isclose(margin, 0)].copy()
    y_win = (su["margin"] > 0).astype(float).to_numpy()
    p_win = win_probability(su["mu"].to_numpy(dtype=float), sigma)
    cover = pred.loc[np.isfinite(spread) & ~np.isclose(margin - spread, 0)].copy()
    y_cover = (cover["margin"] > cover["spread_line"]).astype(float).to_numpy()
    p_cover = cover_probability(cover["mu"].to_numpy(dtype=float), sigma, cover["spread_line"].to_numpy(dtype=float))
    return {
        "n_win": int(len(su)),
        "n_cover": int(len(cover)),
        "logloss_win": log_loss(y_win, p_win),
        "logloss_cover": log_loss(y_cover, p_cover),
        "logloss_mean": 0.5 * (log_loss(y_win, p_win) + log_loss(y_cover, p_cover)),
    }


def screen_features(frame: pd.DataFrame, seasons: tuple[int, ...] = (2024, 2025)) -> dict:
    """Return the kept feature list and the full group table. Does not use 2026."""
    baseline = list(CORE_FEATURES)
    pieces = [_fit_predict(frame, baseline, season) for season in seasons]
    base_pred = pd.concat(pieces, ignore_index=True)
    base_score = _score(base_pred)
    rows = []
    for name, cols in GROUPS.items():
        pred = pd.concat([_fit_predict(frame, baseline + cols, season) for season in seasons], ignore_index=True)
        score = _score(pred)
        delta = score["logloss_mean"] - base_score["logloss_mean"]
        eligible = name not in INELIGIBLE
        kept = bool(eligible and delta <= -KEEP_MARGIN)
        rows.append(
            {
                "group": name,
                "features": cols,
                "note": GROUP_NOTES[name],
                "eligible": eligible,
                "delta_logloss": delta,
                "logloss_mean": score["logloss_mean"],
                "logloss_win": score["logloss_win"],
                "logloss_cover": score["logloss_cover"],
                "kept": kept,
            }
        )
    kept_groups = [row for row in rows if row["kept"]]
    final_features = baseline + [col for row in kept_groups for col in row["features"]]
    if kept_groups:
        combo = pd.concat(
            [_fit_predict(frame, final_features, season) for season in seasons],
            ignore_index=True,
        )
        combo_score = _score(combo)
        combo_delta = combo_score["logloss_mean"] - base_score["logloss_mean"]
        if combo_delta > -KEEP_MARGIN:
            # The stack did not earn its place. Keep the single best group if it cleared the bar.
            best = min(kept_groups, key=lambda row: row["delta_logloss"])
            final_features = baseline + best["features"]
            for row in rows:
                row["kept"] = row["group"] == best["group"]
            combo_note = (
                "The combination did not beat the baseline by the required margin, "
                f"so only the best single group ({best['group']}) was kept."
            )
        else:
            combo_note = "The combination of groups that each cleared the bar also cleared it together."
    else:
        combo_score = base_score
        combo_delta = 0.0
        combo_note = "No eligible group cleared the bar. The final model stays on the baseline ratings."

    return {
        "selection_seasons": list(seasons),
        "keep_margin": KEEP_MARGIN,
        "sigma": ABLATION_SIGMA,
        "trees": ABLATION_TREES,
        "baseline_features": baseline,
        "baseline_logloss_mean": base_score["logloss_mean"],
        "baseline_logloss_win": base_score["logloss_win"],
        "baseline_logloss_cover": base_score["logloss_cover"],
        "combination_logloss_mean": combo_score["logloss_mean"],
        "combination_delta": combo_delta,
        "combination_note": combo_note,
        "final_features": final_features,
        "groups": rows,
    }
