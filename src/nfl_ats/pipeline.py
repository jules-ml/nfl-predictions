"""Rebuild data, walk-forward backtest, forward board, and playoff simulation.

Run from a clean checkout:

    pip install -r requirements-train.txt
    python run_backtest.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from nfl_ats.backtest import (
    edge_buckets,
    fit_forward,
    frozen_predict,
    metrics_from_predictions,
    out_of_sample_sigma,
    predict_games,
    walk_forward,
    calibration_table,
)
from nfl_ats.config import (
    EVAL_SEASON,
    FEATURE_LABELS,
    FEATURES,
    FIGS,
    HOLDOUT_SEASON,
    OUT,
    PROCESSED,
    TRAIN_FIRST,
)
from nfl_ats.data import cache_marks, ensure_raw, load_games, load_team_stats, load_teams
from nfl_ats.features import build_modeling_frame, train_test_masks
from nfl_ats.plots import calibration, cumulative_units, fair_vs_close, rmse_bars, shap_bars, tier_bars
from nfl_ats.simulate import simulate_season


KEEP = [
    "game_id",
    "season",
    "week",
    "game_type",
    "gameday",
    "weekday",
    "gametime",
    "away_team",
    "home_team",
    "away_score",
    "home_score",
    "margin",
    "spread_line",
    "home_spread_odds",
    "away_spread_odds",
    "home_moneyline",
    "away_moneyline",
    "location",
    "div_game",
    "neutral",
    "rest_diff",
    "mu_xgb",
    "mu_ridge",
    "sigma_xgb",
    "p_home_win",
    "p_away_win",
    "p_home_cover",
    "p_away_cover",
    "p_home_cover_market",
    "p_home_win_market",
    "edge",
    "bet_side",
    "bet_team",
    "bet_prob",
    "tier",
    "outcome_model",
    "units_model",
    "units_model_flat110",
    "outcome_home",
    "units_home",
    "outcome_fav",
    "units_fav",
    "outcome_ridge",
    "units_ridge",
    "has_spread",
    "played",
    "model_train_n",
]


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _prepare_export(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["gameday"] = pd.to_datetime(out["gameday"]).dt.strftime("%Y-%m-%d")
    cols = [c for c in KEEP if c in out.columns]
    extra = [c for c in out.columns if c.startswith("driver_")]
    return out[cols + extra].sort_values(["gameday", "game_id"]).reset_index(drop=True)


def _assert_market_sign(games: pd.DataFrame) -> None:
    hist = games[
        games["season"].between(TRAIN_FIRST, HOLDOUT_SEASON)
        & games["home_score"].notna()
        & games["spread_line"].notna()
        & games["game_type"].eq("REG")
    ].copy()
    hist["margin"] = hist["home_score"] - hist["away_score"]
    corr = float(hist["margin"].corr(hist["spread_line"]))
    if corr < 0.3:
        raise RuntimeError(f"Spread sign looks wrong. corr(margin, spread_line)={corr:.3f}")
    fav = hist[hist["home_moneyline"].notna() & hist["away_moneyline"].notna() & (hist["home_moneyline"] < hist["away_moneyline"])]
    if fav["spread_line"].median() <= 0:
        raise RuntimeError("Home moneyline favorites do not have a positive spread_line.")
    decided = hist[~np.isclose(hist["margin"] - hist["spread_line"], 0)]
    rate = float((decided["margin"] > decided["spread_line"]).mean())
    print(f"Sign check: corr={corr:.3f}, home-cover rate={rate:.3f} on {len(decided)} games")
    if not 0.45 <= rate <= 0.55:
        raise RuntimeError(f"Home cover rate {rate:.3f} is outside 45–55%. Check the spread convention.")


def _headline(block: dict) -> str:
    all_bets = block["model"]["all"]
    hit = all_bets["hit_rate"]
    lo, hi = all_bets["hit_ci"]
    roi = all_bets["roi"]
    units = all_bets["units"]
    decided = all_bets["decided"]
    rmse_m = block["margin"]["rmse_model"]
    rmse_k = block["margin"]["rmse_market"]
    text = (
        f"Walk-forward on the 2026 regular season through the last completed week "
        f"({decided} decided bets against the closing number): XGBoost covered {hit:.1%} "
        f"(95% Wilson interval {lo:.1%}–{hi:.1%}), ROI {roi:+.1%}, {units:+.1f} units at the posted spread price."
    )
    if hi < 0.5238:
        text += " The entire 95% interval is below the 52.38% break-even at −110."
    elif lo > 0.5238:
        text += " The interval sits above the 52.38% break-even at −110."
    else:
        text += " The interval includes the 52.38% break-even at −110, so the result is not a demonstrated edge."
    if rmse_m + 0.05 < rmse_k:
        text += f" Margin RMSE is {rmse_m:.2f}, better than the closing line's {rmse_k:.2f}."
    else:
        text += (
            f" The closing line remains the better margin forecast "
            f"(RMSE {rmse_k:.2f} versus the model's {rmse_m:.2f})."
        )
    return text


def _book_reading(block: dict, buckets: list[dict]) -> str:
    corr = block["closing_residual"]["corr_edge_vs_residual"]
    slope = block["closing_residual"]["slope_points_per_point_of_edge"]
    rmse_m = block["margin"]["rmse_model"]
    rmse_k = block["margin"]["rmse_market"]
    big = next(b for b in buckets if b["bucket"] == "|edge| >= 3")
    if slope < -0.05:
        direction = (
            "points the wrong way: when the model wants the number moved, the close has been the side that was right"
        )
    elif slope > 0.05:
        direction = "points the same way as the game's miss of the close"
    else:
        direction = "does not line up with how the game misses the close"
    return (
        f"Disagreement with the close {direction} "
        f"(correlation {corr:.3f}, slope {slope:.2f} points of closing residual per point of model edge). "
        f"Model RMSE is {rmse_m:.2f}; the close is {rmse_k:.2f}. "
        f"Mean absolute disagreement is {block['closing_residual']['mean_abs_edge']:.1f} points, which is a large proposed move. "
        f"On the precommitted |edge| ≥ 3 bucket the model went {big['wins']}-{big['losses']} "
        f"({big['hit_rate']:.1%}, n={big['decided']}). "
        "A desk should not shade a posted number toward this fundamental model. "
        "The balanced −110 game holds about 4.55% of handle (10 units kept on 220 units of equal action). "
        "Beating that hold from the outside requires 52.38% at −110. Ticket and handle splits are not in the public feed, "
        "so public-versus-sharp money is not estimated."
    )


def _shap_values(model, frame: pd.DataFrame) -> np.ndarray:
    import shap

    x = frame[FEATURES]
    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(x)
    except Exception as first_error:
        try:
            booster = model.get_booster()
            explainer = shap.TreeExplainer(booster)
            values = explainer.shap_values(x)
        except Exception as second_error:
            raise RuntimeError(f"SHAP failed: {first_error} | {second_error}") from second_error
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[0]
    return values


def _top_drivers(values: np.ndarray, columns: list[str]) -> list[dict]:
    rows = []
    for row in values:
        order = np.argsort(-np.abs(row))[:3]
        item = {}
        for rank, idx in enumerate(order, start=1):
            item[f"driver_{rank}"] = FEATURE_LABELS.get(columns[idx], columns[idx])
            item[f"driver_{rank}_pts"] = float(row[idx])
        rows.append(item)
    return rows


def _attach_proj(standings: pd.DataFrame, remaining: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    exp = {team: 0.0 for team in standings["team"]}
    mkt = {team: 0.0 for team in standings["team"]}
    left = {team: 0 for team in standings["team"]}
    week15_model = {team: 0.0 for team in standings["team"]}
    for row in remaining.itertuples(index=False):
        left[row.home_team] += 1
        left[row.away_team] += 1
        exp[row.home_team] += float(row.p_home_win)
        exp[row.away_team] += float(row.p_away_win)
        if int(row.week) == int(remaining["week"].min()):
            week15_model[row.home_team] += float(row.p_home_win)
            week15_model[row.away_team] += float(row.p_away_win)
            if np.isfinite(row.p_home_win_market):
                mkt[row.home_team] += float(row.p_home_win_market)
                mkt[row.away_team] += 1.0 - float(row.p_home_win_market)
    out = standings.copy()
    out["games_remaining"] = out["team"].map(left)
    out["proj_wins"] = out["wins"] + out["team"].map(exp)
    out["market_wins_posted"] = out["wins"] + out["team"].map(mkt)
    out["model_wins_posted_week"] = out["wins"] + out["team"].map(week15_model)
    meta = teams.rename(columns={"team_abbr": "team"})[
        ["team", "team_name", "team_nick", "team_conf", "team_division", "team_color", "team_color2"]
    ]
    return out.merge(meta, on="team", how="left")


def main(refresh: bool = False) -> None:
    print("Loading nflverse schedules, team EPA, and marks...")
    ensure_raw(refresh=refresh)
    games = load_games()
    stats = load_team_stats()
    teams_raw = load_teams()
    _assert_market_sign(games)
    print(f"Team-game EPA rows: {len(stats):,}. Median plays {stats['off_plays'].median():.0f}.")

    frame = build_modeling_frame(games, stats)
    played = frame["played"] & frame["season"].ge(TRAIN_FIRST)
    ok = float(frame.loc[played, "features_ok"].mean())
    print(f"Feature coverage on played 2022–2026 games: {ok:.3%}")
    if ok < 0.98:
        raise RuntimeError("Too many played games are missing pregame features.")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(PROCESSED / "modeling_frame.parquet", index=False)

    print("Calibrating residual scale on the prior season...")
    sigma_2025_x = out_of_sample_sigma(frame, HOLDOUT_SEASON, "xgb")
    sigma_2025_r = out_of_sample_sigma(frame, HOLDOUT_SEASON, "ridge")
    sigma_2026_x = out_of_sample_sigma(frame, EVAL_SEASON, "xgb")
    sigma_2026_r = out_of_sample_sigma(frame, EVAL_SEASON, "ridge")
    print(f"Sigma XGB 2025={sigma_2025_x:.2f} 2026={sigma_2026_x:.2f}")

    print("Walk-forward 2025 and frozen 2025 holdout...")
    pred_2025_wf = walk_forward(frame, HOLDOUT_SEASON, sigma_2025_x, sigma_2025_r)
    pred_2025_frozen = frozen_predict(frame, HOLDOUT_SEASON - 1, HOLDOUT_SEASON, sigma_2025_x, sigma_2025_r)
    print("Walk-forward 2026...")
    pred_2026 = walk_forward(frame, EVAL_SEASON, sigma_2026_x, sigma_2026_r)

    metrics_2026 = metrics_from_predictions(pred_2026)
    metrics_2025_wf = metrics_from_predictions(pred_2025_wf)
    metrics_2025_fr = metrics_from_predictions(pred_2025_frozen)
    buckets = edge_buckets(pred_2026)

    completed = frame[frame["played"] & frame["season"].eq(EVAL_SEASON) & frame["game_type"].eq("REG")]
    last_week = int(completed["week"].max())
    last_day = pd.to_datetime(completed["gameday"]).max()
    upcoming = frame[frame["season"].eq(EVAL_SEASON) & frame["game_type"].eq("REG") & ~frame["played"]].copy()
    current_week = int(upcoming["week"].min()) if len(upcoming) else last_week

    print(f"Fitting the forward model through 2026 week {last_week}...")
    xgb, ridge, n_train = fit_forward(frame, EVAL_SEASON, last_week)
    forward = predict_games(upcoming, xgb, ridge, sigma_2026_x, sigma_2026_r)
    forward["model_train_n"] = n_train

    # SHAP on the forward model: global sample of the 2026 training window, plus this week.
    train_mask, _ = train_test_masks(frame, EVAL_SEASON, last_week + 1)
    train_x = frame.loc[train_mask].sample(n=min(400, int(train_mask.sum())), random_state=2026)
    print("SHAP...")
    global_shap = _shap_values(xgb, train_x)
    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "label": [FEATURE_LABELS[c] for c in FEATURES],
            "mean_abs_shap": np.abs(global_shap).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    this_week = forward[forward["week"] == current_week].copy()
    local = _shap_values(xgb, this_week)
    drivers = pd.DataFrame(_top_drivers(local, FEATURES))
    this_week = pd.concat([this_week.reset_index(drop=True), drivers], axis=1)
    forward_export = _prepare_export(forward)
    this_export = _prepare_export(this_week)

    # Playoff lookup from current ratings, rest neutralised.
    rates = {}
    for row in forward.itertuples(index=False):
        rates[row.home_team] = (row.home_off, row.home_def, row.home_off_l4, row.home_def_l4)
        rates[row.away_team] = (row.away_off, row.away_def, row.away_off_l4, row.away_def_l4)
    # predict_games output may not keep feature columns. Pull from `forward` before export.
    # `forward` is the scored frame and still has features. Good.

    abbrs = sorted(rates)
    rows = []
    for home in abbrs:
        for away in abbrs:
            if home == away:
                continue
            h = rates[home]
            a = rates[away]
            rows.append(
                {
                    "home_off": h[0],
                    "away_off": a[0],
                    "home_def": h[1],
                    "away_def": a[1],
                    "home_off_l4": h[2],
                    "away_off_l4": a[2],
                    "home_def_l4": h[3],
                    "away_def_l4": a[3],
                    "rest_diff": 0.0,
                    "div_game": 0.0,
                    "neutral": 0.0,
                    "home": home,
                    "away": away,
                }
            )
    pair_x = pd.DataFrame(rows)
    pair_mu = xgb.predict(pair_x[FEATURES])
    lookup = {(h, a): float(mu) for h, a, mu in zip(pair_x["home"], pair_x["away"], pair_mu)}

    team_table = cache_marks(teams_raw, abbrs)
    played_2026 = frame[frame["played"] & frame["season"].eq(EVAL_SEASON) & frame["game_type"].eq("REG")].copy()
    print(f"Simulating {len(forward)} remaining games, 8,000 seasons...")
    sim = simulate_season(team_table, played_2026, forward, lookup, sigma_2026_x)
    standings = _attach_proj(sim["standings_sim"], forward, team_table)

    # Calibration tables for the app and the README.
    cover = pred_2026[pred_2026["has_spread"] & pred_2026["margin"].notna()].copy()
    cover = cover.loc[~np.isclose(cover["margin"] - cover["spread_line"], 0)]
    cal_cover = calibration_table(cover, "p_home_cover", (cover["margin"] > cover["spread_line"]).astype(float))
    su = pred_2026[pred_2026["margin"].notna() & ~np.isclose(pred_2026["margin"], 0)].copy()
    cal_win = calibration_table(su, "p_home_win", (su["margin"] > 0).astype(float))

    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    _prepare_export(pred_2026).to_csv(OUT / "backtest_2026.csv", index=False)
    _prepare_export(pred_2025_wf).to_csv(OUT / "backtest_2025_walkforward.csv", index=False)
    _prepare_export(pred_2025_frozen).to_csv(OUT / "backtest_2025_frozen.csv", index=False)
    forward_export.to_csv(OUT / "remaining_games.csv", index=False)
    this_export.to_csv(OUT / "this_week.csv", index=False)
    standings.sort_values(["team_conf", "team_division", "proj_wins"], ascending=[True, True, False]).to_csv(
        OUT / "standings.csv", index=False
    )
    sim["sb_matchups"].to_csv(OUT / "sb_matchups.csv", index=False)
    sim["seed_probs"].to_csv(OUT / "seed_probs.csv", index=False)
    sim["modal_bracket"].to_csv(OUT / "modal_bracket.csv", index=False)
    importance.to_csv(OUT / "shap_importance.csv", index=False)
    cal_cover.to_csv(OUT / "calibration_2026_cover.csv", index=False)
    cal_win.to_csv(OUT / "calibration_2026_win.csv", index=False)
    team_table.to_csv(OUT / "teams.csv", index=False)

    cumulative_units(pred_2026, FIGS / "cumulative_units_2026.png", "2026 walk-forward cumulative units")
    cumulative_units(pred_2025_frozen, FIGS / "cumulative_units_2025_frozen.png", "2025 frozen-model cumulative units")
    calibration(cal_cover, FIGS / "calibration_2026_cover.png", "2026 calibration, P(home covers)")
    calibration(cal_win, FIGS / "calibration_2026_win.png", "2026 calibration, P(home wins)")
    tier_bars(metrics_2026, FIGS / "tiers_2026.png", "2026 ATS hit rate by precommitted confidence")
    rmse_bars(metrics_2026, FIGS / "rmse_2026.png", "2026 margin error versus the closing line")
    shap_bars(importance, FIGS / "shap_importance.png", "What moves the fair line")
    fair_vs_close(pred_2026, FIGS / "fair_vs_close_2026.png", "Model fair line versus the 2026 close")

    headline = _headline(metrics_2026)
    reading = _book_reading(metrics_2026, buckets)
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "data_through": str(pd.to_datetime(last_day).date()),
        "last_completed_week": last_week,
        "current_week": current_week,
        "primary_model": "xgboost_margin",
        "comparison_models": ["ridge_margin", "closing_line", "always_home", "always_favorite"],
        "breakeven_hit_rate": 110 / 210,
        "hold_balanced_110": 10 / 220,
        "sigma_xgb_2026": sigma_2026_x,
        "sigma_ridge_2026": sigma_2026_r,
        "sigma_xgb_2025": sigma_2025_x,
        "forward_train_n": n_train,
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "headline": headline,
        "clv": {
            "available": False,
            "reason": (
                "nflverse publishes one closing spread per game (Pro Football Reference). "
                "A public opening-line file that can be redistributed and that covers the 2026 season "
                "was not available, so closing-line value versus an earlier number is not estimated. "
                "Betting the close has CLV of zero by construction. The test used instead is whether "
                "the model's disagreement with the close predicts the closing residual."
            ),
        },
        "seasons": {
            "2026_walkforward": metrics_2026,
            "2025_walkforward": metrics_2025_wf,
            "2025_frozen": metrics_2025_fr,
        },
        "edge_buckets_2026": buckets,
        "book_reading": reading,
        "protocol": {
            "train": "2022 through the week before each test week, regular season and playoffs",
            "eval": "2026 regular season, walk-forward, weeks that have been played",
            "holdout": "2025 regular season, both a frozen 2022–2024 model and a walk-forward",
            "features": "Shifted EPA/play and last-four form, rest, division, neutral site. No spread, no same-game stats.",
            "sigma": "Prior-season out-of-sample residual standard deviation. 2026 uses a 2022–2024 model scored on 2025.",
            "prices": "Closing spread odds when posted, otherwise −110. A flat −110 sensitivity is also reported.",
            "tiers": "All games, plus cover probability at least 55%, 58%, and 62%. Cuts were not chosen on 2026.",
            "simulator": (
                "8,000 draws. Remaining regular-season margins use the forward XGBoost mean and the 2026 sigma. "
                "Playoff margins use the same model on current ratings with the higher seed at home and the Super Bowl neutral. "
                "Strength does not update inside the simulation. Tie-breaks are win percentage, head-to-head, "
                "division win percentage for teams in the same division, conference win percentage, point differential, then a coin flip."
            ),
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(_jsonable(payload), indent=2))
    print(headline)
    print(reading)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rebuild the NFL line-desk backtest")
    parser.add_argument("--refresh", action="store_true", help="Re-download nflverse files")
    args = parser.parse_args()
    main(refresh=args.refresh)
