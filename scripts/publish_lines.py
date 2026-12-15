"""Replace the published 2026 lines with the shrunk power rating.

The rating was chosen on 2023–2025 mean absolute error. It does not use the
closing spread. Richer matchup features were tested separately and did not
beat this baseline out of sample.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nfl_ats.backtest import edge_buckets, metrics_from_predictions
from nfl_ats.config import OUT
from nfl_ats.data import load_teams, cache_marks
from nfl_ats.metrics import cover_probability, devig, grade_spread, win_probability
from nfl_ats.pipeline import _attach_proj, _book_reading, _headline, _prepare_export
from nfl_ats.power import coach_continuity, fit_ratings, primary_qb
from nfl_ats.simulate import simulate_season
from scripts.fit_power import load_reg, run_config, score_bets


def apply_line(frame: pd.DataFrame, mu: np.ndarray, sigma: float) -> pd.DataFrame:
    out = frame.copy()
    out["mu_xgb"] = mu
    out["sigma_xgb"] = sigma
    spread = pd.to_numeric(out["spread_line"], errors="coerce").to_numpy(dtype=float)
    margin = pd.to_numeric(out["margin"], errors="coerce").to_numpy(dtype=float)
    has = np.isfinite(spread)
    played = np.isfinite(margin)
    out["p_home_win"] = win_probability(mu, sigma)
    out["p_away_win"] = 1.0 - out["p_home_win"]
    out["p_home_cover"] = np.where(has, cover_probability(mu, sigma, spread), np.nan)
    out["p_away_cover"] = np.where(has, 1.0 - out["p_home_cover"], np.nan)
    out["edge"] = np.where(has, mu - spread, np.nan)
    bet_home = np.where(has, out["p_home_cover"].to_numpy() >= 0.5, False)
    out["bet_side"] = np.where(~has, "", np.where(bet_home, "home", "away"))
    out["bet_team"] = np.where(out["bet_side"].eq("home"), out["home_team"], np.where(out["bet_side"].eq("away"), out["away_team"], ""))
    out["bet_prob"] = np.where(out["bet_side"].eq("home"), out["p_home_cover"], np.where(out["bet_side"].eq("away"), out["p_away_cover"], np.nan))
    out["has_spread"] = has
    out["played"] = played
    odds_home = pd.to_numeric(out.get("home_spread_odds"), errors="coerce").fillna(-110).to_numpy()
    odds_away = pd.to_numeric(out.get("away_spread_odds"), errors="coerce").fillna(-110).to_numpy()
    odds = np.where(bet_home, odds_home, odds_away)
    outcome = np.full(len(out), np.nan)
    units = np.full(len(out), np.nan)
    scored = has & played
    if scored.any():
        oc, un = grade_spread(margin[scored], spread[scored], bet_home[scored], odds[scored])
        outcome[scored] = oc
        units[scored] = un
    out["outcome_model"] = outcome
    out["units_model"] = units
    out["units_model_flat110"] = units
    # Home, favorite, and a flat 2.4-point home-field line. The last one is stored
    # in the ridge columns so the existing scoreboard has a simple baseline.
    home_oc = np.full(len(out), np.nan)
    home_un = np.full(len(out), np.nan)
    fav_oc = np.full(len(out), np.nan)
    fav_un = np.full(len(out), np.nan)
    hfa_oc = np.full(len(out), np.nan)
    hfa_un = np.full(len(out), np.nan)
    if scored.any():
        hoc, hun = grade_spread(margin[scored], spread[scored], np.ones(scored.sum(), dtype=bool), odds_home[scored])
        home_oc[scored] = hoc
        home_un[scored] = hun
        fav_home = spread > 0
        fav_mask = scored & (spread != 0)
        if fav_mask.any():
            foc, fun = grade_spread(margin[fav_mask], spread[fav_mask], fav_home[fav_mask], np.where(fav_home, odds_home, odds_away)[fav_mask])
            fav_oc[fav_mask] = foc
            fav_un[fav_mask] = fun
        hfa_mu = np.where(out["location"].fillna("").str.lower().eq("neutral"), 0.0, 2.4)
        hfa_home = hfa_mu >= spread
        hoc2, hun2 = grade_spread(margin[scored], spread[scored], hfa_home[scored], np.where(hfa_home, odds_home, odds_away)[scored])
        hfa_oc[scored] = hoc2
        hfa_un[scored] = hun2
        out["mu_ridge"] = hfa_mu
    else:
        out["mu_ridge"] = np.where(out["location"].fillna("").str.lower().eq("neutral"), 0.0, 2.4)
    out["outcome_home"] = home_oc
    out["units_home"] = home_un
    out["outcome_fav"] = fav_oc
    out["units_fav"] = fav_un
    out["outcome_ridge"] = hfa_oc
    out["units_ridge"] = hfa_un
    out["p_home_cover_market"] = 0.5
    win_mkt = []
    for hm, am in zip(pd.to_numeric(out.get("home_moneyline"), errors="coerce"), pd.to_numeric(out.get("away_moneyline"), errors="coerce")):
        if pd.notna(hm) and pd.notna(am) and hm != 0 and am != 0:
            ph, _ = devig(float(hm), float(am))
            win_mkt.append(ph)
        else:
            win_mkt.append(np.nan)
    out["p_home_win_market"] = win_mkt
    return out


def ratings_before(games, season: int, week: int) -> tuple[dict[str, float], float]:
    from nfl_ats.power import _snap_tables, continuity_for_week, fit_ratings

    coaches = coach_continuity(games)
    primaries = primary_qb(games)
    from nfl_ats.power import _snap_tables

    snaps = _snap_tables()
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    index = {t: i for i, t in enumerate(teams)}
    played = games[games["played"]]
    hist = played[((played.season == season) & (played.week < week)) | ((played.season < season) & (played.season >= season - 3))]
    cont = {t: continuity_for_week(coaches, games, primaries, snaps, t, season, week) for t in teams}
    # last season rating with a neutral prior, then continuity scales it
    last_games = played[played.season == season - 1]
    prior_last = np.zeros(len(teams))
    prior_n = np.full(len(teams), 12.0)
    home = last_games["home_team"].map(index).to_numpy()
    away = last_games["away_team"].map(index).to_numpy()
    rating, _ = fit_ratings(home, away, last_games["margin"].to_numpy(dtype=float), np.ones(len(last_games)), prior_last, prior_n)
    last = {t: float(rating[i]) for t, i in index.items()}
    prior = np.array([cont.get(t, 0.0) * 0.6 * last.get(t, 0.0) for t in teams])
    prior_n = np.array([8.0 + (1.0 - cont.get(t, 0.0)) * 10.0 for t in teams])
    home = hist["home_team"].map(index).to_numpy()
    away = hist["away_team"].map(index).to_numpy()
    age = season - hist["season"].to_numpy(dtype=float)
    weights = np.power(0.5, np.maximum(age, 0) / 4.0)
    rating, hfa = fit_ratings(home, away, hist["margin"].to_numpy(dtype=float), weights, prior, prior_n)
    return {t: float(rating[i]) for t, i in index.items()}, hfa


def spotlight(scored: pd.DataFrame) -> dict:
    part = scored[scored["has_spread"] & scored["margin"].notna()].copy()
    part["model_ae"] = (part["margin"] - part["mu_xgb"]).abs()
    part["vegas_ae"] = (part["margin"] - part["spread_line"]).abs()
    part["model_closer"] = part["model_ae"] < part["vegas_ae"]

    def bucket(frame: pd.DataFrame) -> dict:
        decided = frame[frame["outcome_model"] != 0]
        return {
            "n": int(len(frame)),
            "decided": int(len(decided)),
            "hit_rate": float((decided["outcome_model"] == 1).mean()) if len(decided) else None,
            "units": float(frame["units_model"].sum()) if len(frame) else None,
            "closer_rate": float(frame["model_closer"].mean()) if len(frame) else None,
            "mae_model": float(frame["model_ae"].mean()) if len(frame) else None,
            "mae_vegas": float(frame["vegas_ae"].mean()) if len(frame) else None,
        }

    def line(home, away, number):
        if abs(number) < 0.05:
            return "PK"
        return f"{home} -{abs(number):.1f}" if number > 0 else f"{away} -{abs(number):.1f}"

    def pack(frame: pd.DataFrame, kind: str) -> list[dict]:
        rows = []
        for rec in frame.itertuples(index=False):
            rows.append(
                {
                    "kind": kind,
                    "game_id": rec.game_id,
                    "gameday": str(pd.to_datetime(rec.gameday).date()),
                    "week": int(rec.week),
                    "away_team": rec.away_team,
                    "home_team": rec.home_team,
                    "away_score": int(rec.away_score),
                    "home_score": int(rec.home_score),
                    "margin": float(rec.margin),
                    "model_line": float(rec.mu_xgb),
                    "vegas_line": float(rec.spread_line),
                    "model_line_text": line(rec.home_team, rec.away_team, float(rec.mu_xgb)),
                    "vegas_line_text": line(rec.home_team, rec.away_team, float(rec.spread_line)),
                    "edge": float(rec.edge),
                    "model_ae": float(rec.model_ae),
                    "vegas_ae": float(rec.vegas_ae),
                    "model_closer": bool(rec.model_closer),
                    "bet_team": rec.bet_team,
                    "outcome": int(rec.outcome_model) if pd.notna(rec.outcome_model) else None,
                    "units": float(rec.units_model) if pd.notna(rec.units_model) else None,
                    "drivers": [
                        {
                            "feature": "power_rating",
                            "label": "Shrunk point rating, 3-year decay, continuity prior",
                            "points": float(rec.mu_xgb),
                            "toward": "home" if rec.mu_xgb >= 0 else "away",
                        }
                    ],
                }
            )
        return rows

    material = part[part["edge"].abs() >= 3]
    wins = material[material["model_closer"]].assign(abs_edge=lambda d: d.edge.abs()).sort_values("abs_edge", ascending=False).head(3)
    misses = material[~material["model_closer"]].assign(abs_edge=lambda d: d.edge.abs()).sort_values("abs_edge", ascending=False).head(3)
    return {
        "rule": (
            "Material disagreement is an absolute gap of at least 3 points. "
            "A win means the model line was closer to the final margin than the close. "
            "The three largest wins are shown next to the three largest misses."
        ),
        "clv": {
            "available": False,
            "reason": "The public schedule has one closing number, so open-to-close movement is not measurable. These cards are closer-to-the-margin, not closing-line value.",
        },
        "overall": bucket(part),
        "edge_1_5": bucket(part[part["edge"].abs() >= 1.5]),
        "edge_3": bucket(material),
        "wins": pack(wins, "closer"),
        "misses": pack(misses, "miss"),
    }


def main() -> None:
    games = load_reg()
    coaches = coach_continuity(games)
    primaries = primary_qb(games)
    from nfl_ats.power import _snap_tables

    snaps = _snap_tables()
    print("fitting 2025-2026 lines", flush=True)
    lines = run_config(games, coaches, primaries, snaps, 3, True, True, range(2025, 2027))
    y2025 = lines[lines.season == 2025]
    sigma = float(np.std((y2025["margin"] - y2025["mu"]).dropna(), ddof=1))
    print("sigma", round(sigma, 2), flush=True)

    def score_season(season: int) -> pd.DataFrame:
        part = lines[lines.season == season].copy()
        # align to full schedule columns
        base = games[games.season == season].drop(columns=["mu"], errors="ignore")
        part = base.merge(part[["game_id", "mu"]], on="game_id", how="left")
        mu = part["mu"].to_numpy(dtype=float)
        return apply_line(part, mu, sigma)

    pred_2026 = score_season(2026)
    pred_2025 = score_season(2025)
    metrics_2026 = metrics_from_predictions(pred_2026)
    buckets = edge_buckets(pred_2026)
    metrics_path = OUT / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    metrics["primary_model"] = "shrunk_power_rating_w3_decay_continuity"
    metrics["features"] = [
        "opponent_adjusted_points",
        "home_field",
        "coach_qb_snap_continuity",
        "three_year_decay",
    ]
    metrics["seasons"]["2026_walkforward"] = metrics_2026
    metrics["edge_buckets_2026"] = buckets
    metrics["headline"] = _headline(metrics_2026)
    metrics["book_reading"] = _book_reading(metrics_2026, buckets)
    metrics["sigma_xgb_2026"] = sigma
    metrics["model_note"] = (
        "Headline line is a shrunk opponent-adjusted point rating with home field, "
        "a 3-year half-life of 4 seasons, and continuity (coach, quarterback, returning snaps) "
        "scaling how much of last year carries. The closing spread is not an input. "
        "Matchup EPA, pass/rush splits, success rate, QB EPA/CPOE, and turnover luck "
        "were added on top of this rating for 2024–2025 and did not lower MAE."
    )
    metrics_path.write_text(json.dumps(metrics, indent=2, default=float))

    played = pred_2026[pred_2026["played"]]
    upcoming = pred_2026[~pred_2026["played"]].copy()
    _prepare_export(played).to_csv(OUT / "backtest_2026.csv", index=False)
    _prepare_export(pred_2025[pred_2025["played"]]).to_csv(OUT / "backtest_2025_walkforward.csv", index=False)
    current_week = int(upcoming["week"].min())
    this_week = upcoming[upcoming["week"] == current_week]
    _prepare_export(upcoming).to_csv(OUT / "remaining_games.csv", index=False)
    _prepare_export(this_week).to_csv(OUT / "this_week.csv", index=False)
    (OUT / "edge_spotlight.json").write_text(json.dumps(spotlight(played), indent=2))

    ratings, hfa = ratings_before(games, 2026, current_week)
    teams = sorted(ratings)
    lookup = {}
    for home in teams:
        for away in teams:
            if home == away:
                continue
            raw = hfa + ratings[home] - ratings[away]
            lookup[(home, away)] = float(cap_margin(np.array([raw]), np.array([10]))[0])
    current = pd.read_csv(OUT / "teams.csv")
    abbrs = current["team_abbr"].tolist()
    team_table = cache_marks(load_teams(), abbrs)
    played_2026 = games[(games.season == 2026) & games.played & games.game_type.eq("REG")].copy()
    forward = upcoming.copy()
    forward["mu_xgb"] = forward["mu"]
    print("simulating", flush=True)
    sim = simulate_season(team_table, played_2026, forward, lookup, sigma)
    standings = _attach_proj(sim["standings_sim"], forward, team_table)
    standings.sort_values(["team_conf", "team_division", "proj_wins"], ascending=[True, True, False]).to_csv(OUT / "standings.csv", index=False)
    sim["sb_matchups"].to_csv(OUT / "sb_matchups.csv", index=False)
    sim["seed_probs"].to_csv(OUT / "seed_probs.csv", index=False)
    sim["modal_bracket"].to_csv(OUT / "modal_bracket.csv", index=False)
    print(metrics["headline"], flush=True)


if __name__ == "__main__":
    from nfl_ats.power import cap_margin, coach_continuity, fit_ratings, primary_qb

    main()
