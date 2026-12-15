"""Walk-forward shrunk power ratings. Prints MAE and ATS, writes model lines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nfl_ats.config import OUT, RAW
from nfl_ats.metrics import grade_spread, wilson_interval
from nfl_ats.power import (
    cap_margin,
    coach_continuity,
    continuity_for_week,
    fit_ratings,
    primary_qb,
    snap_return_share,
)

WINDOWS = (3, 5, 10)
DECAYS = (False, True)


def load_reg() -> pd.DataFrame:
    games = pd.read_csv(RAW / "games.csv")
    games = games[games["game_type"].eq("REG")].copy()
    games["season"] = games["season"].astype(int)
    games["week"] = games["week"].astype(int)
    games["margin"] = pd.to_numeric(games["home_score"], errors="coerce") - pd.to_numeric(games["away_score"], errors="coerce")
    games["spread_line"] = pd.to_numeric(games["spread_line"], errors="coerce")
    games["gameday"] = pd.to_datetime(games["gameday"])
    games["played"] = games["margin"].notna()
    return games.sort_values(["gameday", "game_id"]).reset_index(drop=True)


def score_bets(pred: pd.DataFrame) -> dict:
    part = pred[pred["played"] & pred["spread_line"].notna()].copy()
    part["ae_model"] = (part["margin"] - part["mu"]).abs()
    part["ae_vegas"] = (part["margin"] - part["spread_line"]).abs()
    bet_home = part["mu"] >= part["spread_line"]
    outcome, units = grade_spread(
        part["margin"].to_numpy(),
        part["spread_line"].to_numpy(),
        bet_home.to_numpy(),
        np.full(len(part), -110.0),
    )
    decided = outcome != 0
    wins = int((outcome == 1).sum())
    n = int(decided.sum())
    lo, hi = wilson_interval(wins, n)
    edges = (part["mu"] - part["spread_line"]).abs()
    out = {
        "n": int(len(part)),
        "mae_model": float(part["ae_model"].mean()),
        "mae_vegas": float(part["ae_vegas"].mean()),
        "hit_rate": wins / n if n else None,
        "hit_ci": [lo, hi],
        "decided": n,
        "units": float(units.sum()),
    }
    for thr, key in ((1.5, "e15"), (3.0, "e3")):
        mask = edges.to_numpy() >= thr
        sub_out = outcome[mask]
        sub_dec = sub_out != 0
        sub_n = int(sub_dec.sum())
        sub_wins = int((sub_out == 1).sum())
        out[key] = {
            "n": int(mask.sum()),
            "decided": sub_n,
            "hit_rate": sub_wins / sub_n if sub_n else None,
            "units": float(units[mask].sum()),
        }
    return out


def continuity_map(games, coaches, primaries, snaps, season, week) -> dict[str, float]:
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    return {
        team: continuity_for_week(coaches, games, primaries, snaps, team, season, week)
        for team in teams
        if ((games["home_team"] == team) | (games["away_team"] == team)).any()
    }


def run_config(games, coaches, primaries, snaps, window: int, decay: bool, continuity: bool, seasons: range) -> pd.DataFrame:
    teams = sorted(set(games["home_team"]) | set(games["away_team"]))
    index = {team: i for i, team in enumerate(teams)}
    last = {team: 0.0 for team in teams}
    rows = []
    played = games[games["played"]]
    for season in seasons:
        for week in range(1, 19):
            upcoming = games[(games["season"] == season) & (games["week"] == week)]
            if upcoming.empty:
                continue
            hist = played[
                (
                    ((played["season"] == season) & (played["week"] < week))
                    | ((played["season"] < season) & (played["season"] >= season - window))
                )
            ]
            if continuity:
                cont = {
                    team: continuity_for_week(coaches, games, primaries, snaps, team, season, week)
                    for team in set(upcoming["home_team"]) | set(upcoming["away_team"]) | set(hist["home_team"]) | set(hist["away_team"])
                }
            else:
                cont = {team: 1.0 for team in teams}
            if hist.empty:
                mu = cap_margin(np.full(len(upcoming), 2.4), upcoming["week"].to_numpy())
                hfa = 2.4
                rating = np.zeros(len(teams))
            else:
                home = hist["home_team"].map(index).to_numpy()
                away = hist["away_team"].map(index).to_numpy()
                margin = hist["margin"].to_numpy(dtype=float)
                if decay:
                    age = season - hist["season"].to_numpy(dtype=float)
                    weights = np.power(0.5, np.maximum(age, 0) / 4.0)
                else:
                    weights = np.ones(len(hist))
                prior = np.array([cont.get(t, 0.0) * 0.6 * last.get(t, 0.0) for t in teams])
                prior_n = np.array([8.0 + (1.0 - cont.get(t, 0.0)) * 10.0 for t in teams])
                rating, hfa = fit_ratings(home, away, margin, weights, prior, prior_n)
                raw = hfa + rating[upcoming["home_team"].map(index).to_numpy()] - rating[upcoming["away_team"].map(index).to_numpy()]
                mu = cap_margin(raw, upcoming["week"].to_numpy())
            block = upcoming.copy()
            block["mu"] = mu
            block["hfa"] = hfa
            rows.append(block)
        # end-of-season rating for next year's prior, continuity of week 1 next year applied later
        season_games = played[played["season"] == season]
        if len(season_games):
            home = season_games["home_team"].map(index).to_numpy()
            away = season_games["away_team"].map(index).to_numpy()
            margin = season_games["margin"].to_numpy(dtype=float)
            weights = np.ones(len(season_games))
            prior = np.zeros(len(teams))
            prior_n = np.full(len(teams), 12.0)
            rating, _ = fit_ratings(home, away, margin, weights, prior, prior_n)
            last = {team: float(rating[i]) for team, i in index.items()}
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    games = load_reg()
    coaches = coach_continuity(games)
    primaries = primary_qb(games)
    from nfl_ats.power import _snap_tables

    snaps = _snap_tables()
    print("snaps", None if snaps is None else len(snaps), flush=True)
    # MIA week 1 continuity
    print(
        "MIA 2026 week1 continuity",
        continuity_map(games, coaches, primaries, snaps, 2026, 1).get("MIA"),
        "KC",
        continuity_map(games, coaches, primaries, snaps, 2026, 1).get("KC"),
        flush=True,
    )
    summary = []
    chosen = None
    best_mae = 99.0
    for window in WINDOWS:
        for decay in DECAYS:
            for cont in (False, True):
                pred = run_config(games, coaches, primaries, snaps, window, decay, cont, range(2023, 2026))
                stats = score_bets(pred)
                name = f"w{window}_{'decay' if decay else 'flat'}_{'cont' if cont else 'nocont'}"
                stats["name"] = name
                summary.append(stats)
                print(
                    name,
                    "mae",
                    round(stats["mae_model"], 3),
                    "vegas",
                    round(stats["mae_vegas"], 3),
                    "hit",
                    None if stats["hit_rate"] is None else round(stats["hit_rate"], 3),
                    "ci",
                    [round(x, 3) for x in stats["hit_ci"]],
                    "e3",
                    None if stats["e3"]["hit_rate"] is None else round(stats["e3"]["hit_rate"], 3),
                    flush=True,
                )
                if stats["mae_model"] < best_mae:
                    best_mae = stats["mae_model"]
                    chosen = (name, window, decay, cont)
    print("CHOSEN on 2023-2025", chosen, flush=True)
    name, window, decay, cont = chosen
    pred_2026 = run_config(games, coaches, primaries, snaps, window, decay, cont, range(2026, 2027))
    # also the no-continuity twin for the before/after on week 1
    before = run_config(games, coaches, primaries, snaps, window, decay, False, range(2026, 2027))
    stats_2026 = score_bets(pred_2026)
    print("2026", name, stats_2026, flush=True)
    mia = pred_2026[(pred_2026.season == 2026) & (pred_2026.week == 1) & (pred_2026.away_team == "MIA") & (pred_2026.home_team == "LV")]
    mia_b = before[(before.season == 2026) & (before.week == 1) & (before.away_team == "MIA") & (before.home_team == "LV")]
    print("MIA@LV with continuity", mia[["spread_line", "mu", "margin"]].to_string(index=False), flush=True)
    print("MIA@LV without", mia_b[["spread_line", "mu", "margin"]].to_string(index=False), flush=True)
    out = {
        "chosen": {"name": name, "window": window, "decay": decay, "continuity": cont},
        "selection": [{k: v for k, v in row.items() if k != "hit_ci"} | {"hit_ci": row["hit_ci"]} for row in summary],
        "y2026": stats_2026,
        "mia_week1": {
            "with_continuity": None if mia.empty else float(mia.iloc[0]["mu"]),
            "without_continuity": None if mia_b.empty else float(mia_b.iloc[0]["mu"]),
            "vegas": None if mia.empty else float(mia.iloc[0]["spread_line"]),
            "margin": None if mia.empty else float(mia.iloc[0]["margin"]),
        },
    }
    Path(OUT / "power_study.json").write_text(json.dumps(out, indent=2, default=float))
    pred_2026.to_csv(OUT / "power_2026.csv", index=False)
    print("wrote power_study.json", flush=True)


if __name__ == "__main__":
    main()
