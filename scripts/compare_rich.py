"""Does matchup structure beat a shrunk power rating out of sample?

Selection years are 2024 and 2025. 2026 is not used to choose.
The power rating is the baseline. Extra blocks are added one at a time
to a ridge on top of that rating, then a shallow XGBoost sees all of them.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from nfl_ats.config import OUT, RAW
from nfl_ats.power import cap_margin
from scripts.fit_power import load_reg, run_config, score_bets
from nfl_ats.power import coach_continuity, primary_qb, _snap_tables

PRIOR = 200.0  # plays of league-average prior. Heavy on purpose.


def build_priors(skills: pd.DataFrame) -> pd.DataFrame:
    skills = skills.sort_values(["posteam", "season", "week", "game_id"]).copy()
    skills["off"] = skills["epa"] / skills["plays"]
    skills["pas"] = skills["pass_epa"] / skills["pass_plays"].replace(0, np.nan)
    skills["rus"] = skills["rush_epa"] / skills["rush_plays"].replace(0, np.nan)
    skills["to_rate"] = skills["to"] / skills["plays"]
    rows = []
    for team, group in skills.groupby("posteam"):
        prev = {k: 0.0 for k in ("off", "pas", "rus", "suc", "to")}
        # defense allowed, filled after we have opponent offense; placeholder per game later
        season = None
        sums = {k: 0.0 for k in prev}
        plays = {k: 0.0 for k in prev}
        hist_to = []
        for rec in group.itertuples(index=False):
            if rec.season != season:
                if season is not None and plays["off"]:
                    prev = {k: sums[k] / plays[k] if plays[k] else prev[k] for k in prev}
                season = rec.season
                sums = {k: 0.0 for k in prev}
                plays = {k: 0.0 for k in prev}
                hist_to = []
            def blend(key, value, n):
                return (sums[key] + prev[key] * PRIOR) / (plays[key] + PRIOR) if np.isfinite(value) or True else prev[key]

            off = (sums["off"] + prev["off"] * PRIOR) / (plays["off"] + PRIOR)
            pas = (sums["pas"] + prev["pas"] * PRIOR) / (plays["pas"] + PRIOR)
            rus = (sums["rus"] + prev["rus"] * PRIOR) / (plays["rus"] + PRIOR)
            suc = (sums["suc"] + prev["suc"] * PRIOR) / (plays["suc"] + PRIOR)
            to = (sums["to"] + 0.025 * PRIOR) / (plays["to"] + PRIOR)  # league TO rate ~2.5%
            recent = hist_to[-4:]
            recent_to = float(np.mean(recent)) if recent else to
            rows.append(
                {
                    "game_id": rec.game_id,
                    "team": team,
                    "off_prior": off,
                    "pass_prior": pas,
                    "rush_prior": rus,
                    "suc_prior": suc,
                    "to_prior": to,
                    "to_luck": recent_to - to,
                }
            )
            sums["off"] += rec.epa
            plays["off"] += rec.plays
            if np.isfinite(rec.pass_epa) and rec.pass_plays:
                sums["pas"] += rec.pass_epa
                plays["pas"] += rec.pass_plays
            if np.isfinite(rec.rush_epa) and rec.rush_plays:
                sums["rus"] += rec.rush_epa
                plays["rus"] += rec.rush_plays
            if np.isfinite(rec.success):
                sums["suc"] += rec.success * rec.plays
                plays["suc"] += rec.plays
            sums["to"] += rec.to
            plays["to"] += rec.plays
            hist_to.append(rec.to / rec.plays if rec.plays else 0.0)
    priors = pd.DataFrame(rows)
    # Defense prior is the opponent's offensive prior allowed, shifted the same way:
    # use the defense's own prior of points/epa allowed = opponent offense on past games.
    # We stored offense prior. Defense allowed prior is built by treating opponent epa as the observation.
    return priors


def defense_priors(skills: pd.DataFrame) -> pd.DataFrame:
    """What each defense has allowed, before the current game."""
    allowed = skills.rename(columns={"defteam": "team", "posteam": "opp"})
    allowed = allowed.sort_values(["team", "season", "week", "game_id"])
    rows = []
    for team, group in allowed.groupby("team"):
        prev_off = prev_pass = prev_rush = 0.0
        season = None
        s_off = p_off = s_pass = p_pass = s_rush = p_rush = 0.0
        for rec in group.itertuples(index=False):
            if rec.season != season:
                if season is not None and p_off:
                    prev_off = s_off / p_off
                    prev_pass = s_pass / p_pass if p_pass else prev_pass
                    prev_rush = s_rush / p_rush if p_rush else prev_rush
                season = rec.season
                s_off = p_off = s_pass = p_pass = s_rush = p_rush = 0.0
            rows.append(
                {
                    "game_id": rec.game_id,
                    "team": team,
                    "def_prior": (s_off + prev_off * PRIOR) / (p_off + PRIOR),
                    "def_pass_prior": (s_pass + prev_pass * PRIOR) / (p_pass + PRIOR),
                    "def_rush_prior": (s_rush + prev_rush * PRIOR) / (p_rush + PRIOR),
                }
            )
            s_off += rec.epa
            p_off += rec.plays
            if np.isfinite(rec.pass_epa) and rec.pass_plays:
                s_pass += rec.pass_epa
                p_pass += rec.pass_plays
            if np.isfinite(rec.rush_epa) and rec.rush_plays:
                s_rush += rec.rush_epa
                p_rush += rec.rush_plays
    return pd.DataFrame(rows)


def qb_priors(skills: pd.DataFrame) -> pd.DataFrame:
    """Entering starter is last game's primary passer. Rating excludes the current game."""
    skills = skills.dropna(subset=["qb_id"]).sort_values(["posteam", "season", "week", "game_id"])
    # cumulative by qb
    qb_sum = {}
    qb_n = {}
    qb_cpoe_sum = {}
    rows = []
    last_qb = {}
    for rec in skills.itertuples(index=False):
        starter = last_qb.get(rec.posteam)
        if starter is None:
            epa = 0.0
            cpoe = 0.0
        else:
            n = qb_n.get(starter, 0.0)
            epa = qb_sum.get(starter, 0.0) / n if n else 0.0
            cpoe = qb_cpoe_sum.get(starter, 0.0) / n if n else 0.0
        rows.append({"game_id": rec.game_id, "team": rec.posteam, "qb_epa_prior": epa, "qb_cpoe_prior": cpoe})
        # update the QB who actually played, after the feature is stored
        qid = rec.qb_id
        drop = rec.qb_dropbacks if np.isfinite(rec.qb_dropbacks) else 0.0
        if drop:
            qb_sum[qid] = qb_sum.get(qid, 0.0) + (rec.qb_epa if np.isfinite(rec.qb_epa) else 0.0)
            qb_n[qid] = qb_n.get(qid, 0.0) + drop
            if np.isfinite(rec.qb_cpoe):
                qb_cpoe_sum[qid] = qb_cpoe_sum.get(qid, 0.0) + rec.qb_cpoe * drop
        last_qb[rec.posteam] = qid
    return pd.DataFrame(rows)


def assemble(power: pd.DataFrame, skills: pd.DataFrame) -> pd.DataFrame:
    off = build_priors(skills)
    deff = defense_priors(skills)
    qb = qb_priors(skills)
    base = power.copy()
    for side, team_col in (("home", "home_team"), ("away", "away_team")):
        o = off.rename(columns={"team": team_col})
        d = deff.rename(columns={"team": team_col})
        q = qb.rename(columns={"team": team_col})
        keep_o = ["game_id", team_col, "off_prior", "pass_prior", "rush_prior", "suc_prior", "to_prior", "to_luck"]
        keep_d = ["game_id", team_col, "def_prior", "def_pass_prior", "def_rush_prior"]
        keep_q = ["game_id", team_col, "qb_epa_prior", "qb_cpoe_prior"]
        base = base.merge(o[keep_o], on=["game_id", team_col], how="left", suffixes=("", f"_{side}"))
        base = base.merge(d[keep_d], on=["game_id", team_col], how="left")
        base = base.merge(q[keep_q], on=["game_id", team_col], how="left")
        base = base.rename(
            columns={
                "off_prior": f"{side}_off",
                "pass_prior": f"{side}_pass",
                "rush_prior": f"{side}_rush",
                "suc_prior": f"{side}_suc",
                "to_prior": f"{side}_to",
                "to_luck": f"{side}_toluck",
                "def_prior": f"{side}_def",
                "def_pass_prior": f"{side}_defpass",
                "def_rush_prior": f"{side}_defrush",
                "qb_epa_prior": f"{side}_qb",
                "qb_cpoe_prior": f"{side}_cpoe",
            }
        )
    base["matchup"] = (base["home_off"] - base["away_def"]) - (base["away_off"] - base["home_def"])
    base["pass_matchup"] = (base["home_pass"] - base["away_defpass"]) - (base["away_pass"] - base["home_defpass"])
    base["rush_matchup"] = (base["home_rush"] - base["away_defrush"]) - (base["away_rush"] - base["home_defrush"])
    base["suc_diff"] = base["home_suc"] - base["away_suc"]
    base["qb_diff"] = base["home_qb"] - base["away_qb"]
    base["cpoe_diff"] = base["home_cpoe"] - base["away_cpoe"]
    base["toluck_diff"] = base["home_toluck"] - base["away_toluck"]
    base["power"] = base["mu"]
    return base


BLOCKS = {
    "power": ["power"],
    "power_matchup": ["power", "matchup"],
    "power_pass_rush": ["power", "matchup", "pass_matchup", "rush_matchup"],
    "power_success": ["power", "matchup", "suc_diff"],
    "power_qb": ["power", "matchup", "qb_diff", "cpoe_diff"],
    "power_turnover_luck": ["power", "matchup", "toluck_diff"],
    "power_all": ["power", "matchup", "pass_matchup", "rush_matchup", "suc_diff", "qb_diff", "cpoe_diff", "toluck_diff"],
}


def walk_ridge(frame: pd.DataFrame, cols: list[str], seasons: range) -> pd.DataFrame:
    pieces = []
    use = frame.dropna(subset=cols + ["margin", "spread_line"]).copy()
    for season in seasons:
        for week in sorted(use.loc[use.season == season, "week"].unique()):
            train = use[(use.season < season) | ((use.season == season) & (use.week < week))]
            test = use[(use.season == season) & (use.week == week)]
            if len(train) < 300 or test.empty:
                continue
            model = Ridge(alpha=25.0)
            model.fit(train[cols], train["margin"])
            pred = test.copy()
            pred["mu"] = cap_margin(model.predict(test[cols]), test["week"].to_numpy())
            pieces.append(pred)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def walk_xgb(frame: pd.DataFrame, cols: list[str], seasons: range) -> pd.DataFrame:
    pieces = []
    use = frame.dropna(subset=cols + ["margin", "spread_line"]).copy()
    mono = tuple(1 if c != "toluck_diff" else 0 for c in cols)
    # power and matchup-style features should increase the home margin
    mono = tuple(1 for _ in cols)
    for season in seasons:
        for week in sorted(use.loc[use.season == season, "week"].unique()):
            train = use[(use.season < season) | ((use.season == season) & (use.week < week))].sort_values("gameday")
            test = use[(use.season == season) & (use.week == week)]
            if len(train) < 400 or test.empty:
                continue
            fit = train.iloc[:-180]
            ev = train.iloc[-180:]
            model = XGBRegressor(
                n_estimators=250,
                max_depth=2,
                learning_rate=0.05,
                min_child_weight=40,
                subsample=0.85,
                colsample_bytree=0.9,
                reg_lambda=10.0,
                reg_alpha=2.0,
                monotone_constraints=mono,
                early_stopping_rounds=20,
                n_jobs=2,
                random_state=2026,
            )
            model.fit(fit[cols], fit["margin"], eval_set=[(ev[cols], ev["margin"])], verbose=False)
            pred = test.copy()
            pred["mu"] = cap_margin(model.predict(test[cols]), test["week"].to_numpy())
            pieces.append(pred)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def main() -> None:
    from scripts.fit_power import score_bets as sb

    games = load_reg()
    coaches = coach_continuity(games)
    primaries = primary_qb(games)
    snaps = _snap_tables()
    print("power lines 2024-2025", flush=True)
    power = run_config(games, coaches, primaries, snaps, 3, True, True, range(2024, 2026))
    skills = pd.read_parquet("data/processed/team_skills.parquet")
    frame = assemble(power, skills)
    print("assembled", len(frame), flush=True)
    rows = []
    base = sb(power[power.season.between(2024, 2025)])
    base["name"] = "power_w3_decay_cont"
    rows.append(base)
    print("baseline", round(base["mae_model"], 3), round(base["hit_rate"], 3), flush=True)
    for name, cols in BLOCKS.items():
        if name == "power":
            pred = walk_ridge(frame, cols, range(2024, 2026))
        else:
            pred = walk_ridge(frame, cols, range(2024, 2026))
        stats = sb(pred)
        stats["name"] = "ridge_" + name
        rows.append(stats)
        print(stats["name"], round(stats["mae_model"], 3), "hit", round(stats["hit_rate"], 3), "vs base", round(stats["mae_model"] - base["mae_model"], 3), flush=True)
    xgb = walk_xgb(frame, BLOCKS["power_all"], range(2024, 2026))
    xstats = sb(xgb)
    xstats["name"] = "xgb_all_regularized"
    rows.append(xstats)
    print(xstats["name"], round(xstats["mae_model"], 3), "hit", round(xstats["hit_rate"], 3), flush=True)
    OUTP = OUT / "rich_feature_study.json"
    OUTP.write_text(json.dumps(rows, indent=2, default=float))
    print("wrote", OUTP, flush=True)


if __name__ == "__main__":
    from nfl_ats.power import coach_continuity, primary_qb, _snap_tables
    from scripts.fit_power import load_reg, run_config

    main()
