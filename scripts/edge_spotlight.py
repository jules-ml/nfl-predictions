"""2026 games where the independent line and the close disagreed.

A game is a hit for the model line when its absolute error versus the final
margin is smaller than the closing line's. That is not closing-line value:
the public schedule has one closing number, so open-to-close movement is
not in this file. The cards are the largest material disagreements the
model won on that rule, shown next to the largest it lost.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from nfl_ats.backtest import fit_xgb
from nfl_ats.config import FEATURE_LABELS, FEATURES, OUT
from nfl_ats.data import ensure_raw, load_games, load_team_stats
from nfl_ats.features import build_modeling_frame, train_test_masks

MATERIAL = 3.0
N_EACH = 3


def _line(home: str, away: str, number: float) -> str:
    if abs(number) < 0.05:
        return "PK"
    if number > 0:
        return f"{home} -{abs(number):.1f}"
    return f"{away} -{abs(number):.1f}"


def _drivers(model, row: pd.Series) -> list[dict]:
    import shap

    x = pd.DataFrame([row[FEATURES]])
    explainer = shap.TreeExplainer(model)
    values = np.asarray(explainer.shap_values(x))
    if values.ndim == 3:
        values = values[0]
    order = np.argsort(-np.abs(values[0]))
    out = []
    for idx in order[:3]:
        pts = float(values[0, idx])
        out.append(
            {
                "feature": FEATURES[idx],
                "label": FEATURE_LABELS.get(FEATURES[idx], FEATURES[idx]),
                "points": pts,
                "toward": "home" if pts >= 0 else "away",
            }
        )
    return out


def main() -> None:
    backtest = pd.read_csv(OUT / "backtest_2026.csv")
    ensure_raw(False)
    frame = build_modeling_frame(load_games(), load_team_stats())
    scored = backtest[backtest["has_spread"] & backtest["margin"].notna()].copy()
    scored["model_ae"] = (scored["margin"] - scored["mu_xgb"]).abs()
    scored["vegas_ae"] = (scored["margin"] - scored["spread_line"]).abs()
    scored["model_closer"] = scored["model_ae"] < scored["vegas_ae"]
    feat = frame[["game_id", *FEATURES]]
    scored = scored.merge(feat, on="game_id", how="left")

    def pack(part: pd.DataFrame, kind: str) -> list[dict]:
        rows = []
        models = {}
        for rec in part.itertuples(index=False):
            key = int(rec.week)
            if key not in models:
                train, _ = train_test_masks(frame, 2026, key)
                models[key] = fit_xgb(frame.loc[train], frame.loc[train, "margin"])
            source = frame.loc[frame["game_id"] == rec.game_id].iloc[0]
            drivers = _drivers(models[key], source)
            rows.append(
                {
                    "kind": kind,
                    "game_id": rec.game_id,
                    "gameday": rec.gameday,
                    "week": int(rec.week),
                    "away_team": rec.away_team,
                    "home_team": rec.home_team,
                    "away_score": None if pd.isna(rec.away_score) else int(rec.away_score),
                    "home_score": None if pd.isna(rec.home_score) else int(rec.home_score),
                    "margin": float(rec.margin),
                    "model_line": float(rec.mu_xgb),
                    "vegas_line": float(rec.spread_line),
                    "model_line_text": _line(rec.home_team, rec.away_team, float(rec.mu_xgb)),
                    "vegas_line_text": _line(rec.home_team, rec.away_team, float(rec.spread_line)),
                    "edge": float(rec.edge),
                    "model_ae": float(rec.model_ae),
                    "vegas_ae": float(rec.vegas_ae),
                    "model_closer": bool(rec.model_closer),
                    "bet_team": rec.bet_team,
                    "outcome": None if pd.isna(rec.outcome_model) else int(rec.outcome_model),
                    "units": float(rec.units_model),
                    "drivers": drivers,
                }
            )
        return rows

    material = scored[scored["edge"].abs() >= MATERIAL]
    wins = material[material["model_closer"]].sort_values("edge", key=lambda s: s.abs(), ascending=False).head(N_EACH)
    misses = material[~material["model_closer"]].sort_values("edge", key=lambda s: s.abs(), ascending=False).head(N_EACH)

    def bucket(part: pd.DataFrame) -> dict:
        decided = part[part["outcome_model"] != 0]
        return {
            "n": int(len(part)),
            "decided": int(len(decided)),
            "hit_rate": float((decided["outcome_model"] == 1).mean()) if len(decided) else None,
            "units": float(part["units_model"].sum()),
            "closer_rate": float(part["model_closer"].mean()) if len(part) else None,
            "mae_model": float(part["model_ae"].mean()) if len(part) else None,
            "mae_vegas": float(part["vegas_ae"].mean()) if len(part) else None,
        }

    payload = {
        "rule": (
            "Material disagreement is an absolute gap of at least 3 points between the model line "
            "and the close. A model win means the model line was closer to the final margin than the close. "
            "The cards are the three largest such wins and the three largest misses. "
            "They are not a screened subset of only the good results."
        ),
        "clv": {
            "available": False,
            "reason": (
                "nflverse records one closing spread. There is no opening number, so closing-line value "
                "and 'the line moved toward the model' cannot be measured. Closer-to-the-margin is the claim these cards make."
            ),
        },
        "overall": bucket(scored),
        "edge_1_5": bucket(scored[scored["edge"].abs() >= 1.5]),
        "edge_3": bucket(material),
        "wins": pack(wins, "closer"),
        "misses": pack(misses, "miss"),
    }
    path = OUT / "edge_spotlight.json"
    path.write_text(json.dumps(payload, indent=2))
    print("closer", round(payload["overall"]["closer_rate"], 3), "of", payload["overall"]["n"])
    print("edge3 hit", payload["edge_3"]["hit_rate"], "closer", payload["edge_3"]["closer_rate"], "n", payload["edge_3"]["n"])
    for row in payload["wins"]:
        print("WIN", row["gameday"], row["away_team"], row["home_team"], row["edge"], row["model_ae"], row["vegas_ae"])
    for row in payload["misses"]:
        print("MISS", row["gameday"], row["away_team"], row["home_team"], row["edge"], row["model_ae"], row["vegas_ae"])


if __name__ == "__main__":
    main()
