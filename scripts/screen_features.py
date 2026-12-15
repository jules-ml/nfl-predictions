"""Run the 2024–2025 situational screen and write outputs/feature_selection.json."""

from __future__ import annotations

import json
from pathlib import Path

from nfl_ats.data import ensure_raw, load_games, load_team_stats
from nfl_ats.feature_screen import screen_features
from nfl_ats.features import build_modeling_frame


def main() -> None:
    print("building frame", flush=True)
    ensure_raw(False)
    frame = build_modeling_frame(load_games(), load_team_stats())
    rate = float(frame["home_qb_out"].mean() + frame["away_qb_out"].mean())
    print("rows", len(frame), "ok", float(frame["features_ok"].mean()), "qb_out_rate", round(rate, 4), flush=True)
    result = screen_features(frame)
    path = Path("outputs/feature_selection.json")
    path.write_text(json.dumps(result, indent=2))
    print("baseline", round(result["baseline_logloss_mean"], 4), flush=True)
    for row in result["groups"]:
        print(
            f"{row['group']:20} delta {row['delta_logloss']:+.4f} kept {row['kept']}",
            flush=True,
        )
    print("FINAL", result["final_features"], flush=True)
    print(result["combination_note"], flush=True)


if __name__ == "__main__":
    main()
