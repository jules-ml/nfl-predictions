"""Download and load public nflverse schedules, team-week EPA, and logos."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from nfl_ats.config import (
    GAMES_URL,
    HISTORY_SEASONS,
    LOGOS,
    RAW,
    STATS_URL,
    TEAMS_URL,
    WORDMARKS,
)

UA = "nfl-line-desk/1.0 (academic portfolio; nflverse public data)"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=180) as response, dest.open("wb") as handle:
        handle.write(response.read())


def ensure_raw(refresh: bool = False) -> None:
    """Cache nflverse files under data/raw. Re-download when refresh is set."""
    RAW.mkdir(parents=True, exist_ok=True)
    games = RAW / "games.csv"
    teams = RAW / "teams_colors_logos.csv"
    if refresh or not games.exists():
        _download(GAMES_URL, games)
    if refresh or not teams.exists():
        _download(TEAMS_URL, teams)
    for year in HISTORY_SEASONS:
        dest = RAW / f"stats_team_week_{year}.csv"
        if refresh or not dest.exists():
            _download(STATS_URL.format(year=year), dest)


def load_games() -> pd.DataFrame:
    df = pd.read_csv(RAW / "games.csv", low_memory=False)
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    df["week"] = pd.to_numeric(df["week"], errors="coerce").astype("Int64")
    for col in (
        "home_score",
        "away_score",
        "result",
        "spread_line",
        "home_spread_odds",
        "away_spread_odds",
        "home_moneyline",
        "away_moneyline",
        "home_rest",
        "away_rest",
        "total_line",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["gameday"] = pd.to_datetime(df["gameday"], errors="coerce")
    df = df[df["season"].isin(HISTORY_SEASONS)].copy()
    df = df[df["game_type"].ne("PRE")].copy()
    return df.reset_index(drop=True)


def load_team_stats() -> pd.DataFrame:
    frames = [pd.read_csv(RAW / f"stats_team_week_{year}.csv") for year in HISTORY_SEASONS]
    df = pd.concat(frames, ignore_index=True)
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype(int)
    df["week"] = pd.to_numeric(df["week"], errors="coerce").astype(int)
    for col in (
        "passing_epa",
        "rushing_epa",
        "attempts",
        "sacks_suffered",
        "carries",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    # Scrimmage EPA. Receiving EPA is already inside passing EPA.
    df["off_epa"] = df["passing_epa"] + df["rushing_epa"]
    df["off_plays"] = df["attempts"] + df["sacks_suffered"] + df["carries"]
    df = df[df["off_plays"] > 0].copy()
    keep = [
        "season",
        "week",
        "team",
        "season_type",
        "game_id",
        "opponent_team",
        "off_epa",
        "off_plays",
    ]
    return df[keep].reset_index(drop=True)


def load_teams() -> pd.DataFrame:
    df = pd.read_csv(RAW / "teams_colors_logos.csv")
    df["team_abbr"] = df["team_abbr"].astype(str)
    return df


def cache_marks(teams: pd.DataFrame, abbrs: list[str]) -> pd.DataFrame:
    """Save logo and wordmark PNGs so the app does not depend on a live CDN."""
    LOGOS.mkdir(parents=True, exist_ok=True)
    WORDMARKS.mkdir(parents=True, exist_ok=True)
    rows = []
    want = set(abbrs)
    seen = set()
    for rec in teams.itertuples(index=False):
        abbr = rec.team_abbr
        if abbr not in want or abbr in seen:
            continue
        seen.add(abbr)
        logo_path = LOGOS / f"{abbr}.png"
        word_path = WORDMARKS / f"{abbr}.png"
        if not logo_path.exists() and isinstance(rec.team_logo_espn, str):
            try:
                _download(rec.team_logo_espn, logo_path)
            except Exception:
                logo_path = None
        if not word_path.exists() and isinstance(rec.team_wordmark, str):
            try:
                _download(rec.team_wordmark, word_path)
            except Exception:
                word_path = None
        rows.append(
            {
                "team_abbr": abbr,
                "team_name": rec.team_name,
                "team_nick": rec.team_nick,
                "team_conf": rec.team_conf,
                "team_division": rec.team_division,
                "team_color": rec.team_color,
                "team_color2": rec.team_color2,
                "logo_espn": rec.team_logo_espn,
                "wordmark_url": rec.team_wordmark,
                "logo_file": f"assets/logos/{abbr}.png" if logo_path and Path(logo_path).exists() else "",
                "wordmark_file": (
                    f"assets/wordmarks/{abbr}.png" if word_path and Path(word_path).exists() else ""
                ),
            }
        )
    missing = want - seen
    if missing:
        raise RuntimeError(f"Teams file is missing abbreviations: {sorted(missing)}")
    return pd.DataFrame(rows).sort_values("team_abbr").reset_index(drop=True)
