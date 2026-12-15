"""Pregame situation and environment.

Observed temperature and wind are an upper bound, not a forecast. They are
tested and then kept out of the final model: no free historical forecast feed
is used here. Dome, surface, rest, travel, time zone, primetime, altitude,
division, neutral site, and a key-number indicator are knowable from the
schedule. Quarterback availability uses the injury report dated on or before
the game, matched to the quarterback who started the previous game.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_ats.config import RAW

# Home stadium: latitude, longitude, hours from UTC.
HOME_SITE = {
    "ARI": (33.527, -112.262, -7),
    "ATL": (33.755, -84.401, -5),
    "BAL": (39.278, -76.623, -5),
    "BUF": (42.774, -78.787, -5),
    "CAR": (35.226, -80.853, -5),
    "CHI": (41.862, -87.617, -6),
    "CIN": (39.095, -84.516, -5),
    "CLE": (41.506, -81.699, -5),
    "DAL": (32.748, -97.093, -6),
    "DEN": (39.744, -105.020, -7),
    "DET": (42.340, -83.046, -5),
    "GB": (44.501, -88.062, -6),
    "HOU": (29.685, -95.411, -6),
    "IND": (39.760, -86.164, -5),
    "JAX": (30.324, -81.637, -5),
    "KC": (39.049, -94.484, -6),
    "LA": (33.953, -118.339, -8),
    "LAC": (33.953, -118.339, -8),
    "LV": (36.091, -115.183, -8),
    "MIA": (25.958, -80.239, -5),
    "MIN": (44.974, -93.258, -6),
    "NE": (42.091, -71.264, -5),
    "NO": (29.951, -90.081, -6),
    "NYG": (40.814, -74.074, -5),
    "NYJ": (40.814, -74.074, -5),
    "PHI": (39.901, -75.168, -5),
    "PIT": (40.447, -80.016, -5),
    "SEA": (47.595, -122.332, -8),
    "SF": (37.403, -121.970, -8),
    "TB": (27.976, -82.503, -5),
    "TEN": (36.166, -86.771, -6),
    "WAS": (38.908, -76.864, -5),
}

# Neutral venues that are not an NFL home. Altitude is feet above sea level.
NEUTRAL_SITE = {
    "tottenham stadium": (51.604, -0.066, 0, 40),
    "tottenham hotspur stadium": (51.604, -0.066, 0, 40),
    "wembley stadium": (51.556, -0.279, 0, 160),
    "allianz arena": (48.219, 11.625, 1, 1700),
    "deutsche bank park": (50.068, 8.645, 1, 430),
    "azteca stadium": (19.303, -99.150, -6, 7270),
    "arena corinthians": (-23.545, -46.474, -3, 2500),
}

# Improvement required on 2024–2025, in log-loss points, before a group is kept.
# Chosen before looking at 2026.
KEEP_MARGIN = 0.002
ABLATION_SIGMA = 13.5
ABLATION_TREES = 80

# Observed weather is reported and not eligible for the final model.
INELIGIBLE = {"weather_observed"}


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    radius = 3958.8
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dphi = np.radians(np.asarray(lat2) - np.asarray(lat1))
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def is_key_number(spread: float) -> float:
    """1 if the close sits on 3 or 7, including the half-point either side."""
    if spread is None or (isinstance(spread, float) and not np.isfinite(spread)):
        return 0.0
    absolute = abs(float(spread))
    return float(any(abs(absolute - key) <= 0.5 for key in (3.0, 7.0)))


def _site(row: pd.Series) -> tuple[float, float, float, float]:
    neutral = str(row.get("location", "")).lower() == "neutral"
    stadium = str(row.get("stadium", "")).lower()
    if neutral and stadium in NEUTRAL_SITE:
        lat, lon, tz, alt = NEUTRAL_SITE[stadium]
        return lat, lon, tz, alt
    home = row.get("home_team")
    lat, lon, tz = HOME_SITE.get(home, (39.0, -98.0, -6))
    altitude = 5280.0 if home == "DEN" and not neutral else 0.0
    if neutral and stadium in NEUTRAL_SITE:
        altitude = NEUTRAL_SITE[stadium][3]
    return lat, lon, tz, altitude


def _primetime(weekday: str, gametime: str) -> float:
    day = str(weekday).lower()
    if day in {"monday", "thursday", "friday", "saturday", "wednesday"}:
        return 1.0
    hour = 12
    if isinstance(gametime, str) and ":" in gametime:
        try:
            hour = int(gametime.split(":")[0])
        except ValueError:
            hour = 12
    return float(day == "sunday" and hour >= 19)


def load_injuries() -> pd.DataFrame:
    files = sorted(RAW.glob("injuries_*.csv"))
    if not files:
        return pd.DataFrame(columns=["season", "week", "team", "gsis_id", "report_status", "date_modified"])
    frames = []
    for path in files:
        header = pd.read_csv(path, nrows=0).columns
        usecols = [c for c in ["season", "week", "team", "gsis_id", "position", "report_status", "date_modified"] if c in header]
        frame = pd.read_csv(path, usecols=usecols)
        if "date_modified" not in frame.columns:
            frame["date_modified"] = pd.NaT
        frames.append(frame)
    injuries = pd.concat(frames, ignore_index=True)
    injuries["date_modified"] = pd.to_datetime(injuries["date_modified"], utc=True, errors="coerce")
    injuries = injuries[injuries["position"].astype(str).str.upper().eq("QB")]
    injuries = injuries[injuries["report_status"].astype(str).str.lower().eq("out")]
    return injuries


def _previous_starter(games: pd.DataFrame) -> pd.DataFrame:
    """Quarterback who started the previous game, for each team-game.

    Week 1 uses the last starter of the previous season. The current game's
    quarterback is not used, because the schedule records who actually played.
    """
    home = games[["game_id", "season", "week", "gameday", "home_team", "home_qb_id"]].rename(
        columns={"home_team": "team", "home_qb_id": "qb_id"}
    )
    away = games[["game_id", "season", "week", "gameday", "away_team", "away_qb_id"]].rename(
        columns={"away_team": "team", "away_qb_id": "qb_id"}
    )
    long = pd.concat([home, away], ignore_index=True)
    long["gameday"] = pd.to_datetime(long["gameday"], errors="coerce")
    long = long.sort_values(["team", "gameday", "game_id"])
    long["prev_qb_id"] = long.groupby("team")["qb_id"].shift(1)
    return long[["game_id", "team", "prev_qb_id"]]


def _qb_out_flags(games: pd.DataFrame, injuries: pd.DataFrame) -> pd.DataFrame:
    starters = _previous_starter(games)
    if injuries.empty:
        starters["qb_out"] = 0.0
        return starters
    injuries = injuries.copy()
    injuries["gameday_report"] = injuries["date_modified"].dt.tz_convert(None).dt.normalize()
    merged = starters.merge(
        games[["game_id", "gameday"]].drop_duplicates(),
        on="game_id",
        how="left",
    )
    merged["gameday"] = pd.to_datetime(merged["gameday"], errors="coerce").dt.normalize()
    # Attach the team-week from the game, then keep reports dated on or before kickoff.
    meta = pd.concat(
        [
            games[["game_id", "season", "week", "home_team"]].rename(columns={"home_team": "team"}),
            games[["game_id", "season", "week", "away_team"]].rename(columns={"away_team": "team"}),
        ],
        ignore_index=True,
    )
    merged = merged.merge(meta, on=["game_id", "team"], how="left")
    reports = injuries.rename(columns={"gsis_id": "prev_qb_id"}).copy()
    reports["reported"] = 1.0
    joined = merged.merge(
        reports[["season", "week", "team", "prev_qb_id", "gameday_report", "reported"]],
        on=["season", "week", "team", "prev_qb_id"],
        how="left",
    )
    # A missing timestamp means the weekly file has no clock. A missing row is not an Out.
    dated = joined["gameday_report"].notna()
    on_time = (~dated) | (joined["gameday_report"] <= joined["gameday"])
    joined["in_time"] = joined["reported"].eq(1) & on_time
    flags = joined.groupby(["game_id", "team"], as_index=False)["in_time"].any()
    flags["qb_out"] = flags["in_time"].astype(float)
    return flags[["game_id", "team", "qb_out"]]


def add_situational(games: pd.DataFrame, injuries: pd.DataFrame | None = None) -> pd.DataFrame:
    """Columns a bettor can know from the schedule, plus a pregame QB-out flag."""
    frame = games.copy()
    if injuries is None:
        injuries = load_injuries()
    roof = frame.get("roof", pd.Series("", index=frame.index)).fillna("").str.lower()
    surface = frame.get("surface", pd.Series("", index=frame.index)).fillna("").str.lower()
    frame["is_dome"] = roof.eq("dome").astype(float)
    frame["is_turf"] = surface.str.contains("turf").astype(float)
    frame["surface_known"] = surface.ne("").astype(float)

    sites = frame.apply(_site, axis=1, result_type="expand")
    sites.columns = ["site_lat", "site_lon", "site_tz", "altitude_ft"]
    frame = pd.concat([frame, sites], axis=1)
    home_geo = frame["home_team"].map(HOME_SITE)
    away_geo = frame["away_team"].map(HOME_SITE)
    frame["home_lat"] = home_geo.map(lambda x: x[0] if isinstance(x, tuple) else np.nan)
    frame["home_lon"] = home_geo.map(lambda x: x[1] if isinstance(x, tuple) else np.nan)
    frame["home_tz"] = home_geo.map(lambda x: x[2] if isinstance(x, tuple) else np.nan)
    frame["away_lat"] = away_geo.map(lambda x: x[0] if isinstance(x, tuple) else np.nan)
    frame["away_lon"] = away_geo.map(lambda x: x[1] if isinstance(x, tuple) else np.nan)
    frame["away_tz"] = away_geo.map(lambda x: x[2] if isinstance(x, tuple) else np.nan)
    neutral = frame["location"].fillna("").str.lower().eq("neutral")
    frame["home_travel_miles"] = np.where(
        neutral,
        haversine_miles(frame["home_lat"], frame["home_lon"], frame["site_lat"], frame["site_lon"]),
        0.0,
    )
    frame["away_travel_miles"] = haversine_miles(
        frame["away_lat"], frame["away_lon"], frame["site_lat"], frame["site_lon"]
    )
    frame["tz_shift"] = frame["site_tz"] - frame["away_tz"]
    frame["is_primetime"] = [
        _primetime(day, clock) for day, clock in zip(frame.get("weekday", ""), frame.get("gametime", ""))
    ]
    frame["high_altitude"] = (frame["altitude_ft"] >= 5000).astype(float)
    rest_h = pd.to_numeric(frame["home_rest"], errors="coerce").fillna(7)
    rest_a = pd.to_numeric(frame["away_rest"], errors="coerce").fillna(7)
    frame["short_home"] = (rest_h <= 6).astype(float)
    frame["short_away"] = (rest_a <= 6).astype(float)
    frame["bye_home"] = (rest_h >= 13).astype(float)
    frame["bye_away"] = (rest_a >= 13).astype(float)
    spread = pd.to_numeric(frame["spread_line"], errors="coerce")
    frame["key_number"] = [is_key_number(value) if np.isfinite(value) else 0.0 for value in spread]
    temp = pd.to_numeric(frame.get("temp"), errors="coerce")
    wind = pd.to_numeric(frame.get("wind"), errors="coerce")
    outdoor = ~roof.isin(["dome", "closed"])
    frame["temp_observed"] = np.where(outdoor, temp.fillna(60), 70)
    frame["wind_observed"] = np.where(outdoor, wind.fillna(0), 0)
    frame["weather_missing"] = (outdoor & temp.isna()).astype(float)

    flags = _qb_out_flags(frame, injuries)
    home_flags = flags.rename(columns={"team": "home_team", "qb_out": "home_qb_out"})
    away_flags = flags.rename(columns={"team": "away_team", "qb_out": "away_qb_out"})
    frame = frame.merge(home_flags, on=["game_id", "home_team"], how="left")
    frame = frame.merge(away_flags, on=["game_id", "away_team"], how="left")
    frame["home_qb_out"] = frame["home_qb_out"].fillna(0)
    frame["away_qb_out"] = frame["away_qb_out"].fillna(0)
    return frame


# The only columns that start in the model. Everything else has to earn its way in.
CORE_FEATURES = ["home_off", "away_off", "home_def", "away_def"]

GROUPS = {
    "recent_form": ["home_off_l4", "away_off_l4", "home_def_l4", "away_def_l4"],
    "rest_diff": ["rest_diff"],
    "division": ["div_game"],
    "neutral_site": ["neutral"],
    "dome_surface": ["is_dome", "is_turf", "surface_known"],
    "rest_calendar": ["short_home", "short_away", "bye_home", "bye_away"],
    "travel": ["home_travel_miles", "away_travel_miles", "tz_shift"],
    "primetime": ["is_primetime"],
    "altitude": ["high_altitude"],
    "key_number": ["key_number"],
    "qb_availability": ["home_qb_out", "away_qb_out"],
    "weather_observed": ["temp_observed", "wind_observed", "weather_missing"],
}

GROUP_NOTES = {
    "recent_form": "Last four games of offense and defense, on top of the season-to-date rating.",
    "rest_diff": "Home rest days minus away rest days.",
    "division": "Divisional game.",
    "neutral_site": "Neutral site, including international games.",
    "dome_surface": "Fixed dome and artificial surface. Retractable open/closed is not used; that is a game-day call.",
    "rest_calendar": "Short week (rest ≤ 6 days) and a bye (rest ≥ 13), beyond the rest difference already in the baseline.",
    "travel": "Away miles from the club's home stadium to the site, home miles only when the game is neutral, and the away team's time-zone shift.",
    "primetime": "Thursday through Saturday, Monday, or a Sunday kick at 7pm Eastern or later.",
    "altitude": "Denver and Mexico City, 5,000 feet and above.",
    "key_number": "Closing line within half a point of 3 or 7. This is market information, not a fundamental.",
    "qb_availability": "Previous starter listed Out on an injury report dated on or before kickoff.",
    "weather_observed": "Actual temperature and wind. Upper bound only. Not a forecast, and not eligible for the final model.",
}
