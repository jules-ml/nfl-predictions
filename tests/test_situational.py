"""Situational features stay pregame, and key numbers are the 3 and the 7."""

import numpy as np
import pandas as pd

from nfl_ats.situational import add_situational, haversine_miles, is_key_number


def test_key_number_is_three_and_seven_only():
    assert is_key_number(3) == 1
    assert is_key_number(-7) == 1
    assert is_key_number(2.5) == 1
    assert is_key_number(6.5) == 1
    assert is_key_number(10) == 0
    assert is_key_number(np.nan) == 0


def test_closed_roof_is_not_treated_as_a_dome():
    games = pd.DataFrame(
        [
            {
                "game_id": "g",
                "season": 2024,
                "week": 1,
                "gameday": "2024-09-08",
                "weekday": "Sunday",
                "gametime": "13:00",
                "home_team": "DAL",
                "away_team": "MIA",
                "location": "Home",
                "stadium": "AT&T Stadium",
                "roof": "closed",
                "surface": "fieldturf",
                "temp": 72,
                "wind": 0,
                "home_rest": 7,
                "away_rest": 7,
                "spread_line": 3,
                "home_qb_id": "00-1",
                "away_qb_id": "00-2",
            }
        ]
    )
    out = add_situational(games, injuries=pd.DataFrame(columns=["season", "week", "team", "gsis_id", "position", "report_status", "date_modified"]))
    assert out.loc[0, "is_dome"] == 0
    assert out.loc[0, "is_turf"] == 1
    assert out.loc[0, "key_number"] == 1
    assert out.loc[0, "is_primetime"] == 0
    assert out.loc[0, "away_travel_miles"] > 800


def test_thursday_is_primetime_and_miami_to_seattle_is_a_long_trip():
    miles = float(haversine_miles(25.958, -80.239, 47.595, -122.332))
    assert 2700 < miles < 2800
    games = pd.DataFrame(
        [
            {
                "game_id": "g2",
                "season": 2024,
                "week": 1,
                "gameday": "2024-09-05",
                "weekday": "Thursday",
                "gametime": "20:20",
                "home_team": "SEA",
                "away_team": "MIA",
                "location": "Home",
                "stadium": "Lumen Field",
                "roof": "outdoors",
                "surface": "fieldturf",
                "temp": 65,
                "wind": 8,
                "home_rest": 7,
                "away_rest": 7,
                "spread_line": 6.5,
                "home_qb_id": "00-1",
                "away_qb_id": "00-2",
            }
        ]
    )
    out = add_situational(games, injuries=pd.DataFrame(columns=["season", "week", "team", "gsis_id", "position", "report_status", "date_modified"]))
    assert out.loc[0, "is_primetime"] == 1
    assert out.loc[0, "high_altitude"] == 0
    assert out.loc[0, "tz_shift"] < 0
