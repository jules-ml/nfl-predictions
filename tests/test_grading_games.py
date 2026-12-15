"""Hand-checked 2026 games. These lock the spread sign and the side we bet."""

import numpy as np

from nfl_ats.metrics import cover_probability, grade_spread
from nfl_ats.power import cap_margin, continuity_for_week
import pandas as pd


def test_chicago_at_miami_home_dog_covered_and_we_bet_home():
    # Chicago 29, Miami 23. Close was Chicago -16.5, so the home dog covered.
    margin = np.array([-6.0])
    spread = np.array([-16.5])
    outcome, units = grade_spread(margin, spread, bet_home=np.array([True]), odds=np.array([-110.0]))
    assert outcome[0] == 1
    assert units[0] > 0
    # A model line of Miami +4.9 (home margin -4.9) is on the home side of -16.5.
    assert cover_probability(np.array([-4.85]), 13.5, spread)[0] > 0.5


def test_miami_at_las_vegas_model_liked_miami_and_the_home_side_covered():
    # Las Vegas 27, Miami 13. Close was Las Vegas -3. Home covered. Betting Miami loses.
    margin = np.array([14.0])
    spread = np.array([3.0])
    outcome, _ = grade_spread(margin, spread, bet_home=np.array([False]), odds=np.array([-110.0]))
    assert outcome[0] == -1
    home_bet, _ = grade_spread(margin, spread, bet_home=np.array([True]), odds=np.array([-110.0]))
    assert home_bet[0] == 1
    # Model line Miami -13.7 means home margin -13.7, which is the away side of Vegas -3.
    assert cover_probability(np.array([-13.67]), 13.5, spread)[0] < 0.5


def test_chargers_at_seattle_is_a_push():
    margin = np.array([7.0])
    spread = np.array([7.0])
    outcome, units = grade_spread(margin, spread, bet_home=np.array([True]), odds=np.array([-110.0]))
    assert outcome[0] == 0
    assert units[0] == 0


def test_week_one_lines_cannot_reach_a_two_touchdown_spread():
    capped = cap_margin(np.array([-13.7, 19.2, 4.0]), np.array([1, 1, 1]))
    assert capped[0] >= -7.5
    assert capped[1] <= 7.5
    assert capped[2] == 4.0


def test_new_coach_zeros_preseason_continuity():
    games = pd.DataFrame(
        [
            {"season": 2025, "week": 1, "game_type": "REG", "home_team": "MIA", "away_team": "BUF",
             "home_coach": "Mike McDaniel", "away_coach": "Joe Brady", "home_qb_id": "TUA", "away_qb_id": "ALLEN"},
            {"season": 2026, "week": 1, "game_type": "REG", "home_team": "LV", "away_team": "MIA",
             "home_coach": "Pete Carroll", "away_coach": "Jeff Hafley", "home_qb_id": "GENO", "away_qb_id": "WILLIS"},
        ]
    )
    from nfl_ats.power import coach_continuity

    flags = coach_continuity(games)
    mia = flags[(flags.team == "MIA") & (flags.season == 2026)].iloc[0]
    assert mia.coach_same == 0.0
    assert continuity_for_week(flags, games, pd.DataFrame(columns=["team", "season", "primary_qb"]), None, "MIA", 2026, 1) == 0.0
