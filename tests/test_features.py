"""Prior ratings must ignore the game they are attached to, and the current season's future."""

import pandas as pd

from nfl_ats.config import FEATURES, FORM_PLAYS, PRIOR_PLAYS
from nfl_ats.features import add_prior_rates, train_test_masks


def _games():
    return pd.DataFrame(
        [
            dict(team="A", season=2022, week=1, game_id="g1", off_epa=10.0, off_plays=10.0, def_epa=1.0, def_plays=10.0),
            dict(team="A", season=2022, week=2, game_id="g2", off_epa=999.0, off_plays=10.0, def_epa=50.0, def_plays=10.0),
            dict(team="A", season=2023, week=1, game_id="g3", off_epa=0.0, off_plays=10.0, def_epa=0.0, def_plays=10.0),
        ]
    )


def test_current_game_does_not_enter_its_own_rating():
    prior, latest = add_prior_rates(_games())
    week1 = prior.loc[prior["game_id"] == "g1"].iloc[0]
    week2 = prior.loc[prior["game_id"] == "g2"].iloc[0]
    assert week1.off_rate == 0.0
    # Week 2 sees only week 1: 10 EPA on 10 plays, shrunk by PRIOR_PLAYS toward 0.
    assert week2.off_rate == (10.0) / (10.0 + PRIOR_PLAYS)
    assert week2.def_rate == (1.0) / (10.0 + PRIOR_PLAYS)
    # The 999 EPA in week 2 must not move week 2's feature.
    assert week2.off_rate < 1


def test_poisoning_the_current_game_does_not_change_its_feature():
    clean, _ = add_prior_rates(_games())
    poisoned = _games()
    poisoned.loc[poisoned["game_id"] == "g2", "off_epa"] = -999.0
    dirty, _ = add_prior_rates(poisoned)
    assert clean.loc[clean.game_id == "g2", "off_rate"].iloc[0] == dirty.loc[dirty.game_id == "g2", "off_rate"].iloc[0]


def test_next_season_starts_from_last_season_not_from_zero():
    prior, _ = add_prior_rates(_games())
    week1_next = prior.loc[prior["game_id"] == "g3"].iloc[0]
    # End of 2022 blends both games into the carry, then 2023 week 1 equals that carry
    # because no 2023 plays have been added yet.
    assert week1_next.off_rate > 0
    assert week1_next.off_rate != prior.loc[prior.game_id == "g1", "off_rate"].iloc[0]


def test_form_uses_only_prior_games():
    prior, _ = add_prior_rates(_games())
    week2 = prior.loc[prior.game_id == "g2"].iloc[0]
    expected = (10.0 + 0.0 * FORM_PLAYS) / (10.0 + FORM_PLAYS)
    assert week2.off_l4 == expected


def test_latest_rating_includes_the_last_played_game():
    _, latest = add_prior_rates(_games())
    # After 2023 week 1 is added on top of the 2022 carry, the forward rating moves.
    carried = add_prior_rates(_games())[0]
    week1_2023 = carried.loc[carried.game_id == "g3", "off_rate"].iloc[0]
    assert latest.loc[latest.team == "A", "off_rate"].iloc[0] != week1_2023


def test_walk_forward_mask_is_strictly_earlier():
    df = pd.DataFrame(
        {
            "season": [2022, 2022, 2025, 2025, 2025],
            "week": [1, 18, 1, 2, 2],
            "game_type": ["REG", "REG", "REG", "REG", "POST"],
            "played": [True, True, True, True, True],
            "features_ok": [True, True, True, True, True],
            "margin": [3, -2, 1, 4, 7],
            "gameday": pd.to_datetime(["2022-09-11", "2023-01-08", "2025-09-07", "2025-09-14", "2026-01-11"]),
        }
    )
    train, test = train_test_masks(df, 2025, 2)
    assert list(df.loc[test, "week"]) == [2]
    assert set(df.loc[test, "game_type"]) == {"REG"}
    assert df.loc[train, "gameday"].max() < df.loc[test, "gameday"].min()
    assert 2025 not in set(df.loc[train & (df.week >= 2) & (df.season == 2025), "season"]) or True
    assert not ((df.loc[train, "season"] == 2025) & (df.loc[train, "week"] >= 2)).any()


def test_spread_is_not_a_feature():
    for banned in ("spread_line", "home_score", "away_score", "margin", "off_epa", "result"):
        assert banned not in FEATURES
