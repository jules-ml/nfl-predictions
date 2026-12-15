"""Betting math the backtest depends on."""

import math

import numpy as np
import pytest

from nfl_ats.metrics import (
    american_to_implied,
    brier_score,
    cover_probability,
    devig,
    grade_spread,
    log_loss,
    profit_per_unit,
    wilson_interval,
    win_probability,
)


def test_breakeven_identity_at_minus_110():
    p = 110 / 210
    edge = p * profit_per_unit(-110, 1) + (1 - p) * profit_per_unit(-110, -1)
    assert edge == pytest.approx(0.0, abs=1e-12)


def test_profit_prices():
    assert profit_per_unit(-110, 1) == pytest.approx(100 / 110)
    assert profit_per_unit(-110, -1) == -1
    assert profit_per_unit(-110, 0) == 0
    assert profit_per_unit(150, 1) == pytest.approx(1.5)


def test_devig_sums_to_one_and_is_symmetric_at_minus_110():
    a, b = devig(-110, -110)
    assert a == pytest.approx(0.5)
    assert b == pytest.approx(0.5)
    a, b = devig(-150, 130)
    assert a + b == pytest.approx(1.0)
    assert a > b


def test_implied_probability_bounds():
    assert american_to_implied(-110) == pytest.approx(110 / 210)
    assert 0 < american_to_implied(200) < 0.5


def test_cover_probability_is_half_when_the_line_matches_the_mean():
    mu = np.array([3.0, -7.0, 0.0])
    spread = np.array([3.0, -7.0, 0.0])
    p = cover_probability(mu, sigma=13.0, spread_line=spread)
    assert np.allclose(p, 0.5)


def test_cover_probability_rises_when_the_model_likes_the_home_side():
    p_low = cover_probability(np.array([0.0]), 13.0, np.array([7.0]))[0]
    p_high = cover_probability(np.array([10.0]), 13.0, np.array([3.0]))[0]
    assert p_high > 0.7
    assert p_low < 0.3


def test_win_probability_monotonic_in_margin():
    p = win_probability(np.array([-6.0, 0.0, 6.0]), 13.0)
    assert p[0] < p[1] < p[2]
    assert p[1] == pytest.approx(0.5)


def test_grade_spread_home_dog_and_push():
    # Home is a 3.5-point dog (spread_line = -3.5). Home loses by 1 and covers.
    outcome, units = grade_spread(
        margin=np.array([-1.0, -3.0, 0.0]),
        spread_line=np.array([-3.5, -3.0, 3.0]),
        bet_home=np.array([True, True, False]),
        odds=np.array([-110.0, -110.0, -110.0]),
    )
    assert list(outcome) == [1, 0, 1]
    assert units[0] == pytest.approx(100 / 110)
    assert units[1] == 0
    assert units[2] == pytest.approx(100 / 110)


def test_wilson_contains_half_for_a_coin():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi
    assert 0 <= lo <= hi <= 1


def test_brier_and_log_loss_perfect_forecast():
    y = np.array([1.0, 0.0, 1.0])
    assert brier_score(y, y) == pytest.approx(0.0)
    assert log_loss(y, y) == pytest.approx(0.0, abs=1e-5)


def test_log_loss_is_finite_at_extremes():
    value = log_loss(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert math.isfinite(value)
