"""Smoke tests for the deployed dashboard using committed data, without training."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def run_page(page):
    app = AppTest.from_file(str(ROOT / "app_pages" / (page + ".py")), default_timeout=60)
    app.run()
    assert not app.exception
    return app


@pytest.mark.parametrize("page", ["overview", "board", "projections", "playoffs", "backtest", "methodology"])
def test_page_loads(page):
    run_page(page)


def test_board_filters():
    app = run_page("board")
    team = app.multiselect[0].options[0]
    app.multiselect[0].set_value([team]).run()
    assert not app.exception
    app.multiselect[1].set_value([]).run()
    assert not app.exception
    assert any("No games" in x.value for x in app.info)


def test_projection_controls():
    app = run_page("projections")
    for team in ["AFC", "NFC", "Both"]:
        app.segmented_control[0].set_value(team).run()
        assert not app.exception
    app.multiselect[0].set_value([app.multiselect[0].options[0]]).run()
    assert not app.exception


def test_backtest_controls():
    app = run_page("backtest")
    for sample in ["2025 frozen", "2025 walk-forward", "2026 walk-forward"]:
        app.segmented_control[0].set_value(sample).run()
        assert not app.exception
    app.multiselect[0].set_value([app.multiselect[0].options[0]]).run()
    assert not app.exception
    start, end = app.slider[0].value
    app.slider[0].set_value((start, start)).run()
    assert not app.exception


def test_export_schema_and_tiers():
    from app_pages.ui import load_bundle
    bundle = load_bundle()
    for key in ["this_week", "remaining"]:
        frame = bundle[key]
        assert "tier" in frame
        assert set(frame.tier).issubset({"strong", "play", "lean", "pass", ""})
        assert (frame.loc[~frame.has_spread, "tier"] == "").all()
