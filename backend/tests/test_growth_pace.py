"""A season is worth a few points, and a hot start is not a season."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for extra in (HERE, HERE.parent, HERE.parent.parent / "SimEngine"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from app.sim_engine.progression.development import PROSPECT_SEASON_CAP, season_growth_context  # noqa: E402
from test_chapter_attributes import _make_player  # noqa: E402


def _kid(gp, points, age=17):
    kid = _make_player("C", seed=310)
    kid.identity.age = age
    kid.ratings["dev_potential"] = 95
    kid.potential = 95 / 99.0
    kid._prospect_season_stats = {"gp": gp, "points": points, "goals": points // 2, "assists": points - points // 2}
    return float(season_growth_context(kid, bucket="prospect")["gain"])


def test_twelve_hot_games_are_not_a_boom_season():
    assert _kid(12, 24) <= 1.6


def test_the_year_pays_as_it_is_played():
    early, half, full = _kid(12, 24), _kid(30, 60), _kid(60, 120)
    assert early < half < full
    assert 4.0 <= full <= PROSPECT_SEASON_CAP


def test_no_season_is_worth_more_than_the_cap():
    assert _kid(64, 190) <= PROSPECT_SEASON_CAP == 6.0


def test_being_happy_does_not_make_a_veteran_better():
    vet = _make_player("C", seed=311)
    vet.identity.age = 31
    vet.psych.morale = 0.9
    vet.games_played = 70
    vet._dev_season_points_surplus = 1
    assert float(season_growth_context(vet, bucket="nhl")["gain"]) <= 0.5


# --- goalies ---------------------------------------------------------------------------


def _goalie(**kw):
    from types import SimpleNamespace

    base = dict(position="G", age=27, gp=50, games_played=50, ratings={"g_glove": 85.0}, _dev_form_history=[])
    base.update(kw)
    return SimpleNamespace(**base)


def test_a_goalie_line_gets_its_save_percentage_from_saves_and_shots():
    from services.franchise_offseason import _dev_parse_counting_line

    line = _dev_parse_counting_line({"gp": 50, "saves": 1810, "shots_against": 2000}, "NHL", "nhl")
    assert line["save_pct"] == 0.905


def test_a_missing_save_percentage_is_a_neutral_year():
    from app.sim_engine.progression.development import goalie_season_form

    assert goalie_season_form(_goalie()) == 0.0
    assert goalie_season_form(_goalie(_dev_save_pct=0.905)) == 0.0
    assert goalie_season_form(_goalie(_dev_save_pct=0.880)) < -0.2
    assert goalie_season_form(_goalie(_dev_save_pct=0.925)) > 0.15


def test_fake_bad_years_in_older_saves_do_not_cost_a_goalie():
    import random

    from app.sim_engine.progression.regression import apply_regression

    fake = [{"season": "2026", "form": -0.25}, {"season": "2027", "form": -0.25}]
    g = _goalie(_dev_form_history=fake)
    apply_regression(g, random.Random(1))
    assert g.ratings["g_glove"] == 85.0

    real = [{"season": "2026", "form": -0.24}, {"season": "2027", "form": -0.24}]
    g = _goalie(_dev_form_history=real)
    apply_regression(g, random.Random(1))
    assert g.ratings["g_glove"] == 83.0
