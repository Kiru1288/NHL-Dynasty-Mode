"""The series room: one plan per playoff game, fair to both benches, and gone when the game is over."""

from __future__ import annotations

import pytest

from services import franchise_playoffs as fp, series_room as sr
from services.franchise_sim import start_franchise


@pytest.fixture(scope="module")
def s():
    s = start_franchise(team_query="Boston Bruins", head_coach_name="X", coach_archetype="balanced", seed=31, warm_draft_cache=False)
    uid = str(s.user_team_id)
    other = next(t for t in s.team_by_id if str(t) != uid)
    s.phase = "playoffs"
    s.playoff_live = {"started": True, "completed": False, "playoff_day": 0, "user_team_id": uid, "series": [
        {"series_id": "T-1", "round_index": 1, "team_high_id": uid, "team_low_id": str(other), "wins_high": 0, "wins_low": 0, "status": "active", "game_log": [], "is_user_series": True}]}
    return s


def test_every_plan_beats_one_and_loses_to_one():
    beats = {k: v[2] for k, v in sr.PLANS.items()}
    assert set(beats.values()) == set(beats) and all(beats[beats[k]] != k for k in beats)


def test_the_room_shows_six_plans_and_the_coach_picks_when_you_do_not(s):
    r = sr.payload(s)
    assert len(r["plans"]) == 6 and r["game"] == 1 and not r["own"]
    assert [c["key"] for c in r["plans"] if c["coach"]] == [r["pick"]]
    assert all(5 <= c["fit"] <= 95 and c["why"] for c in r["plans"])


def test_the_same_plan_wears_off():
    fresh, twice, thrice = (sr._power(65, n, "trap", "clean") for n in range(3))
    assert fresh > twice > thrice > 0
    assert sr._power(65, 0, "trap", "shadow") > fresh > sr._power(65, 0, "trap", "shoot")


def test_a_game_uses_the_plan_reports_it_and_leaves_nothing_behind(s):
    row = s.playoff_live["series"][0]
    sr.act(s, {"plan": "trap"})
    fp._simulate_one_game(s, row)
    log = sr.payload(s)["log"]
    assert len(log) == 1 and log[0]["me"] == sr.PLANS["trap"][0] and log[0]["own"] and "shots" in log[0]["text"]
    r = sr.payload(s)
    assert r["game"] == 2 and not r["own"]
    assert next(c for c in r["plans"] if c["key"] == "trap")["used"] == 1
    assert not any(getattr(t, "_series_fx", None) for t in s.sim.league.teams)
    assert not any(getattr(p, "_shadowed", None) for t in s.sim.league.teams for p in t.roster)


def test_a_made_up_plan_is_refused(s):
    with pytest.raises(ValueError):
        sr.act(s, {"plan": "magic"})
