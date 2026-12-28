"""Your job: goals, reviews, the sack, and taking over another club."""
import random
from types import SimpleNamespace as NS

import pytest

from services import gm_career as gc


def _team(i, exp):
    return NS(team_id=str(i), city=f"City{i}", name="Club", full_name=f"City{i} Club", abbreviation=f"C{i:02d}", conference="East" if i < 8 else "West", expected_points=exp,
              ownership=NS(patience=0.5, ambition=0.5, budget_willingness=0.5, meddling=0.5), roster=[], ahl_roster=[], prospect_pool=[], coach=None, gm_name=f"Old {i}")


@pytest.fixture
def s(monkeypatch):
    teams = {str(i): _team(i, 110 - 3 * i) for i in range(16)}
    ses = NS(session_id="t", user_team_id="3", team_by_id=teams, season_calendar_year=2026, calendar_cursor=10, phase="preseason", offseason_stage=None, legacy={}, champion_id=None,
             playoff_payload={}, sim=NS(team=teams["3"], coach=None, league=NS(teams=list(teams.values()))), pending_ui_popups=[], gm_powers={"relations": {}}, lines={"x": 1},
             pending_decisions=[{"id": "a"}])
    ses.recs = {k: {"gp": 84, "w": 40, "l": 34, "otl": 10, "pts": 90 - int(k), "gf": 250, "ga": 250, "record": "40-34-10"} for k in teams}
    monkeypatch.setattr(gc, "_records", lambda x: x.recs)
    monkeypatch.setattr(gc, "_heat", lambda x: {k: 60 - int(k) for k in teams})
    monkeypatch.setattr(gc, "_wire", lambda *a, **k: None)
    monkeypatch.setattr(gc, "_popup", lambda *a, **k: None)
    monkeypatch.setattr(gc, "_pick_wish", lambda *a, **k: None)
    monkeypatch.setattr(gc, "_club_card", lambda x, k, recs=None: {"team_id": k, "abbr": k, "club": k, "pts": x.recs[k]["pts"]})
    return ses


def _finish(s, rnd=0, cup=False):
    s.phase = "offseason"
    s.playoff_payload = {"season_year": 2026, "series_list": [{"round_index": r, "team_high_id": "3", "team_low_id": "9"} for r in range(1, rnd + 1)]}
    s.champion_id = "3" if cup else "9"
    gc.season_review(s)


def test_better_rosters_get_harder_goals(s):
    goals = [gc.fair_goal(s, str(i)) for i in range(16)]
    assert goals == sorted(goals, reverse=True)
    assert goals[0] == 4 and goals[15] <= 2


def test_goal_met_raises_trust_and_missed_lowers_it(s):
    st = gc.ensure(s)
    assert st["goal"]["idx"] == 3
    _finish(s, rnd=2)
    assert st["trust"] > 60 and st["review"]["rows"][0]["met"]
    st2 = NS(**vars(s))
    del st2.gm_job
    st2.phase = "preseason"
    gc.ensure(st2)
    _finish(st2, rnd=0)
    assert st2.gm_job["trust"] < 40


def test_review_happens_once(s):
    gc.ensure(s)
    _finish(s, rnd=2)
    t = s.gm_job["trust"]
    gc.season_review(s)
    assert s.gm_job["trust"] == t


def test_promise_moves_goal_and_trust_once(s):
    gc.ensure(s)
    s.recs["3"] = dict(s.recs["3"], gp=0)
    gc.act(s, {"do": "promise", "kind": "more"})
    assert s.gm_job["goal"]["idx"] == 4 and s.gm_job["trust"] == 61
    with pytest.raises(ValueError):
        gc.act(s, {"do": "promise", "kind": "less"})


def test_sacked_then_new_club(s):
    gc.ensure(s)["trust"] = 25.0
    _finish(s)
    assert s.gm_job["status"] == "fired" and gc.must_choose(s)
    offers = [o["team_id"] for o in s.gm_job["offers"]]
    assert len(offers) >= 2 and "3" not in offers
    with pytest.raises(ValueError):
        gc.act(s, {"do": "take", "team_id": "3"})
    gc.act(s, {"do": "take", "team_id": offers[0]})
    assert s.user_team_id == offers[0] and not gc.must_choose(s)
    assert s.pending_decisions == [] if hasattr(s, "pending_decisions") else True
    assert s.team_by_id["3"].gm_name != "Old 3"
    assert [x["left"] for x in s.gm_career["stints"]] == ["Fired", ""]
    assert gc.reputation(s) < 42


def test_owner_cannot_fire_when_switched_off(s):
    gc.ensure(s)["trust"] = 5.0
    gc.act(s, {"do": "safe", "on": True})
    _finish(s)
    assert s.gm_job["status"] == "ok"


def test_plea_only_once(s):
    gc.ensure(s)["trust"] = 5.0
    _finish(s)
    gc.act(s, {"do": "plea"})
    assert s.gm_job["status"] == "ok" and s.gm_job["years"] == 1
    s.gm_job["status"] = "fired"
    with pytest.raises(ValueError):
        gc.act(s, {"do": "plea"})


def test_cup_and_new_contract(s):
    gc.ensure(s)["years"] = 1
    _finish(s, rnd=4, cup=True)
    assert s.gm_job["status"] == "renew" and s.gm_job["deal"] >= 4
    gc.act(s, {"do": "renew", "yes": True})
    assert s.gm_job["years"] >= 4 and s.gm_career["stints"][0]["cups"] == 1


def test_last_warning_saves_or_sacks(s, monkeypatch):
    monkeypatch.setattr(gc, "_days_to_deadline", lambda x: 90)
    st = gc.ensure(s)
    s.phase, st["trust"] = "regular", 15.0
    s.recs["3"] = {"gp": 40, "w": 12, "l": 25, "otl": 3, "pts": 27, "gf": 1, "ga": 1}
    s.calendar_cursor = 80
    gc.tick(s)
    assert st["ultimatum"]["open"]
    s.recs["3"] = dict(s.recs["3"], gp=46, l=31)
    s.calendar_cursor = 92
    gc.tick(s)
    assert s.gm_job["status"] == "fired"
