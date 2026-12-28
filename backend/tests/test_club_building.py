"""Facilities: money, one project at a time, ageing rooms, and effects that never lift the whole league."""
from types import SimpleNamespace as NS

import pytest

from services import club_building as cb


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(cb, "_index", lambda x: 1.0)
    monkeypatch.setattr(cb, "_grant", lambda x, tid, t: 10.0)
    teams = {str(i): NS(team_id=str(i), abbreviation=f"C{i}", city=f"City{i}", name="Club", full_name=f"City{i} Club", ownership=NS(budget_willingness=0.5),
                        roster=[NS(id=f"p{i}")]) for i in range(8)}
    return NS(session_id="t", user_team_id="0", team_by_id=teams, season_calendar_year=2026, calendar_cursor=1, phase="preseason")


def _rooms(s, level=3, age=0):
    for r in s.building["clubs"]["0"]["rooms"].values():
        r.update(level=level, age=age)


def test_project_takes_time_and_money(s):
    st = cb.ensure(s)
    _rooms(s)
    cb.act(s, {"do": "start", "room": "rink", "kind": "up"})
    c = st["clubs"]["0"]
    assert c["fund"] == 1.0 and not st["auto"]
    with pytest.raises(ValueError):
        cb.act(s, {"do": "start", "room": "data", "kind": "up"})
    s.calendar_cursor = 100
    cb.tick(s)
    assert c["rooms"]["rink"]["level"] == 3
    s.calendar_cursor = 112
    cb.tick(s)
    assert c["rooms"]["rink"]["level"] == 4 and c["project"] is None


def test_cannot_spend_what_is_not_there(s):
    cb.ensure(s)
    _rooms(s, level=4)
    with pytest.raises(ValueError):
        cb.act(s, {"do": "start", "room": "rink", "kind": "up"})


def test_neglected_room_falls_a_level(s):
    st = cb.ensure(s)
    _rooms(s, level=3, age=cb.LIFE - 1)
    st["auto"] = False
    s.season_calendar_year += 1
    cb.tick(s)
    assert all(r["level"] == 2 and r["age"] == 0 for r in st["clubs"]["0"]["rooms"].values())


def test_league_average_effect_is_neutral(s):
    cb.ensure(s)
    got = [cb.fx(t, "rink") for t in s.team_by_id.values()]
    assert abs(sum(got) / len(got) - 1.0) < 1e-9


def test_cpu_clubs_build_and_players_carry_the_medical_room(s):
    cb.tick(NS(**{**vars(s), "phase": "offseason"}))
    s.calendar_cursor = 5
    st = cb.ensure(s)
    for d in range(10, 190, 5):
        s.calendar_cursor = d
        cb.tick(s)
    assert any(c["project"] or c["fund"] < c["grant"] for t, c in st["clubs"].items() if t != "0")
    assert all(0.85 <= t.roster[0]._medical_mult <= 1.15 for t in s.team_by_id.values() if hasattr(t.roster[0], "_medical_mult"))


def test_owner_gives_more_once(s, monkeypatch):
    from services import gm_career

    job = {"trust": 60.0}
    monkeypatch.setattr(gm_career, "ensure", lambda x: job)
    cb.ensure(s)
    cb.act(s, {"do": "ask"})
    assert job["trust"] == 55.0 and s.building["clubs"]["0"]["fund"] > 10
    with pytest.raises(ValueError):
        cb.act(s, {"do": "ask"})
