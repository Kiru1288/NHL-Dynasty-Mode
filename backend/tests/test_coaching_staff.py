"""Coach firing and hiring, and the practice plan between games."""
import random
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "SimEngine"))

from app.sim_engine.world import calendar as wc
from app.sim_engine.world import fatigue as wf
from services import coaching_staff as cs
from services import practice_plan as pp

ABBR = ["OTT", "VAN", "BOS", "SEA", "NYR", "NJD"]


def _player(pid, pos="C", age=27):
    return NS(id=pid, identity=NS(name=f"Player {pid}", age=age), position=pos, retired=False, health=None)


def _team(i, ab):
    roster = [_player(f"{ab}{n}", "C", 21 if n < 3 else 28) for n in range(13)]
    roster += [_player(f"{ab}d{n}", "D") for n in range(6)] + [_player(f"{ab}g{n}", "G") for n in range(2)]
    return NS(team_id=str(i), abbreviation=ab, name=ab, city=ab, roster=roster, ahl_roster=[], coach=None)


@pytest.fixture
def league():
    teams = {str(i): _team(i, ab) for i, ab in enumerate(ABBR)}
    sched = [NS(day=d, home_id=str((d + k) % 6), away_id=str((d + k + 3) % 6), is_playoff=False) for d in range(2, 120, 2) for k in range(3)]
    s = NS(user_team_id="0", team_by_id=teams, calendar_cursor=1, season_calendar_year=2026, phase="regular", regular_season_complete=False,
           schedule=sched, last_game_day={}, standings={}, pending_ui_popups=[], notifications=[], storyline_events=[], seed=7,
           nhl_calendar=[{"index": d, "iso": f"2026-{10 + d // 31:02d}-{1 + d % 31:02d}" if d < 93 else "2027-01-10", "weekday": "Mon", "segment": "regular"} for d in range(140)],
           rng=random.Random(3), sim=NS(league=NS(teams=list(teams.values()))))
    yield s
    wc.ARENAS = {}


def _one_job_each(s):
    st = s.coaching
    ids = [c["id"] for club in st["clubs"].values() for c in club.values() if c] + [c["id"] for c in st["pool"]]
    assert [i for i, n in Counter(ids).items() if n > 1] == []
    assert all(club["head"] for club in st["clubs"].values())


def test_every_club_starts_with_a_full_staff(league):
    st = cs.ensure(league)
    assert set(st["clubs"]) == set(league.team_by_id)
    assert all(set(c) == set(cs.SEATS) and all(c.values()) for c in st["clubs"].values())
    _one_job_each(league)


def test_firing_puts_in_an_interim_and_hiring_replaces_him(league):
    cs.ensure(league)
    old = league.coaching["clubs"]["0"]["head"]["id"]
    cs.act(league, {"do": "fire"})
    now = league.coaching["clubs"]["0"]["head"]
    assert now["id"] != old and now.get("interim")
    _one_job_each(league)
    man = next(c for c in league.coaching["pool"] if c["seat"] == "head" and c["id"] != old)
    for _ in range(3):
        cs.act(league, {"do": "hire", "coach_id": man["id"], "salary": 9.0, "years": 4})
        if league.coaching["clubs"]["0"]["head"]["id"] == man["id"]:
            break
    assert league.coaching["clubs"]["0"]["head"]["id"] == man["id"]
    _one_job_each(league)


def test_a_coach_is_a_nudge_not_a_cheat(league):
    cs.ensure(league)
    for club in league.coaching["clubs"].values():
        assert 0.985 <= cs.effects(club)["edge"] <= 1.015


def test_rest_brings_energy_back_and_practice_sharpens(league):
    st = pp.ensure(league)
    t = league.team_by_id["0"]
    for p in t.roster:
        wf.set_fatigue(p, 40.0)
    pp.apply_day(st, "0", t, "rest")
    assert pp.energy(t) > 60
    before = st["sharp"]["0"]["pp"]
    pp.apply_day(st, "0", t, "pp")
    assert st["sharp"]["0"]["pp"] > before > st["sharp"]["0"]["pk"]


def test_no_plan_makes_a_club_superhuman(league):
    st = pp.ensure(league)
    t = league.team_by_id["0"]
    for _ in range(200):
        pp.apply_day(st, "0", t, "pp")
    b = pp.boosts(league, "0")
    assert 1.0 < b["pp"] <= 1.031 and 0.994 <= b["team"] < 1.0 and 1.0 < b["pk"] <= 1.031


def test_the_coach_rests_a_tired_club_and_works_a_fresh_one():
    sh = {"pp": 40.0, "pk": 55.0, "team": 55.0, "kids": 55.0}
    assert pp.coach_pick(sh, 40, 10, {9}) == "rest"
    assert pp.coach_pick(sh, 27, 10, {11}) == "light"
    assert pp.coach_pick(sh, 10, 10, {12}) == "pp"


def test_the_day_you_set_is_the_day_you_get(league):
    pp.ensure(league)
    league.calendar_cursor = 2
    pp.tick(league)
    pp.act(league, {"do": "plan", "day": 3, "kind": "kids"})
    league.calendar_cursor = 3
    pp.tick(league)
    assert league.practice["log"][0] == {"day": 3, "kind": "kids"}
    with pytest.raises(ValueError):
        pp.act(league, {"do": "plan", "day": 2, "kind": "rest"})


def test_a_player_can_only_rest_when_someone_can_play_for_him(league):
    pp.ensure(league)
    t = league.team_by_id["0"]
    pp.act(league, {"do": "rest_player", "player_id": t.roster[0].id})
    assert t.roster[0]._rest_day >= 1
    with pytest.raises(ValueError):
        pp.act(league, {"do": "rest_player", "player_id": t.roster[1].id})
    with pytest.raises(ValueError):
        pp.act(league, {"do": "rest_player", "player_id": "OTTd0"})


def test_long_flights_cost_more_than_short_ones(league):
    pp.ensure(league)
    trip = [NS(day=5, home_id="5", away_id="4", is_playoff=False), NS(day=6, home_id="3", away_id="0", is_playoff=False), NS(day=6, home_id="1", away_id="1", is_playoff=False)]
    assert wc.travel_fatigue_bonus("4", 5, trip) < 0.005          # Rangers across the river
    assert 0.05 < wc.travel_fatigue_bonus("0", 6, trip) <= 0.12  # Ottawa to Seattle
