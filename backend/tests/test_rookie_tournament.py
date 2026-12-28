"""The rookie tournament: three rounds, a table that adds up, the big job pays or hurts, only a good try-out can be signed."""
from types import SimpleNamespace as NS

import pytest

from services import rookie_tournament as R


@pytest.fixture
def s(monkeypatch):
    def man(i, pos, ovr):
        return NS(id=i, pos=pos, ovr=ovr, identity=NS(name=f"Kid {i}"), psych=NS(morale=0.6))

    def club(tid):
        kids = [man(f"{tid}-{k}", "G" if k < 2 else "D" if k < 8 else "C", 70 + k % 7) for k in range(20)]
        return NS(team_id=tid, name=f"Club {tid}", division="A", prospect_pool=kids, ahl_roster=[], roster=[], echl_roster=[])

    ce = NS(_player_pos=lambda p: p.pos, _player_ovr=lambda p: p.ovr, _player_age=lambda p: 19, is_elc_eligible=lambda p: True)
    monkeypatch.setattr(R, "_ce", lambda: ce)
    monkeypatch.setattr(R, "_hurt", lambda p: False)
    monkeypatch.setattr(R, "_guests", lambda s: [])
    monkeypatch.setattr(R, "_grow", lambda p, by: setattr(p, "ovr", p.ovr + by))
    monkeypatch.setattr(R, "_pop", lambda *a, **k: None)
    monkeypatch.setattr("services.gm_career._abbr", lambda t: t.team_id)
    monkeypatch.setattr("services.gm_career._name", lambda t: t.name)
    return NS(user_team_id="1", team_by_id={str(i): club(str(i)) for i in range(1, 6)}, season_calendar_year=2027, calendar_cursor=0, phase="preseason", session_id="x", sim=NS(league=NS(development_leagues=[])))


def test_three_rounds_make_a_table_that_adds_up(s):
    for k in range(3):
        assert R.act(s, {"do": "play", "job": "1-10"})["ok"]
    st = s.rookie_cup
    assert st["done"] and len(st["games"]) == 6
    table = R._table(st)
    assert all(r["gp"] == 3 for r in table)
    assert sum(r["w"] for r in table) == 6 and sum(r["gf"] for r in table) == sum(r["ga"] for r in table)
    assert sum(r["g"] for r in st["stats"].values()) == sum(sum(g["score"]) for g in st["games"])
    assert not R.act(s, {"do": "play", "job": "1-10"})["ok"], "it is over"


def test_the_big_job_pays_or_hurts(s):
    kid = next(p for p in s.team_by_id["1"].prospect_pool if p.id == "1-10")
    R.act(s, {"do": "play", "job": "1-10"})
    got = next(g for g in s.rookie_cup["games"] if g["job"])["got"]
    assert (kid.ovr > 73) == (got > 0) and (kid.psych.morale < 0.6) == (got == 0)


def test_the_staff_play_it_when_the_gm_sims_past(s):
    R.tick(s)
    assert s.rookie_cup["round"] == 0
    s.calendar_cursor = 30
    R.tick(s)
    assert s.rookie_cup["done"] and len(s.rookie_cup["past"]) == 1


def test_a_try_out_without_points_cannot_be_signed(s):
    for _ in range(3):
        R.act(s, {"do": "play", "job": "1-10"})
    s.rookie_cup["guests"], s.rookie_cup["stats"]["1-9"]["g"], s.rookie_cup["stats"]["1-9"]["a"] = ["1-9"], 1, 0
    assert not R.act(s, {"do": "sign", "player_id": "1-9"})["ok"]
