"""Challenge starts: medals by season, house rules on trades and signings, and the end of a run."""
from types import SimpleNamespace as NS

import pytest

from services import challenges as ch


@pytest.fixture(autouse=True)
def quiet(monkeypatch, tmp_path):
    monkeypatch.setenv("CHALLENGE_MEDALS_FILE", str(tmp_path / "medals.json"))
    monkeypatch.setattr(ch, "_tell", lambda *a, **k: None)
    monkeypatch.setattr(ch, "_hit", lambda p: p.hit)
    monkeypatch.setattr(ch, "_age", lambda p: p.age)
    monkeypatch.setattr(ch, "_limit", lambda league, team, share: share * 100.0)
    monkeypatch.setattr(ch, "_pay", lambda league, team: sum(p.hit for p in team.roster))


def _p(pid, hit=1.0, age=25):
    return NS(id=pid, name=pid, hit=hit, age=age)


def _s(cid):
    me, them = (NS(team_id=str(i), abbreviation=f"C{i}", roster=[_p(f"a{i}", 40.0), _p(f"b{i}", 40.0)], ahl_roster=[], echl_roster=[], prospect_pool=[]) for i in (1, 2))
    s = NS(user_team_id="1", team_by_id={"1": me, "2": them}, season_calendar_year=2026, sim=NS(league=NS()), gm_job={"status": "ok"},
           challenge={"id": cid, "team_id": "1", "start": 2026, "status": "on", "log": [], "notes": []})
    ch._stamp(s)
    return s


def _season(s, monkeypatch, cup=False, made=True, rounds=0):
    import services.gm_career as gc

    monkeypatch.setattr(gc, "achieved", lambda x, tid: {"cup": cup, "made": made, "rounds": 4 if cup else rounds, "text": "t", "pts": 90})
    ch.season_over(s)
    s.season_calendar_year += 1


def test_medal_depends_on_the_season(monkeypatch):
    s = _s("worst_to_first")
    for _ in range(3):
        _season(s, monkeypatch)
    _season(s, monkeypatch, cup=True)
    assert s.challenge["status"] == "won" and s.challenge["medal"] == "silver"
    assert ch.medals()["worst_to_first"] == {"medal": "silver", "club": "C1", "seasons": 4}
    assert s.sim.league._challenge is None


def test_a_worse_medal_never_replaces_a_better_one():
    ch._keep("dynasty", {"medal": "gold", "club": "A", "seasons": 4})
    ch._keep("dynasty", {"medal": "bronze", "club": "B", "seasons": 7})
    assert ch.medals()["dynasty"]["club"] == "A"


def test_one_missed_playoffs_ends_never_miss(monkeypatch):
    s = _s("never_miss")
    _season(s, monkeypatch)
    assert s.challenge["status"] == "on"
    _season(s, monkeypatch, made=False)
    assert s.challenge["status"] == "lost"


def test_dynasty_ends_when_three_cups_are_out_of_reach(monkeypatch):
    s = _s("dynasty")
    for _ in range(4):
        _season(s, monkeypatch)
        assert s.challenge["status"] == "on"
    _season(s, monkeypatch)
    assert s.challenge["status"] == "lost"


def test_trades(monkeypatch):
    deal = {"1": [{"player_id": "a1"}], "2": [{"player_id": "a2"}]}
    assert ch.block_trade(_s("dead_phone"), deal)
    assert not ch.block_trade(_s("dynasty"), deal)
    s = _s("kids_only")
    assert "24" in ch.block_trade(s, deal)
    s.team_by_id["2"].roster[0].age = 22
    assert not ch.block_trade(s, deal)
    s = _s("small_budget")
    assert not ch.block_trade(s, deal)
    s.team_by_id["2"].roster[0].hit = 46.0
    assert "payroll" in ch.block_trade(s, deal)


def test_signings_and_keeping_your_own():
    s = _s("home_grown")
    me, lg = s.team_by_id["1"], s.sim.league
    assert ch.block_signing(lg, me, _p("x"), 2.0)
    assert not ch.block_signing(lg, me, me.roster[0], 9.0)
    assert not ch.block_signing(lg, s.team_by_id["2"], _p("x"), 2.0)
    s = _s("small_budget")
    assert ch.block_signing(s.sim.league, s.team_by_id["1"], _p("x"), 6.0)
    assert not ch.block_signing(s.sim.league, s.team_by_id["1"], _p("x"), 5.0)


def test_leaving_or_losing_the_job_ends_it():
    s = _s("dynasty")
    s.gm_job["status"] = "fired"
    ch.check_club(s)
    assert s.challenge["status"] == "lost" and s.sim.league._challenge is None
