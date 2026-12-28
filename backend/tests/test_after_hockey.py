"""Life after hockey: what a man thinks of you, what he does for you, and who he becomes."""
import random
from types import SimpleNamespace as NS

import pytest

from services import after_hockey as a


def _old(pid, gp=800, pos="D", captain=False):
    return {"player_id": pid, "name": f"Old {pid}", "position": pos, "age": 37, "games_played": gp, "points": 300, "captaincy_status": "captain" if captain else "", "final_team": "Club 1"}


def _career(*rows, cups=(), retired=2027):
    return {"seasons": [{"season": y, "team_id": t, "gp": g, "scope": "regular"} for y, t, g in rows], "championships": list(cups), "retired_season": retired}


@pytest.fixture
def s(monkeypatch):
    kid = NS(id="kid", name="Kid", age=19, pos="D", ovr=70.0)
    teams = {t: NS(id=t, name=f"Club {t}", roster=[], ahl_roster=[], echl_roster=[], prospect_pool=[]) for t in "123"}
    teams["1"].ahl_roster.append(kid)
    careers = {"love": _career((2026, "1", 82), (2027, "1", 80), cups=(2027,)), "sold": _career((2026, "1", 82), (2027, "2", 80)), "far": _career((2027, "3", 82))}
    x = NS(session_id="t", user_team_id="1", season_calendar_year=2027, calendar_cursor=230, phase="offseason", team_by_id=teams, player_season_stats={}, coaching={}, gm_career={"stints": [{"team_id": "1", "from": 2026, "to": None}]},
           retired_players_archive=[_old("love", captain=True), _old("sold"), _old("far")],
           sim=NS(league=NS(trade_history=[{"season_year": 2027, "moved_players": [{"asset_id": "sold", "source_team_id": "1", "acquiring_team_id": "2"}]}])))
    monkeypatch.setattr(a, "_careers", lambda s: careers)
    monkeypatch.setattr(a, "_popup", lambda *k, **v: None)
    monkeypatch.setattr(a, "_ce", lambda: NS(_player_age=lambda p: p.age, _player_name=lambda p: p.name, _player_pos=lambda p: p.pos, _player_ovr=lambda p: p.ovr))
    monkeypatch.setattr(a, "_can_learn", lambda p: p.ovr < 72)
    monkeypatch.setattr(a, "_lift", lambda s, p: p.ovr < 72 and not setattr(p, "ovr", p.ovr + 1))
    return x


def test_he_remembers(s):
    c = a._careers(s)
    love, sold, far = (a.bond(s, k, c) for k in ("love", "sold", "far"))
    assert love["v"] >= 40 and sold["v"] < -8 and far == {"v": 0, "gp": 0, "why": "Never played for you"}
    assert sold["why"] == "You traded him in 2027"


def test_only_friends_ask_and_only_once(s):
    a.tick(s)
    assert [x["id"] for x in s.after_hockey["asks"]] == ["love"]
    a.act(s, {"do": "no", "id": "love"})
    a.tick(s)
    assert s.after_hockey["asks"] == []


def test_a_taught_kid_grows_faster_until_it_ends(s):
    a.tick(s)
    kid = s.team_by_id["1"].ahl_roster[0]
    a.act(s, {"do": "teach", "id": "love", "kid": "kid"})
    s.season_calendar_year, s.phase = 2028, "regular"
    for day in (1, 60, 61, 190):                       # small steps and long jumps pay the same
        s.calendar_cursor = day
        a.tick(s)
    got = kid.ovr
    assert 71 <= got <= 72
    s.season_calendar_year = 2030                      # never past his ceiling
    for day in (100, 190):
        s.calendar_cursor = day
        a.tick(s)
    assert kid.ovr <= 72
    a.act(s, {"do": "stop", "id": "love"})
    assert s.after_hockey["tutors"] == {}


def test_a_kid_who_leaves_frees_the_teacher(s):
    a.tick(s)
    a.act(s, {"do": "teach", "id": "love", "kid": "kid"})
    s.team_by_id["1"].ahl_roster.clear()
    a.tick(s)
    assert s.after_hockey["tutors"]["love"]["kid"] == "" and s.after_hockey["tutors"]["love"]["last"] == "Kid"


def test_an_old_offer_runs_out(s):
    a.tick(s)
    s.season_calendar_year, s.phase, s.calendar_cursor = 2028, "regular", a.UNTIL + 1
    a.tick(s)
    assert s.after_hockey["asks"] == []


def test_a_rival_gm_with_a_grudge_wants_more(s):
    from app.sim_engine.trades.trade_market_adaptive import rubber_band_accept_bump as bump

    s.season_calendar_year = 2029
    s.after_hockey = {"met": ["love", "sold", "far"], "asks": [], "tutors": {"love": {"kid": ""}}, "scouts": {}, "no": [], "gms": {}, "for": "1"}
    names = {a.new_gm(s, "2", random.Random(i)) for i in range(30)}
    assert names == {None, "Old sold", "Old far"}
    t = s.team_by_id["2"]
    t._gm_bond = -40.0
    bad = bump(NS(), t, "2", day=10)
    t._gm_bond = 40.0
    assert bad > 0 > bump(NS(), t, "2", day=10)
