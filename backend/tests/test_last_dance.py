"""One last year: who says it, what each goodbye costs or gives, and that he really goes in June."""
from types import SimpleNamespace as NS

import pytest

from services import contract_economy as ce
from services import last_dance as L


def man(i, age, ovr=85, exp=2027):
    return NS(id=i, ovr_=ovr, exp=exp, identity=NS(name=f"Man {i}", age=age), psych=NS(morale=0.6))


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr_)
    monkeypatch.setattr(ce, "_player_pos", lambda p: "C")
    monkeypatch.setattr(ce, "_contract_expiry_year", lambda p: p.exp)
    monkeypatch.setattr(L, "_career", lambda s, p: {"totals": {"gp": 1200, "g": 400, "pts": 1000}, "seasons": 17, "next": None})
    monkeypatch.setattr(L, "WANTS", {36: 1.1, 37: 1.1, 38: 1.1, 39: 1.1})
    s_fans = []
    monkeypatch.setattr(L, "_fans", lambda s, tid, by: s_fans.append((tid, by)))
    monkeypatch.setattr(L, "_agents", lambda *a: s_fans.append(("agents", a[1])))
    from services import bad_blood, gm_career

    monkeypatch.setattr(bad_blood, "_like", lambda *a: s_fans.append(("like", a[1])))
    monkeypatch.setattr(gm_career, "_days_to_deadline", lambda s: 60 - s.calendar_cursor)
    monkeypatch.setattr(gm_career, "_wire", lambda *a: None)
    teams = {t: NS(team_id=t, name=f"Club {t}", abbreviation=t, roster=[man(f"{t}old", 38), man(f"{t}kid", 20, 78), man(f"{t}mid", 28, 80 + 2 * k), man(f"{t}long", 38, 85, 2029)], ahl_roster=[])
             for k, t in enumerate("ABCDE")}
    teams["B"].roster[0].ovr_ = 70                                   # too far gone for a press conference
    games = [NS(day=d, home_id="A", away_id="C", is_playoff=False) for d in range(20, 100, 4)] + [NS(day=101, home_id="C", away_id="A", is_playoff=False)]
    return NS(user_team_id="A", team_by_id=teams, schedule=games, calendar_cursor=12, season_calendar_year=2026, phase="regular", session_id="x", player_season_stats={},
              pending_ui_popups=[], shown_event_keys=set(), fans=s_fans)


def go(s, day, gp=None):
    s.calendar_cursor = day
    if gp is not None:
        s.player_season_stats["Aold"] = {"gp": gp}
    L.tick(s)


def me(s):
    return next(m for m in s.last_dance["men"] if m["mine"])


def test_only_old_men_whose_contract_ends_say_it(s):
    go(s, 12)
    assert {m["pid"] for m in s.last_dance["men"]} == {"Aold", "Cold", "Dold", "Eold"}
    assert me(s)["clubs"] == ["E", "D", "C"] and me(s)["kid"]["id"] == "Akid"
    assert L.leaving(s, s.team_by_id["A"].roster[0]) and not L.leaving(s, s.team_by_id["A"].roster[3])
    s.team_by_id["A"].roster[0].exp = 2028                            # he signed again: he changed his mind
    assert not L.leaving(s, s.team_by_id["A"].roster[0])


def test_the_tour_goes_sour_when_he_sits(s):
    go(s, 12)
    assert L.act(s, {"pid": "Aold", "what": "tour"})["ok"]
    assert not L.act(s, {"pid": "Aold", "what": "quiet"})["ok"]
    go(s, 21, 1)
    go(s, 25, 2)
    assert me(s)["sat"] == 0
    go(s, 29, 2)
    assert me(s)["sat"] == 1 and s.fans[-1] == ("A", -3.0)
    assert L.draw(s, NS(home_id="A", away_id="C", day=96)) == 1.12 and L.draw(s, NS(home_id="A", away_id="C", day=20)) == 1.0


def test_a_cup_team_is_found_or_he_is_let_down(s):
    from app.sim_engine.trades.clause_consent import clause_trade_permission as ok

    go(s, 12)
    p = s.team_by_id["A"].roster[0]
    p.contract = {"nmc": True, "ntc": True, "no_movement_clause": True, "clause": "NMC"}
    L.act(s, {"pid": "Aold", "what": "chase"})
    assert ok(p, source_team_id="A", destination_team_id="E")["allowed"]
    go(s, 61)
    assert s.last_dance["log"][-1]["good"] is False and p._last_wish is None


def test_he_goes_where_he_asked(s):
    go(s, 12)
    L.act(s, {"pid": "Aold", "what": "chase"})
    p = s.team_by_id["A"].roster.pop(0)
    s.team_by_id["E"].roster.append(p)
    go(s, 30)
    assert s.last_dance["log"][-1]["good"] is True
    go(s, 61)
    assert len(s.last_dance["log"]) == 1


def test_silence_means_no_fuss_and_a_visitor_can_be_honoured(s):
    go(s, 12)
    go(s, 22)
    assert me(s)["plan"] == "quiet"
    go(s, 95)
    assert [m["pid"] for m in L.waiting(s)] == ["Cold"]
    assert L.act(s, {"pid": "Cold", "what": "yes"})["ok"] and ("like", "C") in s.fans
    go(s, 97)
    assert any(r["pid"] == "Cold" and r["good"] for r in s.last_dance["log"])


def test_nobody_vanishes_before_the_retirement_screen(monkeypatch):
    """The year-end growth step used to retire about 20 veterans a year on its own: no talk, no honours, no cap."""
    import random

    import run_sim as rs

    monkeypatch.setattr(rs, "_run_player_progression", lambda p, rng: (p, True))
    old = NS(retired=False, retirement_reason=None)
    rs._run_player_progression_pass([NS(roster=[old])], random.Random(1), None, retire=False)
    assert old.retired is False
    rs._run_player_progression_pass([NS(roster=[old])], random.Random(1), None)
    assert old.retired is True
