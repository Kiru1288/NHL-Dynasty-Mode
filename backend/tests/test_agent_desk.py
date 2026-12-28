"""Agents: trust that follows what you do, favours, and friends in free agency."""
from types import SimpleNamespace as NS

import pytest

from services import agent_desk as ad
from services import contract_economy as ce


def _p(pid, ovr=80.0, age=27, pos="C", **kw):
    return NS(id=pid, name=pid, ovr=ovr, age=age, pos=pos, agent_id="kim", contract={"years_remaining": 1}, transactions=[], identity=NS(birth_country=kw.pop("country", "Canada")), **kw)


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr)
    monkeypatch.setattr(ce, "_player_age", lambda p, *a: p.age)
    monkeypatch.setattr(ce, "_player_name", lambda p: p.name)
    monkeypatch.setattr(ce, "_player_id", lambda p: p.id)
    monkeypatch.setattr(ce, "_position_bucket", lambda p, *a: p.pos)
    monkeypatch.setattr(ad, "_agent", lambda p, s=None: "kim")
    monkeypatch.setattr(ad, "_popup", lambda x, key, *a, **k: x.pops.append(key))
    monkeypatch.setattr(ad, "_hurt", lambda p: False)
    monkeypatch.setattr(ad, "_wants_out", lambda x: x.out)
    me = NS(team_id="1", id="1", roster=[_p(f"r{i}", 76 + i) for i in range(12)], ahl_roster=[_p("kid", 75, 21)])
    you = NS(team_id="2", id="2", roster=[_p("star", 90)], ahl_roster=[])
    lg = NS(teams=[me, you], free_agents=[], trade_history=[])
    monkeypatch.setattr(ce, "_find_player_in_league", lambda l, pid: next(((p, t) for t in l.teams for p in t.roster + t.ahl_roster if p.id == pid), (next((p for p in l.free_agents if p.id == pid), None), None)))
    return NS(session_id="t", season_calendar_year=2027, calendar_cursor=60, phase="regular", user_team_id="1", team_by_id={"1": me, "2": you}, sim=NS(league=lg), player_season_stats={}, pops=[], out={})


def _t(s):
    return round(ad.trust(s, "kim") * 100)


def test_offers_and_buyouts_move_trust(s):
    p = _p("x")
    fair = {"ok": True, "status": "accepted", "evaluation": {"want_aav_m": 5.0}}
    ad.after_contract(s, "offer", {"aav_m": 5.0}, fair, p)
    assert _t(s) == 59
    low = {"ok": True, "status": "rejected", "evaluation": {"want_aav_m": 5.0}}
    ad.after_contract(s, "offer", {"aav_m": 2.0}, low, p)
    ad.after_contract(s, "offer", {"aav_m": 2.1}, low, p)  # the same insult counts once
    assert _t(s) == 56
    ad.after_contract(s, "buyout", {}, {"ok": True}, p)
    assert _t(s) == 48
    ad.after_contract(s, "buyout", {}, {"ok": False}, p)
    assert _t(s) == 48


def _asked(s):
    st = ad.state(s)
    st["ask"] = {"kind": "callup", "player_id": "kid", "player": "kid", "agent": "kim", "text": "", "need": "", "ovr": 75, "gp0": 0, "until": ad._day(s) + 10}
    assert ad.act(s, {"do": "promise"})["ok"]
    return st


def test_a_kept_promise_earns_one_favour(s):
    st = _asked(s)
    ad.tick(s)
    assert st["jobs"]
    s.player_season_stats["kid"] = {"gp": 3}
    ad.tick(s)
    assert not st["jobs"] and st["owed"]["kim"] == 1 and _t(s) == 61


def test_a_broken_promise_costs_trust_and_earns_nothing(s):
    st = _asked(s)
    s.calendar_cursor += ad.JOB_DAYS
    ad.tick(s)
    assert not st["jobs"] and not st["owed"].get("kim") and _t(s) == 45


def test_a_favour_lowers_the_ask_for_your_club_only(s):
    from services.negotiation_meetings import demand_multiplier

    p = s.team_by_id["1"].roster[0]
    assert not ad.act(s, {"do": "discount", "agent": "kim", "player_id": p.id})["ok"]
    ad.state(s)["owed"]["kim"] = 1
    before = [demand_multiplier(p, t, "re-sign") for t in s.team_by_id.values()]
    assert ad.act(s, {"do": "discount", "agent": "kim", "player_id": p.id})["ok"]
    after = [demand_multiplier(p, t, "re-sign") for t in s.team_by_id.values()]
    assert after[0] == pytest.approx(before[0] * 0.9) and after[1] == before[1]
    assert ad.state(s)["owed"]["kim"] == 0


def test_calm_needs_a_real_trade_demand(s):
    ad.state(s)["owed"]["kim"] = 1
    assert not ad.act(s, {"do": "calm", "agent": "kim", "player_id": "r0"})["ok"]
    assert ad.state(s)["owed"]["kim"] == 1


def test_friends_follow_each_other(s):
    a, b, c = (_p(n, 84, country="Sweden") for n in "abc")
    lg = s.sim.league
    lg.free_agents = [a, b, c]
    ad.on_free_agency(s)
    assert len(ad.state(s)["pairs"]) == 1 and ad.pair_factor(b, s.team_by_id["1"])[1] == 0
    s.team_by_id["1"].roster.append(a)
    assert ad.pair_factor(b, s.team_by_id["1"])[1] == ad.PAIR_POINTS and ad.pair_factor(b, s.team_by_id["2"])[1] == 0


def test_trading_a_man_you_just_signed(s):
    ad.tick(s)
    p = s.team_by_id["1"].roster.pop(5)
    p.transactions.append({"type": "signing", "team_id": "1", "season": 2027})
    s.team_by_id["2"].roster.append(p)
    s.sim.league.trade_history.append({"trade_id": "t1", "moved_players": [{"asset_id": p.id, "source_team_id": "1", "destination_team_id": "2"}]})
    ad.tick(s)
    assert _t(s) == 49
    ad.tick(s)
    assert _t(s) == 49
