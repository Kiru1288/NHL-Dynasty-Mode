"""The room: friendships come from real things, and they matter."""
from types import SimpleNamespace as NS

import pytest

from services import the_room as r


def _p(pid, name, age=27, land="Canada", ovr=82, years=None):
    return NS(id=pid, name=name, age=age, ovr=ovr, position="C", identity=NS(birth_country=land), psych=NS(morale=0.7), contract={"years_remaining": years or 3})


@pytest.fixture
def s(monkeypatch):
    from services import contract_economy as ce, legacy_hall, trade_trees

    r._BIO.clear()
    monkeypatch.setattr(r.zlib, "crc32", lambda b: 10)
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr)
    monkeypatch.setattr(ce, "_player_age", lambda p: p.age)
    monkeypatch.setattr(ce, "_player_name", lambda p: p.name)
    monkeypatch.setattr(ce, "_player_pos", lambda p: p.position)
    monkeypatch.setattr(trade_trees, "_face", lambda p: {})
    old = [{"season": y, "league": "NHL", "team": "Metros", "gp": 70} for y in ("2022-23", "2023-24", "2024-25", "2025-26")]
    legacy = {"franchises": {}, "players": {"a": {"imported_seasons": old}, "b": {"imported_seasons": old}, "free": {"imported_seasons": old}}}
    monkeypatch.setattr(legacy_hall, "ensure_legacy", lambda s: legacy)
    mine = NS(team_id="1", name="Metros", roster=[_p("a", "Al"), _p("b", "Bo", 28), _p("c", "Cy", 38, "Latvia"), _p("d", "Di", 20, "Japan")], ahl_roster=[], echl_roster=[], prospect_pool=[])
    foe = NS(team_id="2", name="Rovers", roster=[_p("z", "Zed", 29, "Norway")], ahl_roster=[], echl_roster=[], prospect_pool=[])
    x = NS(user_team_id="1", season_calendar_year=2027, calendar_cursor=30, phase="regular", team_by_id={"1": mine, "2": foe},
           sim=NS(league=NS(free_agents=[_p("free", "Fred", 30, years=0)])), showcase_popups=[])
    x.pops = []
    monkeypatch.setattr(r, "_popup", lambda s, key, head, *a, **k: x.pops.append(head))
    return x


def test_old_teammates_are_close_and_strangers_are_not(s):
    a, b, c, d = s.team_by_id["1"].roster
    assert r.tie(s, a, b) >= r.CLOSE and r.tie(s, a, b) == r.tie(s, b, a)
    assert r.tie(s, a, c) < r.FRIEND
    p = r.payload(s)
    assert [m["name"] for m in p["groups"][0]] == ["Al", "Bo"] and {m["name"] for m in p["alone"]} == {"Cy", "Di"}
    assert p["groups"][0][0]["best"]["why"] == "4 seasons together"


def test_trading_a_friend_hurts_and_you_are_warned(s):
    r.tick(s)
    t = s.team_by_id["1"]
    assert r.trade_note(s, ["a"]) == "Bo will lose a close friend (Al). Their morale drops."
    assert r.trade_note(s, ["c"]) == ""
    a, b, c = t.roster[:3]
    t.roster.remove(a)
    s.team_by_id["2"].roster.append(a)
    was = c.psych.morale
    r.tick(s)
    assert b.psych.morale == pytest.approx(0.7 - 0.09) and c.psych.morale == was and s.pops == ["Bo lost a close friend"]


def test_sending_a_man_to_the_farm_is_not_a_goodbye(s):
    r.tick(s)
    t = s.team_by_id["1"]
    a = t.roster.pop(0)
    t.ahl_roster.append(a)
    r.tick(s)
    assert t.roster[0].psych.morale == 0.7 and not s.pops


def test_roommates_become_friends_and_the_lonely_lose_heart(s):
    r.tick(s)
    a, b, c, d = s.team_by_id["1"].roster
    d.identity.birth_country, d.age = "Latvia", 34
    r._BIO.clear()
    assert r.tie(s, c, d) < r.FRIEND
    r.act(s, {"do": "mate", "id": "c", "with": "d"})
    lonely = c.psych.morale
    for day in range(31, 110):
        s.calendar_cursor = day
        r.tick(s)
    assert r.tie(s, c, d) >= r.FRIEND and "Cy has a friend here now" in s.pops
    assert c.psych.morale > 0.45 and lonely <= 0.7


def test_a_call_brings_a_friend_closer(s):
    r.tick(s)
    t, fred = s.team_by_id["1"], s.sim.league.free_agents[0]
    text, pts = r.pal_factor(fred, t)
    assert "Al and Bo" in text and pts == 6.0
    assert r.pal_factor(fred, s.team_by_id["2"]) == ("", 0.0)
    row = r.payload(s)["calls"][0]
    assert row["name"] == "Fred" and r.ask_multiplier(fred, t) == 1.0
    r.act(s, {"do": "call", "id": "free", "with": row["friend_id"]})
    assert r.pal_factor(fred, t)[1] == 11.0 and r.ask_multiplier(fred, t) < 1.0 and r.ask_multiplier(fred, s.team_by_id["2"]) == 1.0
    with pytest.raises(ValueError):
        r.act(s, {"do": "call", "id": "free", "with": row["friend_id"]})
