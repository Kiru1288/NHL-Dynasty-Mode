"""All-Star weekend: everyone is represented, the push helps, the ratings decide, resting works, bids cost only the winner."""
import datetime as dt
from types import SimpleNamespace as NS

import pytest

from services import allstar as a


def _p(i, ovr, pos, **r):
    return NS(id=f"P{i}", ovr=float(ovr), pos=pos, age=26, ratings={k: float(ovr) for E in a.EVENTS.values() for k in E["keys"]} | r, psych=NS(morale=0.5))


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(a, "_ce", lambda: NS(_player_ovr=lambda p: p.ovr, _player_pos=lambda p: p.pos, _player_name=lambda p: f"Man {p.id}", _player_age=lambda p: p.age))
    monkeypatch.setattr(a, "_hurt", lambda p: getattr(p, "hurt", False))
    monkeypatch.setattr(a, "_held", lambda sy: sy % 2 == 0)
    monkeypatch.setattr(a, "_club_case", lambda s, st, t: {"fans": 60, "rooms": 3.0, "last": None, "score": 1.0})
    monkeypatch.setattr(a, "_index", lambda s: 1.0)
    monkeypatch.setattr(a, "_face", lambda p: {})
    pops, fans, clubs = [], [], {str(i): {"fund": 10.0, "rooms": {}} for i in range(32)}
    monkeypatch.setattr(a, "_pop", lambda s, k, h, b, g: pops.append((k, h)))
    monkeypatch.setattr(a, "_fans", lambda s, t, n: fans.append((t, n)))
    monkeypatch.setattr("services.club_building.ensure", lambda s: {"clubs": clubs})
    T = {str(i): NS(name=f"Club {i}", abbreviation=f"C{i}", division="ABCD"[i % 4], roster=[_p(i * 100 + k, 88 - i * 0.4 - k * 0.7, "FFFFFFFDDDDGG"[k]) for k in range(13)]) for i in range(32)}
    d0 = dt.date(2028, 10, 1)
    return NS(session_id="t", user_team_id="3", season_calendar_year=2028, calendar_cursor=0, phase="regular", team_by_id=T, player_season_stats={},
              nhl_calendar=[{"iso": (d0 + dt.timedelta(days=i)).isoformat()} for i in range(200)], pops=pops, fans=fans, clubs=clubs)


def _to(s, m, d):
    s.calendar_cursor = (dt.date(2029 if m < 9 else 2028, m, d) - dt.date(2028, 10, 1)).days
    a.tick(s)


def test_every_club_goes_and_the_push_picks_who(s):
    a.tick(s)
    c = a.payload(s)["cands"]
    out = next(x for x in c if not x["in"])
    assert c[0]["in"] and out["ahead"] >= 1
    a.act(s, {"do": "push", "player_id": out["id"]})
    assert next(x for x in a.payload(s)["cands"] if x["id"] == out["id"])["in"]
    _to(s, 1, 16)
    P = a.payload(s)
    assert P["step"] == "named" and out["id"] in [m["id"] for m in P["mine"]] and s.pops[-1][0] == "named"
    for men in P["teams"].values():
        assert len(men) == 11 and sum(m["pos"] == "G" for m in men) == 2 and len({m["abbr"] for m in men}) == 8
    with pytest.raises(ValueError):
        a.act(s, {"do": "push", "player_id": c[0]["id"]})


def test_the_night_is_fair_and_played_once(s):
    s.team_by_id["3"].roster[0].ratings.update(skg_speed=140.0, skg_acceleration=140.0, skg_explosiveness=140.0)
    a.tick(s)
    _to(s, 1, 16)
    i = "P300"
    with pytest.raises(ValueError):
        a.act(s, {"do": "events", "player_id": i, "events": ["fast", "shot", "aim"]})
    a.act(s, {"do": "events", "player_id": i, "events": ["fast"]})
    _to(s, 2, 1)
    N = s.allstar["night"]
    use = {}
    for e in N["events"]:
        assert len(e["rows"]) == 6
        v = [r["val"] for r in e["rows"]]
        assert v == sorted(v, reverse=not a.EVENTS[e["key"]]["low"])
        for r in e["rows"]:
            use[r["id"]] = use.get(r["id"], 0) + 1
    assert max(use.values()) <= 2 and use[i] == 1 and N["events"][0]["rows"][0]["id"] == i
    assert len(N["games"]) == 3 and all(g["x"] != g["y"] for g in N["games"]) and N["champ"] in (N["games"][-1]["a"], N["games"][-1]["b"])
    for g in N["games"]:
        for t, n in ((g["a"], g["x"]), (g["b"], g["y"])):
            assert sum(x["n"] for x in g["goals"][t]) == n - (1 if g["so"] and n == max(g["x"], g["y"]) else 0)
    _to(s, 2, 2)
    assert s.allstar["night"] is N and len(s.allstar["past"]) == 1 and a.weekend(s)["mvp_name"]
    assert a.payload(s)["step"] == "over"


def test_a_man_who_rests_or_is_hurt_is_replaced(s):
    a.tick(s)
    _to(s, 1, 16)
    i = a.payload(s)["mine"][0]["id"]
    a.act(s, {"do": "rest", "player_id": i, "rest": True})
    other = next(x for x in s.allstar["teams"]["A"])
    next(p for t in s.team_by_id.values() for p in t.roster if p.id == other).hurt = True
    _to(s, 2, 1)
    men = [x for ids in s.allstar["teams"].values() for x in ids]
    assert i not in men and other not in men and len(men) == 44


def test_only_the_winner_pays_and_the_host_earns(s):
    s.season_calendar_year = 2027                              # no weekend: still a bid for the next one
    s.nhl_calendar = [{"iso": (dt.date(2027, 10, 1) + dt.timedelta(days=i)).isoformat()} for i in range(200)]
    a.tick(s)
    assert a.payload(s)["step"] == "none" and a.payload(s)["hosting"]["year"] == 2029
    a.act(s, {"do": "bid", "level": "huge"})
    s.calendar_cursor = 170
    a.tick(s)
    won = s.allstar["hosts"][2028] == "3"
    assert s.clubs["3"]["fund"] == (3.0 if won else 10.0) and s.pops[-1][0] == "host:2028"
    s.allstar["hosts"][2028] = "3"
    before = s.clubs["3"]["fund"]
    s.season_calendar_year, s.calendar_cursor = 2028, 0
    s.nhl_calendar = [{"iso": (dt.date(2028, 10, 1) + dt.timedelta(days=i)).isoformat()} for i in range(200)]
    a.tick(s)
    _to(s, 2, 1)
    assert s.clubs["3"]["fund"] == before + 5.0 and a.pull(None, s.team_by_id["3"])[1] > 0 and a.pull(None, s.team_by_id["9"])[1] == 0


def test_a_save_opened_in_march_has_no_weekend(s):
    _to(s, 3, 1)
    assert a.payload(s)["step"] == "missed" and not s.pops
