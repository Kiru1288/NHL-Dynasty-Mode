"""Box office: price, special nights, the building fund and loud nights."""
from types import SimpleNamespace as NS

import pytest

from services import box_office as b


@pytest.fixture
def s(monkeypatch):
    def club(i):
        return NS(name=f"T{i}", roster=[NS(id=f"p{i}{k}", name=f"P{i}{k}", ovr=90.0 - 4 * k, psych=NS(morale=0.6)) for k in range(5)], _fan_confidence=60.0)

    x = NS(session_id="t", user_team_id="1", season_calendar_year=2027, calendar_cursor=20, phase="regular", standings=None,
           team_by_id={str(i): club(i) for i in range(1, 5)},
           schedule=[NS(day=d, home_id="1" if d % 2 else str(2 + d % 3), away_id=str(2 + d % 3) if d % 2 else "1", is_playoff=False) for d in range(21, 121, 3)])
    ce = NS(_player_ovr=lambda p: p.ovr, _player_name=lambda p: p.name, _player_pos=lambda p: "C")
    monkeypatch.setattr(b, "_ce", lambda: ce)
    monkeypatch.setattr(b, "_club", lambda s: {"want": 0.95, "fans": 60.0, "seats": 18000, "fair": 100})
    monkeypatch.setattr(b, "_index", lambda s: 1.0)
    monkeypatch.setattr(b, "_date", lambda s, d: None)
    clubs = {"1": {"fund": 5.0}}
    from services import club_building
    monkeypatch.setattr(club_building, "ensure", lambda s: {"clubs": clubs})
    fans = []
    from services import gm_powers
    monkeypatch.setattr(gm_powers, "_effects", lambda s, t, p, e: fans.append(e["fan_confidence"]))
    x.clubs, x.fans = clubs, fans
    return x


def _play(s, to):
    b.tick(s)
    s.calendar_cursor = to
    b.tick(s)
    return b.state(s)


def test_the_usual_price_changes_nothing(s):
    st = _play(s, 121)
    assert abs(st["extra"]) < 0.01 and s.clubs["1"]["fund"] == 5.0 and not s.fans


def test_cheap_tickets_fill_seats_lose_money_and_win_fans(s):
    b.act(s, {"do": "price", "price": 70})
    st = _play(s, 121)
    assert st["extra"] < 0 and s.fans[-1] > 0 and s.clubs["1"]["fund"] < 5.0
    assert min(st["full"]) == 1.0


def test_dear_tickets_empty_seats_and_anger_fans(s):
    b.act(s, {"do": "price", "price": 160})
    st = _play(s, 121)
    assert max(st["full"]) < 0.7 and s.fans[-1] < 0


def test_the_fund_gets_one_third_and_never_goes_below_zero(s):
    b.act(s, {"do": "price", "price": 60})
    s.clubs["1"]["fund"] = 1.0
    st = _play(s, 121)
    assert s.clubs["1"]["fund"] == 0.0 and st["fund"] == -1.0
    s.clubs["1"]["fund"] = 4.0                 # new money from the owner is not eaten by old losses
    b.tick(s)
    assert s.clubs["1"]["fund"] == 4.0


def test_a_loud_night_helps_that_game_only(s):
    b.tick(s)
    b.act(s, {"do": "book", "day": 33, "kind": "loud"})
    assert b.night_edge(s, "1", 33) > 0 == b.night_edge(s, "1", 39)
    with pytest.raises(ValueError):
        b.act(s, {"do": "book", "day": 33, "kind": "kids"})      # one a night
    rival = b.state(s)["rival"]
    assert rival and all(len(v) <= 2 for v in rival.values()) and "1" not in rival
    t, days = next(iter(rival.items()))
    assert b.night_edge(s, t, days[0]) == b.EDGE


def test_a_traded_star_is_replaced_on_the_bobblehead(s):
    b.tick(s)
    b.act(s, {"do": "book", "day": 33, "kind": "star", "player_id": "p10"})
    s.team_by_id["1"].roster.pop(0)
    b.tick(s)
    assert b.state(s)["nights"][0]["pid"] == "p11"
    _play(s, 40)
    assert s.team_by_id["1"].roster[0].psych.morale > 0.65
    assert b.state(s)["log"][0]["name"] == "Bobblehead night"


def test_limits(s):
    b.tick(s)
    for d in (27, 33, 39):
        try:
            b.act(s, {"do": "book", "day": d, "kind": "kids"})
        except ValueError as e:
            assert d == 39 and "Twice" in str(e)
            break
    else:
        raise AssertionError("a third kids' night was allowed")
