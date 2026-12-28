"""Hockey cards: packs run out, prices follow the player, the shop costs more than it pays, and no money can be made by opening bought packs."""
from types import SimpleNamespace as NS

import pytest

from services import hockey_cards as H


@pytest.fixture
def s(monkeypatch):
    def man(i, t):
        return NS(id=f"{t}-{i}", pos="C", ovr=72 + (i * 7 + int(t)) % 20, age=19 + i, pot=88, identity=NS(name=f"Man {t}-{i}"), career_stats={"seasons": [{"season": 2020, "gp": 80}]} if i > 3 else None)

    clubs = {str(t): NS(team_id=str(t), name=f"Club {t}", roster=[man(i, str(t)) for i in range(23)], ahl_roster=[], prospect_pool=[], echl_roster=[]) for t in range(8)}
    monkeypatch.setattr(H, "_ce", lambda: NS(_player_ovr=lambda p: p.ovr, _player_age=lambda p: p.age, _player_pos=lambda p: p.pos))
    monkeypatch.setattr(H, "_pot", lambda p: p.pot)
    monkeypatch.setattr(H, "_abbr", lambda t: f"T{t.team_id}")
    monkeypatch.setattr("services.trade_trees._face", lambda p: {})
    return NS(user_team_id="1", team_by_id=clubs, season_calendar_year=2030, calendar_cursor=10, phase="regular", session_id="x", player_season_stats={})


def test_one_pack_a_week(s):
    assert len(H.act(s, {"do": "open"})["cards"]) == H.SIZE
    assert not H.act(s, {"do": "open"})["ok"]
    s.calendar_cursor += 7
    H.tick(s)
    H.tick(s)
    assert H.state(s)["packs"] == 1


def test_a_rookie_card_rises_with_the_player_and_keeps_most_of_its_peak(s):
    p = s.team_by_id["2"].roster[1]
    st = H.state(s)
    c = H._print(s, st, s.team_by_id["2"], p, H._rng(s, 1), rare=0.0)
    assert c["k"] == "rookie"
    st["own"].append(c)
    H._refresh(s, st)
    low = H.worth(s, c)
    p.ovr = 95
    H._refresh(s, st)
    high = H.worth(s, c)
    assert high > low * 3
    p.ovr = 70
    H._refresh(s, st)
    assert high * 0.4 < H.worth(s, c) < high


def test_no_free_money(s):
    st = H.state(s)
    st["money"] = 1e6
    for _ in range(300):
        H.act(s, {"do": "buy_pack"})
        for c in list(st["own"]):
            H.act(s, {"do": "sell", "id": c["id"]})
    assert st["money"] < 1e6, "opening bought packs and selling the cards must lose money"
    c = st["shop"][0]
    before = st["money"]
    H.act(s, {"do": "buy", "id": c["id"]})
    H.act(s, {"do": "sell", "id": c["id"]})
    assert st["money"] < before


def test_doubles_are_sold_and_one_stays(s):
    st = H.state(s)
    p = s.team_by_id["2"].roster[9]
    for _ in range(3):
        st["own"].append(H._print(s, st, s.team_by_id["2"], p, H._rng(s, 1), rare=0.0))
    assert H.act(s, {"do": "sell_extra"})["ok"] and len(st["own"]) == 1
