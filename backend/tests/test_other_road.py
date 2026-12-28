"""The other road: one decision taken back, the real games counted again."""
from types import SimpleNamespace as NS

import pytest

from services import hindsight as h
from services import other_road as o


def _p(pid):
    return NS(id=pid, name=pid, roster_type="NHL")


def _game(day, home, away, hg, ag, ot=False):
    return {"day": day, "iso": f"2027-11-{day:02d}", "home": home, "away": away, "hg": hg, "ag": ag, "ot": ot, "so": False, "scope": "regular_season"}


@pytest.fixture
def s(monkeypatch):
    teams = {t: NS(id=t, name=f"Club {t}", roster=[_p(f"{t}{i}") for i in range(3)]) for t in "1234"}
    games = [_game(d, "1", "2", 2, 3) for d in range(1, 9)] + [_game(9, "3", "1", 1, 6)]
    x = NS(user_team_id="1", season_calendar_year=2027, calendar_cursor=12, phase="post_cup", schedule=[], team_by_id=teams,
           box_score_book={"seasons": {"2027": {"games": {str(i): g for i, g in enumerate(games)}}}},
           standings=NS(records={t: NS(conference="East") for t in teams}), sim=NS(league=NS(trade_history=[])))
    h.state(x)["items"] = [{"key": "k", "kind": "trade", "day": 2027 * 400, "season": 2027, "iso": "2027-10-10", "club": "2",
                            "gave": [{"id": "20", "name": "Star"}], "got": [{"id": "11", "name": "Depth"}, {"pick": True, "id": "z", "year": 2028, "round": 1}]}]
    monkeypatch.setattr(h, "_ce", lambda: NS(_player_name=lambda p: p.name))
    monkeypatch.setattr(o, "_ce", lambda: NS(_player_name=lambda p: p.name))
    monkeypatch.setattr("services.player_rankings._cap", lambda p: 8.0 if p.id == "20" else 1.0)

    def strengths(s, moves):
        m = dict.fromkeys(teams, 0.55)
        if moves:
            assert moves["1"][0] == {"11"} and [p.id for p in moves["1"][1]] == ["20"]
            assert moves["2"][0] == {"20"} and [p.id for p in moves["2"][1]] == ["11"]
            m["1"], m["2"] = 0.70, 0.45
        return m, m, {}

    monkeypatch.setattr(o.sm, "_strengths", strengths)
    return x


def test_taking_back_a_bad_trade_wins_points(s):
    r = o.walk(s, "k")
    assert r["points"] > 1 and r["rival"]["points"] < 0 and r["cap"] == 7.0
    assert r["come"] == ["20"] and r["gone"] == ["11"] and r["skip"] == ["a round 1 pick"]
    assert r["turned"] and all(t["win"] and t["us"] < t["them"] for t in r["turned"])
    assert r["place"]["pts"][1] > r["place"]["pts"][0] and r["place"]["rank"][1] <= r["place"]["rank"][0]


def test_nothing_in_the_save_changes(s):
    before = {t: [p.id for p in c.roster] for t, c in s.team_by_id.items()}
    o.walk(s, "k")
    assert before == {t: [p.id for p in c.roster] for t, c in s.team_by_id.items()}


def test_a_win_stays_a_win_when_you_get_better():
    f, side = o._turn(_game(1, "1", "2", 4, 1), {"1": .5, "2": .5}, {"1": .7, "2": .5})
    assert f == 0
    f, side = o._turn(_game(1, "1", "2", 1, 4), {"1": .5, "2": .5}, {"1": .7, "2": .5})
    assert 0 < f < 1 and side == 1


def test_too_few_games(s):
    s.box_score_book["seasons"]["2027"]["games"] = {}
    with pytest.raises(ValueError):
        o.walk(s, "k")
