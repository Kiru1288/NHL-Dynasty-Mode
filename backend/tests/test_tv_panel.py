"""The TV panel: everybody answers the same questions, picks close, points are fair, proving them wrong counts."""
from types import SimpleNamespace as NS

import pytest

from services import tv_panel as t


def _p(i, ovr, pos="C"):
    return NS(id=f"P{i}", ovr=ovr, pos=pos, age=26)


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(t, "_ce", lambda: NS(_player_ovr=lambda p: p.ovr, _player_pos=lambda p: p.pos, _player_name=lambda p: f"Man {p.id}", _player_age=lambda p: p.age))
    monkeypatch.setattr("services.rival_gm._strength", lambda c: sum(p.ovr for p in c.roster) / len(c.roster))
    pops, cheers = [], []
    monkeypatch.setattr(t, "_pop", lambda s, k, h, b, g: pops.append((k, h, b)))
    monkeypatch.setattr(t, "_cheer", lambda s, n: cheers.append(n))
    book = {"seasons": {}}
    monkeypatch.setattr("services.legacy_hall.ensure_legacy", lambda s: book)
    T = {str(i): NS(name=f"Club {i}", division="ABCD"[i % 4], roster=[_p(i * 100 + k, 90 - i + (k == 0) * 5) for k in range(18)]) for i in range(32)}
    return NS(session_id="t", user_team_id="30", season_calendar_year=2028, calendar_cursor=0, phase="preseason", team_by_id=T, player_season_stats={}, coaching={"log": []},
              standings=NS(records={k: NS(points=0, wins=0, gp=0) for k in T}), pops=pops, cheers=cheers, book=book)


def _finish(s, order, champion):
    s.book["seasons"]["2028"] = {"champion_id": champion, "standings": {k: {"pts": 130 - 2 * i, "w": 60 - i} for i, k in enumerate(order)}}
    s.phase = "post_cup"
    t.tick(s)


def test_everybody_answers_every_question(s):
    t.tick(s)
    P = t.payload(s)
    assert P["open"] and len(P["qs"]) == 9 and s.pops[0][0] == "open"
    for q in P["qs"]:
        assert sorted(w for o in q["options"] for w in o["by"]) == sorted(t.PEOPLE)
    t.tick(s)
    assert len(s.pops) == 1
    assert t.act(s, {"q": "cup", "option": "0"})["left"] == 8
    for bad in ({"q": "cup", "option": "31"}, {"q": "x", "option": "0"}):
        with pytest.raises(ValueError):
            t.act(s, bad)
    s.phase, s.calendar_cursor = "regular", t.CLOSE + 1
    with pytest.raises(ValueError):
        t.act(s, {"q": "cup", "option": "1"})


def test_right_answers_are_points_and_beating_them_all_is_remembered(s):
    t.tick(s)
    for q, o in {"div:A": "0", "div:B": "1", "div:C": "2", "div:D": "3", "cup": "4", "last": "31", "you": "low", "fired": "29"}.items():
        t.act(s, {"q": q, "option": o})
    s.phase, s.calendar_cursor = "regular", 60
    s.player_season_stats = {"P0": {"g": 30, "a": 40}, "P100": {"g": 1, "a": 2}}
    s.coaching["log"] = [{"season": 2028, "day": 50, "title": "CLB fire B", "team_id": "28"}, {"season": 2028, "day": 40, "title": "CLB fire A", "team_id": "29"}, {"season": 2027, "day": 3, "title": "X fire Y", "team_id": "1"}]
    t.tick(s)
    assert s.tv_panel["lead"]["name"] == "Man P0" and s.tv_panel["fired"] == "29"
    s.player_season_stats = {}                                  # wiped before the season is judged
    _finish(s, [str(i) for i in range(32)], "4")
    y = s.tv_panel["past"][0]
    assert y["me"] == 4 + 3 + 2 + 2 + 2 and y["won"] and t.payload(s)["wins"] == 1 and s.cheers == [1.0]
    s.season_calendar_year, s.phase, s.calendar_cursor = 2029, "preseason", 0
    t.tick(s)
    assert s.tv_panel["season"] == 2029 and not s.tv_panel["you"] and len(s.tv_panel["past"]) == 1


def test_proving_them_wrong_about_your_club(s):
    t.tick(s)
    assert min(s.tv_panel["place"].values()) >= 5
    _finish(s, ["30"] + [str(i) for i in range(32) if i != 30], "30")
    assert s.tv_panel["past"][0]["wrong"] == 1 and s.cheers == [2.0] and "first" in s.pops[-1][2]


def test_a_job_change_or_a_missing_season_breaks_nothing(s):
    t.tick(s)
    s.user_team_id = "3"
    _finish(s, [str(i) for i in range(32)], "0")
    assert s.tv_panel["past"][0]["wrong"] == 0 and t.payload(s)["done"]
    s.book["seasons"].clear()
    s2 = NS(**{**vars(s), "tv_panel": None, "phase": "preseason"})
    t.tick(s2)
    s2.season_calendar_year, s2.phase, s2.calendar_cursor = 2030, "regular", 50
    t.tick(s2)
    assert t.payload(s2)["done"] and not s2.tv_panel["past"]
