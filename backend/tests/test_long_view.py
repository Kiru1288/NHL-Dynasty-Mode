"""The long view: ranks come from finished seasons, and a sealed capsule opens on time with honest answers."""
from types import SimpleNamespace as NS

import pytest

from services import contract_economy as ce
from services import long_view as L


def man(i, ovr):
    return NS(id=str(i), ovr_=ovr, identity=NS(name=f"Man {i}", age=22))


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr_)
    monkeypatch.setattr(ce, "_player_pos", lambda p: "C")
    teams = {str(t): NS(team_id=str(t), abbreviation=f"T{t}", name=f"Club {t}", roster=[man(10 * t + i, 90 - i) for i in range(6)], ahl_roster=[], prospect_pool=[]) for t in (1, 2, 3)}
    book = {}
    monkeypatch.setattr(L, "_book", lambda s: book)
    return NS(user_team_id="1", team_by_id=teams, season_calendar_year=2026, phase="regular", standings=None, sim=None, book=book, shown_event_keys=set(), pending_ui_popups=[])


def season(order, cup):
    return {"champion_id": cup, "finalist_id": order[-1], "standings": {t: {"league_rank": i + 1, "pts": 110 - 10 * i, "made_playoffs": i < 2} for i, t in enumerate(order)}}


GUESS = {"do": "seal", "best": "11", "stay": ["12", "13", "14"], "club": "3", "cups": 1, "years": 3, "note": "hi"}


def test_chart_names_the_climber_and_the_faller(s):
    s.book.update({2026: season(["1", "2", "3"], "1"), 2027: season(["3", "2", "1"], "3")})
    d = L.chart(s)
    who = {x["title"]: x["id"] for x in d["stories"]}
    assert who["Biggest climb"] == "3" and who["Biggest fall"] == "1"
    assert next(c for c in d["clubs"] if c["id"] == "1")["ranks"] == [1, 3]


def test_every_question_needs_an_answer_and_only_one_capsule(s):
    for k, v in (("best", "99"), ("stay", ["12"]), ("club", "1"), ("years", 4), ("cups", 9)):
        assert not L.act(s, {**GUESS, k: v})["ok"]
    assert L.act(s, GUESS)["ok"] and not L.act(s, GUESS)["ok"]


def test_it_opens_on_time_and_checks_the_guesses(s):
    L.act(s, GUESS)
    s.season_calendar_year = 2028
    L.tick(s)
    assert L.state(s)["sealed"] and not L.state(s)["opened"]
    s.book.update({y: season(["3", "1", "2"], "1" if y == 2027 else "2") for y in (2026, 2027, 2028)})
    me = s.team_by_id["1"].roster
    me[0].ovr_ = 70                                   # his best man fell, so the second one is on top
    s.team_by_id["2"].roster.append(me.pop(4))
    s.season_calendar_year = 2029
    L.tick(s)
    o = L.state(s)["opened"][0]
    assert [c["ok"] for c in o["checks"]] == [True, True, True, False, True, True] and o["right"] == 5
    assert next(m for m in o["men"] if m["id"] == "14")["where"] == "Club 2" and next(m for m in o["men"] if m["id"] == "10")["now"] == 70
