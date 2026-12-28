"""Bad blood: a real injury starts it, the answer is a real fight in the next meeting, and it settles honestly."""
import random
from types import SimpleNamespace as NS

import pytest

from app.sim_engine.gameplay.fights import roll_fights
from services import bad_blood as B
from services import contract_economy as ce


def man(i, ovr=80, strong=60):
    return NS(id=i, ovr_=ovr, identity=NS(name=f"Man {i}"), psych=NS(morale=0.6), _world_injury_event_count=0,
              ratings={k: strong for k in ("phy_strength", "phy_balance", "phy_aggression", "phy_checking")})


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr_)
    monkeypatch.setattr(ce, "_player_pos", lambda p: "C")
    monkeypatch.setattr(B, "_like", lambda *a: None)
    monkeypatch.setattr(B, "_cases", lambda s: [])
    teams = {t: NS(team_id=t, name=f"Club {t}", abbreviation=t, roster=[man(f"{t}{i}", 90 - i, 50 + 4 * i) for i in range(8)], ahl_roster=[]) for t in "ABC"}
    games = [NS(day=d, home_id=h, away_id=a, is_playoff=False) for d, h, a in ((10, "A", "B"), (30, "B", "A"), (50, "A", "B"))]
    return NS(user_team_id="A", team_by_id=teams, schedule=games, calendar_cursor=9, season_calendar_year=2026, phase="regular", session_id="x",
              game_results=[], pending_ui_popups=[], shown_event_keys=set())


def hurt(s, monkeypatch):
    B.state(s)
    s.calendar_cursor = 10
    p = s.team_by_id["A"].roster[0]
    p._world_injury_event_count, p._world_injury_cause = 1, "was slashed on the hand against Club B"
    monkeypatch.setattr(B, "_rng", lambda *a: NS(random=lambda: 0.0, choices=random.Random(1).choices, randint=lambda a, b: a))
    B.tick(s)
    return s.bad_blood["open"][0]


def play(s, day, winner="home", **ids):
    s.game_results.append({"home_id": "B" if day == 30 else "A", "away_id": "A" if day == 30 else "B", "day": day, "home_score": 2, "away_score": 4,
                           "fights": [{"home_player_id": ids["home"], "away_player_id": ids["away"], "winner": winner}] if ids else []})
    s.calendar_cursor = day + 1
    B.tick(s)


def test_an_injury_from_a_slash_starts_it(s, monkeypatch):
    f = hurt(s, monkeypatch)
    assert (f["tid"], f["victim"], f["meet"], f["home"]) == ("B", "A0", 30, False)
    assert B.heat(s, "B") == B.UP["them"]
    B.tick(s)
    assert len(s.bad_blood["open"]) == 1  # the same injury never counts twice


def test_the_fight_is_ordered_for_that_game_and_judged_by_it(s, monkeypatch):
    f = hurt(s, monkeypatch)
    assert not B.act(s, {"id": f["id"], "what": "fight", "man": "nobody"})["ok"]
    man = B._fighters(s, B._find(s, f["villain"])[0])[0]
    assert B.act(s, {"id": f["id"], "what": "fight", "man": man.id})["ok"]
    assert getattr(man, "_answer_to", None) is None
    s.calendar_cursor = 29
    B.tick(s)
    assert man._answer_to == f["villain"]
    play(s, 30, "away", home=f["villain"], away=man.id)
    assert man._answer_to is None and not s.bad_blood["open"]
    assert s.bad_blood["log"][-1]["good"] is True


def test_it_waits_once_when_he_does_not_dress(s, monkeypatch):
    f = hurt(s, monkeypatch)
    B.act(s, {"id": f["id"], "what": "fight", "man": B._fighters(s, B._find(s, f["villain"])[0])[0].id})
    s.calendar_cursor = 29
    B.tick(s)
    play(s, 30)
    assert s.bad_blood["open"][0]["meet"] == 50
    s.calendar_cursor = 49
    B.tick(s)
    play(s, 50)
    assert not s.bad_blood["open"] and s.bad_blood["log"][-1]["good"] is None


def test_silence_costs_and_peace_cools(s, monkeypatch):
    f = hurt(s, monkeypatch)
    before = s.team_by_id["A"].roster[0].psych.morale
    play(s, 30)
    assert s.bad_blood["log"][-1]["good"] is False and s.team_by_id["A"].roster[0].psych.morale < before
    s.bad_blood["log"].clear()
    s.season_calendar_year = 2027
    assert B.state(s)["heat"]["B"] == pytest.approx(B.UP["them"] * 0.6)


def test_a_planned_pair_always_fights_early():
    home, away = [man("h1"), man("h2")], [man("a1"), man("a2")]
    for seed in range(20):
        rows = roll_fights(random.Random(seed), home, away, lambda p, k: 50.0, mult=0.0, planned=(home[1], away[0]))
        assert [r["t"] <= 900 for r in rows if r["home"] is home[1] and r["away"] is away[0]] == [True]
    assert roll_fights(random.Random(1), home, away, lambda p, k: 50.0, mult=0.0) == []
