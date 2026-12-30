"""Life stories: the words fit together, a story runs start to end, and it really changes the player."""
import datetime
import random
import types

import pytest

from services import drama_events as D
from services import life_stories as L
from services import life_wants as W
from services.legacy_careers import SHAPES, _shape
from services.story_wording import WORDINGS, freshen, small_news

BASE = dict(age=26, ovr=80, pot=85, goalie=False, form=0, slump=False, hot=False, expiring=False, big=False, fresh=False,
            married=False, partnered=False, kids=False, confidence=55, morale=60, stress=25, character=55, volatility=40,
            coachability=55, resilience=50, competitiveness=50, sociability=50, ego=40)


def test_there_are_more_than_ten_thousand_storylines():
    n = L.count_storylines()
    assert n["storylines"] > 10000
    heads = [x["head"] for t in L.library().values() for k in ("S", "T+", "T-", "E4", "E3", "E2", "E1") for x in t[k]]
    assert len(heads) == len(set(heads))


@pytest.mark.parametrize("key", sorted(L.library()))
def test_every_story_can_be_told_to_the_end(key):
    t = L.library()[key]
    assert set(t["O"]) == {"support", "push", "space"}
    story = {"last": "Smith", "other_last": "Jones"}
    for part in ("S", "T+", "T-", "E4", "E3", "E2", "E1"):
        assert len(t[part]) >= 2
        for line in t[part]:
            text = L._fill(line["head"] + " " + line["text"], story)
            assert "{" not in text and "}" not in text
            if line["need"]:
                L._fits(line["need"], BASE, True)
    L._fits(t["cond"], BASE, True)


def test_goalies_are_never_told_a_scoring_story():
    goalie = {**BASE, "goalie": True}
    for t in L.library().values():
        if t["kind"] == "goalie" or not L._fits(t["cond"], goalie, True):
            continue
        for part in ("S", "T+", "T-", "E4", "E3", "E2"):
            assert [x for x in t[part] if L._open_to(x, {"other_last": "Jones"}, goalie)], (t["key"], part)


def test_how_you_handle_him_depends_on_who_he_is():
    shaken, fierce, old = {**BASE, "confidence": 30, "stress": 60}, {**BASE, "competitiveness": 80, "confidence": 75}, {**BASE, "age": 33, "coachability": 30}
    assert L.choice_value("support", shaken) > 0.3 > L.choice_value("push", shaken)
    assert L.choice_value("push", fierce) > L.choice_value("support", fierce)
    assert L.choice_value("space", old) > L.choice_value("support", old)


def _world(monkeypatch):
    now = [datetime.date(2026, 11, 1)]
    ovr = {}
    players = [types.SimpleNamespace(id=f"p{i}", retired=False, identity=types.SimpleNamespace(name=f"Al Man{i}", age=20 + i), contract={}) for i in range(12)]
    for p in players:
        ovr[p.id] = 78.0
    team = types.SimpleNamespace(team_id="1", name="Senators", abbreviation="OTT", roster=players, ahl_roster=[])
    s = types.SimpleNamespace(user_team_id="1", season_calendar_year=2026, sim=types.SimpleNamespace(league=types.SimpleNamespace(teams=[team])),
                              team_by_id={"1": team}, session_id="t", storyline_events=[], legacy={}, player_season_stats={}, universe_players={})
    monkeypatch.setattr(D, "_today_iso", lambda _s: now[0].isoformat())
    monkeypatch.setattr(D, "_ovr", lambda p: ovr[p.id])
    monkeypatch.setattr(D, "_pos", lambda p: "F")
    monkeypatch.setattr(D, "_temp_ovr", lambda *a, **k: None)
    monkeypatch.setattr(D, "_clear_temp", lambda *a, **k: None)
    monkeypatch.setattr(D, "_psych", lambda *a, **k: None)
    monkeypatch.setattr(D, "_chem", lambda *a, **k: None)
    monkeypatch.setattr(D, "_record", lambda ses, ev, **k: ses.storyline_events.append(ev))
    monkeypatch.setattr(L, "_potential", lambda p, o: 90.0)
    import services.legacy_hall as H
    monkeypatch.setattr(H, "ensure_legacy", lambda ses: ses.legacy)
    from app.sim_engine.progression import development, league_level
    monkeypatch.setattr(development, "player_is_transcendent", lambda p: False)

    def shift(p, d, seed=""):
        ovr[p.id] += d
        return d
    monkeypatch.setattr(league_level, "shift_overall", shift)
    return s, now, ovr


def _run(s, now, days):
    for _ in range(days):
        now[0] += datetime.timedelta(1)
        L.tick(s)


def test_a_season_of_stories(monkeypatch):
    s, now, ovr = _world(monkeypatch)
    _run(s, now, 200)
    st = s.life_stories
    assert len(st["done"]) >= 6
    assert max(len(x["chapters"]) for x in st["done"]) == 3
    assert any(abs(o - 78.0) >= 1 for o in ovr.values()), "stories never moved a rating"
    assert all(abs(v) <= L.SEASON_CAP + 0.01 for v in st["moved"].values())
    assert len(set(st["paths"])) == len(st["paths"]), "the same storyline ran twice"
    book = s.legacy["life_stories"]
    assert book and all(c["ending"] and c["start"] for r in book.values() for c in r["chapters"])


def test_a_question_does_not_wait_for_ever(monkeypatch):
    s, now, _ = _world(monkeypatch)
    _run(s, now, 200)
    asked = [e for e in s.storyline_events if e["id"].endswith("_turn")]
    waiting = [e for e in asked if e.get("requires_action")]
    assert asked and len(waiting) <= L.USER_ACTIVE


def test_your_decision_is_kept(monkeypatch):
    s, now, _ = _world(monkeypatch)
    while not any(x.get("ask") for x in L._state(s)["active"].values()):
        _run(s, now, 1)
    ev = next(e for e in reversed(s.storyline_events) if e.get("requires_action"))
    assert L.choose(s, ev, "support") and not L.choose(s, ev, "push")


def test_wishes_and_fears_have_words_and_checks():
    now = {k: 0.0 for k in ("g", "a", "pts", "gp", "ppg", "gwg", "hit", "blk", "pim", "so", "w", "ga", "tgp", "tw", "run", "skid", "belong", "coach", "hurt")}
    for _id, words, days, who, check in W.WANTS + W.FEARS:
        assert words and days > 0
        who({**BASE})
        assert check(now, dict(now)) is None, _id


def test_career_titles():
    ch = lambda *g: [{"grade": x} for x in g]
    assert _shape(ch(3, 2)) == "steady" and _shape(ch(1, 4)) == "back" and _shape(ch(4, 1)) == "rise_fall"
    assert _shape(ch(4)) == "made" and _shape(ch(1)) == "broke" and _shape(ch(4, 4)) == "climb" and _shape(ch(1, 1)) == "slide"
    assert {"steady", "back", "rise_fall", "made", "broke", "climb", "slide"} == set(SHAPES)


def test_routine_news_is_worded_differently_each_time():
    s = types.SimpleNamespace(user_team_id="1", universe_players={"star": {"overall": 90}})
    for kind, (_p, ways) in WORDINGS.items():
        sample = ways[0].format(n="Bo Ek", g="5", r=" (1-2-3)")
        said = []
        for _ in range(len(ways)):
            ev = {"headline": sample}
            freshen(s, ev)
            said.append(ev["headline"])
        assert len(set(said)) == len(ways), kind
    assert small_news(s, {"type": "injury", "team_id": "2", "player_id": "x"})
    assert not small_news(s, {"type": "injury", "team_id": "1", "player_id": "x"})
    assert not small_news(s, {"type": "injury", "team_id": "2", "player_id": "star"})
