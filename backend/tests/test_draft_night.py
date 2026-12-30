"""Draft night: the crowd, the card, the phone call and what it costs to break a promise."""
from types import SimpleNamespace as NS

import pytest

from services import draft_night as n


@pytest.fixture
def s(monkeypatch):
    from services import allstar, franchise_scouting as F, hockey_schools, user_season_alerts, war_room

    top = [{"key": f"p{i}", "name": f"Kid Number{i}", "position": "D" if i % 5 == 0 else "C"} for i in range(1, 61)]
    order = [{"overall_pick": i, "round": (i - 1) // 32 + 1, "team_id": str((i - 1) % 32 + 1)} for i in range(1, 65)]
    men = {e["key"]: NS(id=e["key"], traits=NS(patience=0.9, ambition=0.1), psych=NS(morale=0.5, confidence_level=0.5, coach_relationship=0.5)) for e in top}
    x = NS(session_id="t", user_team_id="3", season_calendar_year=2027, calendar_cursor=0, phase="offseason", offseason_stage="draft", draft_completed=False, war_room=None, wish={}, fans=0.0, pops=[], men=men,
           team_by_id={str(i): NS(name=f"City Club{i}", roster=[]) for i in range(1, 33)},
           draft_state={"draft_year": 2028, "draft_started": True, "overall_pick": 1, "draft_order": order, "public_draft_board": top, "completed_picks": []})
    monkeypatch.setattr(F, "_ensure_scouting_state", lambda s: {"prospects": s.wish})
    monkeypatch.setattr(war_room, "settle", lambda s: None)
    monkeypatch.setattr(allstar, "_fans", lambda s, t, by: setattr(s, "fans", s.fans + by))
    monkeypatch.setattr(hockey_schools, "_find", lambda s: {k: (p, "3", "") for k, p in s.men.items()})
    monkeypatch.setattr(user_season_alerts, "_popup", lambda s, k, c: s.pops.append(c["headline"]))
    monkeypatch.setattr(n, "floor", lambda s: [])
    return x


def _pick(s, no, rank, pos="C"):
    d = s.draft_state
    slot = d["draft_order"][no - 1]
    res = {"overall_pick": no, "round": slot["round"], "team_id": slot["team_id"], "team_name": f"City Club{slot['team_id']}", "prospect_id": f"p{rank}", "prospect_name": f"Kid Number{rank}", "position": pos, "final_rank": rank}
    d["completed_picks"].append(res)
    d["overall_pick"] = no + 1
    n.on_pick(s, res, {"points": 60, "gp": 50, "team_name": "Town Bears"})


def test_every_pick_gets_talked_about(s):
    for i in range(1, 11):
        _pick(s, i, i)
    p = n.payload(s)
    assert {x["no"] for x in p["feed"]} == set(range(1, 11))
    assert p["booth"]["no"] == 10 and all("{" not in x["text"] for x in p["feed"] + p["booth"]["lines"])
    for no in range(1, 11):
        who = [x["who"] for x in p["feed"] if x["no"] == no]
        assert len(who) == len(set(who))


def test_fans_like_a_bargain_and_hate_a_reach(s):
    _pick(s, 3, 1)
    assert n.night(s)["mood"] > 52
    s.draft_state.pop("night")
    s.draft_state["completed_picks"].clear()
    _pick(s, 3, 40)
    assert n.night(s)["mood"] < 45


def test_losing_your_man_hurts_at_most_twice(s):
    s.wish = {f"p{i}": {"watchlist": True} for i in range(1, 9)}
    s.user_team_id = "9"
    for i in range(1, 9):
        _pick(s, i, i)
    assert n.night(s)["mood"] == 44


def test_card_closes_and_pays(s):
    q = {x["key"]: x for x in n.card(s)["rows"]}
    n.act(s, {"what": "card", "q": "first", "key": "p1"})
    n.act(s, {"what": "card", "q": "goalie", "key": "no"})
    with pytest.raises(ValueError):
        n.act(s, {"what": "card", "q": "dee", "key": "seven"})
    _pick(s, 1, 1)
    with pytest.raises(ValueError):
        n.act(s, {"what": "card", "q": "first", "key": "p2"})
    for i in range(2, 65):
        s.draft_state["draft_completed"] = i == 64
        _pick(s, i, min(i, 60))
    assert set(q) == {"first", "man", "dee", "goalie"}
    assert n.card(s)["hit"] == 2 and s.scouting_prize == {"season": 2028, "amount": 2 * n.PRIZE}
    assert n.night(s)["end"]["paper"]["picks"][0]["no"] == 3


def test_the_call_and_the_promise(s):
    _pick(s, 3, 3)
    _pick(s, 35, 35)
    n.act(s, {"what": "call", "id": "p3", "key": "job"})
    assert s.men["p3"].psych.morale > 0.6 and len(s.draft_promises) == 1
    assert "before him" in n.act(s, {"what": "call", "id": "p35", "key": "one"})["message"] and s.men["p35"].psych.morale < 0.5
    with pytest.raises(ValueError):
        n.act(s, {"what": "call", "id": "p3", "key": "one"})
    s.season_calendar_year, s.phase, s.offseason_stage, s.calendar_cursor = 2028, "regular", None, n.PROMISE_DAY
    before = s.men["p3"].psych.morale
    n.tick(s)
    n.tick(s)
    assert s.pops == ["You promised Kid Number3 a job"] and s.men["p3"].psych.morale < before and not s.draft_promises


def test_a_kept_promise(s):
    _pick(s, 3, 3)
    n.act(s, {"what": "call", "id": "p3", "key": "job"})
    s.team_by_id["3"].roster.append(s.men["p3"])
    s.season_calendar_year, s.phase, s.offseason_stage, s.calendar_cursor = 2028, "regular", None, 30
    n.tick(s)
    assert s.pops == ["Kid Number3 got the job"] and s.men["p3"].psych.morale > 0.7
