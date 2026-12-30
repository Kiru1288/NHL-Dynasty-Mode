"""The war room: a plan, two scouts who disagree, stories with a truth behind them, and an honest record afterwards."""
from types import SimpleNamespace as NS

import pytest

from services import war_room as w


@pytest.fixture
def s(monkeypatch):
    from services import franchise_entry_draft as ED, franchise_scouting as F, user_season_alerts

    pos = ("C", "LW", "D", "RW", "D", "C", "G")
    E = [{"key": f"p{i}", "name": f"Kid Number{i}", "position": pos[i % 7], "rank": i, "team_name": "Town Bears", "region": ("North America", "Europe")[i % 2]} for i in range(1, 401)]
    pot = {e["key"]: 92 - e["rank"] * 0.08 + (9 if e["rank"] % 5 == 0 else -6 if e["rank"] % 5 == 1 else 0) for e in E}
    scouts = [{"id": "a", "name": "Ann Lee", "region": "North America", "accuracy": 80}, {"id": "b", "name": "Bo Ray", "region": "Europe", "accuracy": 60}, {"id": "g", "name": "Gil Tor", "region": "Goaltending", "accuracy": 70}]
    x = NS(session_id="t", user_team_id="1", season_calendar_year=2027, calendar_cursor=0, phase="regular", offseason_stage=None, draft_completed=False, draft_state={}, budget=1_000_000.0, spent=0.0, over={}, pops=[],
           team_by_id={str(i): NS(name=f"City Club{i}", roster=[]) for i in range(1, 33)}, sim=NS(league=NS(draft_pick_registry={})))
    monkeypatch.setattr(w, "_entries", lambda s: E)
    monkeypatch.setattr(w, "_truth", lambda s, pid: (60.0, pot[pid]))
    monkeypatch.setattr(w, "_scouts", lambda s: scouts)
    monkeypatch.setattr(w, "_money", lambda s: ({}, s.budget - s.spent))
    monkeypatch.setattr(w, "_overlay", lambda s, pid, grow=0.0, note="", **p: s.over.setdefault(pid, {}).update(p, note=note))
    monkeypatch.setattr(w, "_mark", lambda s, pid, key: None)
    monkeypatch.setattr(F, "_spend", lambda s, st, label, n: setattr(s, "spent", s.spent + n))
    monkeypatch.setattr(F, "_scout_personality", lambda s, sc: "tools")
    monkeypatch.setattr(F, "_scout_read", lambda s, sc, v, ch, seed: v + w._rng(s, seed).uniform(-8, 8))
    monkeypatch.setattr(F, "_private_record", lambda s, pid: {"skills": {"skating": 80, "defense": 50}})
    monkeypatch.setattr(F, "_projected_pick", lambda s: 12)
    monkeypatch.setattr(F, "_team_standings_slot", lambda s, t: int(t))
    monkeypatch.setattr(F, "get_team_scouting_profile", lambda s, t: {"red_flag_detection": 1.0 if t == "2" else 0.0})
    monkeypatch.setattr(ED, "calculate_team_needs", lambda s, t: [])
    monkeypatch.setattr(user_season_alerts, "_popup", lambda s, key, card: s.pops.append(card["headline"]))
    return x


def _run(s, day):
    s.calendar_cursor = day
    w.tick(s)
    return s.war_room


def test_the_season_brings_things_to_decide(s):
    st = _run(s, 20)
    assert not st["args"] and not st["stories"]
    st = _run(s, 200)
    assert [len(st[k]) for k in ("args", "stories", "tips", "guys")] == [3, 3, 4, 3]
    ids = [x["id"] for k in ("args", "stories", "tips") for x in st[k]]
    assert len(ids) == len(set(ids))
    assert len(s.pops) == 4
    before = str(st)
    w.tick(s)
    assert str(st) == before


def test_scouts_never_give_away_the_truth(s):
    _run(s, 200)
    s_args = [{k: v for k, v in x.items() if k not in w._HIDE} for x in s.war_room["args"] + s.war_room["stories"] + s.war_room["tips"]]
    assert all(not {"good", "true", "real", "lie"} & set(x) for x in s_args)


def test_backing_a_scout_is_free_and_sending_both_costs(s):
    a, b = _run(s, 110)["args"][:2]
    w.act(s, {"what": "arg", "id": a["id"], "key": "yes"})
    assert s.spent == 0 and s.over[a["id"]]["target"]
    w.act(s, {"what": "arg", "id": b["id"], "key": "both"})
    assert s.spent == w.BOTH and not b["answer"]
    _run(s, 110 + w.BOTH_DAYS)
    assert b["answer"] in ("good", "bad")
    with pytest.raises(ValueError):
        w.act(s, {"what": "arg", "id": a["id"], "key": "no"})


def test_looking_into_a_story_always_finds_the_truth(s):
    x = _run(s, 40)["stories"][0]
    w.act(s, {"what": "story", "id": x["id"], "key": "ask"})
    _run(s, 40 + w.ASK_DAYS)
    assert x["answer"] and not x["sure"]
    w.act(s, {"what": "story", "id": x["id"], "key": "look"})
    _run(s, 44 + w.LOOK_DAYS)
    assert x["sure"] and (x["answer"] == "yes") == x["true"]


def test_no_money_no_look(s):
    x = _run(s, 40)["stories"][0]
    s.spent = s.budget - 10
    with pytest.raises(ValueError):
        w.act(s, {"what": "story", "id": x["id"], "key": "look"})
    assert x["did"] == ""


def test_the_daily_update_never_starts_itself_again(s, monkeypatch):
    s.war_room, s._defer_prospect_sync, seen = None, False, []
    monkeypatch.setattr(w, "_entries", lambda x: seen.append(x._defer_prospect_sync) or [])
    s.calendar_cursor = 150
    w.tick(s)
    assert seen == [True] and s._defer_prospect_sync is False


def test_a_new_summer_does_not_spill_the_whole_year(s):
    s.phase, s.offseason_stage = "offseason", "next_season_reveal"
    assert not w._off(s)
    s.offseason_stage = "draft_combine"
    assert w._off(s)


def test_a_false_story_fools_weak_staffs_more(s):
    _run(s, 40)
    s.war_room["public"]["p9"] = {"by": -0.3, "true": False}
    assert w.shift(s, "1", "p9") == pytest.approx(-0.3)
    assert w.shift(s, "2", "p9") == pytest.approx(-0.075)
    s.war_room["public"]["p9"]["true"] = True
    assert w.shift(s, "2", "p9") == -0.3
    assert w.shift(s, "2", "p10") == 0


def test_the_draft_settles_everything_once(s):
    st = _run(s, 200)
    g = st["guys"][0]
    s.draft_state = {"draft_year": 2028, "completed_picks": [{"overall_pick": 20, "team_id": "1", "team_name": "City Club1", "prospect_id": g["id"]}]}
    w.settle(s)
    w.settle(s)
    assert sum(n for _, n in st["record"].values()) == 2 * 3 + 3
    assert "you took him" in g["end"]
    s.season_calendar_year = 2028
    assert w.speed(s, g["scout"]["id"]) == w.LOYAL
    assert w.state(s)["args"] == [] and w.state(s)["last"]["year"] == 2028 and w.state(s)["record"]
    s.season_calendar_year = 2029
    assert w.speed(s, g["scout"]["id"]) == 1.0


def test_chance_he_is_still_there():
    assert w._chance(5, 20) < 0.1 < 0.45 < w._chance(20, 20) < 0.55 < 0.9 < w._chance(40, 20)
