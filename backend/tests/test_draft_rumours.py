"""Draft rumours: a believed lie moves a man on that club's board, a found-out one backfires, and the checks tell the truth."""
from types import SimpleNamespace as NS

import pytest

from services import draft_rumours as d


@pytest.fixture
def s(monkeypatch):
    board = [{"key": f"p{i}", "name": f"Kid {i}", "position": "C", "rank": i + 1} for i in range(80)]
    kids = {f"p{i}": NS(id=f"p{i}", pot=93 - 0.13 * (i + 1) + (6 if i % 2 else -6)) for i in range(80)}
    monkeypatch.setattr(d, "_board", lambda s: board)
    monkeypatch.setattr(d, "_player", lambda s, pid: kids.get(pid))
    monkeypatch.setattr(d, "_pop", lambda *a: None)
    from services import hockey_schools as h

    monkeypatch.setattr(h, "_find", lambda s: {k: (v, "", "") for k, v in kids.items()})
    monkeypatch.setattr(h, "_pot", lambda p: p.pot)
    monkeypatch.setattr(d, "_ce", lambda: NS(_player_name=lambda p: p.id, _player_pos=lambda p: "C"))
    return NS(session_id="t", user_team_id="0", season_calendar_year=2028, calendar_cursor=70, phase="regular", draft_state={}, draft_completed=False,
              team_by_id={str(i): NS(name=f"Club {i}") for i in range(32)}, kids=kids)


def _tell(s, pid="p3", kind="doubt", way="press"):
    return d.act(s, {"do": "tell", "id": pid, "kind": kind, "way": way})


def test_only_the_clubs_that_believe_it_mark_him_down(s):
    _tell(s)
    r = s.rumours["mine"][0]
    r["leak"] = False
    assert 0 < len(r["believe"]) < 31 and "0" not in r["believe"]
    for t in s.team_by_id:
        assert d.shift(s, t, "p3") == (d.DOWN if t in r["believe"] else 0.0)
    assert d.shift(s, r["believe"][0], "p4") == 0.0
    _tell(s, "p9", "hype", "quiet")
    r2 = s.rumours["mine"][1]
    assert all(d.shift(s, t, "p9") == d.UP for t in r2["believe"])


def test_found_out_they_all_rate_him_higher_and_he_remembers(s):
    _tell(s)
    r = s.rumours["mine"][0]
    r["leak"] = True
    s.calendar_cursor += 1
    d.tick(s)
    assert not r["found"]
    s.calendar_cursor += d.LATE
    d.tick(s)
    assert r["found"] and s.rumours["trust"] == 45 and all(d.shift(s, t, "p3") == d.FOUND for t in s.team_by_id)
    assert d.pull(s.kids["p3"], NS(team_id="0"))[1] == d.GRUDGE and d.pull(s.kids["p3"], NS(team_id="1"))[1] == 0
    assert d.payload(s)["ways"][0]["believe"] < 10


def test_three_a_draft_once_each_and_none_during_it(s):
    _tell(s)
    with pytest.raises(ValueError):
        _tell(s)
    _tell(s, "p5")
    _tell(s, "p6")
    with pytest.raises(ValueError):
        _tell(s, "p7")
    s.rumours["mine"].pop()
    s.draft_state = {"draft_started": True, "draft_year": 2029}
    with pytest.raises(ValueError):
        _tell(s, "p7")
    assert not d.payload(s)["open"]


def test_their_rumours_can_be_checked_twice_and_the_answer_is_right(s):
    d.tick(s)
    rows = s.rumours["theirs"]
    assert len(rows) == 4 and {r["true"] for r in rows} == {True, False}
    for r in rows:
        assert (s.kids[r["id"]].pot < 93 - 0.13 * r["rank"]) == r["true"]
    assert all("true" not in x for x in d.payload(s)["theirs"])        # not given away before the check
    for r in rows[:2]:
        assert ("true" if r["true"] else "lie") in d.act(s, {"do": "check", "id": r["id"]})["message"]
    with pytest.raises(ValueError):
        d.act(s, {"do": "check", "id": rows[2]["id"]})


def test_the_new_season_writes_down_what_it_did(s):
    _tell(s)
    s.rumours["mine"][0]["leak"] = False
    s.kids["p3"].draft_overall_pick, s.kids["p3"].nhl_rights_team_id = 12, "0"
    s.season_calendar_year = 2029
    d.tick(s)
    old = s.rumours["old"][0]
    assert old["pick"] == 12 and old["mine"] and not s.rumours["mine"] and s.rumours["checks"] == d.CHECKS
