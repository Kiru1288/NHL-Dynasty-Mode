"""Community challenges: codes from strangers, what can be played, the list, and building the club."""
import base64
import json
import zlib
from types import SimpleNamespace as NS

import pytest

from services import challenge_maker as cm
from services import challenges as ch


def _club(abbr, base):
    row = lambda i, pos, o: {"id": f"{abbr}{i}", "n": f"{abbr} {i}", "p": pos, "a": 25, "o": o, "t": o + 2, "h": 3.0, "y": 2}  # noqa: E731
    men = [row(i, "C" if i % 2 else "W", base) for i in range(13)] + [row(20 + i, "D", base) for i in range(7)] + [row(40 + i, "G", base) for i in range(2)]
    return {"abbr": abbr, "name": abbr, "pay": 66.0, "players": men + [{**row(60, "C", 60), "farm": 1}]}


@pytest.fixture(autouse=True)
def files(monkeypatch, tmp_path):
    monkeypatch.setenv("CHALLENGE_LIBRARY_DIR", str(tmp_path))
    monkeypatch.setenv("CHALLENGE_MEDALS_FILE", str(tmp_path / "medals.json"))
    cm._write("challenge_rosters.json", {"season": 2026, "cap": 104.0, "clubs": [_club("AAA", 80), _club("BBB", 86), _club("CCC", 76)]})


def _raw(**k):
    return {"title": "One man band", "club": "AAA", "goal": "cup", "seasons": 4, "maker": "Puck", **k}


def _pack(d):
    return cm.PREFIX + base64.urlsafe_b64encode(zlib.compress(json.dumps(d).encode())).decode()


def test_a_code_brings_back_the_same_challenge():
    c = cm.clean(_raw(rules={"no_trades": True, "budget": 0.85}, made=[{"n": "Ace", "p": "G", "a": 20, "o": 91, "t": 95, "h": 2, "y": 3}],
                      out=[{"id": "AAA0", "n": "AAA 0"}], edit={"AAA1": {"n": "AAA 1", "o": 60, "t": 70, "h": 1, "y": 2}}, picks=2))
    back = cm.decode("Try this!\n " + cm.encode(c))
    assert back == c and back["by"] == [2, 3, 4]


@pytest.mark.parametrize("bad", ["", "hello", cm.PREFIX + "%%%", cm.PREFIX + "A" * 30000, _pack([1]), _pack({"title": "abc"}), _pack(_raw())[:-9],
                                 _pack({"title": "x" * 200_000})])
def test_a_broken_code_is_refused(bad):
    with pytest.raises(cm.BadChallenge):
        cm.decode(bad)


def test_values_from_a_stranger_are_kept_in_range():
    c = cm.decode(_pack(_raw(title="A" * 500, seasons=900, maker="x\n\ty", rules={"no_trades": "yes", "max_age": -4, "evil": 1}, extra="no",
                             made=[{"n": "Z", "p": "Q", "o": 9999, "t": -1, "h": "NaN", "y": 99, "a": 3}] * 80)))
    assert len(c["title"]) == 40 and c["seasons"] == 10 and c["maker"] == "x y" and "extra" not in c
    assert c["rules"] == {"max_age": 20} and len(c["made"]) == 23
    assert c["made"][0] == {"n": "Z", "p": "C", "a": 18, "o": 99, "t": 99, "h": 0.0, "y": 8}


def test_the_check_says_what_stops_it():
    ok = cm.check(cm.clean(_raw()))
    assert ok["problems"] == [] and ok["rank"] == 2 and ok["count"] == 22
    assert "goalies" in cm.check(cm.clean(_raw(out=[{"id": "AAA40"}])))["problems"][0]
    assert "Payroll" in cm.check(cm.clean(_raw(edit={"AAA1": {"n": "x", "o": 80, "t": 82, "h": 20, "y": 2}}, rules={"budget": 0.75})))["problems"][0]
    assert "Too many" in cm.check(cm.clean(_raw(**{"in": [{"id": "BBB1"}, {"id": "BBB2"}]})))["problems"][0]
    with pytest.raises(cm.BadChallenge):
        cm.check(cm.clean(_raw(club="ZZZ")))
    strong = cm.stars(cm.clean(_raw(goal="playoffs", seasons=1)), 1)
    assert strong == 1 and cm.stars(cm.clean(_raw(seasons=1, rules={"no_trades": True, "no_signings": True})), 32) == 5


def test_the_list_counts_tries_and_proves_the_makers_own_win():
    c = cm.act({"do": "save", "challenge": _raw()})["done"]
    assert c["mine"] and c["proof"] is None and cm.cards()["maker"] == "Puck"
    cm.note_result(c["id"])
    cm.note_result(c["id"], "silver", 3)
    row = cm.cards()["community"][0]
    assert (row["tries"], row["wins"], row["proof"]) == (1, 1, {"medal": "silver", "seasons": 3})
    assert cm.decode(row["code"])["proof"]["seasons"] == 3
    # Changing it makes a new challenge nobody has beaten, in place of the old one.
    new = cm.act({"do": "save", "challenge": {**row["def"], "seasons": 1}, "old": c["id"]})
    assert len(new["community"]) == 1 and new["done"]["id"] != c["id"] and new["done"]["proof"] is None and new["done"]["tries"] == 0
    assert [m["medal"] for m in new["done"]["medals"]] == ["gold"]
    # A friend adds it: theirs, not mine, and adding it twice changes nothing.
    cm.act({"do": "delete", "id": new["done"]["id"]})
    for _ in range(2):
        got = cm.act({"do": "add", "code": row["code"]})
    assert len(got["community"]) == 1 and not got["done"]["mine"]
    assert cm.act({"do": "like", "id": c["id"], "like": 1})["community"][0]["like"] == 1
    with pytest.raises(cm.BadChallenge):
        cm.act({"do": "like", "id": "c_nope"})


def test_a_run_goes_on_after_the_challenge_leaves_the_list(monkeypatch):
    monkeypatch.setattr(ch, "_tell", lambda *a, **k: None)
    c = cm.clean(_raw(goal="playoffs", seasons=2, rules={"no_signings": True}))
    s = NS(user_team_id="1", team_by_id={"1": NS(team_id="1", abbreviation="AAA", roster=[], ahl_roster=[], echl_roster=[], prospect_pool=[])}, season_calendar_year=2026,
           sim=NS(league=NS()), gm_job={"status": "ok"}, challenge={"id": c["id"], "def": c, "stars": 3, "team_id": "1", "start": 2026, "status": "on", "log": [], "notes": []})
    assert ch.payload(s)["title"] == "One man band" and ch.payload(s)["maker"] == "Puck"
    miss, made = {"made": False, "rounds": 0, "cup": False, "season": 1}, {"made": True, "rounds": 0, "cup": False, "season": 2}
    assert ch._verdict(c, [miss]) is None and ch._verdict(c, [miss, made]) == "silver" and ch._verdict(c, [miss, miss]) == "lost"
