"""The Dream Cup: past teams rebuilt from the season book, one bracket, honest odds."""
import copy
from types import SimpleNamespace as NS

import pytest

from services import dream_cup as d


@pytest.fixture
def s():
    d._CACHE.clear()
    players, seasons = {}, {}
    for y in (2026, 2027):
        table = {}
        for t in range(6):
            base = 76 + 2 * t
            for i in range(20):
                pos = "G" if i == 0 else "D" if i < 7 else "C"
                p = players.setdefault(f"{t}-{i}", {"name": f"P{t}-{i}", "position": pos, "seasons": []})
                p["seasons"].append({"season": y, "team_id": str(t), "scope": "regular", "gp": 70, "g": i, "a": i, "ovr": float(base + (y - 2026))})
            table[str(t)] = {"w": 30 + t, "l": 40 - t, "otl": 5, "pts": 65 + 2 * t, "identity_version": 1}
        seasons[str(y)] = {"standings": table, "champion_id": "5" if y == 2026 else "0"}
    x = NS(legacy={"seasons": seasons, "players": players, "franchises": {}}, season_calendar_year=2028, phase="regular", user_team_id="2",
           team_by_id={str(t): NS(name=f"Club{t}", abbreviation=f"C{t}", roster=[]) for t in range(6)},
           gm_career={"stints": [{"team_id": "2", "seasons": [{"season": 2026}, {"season": 2027}]}, {"team_id": "5", "seasons": [{"season": 2026}]}]})
    return x


@pytest.fixture(autouse=True)
def hall(monkeypatch):
    from services import legacy_hall

    monkeypatch.setattr(legacy_hall, "ensure_legacy", lambda s: s.legacy)


def test_a_cup_from_start_to_trophy(s):
    p = d.payload(s)
    assert p["count"] == 12 and [t["label"] for t in p["mine"]] == ["Club5 2026-27", "Club2 2027-28", "Club2 2026-27"]
    assert p["top"][0]["label"] == "Club5 2027-28"
    d.act(s, {"do": "start", "me": "2027:2", "mode": "champions"})
    c = d.payload(s)["cup"]
    assert "2026:5" in c["field"] and "2027:0" in c["field"] and len(set(c["field"])) == 8       # both champions are in
    assert 97 <= sum(c["odds"].values()) <= 103
    for n in (4, 2, 1):
        d.act(s, {"do": "play"})
        assert len(s.dream_cup["cup"]["rounds"][-1]) == n
    c = d.payload(s)["cup"]
    assert c["done"] and s.dream_cup["won"][-1]["key"] == c["alive"][0]
    with pytest.raises(ValueError):
        d.act(s, {"do": "play"})
    for rows in c["rounds"]:
        for r in rows:
            assert sorted(r["wins"])[1] == 4 and len(r["games"]) == sum(r["wins"]) and all(g["score"][0] != g["score"][1] for g in r["games"])


def test_a_guest_helps_once(s):
    d.act(s, {"do": "start", "me": "2027:2", "mode": "best"})
    c = d.payload(s)["cup"]
    g = c["guests"][0]
    assert g["from"] == "Club5 2026-27" and g["chance"] >= c["next"]["plain"]
    d.act(s, {"do": "guest", "key": g["key"]})
    assert d.payload(s)["cup"]["next"]["chance"] == g["chance"]
    d.act(s, {"do": "play"})
    assert s.dream_cup["cup"]["used"] == [g["key"].split("|")[1]] and s.dream_cup["cup"]["guest"] == ""
    with pytest.raises(ValueError):
        d.act(s, {"do": "guest", "key": g["key"]})


def test_only_finished_seasons_and_your_own_clubs_count(s):
    s.season_calendar_year = 2027                       # 2027 is still being played
    d._CACHE.clear()
    assert d.payload(s)["on"] is False
    s.phase = "offseason"
    d._CACHE.clear()
    assert d.payload(s)["count"] == 12


def test_the_real_league_is_left_alone(s):
    before = copy.deepcopy(s.legacy)
    d.act(s, {"do": "start", "me": "2027:2", "mode": "mine"})
    for _ in range(3):
        d.act(s, {"do": "play"})
    assert s.legacy == before


def test_a_team_travels_as_a_code(s):
    t = d.book(s)["2026:5"]
    code = d.code_of(t)
    assert len(code) < 2500
    other = copy.deepcopy(s)
    r = d.act(other, {"do": "add", "code": "  " + code[:40] + "\n" + code[40:]})
    assert "Club5 2026-27" in r["message"]
    f = d.payload(other)["friends"][0]
    assert abs(other.dream_cup["friends"][0]["power"] - t["power"]) < 1e-9 and f["friend"] and f["key"].startswith("friend:")
    with pytest.raises(ValueError):
        d.act(other, {"do": "add", "code": code})
    d.act(other, {"do": "start", "me": "2027:2", "mode": "champions"})
    assert f["key"] in other.dream_cup["cup"]["field"]                  # a friend always gets a place
    with pytest.raises(ValueError):
        d.act(other, {"do": "drop", "key": f["key"]})
    for _ in range(3):
        d.act(other, {"do": "play"})


@pytest.mark.parametrize("code", ["", "hello", "CUP1", "CUP1" + "A" * 50, "CUP1" + "A" * 9000])
def test_a_broken_code_is_refused(s, code):
    with pytest.raises(ValueError, match="does not work"):
        d.act(s, {"do": "add", "code": code})


def test_a_forged_code_cannot_break_the_scale(s):
    import base64
    import json
    import zlib

    men = [["<b>x</b>", "C", 9999, 9e9, -5, 5]] * 12 + [["y", "D", 99, 80, 1, 1]] * 6 + [["z", "G", 99, 60, 0, 0]]
    raw = json.dumps(["AAA", "<script>", 2030, "90-0-0", 9999, 1, "x", men]).encode()
    t = d.from_code("CUP1" + base64.urlsafe_b64encode(zlib.compress(raw)).decode())
    assert max(m["ovr"] for m in t["up"]["F"]) == 99 and "<" not in t["club"] + t["up"]["F"][0]["name"] and t["pts"] == 180
    bomb = "CUP1" + base64.urlsafe_b64encode(zlib.compress(b"0" * 3_000_000)).decode()
    with pytest.raises(ValueError):
        d.from_code(bomb)
