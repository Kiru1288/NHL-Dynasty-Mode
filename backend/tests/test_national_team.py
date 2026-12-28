"""National team job: the World Cup format, your roster and bench choices, and what they leave behind."""
from types import SimpleNamespace as NS

import pytest

from services import international_tournaments as it
from services import national_team as nt

NATIONS = ("CAN", "USA", "SWE", "FIN", "CZE", "SUI", "GER", "SVK", "LAT")


def _players():
    out = []
    for n, code in enumerate(NATIONS):
        for i in range(40):
            pos = "G" if i % 8 == 7 else "D" if i % 3 == 2 else "F"
            out.append((code, {"id": f"{code}{i}", "name": f"{code} {i}", "pos": pos, "position": {"F": ("C", "LW", "RW")[i % 3 if i % 3 < 2 else 0], "D": "LD", "G": "G"}[pos],
                               "ovr": 90.0 - n - i * 0.3, "age": 25, "club": "AAA", "team_id": str(i % 9), "level": "NHL", "is_user": i % 9 == 0, "npc": False}))
    return out


@pytest.fixture
def s(monkeypatch):
    rows = _players()

    def pool(session, alive_team_ids=None, include_minors=True, skip_hurt=False):
        d = {}
        for code, r in rows:
            d.setdefault(code, []).append((NS(), dict(r)))
        return d

    monkeypatch.setattr(it, "_pool_by_nation", pool)
    monkeypatch.setattr(it, "_bump_morale", lambda x, pid, d: x.moods.update({pid: x.moods.get(pid, 0) + d}))
    monkeypatch.setattr(it, "_storyline", lambda *a, **k: None)
    monkeypatch.setattr(nt, "mark_friends", lambda x: None)
    monkeypatch.setattr(nt, "_popup", lambda x, key, *a, **k: x.pops.append(key))
    monkeypatch.setattr("services.gm_career.reputation", lambda x: 60)
    return NS(session_id="t", season_calendar_year=2027, phase="regular", user_team_id="0", moods={}, pops=[])


def _wc(s):
    return next(m for m in it.season_metas(s, 2027) if m["kind"] == "world_cup")


def _hired(s):
    nt.on_day(s, "2027-11-25")
    code = s.national_team["offers"]["rows"][0]["code"]
    assert nt.act(s, {"do": "take", "code": code})["ok"]
    return s.national_team["job"]


def test_world_cup_replaces_the_four_nations_and_plays_17_games(s):
    assert it.four_nations_year(2025) and not it.four_nations_year(2028)
    m = _wc(s)
    g, r, st = it.build_rosters(s, m)
    assert sorted(len(v) for v in g.values()) == [4, 4] and "CZE" in g["B"] and "CAN" in g["A"]
    res = it._simulate(s, m, g, r, st)
    assert len(res["games"]) == 17 and sorted(res["placements"]) == sorted(st)
    seen = {}
    for x in res["games"]:
        for c in (x["home"], x["away"]):
            assert x["date"] not in seen.setdefault(c, set())
            seen[c].add(x["date"])


def test_a_save_that_already_started_a_four_nations_keeps_it(s):
    it._state(s)["tournaments"]["four_nations_2028"] = {"id": "four_nations_2028", "kind": "four_nations", "year": 2028, "start": "2028-02-09", "end": "2028-02-17", "games": [1]}
    assert [m["kind"] for m in it.season_metas(s, 2027)][:2] == ["four_nations", "worlds"]


def test_offers_come_once_and_run_out(s):
    nt.on_day(s, "2027-10-20")
    assert not s.national_team["offers"]
    nt.on_day(s, "2027-11-25")
    assert 1 <= len(s.national_team["offers"]["rows"]) <= 3
    nt.on_day(s, "2027-12-30")
    assert s.national_team["offers"] is None
    nt.on_day(s, "2027-12-31")
    assert s.national_team["offers"] is None


def test_roster_limits_and_the_people_left_out(s):
    j = _hired(s)
    code = j["code"]
    rows, _ = nt._candidates(s, _wc(s), code)
    fw = [r["id"] for r in rows if r["pos"] == "F"]
    assert not nt.act(s, {"do": "picks", "ids": fw[:14]})["ok"]
    assert nt.act(s, {"do": "picks", "ids": fw[1:14]})["ok"]  # without the best forward
    nt.on_day(s, "2028-02-04")
    assert j["stage"] == "live" and len(j["picks"]) == 23 and fw[0] not in j["picks"]
    assert s.moods[fw[0]] < 0 < s.moods[fw[13]]
    assert not nt.act(s, {"do": "picks", "ids": fw[:13]})["ok"]


def test_a_new_plan_never_rewrites_games_already_played(s):
    j = _hired(s)
    nt.on_day(s, "2028-02-04")
    it.daily_tick(s, "2028-02-08")
    b = it._state(s)["tournaments"][j["id"]]
    assert {r["id"] for r in b["rosters"][j["code"]]} == set(j["picks"])
    it.daily_tick(s, "2028-02-11")
    before = [dict(g) for g in b["games"] if g["date"] <= "2028-02-11"]
    for style in ("press", "trap"):
        assert nt.act(s, {"do": "plan", "style": style, "goalie": j["goalies"][1]["id"]})["ok"]
    assert [g for g in b["games"] if g["date"] <= "2028-02-11"] == before
    nxt = nt._next_game(j, b)
    assert nxt["date"] > "2028-02-11" and nxt["goalies"][j["code"]] == j["goalies"][1]["id"]


def test_plans_move_goals_the_way_they_say(s):
    j = _hired(s)
    nt.on_day(s, "2028-02-04")
    opp = next(c for c in NATIONS if c != j["code"])
    theirs = nt._style_today(s, j["id"], opp, "2028-02-12")
    good = next(k for k, v in nt.STYLES.items() if v["beats"] == theirs)
    bad = nt.STYLES[theirs]["beats"]
    val = {}
    for k in (good, bad):
        j["plans"]["2028-02-12"] = {"style": k, "goalie": ""}
        x = nt.bench(s, j["id"], opp, j["code"], "2028-02-12")
        val[k] = x["for"] / x["against"]
    assert val[good] > val[bad] * 1.3
    assert nt.bench(s, j["id"], opp, "XXX", "2028-02-12") is None


def test_result_is_remembered(s, monkeypatch):
    j = _hired(s)
    nt.on_day(s, "2028-02-04")
    monkeypatch.setattr(it, "complete_tournament", lambda x, b: (b.update(completed=True, applied=True), nt.on_complete(x, b)))
    monkeypatch.setattr("services.gm_career._move", lambda *a: None)
    monkeypatch.setattr("services.gm_career.ensure", lambda x: {})
    for d in range(8, 23):
        it.daily_tick(s, f"2028-02-{d:02d}")
    h = s.national_team["history"][-1]
    assert j["stage"] == "done" and h["w"] + h["l"] >= 3 and h["met"] == (h["place"] <= j["worst"])
    assert nt.rep_points(s) != 0
    assert len([p for p in s.pops if ":world_cup_2028_" in p]) == h["w"] + h["l"] - (1 if h["place"] <= 1 else 0)
