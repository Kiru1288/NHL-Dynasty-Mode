"""The shootout list: nerve is learned, the list decides who goes, and the record matches the score."""
from types import SimpleNamespace as NS

import pytest

from services import contract_economy as ce
from services import shootout_list as S


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(ce, "_player_pos", lambda p: "G" if p.id.endswith("g") else "C")
    monkeypatch.setattr(S, "_fit", lambda p: not getattr(p, "hurt", False))
    man = lambda i, h: NS(id=i, identity=NS(name=f"Man {i}"), ratings={k: h for k in S.KEYS})  # noqa: E731
    teams = {t: NS(team_id=t, name=f"Club {t}", roster=[man(f"{t}{i}", 90 - 3 * i) for i in range(8)] + [man(f"{t}g", 99)]) for t in "AB"}
    return NS(user_team_id="A", team_by_id=teams, calendar_cursor=20, season_calendar_year=2026, game_results=[])


def test_your_list_goes_first_and_hurt_men_do_not(s):
    assert [p.id for p in S.order(s)[:3]] == ["A0", "A1", "A2"]
    assert S.act(s, {"what": "list", "ids": ["A6", "B0", "A5", "A6"]})["ok"]
    assert [p.id for p in S.order(s)[:3]] == ["A6", "A5", "A0"] and S.live_order(s) == ["A6", "A5"]
    s.team_by_id["A"].roster[6].hurt = True
    assert S.order(s)[0].id == "A5"


def test_a_bad_list_costs_you(s):
    S.stamp(s)
    best = s.team_by_id["A"]._so_edge
    S.act(s, {"what": "list", "ids": ["A7", "A6", "A5"]})
    assert s.team_by_id["A"]._so_edge < best and s.team_by_id["B"]._so_edge


def test_practice_shows_nerve_once_a_week(s):
    assert all(m["nerve"] is None for m in S.payload(s)["men"])
    assert S.act(s, {"what": "test", "ids": ["A0", "A1", "A2", "A3"]})["ok"]
    assert sum(m["nerve"] is not None for m in S.payload(s)["men"]) == 3
    assert not S.act(s, {"what": "test", "ids": ["A3"]})["ok"]
    s.calendar_cursor += S.EVERY
    assert not S.act(s, {"what": "test", "ids": ["A0"]})["ok"] and S.act(s, {"what": "test", "ids": ["A3"]})["ok"]


@pytest.mark.parametrize("home_win", [True, False])
def test_the_record_ends_like_the_score(s, home_win):
    for k in range(6):
        s.game_results.append({"game_id": f"g{k}", "home_id": "A", "away_id": "B", "shootout": True, "shootout_home_win": home_win})
    S.tick(s)
    S.tick(s)
    log = s.shootout["log"]
    assert len(log) == 6 and all(x["won"] is home_win for x in log)
    for x in log:
        assert (sum(r["goal"] for r in x["rounds"]) > sum(r["against"] for r in x["rounds"])) is home_win or len(x["rounds"]) == 8
    assert sum(v[1] for v in s.shootout["rec"].values()) >= 12


def test_what_you_watched_is_what_is_written(s):
    lg = NS(home_id="A", away_id="B")
    rounds = [{"team_id": "A", "shooter_id": "A3", "goal": True}, {"team_id": "B", "shooter_id": "B1", "goal": False}]
    S.watched(s, lg, rounds, {"A3": "Man A3", "B1": "Man B1"})
    s.game_results.append({"game_id": "x", "home_id": "A", "away_id": "B", "shootout": True, "shootout_home_win": True})
    S.tick(s)
    assert s.shootout["rec"] == {"A3": [1, 1]} and s.shootout["log"][0]["rounds"][0]["them"] == "Man B1"


def test_a_new_job_means_a_new_card(s):
    S.act(s, {"what": "list", "ids": ["A6"]})
    S.tick(s)
    s.user_team_id = "B"
    S.tick(s)
    assert S.live_order(s) == [] and S.order(s)[0].id == "B0"


def test_the_live_game_sends_your_men(monkeypatch):
    """The card from the office is used in the live game too, until the user changes it there."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import live_gameplay_report as report

    session = report.session(7)
    lp = next(report.games(session, 1)).loop
    lp.prepare()
    lp.session.user_team_id = str(lp.lg.home_id if lp.lg.user_side == "home" else lp.lg.away_id)
    dressed = [p for p in lp._cap.ctx.get(f"{lp.lg.user_side}_dressed") if p is not None and S._pos(p) != "G"]
    worst = [str(p.id) for p in sorted(dressed, key=S.hands)[:3]]
    lp.session.shootout = {**S.state(lp.session), "list": worst, "club": lp.session.user_team_id}
    result = {**lp._result, "shootout": True}
    mine = [r["shooter_id"] for r in lp._shootout_rounds(result, lp._cap) if r["side"] == lp.lg.user_side]
    assert mine[:2] == worst[:2]
    lp.so_order = worst[::-1]
    mine = [r["shooter_id"] for r in lp._shootout_rounds(result, lp._cap) if r["side"] == lp.lg.user_side]
    assert mine[:2] == worst[::-1][:2]
