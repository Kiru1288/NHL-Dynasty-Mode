"""Clean-out day: men with a true reason come in, and what the GM promised is judged next season."""
from types import SimpleNamespace as NS

import pytest

from services import contract_economy as ce
from services import exit_meetings as X
from services import house_rules as H


def man(i, ovr, age=28, exp=2030, coach=0.7, **more):
    return NS(id=f"p{i}", ovr_=ovr, exp=exp, identity=NS(name=f"Man N{i}", age=age), psych=NS(morale=0.6, coach_relationship=coach),
              traits=NS(work_ethic=1.0, coachability=1.0, leadership=0.5, ego=0.5, loyalty=0.5, competitiveness=0.5), **more)


@pytest.fixture
def s(monkeypatch):
    monkeypatch.setattr(ce, "_player_ovr", lambda p: p.ovr_)
    monkeypatch.setattr(ce, "_player_pos", lambda p: "C")
    monkeypatch.setattr(ce, "_contract_expiry_year", lambda p: p.exp)
    monkeypatch.setattr(X, "_hated_rule", lambda s, men: None)
    from services import negotiation_meetings as N

    monkeypatch.setattr(N, "_contract_expiry", lambda p: p.exp)
    men = [man(0, 92), man(1, 90, _weak_spot={"part": "knee", "until": 2028}), man(2, 88, coach=0.2), man(3, 87), man(4, 86, exp=2027), man(5, 80, age=20)]
    men += [man(i, 80 - i) for i in range(6, 12)]
    stats = {p.id: {"gp": 80, "toi_sec": 80 * 60 * (20 - i)} for i, p in enumerate(men)}
    stats["p3"]["toi_sec"] = 80 * 60 * 11
    teams = {"1": NS(team_id="1", roster=men, ahl_roster=[], prospect_pool=[]), "2": NS(team_id="2", roster=[], ahl_roster=[], prospect_pool=[])}
    return NS(user_team_id="1", team_by_id=teams, season_calendar_year=2026, phase="offseason", offseason_stage="awards", session_id="a", calendar_cursor=1,
              player_season_stats=stats, shown_event_keys=set(), pending_ui_popups=[], head_coach_name="Coach")


def pick(s, pid, what):
    r = X.act(s, {"pid": pid, "what": what})
    assert r["ok"], r
    return r["message"]


def year(s, phase="regular"):
    s.season_calendar_year, s.phase, s.offseason_stage = 2027, phase, None


def test_every_man_has_a_true_reason(s):
    X.on_stage(s, "awards")
    assert {m["pid"]: m["kind"] for m in s.exit_day["men"]} == {"p1": "body", "p2": "coach", "p3": "ice", "p4": "deal", "p5": "kid"}
    X.on_stage(s, "awards")
    assert len(s.exit_day["men"]) == 5 and X.waiting(s) == 5


def test_a_broken_promise_costs_and_a_kept_one_pays(s):
    X.on_stage(s, "awards")
    pick(s, "p2", "home")
    pick(s, "p3", "yes")
    assert not X.act(s, {"pid": "p3", "what": "no"})["ok"]  # one answer each
    p2, p3 = s.team_by_id["1"].roster[2:4]
    year(s, "preseason")
    X.tick(s)
    assert len(s.exit_day["due"]) == 2  # nothing is judged in camp
    year(s)
    s.player_season_stats = {"p3": {"gp": 20, "toi_sec": 20 * 60 * 15}}
    before = p2.psych.morale, p3.psych.morale
    X.tick(s)
    assert [r["ok"] for r in s.exit_day["log"]] == [False, True] and not s.exit_day["due"]
    assert p2.psych.morale < before[0] and p3.psych.morale > before[1]


def test_the_operation_heals_him_and_costs_october(s, monkeypatch):
    from app.sim_engine.world import injuries as inj

    hurt = []
    monkeypatch.setattr(inj, "injury_games_remaining", lambda p: 0)
    monkeypatch.setattr(inj, "force_injury", lambda p, tier, n, **k: hurt.append((p.id, n)))
    X.on_stage(s, "awards")
    pick(s, "p1", "op")
    assert s.team_by_id["1"].roster[1]._weak_spot is None
    year(s)
    X.tick(s)
    assert hurt == [("p1", X.OP_GAMES)]


def test_the_contract_talk_moves_the_ask_and_is_remembered(s):
    X.on_stage(s, "awards")
    pick(s, "p4", "want")
    p = s.team_by_id["1"].roster[4]
    assert p._exit_ask_shift == {"team_id": "1", "expiry": 2027, "pct": -4.0}
    s.team_by_id["1"].roster.remove(p)
    year(s, "preseason")
    X.tick(s)
    assert s.exit_day["log"][-1]["ok"] is False


def test_the_assistant_promises_nothing(s):
    X.on_stage(s, "awards")
    X.on_stage(s, "draft_lottery")
    assert X.waiting(s) == 0 and all(m["staff"] for m in s.exit_day["men"])
    assert [d["kind"] for d in s.exit_day["due"]] == ["kid"]  # only the kid's own summer work is open
