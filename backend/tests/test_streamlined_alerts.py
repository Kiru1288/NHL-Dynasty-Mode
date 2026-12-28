"""Clauses that wait for the deal, waive answers with reasons, injuries with a story, call-ups that respect the lineup."""
import random
from types import SimpleNamespace as NS

import pytest

from app.sim_engine.trades import trade_rules as TR
from app.sim_engine.world import injuries as W
from services import roster_transactions as rt


def _man(pos="C", ovr=80, age=27, pid="p1"):
    return NS(id=pid, ovr_=ovr, age=age, identity=NS(name=pid, age=age, position=pos), position=pos, contract={}, health=None)


def test_a_clause_on_a_deal_that_starts_later_is_not_live():
    ext = {"cap_hit_m": 9.0, "clause_type": "NMC"}
    assert TR.clause_not_started({"contract_type": "ELC", "cap_hit_m": 0.95, "clause_type": "NMC"}, 21)
    assert TR.clause_not_started({"contract_type": "STANDARD", "cap_hit_m": 2.0, "pending_extension": ext}, 23)
    assert not TR.clause_not_started({"contract_type": "STANDARD", "cap_hit_m": 9.0, "clause_type": "NMC"}, 29)
    assert not TR.clause_not_started({"contract_type": "STANDARD", "cap_hit_m": 2.0, "pending_extension": ext}, 33)      # a veteran's own clause


def test_waive_answers_depend_on_the_club_that_asks(monkeypatch):
    from app.sim_engine.trades import clause_consent as CC

    monkeypatch.setattr(CC, "_clause_summary", lambda p: {"nmc": False})
    monkeypatch.setattr(CC, "_depth_rank", lambda p, t: 3)
    here = NS(team_id="A", gm_window="retool", city="Ottawa", roster=[])
    good, bad = NS(team_id="B", gm_window="contender", city="Boston", roster=[]), NS(team_id="C", gm_window="rebuild", city="Chicago", roster=[])
    monkeypatch.setattr(CC, "_points_pct", lambda t, ctx: {"A": 0.5, "B": 0.7, "C": 0.3}[t.team_id])
    vet = _man(age=33)
    yes, no = (CC.waive_outlook(vet, source_team=here, destination_team=t, leaving=[]) for t in (good, bad))
    assert yes["chance"] > no["chance"] + 0.2
    assert any("win now" in str(f) for f in yes["factors"]) and any("rebuilding" in str(f) for f in no["factors"])


@pytest.mark.parametrize("tier", ["minor", "moderate", "major"])
def test_every_injury_has_a_name_a_cause_and_a_length_that_fits(tier):
    rng = random.Random(4)
    for pos in ("C", "D", "G"):
        for _ in range(60):
            label, cause, span = W._pick_diagnosis(_man(pos), tier, rng, practice=False, opponent="TOR")
            assert label and cause and "{" not in cause
            assert 1 <= span[0] <= span[1]
    assert W._pick_diagnosis(_man(), "major", rng, practice=False, opponent="")[1].find("against") < 0


def test_major_injuries_are_rare():
    rng, n = random.Random(9), 6000
    tiers = [W._roll_tier(_man(), rng, 0.5) for _ in range(n)]
    assert 0.0 < tiers.count("major") / n < 0.09
    assert tiers.count("minor") > n * 0.5


def _club(monkeypatch, healthy, regulars, policy="ask"):
    """A session whose club has ``healthy`` forwards, ``regulars`` of them on the saved sheet."""
    import services.lineup_integrity as LI

    team = NS(team_id="A", roster=healthy, ahl_roster=[])
    s = NS(user_team_id="A", call_up_policy=policy, pending_decisions=[], calendar_cursor=5, sim=NS(league=NS(teams=[team])))
    monkeypatch.setattr(LI, "user_team", lambda _s: team)
    monkeypatch.setattr(LI, "player_ovr", lambda p: float(p.ovr_))
    monkeypatch.setattr(rt, "player_ovr", lambda p: float(p.ovr_), raising=False)
    monkeypatch.setattr(rt, "healthy_active", lambda t, bucket=None: list(healthy))
    monkeypatch.setattr(rt, "lineup_regulars", lambda _s, _t: {p.id for p in regulars})
    monkeypatch.setattr(rt, "_asks_gm", lambda _s: policy != "auto")
    return s, team


def test_an_extra_already_here_steps_in_and_nobody_in_the_lineup_moves(monkeypatch):
    men = [_man(pid=f"f{i}", ovr=88 - i) for i in range(13)]
    s, team = _club(monkeypatch, men, men[:12])
    res = rt.cover_injury(s, _man(pid="hurt"))
    assert res["mode"] == "spare" and res["name"] == "f12"


def test_a_real_hole_asks_the_gm_and_staff_mode_does_not(monkeypatch):
    men = [_man(pid=f"f{i}") for i in range(rt.DRESS_MIN["F"] - 1)]
    s, team = _club(monkeypatch, men, men)
    monkeypatch.setattr(rt, "call_up_options", lambda *_a, **_k: [{"player_id": "kid", "id": "kid", "name": "Kid", "label": "Kid", "ovr": 80, "age": 21, "level": "ahl", "prospect": True}])
    monkeypatch.setattr(rt, "_call_up_choices", lambda o, b: [{"id": "up:kid"}, {"id": "play_short"}])
    assert rt.cover_injury(s, _man(pid="hurt"))["mode"] == "ask"
    s, team = _club(monkeypatch, men, men, policy="auto")
    monkeypatch.setattr(rt, "recall", lambda *_a, **_k: {"ok": True, "name": "Depth Man"})
    assert rt.cover_injury(s, _man(pid="hurt")) == {"mode": "called_up", "name": "Depth Man", "moved": []}


def test_staff_leave_prospects_and_real_players_alone(monkeypatch):
    import app.sim_engine.economy.cap_engine as cap
    import services.lineup_integrity as LI

    monkeypatch.setattr(LI, "player_ovr", lambda p: float(p.ovr_))
    monkeypatch.setattr(cap, "player_cap_hit_millions", lambda p: p.hit)
    monkeypatch.setattr(rt, "_potential", lambda p: p.pot)

    def man(ovr, age, hit, pot):
        p = _man(ovr=ovr, age=age)
        p.hit, p.pot = hit, pot
        return p

    assert rt.is_depth_player(man(76, 28, 0.9, 77))
    assert not rt.is_depth_player(man(76, 20, 0.9, 88))      # a prospect: the GM decides
    assert not rt.is_depth_player(man(85, 28, 0.9, 85))      # too good
    assert not rt.is_depth_player(man(76, 28, 4.0, 77))      # too expensive


def test_a_claim_receipt_says_where_the_roster_stands(monkeypatch):
    from services import waiver_outcomes as wo

    s = NS(calendar_cursor=5)
    e = {"name": "Jo Doe", "player_id": "x", "expires_cursor": 6, "cap_hit_m": 1.1}
    monkeypatch.setattr(rt, "roster_spot_plan", lambda *_a, **_k: {"now": 23, "after": 24, "max": 23, "goes_down": "", "must_clear": True})
    r = wo.claim_receipt(s, NS(), e, 3, 31)
    facts = {f["label"]: f["value"] for f in r["facts"]}
    assert facts["Your roster"] == "23 of 23" and facts["Waiver order"] == "#3 of 31" and r["must_clear"] and "send down or waive" in r["summary"]
