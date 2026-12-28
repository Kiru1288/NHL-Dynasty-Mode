"""Automatic call-ups and send-downs share one rule set (services/roster_transactions.py)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "backend"), str(ROOT / "SimEngine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from services import roster_moves as rm  # noqa: E402
from services import roster_transactions as rt  # noqa: E402
from app.sim_engine.trades import roster_balance as rb  # noqa: E402


def _p(pid, pos, ovr=75, *, age=27, nmc=False, hurt=0, minors=False, exempt=False):
    return types.SimpleNamespace(
        id=pid, name=pid, identity=types.SimpleNamespace(name=pid, position=types.SimpleNamespace(value=pos), age=age),
        position=types.SimpleNamespace(value=pos), age=age, ovr=ovr, retired=False, is_buried=False, buried=False,
        in_minors=minors, on_ir=False, on_ltir=False, roster_location="ahl" if minors else "nhl", waiver_status=None,
        waiver_exempt=exempt, _world_injury_games_remaining=hurt, health=None, injury_status=None,
        contract={"type": "STANDARD", "is_nhl_spc": True, "aav_m": 1.0, "cap_hit_m": 1.0, "years_remaining": 2,
                  "no_move_clause": nmc, "nmc": nmc},
    )


@pytest.fixture()
def club(monkeypatch):
    monkeypatch.setattr(rm, "_call_up_cap_block", lambda *a, **k: None)
    roster = [_p(f"F{i}", "C", 70 + i) for i in range(14)] + [_p(f"D{i}", "D", 72 + i) for i in range(7)] + [
        _p("G0", "G", 85), _p("G1", "G", 78)]
    ahl = [_p("aF", "C", 71, minors=True), _p("aD", "D", 70, minors=True), _p("aG", "G", 72, minors=True)]
    team = types.SimpleNamespace(team_id="1", id="1", name="T", roster=roster, ahl_roster=ahl, echl_roster=[],
                                 prospect_pool=[], injured_reserve=[])
    session = types.SimpleNamespace(
        user_team_id="1", team_by_id={"1": team}, lines={}, timeline=[], notifications=[], calendar_cursor=40, phase="regular",
        sim=types.SimpleNamespace(league=types.SimpleNamespace(teams=[team], season_year=2026)))
    return session, team


def _get(team, pid):
    return next(p for a in ("roster", "ahl_roster", "echl_roster") for p in getattr(team, a) if p.id == pid)


def _ids(rows):
    return {p.id for p in rows}


def test_injured_goalie_goes_on_ir_and_recall_returns_when_healthy(club):
    session, team = club
    session.notification_prefs = {"mode": "off", "v": 99}  # staff run the moves; otherwise he is asked
    g = _get(team, "G0")
    g._world_injury_games_remaining = 10
    rt.balance_club(session, team)
    assert "aG" in _ids(team.roster) and g.on_ir
    assert len(rt.active_roster(team)) == 23
    assert len(_ids(team.roster)) == 24, "nobody healthy was sent down"
    before = _ids(team.roster)
    assert rt.balance_club(session, team) == [] and _ids(team.roster) == before, "no daily churn"
    g._world_injury_games_remaining = 0
    rt.balance_club(session, team)
    assert not g.on_ir and "aG" in _ids(team.ahl_roster)
    assert len(rt.active_roster(team)) == 23
    assert len(session.notifications) == 3


def test_recalled_skater_goes_back(club):
    session, team = club
    session.notification_prefs = {"mode": "off", "v": 99}  # staff run the moves; otherwise he is asked
    for i in range(2):
        _get(team, f"D{i}")._world_injury_games_remaining = 8
    rt.balance_club(session, team)
    assert "aD" in _ids(team.roster)
    _get(team, "D0")._world_injury_games_remaining = 0
    rt.balance_club(session, team)
    assert "aD" in _ids(team.ahl_roster) and len(rt.active_roster(team)) <= 23


def test_injured_affiliate_is_never_recalled(club):
    session, team = club
    _get(team, "aG")._world_injury_games_remaining = 5
    assert rt.recall(session, team, "G")["ok"] is False
    assert len(team.roster) == 23


def test_popup_call_up_is_not_sent_back_next_day(club):
    session, team = club
    _get(team, "F5")._world_injury_games_remaining = 12
    assert rt.recall(session, team, "F")["ok"]
    rt.balance_club(session, team)
    assert "aF" in _ids(team.roster)


def test_send_down_skips_no_move_and_waiver_players_for_user(club):
    session, team = club
    assert rt.pick_send_down(session, team) is None, "everyone needs waivers"
    f0, f1 = _get(team, "F0"), _get(team, "F1")
    f0.waiver_exempt = f1.waiver_exempt = True
    f0.contract.update(no_move_clause=True, nmc=True)
    assert rt.pick_send_down(session, team) is f1


def test_no_cap_space_puts_the_spare_back(club, monkeypatch):
    session, team = club
    _get(team, "F0").waiver_exempt = True
    monkeypatch.setattr(rm, "_call_up_cap_block", lambda *a, **k: "no room")
    res = rt.recall(session, team, "D")
    assert res["reason"] == "no_cap_space"
    assert len(team.roster) == 23 and "F0" in _ids(team.roster)


def test_gm_call_up_is_not_undone_by_staff(club):
    _, team = club
    g = _get(team, "aG")
    g._emergency_goalie_recall = g._emergency_recall = {"from": "ahl_roster"}
    rm._settle_after_gm_move(team, g)
    assert not g._emergency_goalie_recall and not g._emergency_recall


def test_overflow_sends_depth_down_before_an_exempt_star(club):
    _, team = club
    star = _p("star", "C", 93, age=19, exempt=True)
    team.roster.append(star)
    assert rb.send_down_candidates(team, count=1)[0].id == "F0"


def test_gm_is_asked_before_a_call_up(club):
    session, team = club
    session.pending_decisions = []
    for i in range(2):
        _get(team, f"D{i}")._world_injury_games_remaining = 8
    before = _ids(team.roster)
    rt.balance_club(session, team)
    assert _ids(team.roster) == before, "nobody comes up without his say"
    assert rt.ask_for_call_up(session, "D")
    dec = session.pending_decisions[0]
    assert dec["kind"] == "callup_decision"
    rt.resolve_callup_decision(session, dec, "up:aD")
    assert "aD" in _ids(team.roster)
