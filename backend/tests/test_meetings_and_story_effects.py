"""Meetings (yours and the CPU clubs') and stories must change the sim, and say so honestly."""
from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
for path in (str(ROOT / "backend"), str(ROOT / "SimEngine")):
    if path not in sys.path:
        sys.path.insert(0, path)

from app.sim_engine.franchise import cpu_meetings, meeting_plans as plans, storyline_engine as se  # noqa: E402
from app.sim_engine.franchise import storyline_conduct as sc  # noqa: E402


@pytest.fixture(scope="module")
def session():
    from services.franchise_sim import start_franchise

    s = start_franchise(team_query="Toronto", head_coach_name="Bench Coach", coach_archetype="balanced", seed=42,
                        player_universe="generated")
    s.phase = "regular"
    se._u_sync_player_entities(s)
    return s


def _skater(session, index=0):
    rows = [(pid, p) for pid, p, bucket in se._gm_user_org_players(session)
            if str(getattr(p, "position", "")).upper().split(".")[-1] not in ("G",) and pid in session.universe_players]
    return rows[index]


def _start(session, pid, topic, choice, reaction="receptive"):
    ctx = se._gm_build_context(session, pid)
    return plans.apply_from_meeting(session, ctx, {"meeting_plan": topic, "meeting_plan_choice": choice}, {"reaction": reaction})


def _run_out(session, p, chance):
    book = plans._book(p)
    book["plan"]["chance"] = chance
    for _ in range(int(book["plan"]["games_needed"])):
        plans.tick(session, p, book)
        plans._save_book(p, book)
    return book


def test_improvement_plan_moves_the_overall_by_a_believable_amount(session):
    pid, p = _skater(session, 0)
    choice = plans.TOPICS["plan_raise_overall"].choices[0]
    before = plans._ovr(p)
    res = _start(session, pid, "plan_raise_overall", choice.id)
    assert res["verdict"] == "started"
    book = _run_out(session, p, 1.0)
    gained = plans._ovr(p) - before
    assert "plan" not in book
    assert 0.0 < gained <= plans.SEASON_OVR_BUDGET + 0.6
    assert session.universe_players[pid]["meeting_plan_results"][-1]["result"] == "worked"


def test_failed_plan_gives_no_rating(session):
    pid, p = _skater(session, 1)
    choice = plans.TOPICS["plan_raise_overall"].choices[0]
    before = plans._ovr(p)
    _start(session, pid, "plan_raise_overall", choice.id)
    _run_out(session, p, 0.0)
    assert plans._ovr(p) <= before + 0.01
    assert session.universe_players[pid]["meeting_plan_results"][-1]["result"] in ("backfired", "no_change")


def test_topic_cannot_be_repeated_in_a_season(session):
    pid, _p = _skater(session, 0)  # already had his talk above
    ctx = se._gm_build_context(session, pid)
    assert plans.available(session, ctx, "plan_raise_overall") is None


def test_walking_out_starts_nothing(session):
    pid, p = _skater(session, 2)
    choice = plans.TOPICS["plan_raise_overall"].choices[0]
    ctx = se._gm_build_context(session, pid)
    res = plans.apply_from_meeting(session, ctx, {"meeting_plan": "plan_raise_overall", "meeting_plan_choice": choice.id},
                                   {"reaction": "angry", "walked_out": True})
    assert res["verdict"] == "refused"
    assert "plan" not in plans._book(p)


def test_every_topic_has_real_consequences():
    for tid, topic in plans.TOPICS.items():
        for ch in topic.choices:
            assert ch.ovr or ch.mods or ch.state or ch.win or ch.lose or ch.cost or ch.games, (tid, ch.id)


def test_cpu_clubs_hold_meetings_with_real_effects_and_limits(session):
    utid = str(session.user_team_id)
    for tid, team in session.team_by_id.items():  # give every club someone who needs a talk
        for p in team.roster[:3]:
            ent = session.universe_players.get(str(p.id))
            if ent and str(tid) != utid:
                ent["state"]["confidence"] = 25.0
    session.cpu_meeting_log, session.cpu_meeting_last = [], {}
    held = cpu_meetings.run_cpu_meetings(session, random.Random(3), 7)
    log = session.cpu_meeting_log
    assert held == len(log) > 5
    assert all(str(r["team_id"]) != utid for r in log)
    assert len({r["team_id"] for r in log}) == len(log)  # one per club per pass
    assert any(r["changes"] or r["result"] for r in log)
    # same day again: every club that just met has to wait
    again = cpu_meetings.run_cpu_meetings(session, random.Random(4), 7)
    met_first = {r["team_id"] for r in log}
    assert not met_first & {r["team_id"] for r in session.cpu_meeting_log[held:]}
    assert again + held <= len(session.team_by_id) - 1


def test_meetings_payload_has_league_list_and_old_saves_load(session):
    rows = se.build_player_meetings_payload(session)["league_meetings"]
    assert rows and rows[0]["team_abbr"] and rows[0]["title"]
    keep = {k: session.__dict__.pop(k) for k in ("cpu_meeting_log", "cpu_meeting_last") if k in session.__dict__}
    assert se.build_player_meetings_payload(session)["league_meetings"] == []
    session.__dict__.update(keep)


def test_story_keeps_only_effects_the_sim_applies():
    story = se.settle_story_effects({"player_id": "p1", "effects": {"player_morale": -3, "trade_value": -9, "draft_stock": 4}})
    assert story["effects"] == {"player_morale": -3}
    assert "Player morale" in story["effect_summary"]
    assert not story["news_only"]


def test_story_without_effects_is_marked_as_news():
    story = se.settle_story_effects({"player_id": "p1", "effects": {"trade_value": -9}})
    assert story["effects"] == {} and story["news_only"] and not story.get("effect_summary")


def test_every_advertised_story_effect_is_applied(session):
    pid, p = _skater(session, 3)
    tid = str(session.user_team_id)
    ent = session.universe_players[pid]
    before = {k: float(ent["state"].get(k, 55)) for k in ("morale", "confidence", "focus", "coach_trust", "gm_trust")}
    se._apply_storyline_effects(session, team_id=tid, player_id=pid, effects={
        "player_morale": -5, "player_confidence": -5, "development_confidence": -5, "coach_trust": -5, "gm_trust": -5})
    after = session.universe_players[pid]["state"]
    for key, old in before.items():
        assert float(after[key]) < old, key


def test_team_story_moves_every_player(session):
    tid = str(session.user_team_id)
    mates = [str(p.id) for p in session.team_by_id[tid].roster if str(p.id) in session.universe_players]
    for pid in mates:
        session.universe_players[pid]["state"]["morale"] = 60.0
    se._apply_storyline_effects(session, team_id=tid, player_id="", effects={"team_morale": -5})
    assert sum(float(session.universe_players[pid]["state"]["morale"]) < 60.0 for pid in mates) >= len(mates) * 0.9


def test_modifier_badge_is_only_the_number_and_the_reason_travels_separately():
    p = SimpleNamespace(id="p1", ratings={})
    sc.apply_temporary_ovr_modifier(p, source="meeting", amount=-2, reason="Heavy training plan", duration_games=4,
                                    storyline_id="x", cause_type="GM_MEETING")
    assert sc.format_ovr_modifier_badge(p) == "−2"
    row = sc.serialize_ovr_modifiers_for_ui(p)[0]
    assert row["label"] == "Heavy training plan" and row["games_remaining"] == 4
    sc.tick_player_ovr_modifiers(p, 4)
    assert sc.format_ovr_modifier_badge(p) == ""
