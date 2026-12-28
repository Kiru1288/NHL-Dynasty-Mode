"""CPU clubs hold player meetings: the same topics, conversation and effects as yours.

Each club looks for the player who most needs a talk and picks a topic that fits his
situation. The CPU GM then goes through the same steps you do (raise it, hear him out, give
a final answer), so a CPU meeting can help, do nothing or blow up exactly like one of yours.

Kept rare and cheap: a club meets about once a week, a player at most every three weeks, and
the full player context is only built for the one player who is called in.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

from app.sim_engine.franchise import meeting_plans as plans

_log = logging.getLogger(__name__)

CLUB_GAP_DAYS = 5
PLAYER_GAP_DAYS = 21
DAILY_CHANCE = 0.30      # once the gap has passed: about one meeting a week per club
LOG_MAX = 240
_f = plans._f


def _needs(session: Any, p: Any, ent: Dict[str, Any], pts_pct: Optional[float], deadline_in: Optional[int],
           ahl: bool) -> List[Tuple[float, str, str]]:
    """(urgency, topic, why) for one player, from cheap facts only."""
    s, pers = ent.get("state") or {}, ent.get("personality") or {}
    age = _f(ent.get("age"), 26)
    morale, trust = _f(s.get("morale"), 60), _f(s.get("gm_trust"), 55)
    out: List[Tuple[float, str, str]] = []

    def add(score: float, topic: str, why: str) -> None:
        out.append((score, topic, why))

    issues = ent.get("issues") if isinstance(ent.get("issues"), dict) else {}
    for kind, topic in (("substance", "program_rehab"), ("alcohol", "program_aa"), ("anger", "program_anger")):
        row = issues.get(kind)
        if isinstance(row, dict) and row.get("known") and _f(row.get("severity"), 0) >= 15:
            add(80 + _f(row.get("severity"), 0) * 0.2, topic, "a known off-ice problem")
    if morale < 45:
        add(50 + (45 - morale) * 1.4, "ask_struggles", "low morale")
        add(46 + (45 - morale) * 1.4, "personal_wellbeing_check", "low morale")
    if trust < 38:
        add(48 + (38 - trust) * 1.2, "repair_relationship", "he has lost trust in management")
    if not ahl:
        injured = int(getattr(p, "_world_injury_games_remaining", 0) or 0)
        if 1 <= injured <= 8:
            add(44, "plan_play_hurt", "a short injury")
        if injured:
            return out
        role = _f(s.get("role_satisfaction"), 60)
        if role < 45:
            add(40 + (45 - role), "explain_reduced_ice_time", "unhappy with his ice time")
            add(38 + (45 - role), "discuss_ice_time", "unhappy with his ice time")
        if _f(s.get("media_stress"), 30) >= 72:
            add(33 + (_f(s.get("media_stress"), 30) - 72) * 0.6, "plan_media", "media pressure")
        tired = _f(getattr(p, "_world_fatigue", 0), 0)
        if _f(s.get("energy"), 70) <= 40 or tired >= 14:
            add(36 + max(0.0, 40 - _f(s.get("energy"), 70)) * 0.8 + max(0.0, tired - 14), "plan_rest", "he looks worn down")
        acquired = getattr(p, "last_acquired_day", None)
        if acquired is not None and 0 <= plans._day(session) - int(_f(acquired, -999)) <= 40:
            add(58, "plan_settle_in", "new to the club")
        st = plans._stats(session, str(getattr(p, "id", "")))
        gp = int(st.get("gp") or 0)
        if gp >= 10 and _f(st.get("pim"), 0) / gp >= 0.9:
            add(44, "plan_discipline", "too many penalties")
        if pts_pct is not None and pts_pct < 0.46 and _f(pers.get("leadership")) >= 64:
            add(40 + (0.46 - pts_pct) * 90, "plan_team_talk", "the team is losing")
        if deadline_in is not None and 0 <= deadline_in <= 30 and age >= 27:
            add(34, "plan_deadline", "the trade deadline is close")
        pst = getattr(p, "_franchise_storyline_state", None)
        heat = _f((pst or {}).get("trade_rumor_heat"), 0) if isinstance(pst, dict) else 0
        if heat >= 15:
            add(36 + heat * 0.3, "address_trade_rumors", "trade rumours")
            add(34 + heat * 0.3, "reassure_not_shopped", "trade rumours")
        if age <= 21:
            add(42, "plan_rookie", "a young player learning the league")
        if age <= 23:
            add(38, "plan_mentor", "a young player who could use a mentor")
        if plans._position(p) == "C" and _f((getattr(p, "ratings", None) or {}).get("def_faceoffs"), 60) < 58:
            add(33, "plan_faceoffs", "losing too many draws")
        if morale >= 60 and _f(s.get("confidence"), 55) >= 60:
            add(30, "praise_performance", "playing well")
        add(26, "plan_linemates", "building chemistry")
        if plans._position(p) in ("D", "LD", "RD"):
            add(25, "plan_shot_blocking", "team defence")
        if plans._avg(p, "phy_") >= 66:
            add(24, "plan_protector", "opponents taking liberties")
        if str(getattr(session, "phase", "")) in ("playoffs", "playoff_ready"):
            add(44, "plan_big_moment", "the playoffs")
    if _f(s.get("confidence"), 55) <= 32:
        add(38 + (32 - _f(s.get("confidence"), 55)) * 0.5, "plan_mental", "lost confidence")
    if age <= 26:
        add(39 if age <= 23 else 33, "plan_raise_overall", "room to grow")
        add(31, "set_development_priority", "room to grow")
        add(28, "program_skill_goalie" if plans._position(p) == "G" else "program_skill_" + ("skating" if plans._avg(p, "skg_") < plans._avg(p, "off_") else "shooting"), "room to grow")
    return out


def _has_promise(node: Any) -> bool:
    return isinstance(node, dict) and bool((node.get("outcome") or {}).get("promise"))


def _pick_answer(choices: List[Dict[str, Any]], rng: random.Random, patience: float) -> Optional[Dict[str, Any]]:
    """The CPU GM reads the player like you would (safe / risky) and mostly plays the odds.
    Promises are skipped: only your club's promises are tracked game by game."""
    pool = [c for c in choices if not _has_promise(c)]
    if not pool:
        return None
    base = {"safe": 5.0, "uncertain": 3.0, "risky": 1.6, "danger": 0.7}
    weights = [base.get(str(c.get("risk")), 2.0) ** (0.6 + patience) * (0.2 if str(c.get("tone")) == "leave" else 1.0) for c in pool]
    return rng.choices(pool, weights=weights, k=1)[0]


def _hold(session: Any, team_id: str, pid: str, topic: str, why: str, rng: random.Random) -> Optional[Dict[str, Any]]:
    from app.sim_engine.franchise import meeting_conversation as conv, player_mind as mind, storyline_engine as se  # noqa: WPS433

    session._meeting_club_id = team_id
    try:
        ctx = se._gm_build_context(session, pid)
        if not ctx.get("entity") or mind.willingness(ctx["entity"])["mode"] == "refuse":
            return None
        meeting = se._gm_build_interaction(session, ctx, topic)
        if meeting is None:
            return None
        meeting["id"] = f"cpumeet_{team_id}_{pid}_{ctx['day']}_{plans._season(session)}"  # repeatable rolls
        kind = se._gm_meeting_topic(topic, str(meeting.get("category") or ""))
        facts = se._u_player_fact_bits(session, pid)
        conv.dress_opening(session, ctx, meeting, kind, facts)
        patience = _f(getattr((getattr(session, "team_by_id", None) or {}).get(team_id), "prospect_patience", 0.5), 0.5)
        first = _pick_answer(meeting["choices"], rng, patience)
        if first is None:
            return None
        conv.react(session, ctx, meeting, first, kind, facts)
        last = _pick_answer(meeting["choices"], rng, patience)
        if last is None:
            return None
        if ctx.get("player") is not None:
            se._u_reconcile_psych_morale(ctx["entity"], ctx["player"])
        before = {k: _f((ctx["entity"].get("state") or {}).get(k), 55) for k in ("morale", "confidence", "gm_trust")}
        final, scene = conv.finalize(session, ctx, meeting, last)
        outcome = dict(final.get("outcome") or {})
        se._gm_apply_meeting_outcome(session, ctx, topic, final)
        notes: List[str] = []
        ended = scene.get("walked_out")
        if outcome.get("meeting_plan") and not ended:
            notes.append(str(plans.apply_from_meeting(session, ctx, outcome, scene).get("message") or ""))
        if outcome.get("gm_program") and not ended:
            from app.sim_engine.franchise.player_directives import apply_program  # noqa: WPS433

            notes.append(str(apply_program(session, ctx, outcome, scene).get("message") or ""))
        ent = plans._entity(session, pid)
        after = {k: _f((ent.get("state") or {}).get(k), 55) for k in before}
        ent["last_cpu_meeting"] = [plans._season(session), ctx["day"]]
        return {
            "id": meeting["id"], "season": plans._season(session), "day": ctx["day"], "iso": ctx["iso"],
            "team_id": team_id, "player_id": pid, "player_name": str(ent.get("player_name") or ""),
            "topic": topic, "title": str(meeting.get("title") or ""), "why": why,
            "answer": "Heard him out, then dropped it" if str(last.get("tone")) == "leave" else str(first.get("label") or ""), "reaction": str(scene.get("reaction") or ""),
            "reaction_label": str(scene.get("reaction_label") or ""),
            "changes": {k: round(after[k] - before[k], 1) for k in before if abs(after[k] - before[k]) >= 0.5},
            "result": next((n for n in notes if n), ""),
        }
    finally:
        session._meeting_club_id = None


def _recent(row: Any, season: int, day: int, gap: int) -> bool:
    return isinstance(row, (list, tuple)) and len(row) == 2 and int(row[0]) == season and 0 <= day - int(row[1]) < gap


def run_cpu_meetings(session: Any, rng: random.Random, elapsed_days: int = 1) -> int:
    """One pass over the CPU clubs. Returns how many meetings were held."""
    if str(getattr(session, "phase", "") or "") not in ("regular", "preseason", "playoffs", "playoff_ready"):
        return 0
    teams = getattr(session, "team_by_id", None) or {}
    ents = getattr(session, "universe_players", None) or {}
    utid = str(getattr(session, "user_team_id", "") or "")
    season, day = plans._season(session), plans._day(session)
    last_by_club = dict(getattr(session, "cpu_meeting_last", None) or {})
    deadline_in = plans._deadline_in(session)
    held: List[Dict[str, Any]] = []
    for tid_raw, team in teams.items():
        tid = str(tid_raw)
        if tid == utid or _recent(last_by_club.get(tid), season, day, CLUB_GAP_DAYS):
            continue
        # A bulk sim runs this weekly: the chance covers the days since the last pass.
        if rng.random() > 1.0 - (1.0 - DAILY_CHANCE) ** max(1, min(10, int(elapsed_days))):
            continue
        pct = plans._points_pct(session, tid)
        scored: List[Tuple[float, str, str, str]] = []
        for bucket, ahl in (("roster", False), ("ahl_roster", True)):
            for p in list(getattr(team, bucket, None) or []):
                pid = str(getattr(p, "id", "") or "")
                ent = ents.get(pid)
                if not isinstance(ent, dict) or not ent.get("state") or _recent(ent.get("last_cpu_meeting"), season, day, PLAYER_GAP_DAYS):
                    continue
                if ahl and _f(ent.get("age"), 30) > 24:
                    continue
                used = (ent.get("meeting_plan_season") or {}) if isinstance(ent.get("meeting_plan_season"), dict) else {}
                spent = set(used.get("used") or ()) if int(used.get("season") or 0) == season else set()
                stature = max(0.0, _f(ent.get("overall"), 70) - 72) * 0.5 - (6 if ahl else 0)
                scored.extend((score + stature + rng.uniform(-9, 9), pid, topic, why)
                              for score, topic, why in _needs(session, p, ent, pct, deadline_in, ahl) if topic not in spent)
        scored.sort(reverse=True)
        for _score, pid, topic, why in scored[:4]:  # the first topic that can really be raised with him
            try:
                row = _hold(session, tid, pid, topic, why, rng)
            except Exception:
                _log.warning("CPU meeting failed (%s, %s)", topic, pid, exc_info=True)
                row = None
            if row:
                held.append(row)
                last_by_club[tid] = [season, day]
                break
    if held:
        session.cpu_meeting_last = last_by_club
        session.cpu_meeting_log = (list(getattr(session, "cpu_meeting_log", None) or []) + held)[-LOG_MAX:]
    return len(held)


def recent_meetings(session: Any, limit: int = 12) -> List[Dict[str, Any]]:
    """Newest first, with club names, for the Player Meetings screen."""
    teams = getattr(session, "team_by_id", None) or {}
    out = []
    for row in reversed(list(getattr(session, "cpu_meeting_log", None) or [])[-limit:]):
        t = teams.get(str(row.get("team_id")))
        out.append({**row, "team_abbr": str(getattr(t, "abbreviation", "") or ""), "team_name": str(getattr(t, "name", "") or "")})
    return out
