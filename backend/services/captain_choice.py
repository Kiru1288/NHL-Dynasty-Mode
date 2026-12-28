"""Before every season the GM names a captain. Anyone on the roster can wear the C; the room judges the choice.

The question stays open until the club's first regular-season game. Playing on without an answer counts as
starting without a captain.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

NO_CAPTAIN_HIT = -3.0      # every player, once, when the season starts without a C
PASSED_OVER_HIT = -4.0     # the obvious leader who was skipped for a poor one
WEAK_C, STRONG_C = 60.0, 80.0


def _season(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 0) or 0)


def _games_played(session: Any, tid: str) -> int:
    rec = (getattr(getattr(session, "standings", None), "records", None) or {}).get(str(tid))
    if rec is not None:
        return int(getattr(rec, "gp", 0) or 0)
    team = (getattr(session, "team_by_id", None) or {}).get(str(tid))
    bucket = ((getattr(session, "box_score_book", None) or {}).get("seasons") or {}).get(str(_season(session))) or {}
    return sum(1 for g in (bucket.get("games") or {}).values()
               if team is not None and str(g.get("scope") or "regular_season") == "regular_season" and str(tid) in (str(g.get("home")), str(g.get("away"))))


def is_open(session: Any) -> bool:
    """Should the GM be asked now?"""
    uid = str(getattr(session, "user_team_id", "") or "")
    if not uid or getattr(session, "_captain_season", None) == _season(session):
        return False
    if str(getattr(session, "phase", "") or "").lower() not in ("preseason", "regular", "regular_season"):
        return False
    return _games_played(session, uid) == 0


def lean_block(session: Any) -> Optional[Dict[str, Any]]:
    return {"open": True, "season": _season(session)} if is_open(session) else None


def _push(p: Any, d: float) -> None:
    from app.sim_engine.world import morale as wm

    wm.push_to_psych(p, max(1.0, min(99.0, float(wm.get_morale_100(p)) + d)))


def _roster(session: Any, tid: str) -> Dict[str, Any]:
    from services.legacy_hall import _pid, _team

    return {_pid(p): p for p in (getattr(_team(session, tid), "roster", None) or []) if not getattr(p, "retired", False)}


def options(session: Any) -> Dict[str, Any]:
    """Every player on the roster, best leader first, and what the room would make of each."""
    from app.sim_engine.entities.ratings_model import player_overall_display
    from services.legacy_hall import captain_candidates, current_captains
    from services.trade_trees import _face

    tid = str(session.user_team_id)
    people = _roster(session, tid)
    rows = captain_candidates(session, tid, limit=99)["candidates"]
    best = max([r["score"] or 0 for r in rows] or [0])
    for r in rows:
        p = people.get(r["player_id"])
        r["overall"] = round(player_overall_display(p) or 0) if p is not None else None
        r["face"] = _face(p)
        r["room"] = _verdict(r["score"], best)
        r["evidence"] = {k: v for k, v in (r.get("evidence") or {}).items() if v}
    return {"open": is_open(session), "season": _season(session), "players": rows, **current_captains(session, tid),
            "without": "Every player loses 3 morale now and the room keeps slipping each week until someone wears the C."}


def _verdict(score: Optional[float], best: float) -> Dict[str, str]:
    s = float(score or 0)
    if s >= STRONG_C:
        return {"tone": "good", "text": "The room is behind him. Losses sting less and slumping teammates recover faster."}
    if s >= 70:
        return {"tone": "ok", "text": "A solid choice. The room will follow him."}
    if s >= WEAK_C:
        return {"tone": "ok", "text": "Accepted, but he will not change much in the room."}
    return {"tone": "bad", "text": "The room will question it." + (" The leader you passed over will take it badly." if best >= STRONG_C else "")}


def decide(session: Any, captain_id: Optional[str], alternate_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    from services.legacy_hall import _pname, appoint_captaincy, captain_candidates, current_captains

    tid = str(session.user_team_id)
    if not captain_id:
        if current_captains(session, tid)["captain"]:
            appoint_captaincy(session, tid, None, [])
        return {"notes": start_without(session)}
    before = str((current_captains(session, tid)["captain"] or {}).get("player_id") or "")
    out = appoint_captaincy(session, tid, str(captain_id), list(alternate_ids or []))
    notes = list(out.get("effects") or [])
    people = _roster(session, tid)
    rows = captain_candidates(session, tid, limit=99)["candidates"]
    score = next((float(r["score"] or 0) for r in rows if r["player_id"] == str(captain_id)), 0.0)
    if before != str(captain_id):
        if score >= STRONG_C:
            for pid, p in people.items():
                if pid != str(captain_id):
                    _push(p, 1.5)
            notes.append("The room likes it (every player +1.5 morale)")
        elif score < WEAK_C:
            for pid, p in people.items():
                if pid != str(captain_id):
                    _push(p, -1.5)
            notes.append("The room is not sure about it (every player -1.5 morale)")
            top = rows[0]
            if float(top["score"] or 0) >= STRONG_C and top["player_id"] not in [str(a) for a in alternate_ids or []]:
                _push(people[top["player_id"]], PASSED_OVER_HIT)
                notes.append(f"{top['name']} expected the C and got nothing (morale {PASSED_OVER_HIT:.0f})")
    elif before:
        notes.append(f"{_pname(people[before])} keeps the C")
    session._captain_season = _season(session)
    _refresh(session)
    return {"notes": notes}


def start_without(session: Any) -> List[str]:
    """No C on opening night."""
    from services.legacy_hall import _brand_wire

    tid = str(session.user_team_id)
    session._captain_season = _season(session)
    for p in _roster(session, tid).values():
        _push(p, NO_CAPTAIN_HIT)
    _brand_wire(session, "No captain on opening night", "The room starts the season without a C. Players are asking who speaks for them.", tid)
    _refresh(session)
    return ["No captain named: every player loses 3 morale, and the room slips a little every week until you name one"]


def settle_unanswered(session: Any) -> None:
    """The season began and nobody answered: a captain from last year stays on, an empty seat hurts."""
    from services.legacy_hall import current_captains

    if getattr(session, "_captain_season", None) == _season(session) or str(getattr(session, "phase", "") or "").lower() not in ("regular", "regular_season"):
        return
    uid = str(getattr(session, "user_team_id", "") or "")
    if not uid or not _games_played(session, uid):
        return
    if current_captains(session, uid)["captain"]:
        session._captain_season = _season(session)
    else:
        start_without(session)


def _refresh(session: Any) -> None:
    from services.franchise_sim import invalidate_session_payload_caches

    session._brand_cache = {}
    (getattr(session, "legacy", None) or {}).pop("_brand_week", None) if isinstance(getattr(session, "legacy", None), dict) else None
    invalidate_session_payload_caches(session, reason="roster_move")
