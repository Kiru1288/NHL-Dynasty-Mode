"""Locker-room and off-ice drama with real sim consequences.

Stories used to be mostly filler ("X scores his first of the season", "off-ice
expenses are nagging at Y"). This module does two things:

1. Filler routing: low-stakes notes go to ``session.storyline_wire`` instead of the
   Stories tab (they still exist; they just don't pose as stories).
2. Drama: missed flights, practice fights, cheating scandals, social-media beefs,
   curfew violations, bench blow-ups, gambling probes... Every event changes the sim:
     * player morale / confidence / media stress, team morale, fan mood
       (storyline_engine._apply_storyline_effects)
     * temporary effective-OVR hits that wear off after N games
       (storyline_conduct.apply_temporary_ovr_modifier)
     * team-discipline scratches that really keep him out of the lineup
       (the conduct games counter the lineup and game loop already respect)
     * teammate pair chemistry (systems.chemistry relationships + pair form)
     * promises (storyline_engine.create_universe_promise)
   Your club gets a choice for each; ignore it 10 days and the default applies.
   CPU clubs resolve their own and only notable ones reach the league stories.
"""
from __future__ import annotations

import random
import zlib
from typing import Any, Callable, Dict, List, Optional, Tuple

import logging as _logging_swallow

_swallowed_log = _logging_swallow.getLogger(__name__)

WIRE_CAP = 80
AUTO_RESOLVE_DAYS = 10
USER_DAILY_P = 0.034     # about one a month for your club
CPU_DAILY_P = 0.0065     # about one a season-and-a-half for each other club
FILLER_VERSION = 1

FILLER_TYPES = {
    "first_goal", "player_goal", "locker_room_pulse", "unexpected_expense", "home_repairs", "poor_sleep",
    "rolling_hot", "room_belonging", "ahl_callup", "ahl_senddown", "fan_mood", "family_settles",
    "charity_success", "shutout", "fan_moment", "winning_concern", "mentor_session",
}


# ----------------------------------------------------------------- filler routing
def is_filler(ev: Dict[str, Any]) -> bool:
    if not isinstance(ev, dict):
        return False
    if ev.get("action_options"):
        return False
    t = str(ev.get("type") or "").lower()
    return t in FILLER_TYPES


def route_filler(session: Any, ev: Dict[str, Any]) -> bool:
    """True when the event went to the wire instead of the Stories tab."""
    if not is_filler(ev):
        return False
    wire = list(getattr(session, "storyline_wire", None) or [])
    wire.append({k: ev.get(k) for k in ("type", "date", "calendar_iso", "headline", "summary", "team_id", "team_abbrev", "player_name")})
    session.storyline_wire = wire[-WIRE_CAP:]
    return True


def purge_filler(session: Any) -> int:
    if int(getattr(session, "_drama_filler_purged", 0) or 0) >= FILLER_VERSION:
        return 0
    session._drama_filler_purged = FILLER_VERSION
    rows = list(getattr(session, "storyline_events", None) or [])
    keep, moved = [], 0
    for ev in rows:
        if route_filler(session, ev):
            moved += 1
        else:
            keep.append(ev)
    session.storyline_events = keep
    return moved


# ----------------------------------------------------------------- helpers
def _rng(*parts: Any) -> random.Random:
    return random.Random(zlib.crc32("|".join(str(p) for p in parts).encode()) & 0xFFFFFFFF)


def _league(session: Any) -> Any:
    return getattr(getattr(session, "sim", None), "league", None)


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")


def _pid(p: Any) -> str:
    return str(getattr(p, "id", "") or getattr(p, "player_id", "") or "")


def _name(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "name", "") or getattr(p, "name", "") or "A player")


def _last(p: Any) -> str:
    n = _name(p).split()
    return n[-1] if n else _name(p)


def _age(p: Any) -> int:
    try:
        return int(getattr(getattr(p, "identity", None), "age", 0) or 0)
    except (TypeError, ValueError):
        return 27


def _ovr(p: Any) -> float:
    from services.lineup_integrity import player_ovr

    return float(player_ovr(p))


def _pos(p: Any) -> str:
    from services.lineup_integrity import position_bucket

    return str(position_bucket(p))


def _team_name(team: Any) -> str:
    return str(getattr(team, "name", "") or getattr(team, "abbreviation", "") or "")


def _psych_val(p: Any, attr: str, default: float = 0.5) -> float:
    psych = getattr(p, "psych", None)
    try:
        return float(getattr(psych, attr, default)) if psych is not None else default
    except (TypeError, ValueError):
        return default


def _today_iso(session: Any) -> str:
    try:
        from services.franchise_sim import _today_iso as _t

        return str(_t(session) or "")
    except Exception:
        return ""


def _cursor(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or 0)


def _player_by_id(session: Any, pid: str) -> Tuple[Optional[Any], Optional[Any]]:
    for t in list(getattr(_league(session), "teams", None) or []):
        for p in list(getattr(t, "roster", None) or []):
            if _pid(p) == str(pid):
                return p, t
    return None, None


def _partnered(session: Any, p: Any) -> bool:
    ent = (getattr(session, "universe_players", None) or {}).get(_pid(p)) or {}
    life = ent.get("life") if isinstance(ent, dict) else None
    if isinstance(life, dict):
        status = str(life.get("relationship_status") or life.get("relationship") or "").lower()
        if status:
            return status in ("married", "engaged", "partnered", "relationship", "dating", "long_term")
        if life.get("partner") or life.get("spouse"):
            return True
    return _age(p) >= 25 and (zlib.crc32(_pid(p).encode()) % 100) < 55


def _risk(session: Any, p: Any) -> float:
    """Who drama finds: young, unhappy, under media heat, or flagged for character."""
    w = 1.0
    age = _age(p)
    if age <= 23:
        w *= 1.5
    elif age >= 32:
        w *= 0.6
    w *= 1.0 + (0.5 - _psych_val(p, "morale")) * 1.4
    w *= 1.0 + (_psych_val(p, "media_stress", 0.3) - 0.3) * 1.0
    if getattr(p, "character_concerns", False) or getattr(p, "_character_concerns", False):
        w *= 1.8
    return max(0.15, w)


# ----------------------------------------------------------------- effects
def _psych(session: Any, team_id: str, pid: str, effects: Dict[str, Any]) -> None:
    if not effects:
        return
    try:
        from app.sim_engine.franchise.storyline_engine import _apply_storyline_effects

        _apply_storyline_effects(session, str(team_id), str(pid), dict(effects))
    except Exception:
        _swallowed_log.debug("drama psych failed", exc_info=True)


def _temp_ovr(p: Any, amount: int, games: int, sid: str, reason: str) -> None:
    try:
        from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier

        apply_temporary_ovr_modifier(p, source="drama", amount=int(amount), reason=reason,
                                     duration_games=int(games), storyline_id=f"{sid}:{reason[:12]}")
    except Exception:
        _swallowed_log.debug("drama ovr modifier failed", exc_info=True)


def _clear_temp(p: Any, sid: str) -> None:
    try:
        from app.sim_engine.franchise.storyline_conduct import _ensure_modifiers

        for m in _ensure_modifiers(p):
            if str(m.get("storyline_id") or "").startswith(sid) and not m.get("resolved"):
                m["resolved"] = True
                m["games_remaining"] = 0
    except Exception:
        _swallowed_log.debug("drama clear modifier failed", exc_info=True)


def _scratch(p: Any, games: int) -> int:
    """Team-discipline scratch: he sits the next ``games`` games his club plays."""
    if p is None or getattr(p, "_conduct_incident_id", None):
        return 0
    cur = int(getattr(p, "_world_conduct_games_remaining", 0) or 0)
    setattr(p, "_world_conduct_games_remaining", max(cur, int(games)))
    return int(games)


def _chem(team: Any, a: Any, b: Any, delta: float, form: Optional[float] = None) -> None:
    try:
        from app.sim_engine.systems import chemistry as C

        C._bump_pair_familiarity(a, b, float(delta))
        if form is not None:
            C._bump_pair_form(a, b, float(form))
        C.invalidate_team_chemistry_cache(team)
    except Exception:
        _swallowed_log.debug("drama chemistry failed", exc_info=True)


def _promise_minutes(session: Any, pid: str, sid: str) -> None:
    try:
        from app.sim_engine.franchise.storyline_engine import create_universe_promise

        create_universe_promise(session, {"type": "role_opportunity", "due_games": 6,
                                          "description": "More ice time, as promised after the bench blow-up.",
                                          "success_readiness": 0.5, "failure_readiness": -2.0}, pid, f"dec_{sid}")
    except Exception:
        _swallowed_log.debug("drama promise failed", exc_info=True)


def _room(session: Any, team: Any, effects: Dict[str, Any], *, exclude: Tuple[str, ...] = (), share: float = 0.5) -> None:
    """A slice of the room feels it: apply ``effects`` to some of the other players."""
    rng = _rng("droom", _cursor(session), _tid(team))
    for p in list(getattr(team, "roster", None) or []):
        if _pid(p) in exclude or rng.random() > share:
            continue
        _psych(session, _tid(team), _pid(p), effects)


# ----------------------------------------------------------------- catalogue
# Each builder returns None (not eligible) or a spec:
#   headline, summary, severity (low|medium|high), pids, impact(session, team, ctx),
#   options: [ {id, label, effect_summary, effects (psych on the primary player),
#               act(session, team, ctx)} ], default (option id), cpu_weights {id: w}
Spec = Dict[str, Any]


def _ev_missed_flight(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    reason = rng.choice(["overslept after a late night", "says his phone died", "was at a charity event that ran long",
                         "missed it with no explanation", "got the departure time wrong"])
    return {
        "type": "drama_missed_flight", "category": "locker_room", "severity": "medium",
        "headline": f"{_name(p)} misses the team flight",
        "summary": f"{_name(p)} {reason}, and he had to fly commercial to catch up with the team. The room is watching how you handle it.",
        "pids": [_pid(p)],
        "impact": lambda s, t, c: _psych(s, _tid(t), _pid(p), {"media_pressure": 2}),
        "options": [
            {"id": "dr_scratch", "label": "Scratch him for the next game", "effect_summary": "Sits 1 game · Morale -4 · Room respects it (team morale +2)",
             "effects": {"player_morale": -4}, "act": lambda s, t, c: (_scratch(p, 1), _psych(s, _tid(t), "", {"team_morale": 2}))},
            {"id": "dr_fine", "label": "Fine him, keep him in the lineup", "effect_summary": "Morale -2 · Media -1",
             "effects": {"player_morale": -2, "media_pressure": -1}, "act": None},
            {"id": "dr_slide", "label": "Let it slide", "effect_summary": "Morale +1 · Team morale -3 (double standard)",
             "effects": {"player_morale": 1}, "act": lambda s, t, c: _psych(s, _tid(t), "", {"team_morale": -3})},
        ],
        "default": "dr_slide", "cpu_weights": {"dr_scratch": 3, "dr_fine": 5, "dr_slide": 2},
    }


def _ev_practice_fight(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    if not others:
        return None
    q = rng.choice(others)
    cause = rng.choice(["a slash in a battle drill", "a comment about effort", "who was to blame for the last goal against",
                        "an old grudge from junior", "a dropped pass that ended in a turnover"])
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _chem(t, p, q, -18.0, form=-0.6)
        for x in (p, q):
            _psych(s, _tid(t), _pid(x), {"player_morale": -3})
        _psych(s, _tid(t), "", {"team_morale": -2})
    return {
        "type": "drama_practice_fight", "category": "locker_room", "severity": "high",
        "headline": f"{_name(p)} and {_name(q)} fight at practice",
        "summary": f"It started over {cause} and ended with gloves off. Teammates had to pull {_last(p)} and {_last(q)} apart. Their chemistry on the ice has taken a hit.",
        "pids": [_pid(p), _pid(q)], "impact": impact,
        "options": [
            {"id": "dr_mediate", "label": "Sit them down together", "effect_summary": "Their chemistry recovers partway · Morale +2 each",
             "effects": {"player_morale": 2}, "act": lambda s, t, c: (_chem(t, p, q, 10.0, form=0.2), _psych(s, _tid(t), _pid(q), {"player_morale": 2}))},
            {"id": "dr_split", "label": "Split them up in the lineup", "effect_summary": "No further damage · Keep them on different lines",
             "effects": {}, "act": None},
            {"id": "dr_fine_both", "label": "Fine both, public message", "effect_summary": "Team morale +1 · Both morale -2 · Media +1",
             "effects": {"player_morale": -2, "media_pressure": 1},
             "act": lambda s, t, c: (_psych(s, _tid(t), _pid(q), {"player_morale": -2}), _psych(s, _tid(t), "", {"team_morale": 1}))},
            {"id": "dr_ignore", "label": "Let them sort it out", "effect_summary": "Their chemistry worsens · Team morale -2",
             "effects": {}, "act": lambda s, t, c: (_chem(t, p, q, -8.0, form=-0.3), _psych(s, _tid(t), "", {"team_morale": -2}))},
        ],
        "default": "dr_ignore", "cpu_weights": {"dr_mediate": 4, "dr_split": 3, "dr_fine_both": 2, "dr_ignore": 1},
    }


def _ev_cheating(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    if not _partnered(session, p) or _age(p) < 22:
        return None
    sid_hint = f"cheat{_cursor(session)}"
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _psych(s, _tid(t), _pid(p), {"player_morale": -8, "player_confidence": -6, "media_pressure": 6})
        _temp_ovr(p, -3, 8, c["sid"], "distracted")
        _psych(s, _tid(t), "", {"team_morale": -1, "fan_confidence": -1})
    return {
        "type": "drama_cheating_scandal", "category": "personal_life", "severity": "high",
        "headline": f"Tabloids: {_name(p)} caught cheating on his partner",
        "summary": f"Photos of {_name(p)} with another woman are all over social media and his partner has gone public. He's distracted at practice (-3 on the ice for about 8 games) and the media won't let it go.",
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_leave", "label": "Give him personal leave", "effect_summary": "Misses 2 games · Distraction shrinks to -1 for 4 games · Morale +4",
             "effects": {"player_morale": 4, "media_pressure": -2},
             "act": lambda s, t, c: (_scratch(p, 2), _clear_temp(p, c["sid"]), _temp_ovr(p, -1, 4, c["sid"] + "b", "healing"))},
            {"id": "dr_support", "label": "Stand by him publicly", "effect_summary": "Morale +2 · Media -2 · Fans -1",
             "effects": {"player_morale": 2, "media_pressure": -2, "fan_confidence": -1}, "act": None},
            {"id": "dr_nocomment", "label": "No comment: a private matter", "effect_summary": "Media +2 · Story drags on",
             "effects": {"media_pressure": 2}, "act": None},
        ],
        "default": "dr_nocomment", "cpu_weights": {"dr_leave": 3, "dr_support": 3, "dr_nocomment": 4},
    }


def _ev_social_beef(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    target_kind = rng.choice(["teammate", "teammate", "opponent", "fans", "coach"])
    q = rng.choice(others) if (target_kind == "teammate" and others) else None
    if target_kind == "teammate" and q is None:
        target_kind = "fans"
    lg = _league(session)
    opp = rng.choice([t for t in list(getattr(lg, "teams", None) or []) if _tid(t) != _tid(team)] or [team])
    tgt = {"teammate": _name(q) if q is not None else "a teammate", "opponent": f"the {_team_name(opp)}",
           "fans": "his own fans", "coach": "the coaching staff"}[target_kind]
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _psych(s, _tid(t), _pid(p), {"media_pressure": 4})
        if q is not None:
            _chem(t, p, q, -12.0, form=-0.4)
            _psych(s, _tid(t), _pid(q), {"player_morale": -3})
        elif target_kind == "fans":
            _psych(s, _tid(t), "", {"fan_confidence": -3})
        elif target_kind == "coach":
            _psych(s, _tid(t), _pid(p), {"gm_trust": -3})
            _psych(s, _tid(t), "", {"team_morale": -2})
    return {
        "type": "drama_social_beef", "category": "media", "severity": "medium",
        "headline": f"{_name(p)} starts a social media war with {tgt}",
        "summary": f"A late-night post from {_name(p)} took a shot at {tgt}. It has been screenshotted everywhere."
                   + (f" {_last(q)} isn't talking to him." if q is not None else ""),
        "pids": [_pid(p)] + ([_pid(q)] if q is not None else []), "impact": impact,
        "options": [
            {"id": "dr_apologize", "label": "Make him delete it and apologize", "effect_summary": "Morale -2 · Media -3" + (" · Chemistry recovers partway" if q is not None else ""),
             "effects": {"player_morale": -2, "media_pressure": -3},
             "act": (lambda s, t, c: _chem(t, p, q, 7.0)) if q is not None else None},
            {"id": "dr_defend", "label": "Defend him", "effect_summary": "Morale +3 · Media +3" + (" · Team morale -2" if target_kind in ("teammate", "coach") else ""),
             "effects": {"player_morale": 3, "media_pressure": 3},
             "act": (lambda s, t, c: _psych(s, _tid(t), "", {"team_morale": -2})) if target_kind in ("teammate", "coach") else None},
            {"id": "dr_discipline", "label": "Bench him a game", "effect_summary": "Sits 1 game · Morale -5 · Team morale +1",
             "effects": {"player_morale": -5}, "act": lambda s, t, c: (_scratch(p, 1), _psych(s, _tid(t), "", {"team_morale": 1}))},
        ],
        "default": "dr_defend", "cpu_weights": {"dr_apologize": 5, "dr_defend": 2, "dr_discipline": 2},
    }


def _ev_curfew(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    city = str(getattr(team, "city", "") or "town")
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _temp_ovr(p, -4, 2, c["sid"], "hungover")
        _psych(s, _tid(t), _pid(p), {"media_pressure": 3})
    return {
        "type": "drama_curfew", "category": "locker_room", "severity": "medium",
        "headline": f"{_name(p)} spotted at a nightclub hours before game time",
        "summary": f"Fans posted video of {_name(p)} out in {city} at 3 a.m. the night before a game. He looked it on the ice (-4 for the next 2 games).",
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_bench", "label": "Healthy scratch next game", "effect_summary": "Sits 1 game · Morale -4 · Team morale +2",
             "effects": {"player_morale": -4}, "act": lambda s, t, c: (_scratch(p, 1), _psych(s, _tid(t), "", {"team_morale": 2}))},
            {"id": "dr_fine", "label": "Fine him", "effect_summary": "Morale -2 · Media -1", "effects": {"player_morale": -2, "media_pressure": -1}, "act": None},
            {"id": "dr_ignore", "label": "Boys will be boys", "effect_summary": "Morale +1 · He'll do it again",
             "effects": {"player_morale": 1}, "act": lambda s, t, c: setattr(p, "_drama_repeat_risk", float(getattr(p, "_drama_repeat_risk", 1.0) or 1.0) * 1.8)},
        ],
        "default": "dr_ignore", "cpu_weights": {"dr_bench": 3, "dr_fine": 5, "dr_ignore": 2},
    }


def _ev_bench_blowup(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _psych(s, _tid(t), _pid(p), {"player_morale": -5, "media_pressure": 3})
        _psych(s, _tid(t), "", {"team_morale": -2})
    return {
        "type": "drama_bench_blowup", "category": "locker_room", "severity": "high",
        "headline": f"{_name(p)} screams at the coach on the bench",
        "summary": f"Cameras caught {_name(p)} going off at the coaching staff about his ice time. The coach wants you to back him; the player wants to know where he stands.",
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_side_coach", "label": "Back the coach", "effect_summary": "Morale -4 · Trust in you -3 · Team morale +2",
             "effects": {"player_morale": -4, "gm_trust": -3}, "act": lambda s, t, c: _psych(s, _tid(t), "", {"team_morale": 2})},
            {"id": "dr_side_player", "label": "Side with the player", "effect_summary": "Morale +4 · Coach undermined: team morale -2, media +2",
             "effects": {"player_morale": 4, "media_pressure": 2}, "act": lambda s, t, c: _psych(s, _tid(t), "", {"team_morale": -2})},
            {"id": "dr_promise", "label": "Promise him a bigger role", "effect_summary": "Morale +3 · Promise: move him up the lineup within 6 games",
             "effects": {"player_morale": 3}, "act": lambda s, t, c: _promise_minutes(s, _pid(p), c["sid"])},
        ],
        "default": "dr_side_coach", "cpu_weights": {"dr_side_coach": 6, "dr_side_player": 1, "dr_promise": 3},
    }


def _ev_captain_callout(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    vets = [x for x in list(getattr(team, "roster", None) or []) if _age(x) >= 28]
    if not vets:
        return None
    leader = max(vets, key=lambda x: (_ovr(x), _age(x)))
    rally = rng.random() < (0.45 + (_ovr(leader) - 75.0) * 0.02)
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        if rally:
            _psych(s, _tid(t), "", {"team_morale": 3})
            _room(s, t, {"player_confidence": 2}, exclude=(_pid(leader),), share=0.6)
        else:
            _psych(s, _tid(t), "", {"team_morale": -3})
            _room(s, t, {"player_morale": -2}, exclude=(_pid(leader),), share=0.4)
    return {
        "type": "drama_captain_callout", "category": "locker_room", "severity": "medium",
        "headline": f"{_name(leader)} calls out teammates after the loss",
        "summary": (f"\"Some guys in here need to look in the mirror.\" {_name(leader)} went public. "
                    + ("The room responded: practice was the sharpest it's been in weeks." if rally
                       else "It didn't land. Younger players feel singled out and the room is split.")),
        "pids": [_pid(leader)], "impact": impact,
        "options": [
            {"id": "dr_back_leader", "label": "Back him publicly", "effect_summary": "Leader morale +3 · " + ("Team morale +1" if rally else "Team morale -1"),
             "effects": {"player_morale": 3}, "act": lambda s, t, c: _psych(s, _tid(t), "", {"team_morale": 1 if rally else -1})},
            {"id": "dr_inside", "label": "Tell him to keep it in the room", "effect_summary": "Leader morale -2 · Media -2",
             "effects": {"player_morale": -2, "media_pressure": -2}, "act": None},
        ],
        "default": "dr_inside", "cpu_weights": {"dr_back_leader": 5, "dr_inside": 5},
        "primary": leader,
    }


def _ev_hazing(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    rookies = [x for x in list(getattr(team, "roster", None) or []) if _age(x) <= 22]
    if not rookies:
        return None
    r = rng.choice(rookies)
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _psych(s, _tid(t), _pid(r), {"player_morale": -6, "development_confidence": -4, "media_pressure": 2})
    return {
        "type": "drama_hazing", "category": "locker_room", "severity": "medium",
        "headline": f"Rookie dinner gone wrong: {_name(r)} stuck with a $28,000 bill",
        "summary": f"The veterans' rookie-dinner prank on {_name(r)} went too far, and his agent is unhappy. A rookie who feels like an outsider develops slower.",
        "pids": [_pid(r)], "impact": impact, "primary": r,
        "options": [
            {"id": "dr_crackdown", "label": "Make the vets pay and apologize", "effect_summary": "Rookie morale +5, development confidence +3 · Team morale -1",
             "effects": {"player_morale": 5, "development_confidence": 3}, "act": lambda s, t, c: _psych(s, _tid(t), "", {"team_morale": -1})},
            {"id": "dr_tradition", "label": "It's tradition", "effect_summary": "Rookie morale -2 · Team morale +1",
             "effects": {"player_morale": -2}, "act": lambda s, t, c: _psych(s, _tid(t), "", {"team_morale": 1})},
        ],
        "default": "dr_tradition", "cpu_weights": {"dr_crackdown": 5, "dr_tradition": 5},
    }


def _ev_gambling(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _psych(s, _tid(t), _pid(p), {"player_morale": -5, "media_pressure": 6})
        _temp_ovr(p, -2, 6, c["sid"], "probe")
        guilty = rng.random() < 0.15
        _followup(s, c["sid"], due_days=14, kind="gambling_verdict", pid=_pid(p), team_id=_tid(t), guilty=guilty)
    return {
        "type": "drama_gambling_probe", "category": "scandal", "severity": "high",
        "headline": f"League looking into {_name(p)} over sports betting",
        "summary": f"The league has opened an inquiry into betting activity linked to {_name(p)}. A ruling is expected in about two weeks. Until then the cloud follows him (-2 for 6 games).",
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_cooperate", "label": "Cooperate fully, say nothing else", "effect_summary": "Media -2",
             "effects": {"media_pressure": -2}, "act": None},
            {"id": "dr_back_him", "label": "Publicly back your player", "effect_summary": "Morale +4 · If he's found guilty, fans -4 and the owner takes note",
             "effects": {"player_morale": 4}, "act": lambda s, t, c: _flag_followup(s, c["sid"], "backed", True)},
            {"id": "dr_sit", "label": "Sit him until it's resolved", "effect_summary": "Sits 3 games · Morale -6 · Media -3",
             "effects": {"player_morale": -6, "media_pressure": -3}, "act": lambda s, t, c: _scratch(p, 3)},
        ],
        "default": "dr_cooperate", "cpu_weights": {"dr_cooperate": 6, "dr_back_him": 2, "dr_sit": 2},
    }


def _ev_rehab_party(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    injured = [x for x in list(getattr(team, "roster", None) or []) if int(getattr(x, "_world_injury_games_remaining", 0) or 0) >= 3]
    if not injured:
        return None
    x = rng.choice(injured)
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        x._world_injury_games_remaining = int(getattr(x, "_world_injury_games_remaining", 0) or 0) + 3
        _psych(s, _tid(t), _pid(x), {"media_pressure": 3})
    return {
        "type": "drama_rehab_party", "category": "personal_life", "severity": "medium",
        "headline": f"Injured {_name(x)} filmed partying in Vegas",
        "summary": f"While the team trains, {_name(x)} was filmed at a Las Vegas pool party. The training staff say his recovery has slipped by about three games.",
        "pids": [_pid(x)], "impact": impact, "primary": x,
        "options": [
            {"id": "dr_fine", "label": "Fine him and set a rehab schedule", "effect_summary": "Morale -3 · Recovers one game sooner",
             "effects": {"player_morale": -3}, "act": lambda s, t, c: setattr(x, "_world_injury_games_remaining", max(1, int(getattr(x, "_world_injury_games_remaining", 1) or 1) - 1))},
            {"id": "dr_shrug", "label": "He's an adult", "effect_summary": "Morale +1 · Team morale -2",
             "effects": {"player_morale": 1}, "act": lambda s, t, c: _psych(s, _tid(t), "", {"team_morale": -2})},
        ],
        "default": "dr_shrug", "cpu_weights": {"dr_fine": 7, "dr_shrug": 3},
    }


def _ev_family_emergency(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    return {
        "type": "drama_family_emergency", "category": "personal_life", "severity": "medium",
        "headline": f"{_name(p)} leaves the team for a family emergency",
        "summary": f"{_name(p)} has flown home after a family emergency. The room has rallied around him.",
        "pids": [_pid(p)], "impact": lambda s, t, c: _psych(s, _tid(t), "", {"team_morale": 2}),
        "options": [
            {"id": "dr_grant", "label": "Take all the time you need", "effect_summary": "Misses 3 games · Morale +5 · Trust in you +4",
             "effects": {"player_morale": 5, "gm_trust": 4}, "act": lambda s, t, c: _scratch(p, 3)},
            {"id": "dr_short", "label": "Ask him back after one game", "effect_summary": "Misses 1 game · Morale -6 · Trust in you -5",
             "effects": {"player_morale": -6, "gm_trust": -5}, "act": lambda s, t, c: _scratch(p, 1)},
        ],
        "default": "dr_grant", "cpu_weights": {"dr_grant": 8, "dr_short": 2},
    }


def _ev_good_deed(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    deed = rng.choice(["paid off a single mom's grocery bill in line", "spent his day off at the children's hospital",
                       "pulled a driver out of a car crash on the highway", "bought the whole minor-hockey team new gear"])
    return {
        "type": "drama_good_deed", "category": "community", "severity": "low",
        "headline": f"{_name(p)} goes viral for the right reasons",
        "summary": f"Video of {_name(p)}: he {deed}. The city loves him.",
        "pids": [_pid(p)],
        "impact": lambda s, t, c: (_psych(s, _tid(t), _pid(p), {"player_morale": 4, "player_confidence": 2, "media_pressure": -2}),
                                   _psych(s, _tid(t), "", {"fan_confidence": 3, "team_morale": 1})),
        "options": [], "default": None, "cpu_weights": {},
    }


def _ev_agent_rant(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _psych(s, _tid(t), _pid(p), {"player_morale": -3, "gm_trust": -4, "media_pressure": 3})
    return {
        "type": "drama_agent_rant", "category": "business", "severity": "medium",
        "headline": f"{_name(p)}'s agent rips the organization on a podcast",
        "summary": f"\"My client deserves better than how he's being used.\" {_name(p)}'s agent went on the record. Trade chatter has started.",
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_meet", "label": "Meet the agent and player", "effect_summary": "Trust in you +4 · Morale +2",
             "effects": {"gm_trust": 4, "player_morale": 2}, "act": None},
            {"id": "dr_promise", "label": "Promise a bigger role", "effect_summary": "Morale +3 · Promise: move him up the lineup within 6 games",
             "effects": {"player_morale": 3}, "act": lambda s, t, c: _promise_minutes(s, _pid(p), c["sid"])},
            {"id": "dr_ignore", "label": "Ignore it", "effect_summary": "Trust in you -2 · Media +2",
             "effects": {"gm_trust": -2, "media_pressure": 2}, "act": None},
        ],
        "default": "dr_ignore", "cpu_weights": {"dr_meet": 5, "dr_promise": 2, "dr_ignore": 3},
    }


def _ev_partners_feud(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    if not others:
        return None
    q = rng.choice(others)
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _chem(t, p, q, -9.0)
        for x in (p, q):
            _psych(s, _tid(t), _pid(x), {"player_morale": -2})
    return {
        "type": "drama_partners_feud", "category": "personal_life", "severity": "low",
        "headline": f"The partners of {_name(p)} and {_name(q)} feud online",
        "summary": f"It started with a comment on an Instagram post and it's now a full-blown feud. {_last(p)} and {_last(q)} are caught in the middle, and it's awkward in the room.",
        "pids": [_pid(p), _pid(q)], "impact": impact,
        "options": [
            {"id": "dr_family_day", "label": "Host a team family day", "effect_summary": "Their chemistry recovers · Team morale +1",
             "effects": {"player_morale": 1}, "act": lambda s, t, c: (_chem(t, p, q, 7.0), _psych(s, _tid(t), "", {"team_morale": 1}))},
            {"id": "dr_stay_out", "label": "Stay out of it", "effect_summary": "Nothing changes", "effects": {}, "act": None},
        ],
        "default": "dr_stay_out", "cpu_weights": {"dr_family_day": 4, "dr_stay_out": 6},
    }


def _ev_storm(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    place = rng.choice(["his hometown", "his cottage up north", "his brother's wedding", "a family funeral"])
    return {
        "type": "drama_stranded", "category": "personal_life", "severity": "low",
        "headline": f"{_name(p)} stranded by a snowstorm",
        "summary": f"Flights out of {place} are grounded and {_name(p)} won't make it back for the next game.",
        "pids": [_pid(p)], "impact": lambda s, t, c: _scratch(p, 1),
        "options": [
            {"id": "dr_charter", "label": "Pay for a private charter", "effect_summary": "He makes it back (no missed game) · Trust in you +3",
             "effects": {"gm_trust": 3, "player_morale": 2}, "act": lambda s, t, c: setattr(p, "_world_conduct_games_remaining", 0)},
            {"id": "dr_wait", "label": "He'll be back when he's back", "effect_summary": "Misses 1 game", "effects": {}, "act": None},
        ],
        "default": "dr_wait", "cpu_weights": {"dr_charter": 3, "dr_wait": 7},
    }


def _ev_star_feud(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    lg = _league(session)
    rivals = [t for t in list(getattr(lg, "teams", None) or []) if _tid(t) != _tid(team)]
    if not rivals:
        return None
    opp = rng.choice(rivals)
    stars = sorted(list(getattr(opp, "roster", None) or []), key=_ovr, reverse=True)[:3]
    if not stars:
        return None
    foe = rng.choice(stars)
    return {
        "type": "drama_star_feud", "category": "rivalry", "severity": "low",
        "headline": f"{_name(p)} and {_name(foe)} trade shots in the media",
        "summary": f"{_name(foe)} of the {_team_name(opp)} called {_name(p)} \"overrated\" on a podcast. {_last(p)} fired back. Circle the next meeting.",
        "pids": [_pid(p)],
        "impact": lambda s, t, c: _psych(s, _tid(t), _pid(p), {"player_confidence": 2, "media_pressure": 2}),
        "options": [
            {"id": "dr_fuel", "label": "Let him use it as fuel", "effect_summary": "+2 on the ice for 3 games · Media +2",
             "effects": {"media_pressure": 2}, "act": lambda s, t, c: _temp_ovr(p, 2, 3, c["sid"], "motivated")},
            {"id": "dr_calm", "label": "Tell him to drop it", "effect_summary": "Media -2 · Morale -1",
             "effects": {"media_pressure": -2, "player_morale": -1}, "act": None},
        ],
        "default": "dr_fuel", "cpu_weights": {"dr_fuel": 6, "dr_calm": 4},
    }


def _ev_out_of_shape(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _temp_ovr(p, -2, 6, c["sid"], "conditioning")
        _psych(s, _tid(t), _pid(p), {"media_pressure": 1})
    return {
        "type": "drama_out_of_shape", "category": "locker_room", "severity": "low",
        "headline": f"{_name(p)} fails the team's fitness test",
        "summary": f"{_name(p)} reported heavy and failed the VO2 test. He's a step slow (-2 for about 6 games).",
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_program", "label": "Put him on a strict conditioning plan", "effect_summary": "Penalty ends after 3 games · Morale -2",
             "effects": {"player_morale": -2}, "act": lambda s, t, c: (_clear_temp(p, c["sid"]), _temp_ovr(p, -2, 3, c["sid"] + "b", "conditioning"))},
            {"id": "dr_scratch_fit", "label": "Scratch him until he's in shape", "effect_summary": "Sits 2 games, then the penalty is gone · Morale -4",
             "effects": {"player_morale": -4}, "act": lambda s, t, c: (_scratch(p, 2), _clear_temp(p, c["sid"]))},
            {"id": "dr_play_through", "label": "He'll skate into shape", "effect_summary": "Penalty runs its course", "effects": {}, "act": None},
        ],
        "default": "dr_play_through", "cpu_weights": {"dr_program": 5, "dr_scratch_fit": 1, "dr_play_through": 4},
    }


def _ev_prank(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    if not others:
        return None
    q = rng.choice(others)
    prank = rng.choice(["filled his car with packing peanuts", "replaced his stick tape with pink", "hired a mariachi band for his morning skate",
                        "put his face on every TV in the dressing room"])
    return {
        "type": "drama_prank", "category": "locker_room", "severity": "low",
        "headline": f"{_name(p)}'s prank on {_name(q)} goes viral",
        "summary": f"{_name(p)} {prank}, and the video has millions of views. The room hasn't laughed this hard all year.",
        "pids": [_pid(p), _pid(q)],
        "impact": lambda s, t, c: (_psych(s, _tid(t), "", {"team_morale": 2, "fan_confidence": 1}), _chem(t, p, q, 6.0)),
        "options": [], "default": None, "cpu_weights": {},
    }


def _ev_business(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    venture = rng.choice(["a crypto startup", "a podcast that tapes on game days", "a downtown restaurant", "an energy-drink brand"])
    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _temp_ovr(p, -1, 8, c["sid"], "distracted")
    return {
        "type": "drama_business", "category": "business", "severity": "low",
        "headline": f"{_name(p)}'s side business raises eyebrows",
        "summary": f"{_name(p)} is spending his off-days on {venture}. Coaches think his focus has slipped (-1 for about 8 games).",
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_focus", "label": "Ask him to put it on hold until summer", "effect_summary": "Penalty ends · Morale -2",
             "effects": {"player_morale": -2}, "act": lambda s, t, c: _clear_temp(p, c["sid"])},
            {"id": "dr_support_biz", "label": "Support it: life outside hockey", "effect_summary": "Morale +3 · Penalty stays",
             "effects": {"player_morale": 3}, "act": None},
        ],
        "default": "dr_support_biz", "cpu_weights": {"dr_focus": 5, "dr_support_biz": 5},
    }


CATALOGUE: List[Tuple[Callable[..., Optional[Spec]], float]] = [
    (_ev_missed_flight, 1.2), (_ev_practice_fight, 1.0), (_ev_cheating, 0.6), (_ev_social_beef, 1.2),
    (_ev_curfew, 1.0), (_ev_bench_blowup, 0.9), (_ev_captain_callout, 0.8), (_ev_hazing, 0.6),
    (_ev_gambling, 0.04), (_ev_rehab_party, 0.5), (_ev_family_emergency, 0.5), (_ev_good_deed, 0.9),
    (_ev_agent_rant, 0.7), (_ev_partners_feud, 0.6),
    (_ev_storm, 0.6), (_ev_star_feud, 0.9), (_ev_out_of_shape, 0.8), (_ev_prank, 0.8), (_ev_business, 0.6),
]
_BUILDERS = {fn.__name__: fn for fn, _ in CATALOGUE}


# ----------------------------------------------------------------- follow-ups
def _state(session: Any) -> Dict[str, Any]:
    st = getattr(session, "drama_state", None)
    if not isinstance(st, dict):
        st = {"events": {}, "followups": []}
        session.drama_state = st
    st.setdefault("events", {})
    st.setdefault("followups", [])
    return st


def _followup(session: Any, sid: str, *, due_days: int, kind: str, **data: Any) -> None:
    st = _state(session)
    st["followups"].append({"sid": sid, "due": _cursor(session) + int(due_days), "kind": kind, **data})


def _flag_followup(session: Any, sid: str, key: str, val: Any) -> None:
    for f in _state(session)["followups"]:
        if f.get("sid") == sid:
            f[key] = val


def _run_followups(session: Any) -> None:
    st = _state(session)
    now = _cursor(session)
    keep = []
    for f in st["followups"]:
        if int(f.get("due") or 0) > now:
            keep.append(f)
            continue
        if f.get("kind") == "gambling_verdict":
            p, team = _player_by_id(session, str(f.get("pid") or ""))
            if p is None or team is None:
                continue
            user = _tid(team) == str(getattr(session, "user_team_id", "") or "")
            if f.get("guilty"):
                games = _scratch(p, 6)
                _psych(session, _tid(team), _pid(p), {"player_morale": -8, "media_pressure": 5})
                if f.get("backed"):
                    _psych(session, _tid(team), "", {"fan_confidence": -4})
                head, body = (f"League suspends {_name(p)} {games} games for betting",
                              f"The inquiry found {_name(p)} broke the league's gambling policy. He's out {games} games.")
            else:
                _psych(session, _tid(team), _pid(p), {"player_morale": 3, "media_pressure": -4})
                _clear_temp(p, str(f.get("sid") or ""))
                head, body = (f"{_name(p)} cleared in betting inquiry", f"The league found no wrongdoing. {_name(p)} can put it behind him.")
            _record(session, {"type": "drama_gambling_ruling", "category": "scandal", "headline": head, "summary": body,
                              "team_id": _tid(team), "player_id": _pid(p), "player_name": _name(p),
                              "priority": "HIGH" if user else "MEDIUM"}, user=user, notable=True)
    st["followups"] = keep


# ----------------------------------------------------------------- firing
def _record(session: Any, ev: Dict[str, Any], *, user: bool, notable: bool) -> None:
    if not user and not notable:
        route_filler_force(session, ev)
        return
    ev.setdefault("date", _today_iso(session))
    ev.setdefault("calendar_iso", _today_iso(session))
    try:
        from services.franchise_sim import _record_storyline

        _record_storyline(session, ev)
    except Exception:
        _swallowed_log.debug("drama record failed", exc_info=True)


def route_filler_force(session: Any, ev: Dict[str, Any]) -> None:
    wire = list(getattr(session, "storyline_wire", None) or [])
    wire.append({k: ev.get(k) for k in ("type", "date", "calendar_iso", "headline", "summary", "team_id", "player_name")})
    session.storyline_wire = wire[-WIRE_CAP:]


def _eligible_roster(team: Any) -> List[Any]:
    from services.lineup_integrity import is_injured

    out = []
    for p in list(getattr(team, "roster", None) or []):
        if getattr(p, "retired", False) or is_injured(p):
            continue
        out.append(p)
    return out


def fire_drama(session: Any, team: Any, rng: random.Random) -> Optional[Dict[str, Any]]:
    roster = _eligible_roster(team)
    if len(roster) < 6:
        return None
    p = random.Random(rng.random()).choices(roster, weights=[_risk(session, x) * float(getattr(x, "_drama_repeat_risk", 1.0) or 1.0) for x in roster])[0]
    others = [x for x in roster if x is not p]
    builders = list(CATALOGUE)
    rng.shuffle(builders)
    spec = None
    for _ in range(6):
        fn = rng.choices([b for b, _ in builders], weights=[w for _, w in builders])[0]
        spec = fn(session, team, p, rng, others)
        if spec:
            break
    if not spec:
        return None
    primary = spec.get("primary") or p
    seq = int(getattr(session, "_drama_seq", 0) or 0) + 1
    session._drama_seq = seq
    sid = f"drama_{_tid(team)}_{_cursor(session)}_{seq}"
    ctx = {"sid": sid}
    try:
        spec["impact"](session, team, ctx)
    except Exception:
        _swallowed_log.debug("drama impact failed", exc_info=True)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    user = _tid(team) == user_tid
    pr = "HIGH" if spec["severity"] == "high" else ("MEDIUM" if spec["severity"] == "medium" else "LOW")
    ev = {
        "id": sid, "storyline_id": sid, "stable_key": sid, "type": spec["type"], "category": spec["category"],
        "headline": spec["headline"], "summary": spec["summary"], "team_id": _tid(team),
        "team_abbrev": str(getattr(team, "abbreviation", "") or ""), "team_name": _team_name(team),
        "player_id": _pid(primary), "player_name": _name(primary), "players": [_name(primary)],
        "related_player_ids": spec["pids"], "priority": pr, "severity": spec["severity"], "source_label": "Locker room",
    }
    st = _state(session)
    opts = spec.get("options") or []
    if user and opts:
        ev["action_options"] = [{"id": o["id"], "label": o["label"], "effects": dict(o.get("effects") or {}),
                                 "effect_summary": o.get("effect_summary") or ""} for o in opts]
        ev["requires_action"] = True
        st["events"][sid] = {"builder": spec["type"], "team_id": _tid(team), "pids": spec["pids"],
                             "created": _cursor(session), "default": spec.get("default"), "resolved": False}
        # Options' extra consequences live here (normalized storyline options only keep effects).
        _ACTS[sid] = {o["id"]: o.get("act") for o in opts}
        _record(session, ev, user=True, notable=True)
        if spec["severity"] == "high":
            try:
                from services.franchise_sim import _append_showcase_popup

                _append_showcase_popup(session, f"drama:{sid}", {
                    "kind": "storyline", "gm_alert": True, "theme": "warning", "source_label": "Locker room",
                    "headline": spec["headline"], "summary": spec["summary"], "storyline_id": sid,
                    "actions": [{"id": "storylines", "label": "Decide", "primary": True}],
                })
            except Exception:
                pass
        return ev
    # CPU club (or no choice): resolve it now.
    if opts:
        w = spec.get("cpu_weights") or {}
        o = rng.choices(opts, weights=[float(w.get(x["id"], 1.0)) for x in opts])[0]
        _psych(session, _tid(team), _pid(primary), dict(o.get("effects") or {}))
        if o.get("act"):
            try:
                o["act"](session, team, ctx)
            except Exception:
                _swallowed_log.debug("drama cpu act failed", exc_info=True)
        ev["summary"] = f"{spec['summary']} The club's response: {o['label'].lower()}."
    # League stories: only the ones people would talk about (a big name, or a real scandal).
    notable = user or (spec["severity"] == "high" and _ovr(primary) >= 76.0) or _ovr(primary) >= 86.0
    _record(session, ev, user=user, notable=notable)
    return ev


# In-memory option actions for this process; after a reload the effects-only path still
# applies (psych effects) and the act is rebuilt from the builder where possible.
_ACTS: Dict[str, Dict[str, Optional[Callable[..., Any]]]] = {}


def apply_drama_choice(session: Any, ev: Dict[str, Any], choice_id: str) -> Dict[str, Any]:
    """Extra consequences for a drama choice (scratches, chemistry, promises...).

    The psych effects on the primary player are already applied by the storyline
    choice path; this adds what those effects can't express."""
    sid = str(ev.get("storyline_id") or ev.get("id") or "")
    st = _state(session)
    entry = st["events"].get(sid)
    if not entry or entry.get("resolved"):
        return {}
    entry["resolved"] = True
    entry["choice"] = choice_id
    act = (_ACTS.get(sid) or {}).get(choice_id)
    if act is None and sid not in _ACTS:
        act = _rebuild_act(session, entry, choice_id, sid)
    team = (getattr(session, "team_by_id", None) or {}).get(str(entry.get("team_id") or ""))
    if act is not None and team is not None:
        try:
            act(session, team, {"sid": sid})
        except Exception:
            _swallowed_log.debug("drama act failed", exc_info=True)
    _ACTS.pop(sid, None)
    return {"drama_choice": choice_id}


_TYPE_TO_BUILDER = {
    "drama_missed_flight": "_ev_missed_flight", "drama_practice_fight": "_ev_practice_fight",
    "drama_cheating_scandal": "_ev_cheating", "drama_social_beef": "_ev_social_beef", "drama_curfew": "_ev_curfew",
    "drama_bench_blowup": "_ev_bench_blowup", "drama_captain_callout": "_ev_captain_callout", "drama_hazing": "_ev_hazing",
    "drama_gambling_probe": "_ev_gambling", "drama_rehab_party": "_ev_rehab_party",
    "drama_family_emergency": "_ev_family_emergency", "drama_good_deed": "_ev_good_deed",
    "drama_agent_rant": "_ev_agent_rant", "drama_partners_feud": "_ev_partners_feud",
    "drama_stranded": "_ev_storm", "drama_star_feud": "_ev_star_feud", "drama_out_of_shape": "_ev_out_of_shape",
    "drama_prank": "_ev_prank", "drama_business": "_ev_business",
}


def _rebuild_act(session: Any, entry: Dict[str, Any], choice_id: str, sid: str) -> Optional[Callable[..., Any]]:
    """After a save/reload the closures are gone: rebuild the option with the same players."""
    team = (getattr(session, "team_by_id", None) or {}).get(str(entry.get("team_id") or ""))
    fn = _BUILDERS.get(_TYPE_TO_BUILDER.get(str(entry.get("builder") or ""), ""))
    if team is None or fn is None:
        return None
    players = [x for x in (_player_by_id(session, pid)[0] for pid in list(entry.get("pids") or [])) if x is not None]
    if not players:
        return None
    try:
        spec = fn(session, team, players[0], _rng("rb", sid), players[1:])
    except Exception:
        return None
    for o in (spec or {}).get("options") or []:
        if o["id"] == choice_id:
            return o.get("act")
    return None


def _auto_resolve(session: Any) -> None:
    """Your club ignored a drama decision for 10 days: the default response happens."""
    st = _state(session)
    now = _cursor(session)
    for sid, entry in list(st["events"].items()):
        if entry.get("resolved"):
            if now - int(entry.get("created") or 0) > 120:
                st["events"].pop(sid, None)
            continue
        if now - int(entry.get("created") or 0) < AUTO_RESOLVE_DAYS or not entry.get("default"):
            continue
        try:
            from services.franchise_sim import apply_storyline_choice

            apply_storyline_choice(session, sid, str(entry["default"]))
        except Exception:
            entry["resolved"] = True


def tick_drama(session: Any) -> int:
    """Daily (catches up after a bulk sim): roll drama for every club, run follow-ups."""
    league = _league(session)
    if league is None:
        return 0
    purge_filler(session)
    iso = _today_iso(session)
    try:
        month = int(str(iso)[5:7])
    except (TypeError, ValueError):
        return 0
    now = _cursor(session)
    last = getattr(session, "_drama_last_idx", None)
    session._drama_last_idx = now
    if last is None or now <= int(last):
        days = 1 if last is None else 0
    else:
        days = min(30, now - int(last))
    fired = 0
    if month in (7, 8):  # summer: rosters are scattered
        days = 0
    user_tid = str(getattr(session, "user_team_id", "") or "")
    teams = list(getattr(league, "teams", None) or [])
    for d in range(days):
        rng = _rng("drama", getattr(session, "session_id", ""), now - d)
        for team in teams:
            p = USER_DAILY_P if _tid(team) == user_tid else CPU_DAILY_P
            if rng.random() < p:
                try:
                    if fire_drama(session, team, rng):
                        fired += 1
                except Exception:
                    _swallowed_log.debug("drama fire failed", exc_info=True)
    _run_followups(session)
    _auto_resolve(session)
    return fired
