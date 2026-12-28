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
#: While an event is being applied, what it really did, in plain words (see _publish).
_TRACE: Optional[List[str]] = None


def _note(text: str) -> None:
    if _TRACE is not None and text and text not in _TRACE:
        _TRACE.append(text)


#: What the player dossier says for a temporary change in overall.
_REASON_TEXT = {
    "hungover": "Out late before a game", "probe": "Betting inquiry", "line rift": "Falling-out on his line",
    "motivated": "Fired up by a rival", "conditioning": "Failed the fitness test", "distracted": "Distracted off the ice",
    "healing": "Back from personal leave",
}


def _psych(session: Any, team_id: str, pid: str, effects: Dict[str, Any]) -> None:
    if not effects:
        return
    try:
        from app.sim_engine.franchise.storyline_engine import _apply_storyline_effects, _effect_summary

        if _TRACE is not None:
            who = _last(_player_by_id(session, pid)[0]) if pid else ""
            text = _effect_summary(effects, has_player=bool(pid))
            _note(f"{who}: {text}" if who else text)
        _apply_storyline_effects(session, str(team_id), str(pid), dict(effects))
    except Exception:
        _swallowed_log.debug("drama psych failed", exc_info=True)


def _temp_ovr(p: Any, amount: int, games: int, sid: str, reason: str) -> None:
    try:
        from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier

        _note(f"{_last(p)}: overall {int(amount):+d} for {int(games)} games")
        apply_temporary_ovr_modifier(p, source="drama", amount=int(amount), reason=_REASON_TEXT.get(reason, reason),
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
    _note(f"{_last(p)} sits {int(games)} game{'s' if int(games) != 1 else ''}")
    return int(games)


def _chem(team: Any, a: Any, b: Any, delta: float, form: Optional[float] = None) -> None:
    try:
        from app.sim_engine.systems import chemistry as C

        C._bump_pair_familiarity(a, b, float(delta))
        _note(f"{_last(a)} and {_last(b)}: chemistry {'up' if delta > 0 else 'down'}")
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
    global _TRACE
    rng = _rng("droom", _cursor(session), _tid(team))
    _note("Some teammates: " + ", ".join(f"{k.replace('player_', '')} {v:+d}" for k, v in effects.items()))
    held, _TRACE = _TRACE, None
    try:
        _room_apply(session, team, effects, exclude, share, rng)
    finally:
        _TRACE = held


def _room_apply(session: Any, team: Any, effects: Dict[str, Any], exclude: Tuple[str, ...], share: float, rng: random.Random) -> None:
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
        _temp_ovr(p, -2, 2, c["sid"], "hungover")
        _psych(s, _tid(t), _pid(p), {"media_pressure": 3})
    return {
        "type": "drama_curfew", "category": "locker_room", "severity": "medium",
        "headline": f"{_name(p)} spotted at a nightclub hours before game time",
        "summary": f"Fans posted video of {_name(p)} out in {city} at 3 a.m. the night before a game. He looked it on the ice (-2 for the next 2 games).",
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_bench", "label": "Healthy scratch next game", "effect_summary": "Sits 1 game · Morale -4 · Team morale +2",
             "effects": {"player_morale": -4}, "act": lambda s, t, c: (_scratch(p, 1), _psych(s, _tid(t), "", {"team_morale": 2}))},
            {"id": "dr_fine", "label": "Fine him", "effect_summary": "Morale -2 · Media -1", "effects": {"player_morale": -2, "media_pressure": -1}, "act": None},
            {"id": "dr_ignore", "label": "Let it go", "effect_summary": "Morale +1 · He'll do it again",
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
    deed = rng.choice(["spent his day off at the children's hospital", "bought new gear for a local minor-hockey team"])
    return {
        "type": "drama_good_deed", "category": "community", "severity": "low",
        "headline": f"{_name(p)} gives back to the city",
        "summary": f"{_name(p)} {deed}. Fans and teammates noticed.",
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
        "summary": f"{_name(foe)} of the {_team_name(opp)} called {_name(p)} \"overrated\" in an interview. {_last(p)} fired back. Circle the next meeting.",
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


# ----------------------------------------------------------------- contract / line / market (player-led)
def _rebuilding(session: Any) -> bool:
    return bool(getattr(session, "_drama_rebuilding", False))


_CANADIAN_CLUBS = {"TOR", "MTL", "OTT", "WPG", "EDM", "CGY", "VAN"}


def _fair_value_m(p: Any) -> float:
    """Rough market value in $M from overall (85 ~ $9M, 90 ~ $12M)."""
    return max(0.8, (_ovr(p) - 70.0) * 0.6)


def _linemates(session: Any, team: Any, p: Any) -> List[Any]:
    """Who he plays with: his forward line or defence pair (saved lines, else the staff's lines)."""
    lines = getattr(team, "_franchise_saved_lines", None)
    if not isinstance(lines, dict) or not (lines.get("forwards") or lines.get("defense")):
        try:
            from services.franchise_sim import _synthetic_even_strength_lines_for_team

            lines = _synthetic_even_strength_lines_for_team(team, getattr(session, "player_season_stats", None))
        except Exception:
            lines = None
    if not isinstance(lines, dict):
        return []
    me = _pid(p)
    by_id = {_pid(x): x for x in list(getattr(team, "roster", None) or [])}
    for unit in list(lines.get("forwards") or []) + list(lines.get("defense") or []):
        ids = [str(v) for v in ((unit or {}).get("slots") or {}).values() if v]
        if me in ids:
            return [by_id[i] for i in ids if i != me and i in by_id]
    return []


def _ev_holdout(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    from services.gm_powers import _cap_hit, _years

    cap, yrs, age = _cap_hit(p), _years(p), _age(p)
    if not _rebuilding(session) and (_ovr(p) < 80 or yrs < 1 or yrs > 2 or not (21 <= age <= 31)
                                     or cap <= 0 or cap > _fair_value_m(p) * 0.55):
        return None
    worth = _fair_value_m(p)

    def _report(player: Any, sid: str) -> None:
        """He's back in the lineup. A holdout does not dock overall once he's playing."""
        if getattr(player, "_conduct_incident_id", None):
            return
        setattr(player, "_world_conduct_games_remaining", 0)
        _clear_temp(player, sid)

    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        # He is sitting, not dressing. No overall hit while the holdout is only a story.
        _scratch(p, 4)
        _psych(s, _tid(t), _pid(p), {"player_morale": -3, "gm_trust": -2, "media_pressure": 2})

    def talks(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _report(p, c["sid"])
        setattr(p, "_holdout_talks_cursor", _cursor(s))

    def hold(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _scratch(p, 6)
        _psych(s, _tid(t), "", {"team_morale": 1})
        _followup(s, c["sid"], due_days=14, kind="holdout_after", pid=_pid(p), team_id=_tid(t))

    def fine(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _report(p, c["sid"])

    return {
        "type": "drama_holdout", "category": "business", "severity": "medium",
        "headline": f"{_name(p)} skips practice over his contract",
        "summary": (f"{_name(p)} is playing like a ${worth:.1f}M player on a ${cap:.2f}M deal with {yrs} year{'s' if yrs != 1 else ''} left. "
                    f"His camp says he won't dress until there's a new deal on the table. He is scratched, not losing overall while he plays."),
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_talks", "label": "Open extension talks now", "effect_summary": "He reports · Scratch ends · Morale +4 · Trust in you +4",
             "effects": {"player_morale": 4, "gm_trust": 4}, "act": talks},
            {"id": "dr_hold", "label": "Hold firm: he honours his deal", "effect_summary": "Stays scratched · Morale -5 · Room +1 · He may report angry or go public",
             "effects": {"player_morale": -5, "gm_trust": -5}, "act": hold},
            {"id": "dr_fine_holdout", "label": "Fine him for missed practices", "effect_summary": "He reports and plays · Morale -3 · No overall change",
             "effects": {"player_morale": -3, "gm_trust": -2}, "act": fine},
        ],
        "default": "dr_fine_holdout", "cpu_weights": {"dr_talks": 5, "dr_hold": 3, "dr_fine_holdout": 2},
    }


def _ev_line_rift(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    mates = _linemates(session, team, p)
    if len(mates) < 1:
        return None
    unit = [p] + mates
    names = ", ".join(_last(x) for x in mates)

    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        for i, a in enumerate(unit):
            for b in unit[i + 1:]:
                _chem(t, a, b, -8.0, -0.15)
            _temp_ovr(a, -1, 5, c["sid"], "line rift")
            _psych(s, _tid(t), _pid(a), {"player_morale": -2})

    def clear(s: Any, t: Any, c: Dict[str, Any]) -> None:
        for i, a in enumerate(unit):
            _clear_temp(a, c["sid"])
            for b in unit[i + 1:]:
                _chem(t, a, b, 6.0, 0.1)
        _psych(s, _tid(t), "", {"team_morale": 1})

    def split(s: Any, t: Any, c: Dict[str, Any]) -> None:
        for a in unit:
            _clear_temp(a, c["sid"])
            _psych(s, _tid(t), _pid(a), {"player_morale": -1})

    def leaders(s: Any, t: Any, c: Dict[str, Any]) -> None:
        if _rng("rift", c["sid"]).random() < 0.5:
            clear(s, t, c)
            for i, a in enumerate(unit):
                for b in unit[i + 1:]:
                    _chem(t, a, b, 3.0)
        else:
            _psych(s, _tid(t), "", {"team_morale": -3})
            _room(s, t, {"player_morale": -2}, exclude=tuple(_pid(x) for x in unit), share=0.4)

    return {
        "type": "drama_line_rift", "category": "locker_room", "severity": "medium",
        "headline": f"A rift splits {_name(p)}'s line",
        "summary": (f"{_name(p)} and his linemates ({names}) stopped talking after a blown coverage turned into a shouting match. "
                    f"Their chemistry is cratering and every one of them is a step off (-1 for about 5 games). Leave it and it spreads."),
        "pids": [_pid(x) for x in unit], "impact": impact,
        "options": [
            {"id": "dr_clear_air", "label": "Clear-the-air meeting with the whole line", "effect_summary": "Penalty ends · Chemistry recovers · Team morale +1",
             "effects": {"player_morale": 1}, "act": clear},
            {"id": "dr_split_line", "label": "Break the line up", "effect_summary": "Penalty ends · Each loses some morale · Rebuild the line in Strategy Board",
             "effects": {}, "act": split},
            {"id": "dr_leaders", "label": "Let the leadership group handle it", "effect_summary": "50/50: fixed for good, or it spreads (team morale -3)",
             "effects": {}, "act": leaders},
            {"id": "dr_ignore_rift", "label": "Ignore it", "effect_summary": "It spreads through the room",
             "effects": {}, "act": lambda s, t, c: (_psych(s, _tid(t), "", {"team_morale": -2}),
                                                     _room(s, t, {"player_morale": -1}, exclude=tuple(_pid(x) for x in unit), share=0.5))},
        ],
        "default": "dr_ignore_rift", "cpu_weights": {"dr_clear_air": 4, "dr_split_line": 3, "dr_leaders": 2, "dr_ignore_rift": 1},
    }


def _ev_hometown_hero(session: Any, team: Any, p: Any, rng: random.Random, others: List[Any]) -> Optional[Spec]:
    if not _rebuilding(session):
        if getattr(p, "_hometown_checked", False) or _age(p) > 23:
            return None
        setattr(p, "_hometown_checked", True)
        country = "CAN" if str(getattr(team, "abbreviation", "") or "").upper() in _CANADIAN_CLUBS else "USA"
        if str(getattr(p, "nationality_code", "") or "").upper() != country:
            return None
        if zlib.crc32(f"home|{_pid(p)}|{_tid(team)}".encode()) % 100 >= 30:
            return None
        setattr(p, "_hometown_hero", _tid(team))
    city = str(getattr(team, "city", "") or "town")

    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _psych(s, _tid(t), _pid(p), {"player_morale": 3, "player_confidence": 2})
        _psych(s, _tid(t), "", {"fan_confidence": 3})
        _market_rev(s, t, 1.5, f"Hometown hero: {_last(p)}", tag="Local Hero")

    return {
        "type": "drama_hometown_hero", "category": "community", "severity": "low",
        "headline": f"Hometown kid {_name(p)} is selling tickets",
        "summary": (f"{_name(p)} grew up forty minutes from the rink, and {city} has noticed. His jersey is the top seller in the team store "
                    f"and the walk-up crowd is up (+$1.5M revenue this season)."),
        "pids": [_pid(p)], "impact": impact,
        "options": [
            {"id": "dr_face", "label": "Make him the face of the ad campaign", "effect_summary": "+$2.5M more revenue · Media pressure on him +4",
             "effects": {"media_pressure": 4, "player_confidence": 2},
             "act": lambda s, t, c: _market_rev(s, t, 2.5, f"Ad campaign: {_last(p)}", tag="Local Hero")},
            {"id": "dr_shield", "label": "Shield him from the spotlight", "effect_summary": "Media -2 · Development focus +3",
             "effects": {"media_pressure": -2, "development_confidence": 3}, "act": None},
        ],
        "default": "dr_shield", "cpu_weights": {"dr_face": 6, "dr_shield": 4},
    }


# ----------------------------------------------------------------- why it happens
# Every event needs a cause in the player's or the club's real situation. No cause, no story.
def _mind(session: Any, p: Any) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    ent = (getattr(session, "universe_players", None) or {}).get(_pid(p)) or {}
    return ent.get("state") or {}, ent.get("personality") or {}, ent.get("life") or {}


def _n(d: Dict[str, Any], key: str, default: float) -> float:
    try:
        return float(d.get(key, default))
    except (TypeError, ValueError):
        return default


def _rival_in_room(session: Any, team: Any, p: Any) -> Tuple[Optional[Any], float]:
    """The teammate he gets on with worst, and how tense it is."""
    rels = (((getattr(session, "universe_locker_rooms", None) or {}).get(_tid(team)) or {}).get("relationships")) or {}
    me, worst, tension = _pid(p), "", 0.0
    for rel in rels.values():
        ids = [str(x) for x in (rel or {}).get("player_ids") or []]
        if len(ids) == 2 and me in ids and _n(rel, "tension", 0) > tension:
            worst, tension = next(x for x in ids if x != me), _n(rel, "tension", 0)
    return next((x for x in list(getattr(team, "roster", None) or []) if _pid(x) == worst), None), tension


def _why(session: Any, team: Any, p: Any, kind: str, month: int, skid: int) -> str:
    """The real reason this could happen to him now, or "" when there is none."""
    st, pe, life = _mind(session, p)
    pro, vol, ego = _n(pe, "professionalism", 50), _n(pe, "volatility", 50), _n(pe, "ego", 50)
    role, morale = _n(st, "role_satisfaction", 55), _n(st, "morale", 60)
    if kind == "missed_flight":
        return "He has never been the most careful professional." if pro < 38 else ""
    if kind == "curfew":
        if "curfew" not in (getattr(team, "_house_rules", None) or ["curfew"]):
            return ""                                    # no curfew here to break
        return "Discipline away from the rink has been an issue for him." if pro < 40 and _age(p) <= 28 and _n(pe, "sociability", 50) >= 50 else ""
    if kind == "practice_fight":
        if vol < 58 or _rival_in_room(session, team, p)[1] < 45:
            return ""
        return "The two had not been getting along for a while." + (f" The {skid}-game skid did not help." if skid >= 3 else "")
    if kind == "bench_blowup":
        return "He has been unhappy with his role for weeks." if role < 42 and vol >= 50 else ""
    if kind == "captain_callout":
        return f"The club has dropped {skid} straight." if skid >= 3 else ""
    if kind == "line_rift":
        return f"Tempers are short after {skid} losses in a row." if skid >= 3 and vol >= 45 else ""
    if kind == "agent_rant":
        if role < 42:
            return "The player is unhappy with how much he plays."
        return "The player no longer trusts the front office." if _n(st, "gm_trust", 60) < 36 else ""
    if kind == "star_feud":
        return "Two proud players, one easy headline." if _ovr(p) >= 83 and ego >= 58 else ""
    if kind == "out_of_shape":
        return "He did not put the work in over the summer." if month in (9, 10) and pro < 45 else ""
    if kind == "gambling":
        return "Questions about his habits away from the rink are not new." if pro < 35 else ""
    if kind == "good_deed":
        return "It is not the first time he has done something like this." if max(pro, _n(pe, "leadership", 50)) >= 62 else ""
    if kind == "family_emergency":
        return "His family comes first." if life.get("partner") or int(_n(life, "dependents", 0)) > 0 else ""
    return "ok"  # holdout and hometown hero check their own facts in the builder


CATALOGUE: List[Tuple[Callable[..., Optional[Spec]], float]] = [
    (_ev_missed_flight, 1.0), (_ev_practice_fight, 1.0), (_ev_curfew, 0.9), (_ev_bench_blowup, 1.0),
    (_ev_captain_callout, 1.0), (_ev_gambling, 0.04), (_ev_family_emergency, 0.4), (_ev_good_deed, 0.7),
    (_ev_agent_rant, 0.8), (_ev_star_feud, 0.6), (_ev_out_of_shape, 0.9),
    (_ev_holdout, 0.9), (_ev_line_rift, 0.9), (_ev_hometown_hero, 0.5),
]
#: Never fire any more: tabloid or slapstick events that came from nowhere. Kept only so a
#: decision still open in an older save can be answered.
RETIRED = (_ev_cheating, _ev_social_beef, _ev_hazing, _ev_rehab_party, _ev_partners_feud, _ev_storm, _ev_prank, _ev_business)
_BUILDERS = {fn.__name__: fn for fn in [f for f, _ in CATALOGUE] + list(RETIRED)}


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


def _trouble(session: Any, tid: str) -> float:
    try:
        from services.house_rules import trouble

        return trouble(session, tid)
    except Exception:
        return 1.0


def _run_followups(session: Any) -> None:
    st = _state(session)
    now = _cursor(session)
    keep = []
    for f in st["followups"]:
        if int(f.get("due") or 0) > now:
            keep.append(f)
            continue
        handler = _FOLLOWUP_HANDLERS.get(str(f.get("kind") or ""))
        if handler is not None:
            try:
                handler(session, f)
            except Exception:
                _swallowed_log.debug("drama follow-up failed", exc_info=True)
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
    try:
        month = int(str(_today_iso(session))[5:7])
    except (TypeError, ValueError):
        month = 0
    skid = _losing_run(session, _tid(team))
    # What could really happen here today: every event with someone it fits, and why.
    fits: List[Tuple[Callable[..., Optional[Spec]], float, List[Tuple[Any, str]]]] = []
    for fn, weight in CATALOGUE:
        who = [(x, _why(session, team, x, fn.__name__[4:], month, skid)) for x in roster]
        who = [(x, why) for x, why in who if why]
        if who:
            fits.append((fn, weight, who))
    p, spec = None, None
    for _ in range(6):
        if not fits:
            break
        fn, _w, who = rng.choices(fits, weights=[f[1] for f in fits])[0]
        p, why = rng.choices(who, weights=[_risk(session, x) * float(getattr(x, "_drama_repeat_risk", 1.0) or 1.0) for x, _y in who])[0]
        others = [x for x in roster if x is not p]
        if fn is _ev_practice_fight:
            foe = _rival_in_room(session, team, p)[0]
            others = [foe] if foe is not None and foe in others else []
        spec = fn(session, team, p, rng, others)
        if spec:
            if why != "ok":
                spec["summary"] = f"{spec['summary']} {why}"
            break
    if not spec:
        return None
    return _publish(session, team, spec, spec.get("primary") or p, rng)


def _publish(session: Any, team: Any, spec: Spec, primary: Any, rng: random.Random, *,
             data: Optional[Dict[str, Any]] = None, auto_days: Optional[int] = None) -> Dict[str, Any]:
    """Apply a spec's impact, then hand your club the choice (or resolve it for a CPU club)."""
    seq = int(getattr(session, "_drama_seq", 0) or 0) + 1
    session._drama_seq = seq
    sid = f"drama_{_tid(team)}_{_cursor(session)}_{seq}"
    ctx = {"sid": sid}
    global _TRACE
    _TRACE = done = []
    try:
        spec["impact"](session, team, ctx)
    except Exception:
        _swallowed_log.debug("drama impact failed", exc_info=True)
    finally:
        _TRACE = None
    user_tid = str(getattr(session, "user_team_id", "") or "")
    user = _tid(team) == user_tid
    pr = "HIGH" if spec["severity"] == "high" else ("MEDIUM" if spec["severity"] == "medium" else "LOW")
    ev = {
        "id": sid, "storyline_id": sid, "stable_key": sid, "type": spec["type"], "category": spec["category"],
        "headline": spec["headline"], "summary": spec["summary"], "team_id": _tid(team),
        "team_abbrev": str(getattr(team, "abbreviation", "") or ""), "team_name": _team_name(team),
        "player_id": _pid(primary) if primary is not None else "",
        "player_name": _name(primary) if primary is not None else "",
        "players": [_name(primary)] if primary is not None else [],
        "related_player_ids": spec["pids"], "priority": pr, "severity": spec["severity"],
        "source_label": spec.get("source_label") or "Locker room",
        "effect_summary": " · ".join(done[:6]),
    }
    st = _state(session)
    opts = spec.get("options") or []
    if user and opts:
        ev["action_options"] = [{"id": o["id"], "label": o["label"], "effects": dict(o.get("effects") or {}),
                                 "effect_summary": o.get("effect_summary") or ""} for o in opts]
        ev["requires_action"] = True
        st["events"][sid] = {"builder": spec["type"], "team_id": _tid(team), "pids": spec["pids"],
                             "created": _cursor(session), "default": spec.get("default"), "resolved": False,
                             "data": dict(data or {}), "auto_days": auto_days, "headline": spec["headline"]}
        # Options' extra consequences live here (normalized storyline options only keep effects).
        _ACTS[sid] = {o["id"]: o.get("act") for o in opts}
        _record(session, ev, user=True, notable=True)
        if spec["severity"] == "high" or spec.get("popup"):
            try:
                from services.franchise_sim import _append_showcase_popup

                _append_showcase_popup(session, f"drama:{sid}", {
                    "kind": "storyline", "gm_alert": True, "theme": spec.get("theme") or "warning",
                    "source_label": spec.get("source_label") or "Locker room",
                    "headline": spec.get("popup_headline") or spec["headline"],
                    "summary": spec.get("popup_body") or spec["summary"], "body": spec.get("popup_body") or spec["summary"],
                    "storyline_id": sid, "interrupt_sim": bool(spec.get("interrupt")),
                    "actions": [{"id": "storylines", "label": "Decide", "primary": True}],
                })
            except Exception:
                pass
        return ev
    # CPU club (or no choice): resolve it now.
    if opts:
        _TRACE = done
        w = spec.get("cpu_weights") or {}
        o = rng.choices(opts, weights=[float(w.get(x["id"], 1.0)) for x in opts])[0]
        if primary is not None:
            _psych(session, _tid(team), _pid(primary), dict(o.get("effects") or {}))
        else:
            _psych(session, _tid(team), "", dict(o.get("effects") or {}))
        if o.get("act"):
            try:
                o["act"](session, team, ctx)
            except Exception:
                _swallowed_log.debug("drama cpu act failed", exc_info=True)
        _TRACE = None
        ev["effect_summary"] = " · ".join(done[:6])
        ev["summary"] = f"{spec['summary']} The club's response: {o['label'].lower()}."
    # League stories: only the ones people would talk about (a big name, or a real scandal).
    if primary is not None:
        notable = user or (spec["severity"] == "high" and _ovr(primary) >= 76.0) or _ovr(primary) >= 86.0
    else:
        notable = user or bool(spec.get("league_notable"))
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
    "drama_holdout": "_ev_holdout", "drama_line_rift": "_ev_line_rift", "drama_hometown_hero": "_ev_hometown_hero",
}


def _rebuild_act(session: Any, entry: Dict[str, Any], choice_id: str, sid: str) -> Optional[Callable[..., Any]]:
    """After a save/reload the closures are gone: rebuild the option with the same players."""
    team = (getattr(session, "team_by_id", None) or {}).get(str(entry.get("team_id") or ""))
    tfn = _TEAM_BUILDERS.get(str(entry.get("builder") or ""))
    if team is not None and tfn is not None:
        try:
            spec = tfn(session, team, _rng("rb", sid), dict(entry.get("data") or {}))
        except Exception:
            return None
        for o in (spec or {}).get("options") or []:
            if o["id"] == choice_id:
                return o.get("act")
        return None
    fn = _BUILDERS.get(_TYPE_TO_BUILDER.get(str(entry.get("builder") or ""), ""))
    if team is None or fn is None:
        return None
    players = [x for x in (_player_by_id(session, pid)[0] for pid in list(entry.get("pids") or [])) if x is not None]
    if not players:
        return None
    session._drama_rebuilding = True
    try:
        spec = fn(session, team, players[0], _rng("rb", sid), players[1:])
    except Exception:
        return None
    finally:
        session._drama_rebuilding = False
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
        if now - int(entry.get("created") or 0) < int(entry.get("auto_days") or AUTO_RESOLVE_DAYS) or not entry.get("default"):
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
    try:
        from services.league_governance import tick_cba

        tick_cba(session)
    except Exception:
        _swallowed_log.debug("cba tick failed", exc_info=True)
    try:
        from services.tv_rights import tick as tick_tv  # your local TV renewal has its own table

        tick_tv(session)
    except Exception:
        _swallowed_log.debug("tv tick failed", exc_info=True)
    try:
        from services.fan_mail import tick as tick_mail  # promises made to fans come due

        tick_mail(session)
    except Exception:
        _swallowed_log.debug("fan mail tick failed", exc_info=True)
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
            p = (USER_DAILY_P if _tid(team) == user_tid else CPU_DAILY_P) * _trouble(session, _tid(team))
            if rng.random() < p:
                try:
                    if fire_drama(session, team, rng):
                        fired += 1
                except Exception:
                    _swallowed_log.debug("drama fire failed", exc_info=True)
    try:
        fired += tick_market(session, days)
    except Exception:
        _swallowed_log.debug("market tick failed", exc_info=True)
    _run_followups(session)
    _auto_resolve(session)
    return fired


# ================================================================= ownership & market
# Team-level events (no single player): sponsor disputes, regional TV deals, fan
# protests, relocation bids, and the late-season "season on the line" card. Money
# lands in a per-club, per-season ledger that League Operations adds to revenue
# (and relocation risk), and ownership's budget follows what the club earns.
RIVAL_CITIES = ["Quebec City", "Houston", "Atlanta", "Kansas City", "Portland", "Milwaukee", "Hartford",
                "Saskatoon", "Hamilton", "Cincinnati", "Austin", "San Diego", "Halifax", "Omaha"]
MARKET_USER_P = {"sponsor": 0.006, "protest": 0.12, "relocation": 0.01, "tv": 0.05}
MARKET_CPU_P = {"sponsor": 0.0015, "protest": 0.02, "relocation": 0.0012}


def _season(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 0) or 0)


def _market_book(session: Any, tid: str, season: int) -> Dict[str, Any]:
    m = _state(session).setdefault("market", {})
    return m.setdefault(str(tid), {}).setdefault(str(int(season)), {"rev_m": 0.0, "reloc": 0.0, "items": []})


def _market_rev(session: Any, team: Any, amount_m: float, label: str, *, seasons: int = 1, start: int = 0, tag: str = "") -> None:
    """Book ``amount_m`` ($M per season) for ``seasons`` seasons starting ``start`` seasons from now."""
    for k in range(int(seasons)):
        b = _market_book(session, _tid(team), _season(session) + int(start) + k)
        b["rev_m"] = round(float(b.get("rev_m") or 0.0) + float(amount_m), 2)
        b["items"] = (list(b.get("items") or []) + [{"label": label, "m": round(float(amount_m), 2), "tag": tag}])[-12:]
    own = getattr(team, "ownership", None)
    if own is not None:
        try:
            # Owners spend what the club earns: the payroll budget follows the books.
            bw = float(getattr(own, "budget_willingness", 0.5) or 0.5) + float(amount_m) * 0.004 * int(seasons)
            own.budget_willingness = max(0.05, min(0.95, bw))
        except (TypeError, ValueError, AttributeError):
            pass


def _market_reloc(session: Any, team: Any, delta: float, *, seasons: int = 1) -> None:
    for k in range(int(seasons)):
        b = _market_book(session, _tid(team), _season(session) + k)
        b["reloc"] = round(max(-0.25, min(0.35, float(b.get("reloc") or 0.0) + float(delta))), 3)


def _read_book(session: Any, team_id: str, season: int) -> Dict[str, Any]:
    st = getattr(session, "drama_state", None)
    if not isinstance(st, dict):
        return {}
    return ((st.get("market") or {}).get(str(team_id)) or {}).get(str(int(season))) or {}


def market_event_revenue_m(session: Any, team_id: str, season: int) -> Tuple[float, str]:
    """($M this season from market events, a short tag for the revenue chips)."""
    b = _read_book(session, team_id, season)
    rev = float(b.get("rev_m") or 0.0)
    tags = [str(i.get("tag") or "") for i in list(b.get("items") or []) if i.get("tag")]
    return rev, (tags[-1] if tags else "")


def market_event_relocation(session: Any, team_id: str, season: int) -> float:
    return float(_read_book(session, team_id, season).get("reloc") or 0.0)


def market_event_rows(session: Any, team_id: str) -> List[Dict[str, Any]]:
    """This season's and next season's booked market items (for the Season hub)."""
    out = []
    sy = _season(session)
    for k in (0, 1, 2):
        b = _read_book(session, team_id, sy + k)
        for i in list(b.get("items") or []):
            out.append({"season": sy + k, "label": i.get("label"), "m": i.get("m")})
    return out


def _fan_conf(session: Any, tid: str) -> float:
    prof = (getattr(session, "fan_profiles", None) or {}).get(str(tid)) or {}
    try:
        return float(prof.get("fan_confidence", 55.0))
    except (TypeError, ValueError):
        return 55.0


def _record_of(session: Any, tid: str) -> Any:
    return (getattr(getattr(session, "standings", None), "records", None) or {}).get(str(tid))


def _point_pct(session: Any, tid: str) -> Optional[float]:
    rec = _record_of(session, tid)
    gp = int(getattr(rec, "gp", 0) or 0) if rec is not None else 0
    if gp < 8:
        return None
    return float(getattr(rec, "points", 0) or 0) / (2.0 * gp)


def _losing_run(session: Any, tid: str) -> int:
    rec = _record_of(session, tid)
    run = 0
    for r in reversed(list(getattr(rec, "last_10", None) or [])):
        if str(r).upper() in ("L", "O", "OTL", "SOL"):
            run += 1
        else:
            break
    return run


def _market_tier(team: Any) -> str:
    try:
        from services.league_operations import _team_market_tier

        return str(_team_market_tier(team)[0])
    except Exception:
        return "medium"


def _say(session: Any, team: Any, headline: str, summary: str, *, notable: bool = True, typ: str = "drama_market_news") -> None:
    user = _tid(team) == str(getattr(session, "user_team_id", "") or "")
    _record(session, {"type": typ, "category": "business", "headline": headline, "summary": summary,
                      "team_id": _tid(team), "team_name": _team_name(team), "source_label": "Front office",
                      "priority": "MEDIUM"}, user=user, notable=notable or user)


# ----------------------------------------------------------------- team builders: fn(session, team, rng, data)
def _tm_sponsor(session: Any, team: Any, rng: random.Random, data: Dict[str, Any]) -> Optional[Spec]:
    sponsor = data.get("sponsor") or rng.choice(["Northline Bank", "Maple Ridge Motors", "Glacier Water", "Ironclad Insurance",
                                                  "Bluefin Telecom", "Harbor Brewing Co."])
    why = data.get("why") or "the team's recent headlines"
    data.update({"sponsor": sponsor, "why": why})
    full = 4.0

    def discount(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _market_rev(s, t, -1.5, f"{sponsor}: renegotiated", tag="Sponsor Cut")

    def new_partner(s: Any, t: Any, c: Dict[str, Any]) -> None:
        if _rng("sp", c["sid"]).random() < 0.55:
            _market_rev(s, t, 1.0, "New jersey-patch partner", tag="New Sponsor")
            _say(s, t, f"{_team_name(t)} land a new jersey-patch partner", f"{sponsor} walked, and a rival brand paid more to replace them.", notable=False)
        else:
            _market_rev(s, t, -full, f"{sponsor} walked", tag="Sponsor Loss")
            _say(s, t, f"{sponsor} pulls out of its {_team_name(t)} deal", "No replacement has been found. The patch stays blank this season.", notable=False)

    def bluff(s: Any, t: Any, c: Dict[str, Any]) -> None:
        if _rng("bl", c["sid"]).random() < 0.5:
            _say(s, t, f"{sponsor} backs down", f"The {_team_name(t)} called the bluff and {sponsor} renewed on the old terms.", notable=False)
        else:
            _market_rev(s, t, -full, f"{sponsor} walked", tag="Sponsor Loss")
            _say(s, t, f"{sponsor} walks away from the {_team_name(t)}", f"The bluff failed: ${full:.1f}M in sponsorship is gone this season.", notable=False)

    return {
        "type": "drama_sponsor_dispute", "category": "business", "severity": "medium", "source_label": "Front office",
        "headline": f"{sponsor} threatens to pull its sponsorship",
        "summary": f"Your jersey-patch partner {sponsor} is unhappy about {why} and wants out of a ${full:.1f}M-a-year deal.",
        "pids": [], "impact": lambda s, t, c: None,
        "options": [
            {"id": "dr_sp_discount", "label": "Give them a discount to stay", "effect_summary": "-$1.5M revenue this season (instead of -$4M)", "effects": {}, "act": discount},
            {"id": "dr_sp_new", "label": "Shop for a new partner", "effect_summary": "55%: +$1M · 45%: -$4M", "effects": {}, "act": new_partner},
            {"id": "dr_sp_bluff", "label": "Call their bluff", "effect_summary": "50%: nothing changes · 50%: -$4M", "effects": {}, "act": bluff},
        ],
        "default": "dr_sp_bluff", "cpu_weights": {"dr_sp_discount": 5, "dr_sp_new": 3, "dr_sp_bluff": 2},
    }


def _tm_tv(session: Any, team: Any, rng: random.Random, data: Dict[str, Any]) -> Optional[Spec]:
    net = data.get("network") or rng.choice(["Sportsnet North", "Bally Regional", "Coastline Sports", "Prairie TV", "Metro Sports Network"])
    data["network"] = net

    def covered(s: Any, t: Any) -> bool:  # already signed at the negotiation table
        return int((_state(s).get("tv") or {}).get(_tid(t), 0) or 0) > _season(s)

    def long_deal(s: Any, t: Any, c: Dict[str, Any]) -> None:
        if covered(s, t):
            return
        _market_rev(s, t, 3.0, f"{net}: 3-year deal", seasons=3, tag="TV Deal")
        _tv_mark(s, t, 3)

    def perf(s: Any, t: Any, c: Dict[str, Any]) -> None:
        if covered(s, t):
            return
        _followup(s, c["sid"], due_days=110, kind="tv_perf", team_id=_tid(t), network=net)
        _tv_mark(s, t, 1)

    def stream(s: Any, t: Any, c: Dict[str, Any]) -> None:
        if covered(s, t):
            return
        _market_rev(s, t, 5.0, "Streaming rights", seasons=2, tag="Streaming")
        _psych(s, _tid(t), "", {"fan_confidence": -3})
        _tv_mark(s, t, 2)

    return {
        "type": "drama_tv_deal", "category": "business", "severity": "medium", "source_label": "Front office",
        "headline": "Your regional TV deal is up for renewal",
        "summary": f"{net} wants to keep the games, and a streaming service is bidding too. How you sign shapes the books for years.",
        "pids": [], "impact": lambda s, t, c: None, "popup": True, "theme": "info",
        "options": [
            {"id": "dr_tv_long", "label": f"Sign the safe 3-year deal with {net}", "effect_summary": "+$3M a season for 3 seasons", "effects": {}, "act": long_deal},
            {"id": "dr_tv_perf", "label": "One-year deal tied to ratings", "effect_summary": "Paid on results: +$7M if you're a .575 team, +$3.5M at .500, +$0.5M below", "effects": {}, "act": perf},
            {"id": "dr_tv_stream", "label": "Go with the streaming service", "effect_summary": "+$5M a season for 2 seasons · Fans -3 (harder to watch)", "effects": {}, "act": stream},
        ],
        "default": "dr_tv_long", "cpu_weights": {"dr_tv_long": 6, "dr_tv_perf": 2, "dr_tv_stream": 2},
    }


def _tv_mark(session: Any, team: Any, seasons: int) -> None:
    _state(session).setdefault("tv", {})[_tid(team)] = _season(session) + int(seasons)


def _tm_protest(session: Any, team: Any, rng: random.Random, data: Dict[str, Any]) -> Optional[Spec]:
    run = int(data.get("run") or _losing_run(session, _tid(team)))
    data["run"] = run

    def impact(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _psych(s, _tid(t), "", {"fan_confidence": -3, "team_morale": -1})
        _market_rev(s, t, -1.5, "Fan protest: empty seats", tag="Fan Protest")

    return {
        "type": "drama_fan_protest", "category": "fans", "severity": "high" if run >= 7 else "medium", "source_label": "Fans",
        "headline": f"Fans protest after {run} straight losses",
        "summary": (f"Paper bags, a 'FIRE THE GM' banner in the upper deck, and a march outside the arena before the last home game. "
                    f"Walk-up sales are down (-$1.5M this season)."),
        "pids": [], "impact": impact,
        "options": [
            {"id": "dr_pr_letter", "label": "Open letter and a fan town hall", "effect_summary": "Fans +4", "effects": {"fan_confidence": 4}, "act": None},
            {"id": "dr_pr_discount", "label": "Discount ticket nights", "effect_summary": "Fans +6 · -$1M revenue", "effects": {"fan_confidence": 6},
             "act": lambda s, t, c: _market_rev(s, t, -1.0, "Discount ticket nights", tag="Discounts")},
            {"id": "dr_pr_shake", "label": "Shake up the lineup", "effect_summary": "Fans +3 · Team morale -2", "effects": {"fan_confidence": 3, "team_morale": -2}, "act": None},
            {"id": "dr_pr_ignore", "label": "Ignore it", "effect_summary": "Fans -3 · Relocation talk grows", "effects": {"fan_confidence": -3},
             "act": lambda s, t, c: _market_reloc(s, t, 0.03)},
        ],
        "default": "dr_pr_ignore", "cpu_weights": {"dr_pr_letter": 4, "dr_pr_discount": 3, "dr_pr_shake": 2, "dr_pr_ignore": 1},
        "league_notable": run >= 8,
    }


def _tm_relocation(session: Any, team: Any, rng: random.Random, data: Dict[str, Any]) -> Optional[Spec]:
    taken = {str(getattr(t, "city", "") or "") for t in list(getattr(_league(session), "teams", None) or [])}
    city = data.get("city") or rng.choice([c for c in RIVAL_CITIES if c not in taken] or RIVAL_CITIES)
    data["city"] = city

    def commit(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _market_rev(s, t, -2.0, "Arena commitment", tag="Arena Push")
        _market_reloc(s, t, -0.12, seasons=2)

    def leverage(s: Any, t: Any, c: Dict[str, Any]) -> None:
        if _rng("lev", c["sid"]).random() < 0.5:
            _market_rev(s, t, 4.0, "Public arena funding", start=1, tag="Arena Deal")
            _market_reloc(s, t, -0.05, seasons=2)
            _say(s, t, f"{getattr(t, 'city', '')} funds arena upgrades to keep the {_team_name(t)}",
                 f"The {city} bid did its job: the city stepped up, and the books get +$4M next season.")
        else:
            _psych(s, _tid(t), "", {"fan_confidence": -6})
            _market_reloc(s, t, 0.10, seasons=2)
            _say(s, t, f"Leverage play backfires on the {_team_name(t)}",
                 f"Council refused to pay, and fans now think the club wants to leave for {city}.")

    return {
        "type": "drama_relocation_bid", "category": "ownership", "severity": "high", "source_label": "Ownership",
        "headline": f"{'An' if str(city)[:1].upper() in 'AEIO' else 'A'} {city} group bids to move the {_team_name(team)}",
        "summary": (f"An investment group from {city} has made ownership an offer, with a new arena waiting. "
                    f"Fans are nervous and the story is everywhere."),
        "pids": [], "impact": lambda s, t, c: (_psych(s, _tid(t), "", {"fan_confidence": -2}), _market_reloc(s, t, 0.04)),
        "options": [
            {"id": "dr_rl_commit", "label": "Commit publicly and push for a new arena", "effect_summary": "Fans +5 · -$2M this season · Relocation risk down for 2 seasons",
             "effects": {"fan_confidence": 5}, "act": commit},
            {"id": "dr_rl_leverage", "label": "Use the bid as leverage with the city", "effect_summary": "50%: +$4M next season · 50%: fans -6, risk up",
             "effects": {}, "act": leverage},
            {"id": "dr_rl_silent", "label": "No comment", "effect_summary": "Fans -3 · Relocation risk up",
             "effects": {"fan_confidence": -3}, "act": lambda s, t, c: _market_reloc(s, t, 0.08)},
        ],
        "default": "dr_rl_silent", "cpu_weights": {"dr_rl_commit": 4, "dr_rl_leverage": 4, "dr_rl_silent": 2},
        "league_notable": True,
    }


def _tm_pressure(session: Any, team: Any, rng: random.Random, data: Dict[str, Any]) -> Optional[Spec]:
    roster = _eligible_roster(team)
    top = sorted(roster, key=_ovr, reverse=True)[:6]
    left = int(data.get("left") or 0)
    gap = int(data.get("gap") or 0)
    do_or_die = gap < 0 and left <= 3

    def ride(s: Any, t: Any, c: Dict[str, Any]) -> None:
        for p in top:
            _temp_ovr(p, 2, 2, c["sid"], "big game")
            _psych(s, _tid(t), _pid(p), {"media_pressure": 1})

    def loose(s: Any, t: Any, c: Dict[str, Any]) -> None:
        _psych(s, _tid(t), "", {"team_morale": 3})
        for p in top:
            _psych(s, _tid(t), _pid(p), {"player_confidence": 2})

    def meeting(s: Any, t: Any, c: Dict[str, Any]) -> None:
        if _rng("mtg", c["sid"]).random() < 0.55:
            for p in roster:
                _temp_ovr(p, 1, 2, c["sid"], "rallied")
            _psych(s, _tid(t), "", {"team_morale": 2})
        else:
            _psych(s, _tid(t), "", {"team_morale": -1})

    head = data.get("headline") or "Your season is on the line"
    return {
        "type": "drama_playoff_pressure", "category": "playoff_race", "severity": "high" if do_or_die else "medium",
        "source_label": "Playoff Race", "theme": "warning",
        "headline": head, "summary": str(data.get("body") or ""), "popup": True, "interrupt": do_or_die,
        "popup_headline": head, "popup_body": str(data.get("body") or ""),
        "pids": [_pid(p) for p in top], "impact": lambda s, t, c: None,
        "options": [
            {"id": "dr_pp_ride", "label": "Ride your top guys", "effect_summary": "Top 6 players +2 for 2 games · More media heat on them", "effects": {}, "act": ride},
            {"id": "dr_pp_loose", "label": "Keep it loose", "effect_summary": "Team morale +3 · Top players' confidence +2", "effects": {}, "act": loose},
            {"id": "dr_pp_meeting", "label": "Closed-door team meeting", "effect_summary": "55%: whole roster +1 for 2 games, morale +2 · 45%: morale -1", "effects": {}, "act": meeting},
        ],
        "default": "dr_pp_loose", "cpu_weights": {},
    }


_TEAM_BUILDERS: Dict[str, Callable[..., Optional[Spec]]] = {
    "drama_sponsor_dispute": _tm_sponsor, "drama_tv_deal": _tm_tv, "drama_fan_protest": _tm_protest,
    "drama_relocation_bid": _tm_relocation, "drama_playoff_pressure": _tm_pressure,
}


def fire_team_event(session: Any, team: Any, kind: str, data: Optional[Dict[str, Any]] = None,
                    *, auto_days: Optional[int] = None) -> Optional[Dict[str, Any]]:
    fn = _TEAM_BUILDERS.get(kind)
    if fn is None:
        return None
    data = dict(data or {})
    rng = _rng("tm", getattr(session, "session_id", ""), _cursor(session), _tid(team), kind)
    spec = fn(session, team, rng, data)
    if not spec:
        return None
    return _publish(session, team, spec, None, rng, data=data, auto_days=auto_days)


# ----------------------------------------------------------------- follow-ups
def _fu_holdout(session: Any, f: Dict[str, Any]) -> None:
    p, team = _player_by_id(session, str(f.get("pid") or ""))
    if p is None or team is None:
        return
    user = _tid(team) == str(getattr(session, "user_team_id", "") or "")
    if _rng("hold", f.get("sid")).random() < 0.4:
        if not getattr(p, "_conduct_incident_id", None):
            setattr(p, "_world_conduct_games_remaining", 0)
        _temp_ovr(p, 1, 5, str(f.get("sid")) + "r", "playing angry")
        _say(session, team, f"{_name(p)} ends his holdout", f"{_name(p)} is back at practice and playing with a chip on his shoulder (+1 for about 5 games).",
             notable=user, typ="drama_holdout_end")
    else:
        _psych(session, _tid(team), _pid(p), {"player_morale": -3, "gm_trust": -4, "media_pressure": 3})
        _say(session, team, f"{_name(p)}'s agent goes public", f"\"He's been disrespected.\" {_name(p)}'s camp took the holdout to the media and trade talk is starting.",
             notable=user, typ="drama_holdout_public")


def _fu_tv(session: Any, f: Dict[str, Any]) -> None:
    team = (getattr(session, "team_by_id", None) or {}).get(str(f.get("team_id") or ""))
    if team is None:
        return
    pct = _point_pct(session, _tid(team)) or 0.0
    amt = round((7.0 if pct >= 0.575 else (3.5 if pct >= 0.5 else 0.5)) * float(f.get("scale") or 1.0), 1)
    _market_rev(session, team, amt, f"{f.get('network') or 'TV'}: ratings bonus", tag="TV Deal")
    _say(session, team, f"Ratings deal pays ${amt:.1f}M", f"At a .{int(round(pct * 1000)):03d} points pace, the ratings-based TV deal pays ${amt:.1f}M this season.",
         typ="drama_tv_payout")


_FOLLOWUP_HANDLERS: Dict[str, Callable[[Any, Dict[str, Any]], None]] = {"holdout_after": _fu_holdout, "tv_perf": _fu_tv}


# ----------------------------------------------------------------- daily market roll
def _cooldown_ok(session: Any, tid: str, kind: str, days: int) -> bool:
    cd = _state(session).setdefault("cooldowns", {})
    last = cd.get(f"{tid}:{kind}")
    return last is None or _cursor(session) - int(last) >= int(days)


def _mark_cd(session: Any, tid: str, kind: str) -> None:
    _state(session).setdefault("cooldowns", {})[f"{tid}:{kind}"] = _cursor(session)


def _recent_scandal(session: Any, tid: str) -> Optional[str]:
    for sid, e in list(_state(session)["events"].items())[::-1]:
        if str(e.get("team_id")) == tid and str(e.get("builder")) in ("drama_cheating_scandal", "drama_gambling_probe", "drama_rehab_party", "drama_social_beef"):
            if _cursor(session) - int(e.get("created") or 0) <= 30:
                return str(e.get("headline") or "") or "the team's recent headlines"
    return None


def tick_market(session: Any, days: int) -> int:
    """Ownership and market events, rolled once per elapsed day (in season only)."""
    if days <= 0 or str(getattr(session, "phase", "") or "") not in ("regular", "preseason"):
        return 0
    league = _league(session)
    iso = _today_iso(session)
    try:
        month = int(str(iso)[5:7])
    except (TypeError, ValueError):
        return 0
    uid = str(getattr(session, "user_team_id", "") or "")
    fired = 0
    sy = _season(session)
    for d in range(min(int(days), 7)):
        rng = _rng("market", getattr(session, "session_id", ""), _cursor(session) - d)
        for team in list(getattr(league, "teams", None) or []):
            tid = _tid(team)
            user = tid == uid
            P = MARKET_USER_P if user else MARKET_CPU_P
            pct = _point_pct(session, tid)
            fans = _fan_conf(session, tid)
            # Fan protest: a real losing streak and a sour fan base.
            run = _losing_run(session, tid)
            if run >= 5 and fans < 60 and _cooldown_ok(session, tid, "protest", 30) and rng.random() < P["protest"]:
                _mark_cd(session, tid, "protest")
                if fire_team_event(session, team, "drama_fan_protest", {"run": run}):
                    fired += 1
                continue
            # Sponsor dispute: more likely after a scandal or while losing.
            scandal = _recent_scandal(session, tid)
            sp = P["sponsor"] * (3.0 if scandal else 1.0) * (1.8 if (pct is not None and pct < 0.45) else 1.0)
            if _cooldown_ok(session, tid, "sponsor", 120) and rng.random() < sp:
                _mark_cd(session, tid, "sponsor")
                why = scandal.lower() if scandal else ("the losing" if (pct is not None and pct < 0.45) else "falling attendance")
                if fire_team_event(session, team, "drama_sponsor_dispute", {"why": why}):
                    fired += 1
                continue
            # Relocation bid: small/mid markets with a struggling team or fan base, Nov-Mar.
            if month in (11, 12, 1, 2, 3) and _market_tier(team) in ("small", "medium") and (fans < 45 or (pct is not None and pct < 0.42)):
                if _cooldown_ok(session, tid, "relocation", 300) and rng.random() < P["relocation"]:
                    _mark_cd(session, tid, "relocation")
                    if fire_team_event(session, team, "drama_relocation_bid"):
                        fired += 1
    return fired


def unresolved_user_events(session: Any) -> List[Dict[str, Any]]:
    """Open drama/market choices for your club (for the Season hub)."""
    st = getattr(session, "drama_state", None)
    if not isinstance(st, dict):
        return []
    now = _cursor(session)
    out = []
    for sid, e in (st.get("events") or {}).items():
        if e.get("resolved"):
            continue
        out.append({"storyline_id": sid, "headline": e.get("headline") or "", "type": e.get("builder"),
                    "days_left": max(0, int(e.get("auto_days") or AUTO_RESOLVE_DAYS) - (now - int(e.get("created") or 0)))})
    return out
