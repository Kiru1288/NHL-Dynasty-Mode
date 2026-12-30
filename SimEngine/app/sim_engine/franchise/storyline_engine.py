"""
Data-driven franchise storyline engine.

Reads real franchise session data (stats ledger, standings, injuries, draft ranks)
and generates NHL-style storylines with evidence and small sim effects.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import math
import os
import random
import re
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

from app.sim_engine.franchise.storyline_copy import (
    classify_story_lane,
    lane_flags,
    pick_line,
    select_daily_data_stories,
    story_ctx,
    valid_goalie_heater_sv,
    valid_goalie_meltdown_sv,
)
import logging as _logging_swallow
import threading


def _int_attr(obj, name, default=-1):
    """int attribute that keeps a stored 0 (``int(getattr(o, n, -1) or -1)`` turned 0 into -1,
    so caches keyed on revision/cursor 0 never hit)."""
    v = getattr(obj, name, None)
    if v is None:
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default

_swallowed_log = _logging_swallow.getLogger(__name__)

_log = logging.getLogger("uvicorn.error")
_DEV = os.environ.get("NODE_ENV", "") == "development" or os.environ.get("NHL_FRANCHISE_DEBUG", "0") == "1"

COOLDOWN_MINOR_DAYS = 7
COOLDOWN_MAJOR_DAYS = 14
COOLDOWN_CRISIS_DAYS = 10

SKATER_GP_MINOR = 6
SKATER_GP_MAJOR = 10
GOALIE_GP_MINOR = 3
GOALIE_GP_MAJOR = 6
TEAM_GP_MIN = 8


def _stable_hash(value):
    """Process-stable replacement for built-in hash() (salted per process via PYTHONHASHSEED)."""
    import hashlib as _hl

    return int.from_bytes(_hl.sha256(str(value).encode("utf-8")).digest()[:8], "big", signed=True)


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def _stat_int(row: Dict[str, Any], *keys: str, default: int = 0) -> int:
    for k in keys:
        if k in row and row[k] is not None and row[k] != "":
            try:
                return int(row[k])
            except (TypeError, ValueError):
                pass
    return default


def _pos_bucket(pos: str) -> str:
    p = str(pos or "F").upper()
    if p in ("G", "GK", "GOALIE"):
        return "G"
    if p in ("D", "LD", "RD", "DEF", "DEFENSE"):
        return "D"
    return "F"


def _expected_points_per_game(ovr: float, pos: str, age: int, is_rookie: bool) -> float:
    """Expected scoring pace from overall + role bucket (not fake stats)."""
    bucket = _pos_bucket(pos)
    if bucket == "G":
        return 0.0
    base = max(0.08, (ovr - 62.0) / 38.0)
    if bucket == "D":
        base *= 0.52
    elif bucket == "F":
        base *= 0.88
    if is_rookie:
        base *= 0.72
    if age >= 33:
        base *= 0.92
    return round(max(0.12, min(1.35, base * 0.95)), 3)


def _expected_save_pct(ovr: float) -> float:
    return round(0.870 + (ovr - 70.0) * 0.0018, 3)


# Evidence gates. A pace or save-% cutoff alone fired on noise (a star with 2 points in
# 6 games, a goalie after 3 starts). These scale the bar with the sample: the same
# shortfall must be larger to count early and can be smaller once there are many games.
POINTS_Z_MINOR = -1.5
POINTS_Z_MAJOR = -2.0
POINTS_Z_BREAKOUT = 1.5
SAVE_Z_MELTDOWN = -1.5
SAVE_Z_HEATER = 1.5
GOALIE_MIN_SA_MELTDOWN = 150
GOALIE_MIN_SA_HEATER = 90


def _points_z(points: float, expected_points: float) -> float:
    """Points vs expectation in Poisson standard deviations (sqrt of the expected count)."""
    exp = max(1.0, float(expected_points))
    return (float(points) - float(expected_points)) / math.sqrt(exp)


def _save_pct_z(save_pct: float, expected: float, shots_against: int) -> float:
    """Save % vs expectation in binomial standard errors for this many shots."""
    sa = int(shots_against or 0)
    if sa <= 0:
        return 0.0
    p = min(0.99, max(0.5, float(expected)))
    return (float(save_pct) - p) / math.sqrt(p * (1.0 - p) / sa)


_EVIDENCE_LABELS = (
    ("games_played", "Games played", "{v}"),
    ("points", "Points", "{v}"),
    ("goals", "Goals", "{v}"),
    ("points_per_game", "Points per game", "{v:.2f}"),
    ("expected_points", "Expected points", "{v:.1f}"),
    ("save_pct", "Save %", "{v:.3f}"),
    ("expected_save_pct", "Expected save %", "{v:.3f}"),
    ("gaa", "GAA", "{v:.2f}"),
    ("team_record", "Team record", "{v}"),
    ("streak", "Streak", "{v} straight"),
    ("league_rank", "League rank", "{v}"),
    ("cap_hit", "Cap hit", "${v:.2f}M"),
    ("years_remaining", "Years remaining", "{v}"),
    ("previous_rank", "Previous rank", "{v}"),
    ("current_rank", "Current rank", "{v}"),
    ("games_out", "Games out", "{v}"),
)


def _evidence_reason_lines(evidence: Any) -> List[Dict[str, Any]]:
    """Real numbers from the evidence dict as trigger-reason rows (skips anything absent)."""
    if not isinstance(evidence, dict) or not evidence:
        return []
    out: List[Dict[str, Any]] = []
    for key, label, fmt in _EVIDENCE_LABELS:
        v = evidence.get(key)
        if v is None or v == "":
            continue
        try:
            shown = fmt.format(v=float(v) if any(t in fmt for t in (":.1f", ":.2f", ":.3f")) else v)
        except (TypeError, ValueError):
            continue
        out.append({"code": f"ev_{key}", "label": label, "value": shown})
    return out


def _storyline_id(stable_key: str) -> str:
    digest = hashlib.sha1(stable_key.encode("utf-8", "ignore")).hexdigest()[:14]
    return f"sl_{digest}"


def _headline_pick(rng: random.Random, pool: List[str]) -> str:
    return str(rng.choice(pool)) if pool else "Story developing"


def real_story_effects(effects: Any, *, has_player: bool = True) -> Dict[str, float]:
    """Only the effects the sim really applies (see _apply_storyline_effects).

    Stories used to list numbers nothing read ("Lineup pressure +3", "Draft stock +6").
    Those are dropped here, before a story is applied, saved or shown."""
    out: Dict[str, float] = {}
    for key, val in dict(effects or {}).items():
        try:
            fv = float(val)
        except (TypeError, ValueError):
            continue
        key = str(key)
        if key == "room_tension":  # tension around one player = he fits in less
            key, fv = "belonging", -0.6 * fv
        if abs(fv) < 0.01 or key not in _EFFECT_LABELS or (key in _PLAYER_EFFECTS and not has_player):
            continue
        out[key] = round(out.get(key, 0.0) + fv, 2)
    return out


def _effect_summary(effects: Dict[str, Any], *, has_player: bool = True) -> str:
    parts: List[str] = []
    label = _EFFECT_LABELS
    for k, v in sorted(real_story_effects(effects, has_player=has_player).items()):
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if abs(fv) < 0.01:
            continue
        sign = "+" if fv > 0 else ""
        parts.append(f"{label.get(k, k.replace('_', ' ').title())} {sign}{fv:.0f}")
    return " · ".join(parts)


#: Effects that land on one player; a story without a player cannot have them.
_PLAYER_EFFECTS = frozenset({
    "player_confidence", "player_morale", "goalie_confidence", "development_confidence",
    "coach_trust", "gm_trust", "belonging", "trade_market_heat",
})


_EFFECT_LABELS: Dict[str, str] = {
        "player_confidence": "Player confidence",
        "player_morale": "Player morale",
        "team_morale": "Team morale",
        "media_pressure": "Media pressure",
        "fan_confidence": "Fan confidence",
        "trade_market_heat": "Trade talk",
        "development_confidence": "Focus",
        "belonging": "Fits in the room",
        "gm_trust": "Trust in GM",
        "coach_trust": "Trust in coach",
        "goalie_confidence": "Goalie confidence",
        "owner_patience": "Owner patience",
        "coach_security": "Coach job security",
}


#: Field → (label, higher_is_good) for the post-meeting impact card.
_MEETING_IMPACT_FIELDS: Dict[str, Tuple[str, bool]] = {
    "state.morale": ("Morale", True),
    "state.gm_trust": ("Trust in you", True),
    "state.confidence": ("Confidence", True),
    "state.focus": ("Focus", True),
    "state.belonging": ("Belonging", True),
    "state.coach_trust": ("Trust in coach", True),
    "state.energy": ("Energy", True),
    "state.ambition": ("Drive", True),
    "state.personal_stress": ("Stress", False),
    "state.media_stress": ("Media stress", False),
    "grievance": ("Grievance", False),
    "negotiation goodwill": ("Contract goodwill", True),
    "negotiation_goodwill": ("Contract goodwill", True),
    "respect": ("Respect", True),
    "loyalty": ("Loyalty", True),
    "honesty": ("Honesty", True),
    "communication": ("Communication", True),
}

_REACTION_LINES = {
    "positive": (
        "That's what I needed to hear. I won't let you down.",
        "Appreciate you being straight with me. Let's go to work.",
        "Good. Honestly, that means a lot.",
    ),
    "mixed": (
        "Okay. I hear you. Let's see where it goes.",
        "Not exactly what I wanted, but I get it.",
        "Fair enough. I'll hold you to that.",
    ),
    "negative": (
        "That's it? …Fine. I'll remember this.",
        "I thought this place valued me. Guess not.",
        "Don't expect me to be happy about that.",
    ),
}


def _meeting_impact_from_scene(impact: Any, scene: Any) -> None:
    """The result card quotes what was actually said in the room, not a generic line."""
    if not isinstance(impact, dict) or not isinstance(scene, dict) or not scene:
        return
    if scene.get("said"):
        impact["said"] = str(scene["said"])
    if scene.get("quote") and not impact.get("promise_quote_locked"):
        impact["quote"] = str(scene["quote"])
    # One source of truth: the card's tone and headline are how he actually took it in the
    # room, not a separate score that could say "landed well" after he left angry.
    reaction = str(scene.get("reaction") or "")
    tone = _SCENE_TONE.get(reaction)
    if tone:
        impact["tone"] = tone
        impact["reaction"] = reaction
        impact["reaction_label"] = str(scene.get("reaction_label") or "")
        if scene.get("verdict"):
            impact["verdict"] = str(scene["verdict"])
    impact["explain"] = _meeting_plain_summary(impact, reaction)


_SCENE_TONE = {
    "opens_up": "positive", "receptive": "positive", "guarded": "mixed",
    "bristles": "negative", "boils_over": "negative", "walked_out": "negative",
}

_SCENE_WHY = {
    "opens_up": "He bought what you told him, so the good effects landed in full and the cost was softened.",
    "receptive": "He's on board for now. Most of what you offered landed.",
    "guarded": "He only half believed it. The upside was trimmed and the cost landed as is.",
    "bristles": "He took it badly. The good parts mostly didn't stick and the cost hit harder.",
    "boils_over": "He left angry. Almost nothing good stuck and the damage was amplified.",
    "walked_out": "He walked out before you finished, so nothing you offered counted and he holds it against you.",
}


def _meeting_plain_summary(impact: Dict[str, Any], reaction: str = "") -> Dict[str, Any]:
    """Plain-language read of the card: what went up, what went down, and why it matches the room."""
    ups, downs = [], []
    for row in list(impact.get("impacts") or []):
        try:
            d = float(row.get("delta") or 0.0)
        except (TypeError, ValueError):
            continue
        label = str(row.get("label") or "")
        unit = f" {row['unit']}" if row.get("unit") else ""
        mag = f"{abs(d):.2f}".rstrip("0").rstrip(".") if abs(d) < 1 else f"{abs(d):.1f}".rstrip("0").rstrip(".")
        txt = f"{label} {'up' if d > 0 else 'down'} {mag}{unit}"
        (ups if row.get("good") else downs).append(txt)
    if ups and downs:
        headline = f"Better: {', '.join(ups[:3])}. Worse: {', '.join(downs[:3])}."
    elif ups:
        headline = f"Better: {', '.join(ups[:4])}."
    elif downs:
        headline = f"Worse: {', '.join(downs[:4])}."
    else:
        headline = "Nothing measurable moved. He heard you, but it's talk until something changes."
    return {
        "headline": headline,
        "why": _SCENE_WHY.get(reaction, ""),
        "good": len(ups),
        "bad": len(downs),
    }


def build_meeting_impact(
    receipts: Optional[Dict[str, Any]],
    *,
    player_name: str,
    choice_label: str = "",
    promise_made: bool = False,
) -> Dict[str, Any]:
    """Post-meeting card: how he took it (tone + quote) and exactly what moved."""
    import zlib

    raw = dict(receipts or {})
    agg: Dict[str, Dict[str, Any]] = {}
    for r in list(raw.get("profiles") or []):
        key = str(r.get("field") or "").strip()
        norm = key.lower()
        spec = _MEETING_IMPACT_FIELDS.get(key) or _MEETING_IMPACT_FIELDS.get(norm)
        if spec is None:
            continue
        try:
            d = float(r.get("delta") or 0.0)
        except (TypeError, ValueError):
            continue
        label, up_good = spec
        row = agg.setdefault(label, {"label": label, "delta": 0.0, "before": r.get("before"), "after": r.get("after"), "up_good": up_good})
        row["delta"] += d
        row["after"] = r.get("after")
    impacts: List[Dict[str, Any]] = []
    score = 0.0
    for row in agg.values():
        d = round(float(row["delta"]), 1)
        if abs(d) < 0.1:
            continue
        good = (d > 0) == bool(row["up_good"])
        score += abs(d) if good else -abs(d)
        impacts.append({
            "label": row["label"],
            "delta": d,
            "before": round(float(row["before"]), 1) if row.get("before") is not None else None,
            "after": round(float(row["after"]), 1) if row.get("after") is not None else None,
            "good": good,
        })
    for r in list(raw.get("readiness") or []):
        try:
            d = float(r.get("ovr_delta") or 0.0)
        except (TypeError, ValueError):
            continue
        if abs(d) < 0.05:
            continue
        days = r.get("days")
        impacts.append({
            "label": f"Game readiness{f' ({int(days)} days)' if days else ''}",
            "delta": round(d, 2),
            "unit": "OVR",
            "good": d > 0,
        })
        score += d * 4.0
    for r in list(raw.get("potential") or []):
        try:
            d = float(r.get("delta") or 0.0)
        except (TypeError, ValueError):
            continue
        if abs(d) >= 0.05:
            impacts.append({"label": "Potential", "delta": round(d, 2), "good": d > 0})
            score += d * 6.0
    impacts.sort(key=lambda i: -abs(float(i["delta"])))
    tone = "positive" if score >= 3.0 else "negative" if score <= -3.0 else "mixed"
    lines = _REACTION_LINES[tone]
    quote = lines[zlib.crc32(f"{player_name}|{choice_label}".encode("utf-8")) % len(lines)]
    verdict = {
        "positive": "The meeting landed well",
        "mixed": "He took it in stride",
        "negative": "The meeting backfired",
    }[tone]
    notes: List[str] = []
    if promise_made or raw.get("promise_id"):
        notes.append("He will hold you to the lineup. Role satisfaction stays put until his minutes actually change.")
        quote = "I'll hold you to the lineup. Talk is cheap until the sheet changes."
    out = {
        "tone": tone,
        "verdict": verdict,
        "player_name": player_name,
        "choice_label": choice_label,
        "quote": quote,
        "impacts": impacts[:8],
        "notes": notes,
        "score": round(score, 1),
    }
    out["explain"] = _meeting_plain_summary(out, {"positive": "receptive", "mixed": "guarded", "negative": "bristles"}[tone])
    return out


def _summarize_meeting_receipts(receipts: Optional[Dict[str, Any]], choice_label: str = "") -> Dict[str, str]:
    """Build human-readable meeting outcome copy from applied receipts."""
    raw = dict(receipts or {})
    parts: List[str] = []

    def _append_delta(label: str, delta: Any) -> None:
        try:
            d = float(delta)
        except (TypeError, ValueError):
            return
        if abs(d) < 0.01:
            return
        sign = "+" if d > 0 else ""
        parts.append(f"{label} {sign}{d:.1f}".rstrip("0").rstrip("."))

    for r in raw.get("profiles") or []:
        field = str(r.get("field") or "profile").replace("state.", "").replace("_", " ").capitalize().replace("Gm ", "GM ")
        _append_delta(field, r.get("delta"))
    for r in raw.get("team") or []:
        field = str(r.get("field") or "room").replace("_", " ").title()
        _append_delta(field, r.get("delta"))
    for r in raw.get("relationships") or []:
        if r.get("summary"):
            parts.append(str(r["summary"]))
        else:
            field = str(r.get("field") or "trust").replace("_", " ").title()
            _append_delta(field, r.get("delta"))
    for r in raw.get("attributes") or []:
        attr = str(r.get("attribute") or "attribute").replace("_", " ").title()
        _append_delta(attr, r.get("delta"))
    for r in raw.get("potential") or []:
        _append_delta("Potential", r.get("delta"))
    for r in raw.get("readiness") or []:
        _append_delta("Readiness OVR", r.get("ovr_delta"))
    for r in raw.get("reporter") or []:
        field = str(r.get("field") or "media").replace("_", " ").title()
        _append_delta(field, r.get("delta"))
    for r in raw.get("media") or []:
        _append_delta(str(r.get("field") or "Media"), r.get("delta"))
    if raw.get("promise_id"):
        parts.append("Promise logged")

    effect_summary = " · ".join(parts[:8]) if parts else "The conversation shifted the room, but effects were subtle."
    label = str(choice_label or "").strip()
    message = f"You chose: {label}" if label else "Conversation recorded"
    return {"message": message, "effect_summary": effect_summary}


def _severity_from_impact(ovr_delta: float, cause_type: str = "") -> str:
    """Map mechanical impact to UI severity band."""
    try:
        d = float(ovr_delta or 0)
    except (TypeError, ValueError):
        d = 0.0
    ctype = str(cause_type or "").upper()
    if ctype in ("PLAYER_DEATH", "PLAYER_BANNED", "LEAGUE_SUSPENSION", "PLAYER_ARRESTED"):
        return "crisis"
    if d <= -4 or ctype in ("TEAMMATE_FIGHT", "PLAYER_REPORTER_ALTERCATION", "MAJOR_PUBLIC_ALTERCATION"):
        return "major"
    if d <= -1 or ctype in ("TEAMMATE_CONFLICT", "PLAYER_REPORTER_CONFRONTATION", "LOW_CHARACTER_GAME_IMPACT"):
        return "mid"
    if d >= 1:
        return "mid"
    return "minor"


def _build_impact_payload_from_receipts(
    session: Any,
    player_id: str,
    receipts: Optional[Dict[str, Any]],
    *,
    cause_type: str = "",
) -> Dict[str, Any]:
    """Summarize applied receipts into popup/storyline impact fields tied to real roster OVR."""
    raw = dict(receipts or {})
    summary = _summarize_meeting_receipts(raw)
    impact_lines: List[str] = []
    readiness_total = 0.0
    ovr_before: Optional[int] = None
    ovr_after: Optional[int] = None
    for row in raw.get("readiness") or []:
        try:
            readiness_total += float(row.get("ovr_delta") or 0)
        except (TypeError, ValueError):
            pass
        reason = str(row.get("reason") or "Readiness shift").strip()
        try:
            delta = float(row.get("ovr_delta") or 0)
        except (TypeError, ValueError):
            delta = 0.0
        if abs(delta) >= 0.01:
            sign = "+" if delta > 0 else ""
            impact_lines.append(f"Readiness {sign}{delta:.1f} OVR — {reason}")
        if row.get("overall_before") is not None and row.get("overall_after") is not None:
            if ovr_before is None:
                try:
                    ovr_before = int(row.get("overall_before"))
                except (TypeError, ValueError):
                    ovr_before = None
            try:
                ovr_after = int(row.get("overall_after"))
            except (TypeError, ValueError):
                pass
    for row in raw.get("attributes") or []:
        attr = str(row.get("attribute") or "skill").replace("_", " ").title()
        try:
            delta = float(row.get("delta") or 0)
        except (TypeError, ValueError):
            delta = 0.0
        if abs(delta) >= 0.01:
            dur = row.get("duration_games")
            tail = f" ({dur}g)" if dur else ""
            impact_lines.append(f"{attr} {delta:+.1f}{tail}")
    for row in raw.get("profiles") or []:
        field = str(row.get("field") or "").replace("state.", "").replace("_", " ").title()
        try:
            delta = float(row.get("delta") or 0)
        except (TypeError, ValueError):
            delta = 0.0
        if abs(delta) >= 0.5 and field:
            impact_lines.append(f"{field} {delta:+.0f}")
    for row in raw.get("team") or []:
        field = str(row.get("field") or "").replace("_", " ").title()
        try:
            delta = float(row.get("delta") or 0)
        except (TypeError, ValueError):
            delta = 0.0
        if abs(delta) >= 0.5 and field:
            impact_lines.append(f"Room {field} {delta:+.0f}")

    payload: Dict[str, Any] = {
        "effect_summary": summary.get("effect_summary") or "",
        "impact_lines": impact_lines[:10],
        "readiness_delta": round(readiness_total, 2),
    }
    if ovr_before is not None and ovr_after is not None:
        payload.update(
            {
                "overall_before": ovr_before,
                "overall_after": ovr_after,
                "overall_delta": ovr_after - ovr_before,
                "base_overall": ovr_before,
                "effective_overall": ovr_after,
                "impact_reason": impact_lines[0] if impact_lines else summary.get("effect_summary") or "",
            }
        )
    elif player_id:
        player = _player_from_roster(session, str(player_id))
        if player is not None:
            try:
                from app.sim_engine.franchise.storyline_conduct import (  # noqa: WPS433
                    get_base_ovr_display,
                    get_effective_ovr_display,
                )

                base = int(get_base_ovr_display(player))
                eff = int(get_effective_ovr_display(player))
                if eff != base or readiness_total:
                    payload.update(
                        {
                            "overall_before": base,
                            "overall_after": eff,
                            "overall_delta": eff - base,
                            "base_overall": base,
                            "effective_overall": eff,
                            "impact_reason": impact_lines[0] if impact_lines else summary.get("effect_summary") or "",
                        }
                    )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    ovr_delta = float(payload.get("overall_delta") or readiness_total or 0)
    payload["severity"] = _severity_from_impact(ovr_delta, cause_type)
    payload["mechanical_severity"] = int(
        _u_clip(abs(ovr_delta) * 8 + abs(readiness_total) * 6 + len(impact_lines) * 4, 4, 96)
    )
    return payload


def build_story_impact_report(session: Any) -> Dict[str, Any]:
    """Recent user-team story beats with severity + verified OVR impact for the Storylines desk."""
    utid = str(getattr(session, "user_team_id", "") or "")
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    recent: List[Dict[str, Any]] = []
    for ev in reversed(list(getattr(session, "storyline_events", None) or [])):
        if not isinstance(ev, dict):
            continue
        if utid and str(ev.get("team_id") or "") != utid:
            continue
        day = int(ev.get("calendar_day") or ev.get("date") or 0)
        if day and cur - day > 24:
            continue
        ovr_delta = ev.get("overall_delta")
        if ovr_delta is None and ev.get("readiness_delta") is not None:
            try:
                ovr_delta = int(round(float(ev.get("readiness_delta") or 0)))
            except (TypeError, ValueError):
                ovr_delta = None
        recent.append(
            {
                "storyline_id": str(ev.get("storyline_id") or ev.get("id") or ""),
                "headline": str(ev.get("headline") or ev.get("title") or ""),
                "summary": str(ev.get("summary") or ev.get("short_summary") or "")[:200],
                "severity": str(ev.get("severity") or "minor"),
                "event_tier": str(ev.get("event_tier") or "minor"),
                "cause_type": str(ev.get("cause_type") or ""),
                "player_id": str(ev.get("player_id") or ""),
                "player_name": str(ev.get("player_name") or ""),
                "calendar_iso": str(ev.get("calendar_iso") or ev.get("date") or ""),
                "calendar_day": day,
                "overall_before": ev.get("overall_before"),
                "overall_after": ev.get("overall_after"),
                "overall_delta": ovr_delta,
                "effect_summary": str(ev.get("effect_summary") or ""),
                "impact_reason": str(ev.get("impact_reason") or ""),
                "heat": int(ev.get("heat") or 0),
            }
        )
        if len(recent) >= 18:
            break

    active_modifiers: List[Dict[str, Any]] = []
    try:
        from app.sim_engine.franchise.storyline_conduct import (  # noqa: WPS433
            get_base_ovr_display,
            get_effective_ovr_display,
            serialize_ovr_modifiers_for_ui,
        )

        team = (getattr(session, "team_by_id", None) or {}).get(utid)
        for pl in list(getattr(team, "roster", None) or [])[:40]:
            mods = serialize_ovr_modifiers_for_ui(pl)
            if not mods:
                continue
            pid = str(getattr(pl, "id", "") or "")
            base = int(get_base_ovr_display(pl))
            eff = int(get_effective_ovr_display(pl))
            active_modifiers.append(
                {
                    "player_id": pid,
                    "player_name": str(getattr(pl, "name", "") or ""),
                    "base_ovr": base,
                    "effective_ovr": eff,
                    "overall_delta": eff - base,
                    "modifiers": mods,
                }
            )
        active_modifiers.sort(key=lambda row: abs(int(row.get("overall_delta") or 0)), reverse=True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    return {
        "recent_user_stories": recent,
        "active_player_modifiers": active_modifiers[:16],
        "has_active_impact": bool(active_modifiers) or any((r.get("overall_delta") or 0) != 0 for r in recent),
    }


def _u_enqueue_story_impact_popup(
    session: Any,
    storyline: Dict[str, Any],
    impact: Dict[str, Any],
    *,
    interaction: Optional[Dict[str, Any]] = None,
) -> None:
    """Surface user-team story outcomes with verified rating impact in the popup queue."""
    utid = str(getattr(session, "user_team_id", "") or "")
    tid = str(storyline.get("team_id") or "")
    if not utid or tid != utid:
        return
    _ensure_session_event_lists(session)
    sid = str(storyline.get("storyline_id") or storyline.get("id") or "")
    popup_id = f"story_impact:{sid}"
    if any(str(row.get("id") or "") == popup_id for row in (session.pending_ui_popups or [])):
        return
    day = int(storyline.get("calendar_day") or getattr(session, "calendar_cursor", 0) or 0)
    iso = str(storyline.get("calendar_iso") or "")
    stakes = str((interaction or {}).get("stakes") or "")
    presentation = 4 if stakes == "critical" else 3
    popup = {
        "id": popup_id,
        "kind": "storyline",
        "storyline_id": sid,
        "title": str(storyline.get("source_label") or "Team Report"),
        "headline": str(storyline.get("headline") or storyline.get("title") or "Storyline update"),
        "summary": str(storyline.get("summary") or ""),
        "description": str(storyline.get("summary") or ""),
        "cause_type": storyline.get("cause_type"),
        "team_id": tid,
        "player_id": str(storyline.get("player_id") or ""),
        "player_name": str(storyline.get("player_name") or ""),
        "player_position": storyline.get("player_position"),
        "player_overall": storyline.get("player_overall") or storyline.get("effective_overall"),
        "player_potential": storyline.get("player_potential") or storyline.get("potential"),
        "team_name": storyline.get("team_name"),
        # The numbers behind the story (previously dropped, so a slump popup could not show them).
        "evidence": dict(storyline.get("evidence") or {}),
        "trigger_reason": str(storyline.get("trigger_reason") or ""),
        "trigger_reasons": list(storyline.get("trigger_reasons") or []),
        "cause": str(storyline.get("cause") or ""),
        "calendar_day": day,
        "calendar_iso": iso,
        "severity": impact.get("severity") or storyline.get("severity") or "minor",
        "presentation_level": presentation,
        "theme": "warning" if float(impact.get("overall_delta") or 0) < 0 else "info",
        "is_user_team": True,
        "impact_lines": list(impact.get("impact_lines") or []),
        **{k: impact[k] for k in ("overall_before", "overall_after", "overall_delta", "base_overall", "effective_overall", "effect_summary", "impact_reason") if impact.get(k) is not None},
    }
    session.pending_ui_popups.append(popup)
    session.pending_ui_popups = session.pending_ui_popups[-30:]


def _cooldown_state(session: Any) -> Dict[str, Dict[str, Any]]:
    st = getattr(session, "_storyline_engine_cooldowns", None)
    if not isinstance(st, dict):
        st = {}
        setattr(session, "_storyline_engine_cooldowns", st)
    return st


def _can_fire(session: Any, stable_key: str, cur_day: int, severity: str) -> Tuple[bool, int]:
    """Return (allowed, repeat_count). Escalation bypasses duplicate block if severity worsened."""
    cd = _cooldown_state(session)
    prev = cd.get(stable_key)
    if not prev:
        return True, 0
    last = int(prev.get("last_day", -999))
    rep = int(prev.get("repeat_count", 0))
    prev_sev = str(prev.get("severity") or "minor")
    window = COOLDOWN_MINOR_DAYS if severity == "minor" else COOLDOWN_MAJOR_DAYS
    if severity == "crisis":
        window = COOLDOWN_CRISIS_DAYS
    # The day count starts again every season: a "last day" ahead of today is from last season.
    if 0 <= cur_day - last < window and prev_sev == severity:
        return False, rep
    return True, rep


def _mark_fired(session: Any, stable_key: str, cur_day: int, severity: str, repeat_count: int) -> None:
    cd = _cooldown_state(session)
    cd[stable_key] = {
        "last_day": int(cur_day),
        "severity": str(severity),
        "repeat_count": int(repeat_count) + 1,
    }


def _player_from_roster(session: Any, player_id: str) -> Optional[Any]:
    pid = str(player_id or "")
    if not pid:
        return None
    idx = _player_index_by_id(session)
    return idx.get(pid)


def _trim_legacy_social_posts(posts: List[Any], keep: int) -> List[Any]:
    """Cap the legacy story posts without touching the live feed's rows (v >= 2), which
    share ``session.social_posts`` and are pruned by social_feed_engine on their own."""
    legacy_idx = [i for i, p in enumerate(posts) if not (isinstance(p, dict) and int(p.get("v") or 0) >= 2)]
    if len(legacy_idx) <= keep:
        return list(posts)
    drop = set(legacy_idx[: len(legacy_idx) - keep])
    return [p for i, p in enumerate(posts) if i not in drop]


def _player_index_by_id(session: Any) -> Dict[str, Any]:
    """One roster walk per stats revision — O(1) player lookup for storyline passes."""
    rev = int(getattr(session, "_stats_revision", 0) or 0)
    cached_rev = _int_attr(session, "_player_index_rev")
    cached = getattr(session, "_player_index_by_id", None)
    if isinstance(cached, dict) and cached_rev == rev:
        return cached
    out: Dict[str, Any] = {}
    for tm in (getattr(session, "team_by_id", None) or {}).values():
        for bucket in ("roster", "ahl_roster", "injured_reserve", "scratches", "echl_roster"):
            for p in getattr(tm, bucket, None) or []:
                pid = str(getattr(p, "id", "") or "")
                if pid:
                    out[pid] = p
    session._player_index_by_id = out
    session._player_index_rev = rev
    return out


def _build_standings_rank_map(session: Any) -> Dict[str, int]:
    """Sort league standings once; reuse ranks across all storyline triggers."""
    cached_rev = _int_attr(session, "_standings_rank_rev")
    rev = int(getattr(session, "_stats_revision", 0) or 0)
    cached = getattr(session, "_standings_rank_by_team", None)
    if isinstance(cached, dict) and cached_rev == rev:
        return cached
    st = getattr(session, "standings", None)
    if st is None:
        return {}
    recs = getattr(st, "records", None) or {}
    rows: List[Tuple[int, str]] = []
    if isinstance(recs, dict):
        iter_rows = recs.items()
    elif isinstance(recs, list):
        iter_rows = ((getattr(rr, "team_id", None) or getattr(rr, "id", i), rr) for i, rr in enumerate(recs))
    else:
        return {}
    for tid, rr in iter_rows:
        pts = int(getattr(rr, "points", 0) or 0)
        rows.append((pts, str(tid)))
    rows.sort(key=lambda x: (-x[0], x[1]))
    out = {tid: i + 1 for i, (_, tid) in enumerate(rows)}
    session._standings_rank_by_team = out
    session._standings_rank_rev = rev
    return out


def _league_points_rank(session: Any, team_id: str) -> int:
    ranks = _build_standings_rank_map(session)
    if not ranks:
        return 16
    return int(ranks.get(str(team_id), len(ranks) or 16))


def _player_ovr99(player: Any) -> float:
    fn = getattr(player, "ovr", None)
    try:
        v = float(fn() if callable(fn) else fn or 0)
    except Exception:
        return 0.0
    return v * 99.0 if v <= 1.5 else v


def _player_age(player: Any) -> int:
    ident = getattr(player, "identity", None)
    try:
        return int(getattr(ident, "age", 26) or 26) if ident is not None else 26
    except Exception:
        return 26


def _cap_hit_m(player: Any) -> float:
    """Cap hit in $M from the canonical cap engine (handles dict and object contracts).

    The old version read three attributes off the contract with getattr(), which returned 0 for
    every rostered player, so cap-driven stories (contract pressure) could never fire.
    """
    try:
        from app.sim_engine.economy.cap_engine import player_cap_hit_millions  # noqa: WPS433

        return float(player_cap_hit_millions(player) or 0.0)
    except Exception:
        return 0.0


def _contract_years_left(player: Any) -> Optional[int]:
    """Years remaining on the contract, or None when it cannot be read (never a made-up 99)."""
    if player is None:
        return None
    contract = getattr(player, "contract", None)

    def _read(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    for key in ("years_remaining", "years_left", "term_years", "years"):
        for src in (contract, player):
            raw = _read(src, key)
            if raw is None or raw == "":
                continue
            try:
                return max(0, int(float(raw)))
            except (TypeError, ValueError):
                continue
    return None


def _apply_storyline_effects(session: Any, team_id: str, player_id: str, effects: Dict[str, Any]) -> None:
    """Apply a story's effects to the player, the club and its fans.

    Every key in _EFFECT_LABELS has a reader: add one here before adding a label."""
    scale = 0.01  # effects use integer-ish deltas; psych is 0..1
    player = _player_from_roster(session, player_id) if player_id else None
    effects = real_story_effects(effects, has_player=bool(player_id))
    if not effects:
        return
    profile = (getattr(session, "universe_players", None) or {}).get(str(player_id)) or {} if player_id else {}
    if player is not None and "player_morale" in effects and profile.get("state"):
        # He has a full profile: move that morale and push it to the player, so it can't be lost.
        _u_reconcile_psych_morale(profile, player)
        _u_apply_profile_delta(profile, "state.morale", float(effects["player_morale"]))
        _u_push_morale_to_player(session, str(player_id), float(profile["state"].get("morale", 55)))
        effects = {k: v for k, v in effects.items() if k != "player_morale"}
    if player is not None:
        psych = getattr(player, "psych", None)
        traits = getattr(player, "traits", None)
        if psych is not None:
            for key, attr, mult in (
                ("player_morale", "morale", 1.0),
                ("player_confidence", "confidence_level", 1.0),
                ("goalie_confidence", "confidence_level", 1.0),
                ("development_confidence", "internal_motivation", 0.8),
                ("media_pressure", "media_stress", 0.9),
            ):
                if key in effects:
                    try:
                        dv = float(effects[key]) * scale * mult
                        cur = float(getattr(psych, attr, 0.5))
                        nxt = _clamp(cur + dv)
                        setattr(psych, attr, nxt)
                        if attr == "confidence_level" and hasattr(psych, "confidence"):
                            psych.confidence = nxt
                        field = {"confidence_level": "confidence", "media_stress": "media_stress"}.get(attr)
                        if field and profile.get("state"):
                            # Same move on the profile now, marked so the daily refresh won't add it again.
                            _u_apply_profile_delta(profile, f"state.{field}", (nxt - cur) * 100.0)
                            seen = (getattr(player, "_u_psych_seen", None) or {}).get(field)
                            if seen is not None:
                                _u_mark_psych_seen(player, field, float(seen) + (nxt - cur) * 100.0)
                    except (TypeError, ValueError):
                        pass
            if hasattr(psych, "clamp_all"):
                psych.clamp_all()
        if traits is not None:
            if "player_confidence" in effects:
                try:
                    traits.confidence = _clamp(float(getattr(traits, "confidence", 0.5)) + float(effects["player_confidence"]) * scale)
                except (TypeError, ValueError):
                    pass
            if hasattr(traits, "clamp_all"):
                traits.clamp_all()

    tm = (getattr(session, "team_by_id", None) or {}).get(str(team_id))
    if tm is not None:
        st = getattr(tm, "state", None)
        if st is not None:
            if "owner_patience" in effects:
                st.organizational_pressure = _clamp(
                    float(getattr(st, "organizational_pressure", 0.5)) - float(effects["owner_patience"]) * scale
                )
            if "team_morale" in effects:
                try:
                    st.team_morale = _clamp(float(getattr(st, "team_morale", 0.5)) + float(effects["team_morale"]) * scale)
                except (TypeError, ValueError):
                    pass
            if "media_pressure" in effects or "fan_confidence" in effects:
                try:
                    bump = float(effects.get("media_pressure", 0)) - float(effects.get("fan_confidence", 0)) * 0.35
                    st.organizational_pressure = _clamp(float(getattr(st, "organizational_pressure", 0.5)) + bump * scale)
                except (TypeError, ValueError):
                    pass
            if hasattr(st, "clamp"):
                st.clamp()
        coach = getattr(tm, "coach", None)
        if "coach_security" in effects and hasattr(coach, "job_security"):
            coach.job_security = _clamp(float(getattr(coach, "job_security", 0.6) or 0.6) + float(effects["coach_security"]) * scale)
        if "team_morale" in effects:
            _story_room_morale(session, tm, float(effects["team_morale"]) * STORY_ROOM_MORALE_SHARE, skip=str(player_id or ""))
        if "fan_confidence" in effects:
            try:
                # Stories ripple fan mood; results set it. At full strength the
                # (mostly positive) story bumps outran the weekly pull back to the
                # standings and pinned every club's fans at 100.
                apply_fan_engagement_delta(
                    session,
                    str(team_id),
                    float(effects.get("fan_confidence") or 0) * STORY_FAN_EFFECT_SCALE / 8.0,
                    source="storyline",
                )
            except (TypeError, ValueError):
                pass
    if player_id:
        entity = (getattr(session, "universe_players", None) or {}).get(str(player_id)) or {}
        if entity.get("state"):
            for key, field in (("gm_trust", "gm_trust"), ("coach_trust", "coach_trust"),
                               ("belonging", "belonging"), ("development_confidence", "focus")):
                if key in effects:
                    _u_apply_profile_delta(entity, f"state.{field}", float(effects[key]))
            if "gm_trust" in effects:
                _sync_gm_trust_scales(session, str(player_id))
        if player is not None and "trade_market_heat" in effects:
            pst = _ensure_player_storyline_state(player)
            pst["trade_rumor_heat"] = int(max(0, min(100, int(pst.get("trade_rumor_heat") or 0) + round(float(effects["trade_market_heat"])))))


#: A "Team morale -3" story moves every other player on the club by this share of it.
STORY_ROOM_MORALE_SHARE = 0.4


def _story_room_morale(session: Any, team: Any, delta: float, *, skip: str = "") -> None:
    """Games read player morale, so a room story has to reach the players in the room."""
    entities = getattr(session, "universe_players", None) or {}
    for p in list(getattr(team, "roster", None) or []):
        pid = str(getattr(p, "id", "") or "")
        entity = entities.get(pid)
        if pid == skip or not isinstance(entity, dict) or not entity.get("state"):
            continue
        _u_reconcile_psych_morale(entity, p)
        _u_apply_profile_delta(entity, "state.morale", float(delta))
        _u_push_morale_to_player(session, pid, float(entity["state"]["morale"]))


REDDIT_ENGAGEMENT_WEIGHT = 2.5
UNIVERSE_MAX_REDDIT_THREADS = 150

REDDIT_FAN_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "diehard_optimist": {"tone": "hopeful", "upvote_bias": 1.15},
    "diehard_doomer": {"tone": "critical", "upvote_bias": 1.0},
    "stats_nerd": {"tone": "analytical", "upvote_bias": 1.3},
    "old_guard": {"tone": "nostalgic", "upvote_bias": 0.9},
    "rival_troll": {"tone": "hostile", "upvote_bias": 0.8, "cross_team": True},
}
REDDIT_FLAIRS = ["Rumor", "Confirmed", "Discussion", "Shitpost", "Analysis", "Highlight"]


#: Share of a story's fan_confidence effect that reaches the fan profile.
STORY_FAN_EFFECT_SCALE = 0.4


def apply_fan_engagement_delta(session: Any, team_id: str, delta: float, source: str = "reddit_thread") -> None:
    """Mutate organizational pressure + fan profile from social sentiment."""
    tid = str(team_id or getattr(session, "user_team_id") or "")
    if not tid:
        return
    tm = (getattr(session, "team_by_id", None) or {}).get(tid)
    st = getattr(tm, "state", None) if tm is not None else None
    if st is not None and hasattr(st, "organizational_pressure"):
        try:
            st.organizational_pressure = _clamp(float(getattr(st, "organizational_pressure", 0.5)) - float(delta) * 0.04)
        except (TypeError, ValueError):
            pass
        if hasattr(st, "clamp"):
            try:
                st.clamp()
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.franchise_sim import _ensure_team_fan_profile  # noqa: WPS433

        profile = _ensure_team_fan_profile(session, tid)
        profile["fan_confidence"] = max(0.0, min(100.0, float(profile.get("fan_confidence", 55)) + float(delta) * 8.0))
        pulse = list(getattr(session, "reddit_engagement_pulse", None) or [])
        pulse.append({"team_id": tid, "delta": round(float(delta), 4), "source": source})
        session.reddit_engagement_pulse = pulse[-40:]
    except Exception:
        pulse = list(getattr(session, "reddit_engagement_pulse", None) or [])
        pulse.append({"team_id": tid, "delta": round(float(delta), 4), "source": source})
        session.reddit_engagement_pulse = pulse[-40:]


def _build_storyline(
    *,
    rng: random.Random,
    session: Any,
    stable_key: str,
    stype: str,
    category: str,
    severity: str,
    priority: str,
    tone: str,
    headline: str,
    description: str,
    short_summary: str,
    cause: str,
    team_id: str,
    team_name: str,
    player_id: str = "",
    player_name: str = "",
    player_position: str = "",
    player_overall: Optional[float] = None,
    evidence: Dict[str, Any],
    effects: Dict[str, Any],
    requires_action: bool = False,
    action_options: Optional[List[Dict[str, Any]]] = None,
    calendar_iso: str = "",
    cur_day: int = 0,
    heat: int = 50,
    repeat_count: int = 0,
    escalated_from: str = "",
    trigger_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    sid = _storyline_id(stable_key)
    fx = {k: float(v) for k, v in effects.items()}
    cause_type_map = {
        "star_underperforming": "PLAYER_LOW_PRODUCTION",
        "cold_streak": "PLAYER_REALDATA_DROP",
        "goalie_meltdown": "GOALIE_BAD_FORM",
        "contract_pressure": "CONTRACT_DISPUTE",
        "losing_skid": "LOSING_STREAK",
        "cold_streak_team": "LOSING_STREAK",
        "win_streak": "WINNING_STREAK",
        "hot_streak_team": "WINNING_STREAK",
        "injury_ripple": "PLAYER_INJURED",
        "goalie_heater": "GOALIE_HEATER",
        "goal_drought": "GOAL_DROUGHT",
        "veteran_fade": "VETERAN_FADE",
        "backup_taking_net": "BACKUP_TAKING_NET",
        "rookie_breakout": "ROOKIE_BREAKOUT",
        "superstar_carrying": "SUPERSTAR_CARRY",
        "surprise_team": "WINNING_STREAK",
        "contender_collapse": "LOSING_STREAK",
        "playoff_race": "WINNING_CONCERN",
        "prospect_rising": "PROSPECT_RISING",
        "prospect_falling": "PROSPECT_FALLING",
        "draft_consensus": "DRAFT_CONSENSUS",
        "draft_historic_season": "DRAFT_SEASON_LINE",
        "draft_quiet_favourite": "DRAFT_QUIET_FAVOURITE",
        "draft_wjc": "DRAFT_WJC",
        "draft_goalie_case": "DRAFT_GOALIE",
        "draft_own_prospect": "DRAFT_OWN_PROSPECT",
        "draft_lottery": "DRAFT_LOTTERY",
        "draft_character": "DRAFT_CHARACTER",
        "draft_hidden_gem": "DRAFT_HIDDEN_GEM",
        "draft_class_shape": "DRAFT_CLASS",
    }
    cause_type = cause_type_map.get(str(stype), "")
    lane = classify_story_lane(
        cause_type=cause_type,
        category=category,
        stype=str(stype),
        severity=severity,
        priority=priority,
        heat=heat,
    )
    flags = lane_flags(lane)
    if trigger_context is None and stype:
        try:
            from app.sim_engine.franchise.storyline_procedural import build_data_story_trigger_context  # noqa: WPS433

            trigger_context = build_data_story_trigger_context(str(stype), {}, dict(evidence or {}), str(cause or ""))
        except Exception:
            trigger_context = None
    row = {
        "id": sid,
        "storyline_id": sid,
        "stable_key": stable_key,
        "type": stype,
        "category": category,
        **flags,
        "knowledge_type": "claim" if lane == "rumor" else ("fact" if lane == "recap" else ""),
        "public_knowledge_level": "rumour" if lane == "rumor" else ("reported" if lane == "recap" else ""),
        "priority": priority,
        "severity": severity,
        "tone": tone,
        "headline": headline,
        "title": headline,
        "description": description,
        "short_summary": short_summary,
        "summary": short_summary,
        "cause": cause,
        "cause_type": cause_type,
        "cause_event_id": stable_key if cause_type else "",
        "effect_summary": _effect_summary(fx, has_player=bool(player_id)),
        "calendar_iso": calendar_iso,
        "date": calendar_iso or cur_day,
        "calendar_day": cur_day,
        "created_at": calendar_iso,
        "expires_on": "",
        "team_id": team_id,
        "team": team_id,
        "team_name": team_name,
        "player_id": player_id,
        "player_name": player_name,
        "player_position": player_position,
        "player_overall": player_overall,
        "players": [player_name] if player_name else [],
        "related_team_ids": [team_id] if team_id else [],
        "related_player_ids": [player_id] if player_id else [],
        "evidence": evidence,
        "effects": fx,
        "requires_action": bool(requires_action),
        "action_options": list(action_options or []),
        "status": "escalating" if repeat_count > 0 else "active",
        "source": "data_storyline_engine",
        "heat": int(heat),
        "credibility": 92 if evidence else 60,
        "repeat_count": int(repeat_count),
        "escalated_from": escalated_from,
    }
    if trigger_context:
        row["trigger_context"] = trigger_context
        row["trigger_reason"] = str(trigger_context.get("reason_text") or "")
        row["trigger_reasons"] = list(trigger_context.get("reason_lines") or [])
    ev_lines = _evidence_reason_lines(evidence)
    if ev_lines:
        # Always show the concrete numbers behind the story, whatever the rule engine produced.
        known = {str(r.get("code")) for r in row.get("trigger_reasons") or [] if isinstance(r, dict)}
        row["trigger_reasons"] = list(row.get("trigger_reasons") or []) + [
            r for r in ev_lines if r["code"] not in known
        ]
    return row


def _team_record(session: Any, team_id: str) -> Tuple[int, int, int, str]:
    st = getattr(session, "standings", None)
    if st is None:
        return 0, 0, 0, "0-0-0"
    rec = getattr(st, "records", None) or {}
    rr = None
    if isinstance(rec, dict):
        rr = rec.get(team_id) or rec.get(str(team_id))
    elif isinstance(rec, list):
        for row in rec:
            tid = str(getattr(row, "team_id", None) or getattr(row, "id", "") or "")
            if tid == str(team_id):
                rr = row
                break
    if rr is None:
        return 0, 0, 0, "0-0-0"
    w = int(getattr(rr, "wins", 0) or 0)
    l = int(getattr(rr, "losses", 0) or 0)
    o = int(getattr(rr, "otl", 0) or 0)
    return w, l, o, f"{w}-{l}-{o}"


def _team_games_played(session: Any, team_id: str) -> int:
    w, l, o, _ = _team_record(session, team_id)
    return w + l + o


def _team_current_streak(session: Any, team_id: str) -> Tuple[str, int]:
    """Verified current streak from completed game results: ("W" | "L" | "", length).

    A loss is any non-win (regulation or overtime). Returns ("", 0) when the club has no
    completed game on record — callers must not print a streak length in that case.
    """
    tid = str(team_id)
    kind = ""
    n = 0
    for box in reversed(list(getattr(session, "game_results", None) or [])):
        if not isinstance(box, dict):
            continue
        hid = str(box.get("home_id") or "")
        aid = str(box.get("away_id") or "")
        if tid not in (hid, aid):
            continue
        try:
            hg = int(box.get("home_goals", box.get("home_score")))
            ag = int(box.get("away_goals", box.get("away_score")))
        except (TypeError, ValueError):
            continue
        won = (hg > ag) if tid == hid else (ag > hg)
        k = "W" if won else "L"
        if not kind:
            kind = k
        elif k != kind:
            break
        n += 1
    return kind, n


def _underperform_actions() -> List[Dict[str, Any]]:
    return [
        {"id": "back_publicly", "label": "Publicly back the player", "effects": {"player_confidence": 3, "media_pressure": -1, "fan_confidence": -1}, "effect_summary": "Confidence +3 · Media -1"},
        {"id": "challenge_media", "label": "Challenge him through the media", "effects": {"player_confidence": -2, "media_pressure": 2}, "effect_summary": "Confidence -2 · Media +2"},
        {"id": "reduce_toi", "label": "Tell him his ice time is on the line", "effects": {"player_morale": -3, "development_confidence": 4, "coach_trust": -2}, "effect_summary": "Morale -3 · Focus +4 · Trust in coach -2"},
        {"id": "explore_trade", "label": "Explore trade market", "effects": {"trade_market_heat": 8, "player_morale": -2}, "effect_summary": "Trade talk +8 · Morale -2"},
    ]


def _rookie_breakout_actions() -> List[Dict[str, Any]]:
    return [
        {"id": "promote_role", "label": "Promote him (promise)", "effects": {"development_confidence": 4}, "effect_summary": "Focus +4 · creates a promise: move him up the lineup within 6 games", "promise": {"type": "role_opportunity", "due_games": 6, "description": "Promotion up the lineup.", "success_readiness": 0.6, "failure_readiness": -2.0}},
        {"id": "steady_plan", "label": "Keep development plan steady", "effects": {"development_confidence": 2, "fan_confidence": -1}, "effect_summary": "Focus +2 · Fan confidence -1"},
        {"id": "shelter_minutes", "label": "Shelter minutes", "effects": {"player_confidence": 2, "media_pressure": -1}, "effect_summary": "Confidence +2 · Media -1"},
    ]


def _goalie_meltdown_actions() -> List[Dict[str, Any]]:
    return [
        {"id": "start_backup", "label": "Start the backup", "effects": {"goalie_confidence": -2, "fan_confidence": 1}, "promise_target": "backup_goalie", "promise": {"type": "goalie_start_opportunity", "due_games": 5, "description": "Give the backup a run of starts.", "success_readiness": 0.4, "failure_readiness": -1.5}, "effect_summary": "Promise: start the backup in 3 of the next 5 games · Starter confidence -2 · Fans +1"},
        {"id": "another_chance", "label": "Give starter another chance", "effects": {"goalie_confidence": 2, "media_pressure": 2}, "effect_summary": "Confidence +2 · Media +2"},
        {"id": "call_up_ahl", "label": "Call up AHL goalie", "effects": {"goalie_confidence": -1}, "promise_target": "ahl_goalie", "promise": {"type": "call_up_opportunity", "due_games": 4, "description": "Call up the AHL goalie.", "success_readiness": 0.5, "failure_readiness": -1.0}, "effect_summary": "Promise: call up your best AHL goalie within 4 games · Depth pressure +1"},
    ]


def _prospect_position(player: Any) -> str:
    ident = getattr(player, "identity", None)
    pos = getattr(ident, "position", None) if ident is not None else None
    if pos is None:
        pos = getattr(player, "position", None)
    raw = str(getattr(pos, "value", pos) or "").strip().upper()
    return raw.split(".")[-1] or "F"


def _draft_prospect_index(session: Any) -> Dict[str, Dict[str, Any]]:
    """player id -> {player, league, club} for every development-league player."""
    out: Dict[str, Dict[str, Any]] = {}
    league = getattr(getattr(session, "sim", None), "league", None)
    for block in getattr(league, "development_leagues", None) or []:
        title = str(block.get("league_name") or block.get("league_code") or "")
        for tm in block.get("teams") or []:
            club = str(tm.get("name") or "")
            for p in tm.get("players") or []:
                pid = str(getattr(p, "id", "") or "")
                if pid:
                    out[pid] = {"player": p, "league": title, "club": club}
    return out


def _sv_wire(save_pct: float) -> str:
    if save_pct <= 0:
        return ""
    text = f"{save_pct:.3f}"
    return text.replace("0.", ".", 1) if save_pct < 1 else "1.000"


def _prospect_rights_team(player: Any) -> str:
    return str(getattr(player, "nhl_rights_team_id", None) or getattr(player, "rights_team_id", None) or "")


def _emit_draft_context_stories(
    session: Any,
    *,
    season: int,
    user_team_id: str,
    ranks: Dict[str, Any],
    rank_by_team: Dict[str, int],
    team_name_by_id: Dict[str, str],
    try_emit: Any,
    cur_day: int = 0,
) -> None:
    """Draft-desk stories built from the live board, the junior line, and the standings.

    Rank movement is handled separately. These are the ones that need a counting
    line, a World Juniors result, or the user's place in the league.
    """
    if not ranks:
        return
    index = _draft_prospect_index(session)
    if not index:
        return
    wjc_book = dict(getattr(session, "wjc_prospect_tournament_results", None) or {})
    try:
        from app.sim_engine.progression.transcendent_gravity import is_transcendent as _is_myth
    except Exception:
        def _is_myth(player: Any) -> bool:
            return bool(getattr(player, "is_transcendent", False) or getattr(player, "transcendent_talent", False))

    cards: List[Dict[str, Any]] = []
    for key, rank_raw in sorted(ranks.items(), key=lambda kv: int(kv[1] or 999))[:80]:
        info = index.get(str(key))
        if info is None:
            continue
        player = info["player"]
        name = _u_name(player)
        if not name or name == "Player":
            continue
        pos = _prospect_position(player)
        age = _player_age(player)
        stats = getattr(player, "_prospect_season_stats", None)
        stats = stats if isinstance(stats, dict) else {}
        try:
            gp = int(stats.get("gp") or 0)
        except (TypeError, ValueError):
            gp = 0
        goals = int(stats.get("goals") or 0)
        assists = int(stats.get("assists") or 0)
        points = int(stats.get("points") or 0) or (goals + assists)
        ppg = float(points) / gp if gp else 0.0
        try:
            save_pct = float(stats.get("save_pct") or 0)
        except (TypeError, ValueError):
            save_pct = 0.0
        if save_pct > 1.5:
            save_pct /= 100.0
        try:
            gaa = float(stats.get("gaa") or 0)
        except (TypeError, ValueError):
            gaa = 0.0
        wjc = wjc_book.get(str(key)) if isinstance(wjc_book.get(str(key)), dict) else {}
        cards.append({
            "key": str(key),
            "rank": int(rank_raw or 0),
            "player": player,
            "name": name,
            "pos": pos,
            "age": age,
            "gp": gp,
            "goals": goals,
            "assists": assists,
            "points": points,
            "ppg": round(ppg, 2),
            "save_pct": save_pct,
            "gaa": gaa,
            "club": str(info.get("club") or ""),
            "league": str(info.get("league") or ""),
            "rights": _prospect_rights_team(player),
            "myth": bool(_is_myth(player)),
            "concern": bool(getattr(player, "character_concerns", False)),
            "gem": bool(getattr(player, "is_gem", False)),
            "wjc": wjc,
        })
    if not cards:
        return

    def where(card: Dict[str, Any]) -> str:
        club = card["club"]
        league = card["league"]
        if club and league and league != club:
            return f"{club} ({league})"
        return club or league or "juniors"

    def counting(card: Dict[str, Any]) -> str:
        if card["pos"] == "G" and card["save_pct"] > 0:
            gaa = f", {card['gaa']:.2f} GAA" if card["gaa"] > 0 else ""
            return f"{_sv_wire(card['save_pct'])} save percentage{gaa} in {card['gp']} games"
        return f"{card['points']} points in {card['gp']} games ({card['ppg']:.2f} per game)"

    def base_evidence(card: Dict[str, Any]) -> Dict[str, Any]:
        ev = {
            "current_rank": card["rank"],
            "age": card["age"],
            "position": card["pos"],
            "league": card["league"],
            "club": card["club"],
            "games_played": card["gp"],
        }
        if card["pos"] == "G":
            if card["save_pct"] > 0:
                ev["save_pct"] = round(card["save_pct"], 3)
            if card["gaa"] > 0:
                ev["gaa"] = round(card["gaa"], 2)
        else:
            ev["goals"] = card["goals"]
            ev["assists"] = card["assists"]
            ev["points"] = card["points"]
            ev["points_per_game"] = card["ppg"]
        return ev

    candidates: List[Dict[str, Any]] = []

    leader = next((c for c in cards if c["rank"] == 1 and c["gp"] >= 12), None)
    if leader is not None:
        tag = " Once-in-a-generation tools, and the season is matching them." if leader["myth"] else ""
        candidates.append({
            "heat": 78 if leader["myth"] else 74,
            "severity": "major",
            "kwargs": dict(
                stable_key=f"draft_consensus|{leader['key']}|{season}",
                stype="draft_consensus",
                category="draft",
                severity="major",
                priority="MEDIUM",
                tone="positive",
                headline=f"{leader['name']} is the consensus No. 1: {counting(leader)}",
                description=f"{leader['name']} ({leader['pos']}, {leader['age']}) is No. 1 for {where(leader)}. {counting(leader).capitalize()}.{tag}",
                short_summary=f"No. 1 · {counting(leader)}",
                cause="Public board rank 1 with a real season line behind it.",
                team_id="",
                team_name=leader["club"] or leader["league"],
                player_id=leader["key"],
                player_name=leader["name"],
                player_position=leader["pos"],
                evidence=base_evidence(leader),
                effects={},
                heat=78 if leader["myth"] else 74,
            ),
        })

    scorers = [c for c in cards if c["pos"] != "G" and c["gp"] >= 20 and c["rank"] <= 40]
    if scorers:
        best = max(scorers, key=lambda c: (c["ppg"], -c["rank"]))
        bar = 1.15 if best["pos"] == "D" else 1.55
        if best["myth"]:
            bar = min(bar, 1.25)
        same_as_leader = leader is not None and best["key"] == leader["key"]
        if best["ppg"] >= bar and not same_as_leader:
            candidates.append({
                "heat": 70,
                "severity": "major",
                "kwargs": dict(
                    stable_key=f"draft_historic_season|{best['key']}|{season}",
                    stype="draft_historic_season",
                    category="draft",
                    severity="major",
                    priority="MEDIUM",
                    tone="positive",
                    headline=f"{best['name']} is at {best['ppg']:.2f} points a game, No. {best['rank']} on the board",
                    description=f"{best['name']} ({best['pos']}, {best['age']}) for {where(best)}: {counting(best)}. Public rank No. {best['rank']}.",
                    short_summary=f"No. {best['rank']} · {best['ppg']:.2f} P/GP",
                    cause="Season points per game are past the line for this position and this board spot.",
                    team_id="",
                    team_name=best["club"] or best["league"],
                    player_id=best["key"],
                    player_name=best["name"],
                    player_position=best["pos"],
                    evidence=base_evidence(best),
                    effects={},
                    heat=70,
                ),
            })

    quiet = [
        c for c in cards
        if 2 <= c["rank"] <= 15 and c["gp"] >= 25 and c["pos"] != "G"
        and c["ppg"] < (0.40 if c["pos"] == "D" else 0.75)
    ]
    if quiet:
        pick = min(quiet, key=lambda c: c["rank"])
        candidates.append({
            "heat": 64,
            "severity": "minor",
            "kwargs": dict(
                stable_key=f"draft_quiet_favourite|{pick['key']}|{season}",
                stype="draft_quiet_favourite",
                category="draft",
                severity="minor",
                priority="MEDIUM",
                tone="mixed",
                headline=f"The board has {pick['name']} at No. {pick['rank']}. The season line is {pick['points']} point{'' if pick['points'] == 1 else 's'} in {pick['gp']} games.",
                description=f"{pick['name']} ({pick['pos']}, {pick['age']}) is still a top-{pick['rank']} name for {where(pick)}. {counting(pick).capitalize()}.",
                short_summary=f"No. {pick['rank']} · {pick['ppg']:.2f} P/GP",
                cause="Public rank is inside the top 15 and the season scoring rate is below that spot.",
                team_id="",
                team_name=pick["club"] or pick["league"],
                player_id=pick["key"],
                player_name=pick["name"],
                player_position=pick["pos"],
                evidence=base_evidence(pick),
                effects={},
                heat=64,
            ),
        })

    wjc_hits: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
    for card in cards:
        wjc = card["wjc"]
        if not wjc:
            continue
        try:
            wgp = int(wjc.get("wjc_gp") or 0)
            wpts = int(wjc.get("wjc_points") or 0)
        except (TypeError, ValueError):
            continue
        if wgp < 4 or card["rank"] > 40:
            continue
        grade = str(wjc.get("wjc_performance_grade") or "").lower()
        if grade in ("breakout", "positive") or wpts >= 7:
            wjc_hits.append((wpts, card, wjc))
        elif grade in ("setback", "quiet") and wpts <= 1 and card["rank"] <= 20:
            wjc_hits.append((-1, card, wjc))
    if wjc_hits:
        wpts, card, wjc = max(wjc_hits, key=lambda item: item[0])
        wgp = int(wjc.get("wjc_gp") or 0)
        shown = int(wjc.get("wjc_points") or 0)
        country = str(wjc.get("wjc_team") or "his country")
        grade = str(wjc.get("wjc_performance_grade") or "").lower()
        loud = wpts >= 0
        summary = str(wjc.get("wjc_summary") or "")
        ev = base_evidence(card)
        ev["wjc_games"] = wgp
        ev["wjc_points"] = shown
        ev["wjc_team"] = country
        if grade:
            ev["wjc_grade"] = grade
        candidates.append({
            "heat": 72 if loud else 66,
            "severity": "major",
            "kwargs": dict(
                stable_key=f"draft_wjc|{card['key']}|{season}|{'up' if loud else 'down'}",
                stype="draft_wjc",
                category="draft",
                severity="major",
                priority="MEDIUM",
                tone="positive" if loud else "negative",
                headline=(
                    f"World Juniors: {card['name']}, {shown} points in {wgp} games for {country}"
                    if loud
                    else f"World Juniors were quiet for {card['name']}: {shown} points in {wgp} games"
                ),
                description=(
                    f"{card['name']} (public No. {card['rank']}) {'produced' if loud else 'did not produce'} at the World Juniors"
                    f" for {country}: {shown} points in {wgp} games."
                    + (f" {summary}" if summary else "")
                    + (f" His club season is {counting(card)}." if card["gp"] >= 12 else "")
                ),
                short_summary=f"WJC · {shown} P in {wgp} GP · No. {card['rank']}",
                cause="World Juniors box score on a prospect who is on the public board.",
                team_id="",
                team_name=card["club"] or country,
                player_id=card["key"],
                player_name=card["name"],
                player_position=card["pos"],
                evidence=ev,
                effects={},
                heat=72 if loud else 66,
            ),
        })

    goalies = [c for c in cards if c["pos"] == "G" and c["gp"] >= 18 and c["save_pct"] > 0 and c["rank"] <= 40]
    if goalies:
        net = min(goalies, key=lambda c: c["rank"])
        if net["save_pct"] >= 0.915 or net["save_pct"] <= 0.890:
            hot = net["save_pct"] >= 0.915
            candidates.append({
                "heat": 62,
                "severity": "minor",
                "kwargs": dict(
                    stable_key=f"draft_goalie_case|{net['key']}|{season}",
                    stype="draft_goalie_case",
                    category="draft",
                    severity="minor",
                    priority="MEDIUM",
                    tone="positive" if hot else "negative",
                    headline=f"{net['name']} is the goalie case at No. {net['rank']}: {_sv_wire(net['save_pct'])} in {net['gp']} games",
                    description=f"{net['name']} ({net['age']}) for {where(net)}. {counting(net).capitalize()}. Public rank No. {net['rank']}.",
                    short_summary=f"No. {net['rank']} · {_sv_wire(net['save_pct'])}",
                    cause="Best-ranked draft goalie with a save percentage the board has to argue about.",
                    team_id="",
                    team_name=net["club"] or net["league"],
                    player_id=net["key"],
                    player_name=net["name"],
                    player_position="G",
                    evidence=base_evidence(net),
                    effects={},
                    heat=62,
                ),
            })

    owned = [
        c for c in cards
        if user_team_id and c["rights"] == user_team_id and c["gp"] >= 20
        and ((c["pos"] != "G" and c["ppg"] >= 1.05) or (c["pos"] == "G" and c["save_pct"] >= 0.910))
    ]
    if owned:
        yours = max(owned, key=lambda c: (c["ppg"] if c["pos"] != "G" else c["save_pct"], -c["rank"]))
        club_label = team_name_by_id.get(user_team_id) or "Your club"
        candidates.append({
            "heat": 76,
            "severity": "major",
            "kwargs": dict(
                stable_key=f"draft_own_prospect|{yours['key']}|{season}",
                stype="draft_own_prospect",
                category="draft",
                severity="major",
                priority="HIGH",
                tone="positive",
                headline=f"Your prospect {yours['name']} is at {counting(yours)}",
                description=f"{club_label} holds {yours['name']} ({yours['pos']}, {yours['age']}). He is No. {yours['rank']} publicly, playing for {where(yours)}. {counting(yours).capitalize()}.",
                short_summary=f"Your rights · No. {yours['rank']} · {counting(yours)}",
                cause="A rights-held prospect has a season line the public board can be measured against.",
                team_id="",
                team_name=yours["club"] or club_label,
                player_id=yours["key"],
                player_name=yours["name"],
                player_position=yours["pos"],
                evidence={**base_evidence(yours), "rights_team_id": user_team_id},
                effects={},
                heat=76,
            ),
        })

    flagged = [c for c in cards if c["concern"] and c["rank"] <= 12 and c["gp"] >= 15]
    if flagged:
        worry = min(flagged, key=lambda c: c["rank"])
        candidates.append({
            "heat": 63,
            "severity": "minor",
            "kwargs": dict(
                stable_key=f"draft_character|{worry['key']}|{season}",
                stype="draft_character",
                category="draft",
                severity="minor",
                priority="MEDIUM",
                tone="mixed",
                headline=f"Character flag on a top-12 name: {worry['name']}, No. {worry['rank']}",
                description=f"{worry['name']} ({worry['pos']}, {worry['age']}) is No. {worry['rank']} for {where(worry)}, and the file carries a character concern. Season: {counting(worry)}.",
                short_summary=f"No. {worry['rank']} · character concern",
                cause="A top-12 public prospect is flagged with a character concern, next to his real season line.",
                team_id="",
                team_name=worry["club"] or worry["league"],
                player_id=worry["key"],
                player_name=worry["name"],
                player_position=worry["pos"],
                evidence={**base_evidence(worry), "character_concerns": True},
                effects={},
                heat=63,
            ),
        })

    buried = [
        c for c in cards
        if c["gem"] and 25 <= c["rank"] <= 80 and c["pos"] != "G" and c["gp"] >= 20 and c["ppg"] >= 1.15
    ]
    if buried:
        find = max(buried, key=lambda c: c["ppg"])
        candidates.append({
            "heat": 67,
            "severity": "minor",
            "kwargs": dict(
                stable_key=f"draft_hidden_gem|{find['key']}|{season}",
                stype="draft_hidden_gem",
                category="draft",
                severity="minor",
                priority="MEDIUM",
                tone="positive",
                headline=f"Public board has {find['name']} {_ordinal(find['rank'])}. The line is {find['ppg']:.2f} points a game.",
                description=f"{find['name']} ({find['pos']}, {find['age']}) for {where(find)} is a scout-favourite the public list still has at No. {find['rank']}. {counting(find).capitalize()}.",
                short_summary=f"No. {find['rank']} · {find['ppg']:.2f} P/GP · scout favorite",
                cause="A marked late-round find is producing like a much higher public rank.",
                team_id="",
                team_name=find["club"] or find["league"],
                player_id=find["key"],
                player_name=find["name"],
                player_position=find["pos"],
                evidence={**base_evidence(find), "is_gem": True},
                effects={},
                heat=67,
            ),
        })

    top = [c for c in cards if c["rank"] <= 32 and c["pos"] != "G" and c["gp"] >= 20]
    if len(top) >= 10:
        point_getters = [c for c in top if c["ppg"] >= 1.0]
        if len(point_getters) >= 6 or len(point_getters) <= 2:
            deep = len(point_getters) >= 6
            names = ", ".join(c["name"] for c in sorted(point_getters, key=lambda c: -c["ppg"])[:3]) or "nobody"
            candidates.append({
                "heat": 58,
                "severity": "minor",
                "kwargs": dict(
                    stable_key=f"draft_class_shape|{season}|{'deep' if deep else 'thin'}",
                    stype="draft_class_shape",
                    category="draft",
                    severity="minor",
                    priority="LOW",
                    tone="positive" if deep else "mixed",
                    headline=(
                        f"This draft class has {len(point_getters)} top-32 forwards already over a point a game"
                        if deep
                        else f"The top 32 is thin: {len(point_getters)} forwards are over a point a game"
                    ),
                    description=(
                        f"Among public top-32 skaters with 20 games, {len(point_getters)} are at a point per game or better."
                        + (f" The pace is being set by {names}." if names else "")
                    ),
                    short_summary=f"Top 32 · {len(point_getters)} at 1.00 P/GP",
                    cause="Counted from the public top 32 and each prospect's season points per game.",
                    team_id="",
                    team_name="",
                    player_id="",
                    player_name="",
                    evidence={"top32_with_a_line": len(top), "point_per_game_forwards": len(point_getters)},
                    effects={},
                    heat=58,
                ),
            })

    candidates.sort(key=lambda row: -int(row["heat"]))
    emitted = 0
    for row in candidates:
        allowed, _rep = _can_fire(session, str(row["kwargs"]["stable_key"]), int(cur_day), str(row["severity"]))
        if not allowed:
            continue
        try_emit(**row["kwargs"])
        emitted += 1
        if emitted >= 3:
            break

    # The user's standing is the other half of the draft. Prospect is named in the
    # copy; he is not on the NHL roster, so the story stays on the club.
    if user_team_id and leader is not None:
        rank = int(rank_by_team.get(user_team_id) or 0)
        wins, losses, otl, record = _team_record(session, user_team_id)
        played = wins + losses + otl
        if played >= 30 and rank >= 24:
            club_label = team_name_by_id.get(user_team_id) or "Your club"
            try_emit(
                stable_key=f"draft_lottery|{user_team_id}|{season}",
                stype="draft_lottery",
                category="draft",
                severity="major",
                priority="HIGH",
                tone="mixed",
                headline=f"{club_label} sit {_ordinal(rank)} at {record}. Top draft prospect: {leader['name']} ({counting(leader)})",
                description=(
                    f"{club_label} have played {played} games and sit {_ordinal(rank)} at {record}. "
                    f"The top prospect in the next draft is {leader['name']} ({leader['pos']}, {leader['age']}) of {where(leader)}: {counting(leader)}."
                ),
                short_summary=f"{record} · {_ordinal(rank)} · Top prospect {leader['name']}",
                cause="The club's standings place and the consensus No. 1's season line, in one story.",
                team_id=user_team_id,
                team_name=club_label,
                player_id="",
                player_name=leader["name"],
                evidence={
                    "team_record": record,
                    "league_rank": rank,
                    "games_played": played,
                    "prospect_id": leader["key"],
                    "prospect_name": leader["name"],
                    "current_rank": 1,
                    "points": leader["points"],
                    "points_per_game": leader["ppg"],
                    "league": leader["league"],
                },
                effects={"media_pressure": 2},
                heat=73,
            )


def run_data_storyline_pass(
    session: Any,
    *,
    calendar_idx: int,
    day_meta: Dict[str, Any],
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """
    Examine franchise ledger data and emit storylines + apply effects.
    Returns debug stats for dev logging.
    """
    r = rng or random.Random()
    iso = str(day_meta.get("iso") or "")
    cur_day = int(calendar_idx)
    season = int(getattr(session, "season_calendar_year", 2025) or 2025)
    uid = str(getattr(session, "user_team_id", "") or "")
    stats = dict(getattr(session, "player_season_stats", None) or {})
    generated: List[Dict[str, Any]] = []
    skipped_cd = 0
    skipped_sample = 0

    # Build OVR / cap / name lookup from rosters (single walk)
    ovr_by_id: Dict[str, float] = {}
    age_by_id: Dict[str, int] = {}
    name_by_id: Dict[str, str] = {}
    cap_hit_by_id: Dict[str, float] = {}
    team_name_by_id: Dict[str, str] = {}
    player_by_id = _player_index_by_id(session)
    rank_by_team = _build_standings_rank_map(session)
    for tid, tm in (getattr(session, "team_by_id", None) or {}).items():
        team_name_by_id[str(tid)] = str(getattr(tm, "name", "") or getattr(tm, "city", "") or tid)
        for bucket in ("roster", "ahl_roster", "injured_reserve", "scratches", "echl_roster"):
            for p in getattr(tm, bucket, None) or []:
                pid = str(getattr(p, "id", "") or "")
                if not pid:
                    continue
                player_by_id.setdefault(pid, p)
                ovr_by_id[pid] = _player_ovr99(p)
                age_by_id[pid] = _player_age(p)
                name_by_id[pid] = str(getattr(p, "name", "") or "Player")
                cap_hit_by_id[pid] = _cap_hit_m(p)

    # Effects and decisions wait until the daily cap has picked what publishes:
    # a story trimmed from the feed must not still move morale or fan numbers.
    fx_targets: Dict[int, Tuple[str, str]] = {}

    def emit(raw: Dict[str, Any], fx_team: str, fx_player: str = "") -> None:
        generated.append(raw)
        fx_targets[id(raw)] = (fx_team, fx_player)

    def try_emit(**kwargs: Any) -> None:
        nonlocal skipped_cd
        if not str(kwargs.get("headline") or "").strip():
            return
        stable_key = str(kwargs.pop("stable_key"))
        severity = str(kwargs.get("severity") or "minor")
        ok, rep = _can_fire(session, stable_key, cur_day, severity)
        if not ok:
            skipped_cd += 1
            return
        if rep > 0:
            kwargs["repeat_count"] = rep
            kwargs["escalated_from"] = stable_key
        sl = _build_storyline(rng=r, session=session, stable_key=stable_key, cur_day=cur_day, calendar_iso=iso, **kwargs)
        _mark_fired(session, stable_key, cur_day, severity, rep)
        emit(sl, str(kwargs.get("team_id") or ""), str(kwargs.get("player_id") or ""))

    # --- Skater triggers ---
    for pid, row in stats.items():
        if not isinstance(row, dict):
            continue
        gp = _stat_int(row, "gp", "games_played")
        if gp <= 0:
            continue
        pos = str(row.get("position") or row.get("pos") or "F")
        if _pos_bucket(pos) == "G":
            continue

        tid = str(row.get("team_id") or "")
        pname = str(row.get("name") or name_by_id.get(str(pid), "Player"))
        ovr = float(ovr_by_id.get(str(pid), 0) or row.get("overall") or 0)
        if ovr <= 0:
            player = player_by_id.get(str(pid))
            if player:
                ovr = _player_ovr99(player)
        age = int(age_by_id.get(str(pid), 27))
        is_rookie = age <= 23 and gp <= 40
        g = _stat_int(row, "g", "goals")
        a = _stat_int(row, "a", "assists")
        pts = g + a
        ppg = pts / max(1, gp)
        exp_ppg = _expected_points_per_game(ovr, pos, age, is_rookie)
        exp_pts = round(exp_ppg * gp, 1)
        delta = pts - exp_pts
        tw, tl, to, trec = _team_record(session, tid)
        cap = float(cap_hit_by_id.get(str(pid), 0) or 0)
        role_word = "defenseman" if _pos_bucket(pos) == "D" else "forward"
        ctx = story_ctx(
            name=pname,
            team=team_name_by_id.get(tid, tid),
            role=role_word,
            ovr=ovr,
            gp=gp,
            pts=pts,
            goals=g,
            ppg=ppg,
            exp_pts=exp_pts,
            cap=cap,
            record=trec,
            age=age,
        )

        # Star underperforming
        if ovr >= 84 and gp >= SKATER_GP_MINOR:
            major = gp >= SKATER_GP_MAJOR
            threshold = -2.2 if major else -1.4
            if ppg < exp_ppg * (0.45 if major else 0.62) and _points_z(pts, exp_pts) <= (POINTS_Z_MAJOR if major else POINTS_Z_MINOR):
                sev = "major" if major and delta <= threshold * 2 else "minor"
                pri = "HIGH" if major else "MEDIUM"
                stype = "star_underperforming"
                hl = pick_line(r, "star_underperforming", ctx)
                body = pick_line(r, "star_underperforming", ctx, body=True)
                try_emit(
                    stable_key=f"{stype}|{pid}|{season}",
                    stype=stype,
                    category="performance",
                    severity=sev,
                    priority=pri,
                    tone="negative",
                    headline=hl,
                    description=body,
                    short_summary=body,
                    cause=f"Production pace {ppg:.2f} P/GP is well below expected {exp_ppg:.2f} for a {round(ovr)}-overall {_pos_bucket(pos)}.",
                    team_id=tid,
                    team_name=team_name_by_id.get(tid, tid),
                    player_id=str(pid),
                    player_name=pname,
                    player_position=pos,
                    player_overall=round(ovr, 1),
                    evidence={"games_played": gp, "goals": g, "assists": a, "points": pts, "expected_points": exp_pts, "overall": round(ovr, 1), "cap_hit": round(cap, 2), "team_record": trec, "points_per_game": round(ppg, 3)},
                    effects={"player_confidence": -6 if major else -3, "media_pressure": 5 if major else 3, "team_morale": -3 if major else -1, "fan_confidence": -2 if major else -1},
                    requires_action=major and tid == uid,
                    action_options=_underperform_actions() if major and tid == uid else None,
                    heat=78 if major else 55,
                )
            elif gp >= SKATER_GP_MAJOR:
                skipped_sample += 1

        # Rookie / young breakout
        if is_rookie and ovr <= 83 and gp >= SKATER_GP_MINOR and ppg >= max(0.55, exp_ppg * 1.45) and _points_z(pts, exp_pts) >= POINTS_Z_BREAKOUT:
            try_emit(
                stable_key=f"rookie_breakout|{pid}|{season}",
                stype="rookie_breakout",
                category="development",
                severity="minor",
                priority="MEDIUM",
                tone="positive",
                headline=pick_line(r, "rookie_breakout", ctx),
                description=pick_line(r, "rookie_breakout", ctx, body=True),
                short_summary=pick_line(r, "rookie_breakout", ctx, body=True),
                cause=f"Rookie scoring pace {ppg:.2f} P/GP exceeds expected {exp_ppg:.2f}.",
                team_id=tid,
                team_name=team_name_by_id.get(tid, tid),
                player_id=str(pid),
                player_name=pname,
                player_position=pos,
                player_overall=round(ovr, 1),
                evidence={"games_played": gp, "points": pts, "expected_points": exp_pts, "overall": round(ovr, 1), "age": age},
                effects={"fan_confidence": 3, "team_morale": 2, "development_confidence": 4},
                requires_action=tid == uid,
                action_options=_rookie_breakout_actions() if tid == uid else None,
                heat=62,
            )

        # Superstar carrying bad team
        if ovr >= 86 and gp >= SKATER_GP_MAJOR and pts >= 14:
            rank = int(rank_by_team.get(tid, len(rank_by_team) or 16))
            if rank >= 20 and ppg >= 0.85:
                years_left = _contract_years_left(player_by_id.get(str(pid)))
                carry_ctx = story_ctx(
                    **ctx,
                    league_rank=rank,
                    contract_year=(years_left <= 1) if years_left is not None else None,
                    pp_pts=_stat_int(row, "pp_pts", "pp_points"),
                )
                try_emit(
                    stable_key=f"superstar_carry|{pid}|{season}",
                    stype="superstar_carrying",
                    category="team",
                    severity="minor",
                    priority="MEDIUM",
                    tone="mixed",
                    headline=pick_line(r, "superstar_carrying", carry_ctx),
                    description=pick_line(r, "superstar_carrying", carry_ctx, body=True),
                    short_summary=pick_line(r, "superstar_carrying", carry_ctx, body=True),
                    cause="Elite individual scoring on a sub-.500 team.",
                    team_id=tid,
                    team_name=team_name_by_id.get(tid, tid),
                    player_id=str(pid),
                    player_name=pname,
                    player_position=pos,
                    player_overall=round(ovr, 1),
                    evidence={
                        "points": pts,
                        "games_played": gp,
                        "team_record": trec,
                        "league_rank": rank,
                        **({"contract_year": years_left <= 1, "years_remaining": years_left} if years_left is not None else {}),
                    },
                    effects={"player_morale": -1, "fan_confidence": 2, "media_pressure": 3, "trade_market_heat": 2},
                    heat=50,
                )

        # Expensive contract pressure
        if cap >= 6.5 and gp >= SKATER_GP_MAJOR and pts < exp_pts * 0.55:
            try_emit(
                stable_key=f"contract_pressure|{pid}|{season}",
                stype="contract_pressure",
                category="business",
                severity="minor",
                priority="MEDIUM",
                tone="negative",
                headline=pick_line(r, "contract_pressure", ctx),
                description=pick_line(r, "contract_pressure", ctx, body=True),
                short_summary=pick_line(r, "contract_pressure", ctx, body=True),
                cause="High cap hit with well-below-expected production.",
                team_id=tid,
                team_name=team_name_by_id.get(tid, tid),
                player_id=str(pid),
                player_name=pname,
                player_position=pos,
                player_overall=round(ovr, 1),
                evidence={"cap_hit": round(cap, 2), "points": pts, "expected_points": exp_pts, "games_played": gp},
                effects={"fan_confidence": -2, "media_pressure": 4, "owner_patience": -1},
                heat=64,
            )

        # Rolling last-10 hot/cold is published by storyline_coverage, not season PPG.

    # --- Goalie triggers + backup net share (single stats pass) ---
    goalies_by_team: Dict[str, List[Dict[str, Any]]] = {}
    for pid, row in stats.items():
        if not isinstance(row, dict):
            continue
        gp = _stat_int(row, "gp", "games_played")
        if gp < GOALIE_GP_MINOR:
            continue
        pos = str(row.get("position") or "G")
        is_g = _pos_bucket(pos) == "G" or _stat_int(row, "shots_against", "sa") > 0
        if not is_g:
            continue
        tid = str(row.get("team_id") or "")
        pname = str(row.get("name") or name_by_id.get(str(pid), "Goalie"))
        ovr = float(ovr_by_id.get(str(pid), 78))
        sa = _stat_int(row, "shots_against", "sa")
        ga = _stat_int(row, "ga", "goals_against")
        sv_pct = float(row.get("save_pct") or ((sa - ga) / max(1, sa)))
        gaa = float(row.get("gaa") or (ga / max(1, gp)))
        exp_sv = _expected_save_pct(ovr)
        major = gp >= GOALIE_GP_MAJOR
        gctx = story_ctx(
            name=pname,
            team=team_name_by_id.get(tid, tid),
            role="goaltender",
            ovr=ovr,
            gp=gp,
            sv=sv_pct,
            save_pct=sv_pct,
            gaa=gaa,
            exp_sv=exp_sv,
            expected_save_pct=exp_sv,
        )
        tw, tl, to, trec = _team_record(session, tid)
        gctx["record"] = trec

        save_z = _save_pct_z(sv_pct, exp_sv, sa)
        if sv_pct < exp_sv - 0.018 and major and sa >= GOALIE_MIN_SA_MELTDOWN and save_z <= SAVE_Z_MELTDOWN:
            if valid_goalie_meltdown_sv(sv_pct):
                hl = pick_line(r, "goalie_meltdown", gctx)
                body = pick_line(r, "goalie_meltdown", gctx, body=True)
                if hl:
                    try_emit(
                        stable_key=f"goalie_meltdown|{pid}|{season}",
                        stype="goalie_meltdown",
                        category="performance",
                        severity="minor",
                        priority="HIGH" if sv_pct < exp_sv - 0.028 else "MEDIUM",
                        tone="negative",
                        headline=hl,
                        description=body,
                        short_summary=body,
                        cause=f"Save percentage {sv_pct:.3f} well below {exp_sv:.3f} expected for {round(ovr)} OVR.",
                        team_id=tid,
                        team_name=team_name_by_id.get(tid, tid),
                        player_id=str(pid),
                        player_name=pname,
                        player_position="G",
                        player_overall=round(ovr, 1),
                        evidence={"games_played": gp, "save_pct": round(sv_pct, 3), "gaa": round(gaa, 2), "expected_save_pct": exp_sv},
                        effects={"goalie_confidence": -8 if major else -4, "team_morale": -2, "media_pressure": 3, "fan_confidence": -3},
                        requires_action=tid == uid,
                        action_options=_goalie_meltdown_actions() if tid == uid else None,
                        heat=72,
                    )
        elif sv_pct >= exp_sv + 0.012 and gp >= GOALIE_GP_MINOR and sa >= GOALIE_MIN_SA_HEATER and save_z >= SAVE_Z_HEATER:
            if valid_goalie_heater_sv(sv_pct):
                hl = pick_line(r, "goalie_heater", gctx)
                body = pick_line(r, "goalie_heater", gctx, body=True)
                if hl:
                    try_emit(
                        stable_key=f"goalie_heater|{pid}|{season}",
                        stype="goalie_heater",
                        category="performance",
                        severity="minor",
                        priority="MEDIUM",
                        tone="positive",
                        headline=hl,
                        description=body,
                        short_summary=body,
                        cause="Save percentage materially above expected baseline.",
                        team_id=tid,
                        team_name=team_name_by_id.get(tid, tid),
                        player_id=str(pid),
                        player_name=pname,
                        player_position="G",
                        player_overall=round(ovr, 1),
                        evidence={"save_pct": round(sv_pct, 3), "games_played": gp, "gaa": round(gaa, 2), "expected_save_pct": exp_sv},
                        effects={"goalie_confidence": 5, "team_morale": 3, "fan_confidence": 4},
                        heat=48,
                    )

        goalies_by_team.setdefault(tid, []).append(
            {
                "pid": str(pid),
                "gp": gp,
                "sv": sv_pct,
                "name": pname,
                "ovr": ovr,
            }
        )

    for tid, group in goalies_by_team.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda x: -x["gp"])
        starter, backup = group[0], group[1]
        if backup["gp"] >= GOALIE_GP_MINOR and backup["sv"] >= starter["sv"] + 0.015 and starter["gp"] >= GOALIE_GP_MAJOR:
            bctx = story_ctx(
                name=backup["name"],
                team=team_name_by_id.get(tid, tid),
                role="goaltender",
                ovr=backup["ovr"],
                gp=backup["gp"],
                sv=backup["sv"],
            )
            try_emit(
                stable_key=f"backup_net|{backup['pid']}|{season}",
                stype="backup_taking_net",
                category="performance",
                severity="minor",
                priority="MEDIUM",
                tone="mixed",
                headline=pick_line(r, "backup_taking_net", bctx),
                description=pick_line(r, "backup_taking_net", bctx, body=True),
                short_summary=pick_line(r, "backup_taking_net", bctx, body=True),
                cause="Backup save percentage materially ahead of the starter's workload.",
                team_id=tid,
                team_name=team_name_by_id.get(tid, tid),
                player_id=str(backup["pid"]),
                player_name=backup["name"],
                player_position="G",
                player_overall=round(backup["ovr"], 1),
                evidence={
                    "backup_sv": round(backup["sv"], 3),
                    "starter_sv": round(starter["sv"], 3),
                    "backup_gp": backup["gp"],
                    "starter_gp": starter["gp"],
                },
                effects={"goalie_confidence": 3, "media_pressure": 2},
                heat=57,
            )

    # --- Team triggers ---
    for tid, tm in (getattr(session, "team_by_id", None) or {}).items():
        tid = str(tid)
        gp = _team_games_played(session, tid)
        if gp < TEAM_GP_MIN:
            continue
        w, l, o, trec = _team_record(session, tid)
        win_pct = w / max(1, gp)
        rank = int(rank_by_team.get(tid, len(rank_by_team) or 16))
        strength = float((getattr(session, "strength_map", None) or {}).get(tid, 0.5) or 0.5)
        tname = team_name_by_id.get(tid, tid)
        skind, slen = _team_current_streak(session, tid)
        tctx = story_ctx(
            name=tname,
            team=tname,
            record=trec,
            gp=gp,
            streak=slen if slen else None,
            streak_kind=skind or None,
        )

        # Surprise team
        if strength < 0.46 and win_pct >= 0.58 and gp >= TEAM_GP_MIN:
            try_emit(
                stable_key=f"surprise_team|{tid}|{season}",
                stype="surprise_team",
                category="league",
                severity="minor",
                priority="MEDIUM",
                tone="positive",
                headline=pick_line(r, "surprise_team", tctx),
                description=f"Expected also-ran is {trec} with a {win_pct:.3f} win rate.",
                short_summary=pick_line(r, "surprise_team", tctx),
                cause="Low pre-season strength rating with strong actual record.",
                team_id=tid,
                team_name=tname,
                evidence={"team_record": trec, "win_pct": round(win_pct, 3), "strength_rating": round(strength, 3)},
                effects={"fan_confidence": 4, "media_pressure": 2},
                heat=56,
            )

        # Contender collapse
        if strength >= 0.58 and win_pct <= 0.42 and gp >= TEAM_GP_MIN:
            try_emit(
                stable_key=f"contender_collapse|{tid}|{season}",
                stype="contender_collapse",
                category="league",
                severity="minor",
                priority="HIGH",
                tone="negative",
                headline=pick_line(r, "contender_collapse", tctx),
                description=f"Strong on paper club is {trec} through {gp} games.",
                short_summary=pick_line(r, "contender_collapse", tctx),
                cause="High team strength rating with losing record.",
                team_id=tid,
                team_name=tname,
                evidence={"team_record": trec, "win_pct": round(win_pct, 3), "strength_rating": round(strength, 3)},
                effects={"media_pressure": 5, "coach_security": -3, "team_morale": -3, "fan_confidence": -4},
                heat=80,
            )

        # Playoff bubble (user team late season)
        ui_phase = str(day_meta.get("ui_phase") or "")
        if tid == uid and gp >= 55 and rank in (7, 8, 9, 10, 11):
            try_emit(
                stable_key=f"playoff_race|{tid}|{season}",
                stype="playoff_race",
                category="team",
                severity="minor",
                priority="HIGH" if tid == uid else "MEDIUM",
                tone="mixed",
                headline=pick_line(r, "playoff_race", tctx),
                description=f"{tname} sits around the wild-card line at {trec} (rank ~{rank}).",
                short_summary=f"Bubble team · rank {rank}",
                cause="Late-season standings place team near playoff cut line.",
                team_id=tid,
                team_name=tname,
                evidence={"team_record": trec, "league_rank": rank, "phase": ui_phase},
                effects={"media_pressure": 3, "team_morale": 1 if win_pct >= 0.5 else -2},
                heat=70 if tid == uid else 50,
            )

        # Losing streak (verified from completed games)
        if skind == "L" and slen >= 4 and gp >= TEAM_GP_MIN:
            try_emit(
                stable_key=f"losing_skid|{tid}|{season}|{4 if slen < 7 else 7 if slen < 10 else 10}",
                stype="cold_streak_team",
                category="team",
                severity="minor",
                priority="MEDIUM",
                tone="negative",
                headline=pick_line(r, "losing_skid", tctx),
                description=f"{tname}: {slen} straight losses, now {trec}.",
                short_summary=f"{slen}-game skid · {trec}",
                cause=f"{slen} consecutive losses in completed games.",
                team_id=tid,
                team_name=tname,
                evidence={"team_record": trec, "losses": l, "streak": slen, "streak_kind": "L"},
                effects={"team_morale": -2, "media_pressure": 3, "fan_confidence": -3},
                heat=52,
            )

        # Win streak (verified from completed games)
        if skind == "W" and slen >= 5 and gp >= TEAM_GP_MIN:
            try_emit(
                stable_key=f"win_streak|{tid}|{season}|{5 if slen < 8 else 8 if slen < 12 else 12}",
                stype="hot_streak_team",
                category="team",
                severity="minor",
                priority="LOW",
                tone="positive",
                headline=pick_line(r, "win_streak", tctx),
                description=f"{tname}: {slen} straight wins, now {trec}.",
                short_summary=f"{slen}-game win streak · {trec}",
                cause=f"{slen} consecutive wins in completed games.",
                team_id=tid,
                team_name=tname,
                evidence={"team_record": trec, "wins": w, "streak": slen, "streak_kind": "W"},
                effects={"team_morale": 2, "fan_confidence": 3},
                heat=46,
            )

    # --- Draft prospect stock ---
    ranks = dict(getattr(session, "draft_rank_prev", None) or {})
    prev = dict(getattr(session, "draft_preseason_rank", None) or ranks)
    if ranks and prev:
        movers: List[Tuple[str, int, int, int]] = []
        # Scan the TOP of the board (was: the first 80 dict entries, i.e. arbitrary prospects).
        for key, rank in sorted(ranks.items(), key=lambda kv: int(kv[1]))[:80]:
            old = int(prev.get(key, rank))
            cur = int(rank)
            delta = old - cur  # positive = rose (lower rank number is better)
            if delta >= 8 or delta <= -8:
                movers.append((str(key), old, cur, delta))
        prospect_index = _draft_prospect_index(session) if movers else {}
        for key, old, cur, delta in movers:
            info = prospect_index.get(key)
            if info is None:
                continue  # never publish a prospect story we cannot name
            pl = info["player"]
            pname = _u_name(pl)
            ppos = _prospect_position(pl)
            page = _player_age(pl)
            club = str(info.get("club") or "")
            league_name = str(info.get("league") or "")
            evidence: Dict[str, Any] = {
                "previous_rank": old,
                "current_rank": cur,
                "delta": delta,
                "age": page,
                "position": ppos,
                "league": league_name,
                "club": club,
            }
            line = ""
            ps = getattr(pl, "_prospect_season_stats", None)
            if isinstance(ps, dict) and int(ps.get("gp") or 0) > 0:
                pgp = int(ps.get("gp") or 0)
                evidence["games_played"] = pgp
                if ppos == "G":
                    if ps.get("save_pct") is not None:
                        evidence["save_pct"] = round(float(ps.get("save_pct")), 3)
                    if ps.get("gaa") is not None:
                        evidence["gaa"] = round(float(ps.get("gaa")), 2)
                        line = f" Season line: {evidence.get('save_pct', '?')} SV%, {evidence['gaa']} GAA in {pgp} GP."
                else:
                    ppts = int(ps.get("points") or 0)
                    evidence["goals"] = int(ps.get("goals") or 0)
                    evidence["assists"] = int(ps.get("assists") or 0)
                    evidence["points"] = ppts
                    evidence["points_per_game"] = round(ppts / max(1, pgp), 2)
                    line = f" Season line: {ppts} P in {pgp} GP ({evidence['points_per_game']:.2f} P/GP)."
            who = f"{pname} ({ppos}, {page}, {club}{', ' + league_name if league_name and league_name != club else ''})"
            rising = delta > 0
            try_emit(
                stable_key=f"{'prospect_riser' if rising else 'prospect_faller'}|{key}|{season}",
                stype="prospect_rising" if rising else "prospect_falling",
                category="draft",
                severity="minor",
                priority="MEDIUM",
                tone="positive" if rising else "negative",
                headline=(
                    f"{pname} climbs {delta} spots to No. {cur} on draft boards"
                    if rising
                    else f"{pname} slips {abs(delta)} spots to No. {cur} on draft boards"
                ),
                description=f"{who} moved from No. {old} to No. {cur} vs the preseason board.{line}",
                short_summary=f"{pname}: No. {old} to No. {cur}",
                cause=f"Draft rank {'improved' if rising else 'fell'} {abs(delta)} spots vs the preseason baseline.",
                # A prospect is not on the user's club: no team attribution, so the user-team
                # gates (negative-cause validation, user popups) do not apply to league draft news.
                team_id="",
                team_name=club or league_name,
                player_id=key,
                player_name=pname,
                player_position=ppos,
                evidence=evidence,
                effects={},
                heat=50 if rising else 48,
            )

    _emit_draft_context_stories(
        session,
        season=season,
        user_team_id=uid,
        ranks=ranks,
        rank_by_team=rank_by_team,
        team_name_by_id=team_name_by_id,
        try_emit=try_emit,
        cur_day=cur_day,
    )

    # --- Injury ripple (recent major injuries) ---
    for inj in list(getattr(session, "injury_log_major", None) or [])[-12:]:
        if not isinstance(inj, dict):
            continue
        try:
            inj_day = int(inj.get("calendar_day", -999))
        except (TypeError, ValueError):
            inj_day = -999
        if cur_day - inj_day > 2:
            continue
        tid = str(inj.get("team_id") or "")
        pid = str(inj.get("player_id") or "")
        pname = str(inj.get("player_name") or inj.get("player") or "Player")
        games = int(inj.get("games") or inj.get("games_remaining") or 0)
        try_emit(
            stable_key=f"injury_ripple|{pid}|{season}",
            stype="injury_ripple",
            category="injury",
            severity="major" if games >= 4 else "minor",
            priority="HIGH" if tid == uid else "MEDIUM",
            tone="negative",
            headline=f"{pname} injury forces {team_name_by_id.get(tid, tid)} to reshuffle the deck",
            description=f"{pname} expected out {games} game{'s' if int(games) != 1 else ''} — depth chart under stress.",
            short_summary=f"Injury · {games}g out",
            cause="Major injury logged in franchise injury engine.",
            team_id=tid,
            team_name=team_name_by_id.get(tid, tid),
            player_id=pid,
            player_name=pname,
            evidence={"games_out": games, "injury_type": str(inj.get("tier") or inj.get("injury_type") or "")},
            effects={"team_morale": -2},
            heat=75 if tid == uid else 55,
        )

    # Cap storylines per day (league desks + rolling form live elsewhere)
    trimmed = select_daily_data_stories(generated, uid, league_cap=7)
    for raw in trimmed:
        # User-club stories with a cause go through _emit_cause_storyline, which
        # applies effects and queues the decision itself; doing it here too doubled them.
        if _data_story_uses_cause_path(raw, uid):
            continue
        fx_team, fx_player = fx_targets.get(id(raw), ("", ""))
        _apply_storyline_effects(session, fx_team, fx_player, dict(raw.get("effects") or {}))
        if raw.get("requires_action") and raw.get("action_options"):
            _enqueue_decision(session, raw)

    out = {
        "generated": len(trimmed),
        "skipped_cooldown": skipped_cd,
        "skipped_sample": skipped_sample,
        "storylines": trimmed,
    }
    if _DEV:
        _log.info(
            "[storyline_engine] day=%s generated=%s skipped_cd=%s",
            cur_day,
            len(trimmed),
            skipped_cd,
        )
    return out


def _enqueue_decision(session: Any, storyline: Dict[str, Any]) -> None:
    """Push GM decision linked to storyline."""
    sid = str(storyline.get("storyline_id") or storyline.get("id") or "")
    if not sid:
        return
    pending = list(getattr(session, "pending_decisions", None) or [])
    for d in pending:
        meta = dict(d.get("meta") or {})
        if str(meta.get("storyline_id") or "") == sid:
            return
    opts = list(storyline.get("action_options") or [])
    if not opts:
        return
    # One blocking decision per player per ~3 weeks: the same player's hot start used to
    # re-ask "promote him?" every few days under slightly different headlines.
    pid_d = str(storyline.get("player_id") or "")
    day_d = int(_u_current_meta(session)[0])
    asked = dict(getattr(session, "_decision_player_cooldown", None) or {})
    if pid_d and day_d - int(asked.get(pid_d, -999)) < 21:
        return
    if pid_d and any(
        str(p.get("player_id") or "") == pid_d and str(p.get("status") or "") == "active"
        for p in (getattr(session, "universe_promises", None) or [])
    ):
        return  # you've already made him a promise — let it play out
    if pid_d:
        asked[pid_d] = day_d
        if len(asked) > 300:
            asked = dict(sorted(asked.items(), key=lambda kv: kv[1])[-200:])
        session._decision_player_cooldown = asked
    pending.append(
        {
            "id": f"dec_{sid}",
            "storyline_id": sid,
            "kind": "data_storyline_decision",
            "priority": str(storyline.get("priority") or "MEDIUM"),
            "title": str(storyline.get("headline") or "Storyline decision"),
            "description": str(storyline.get("description") or storyline.get("short_summary") or ""),
            "options": opts,
            "meta": {
                "storyline_id": sid,
                "team_id": str(storyline.get("team_id") or ""),
                "player_id": str(storyline.get("player_id") or ""),
                "player_name": str(storyline.get("player_name") or ""),
                "cause": str(storyline.get("cause") or ""),
            },
        }
    )
    session.pending_decisions = pending


def _data_story_uses_cause_path(raw: Dict[str, Any], user_team_id: str) -> bool:
    """User-club data stories with a cause publish via _emit_cause_storyline (effects + decision there)."""
    tid = str(raw.get("team_id") or raw.get("team") or "")
    return bool(user_team_id) and tid == str(user_team_id) and bool(str(raw.get("cause_type") or ""))


def franchise_record_data_storylines(
    session: Any,
    calendar_idx: int,
    day_meta: Dict[str, Any],
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Run engine and append storylines to session via _record_storyline callback."""
    from app.sim_engine.franchise.state import _record_storyline  # noqa: WPS433

    result = run_data_storyline_pass(session, calendar_idx=calendar_idx, day_meta=day_meta, rng=rng)
    utid = str(getattr(session, "user_team_id", "") or "")
    for raw in result.get("storylines") or []:
        if not isinstance(raw, dict) or not raw.get("headline"):
            continue
        tid = str(raw.get("team_id") or raw.get("team") or "")
        if _data_story_uses_cause_path(raw, utid):
            _emit_cause_storyline(session, raw)
        else:
            _record_storyline(session, raw)
        if tid == utid and str(raw.get("type") or "") == "superstar_carrying":
            ev = dict(raw.get("evidence") or {})
            _enqueue_storyline_followup(
                session,
                due_day=int(calendar_idx) + 12,
                kind="carry_followup",
                team_id=tid,
                player_id=str(raw.get("player_id") or ""),
                player_name=str(raw.get("player_name") or ""),
                team_name=str(raw.get("team_name") or ""),
                contract_year=bool(ev.get("contract_year")),
            )
    return result


# ---------------------------------------------------------------------------
# Cause-and-effect storyline system (franchise mode)
# ---------------------------------------------------------------------------

STORYLINE_CAUSE_TYPES = frozenset(
    {
        "TRADE_ATTEMPTED_BY_USER",
        "TRADE_REJECTED",
        "PLAYER_REPEATEDLY_SHOPPED",
        "PLAYER_TRADED",
        "CULPRIT_TRADED",
        "PLAYER_SCRATCHED_BY_USER",
        "PLAYER_DEMOTED",
        "PLAYER_PROMOTED",
        "PLAYER_ROLE_REDUCED",
        "PLAYER_LOW_PRODUCTION",
        "PLAYER_REALDATA_DROP",
        "GOALIE_BAD_FORM",
        "CONTRACT_DISPUTE",
        "EXTENSION_REJECTED",
        "LOW_CHARACTER_CONFLICT",
        "LOSING_STREAK",
        "WINNING_STREAK",
        "CAPTAIN_TRADED",
        "CAPTAINCY_CHANGED",
        "TEAM_CHEMISTRY_LOW",
        "COACH_TRUST_LOW",
        "PROSPECT_BLOCKED",
        "STAR_UNHAPPY",
        "MEDIA_PRESSURE_HIGH",
        "CONDUCT_RESOLVED",
        "PLAYER_INJURED",
        "TRADE_DEMAND",
        "PLAYER_TRADE_DEMAND",
    }
)

_FAKE_STORYLINE_TEXT_MARKERS = (
    "scratched",
    "healthy scratch",
    "trade rumor",
    "trade rumours",
    "shopped",
    "conduct issue",
    "conduct violation",
    "morale collapsed",
    "overall dropped",
    "away from team",
    "league opens investigation",
    "domestic violence",
    "dui",
    "betting on games",
)

_SOURCE_LABEL_BY_CAUSE: Dict[str, str] = {
    "TRADE_REJECTED": "TradeHub Fallout",
    "TRADE_ATTEMPTED_BY_USER": "TradeHub Fallout",
    "PLAYER_REPEATEDLY_SHOPPED": "TradeHub Fallout",
    "PLAYER_LOW_PRODUCTION": "Team Report",
    "PLAYER_REALDATA_DROP": "Team Report",
    "GOALIE_BAD_FORM": "Net Report",
    "LOW_CHARACTER_CONFLICT": "Locker Room Pulse",
    "LOSING_STREAK": "Team Report",
    "WINNING_STREAK": "Team Report",
    "CULPRIT_TRADED": "Locker Room Pulse",
    "PLAYER_TRADED": "League Insider",
    "PLAYER_SCRATCHED_BY_USER": "Team Report",
    "PLAYER_DEMOTED": "Team Report",
    "PLAYER_ROLE_REDUCED": "Team Report",
    "PLAYER_PROMOTED": "Team Report",
    "CONTRACT_DISPUTE": "Team Report",
    "CAPTAINCY_CHANGED": "Locker Room Pulse",
}

_LINEUP_FORWARD_RANK = {"f1": 1, "f2": 2, "f3": 3, "f4": 4}
_LINEUP_DEFENSE_RANK = {"d1": 1, "d2": 2, "d3": 3}
_LINEUP_GOALIE_SLOT_RANK = {"Starter": 1, "Backup": 2, "Third": 3}

_LOCKER_ROOM_TRIGGER_EVENTS = frozenset(
    {
        "PLAYER_SCRATCHED_BY_USER",
        "PLAYER_DEMOTED",
        "PLAYER_ROLE_REDUCED",
        "TRADE_REJECTED",
        "PLAYER_REPEATEDLY_SHOPPED",
        "LOSING_STREAK",
        "CONTRACT_DISPUTE",
        "CAPTAINCY_CHANGED",
    }
)

_CPU_EVENT_CAUSE_MAP: Dict[str, str] = {
    "locker_room_issue": "LOW_CHARACTER_CONFLICT",
    "team_conflict": "LOW_CHARACTER_CONFLICT",
    "legal_trouble": "LOW_CHARACTER_CONFLICT",
    "scandal": "LOW_CHARACTER_CONFLICT",
    "breakout": "PLAYER_LOW_PRODUCTION",
    "emergence": "PLAYER_LOW_PRODUCTION",
    "clutch_run": "WINNING_STREAK",
    "leader_emergence": "CAPTAINCY_CHANGED",
    "goalie_meltdown": "GOALIE_BAD_FORM",
}


def migrate_session_storyline_state(session: Any) -> None:
    """Default new fields for old saves."""
    if getattr(session, "decision_event_log", None) is None:
        session.decision_event_log = []
    if getattr(session, "active_cause_storylines", None) is None:
        session.active_cause_storylines = []
    if getattr(session, "story_arcs", None) is None:
        session.story_arcs = []
    if getattr(session, "social_posts", None) is None:
        session.social_posts = []
    if getattr(session, "player_narrative_memory", None) is None:
        session.player_narrative_memory = {}
    if getattr(session, "knowledge_graph", None) is None:
        session.knowledge_graph = []
    if getattr(session, "press_conference_queue", None) is None:
        session.press_conference_queue = []
    if getattr(session, "reddit_threads", None) is None:
        session.reddit_threads = []
    if getattr(session, "reddit_engagement_pulse", None) is None:
        session.reddit_engagement_pulse = []
    if getattr(session, "gm_burner_account", None) is None:
        session.gm_burner_account = {
            "handle": "",
            "created_day": 0,
            "posts": [],
            "suspicion_score": 0.0,
            "exposed": False,
        }
    if getattr(session, "gm_burner_investigation", None) is None:
        session.gm_burner_investigation = {}
    if getattr(session, "narrative_archive", None) is None:
        session.narrative_archive = []
    if getattr(session, "narrative_eras", None) is None:
        session.narrative_eras = []
    if getattr(session, "prospect_social_profiles", None) is None:
        session.prospect_social_profiles = {}
    if getattr(session, "agent_relationships", None) is None:
        session.agent_relationships = {}
    if getattr(session, "_narrative_sealed_seasons", None) is None:
        session._narrative_sealed_seasons = []
    if getattr(session, "_storyline_blocked_log", None) is None:
        session._storyline_blocked_log = []
    pending = list(getattr(session, "pending_decisions", None) or [])
    if pending:
        session.pending_decisions = [
            d
            for d in pending
            if isinstance(d, dict) and str(d.get("id") or "").strip()
        ]
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is not None:
        setattr(league, "_franchise_user_team_id", str(getattr(session, "user_team_id", "") or ""))
    stats_rev = int(getattr(session, "_stats_revision", 0) or 0)
    if _int_attr(session, "_storyline_migrate_stats_rev") != stats_rev:
        for tm in (getattr(session, "team_by_id", None) or {}).values():
            for pl in getattr(tm, "roster", None) or []:
                _ensure_player_storyline_state(pl)
        session._storyline_migrate_stats_rev = stats_rev


def _ensure_player_storyline_state(player: Any) -> Dict[str, Any]:
    st = getattr(player, "_franchise_storyline_state", None)
    if not isinstance(st, dict):
        st = {
            "trade_attempt_count": 0,
            "was_recently_shopped": False,
            "trade_rumor_heat": 0,
            "last_trade_rumor_day": -1,
            "last_trade_rumor_week": -1,
            "last_trade_rumor_season": -1,
            "last_trade_rumor_context": "",
            "last_trade_rumor_decay_week": -1,
            "gm_trust": 0.72,
            "morale_note": 0.0,
        }
        setattr(player, "_franchise_storyline_state", st)
    for k, default in (
        ("trade_attempt_count", 0),
        ("was_recently_shopped", False),
        ("trade_rumor_heat", 0),
        ("last_trade_rumor_day", -1),
        ("last_trade_rumor_week", -1),
        ("last_trade_rumor_season", -1),
        ("last_trade_rumor_context", ""),
        ("last_trade_rumor_decay_week", -1),
        ("gm_trust", 0.72),
    ):
        if k not in st:
            st[k] = default
    return st


def _ordinal(n: int) -> str:
    v = int(n or 0)
    mod100 = v % 100
    if 11 <= mod100 <= 13:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(v % 10, "th")
    return f"{v}{suf}"


def _trade_rumor_context_key(partner_id: str, verdict: str) -> str:
    return f"{str(partner_id or '')}:{str(verdict or '')}"


def _is_trade_rumor_cooldown_active(pst: Dict[str, Any], *, cur_day: int, season: int) -> bool:
    last_season = int(pst.get("last_trade_rumor_season") or -1)
    if last_season != season:
        return False
    if int(pst.get("last_trade_rumor_day") or -1) == cur_day:
        return True
    week = cur_day // 7
    return int(pst.get("last_trade_rumor_week") or -1) == week


def _classify_trade_rumor_verdict(evaluation: Dict[str, Any]) -> str:
    verdict = str(evaluation.get("verdict") or "").lower()
    reasons = " ".join(str(r or "").lower() for r in (evaluation.get("rejection_reasons") or []))
    if verdict in ("ntc_nmc_conflict", "player_unavailable", "asset_not_owned"):
        return "technical_no_fallout"
    if verdict in ("cap_illegal", "roster_illegal", "blocked"):
        if "slot" in reasons or "contract slot" in reasons:
            return "soft_blocked"
        return "soft_blocked"
    if verdict in ("rejected", "trade_value_too_low"):
        return "rejected"
    if "cap" in reasons or "roster" in reasons or "slot" in reasons or "clause" in reasons:
        return "soft_blocked"
    if "not found" in reasons or "does not own" in reasons or "unavailable" in reasons or "registry" in reasons:
        return "technical_no_fallout"
    return "rejected"


def _player_character_0_100(player: Any) -> int:
    c = getattr(player, "character", None)
    if c is not None:
        try:
            ci = int(c)
            if 20 <= ci <= 90:
                return ci
        except (TypeError, ValueError):
            pass
    tr = getattr(player, "traits", None)
    if tr is None:
        return 50
    blend = (
        0.22 * float(getattr(tr, "coachability", 0.5))
        + 0.20 * float(getattr(tr, "mental_toughness", 0.5))
        + 0.18 * float(getattr(tr, "work_ethic", 0.5))
        + 0.16 * float(getattr(tr, "leadership", 0.5))
        + 0.14 * float(getattr(tr, "competitiveness", 0.5))
        + 0.10 * (1.0 - float(getattr(tr, "volatility", 0.5)))
    )
    return int(round(_clamp(blend, 0.0, 1.0) * 100.0))


def record_decision_event(session: Any, event: Dict[str, Any]) -> str:
    migrate_session_storyline_state(session)
    eid = str(event.get("event_id") or event.get("id") or f"evt_{uuid.uuid4().hex[:12]}")
    row = dict(event)
    row["event_id"] = eid
    row.setdefault("date", str(getattr(session, "calendar_cursor", 0) or 0))
    log = list(getattr(session, "decision_event_log", None) or [])
    log.append(row)
    session.decision_event_log = log[-400:]
    return eid


def find_decision_event(session: Any, event_id: str) -> Optional[Dict[str, Any]]:
    eid = str(event_id or "")
    if not eid:
        return None
    for ev in reversed(list(getattr(session, "decision_event_log", None) or [])):
        if str(ev.get("event_id") or ev.get("id") or "") == eid:
            return ev
    return None


def _team_display(session: Any, tid: str) -> str:
    tm = (getattr(session, "team_by_id", None) or {}).get(str(tid))
    if tm is None:
        return str(tid)
    city = str(getattr(tm, "city", "") or "").strip()
    name = str(getattr(tm, "name", "") or "").strip()
    return f"{city} {name}".strip() or str(tid)


def _outgoing_user_players(session: Any, assets_by_team: Dict[str, Any]) -> List[Tuple[str, str, Any]]:
    utid = str(getattr(session, "user_team_id", "") or "")
    out: List[Tuple[str, str, Any]] = []
    for acq_tid, assets in (assets_by_team or {}).items():
        for raw in assets or []:
            if not isinstance(raw, dict):
                continue
            if str(raw.get("type") or "").lower() != "player":
                continue
            src = str(raw.get("team") or "")
            if src != utid:
                continue
            pid = str(raw.get("id") or "")
            pl = _player_from_roster(session, pid)
            if pl is not None:
                pname = str(getattr(pl, "name", "") or "Player")
                out.append((pid, pname, pl))
    return out








def should_block_random_storyline_for_user(
    row: Dict[str, Any],
    session: Any,
    *,
    user_team_id: str,
) -> bool:
    """Return True if a random engine storyline must not apply to the user team.

    Equal rules for legal/conduct: real legal_crime / legal_trouble rows are allowed
    so GM decisions and the conduct state machine can fire for the user team.
    Still block fake text markers and uncaused trade-rumour spam.
    """
    tid = str(row.get("team_id") or "")
    if not user_team_id or tid != user_team_id:
        return False
    if str(row.get("cause_type") or row.get("cause_event_id") or ""):
        return False
    pool = str(row.get("pool") or "").lower()
    et = str(row.get("event_type") or "").lower()
    # Allow legal / conduct generation for the user team (equal rules).
    if pool == "legal_crime" or et in ("legal_trouble",):
        return False
    text = str(row.get("storyline_text") or row.get("storyline") or "").lower()
    # Caused trade demands / registered arcs are allowed through.
    if str(row.get("cause_type") or "") in (
        "TRADE_DEMAND",
        "PLAYER_TRADE_DEMAND",
        "LOW_CHARACTER_CONFLICT",
        "LOSING_STREAK",
        "PLAYER_LOW_PRODUCTION",
    ):
        return False
    # Still block uncaused locker/scandal spam and fake markers.
    if et in ("scandal", "locker_room_issue", "team_conflict"):
        return True
    for marker in _FAKE_STORYLINE_TEXT_MARKERS:
        if marker in text:
            return True
    # Block only uncaused rumor-style text; real TRADE_DEMAND rows carry cause_type.
    if any(k in text for k in ("trade rumor", "shopped")) and not str(row.get("cause_type") or ""):
        return True
    return False


def log_blocked_storyline(session: Any, row: Dict[str, Any], reason: str) -> None:
    migrate_session_storyline_state(session)
    pname = str(row.get("player_name") or "Player")
    et = str(row.get("event_type") or "storyline")
    msg = f"Blocked storyline: {et} for user player {pname} because {reason}."
    log = list(getattr(session, "_storyline_blocked_log", None) or [])
    log.append({"message": msg, "player": pname, "event_type": et, "reason": reason})
    session._storyline_blocked_log = log[-80:]
    if _DEV:
        _log.warning(msg)


def validate_storyline_before_effects(session: Any, storyline: Dict[str, Any]) -> bool:
    """Backend safeguard — negative user-team effects require a registered cause."""
    migrate_session_storyline_state(session)
    utid = str(getattr(session, "user_team_id", "") or "")
    tid = str(storyline.get("team_id") or "")
    cause_type = str(storyline.get("cause_type") or "")
    cause_event_id = str(storyline.get("cause_event_id") or "")
    tone = str(storyline.get("tone") or "").lower()
    is_negative = tone == "negative" or float((storyline.get("effects") or {}).get("player_morale", 0) or 0) < 0

    if tid == utid and is_negative:
        if not cause_type or cause_type not in STORYLINE_CAUSE_TYPES:
            log_blocked_storyline(session, storyline, f"invalid or missing cause_type ({cause_type or 'none'})")
            return False
        if not cause_event_id and cause_type not in (
            "PLAYER_LOW_PRODUCTION",
            "PLAYER_REALDATA_DROP",
            "GOALIE_BAD_FORM",
            "LOSING_STREAK",
            "WINNING_STREAK",
        ):
            log_blocked_storyline(session, storyline, "no cause_event_id")
            return False
        if cause_event_id and find_decision_event(session, cause_event_id) is None:
            if not str(storyline.get("stable_key") or "").startswith(
                ("star_underperforming|", "goalie_meltdown|", "cold_streak|", "losing_skid|")
            ):
                log_blocked_storyline(session, storyline, f"cause_event_id {cause_event_id} not in decision log")
                return False
    pid = str(storyline.get("player_id") or "")
    if pid and _player_from_roster(session, pid) is None and tid == utid:
        log_blocked_storyline(session, storyline, "player not on roster")
        return False
    return True


def _emit_cause_storyline(session: Any, sl: Dict[str, Any]) -> None:
    from app.sim_engine.franchise.state import _record_storyline  # noqa: WPS433
    from app.sim_engine.franchise.storyline_conduct import (  # noqa: WPS433
        apply_storyline_ovr_nudge,
        apply_temporary_ovr_modifier,
        build_impact_storyline_fields,
    )

    if not validate_storyline_before_effects(session, sl):
        return

    tid = str(sl.get("team_id") or "")
    pid = str(sl.get("player_id") or "")
    pl = _player_from_roster(session, pid) if pid else None
    sid = str(sl.get("storyline_id") or sl.get("id") or "")

    conduct_fields: Dict[str, Any] = {}
    if pl is not None and int(sl.get("ovr_modifier") or 0) != 0:
        ctype = str(sl.get("cause_type") or "")
        amt = int(sl.get("ovr_modifier") or 0)
        reason = str(sl.get("cause") or sl.get("user_visible_explanation") or "")[:120]
        if amt < 0:
            meta = apply_temporary_ovr_modifier(
                pl,
                source=ctype or "CAUSE_STORYLINE",
                amount=amt,
                reason=reason,
                duration_games=int(sl.get("ovr_modifier_games") or 6),
                storyline_id=sid,
                cause_type=ctype,
                cause_event_id=str(sl.get("cause_event_id") or ""),
                modifier_type="storyline_readiness",
            )
        else:
            meta = apply_storyline_ovr_nudge(
                pl,
                amount=amt,
                storyline_id=sid,
                cause_type=ctype,
                cause_event_id=str(sl.get("cause_event_id") or ""),
                reason=reason,
            )
        conduct_fields = build_impact_storyline_fields(meta)
        sl.update(conduct_fields)

    _apply_storyline_effects(session, tid, pid, dict(sl.get("effects") or {}))
    _record_storyline(session, sl)

    active = list(getattr(session, "active_cause_storylines", None) or [])
    active.append(
        {
            "storyline_id": sid,
            "cause_type": sl.get("cause_type"),
            "cause_event_id": sl.get("cause_event_id"),
            "culprit_player_id": sl.get("culprit_player_id") or pid,
            "affected_player_ids": list(sl.get("affected_player_ids") or []),
            "team_id": tid,
            "active_effects": dict(sl.get("effects") or {}),
            "resolution_condition": sl.get("resolution_condition"),
            "resolved": False,
        }
    )
    session.active_cause_storylines = active[-60:]

    _ensure_session_event_lists(session)
    cur = int(sl.get("calendar_day") or getattr(session, "calendar_cursor", 0) or 0)
    iso = str(sl.get("calendar_iso") or "")
    # Team stories have no player: they printed as "Player: 8-game win streak".
    pname = str(sl.get("player_name") or sl.get("team_name") or "").strip()
    extra = dict(conduct_fields)
    extra.update(
        {
            "cause_type": sl.get("cause_type"),
            "cause_event_id": sl.get("cause_event_id"),
            "culprit_player_id": sl.get("culprit_player_id"),
            "source_label": sl.get("source_label"),
        }
    )
    tail = ""
    if conduct_fields.get("overall_delta"):
        tail = f" · {conduct_fields.get('effect_summary') or ''}"
    elif sl.get("effect_summary"):
        # What it actually does: "Team morale +2, Fan confidence +3".
        tail = f" · {sl.get('effect_summary')}"
    body = str(sl.get("description") or sl.get("short_summary") or "").strip()
    # Don't repeat the name ("Easton Cowan: Easton Cowan (21) is producing...").
    if pname and pname.lower() not in body.lower():
        body = f"{pname}: {body}"
    session.notifications.append(
        {
            "id": f"notif:{sid}",
            "type": "storyline",
            "priority": str(sl.get("priority") or "MEDIUM"),
            "title": str(sl.get("headline") or "")[:100],
            "text": f"{body}{tail}",
            "date": iso or cur,
            "calendar_day": cur,
            "calendar_iso": iso,
            "team_id": tid,
            "player_id": pid,
            "source": str(sl.get("source") or "cause_storyline_engine"),
            **{k: v for k, v in extra.items() if k not in ("id",)},
        }
    )
    quiet_lineup = str(sl.get("type") or "") == "lineup_fallout" and not sl.get("requires_action")
    if tid == str(getattr(session, "user_team_id", "") or "") and not quiet_lineup:
        session.pending_ui_popups.append(
            {
                "id": sid,
                "kind": "storyline",
                "storyline_id": sid,
                "title": str(sl.get("source_label") or "Team Report"),
                "headline": str(sl.get("headline") or ""),
                "summary": str(sl.get("description") or ""),
                "description": str(sl.get("description") or ""),
                "cause": str(sl.get("cause") or ""),
                "cause_type": sl.get("cause_type"),
                "culprit_player_id": sl.get("culprit_player_id"),
                "culprit_player_name": str(sl.get("player_name") or ""),
                "affected_players": sl.get("affected_player_ids") or [],
                "recovery_conditions": sl.get("recovery_conditions") or [],
                "team_id": tid,
                "player_id": pid,
                "player_name": str(sl.get("player_name") or ""),
                "calendar_day": cur,
                "calendar_iso": iso,
                "source_label": sl.get("source_label"),
                "presentation_type": "trade_fallout" if "trade" in str(sl.get("category") or "") else "team_story",
                "theme": "warning",
                "requires_decision": bool(sl.get("requires_action")),
                "choices": sl.get("action_options") or [],
                **conduct_fields,
            }
        )

    if sl.get("requires_action") and sl.get("action_options"):
        _enqueue_decision(session, sl)


def _line_rank_from_slot(group: str, line_id: str, slot: str, index: Optional[int] = None) -> int:
    lid = str(line_id or "").lower()
    if group == "forwards":
        if lid in _LINEUP_FORWARD_RANK:
            return int(_LINEUP_FORWARD_RANK[lid])
        if index is not None:
            return min(4, int(index) + 1)
        return 4
    if group == "defense":
        if lid in _LINEUP_DEFENSE_RANK:
            return int(_LINEUP_DEFENSE_RANK[lid])
        if index is not None:
            return min(3, int(index) + 1)
        return 3
    if group == "goalies":
        table = {str(k).lower(): v for k, v in _LINEUP_GOALIE_SLOT_RANK.items()}
        return int(table.get(str(slot or "").lower(), 3))
    return 5


def _parse_lineup_role_ranks(lines: Any) -> Dict[str, int]:
    """Map player_id -> lineup rank (1 = top line / starter)."""
    return {pid: rank for pid, (rank, _group) in _parse_lineup_role_detail(lines).items()}


def _parse_lineup_role_detail(lines: Any) -> Dict[str, Tuple[int, str]]:
    """Map player_id -> (1-based rank, group)."""
    out: Dict[str, Tuple[int, str]] = {}
    if not isinstance(lines, dict):
        return out
    for group in ("forwards", "defense", "goalies"):
        for index, line in enumerate(lines.get(group) or []):
            if not isinstance(line, dict):
                continue
            line_id = str(line.get("id") or "")
            for slot, pid in (line.get("slots") or {}).items():
                spid = str(pid or "")
                if spid:
                    out[spid] = (_line_rank_from_slot(group, line_id, str(slot), index), group)
    return out


def _player_games_played(player: Any) -> int:
    ss = getattr(player, "season_stats", None) or {}
    row: Any = ss if isinstance(ss, dict) else {}
    if isinstance(ss, dict) and "gp" not in ss and "games" not in ss:
        nested = [v for v in ss.values() if isinstance(v, dict)]
        if nested:
            try:
                row = max(nested, key=lambda item: int(item.get("season", 0) or 0))
            except (TypeError, ValueError):
                row = nested[-1]
    try:
        return int((row or {}).get("gp") or (row or {}).get("games") or getattr(player, "gp", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _stamp_sheet_ranks(session: Any, detail: Dict[str, Tuple[int, str]]) -> None:
    """Write the saved sheet onto the player as a 0-based rank. Defence uses its own field."""
    for pid, (rank, group) in detail.items():
        player = _player_from_roster(session, pid)
        if player is None or group == "goalies":
            continue
        zero = max(0, int(rank) - 1)
        field = "_deployed_pair_rank" if group == "defense" else "_deployed_line_rank"
        try:
            setattr(player, field, zero)
            key = f"{group}:{zero}"
            if getattr(player, "_line_sheet_key", None) != key:
                setattr(player, "_line_sheet_gp_at_assign", _player_games_played(player))
                setattr(player, "_line_sheet_key", key)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


def _previous_ranks_from_last_game(session: Any, team_id: str) -> Dict[str, int]:
    """1-based rank from the last game played. Roster order is not a line."""
    out: Dict[str, int] = {}
    team = (getattr(session, "team_by_id", None) or {}).get(team_id)
    for player in getattr(team, "roster", None) or []:
        if getattr(player, "retired", False):
            continue
        pid = str(getattr(player, "id", "") or "")
        if not pid:
            continue
        pos = str(
            getattr(getattr(getattr(player, "identity", None), "position", None), "value", None)
            or getattr(player, "position", "")
            or ""
        ).upper()
        if pos == "G":
            raw = None
        elif pos in ("D", "LD", "RD"):
            raw = getattr(player, "_gm_game_pair_idx", None)
            if raw is None:
                raw = getattr(player, "_deployed_pair_rank", None)
        else:
            raw = getattr(player, "_gm_game_line_idx", None)
            if raw is None:
                raw = getattr(player, "_deployed_line_rank", None)
        if raw is None:
            continue
        try:
            out[pid] = int(raw) + 1
        except (TypeError, ValueError):
            continue
    return out


def _lineup_calendar_meta(session: Any) -> Tuple[int, str]:
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    iso = ""
    cal = getattr(session, "nhl_calendar", None) or []
    if 0 <= cur < len(cal):
        iso = str(cal[cur].get("iso") or "")
    return cur, iso


def _active_arc_for_event(session: Any, cause_event_id: str) -> bool:
    eid = str(cause_event_id or "")
    if not eid:
        return False
    for arc in getattr(session, "active_cause_storylines", None) or []:
        if str(arc.get("cause_event_id") or "") == eid and not arc.get("resolved"):
            return True
    return False


def _build_lineup_fallout_storyline(
    session: Any,
    *,
    player: Any,
    player_id: str,
    player_name: str,
    team_id: str,
    cause_type: str,
    cause_event_id: str,
    prev_rank: Optional[int],
    new_rank: Optional[int],
    calendar_iso: str,
    cur_day: int,
    tol: float = 0.0,
    standing: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    tname = _team_display(session, team_id)
    char = _player_character_0_100(player)
    stable_key = f"{cause_type}|{player_id}|{cause_event_id}"

    if cause_type == "PLAYER_SCRATCHED_BY_USER":
        headline = f"{player_name} scratched — room watching GM's message"
        body = (
            f"{tname} left {player_name} out of the active lineup. "
            f"Teammates are reading into whether this is accountability or punishment."
        )
        effects = {"player_morale": -6 if char < 50 else -3, "room_tension": 3}
        ovr_mod = 2 if char < 45 else 1
        severity = "major" if char < 40 else "minor"
    elif cause_type == "PLAYER_DEMOTED":
        headline = f"{player_name} demoted in lineup shuffle"
        body = (
            f"{player_name} dropped from a top role (line {prev_rank}) to line {new_rank}. "
            f"The camp is watching how {player_name} handles reduced responsibility."
        )
        effects = {"player_morale": -8 if char < 50 else -4, "room_tension": 2, "coach_trust": -2}
        ovr_mod = 3 if char < 45 else 2
        severity = "major" if char < 40 else "mid"
    elif cause_type == "PLAYER_ROLE_REDUCED":
        headline = f"{player_name}'s role trimmed on {tname} depth chart"
        body = (
            f"{player_name} moved down one line (from {prev_rank} to {new_rank}). "
            f"Not a benching, but the usage change is being noticed."
        )
        effects = {"player_morale": -4 if char < 55 else -2}
        ovr_mod = 1
        severity = "minor"
    elif cause_type == "PLAYER_PROMOTED":
        headline = f"{player_name} earns bigger role in lineup"
        body = f"{player_name} promoted from line {prev_rank} to line {new_rank} — confidence building."
        effects = {"player_morale": 4, "player_confidence": 3, "development_confidence": 2}
        try:
            jump = max(1, int(prev_rank or 1) - int(new_rank or 1))
        except (TypeError, ValueError):
            jump = 1
        # Stored below as a positive modifier. A trimmed role already applies a negative one.
        ovr_mod = -min(2, jump)
        severity = "minor"
    else:
        return None

    _FALLOUT = ("PLAYER_SCRATCHED_BY_USER", "PLAYER_DEMOTED", "PLAYER_ROLE_REDUCED")
    if cause_type == "PLAYER_SCRATCHED_BY_USER":
        # Sitting a 13th forward / 7th D is routine, not news. Only a regular who earned a
        # lineup spot (or a real name) makes it a story, and at most once a month each.
        try:
            earned_spot = bool(standing and not standing.get("extra") and int(standing.get("rank") or 9) <= 3)
        except (TypeError, ValueError):
            earned_spot = False
        try:
            big_name = _player_ovr99(player) >= 82
        except Exception:
            big_name = False
        if not (earned_spot or big_name):
            return None
        try:
            last_s = getattr(player, "_scratch_story_last_day", None)
            if last_s is not None and 0 <= int(cur_day) - int(last_s) < 30:
                return None
            setattr(player, "_scratch_story_last_day", int(cur_day))
        except (TypeError, ValueError, AttributeError):
            pass
    if cause_type in _FALLOUT:
        try:
            last_day = getattr(player, "_lineup_fallout_last_day", None)
            if last_day is not None and 0 <= int(cur_day) - int(last_day) <= 10:
                return None
        except (TypeError, ValueError):
            pass
        try:
            tol_f = float(tol or 0.0)
        except (TypeError, ValueError):
            tol_f = 0.0
        if tol_f >= 0.45:
            return None
        earned_top = bool(
            standing
            and not standing.get("extra")
            and int(standing.get("rank") or 9) <= 2
        )
        scale = 1.0 - tol_f
        scaled: Dict[str, Any] = {}
        for key, val in effects.items():
            if key in ("player_morale", "coach_trust", "room_tension") and isinstance(val, (int, float)) and float(val) < 0:
                scaled_val = round(float(val) * scale, 1)
                if scaled_val != 0:
                    scaled[key] = scaled_val
            else:
                scaled[key] = val
        effects = scaled
        allow_ovr = earned_top and tol_f < 0.35
        if cause_type == "PLAYER_DEMOTED" and standing and tol_f < 0.35:
            try:
                earned_rank = int(standing.get("rank") or 9)
                if new_rank is not None and int(new_rank) >= earned_rank + 2:
                    allow_ovr = True
            except (TypeError, ValueError):
                pass
        if not allow_ovr:
            ovr_mod = 0
        try:
            from app.sim_engine.franchise.storyline_conduct import _ensure_modifiers

            for mod in _ensure_modifiers(player):
                if mod.get("resolved"):
                    continue
                if str(mod.get("cause_type") or "") in _FALLOUT:
                    ovr_mod = 0
                    break
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            setattr(player, "_lineup_fallout_last_day", int(cur_day))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        from app.sim_engine.franchise.storyline_conduct import get_effective_ovr_display

        shown_ovr = int(get_effective_ovr_display(player))
    except Exception:
        shown_ovr = None
    try:
        from app.sim_engine.progression.potential import read_player_potential99

        shown_pot = int(round(float(read_player_potential99(player) or 0))) or None
    except Exception:
        shown_pot = None
    tone = "positive" if cause_type == "PLAYER_PROMOTED" else "negative"
    return {
        "id": _storyline_id(stable_key),
        "storyline_id": _storyline_id(stable_key),
        "stable_key": stable_key,
        "type": "lineup_fallout",
        "category": "lineup",
        "cause_type": cause_type,
        "cause_event_id": cause_event_id,
        "culprit_player_id": player_id if tone == "negative" else "",
        "player_id": player_id,
        "player_name": player_name,
        "affected_player_ids": [player_id],
        "team_id": team_id,
        "team_name": tname,
        "severity": severity,
        "priority": "MEDIUM" if severity == "minor" else "HIGH",
        "tone": tone,
        "headline": headline,
        "title": headline,
        "description": body,
        "short_summary": body[:160],
        "summary": body,
        "cause": f"User saved lineup changes affecting {player_name} ({cause_type.replace('_', ' ').lower()}).",
        "user_visible_explanation": body,
        "calendar_iso": calendar_iso,
        "calendar_day": cur_day,
        "date": calendar_iso or cur_day,
        "source": _SOURCE_LABEL_BY_CAUSE.get(cause_type, "Team Report"),
        "source_label": _SOURCE_LABEL_BY_CAUSE.get(cause_type, "Team Report"),
        "effects": effects,
        "player_overall": shown_ovr,
        "player_potential": shown_pot,
        "ovr_modifier": -int(ovr_mod) if ovr_mod else 0,
        "ovr_modifier_games": 6 if ovr_mod else 0,
        "recovery_conditions": ["Restore prior role", "Win games together", "Meet with player privately"],
        "resolution_condition": "role_restored_or_time",
        "status": "active",
        "resolved": False,
        "requires_action": (
            int(ovr_mod) > 0
            if cause_type in ("PLAYER_SCRATCHED_BY_USER", "PLAYER_DEMOTED", "PLAYER_ROLE_REDUCED")
            else cause_type in ("PLAYER_SCRATCHED_BY_USER", "PLAYER_DEMOTED") and char < 45
        ),
        "action_options": (
            [
                {"id": "restore_role", "label": "Restore prior role", "effects": {"player_morale": 4, "room_tension": -2}, "effect_summary": "Promise: give him a bigger role within 6 games", "promise": {"type": "role_opportunity", "due_games": 6, "description": "Restore his role.", "success_readiness": 0.5, "failure_readiness": -2.0}},
                {"id": "meet_player", "label": "Meet with player privately", "effects": {"player_morale": 3, "gm_trust": 2}},
            ]
            if cause_type in ("PLAYER_SCRATCHED_BY_USER", "PLAYER_DEMOTED")
            else []
        ),
    }


def record_lineup_save_decisions(
    session: Any,
    *,
    new_lines: Any,
    unit_type: str = "even_strength",
    previous_lines: Any = None,
) -> List[Dict[str, Any]]:
    """Compare saved lineup to prior state; log decision events and emit fallout storylines."""
    migrate_session_storyline_state(session)
    utid = str(getattr(session, "user_team_id", "") or "")
    if not utid or unit_type != "even_strength":
        return []
    if not isinstance(new_lines, dict):
        return []

    new_detail = _parse_lineup_role_detail(new_lines)
    new_ranks = {pid: rank for pid, (rank, _group) in new_detail.items()}
    prev_ranks = _parse_lineup_role_ranks(previous_lines) if previous_lines else {}
    # No saved sheet yet: the last game is the old line. Read it before the new
    # sheet overwrites the stored rank. Roster order is not a line, and with no
    # game played there is nothing to call a drop.
    if not prev_ranks:
        prev_ranks = _previous_ranks_from_last_game(session, utid)
    _stamp_sheet_ranks(session, new_detail)
    if str(getattr(session, "phase", "") or "") in ("offseason", "post_cup"):
        return []  # nobody lost ice time: there are no games

    cur_day, iso = _lineup_calendar_meta(session)
    generated: List[Dict[str, Any]] = []
    user_team = (getattr(session, "team_by_id", None) or {}).get(utid)
    roster_ids = {
        str(getattr(p, "id", "") or "")
        for p in (getattr(user_team, "roster", None) or [])
        if str(getattr(p, "id", "") or "")
    }

    for pid in roster_ids:
        if pid not in prev_ranks and pid not in new_ranks:
            continue
        prev_rank = prev_ranks.get(pid)
        new_rank = new_ranks.get(pid)
        pl = _player_from_roster(session, pid)
        if pl is None:
            continue
        pname = str(getattr(pl, "name", "") or "Player")

        event_type = ""
        if prev_rank is not None and new_rank is None:
            event_type = "PLAYER_SCRATCHED_BY_USER"
            try:
                setattr(pl, "_recently_scratched", True)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        elif prev_rank is not None and new_rank is not None:
            delta = int(new_rank) - int(prev_rank)
            if delta >= 2:
                event_type = "PLAYER_DEMOTED"
            elif delta == 1:
                event_type = "PLAYER_ROLE_REDUCED"
            elif delta <= -1:
                event_type = "PLAYER_PROMOTED"
            if new_rank is not None:
                try:
                    setattr(pl, "_recently_scratched", False)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)

        if not event_type:
            continue

        eid = record_decision_event(
            session,
            {
                "event_type": event_type,
                "date": iso or cur_day,
                "calendar_day": cur_day,
                "team_id": utid,
                "player_ids": [pid],
                "player_id": pid,
                "player_name": pname,
                "prev_line_rank": prev_rank,
                "new_line_rank": new_rank,
                "unit_type": unit_type,
                "severity": "medium" if event_type in ("PLAYER_DEMOTED", "PLAYER_SCRATCHED_BY_USER") else "low",
            },
        )

        if _active_arc_for_event(session, eid):
            continue

        tol = 0.0
        standing = None
        try:
            from app.sim_engine.franchise.role_acceptance import scratch_tolerance
            from app.sim_engine.franchise.trade_stability_engine import deserved_depth_standing

            if user_team is not None:
                tol = float(scratch_tolerance(pl, user_team, session) or 0.0)
                standing = deserved_depth_standing(pl, user_team)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
            tol = 0.0
            standing = None

        sl = _build_lineup_fallout_storyline(
            session,
            player=pl,
            player_id=pid,
            player_name=pname,
            team_id=utid,
            cause_type=event_type,
            cause_event_id=eid,
            prev_rank=prev_rank,
            new_rank=new_rank,
            calendar_iso=iso,
            cur_day=cur_day,
            tol=tol,
            standing=standing,
        )
        if sl:
            generated.append(sl)
            _emit_cause_storyline(session, sl)

    return generated


def _build_locker_room_conflict_storyline(
    session: Any,
    *,
    culprit: Any,
    culprit_id: str,
    culprit_name: str,
    team_id: str,
    trigger_event: Dict[str, Any],
    cause_event_id: str,
    calendar_iso: str,
    cur_day: int,
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    char = _player_character_0_100(culprit)
    if char >= 55:
        return None
    trigger_type = str(trigger_event.get("event_type") or "")
    tname = _team_display(session, team_id)
    stable_key = f"LOW_CHARACTER_CONFLICT|{culprit_id}|{cause_event_id}"

    trigger_labels = {
        "PLAYER_SCRATCHED_BY_USER": "being scratched from the lineup",
        "PLAYER_DEMOTED": "a lineup demotion",
        "PLAYER_ROLE_REDUCED": "reduced ice-time responsibility",
        "TRADE_REJECTED": f"failed trade talks involving {culprit_name}",
        "PLAYER_REPEATEDLY_SHOPPED": f"repeated trade rumors around {culprit_name}",
        "LOSING_STREAK": "the team's losing stretch",
        "CONTRACT_DISPUTE": "contract frustration",
        "CAPTAINCY_CHANGED": "leadership changes in the room",
    }
    trigger_text = trigger_labels.get(trigger_type, "recent team friction")

    headline = f"Locker room tension rises around {culprit_name}"
    body = (
        f"Sources around {tname} say {culprit_name} has become a distraction after {trigger_text}. "
        f"Teammates are growing tired of the negative energy, and coaches are monitoring the situation."
    )
    morale_drop = 6 + min(8, (55 - char) // 4)
    effects = {
        "player_morale": -float(morale_drop),
        "room_tension": float(4 + min(6, (55 - char) // 5)),
        "team_morale": -3.0,
        "coach_trust": -2.0,
    }
    if trigger_type in ("TRADE_REJECTED", "PLAYER_REPEATEDLY_SHOPPED"):
        effects["gm_trust"] = -float(4 + min(6, morale_drop // 2))

    return {
        "id": _storyline_id(stable_key),
        "storyline_id": _storyline_id(stable_key),
        "stable_key": stable_key,
        "type": "locker_room_conflict",
        "category": "team",
        "cause_type": "LOW_CHARACTER_CONFLICT",
        "cause_event_id": cause_event_id,
        "culprit_player_id": culprit_id,
        "player_id": culprit_id,
        "player_name": culprit_name,
        "affected_player_ids": [culprit_id],
        "team_id": team_id,
        "team_name": tname,
        "severity": "major" if char < 35 else "mid",
        "priority": "HIGH" if char < 35 else "MEDIUM",
        "tone": "negative",
        "headline": headline,
        "title": headline,
        "description": body,
        "short_summary": body[:160],
        "summary": body,
        "cause": f"Low-character player reacting to {trigger_text}.",
        "user_visible_explanation": body,
        "calendar_iso": calendar_iso,
        "calendar_day": cur_day,
        "date": calendar_iso or cur_day,
        "source": "Locker Room Pulse",
        "source_label": "Locker Room Pulse",
        "effects": effects,
        "ovr_modifier": -int(2 + min(4, (55 - char) // 8)),
        "ovr_modifier_games": 10,
        "recovery_conditions": [
            "Trade culprit",
            "Restore role",
            "Win games together",
            "Team leadership intervention",
        ],
        "resolution_condition": "culprit_traded_or_attempts_reset",
        "status": "active",
        "resolved": False,
        "requires_action": char < 40,
        "action_options": [
            {"id": "meet_player", "label": "Meet with player privately", "effects": {"player_morale": 3}},
            {"id": "open_tradehub", "label": "Explore trade market", "effects": {"trade_market_heat": 2}},
            {"id": "restore_role", "label": "Restore prominent role", "effects": {"player_morale": 4, "room_tension": -3}, "effect_summary": "Promise: give him a bigger role within 6 games", "promise": {"type": "role_opportunity", "due_games": 6, "description": "Restore his role.", "success_readiness": 0.5, "failure_readiness": -2.0}},
        ],
    }


def _maybe_record_losing_streak_event(session: Any, team_id: str, cur_day: int, iso: str) -> None:
    if not team_id:
        return
    w, l, o, _ = _team_record(session, team_id)
    gp = w + l + o
    if gp < TEAM_GP_MIN or l < 4 or w > 2:
        return
    stable = f"losing_skid_evt|{team_id}|{cur_day // 7}"
    for ev in reversed(list(getattr(session, "decision_event_log", None) or [])):
        if str(ev.get("event_type") or "") == "LOSING_STREAK" and str(ev.get("team_id") or "") == team_id:
            try:
                if int(ev.get("calendar_day") or 0) >= cur_day - 5:
                    return
            except (TypeError, ValueError):
                pass
    record_decision_event(
        session,
        {
            "event_type": "LOSING_STREAK",
            "event_id": stable,
            "date": iso or cur_day,
            "calendar_day": cur_day,
            "team_id": team_id,
            "severity": "medium",
            "losses": l,
            "wins": w,
        },
    )


def _process_locker_room_triggers(
    session: Any,
    rng: random.Random,
    cur_day: int,
    iso: str,
    utid: str,
) -> int:
    """Turn recent decision events into low-character locker room conflicts."""
    if not utid:
        return 0
    spawned = 0
    recent = list(getattr(session, "decision_event_log", None) or [])[-40:]
    for ev in reversed(recent):
        evt = str(ev.get("event_type") or "")
        if evt not in _LOCKER_ROOM_TRIGGER_EVENTS:
            continue
        tid = str(ev.get("team_id") or utid)
        if tid != utid:
            continue
        try:
            ev_day = int(ev.get("calendar_day") or ev.get("date") or 0)
        except (TypeError, ValueError):
            ev_day = 0
        if cur_day - ev_day > 3:
            continue
        eid = str(ev.get("event_id") or ev.get("id") or "")
        if not eid or _active_arc_for_event(session, eid):
            continue
        if ev.get("_locker_room_spawned"):
            continue

        pid = str(ev.get("player_id") or "")
        if not pid:
            pids = ev.get("player_ids") or []
            pid = str(pids[0]) if pids else ""
        pl = _player_from_roster(session, pid) if pid else None
        if pl is None and evt != "LOSING_STREAK":
            continue

        if evt == "LOSING_STREAK":
            tm = (getattr(session, "team_by_id", None) or {}).get(utid)
            candidates = []
            for p in (getattr(tm, "roster", None) or []):
                if getattr(p, "retired", False):
                    continue
                cid = str(getattr(p, "id", "") or "")
                if cid and _player_character_0_100(p) < 50:
                    candidates.append(p)
            if not candidates:
                continue
            pl = candidates[rng.randint(0, len(candidates) - 1)]
            pid = str(getattr(pl, "id", "") or "")

        char = _player_character_0_100(pl)
        if char >= 55:
            continue
        roll = 0.55 if char < 40 else 0.35 if char < 50 else 0.18
        if evt in ("PLAYER_SCRATCHED_BY_USER", "PLAYER_ROLE_REDUCED", "PLAYER_DEMOTED"):
            try:
                from app.sim_engine.franchise.role_acceptance import cached_scratch_tolerance

                scratch_tol = cached_scratch_tolerance(pl)
            except Exception:
                scratch_tol = 0.0
            if scratch_tol >= 0.5:
                continue
            roll *= (1.0 - scratch_tol)
        if rng.random() > roll:
            continue

        pname = str(getattr(pl, "name", "") or "Player")
        sl = _build_locker_room_conflict_storyline(
            session,
            culprit=pl,
            culprit_id=pid,
            culprit_name=pname,
            team_id=utid,
            trigger_event=ev,
            cause_event_id=eid,
            calendar_iso=iso,
            cur_day=cur_day,
            rng=rng,
        )
        if not sl:
            continue
        ev["_locker_room_spawned"] = True
        _emit_cause_storyline(session, sl)
        spawned += 1
        if spawned >= 1:
            break
    return spawned


def ensure_cpu_storyline_cause(session: Any, row: Dict[str, Any], team_id: str) -> Dict[str, Any]:
    """Attach cause metadata and log a decision event for CPU negative storylines."""
    migrate_session_storyline_state(session)
    out = dict(row)
    if str(out.get("cause_type") or ""):
        return out
    et = str(out.get("event_type") or "").lower()
    pol = str(out.get("storyline_polarity") or "negative").lower()
    if pol == "positive":
        return out
    cause_type = _CPU_EVENT_CAUSE_MAP.get(et, "")
    if not cause_type:
        return out
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    pid = str(out.get("player_id") or "")
    pname = str(out.get("player_name") or "Player")
    eid = record_decision_event(
        session,
        {
            "event_type": cause_type,
            "team_id": str(team_id),
            "player_id": pid,
            "player_ids": [pid] if pid else [],
            "player_name": pname,
            "cpu_narrative": True,
            "source_event_type": et,
            "calendar_day": cur,
            "severity": str(out.get("arc_tier") or "minor"),
        },
    )
    out["cause_type"] = cause_type
    out["cause_event_id"] = eid
    out["culprit_player_id"] = pid
    return out


def _ensure_session_event_lists(session: Any) -> None:
    if getattr(session, "notifications", None) is None:
        session.notifications = []
    if getattr(session, "pending_ui_popups", None) is None:
        session.pending_ui_popups = []


def resolve_culprit_traded_storylines(session: Any, moved_players: List[Dict[str, Any]]) -> None:
    """When a conflict culprit is traded away, resolve storyline and heal the room."""
    migrate_session_storyline_state(session)
    utid = str(getattr(session, "user_team_id", "") or "")
    traded_ids = {str(m.get("asset_id") or m.get("player_id") or "") for m in moved_players if str(m.get("asset_id") or m.get("player_id") or "")}
    traded_names = {str(m.get("player_name") or "") for m in moved_players if m.get("player_name")}
    active = list(getattr(session, "active_cause_storylines", None) or [])

    from app.sim_engine.franchise.state import _record_storyline  # noqa: WPS433
    from app.sim_engine.franchise.storyline_conduct import (  # noqa: WPS433
        clear_trade_fallout_modifiers,
        resolve_modifiers_for_storyline,
    )

    for pid in traded_ids:
        pl = _player_from_roster(session, pid)
        if pl is None:
            continue
        clear_trade_fallout_modifiers(pl)
        pst = _ensure_player_storyline_state(pl)
        pst["was_recently_shopped"] = False
        pst["trade_rumor_heat"] = 0
        pst["trade_attempt_count"] = 0
        pst["last_trade_rumor_day"] = -1
        pst["last_trade_rumor_week"] = -1
        pst["last_trade_rumor_context"] = ""

    if not active:
        return

    remaining: List[Dict[str, Any]] = []
    for arc in active:
        culprit = str(arc.get("culprit_player_id") or "")
        cause_type = str(arc.get("cause_type") or "")
        if culprit not in traded_ids:
            remaining.append(arc)
            continue
        sid = str(arc.get("storyline_id") or "")
        pl = _player_from_roster(session, culprit)
        pname = str(getattr(pl, "name", "") if pl else "") or next(iter(traded_names), "Player")
        if pl is not None:
            resolve_modifiers_for_storyline(pl, sid)
            clear_trade_fallout_modifiers(pl)
        if cause_type in ("TRADE_REJECTED", "PLAYER_REPEATEDLY_SHOPPED", "TRADE_ATTEMPTED_BY_USER"):
            arc["resolved"] = True
            continue
        tname = _team_display(session, utid)
        headline = f"Room feels lighter after {pname} departure"
        body = (
            f"{tname}'s room feels lighter after moving {pname}. Several players privately felt "
            f"the situation had become a distraction, and the team's leadership group appears relieved."
        )
        sl = {
            "storyline_id": f"{sid}:resolved",
            "type": "locker_room_recovery",
            "category": "team",
            "cause_type": "CULPRIT_TRADED",
            "cause_event_id": str(arc.get("cause_event_id") or ""),
            "culprit_player_id": culprit,
            "team_id": utid,
            "headline": headline,
            "description": body,
            "cause": f"{pname} was traded away, resolving an active locker-room storyline.",
            "tone": "positive",
            "priority": "MEDIUM",
            "effects": {"team_morale": 6.0, "media_pressure": -3.0},
            "status": "resolved",
            "resolved": True,
            "resolution_reason": "culprit_traded",
            "source_label": "Locker Room Pulse",
        }
        _apply_storyline_effects(session, utid, "", dict(sl.get("effects") or {}))
        _record_storyline(session, sl)
        arc["resolved"] = True
    session.active_cause_storylines = remaining


def tick_franchise_storyline_modifiers(session: Any) -> None:
    from app.sim_engine.franchise.storyline_conduct import tick_player_ovr_modifiers  # noqa: WPS433

    # Durations are in games. This runs once per calendar day and used to take a game off
    # every day, so "6 games" was over after about 3. Count what the club really played.
    book = getattr(session, "_ovr_modifier_clock", None)
    if not isinstance(book, dict):
        book = {}
    day, _iso, season = _u_current_meta(session)
    regular = str(getattr(session, "phase", "") or "") == "regular"
    for tid, tm in (getattr(session, "team_by_id", None) or {}).items():
        gp = _team_games_played(session, str(tid))
        prev = book.get(str(tid))
        book[str(tid)] = row = [season, day, gp, 0.0, 0.0]
        if not prev:
            continue
        days = max(0, day - prev[1]) if prev[0] == season else 1
        # No standings to count outside the regular season, or in the AHL: about every other day.
        nhl = max(0, gp - prev[2]) if regular and prev[0] == season else prev[3] + days * 0.5
        ahl = prev[4] + days * 0.4
        row[3], row[4] = (0.0 if regular else nhl % 1.0), ahl % 1.0
        for bucket, games in (("roster", int(nhl)), ("ahl_roster", int(ahl))):
            if games < 1:
                continue
            for pl in getattr(tm, bucket, None) or []:
                # While he is suspended the incident clock does the counting.
                if getattr(pl, "_conduct_incident_id", None) or int(getattr(pl, "_world_conduct_games_remaining", 0) or 0) > 0:
                    continue
                tick_player_ovr_modifiers(pl, games)
    session._ovr_modifier_clock = book


def _decay_trade_rumor_state(session: Any, calendar_idx: int) -> None:
    season = int(getattr(session, "season_calendar_year", 2025) or 2025)
    week = int(calendar_idx // 7)
    for tm in (getattr(session, "team_by_id", None) or {}).values():
        for pl in getattr(tm, "roster", None) or []:
            pst = _ensure_player_storyline_state(pl)
            prev_season = int(pst.get("last_trade_rumor_season") or -1)
            if prev_season >= 0 and prev_season != season:
                pst["trade_attempt_count"] = 0
                pst["trade_rumor_heat"] = 0
                pst["was_recently_shopped"] = False
                pst["last_trade_rumor_day"] = -1
                pst["last_trade_rumor_week"] = -1
                pst["last_trade_rumor_context"] = ""
            last_decay_week = int(pst.get("last_trade_rumor_decay_week") or -1)
            if last_decay_week == week:
                continue
            heat = max(0, int(pst.get("trade_rumor_heat") or 0) - 10)
            pst["trade_rumor_heat"] = heat
            if heat <= 0:
                pst["was_recently_shopped"] = False
                pst["trade_attempt_count"] = max(0, int(pst.get("trade_attempt_count") or 0) - 1)
            pst["last_trade_rumor_decay_week"] = week
            pst["last_trade_rumor_season"] = season


def _expire_gm_meetings(session: Any) -> int:
    """Drop GM meetings whose window closed before anyone answered."""
    day, _, _ = _u_current_meta(session)
    active = dict(getattr(session, "gm_active_meetings", None) or {})
    kept: Dict[str, Any] = {}
    dropped = 0
    for mid, meeting in active.items():
        if not isinstance(meeting, dict):
            dropped += 1
            continue
        if str(meeting.get("status") or "") == "resolved":
            continue
        try:
            expires = int(meeting.get("expires_day"))
        except (TypeError, ValueError):
            expires = None
        if expires is not None and expires < int(day):
            dropped += 1
            # M10: you called him in and never finished. Smaller than ignoring his own
            # request, but not free.
            pid = str(meeting.get("player_id") or "")
            entity = (getattr(session, "universe_players", None) or {}).get(pid) or {}
            if entity:
                _u_apply_profile_delta(entity, "state.gm_trust", -2)
                _u_apply_profile_delta(entity, "state.morale", -1)
                _u_push_morale_to_player(session, pid, float((entity.get("state") or {}).get("morale") or 55))
                _sync_gm_trust_scales(session, pid)
                _u_notify_user_event(
                    session,
                    {
                        "id": f"abandoned_{mid}",
                        "kind": "meeting_abandoned",
                        "player_id": pid,
                        "player_name": str(meeting.get("player_name") or ""),
                        "headline": f"{meeting.get('player_name') or 'A player'} is still waiting on that conversation",
                        "summary": "You called him in and never finished. Trust slipped.",
                        "calendar_day": int(day),
                    },
                    presentation_level=1,
                )
            continue
        kept[str(mid)] = meeting
    session.gm_active_meetings = kept
    return dropped


def franchise_cause_storyline_daily_pass(
    session: Any,
    calendar_idx: int,
    day_meta: Dict[str, Any],
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Process pending cause events, modifier ticks, and culprit resolution checks."""
    migrate_session_storyline_state(session)
    tick_franchise_storyline_modifiers(session)
    _decay_trade_rumor_state(session, int(calendar_idx))
    _expire_gm_meetings(session)
    r = rng or random.Random()
    utid = str(getattr(session, "user_team_id", "") or "")
    iso = str(day_meta.get("iso") or "")
    cur = int(calendar_idx)
    _maybe_record_losing_streak_event(session, utid, cur, iso)
    locker_spawned = _process_locker_room_triggers(session, r, cur, iso, utid)
    light_bulk = bool(getattr(session, "_bulk_calendar_advance", False)) and bool(
        getattr(session, "_light_game_stat_accumulation", False)
    )
    if light_bulk:
        return {"processed": True, "day": calendar_idx, "locker_room_spawned": locker_spawned, "universe_deferred": True}
    nu = narrative_universe_daily_pass(session, cur, day_meta, r)
    return {"processed": True, "day": calendar_idx, "locker_room_spawned": locker_spawned, **nu}


def build_storyline_debug_payload(session: Any) -> Dict[str, Any]:
    """Dev-only debug view of cause-linked storylines."""
    migrate_session_storyline_state(session)
    active = list(getattr(session, "active_cause_storylines", None) or [])
    blocked = list(getattr(session, "_storyline_blocked_log", None) or [])[-20:]
    events = list(getattr(session, "decision_event_log", None) or [])[-15:]
    modifiers_sample: List[Dict[str, Any]] = []
    utid = str(getattr(session, "user_team_id", "") or "")
    tm = (getattr(session, "team_by_id", None) or {}).get(utid)
    if tm is not None:
        from app.sim_engine.franchise.storyline_conduct import serialize_ovr_modifiers_for_ui  # noqa: WPS433

        for pl in (getattr(tm, "roster", None) or [])[:8]:
            mods = serialize_ovr_modifiers_for_ui(pl)
            if mods:
                modifiers_sample.append(
                    {
                        "player_id": str(getattr(pl, "id", "") or ""),
                        "player_name": str(getattr(pl, "name", "") or ""),
                        "modifiers": mods,
                    }
                )
    return {
        "active_storylines": active,
        "recent_decision_events": events,
        "blocked_storylines": blocked,
        "active_modifiers": modifiers_sample,
    }


# ---------------------------------------------------------------------------
# Narrative Universe — World Event Ledger, Story Arcs, Media, Social
# Facts vs claims, reporter entities, player narrative memory.
# ---------------------------------------------------------------------------

MEDIA_REPORTERS: List[Dict[str, Any]] = [
    {"id": "ellison", "name": "Mark Ellison", "outlet": "NorthStar Hockey", "role": "national_insider", "credibility_base": 84, "specialty": "trades"},
    {"id": "morin", "name": "Rachel Morin", "outlet": "Team Ledger", "role": "beat_reporter", "credibility_base": 76, "specialty": "local"},
    {"id": "knox", "name": "Derek Knox", "outlet": "NBN", "role": "analyst", "credibility_base": 72, "specialty": "performance"},
    {"id": "reid", "name": "Mason Reid", "outlet": "PuckFinance", "role": "cap_specialist", "credibility_base": 78, "specialty": "contracts"},
    {"id": "petrov", "name": "Alex Petrov", "outlet": "Future Ice", "role": "prospect_analyst", "credibility_base": 70, "specialty": "draft"},
    {"id": "lee", "name": "Jenna Lee", "outlet": "National Sports Desk", "role": "investigative", "credibility_base": 88, "specialty": "conduct"},
    {"id": "hart", "name": "Chris Hart", "outlet": "Hot Take TV", "role": "hot_take", "credibility_base": 48, "specialty": "controversy"},
    {"id": "okada", "name": "Kenji Okada", "outlet": "Pacific Desk", "role": "beat_reporter", "credibility_base": 74, "specialty": "west"},
    {"id": "beaumont", "name": "Claire Beaumont", "outlet": "Atlantic Wire", "role": "beat_reporter", "credibility_base": 74, "specialty": "east"},
    {"id": "howe", "name": "Sam Howe", "outlet": "Crease Report", "role": "analyst", "credibility_base": 80, "specialty": "goalies"},
    {"id": "dops", "name": "League Desk", "outlet": "Department of Player Safety", "role": "officials", "credibility_base": 90, "specialty": "discipline"},
]

_REPORTER_BY_ID = {r["id"]: r for r in MEDIA_REPORTERS}

_CLAIM_CAUSE_TYPES = frozenset({
    "TRADE_DEMAND", "TRADE_RUMOR", "TRADE_HUB_REJECT", "TRADE_HUB_SOFT_BLOCK",
    "LOCKER_ROOM_PULSE", "AGENT_DISSATISFACTION",
    "CONTRACT_YEAR_HEAT", "PLAYER_ROLE_FRUSTRATION", "ROOM_BELONGING",
    "WINNING_CONCERN", "COACH_HOT_SEAT", "GM_JOB_SECURITY",
})

_FACT_CAUSE_TYPES = frozenset({
    "PLAYER_TRADED", "LINEUP_SCRATCH", "LINEUP_PROMOTION", "INJURY", "PLAYER_LOW_PRODUCTION",
    "GOALIE_BAD_FORM", "LOSING_STREAK", "WINNING_STREAK",
    "HAT_TRICK", "SHUTOUT", "OT_WINNER", "FIRST_GOAL", "ON_ICE_ALTERCATION",
    "AHL_CALLUP", "AHL_SENDDOWN", "ROLLING_HOT", "ROLLING_COLD", "CAPTAINCY_PULSE",
})


def _pick_reporter_for_storyline(sl: Dict[str, Any], session: Any) -> Dict[str, Any]:
    cat = str(sl.get("category") or sl.get("type") or "").lower()
    ctype = str(sl.get("cause_type") or "").upper()
    if "draft" in cat or "prospect" in cat or ctype == "DRAFT_STOCK":
        return _REPORTER_BY_ID["petrov"]
    if "contract" in cat or "cap" in cat or ctype.startswith("CONTRACT"):
        return _REPORTER_BY_ID["reid"]
    if sl.get("information_status") or sl.get("legal_status") or "legal" in cat or "conduct" in cat:
        return _REPORTER_BY_ID["lee"]
    if "trade" in cat or "rumor" in cat or ctype.startswith("TRADE"):
        return _REPORTER_BY_ID["ellison"]
    if "injury" in cat:
        return _REPORTER_BY_ID.get("knox") or MEDIA_REPORTERS[2]
    if "goalie" in cat or ctype in ("SHUTOUT",) or "GOALIE" in ctype or str(sl.get("position") or "").upper() == "G" or "SV%" in str(sl.get("headline") or ""):
        return _REPORTER_BY_ID.get("howe") or _REPORTER_BY_ID.get("knox") or MEDIA_REPORTERS[2]
    if ctype in ("ON_ICE_ALTERCATION",) or "discipline" in cat:
        return _REPORTER_BY_ID.get("dops") or _REPORTER_BY_ID.get("lee") or MEDIA_REPORTERS[5]
    if ctype in ("COACH_HOT_SEAT", "GM_JOB_SECURITY", "AHL_CALLUP", "AHL_SENDDOWN"):
        return _REPORTER_BY_ID.get("ellison") or MEDIA_REPORTERS[0]
    if "locker" in cat or ctype in ("ROOM_BELONGING", "PLAYER_ROLE_FRUSTRATION", "CAPTAINCY_PULSE", "LOCKER_ROOM_PULSE"):
        return _REPORTER_BY_ID.get("morin") or MEDIA_REPORTERS[1]
    utid = str(getattr(session, "user_team_id") or "")
    if str(sl.get("team_id") or "") == utid:
        # The beat rotates: local beat, the analyst and a regional voice (P7).
        pool = [_REPORTER_BY_ID["morin"], _REPORTER_BY_ID.get("knox") or MEDIA_REPORTERS[2],
                _REPORTER_BY_ID.get("okada") or MEDIA_REPORTERS[0], _REPORTER_BY_ID.get("beaumont") or MEDIA_REPORTERS[0]]
        return pool[_u_seed("beat", sl.get("storyline_id"), sl.get("headline")) % len(pool)]
    if int(sl.get("heat") or 0) >= 70 and sl.get("priority") != "CRITICAL":
        pool = [_REPORTER_BY_ID["hart"], _REPORTER_BY_ID.get("knox") or MEDIA_REPORTERS[2]]
        return pool[_u_seed(sl.get("storyline_id"), sl.get("player_id")) % len(pool)]
    return _REPORTER_BY_ID["knox"]


CONFLICT_STORY_COOLDOWN_DAYS = 18
REPORTER_CONFRONTATION_COOLDOWN_DAYS = 21
# A player going at a reporter is news because it is rare: one every ten days, league-wide.
LEAGUE_REPORTER_CLASH_GAP_DAYS = 10


def _u_player_story_character(session: Any, player_id: str, entity: Optional[Dict[str, Any]] = None) -> float:
    """Canonical 0-100 character from roster mental ratings, not a generic default."""
    from app.sim_engine.franchise.trade_stability_engine import _pass_cached  # noqa: WPS433

    # Asked ~270k times a sim month; inside one interaction pass ratings don't move.
    player = _pass_cached(("roster_player", id(session), str(player_id)), lambda: _player_from_roster(session, player_id))
    if player is not None:
        try:
            return float(_pass_cached(("story_char", id(player)), lambda: float(_player_character_0_100(player))))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    row = entity or (getattr(session, "universe_players", None) or {}).get(str(player_id)) or {}
    return float((row.get("personality") or {}).get("character", 55))


def _u_player_conflict_story_allowed(entity: Dict[str, Any], day: int, *, cooldown_days: int = CONFLICT_STORY_COOLDOWN_DAYS) -> bool:
    last = int(entity.get("last_conflict_story_day") or 0)
    return not last or int(day) - last >= int(cooldown_days)


def _u_pair_conflict_story_allowed(rel: Dict[str, Any], day: int) -> bool:
    last = int(rel.get("last_conflict_story_day") or 0)
    return not last or int(day) - last >= CONFLICT_STORY_COOLDOWN_DAYS


def _u_pick_reporter_for_player_confrontation(
    session: Any,
    player_id: str,
    personality: Dict[str, Any],
    rng: random.Random,
    *,
    team_id: str = "",
) -> Dict[str, Any]:
    """Pick a reporter based on player mental profile and relationship history — not always Chris Hart."""
    vol = float(personality.get("volatility", 50))
    char = float(personality.get("character", 55))
    media_savvy = float(personality.get("media_savvy", 50))
    utid = str(getattr(session, "user_team_id", "") or "")
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for rep in MEDIA_REPORTERS:
        if rep.get("role") == "officials":
            continue
        rel = _u_reporter_relationship(session, str(rep["id"]), str(player_id))
        friction = float(rel.get("friction", 20))
        score = friction * 0.55 + float(rep.get("credibility_base") or 70) * 0.08
        specialty = str(rep.get("specialty") or "")
        if specialty == "controversy":
            score += max(0.0, vol - 48) * 0.42 + max(0.0, 58.0 - char) * 0.35
        if specialty == "conduct" and char < 52:
            score += 24.0 + max(0.0, 52.0 - char) * 0.4
        if specialty == "local" and team_id and str(team_id) == utid:
            score += 16.0
        if specialty == "performance" and vol < 50:
            score += 10.0
        if specialty == "local" and media_savvy >= 62:
            score += 8.0
        scored.append((score, rep))
    if not scored:
        return _REPORTER_BY_ID.get("morin") or MEDIA_REPORTERS[1]
    scored.sort(key=lambda row: (-row[0], row[1].get("id")))
    pool = scored[:4]
    weights = [max(1.0, row[0]) for row in pool]
    return rng.choices([row[1] for row in pool], weights=weights, k=1)[0]


def _knowledge_type_for_storyline(sl: Dict[str, Any]) -> str:
    if sl.get("knowledge_type"):
        return str(sl.get("knowledge_type"))
    ctype = str(sl.get("cause_type") or "").upper()
    cat = str(sl.get("category") or sl.get("type") or "").lower()
    if sl.get("information_status") or sl.get("legal_status"):
        return "claim"
    if ctype in _CLAIM_CAUSE_TYPES or "rumor" in cat:
        cred = int(sl.get("credibility") or 0)
        if cred >= 85:
            return "corroborated_claim"
        return "claim"
    if ctype in _FACT_CAUSE_TYPES or sl.get("execution"):
        return "fact"
    if int(sl.get("credibility") or 0) < 40:
        return "speculation"
    return "report"


def _narrative_angle(sl: Dict[str, Any]) -> str:
    ctype = str(sl.get("cause_type") or "").upper()
    cat = str(sl.get("category") or "").lower()
    if "trade" in cat or "TRADE" in ctype:
        return "trade_market"
    if "injury" in cat:
        return "injury_watch"
    if "goalie" in cat:
        return "goaltending"
    if "draft" in cat or "prospect" in cat:
        return "draft_board"
    if "contract" in cat:
        return "contract_battle"
    if sl.get("information_status"):
        return "conduct_desk"
    if "performance" in cat or "underperform" in cat:
        return "slump_watch"
    return "league_wire"


def _arc_phase_from_beat_index(beat_index: int, heat: int = 0) -> str:
    if beat_index <= 0:
        return "curiosity"
    if beat_index == 1:
        return "concern"
    if beat_index <= 3:
        return "pressure"
    if beat_index <= 5:
        return "conflict" if heat >= 55 else "developing"
    return "resolution" if heat < 30 else "escalating"


def narrative_director_score(session: Any, sl: Dict[str, Any]) -> int:
    score = 18.0
    ovr = int(sl.get("player_overall") or 0)
    if ovr >= 92:
        score += 38
    elif ovr >= 86:
        score += 24
    elif ovr >= 80:
        score += 12
    priority = str(sl.get("priority") or "MEDIUM").upper()
    if priority == "CRITICAL":
        score += 42
    elif priority == "HIGH":
        score += 22
    if sl.get("requires_action"):
        score += 18
    user_team = str(sl.get("team_id") or "") == str(getattr(session, "user_team_id") or "")
    if user_team:
        score += 14
    cat = str(sl.get("category") or sl.get("type") or "").lower()
    cause = str(sl.get("cause_type") or "").upper()
    headline = str(sl.get("headline") or "")
    if "trade" in cat or "rumor" in cat:
        score += 6 if user_team else 2
    if cat in ("personal_life", "locker_room") or "LIFE" in cause:
        score += 20 if user_team else 10
    if cause in (
        "HAT_TRICK",
        "SHUTOUT",
        "TEAMMATE_FIGHT",
        "WINNING_CONCERN",
        "PLAYER_ROLE_FRUSTRATION",
        "LOCKER_ROOM_PULSE",
        "PLAYER_REPORTER_CONFRONTATION",
        "CONTRACT_YEAR_HEAT",
        "TRADE_DEMAND",
    ):
        score += 16
    if re.search(r"\bacquires\b", headline, re.I) and not user_team:
        score -= 18
    return int(_clamp(score, 5, 100))


def _default_credibility(sl: Dict[str, Any], reporter: Dict[str, Any]) -> int:
    base = int(reporter.get("credibility_base") or 70)
    ktype = _knowledge_type_for_storyline(sl)
    if ktype == "fact":
        return min(95, base + 8)
    if ktype == "speculation":
        return max(18, base - 28)
    if ktype == "corroborated_claim":
        return min(92, base + 4)
    return max(25, base - 10)


def _arc_key_for_storyline(sl: Dict[str, Any]) -> str:
    explicit = str(sl.get("arc_id") or sl.get("storyline_id") or "").strip()
    if explicit and not explicit.startswith("story_"):
        return explicit
    sid = str(sl.get("storyline_id") or "").strip()
    if sid:
        return sid
    pid = str(sl.get("player_id") or "")
    ctype = str(sl.get("cause_type") or sl.get("category") or "general")
    if pid:
        return f"arc:{pid}:{ctype}"
    stable = str(sl.get("stable_key") or "")
    if stable:
        return f"arc:{stable.split('|')[0]}"
    return f"arc:{uuid.uuid4().hex[:12]}"


def _append_story_arc_beat(session: Any, sl: Dict[str, Any]) -> Dict[str, Any]:
    arcs = list(getattr(session, "story_arcs", None) or [])
    arc_id = _arc_key_for_storyline(sl)
    beat_id = f"beat_{uuid.uuid4().hex[:10]}"
    heat = int(sl.get("heat") or 0)
    beat = {
        "beat_id": beat_id,
        "headline": str(sl.get("headline") or ""),
        "summary": str(sl.get("summary") or sl.get("short_summary") or ""),
        "calendar_iso": str(sl.get("calendar_iso") or sl.get("date") or ""),
        "calendar_day": sl.get("calendar_day"),
        "knowledge_type": sl.get("knowledge_type"),
        "reporter_id": sl.get("reporter_id"),
        "world_event_id": sl.get("world_event_id"),
        "heat": heat,
        "credibility": sl.get("credibility"),
    }
    existing = next((a for a in arcs if str(a.get("arc_id") or "") == arc_id), None)
    if existing:
        beats = list(existing.get("beats") or [])
        beat_index = len(beats)
        beats.append(beat)
        existing["beats"] = beats
        existing["headline"] = beat["headline"] or existing.get("headline")
        existing["heat"] = max(int(existing.get("heat") or 0), heat)
        existing["updated_iso"] = beat["calendar_iso"]
        existing["phase"] = _arc_phase_from_beat_index(beat_index, heat)
        existing["beat_count"] = len(beats)
        if str(sl.get("arc_status") or sl.get("status") or "").lower() == "resolved":
            existing["status"] = "resolved"
    else:
        beat_index = 0
        arcs.append(
            {
                "arc_id": arc_id,
                "headline": beat["headline"],
                "player_id": sl.get("player_id"),
                "player_name": sl.get("player_name"),
                "team_id": sl.get("team_id"),
                "team_name": sl.get("team_name"),
                "category": sl.get("category") or sl.get("type"),
                "cause_type": sl.get("cause_type"),
                "narrative_angle": sl.get("narrative_angle"),
                "status": str(sl.get("arc_status") or sl.get("status") or "active"),
                "phase": _arc_phase_from_beat_index(0, heat),
                "heat": heat,
                "beats": [beat],
                "beat_count": 1,
                "started_iso": beat["calendar_iso"],
                "updated_iso": beat["calendar_iso"],
            }
        )
    session.story_arcs = arcs[-80:]
    sl["arc_id"] = arc_id
    sl["beat_id"] = beat_id
    sl["beat_index"] = beat_index
    sl["arc_phase"] = _arc_phase_from_beat_index(beat_index, heat)
    sl["repeat_count"] = max(int(sl.get("repeat_count") or 0), beat_index)
    return sl


def _enqueue_storyline_followup(session: Any, *, due_day: int, kind: str, **payload: Any) -> None:
    q = list(getattr(session, "_storyline_followups", None) or [])
    key = f"{kind}|{payload.get('player_id') or ''}|{payload.get('reporter_name') or ''}"
    if any(f"{x.get('kind')}|{x.get('player_id') or ''}|{x.get('reporter_name') or ''}" == key for x in q):
        return
    q.append({"due_day": int(due_day), "kind": str(kind), **payload})
    session._storyline_followups = q[-48:]


def _process_storyline_followups(session: Any) -> int:
    from app.sim_engine.franchise.storyline_procedural import reporter_followup_copy  # noqa: WPS433

    day, iso, _ = _u_current_meta(session)
    q = list(getattr(session, "_storyline_followups", None) or [])
    remain: List[Dict[str, Any]] = []
    emitted = 0
    for item in q:
        if int(item.get("due_day") or 0) > day:
            remain.append(item)
            continue
        kind = str(item.get("kind") or "")
        team_id = str(item.get("team_id") or "")
        player_id = str(item.get("player_id") or "")
        player_name = str(item.get("player_name") or "Player")
        event = {
            "id": f"fup_{uuid.uuid4().hex[:10]}",
            "kind": kind,
            "team_id": team_id,
            "player_id": player_id,
            "player_name": player_name,
            "participants": [pid for pid in (player_id,) if pid],
            "event_tier": "minor",
            "tone": "neutral",
            "stable_key": f"followup|{kind}|{player_id}|{day}",
        }
        if kind == "reporter_response":
            hl, sm = reporter_followup_copy(
                player_name,
                str(item.get("reporter_name") or "the reporter"),
                str(item.get("outlet") or "media"),
                str(item.get("frame") or ""),
            )
            sl = _u_record_storyline(
                session,
                event=event,
                headline=hl,
                summary=sm,
                cause_type="STORYLINE_FOLLOWUP",
                category="media",
                heat=44,
                public=True,
            )
            if sl:
                emitted += 1
        elif kind == "carry_followup":
            team_name = str(item.get("team_name") or "the club")
            if item.get("contract_year"):
                hl = f"Contract-year case: {player_name} still carrying {team_name}"
                sm = f"{player_name}'s production has not cooled. The next deal is now part of the same conversation."
            else:
                hl = f"Award chatter follows {player_name}'s stretch carrying {team_name}"
                sm = f"{player_name} is still the offense. Hardware talk is no longer a throwaway line."
            sl = _u_record_storyline(
                session,
                event=event,
                headline=hl,
                summary=sm,
                cause_type="STORYLINE_FOLLOWUP",
                category="team",
                heat=46,
                public=True,
            )
            if sl:
                emitted += 1
        elif kind == "shutout_coach":
            hl = f"Coach doubles down on {player_name} after stacked shutouts"
            sm = f"The bench is riding {player_name}. Teammates are talking about a Vezina-pace stretch, not a lucky night."
            sl = _u_record_storyline(
                session,
                event=event,
                headline=hl,
                summary=sm,
                cause_type="STORYLINE_FOLLOWUP",
                category="goalie",
                heat=54,
                public=True,
            )
            if sl:
                emitted += 1
        else:
            remain.append(item)
    session._storyline_followups = remain
    return emitted


def _spawn_social_posts(session: Any, sl: Dict[str, Any]) -> None:
    """Auto social/reddit generation disabled — static templates served via payload."""
    return
    heat = int(sl.get("heat") or 0)
    if heat < 12 and str(sl.get("priority") or "") not in ("CRITICAL", "HIGH"):
        return
    from app.sim_engine.franchise.social_copy_engine import (  # noqa: WPS433
        build_evidence_context,
        compose_ambient_fan_post,
        compose_dynasty_tweet,
        compose_reporter_post,
    )

    posts = list(getattr(session, "social_posts", None) or [])
    reporter = _REPORTER_BY_ID.get(str(sl.get("reporter_id") or "")) or _pick_reporter_for_storyline(sl, session)
    iso = str(sl.get("calendar_iso") or sl.get("date") or "")
    story_id = str(sl.get("storyline_id") or sl.get("id") or "")
    rng = random.Random(_u_seed(story_id, reporter.get("id"), heat))

    posts.append(
        {
            "id": f"soc_{uuid.uuid4().hex[:10]}",
            "arc_id": sl.get("arc_id"),
            "beat_id": sl.get("beat_id"),
            "storyline_id": story_id,
            "author_type": "reporter",
            "author_id": reporter["id"],
            "author_name": reporter["name"],
            "handle": f"@{reporter['name'].replace(' ', '')}",
            "outlet": reporter["outlet"],
            "verified": True,
            "text": compose_reporter_post(sl, reporter, rng, session)[:280],
            "related_headline": str(sl.get("headline") or ""),
            "calendar_iso": iso,
            "heat": heat,
            "knowledge_type": sl.get("knowledge_type"),
            "platform": "twitter_style_feed",
            "likes": int(heat * 140 + rng.randint(80, 900)),
            "reposts": int(heat * 35 + rng.randint(10, 200)),
            "replies": int(heat * 18 + rng.randint(5, 120)),
        }
    )

    pname = str(sl.get("player_name") or "")
    if pname and heat >= 28:
        ctx = build_evidence_context(sl, session)
        sentiment = "outrage" if heat >= 55 else "concern" if heat >= 40 else "hype"
        posts.append(
            {
                "id": f"soc_{uuid.uuid4().hex[:10]}",
                "arc_id": sl.get("arc_id"),
                "storyline_id": story_id,
                "author_type": "fan",
                "author_name": f"{pname.split()[-1]} Sicko",
                "handle": f"@Fan{abs(_stable_hash(pname)) % 9000 + 1000}",
                "verified": False,
                "text": compose_ambient_fan_post(sentiment, ctx, rng, sl),
                "related_headline": str(sl.get("headline") or ""),
                "calendar_iso": iso,
                "heat": max(10, heat - 15),
                "platform": "twitter_style_feed",
                "likes": int(heat * 45 + rng.randint(20, 400)),
                "reposts": int(heat * 8),
                "replies": int(heat * 5),
            }
        )

    if heat >= 22 and rng.random() < 0.55:
        ctx = build_evidence_context(sl, session)
        meme = heat < 45 and rng.random() < 0.35
        dynasty_handles = ["@DynastyGM", "@CapTableGM", "@RebuildOrDie", "@LinesAndLogic", "@ProspectHive"]
        posts.append(
            {
                "id": f"soc_{uuid.uuid4().hex[:10]}",
                "arc_id": sl.get("arc_id"),
                "storyline_id": story_id,
                "author_type": "fan",
                "author_name": "Franchise Mode GM",
                "handle": rng.choice(dynasty_handles),
                "verified": False,
                "text": compose_dynasty_tweet(sl, ctx, rng, meme=meme),
                "related_headline": str(sl.get("headline") or ""),
                "calendar_iso": iso,
                "heat": max(8, heat - 10),
                "platform": "twitter_style_feed",
                "likes": int(heat * 38 + rng.randint(30, 520)),
                "reposts": int(heat * 10),
                "replies": int(heat * 6),
            }
        )

    session.social_posts = _trim_legacy_social_posts(posts, 200)
    _u_add_reddit_thread(session, sl, rng)


def _update_player_narrative_memory(session: Any, sl: Dict[str, Any]) -> None:
    pid = str(sl.get("player_id") or "")
    if not pid:
        return
    mem = dict(getattr(session, "player_narrative_memory", None) or {})
    row = dict(mem.get(pid) or {})
    tags = list(row.get("reputation_tags") or [])
    angle = str(sl.get("narrative_angle") or "")
    tag_map = {
        "trade_market": "Trade speculation magnet",
        "injury_watch": "Injury narrative",
        "goaltending": "Goaltending storyline",
        "draft_board": "Draft buzz",
        "contract_battle": "Contract storyline",
        "conduct_desk": "Off-ice scrutiny",
        "slump_watch": "Performance storyline",
    }
    tag = tag_map.get(angle)
    if tag and tag not in tags:
        tags.append(tag)
        tags = tags[-8:]
    headlines = list(row.get("headlines") or [])
    hl = str(sl.get("headline") or "")
    if hl:
        headlines.append({"headline": hl, "iso": sl.get("calendar_iso"), "arc_id": sl.get("arc_id")})
        headlines = headlines[-24:]
    row.update(
        {
            "player_id": pid,
            "player_name": sl.get("player_name") or row.get("player_name"),
            "reputation_tags": tags,
            "headlines": headlines,
            "active_arc_id": sl.get("arc_id"),
            "media_heat": max(int(row.get("media_heat") or 0), int(sl.get("heat") or 0)),
            "last_updated_iso": sl.get("calendar_iso"),
        }
    )
    mem[pid] = row
    session.player_narrative_memory = mem


def enrich_storyline_for_narrative_universe(session: Any, event: Dict[str, Any]) -> Dict[str, Any]:
    """Attach arc beats, reporter, knowledge typing, social posts, and player memory."""
    migrate_session_storyline_state(session)
    sl = dict(event or {})
    if not str(sl.get("headline") or sl.get("title") or "").strip():
        return sl

    if not sl.get("storyline_id"):
        sl["storyline_id"] = str(sl.get("id") or f"story_{uuid.uuid4().hex[:12]}")

    cur = int(sl.get("calendar_day") or getattr(session, "calendar_cursor", 0) or 0)
    cal = getattr(session, "nhl_calendar", None) or []
    if not sl.get("calendar_iso") and 0 <= cur < len(cal):
        sl["calendar_iso"] = str(cal[cur].get("iso") or "")

    if not sl.get("cause_event_id") and str(sl.get("cause_type") or ""):
        eid = record_decision_event(
            session,
            {
                "event_type": str(sl["cause_type"]),
                "team_id": sl.get("team_id"),
                "player_id": sl.get("player_id"),
                "player_name": sl.get("player_name"),
                "headline": sl.get("headline"),
                "knowledge_type": "fact",
                "calendar_iso": sl.get("calendar_iso"),
                "calendar_day": cur,
            },
        )
        sl["world_event_id"] = eid
        sl.setdefault("cause_event_id", eid)
    elif sl.get("cause_event_id"):
        sl["world_event_id"] = str(sl["cause_event_id"])

    reporter = _pick_reporter_for_storyline(sl, session)
    sl["reporter_id"] = reporter["id"]
    sl["reporter_name"] = reporter["name"]
    sl["outlet_id"] = reporter["id"]
    sl["outlet_name"] = reporter["outlet"]
    sl.setdefault("source_label", f"{reporter['name']} · {reporter['outlet']}")

    sl.setdefault("heat", narrative_director_score(session, sl))
    sl.setdefault("credibility", _default_credibility(sl, reporter))
    sl["knowledge_type"] = _knowledge_type_for_storyline(sl)
    sl["narrative_angle"] = _narrative_angle(sl)

    sl = _assign_knowledge_layers(session, sl)
    sl = _apply_market_media_tone(session, sl)
    sl = _append_story_arc_beat(session, sl)
    _maybe_agent_leak(session, sl)
    _spawn_social_posts(session, sl)
    _update_player_narrative_memory(session, sl)
    _archive_storyline_beat(session, sl)
    _maybe_queue_press_conference(session, sl)
    signal = _breaking_news_signal(sl, str(getattr(session, "user_team_id") or ""))
    if signal:
        sl["breaking_level"] = signal
    return sl


def _static_social_feed_templates() -> List[Dict[str, Any]]:
    """Placeholder Puckr posts — customize template_key win/loss/neutral in engine."""
    return [
        {
            "id": "tpl_puckr_win",
            "template_key": "win",
            "platform": "twitter_style_feed",
            "author_type": "fan",
            "author_name": "Puckr Fan",
            "handle": "@TemplateWin",
            "verified": False,
            "text": "Big win tonight — the room looks locked in. #NHLDynasty",
            "related_headline": "",
            "calendar_iso": "",
            "heat": 20,
            "likes": 120,
            "reposts": 18,
            "replies": 6,
            "is_template": True,
        },
        {
            "id": "tpl_puckr_loss",
            "template_key": "loss",
            "platform": "twitter_style_feed",
            "author_type": "fan",
            "author_name": "Puckr Fan",
            "handle": "@TemplateLoss",
            "verified": False,
            "text": "Tough loss. Need a response next game — the effort wasn't there.",
            "related_headline": "",
            "calendar_iso": "",
            "heat": 18,
            "likes": 95,
            "reposts": 12,
            "replies": 22,
            "is_template": True,
        },
        {
            "id": "tpl_puckr_neutral",
            "template_key": "neutral",
            "platform": "twitter_style_feed",
            "author_type": "fan",
            "author_name": "Puckr Fan",
            "handle": "@TemplateNeutral",
            "verified": False,
            "text": "Even game tonight. Both teams had chances — on to the next one.",
            "related_headline": "",
            "calendar_iso": "",
            "heat": 12,
            "likes": 64,
            "reposts": 8,
            "replies": 5,
            "is_template": True,
        },
    ]


def _static_reddit_thread_templates() -> List[Dict[str, Any]]:
    """Placeholder IceHole threads — customize template_key win/loss/neutral in engine."""
    return [
        {
            "thread_id": "tpl_icehole_win",
            "template_key": "win",
            "subreddit": "r/hockey",
            "title": "[Template] Post-game thread — W",
            "op_author": "u/TemplateWin",
            "flair": "Discussion",
            "body": "Solid win. What stood out to you tonight?",
            "upvotes": 240,
            "upvote_ratio": 0.91,
            "comment_count": 18,
            "top_comments": [],
            "knowledge_type": "report",
            "sentiment_score": 0.45,
            "is_template": True,
        },
        {
            "thread_id": "tpl_icehole_loss",
            "template_key": "loss",
            "subreddit": "r/hockey",
            "title": "[Template] Post-game thread — L",
            "op_author": "u/TemplateLoss",
            "flair": "Discussion",
            "body": "Rough night. What needs to change before the next one?",
            "upvotes": 310,
            "upvote_ratio": 0.78,
            "comment_count": 42,
            "top_comments": [],
            "knowledge_type": "report",
            "sentiment_score": -0.35,
            "is_template": True,
        },
        {
            "thread_id": "tpl_icehole_neutral",
            "template_key": "neutral",
            "subreddit": "r/hockey",
            "title": "[Template] Game thread — even battle",
            "op_author": "u/TemplateNeutral",
            "flair": "Discussion",
            "body": "Close game either way. Thoughts on how it played out?",
            "upvotes": 180,
            "upvote_ratio": 0.85,
            "comment_count": 24,
            "top_comments": [],
            "knowledge_type": "report",
            "sentiment_score": 0.05,
            "is_template": True,
        },
    ]


def _user_player_minds(session: Any) -> Dict[str, Any]:
    """Inner life of the user's own players, for the dossier and the press room."""
    out: Dict[str, Any] = {}
    try:
        from app.sim_engine.franchise.player_mind import snapshot  # noqa: WPS433

        utid = str(getattr(session, "user_team_id", "") or "")
        ents = getattr(session, "universe_players", None) or {}
        for pid, ent in ents.items():
            if isinstance(ent, dict) and str(ent.get("team_id") or "") == utid and isinstance(ent.get("mind"), dict):
                out[str(pid)] = snapshot(ent)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return out


def _press_queue_with_live_context(session: Any) -> List[Dict[str, Any]]:
    """Open availabilities show today's record and league rank, not the snapshot taken
    when the reporters booked the room (often before the first game was in the books,
    which printed 'Record 0-0-0 · #29' — #29 being the alphabetical slot among
    all-zero clubs). Answered/closed rows keep their historical context."""
    queue = list(getattr(session, "press_conference_queue", None) or [])
    if not queue:
        return []
    utid = str(getattr(session, "user_team_id", "") or "")
    try:
        w, l, o, rec = _team_record(session, utid)
        ranks = _build_standings_rank_map(session)
        live_rank = ranks.get(utid)
    except Exception:
        return queue
    gp = max(0, w + l + o)
    out: List[Dict[str, Any]] = []
    for entry in queue:
        if not isinstance(entry, dict) or str(entry.get("status") or "") not in ("pending", "in_progress"):
            out.append(entry)
            continue
        row = dict(entry)
        ctx = dict(row.get("context") or {})
        ctx["record_at_booking"] = ctx.get("record")
        ctx.update(
            {
                "record": rec,
                "wins": w,
                "losses": l,
                "otl": o,
                "games_played": gp,
                # A rank before anyone has played is just alphabetical order.
                "league_rank": int(live_rank) if gp > 0 and live_rank else None,
                "points": (w * 2 + o),
            }
        )
        row["context"] = ctx
        # Who is asking: role, credibility, and how this reporter gets on with the player
        # the story is about (read-only — never creates relationship rows here).
        rel_store = getattr(session, "universe_reporter_relationships", None)
        plid = str(row.get("player_id") or "")
        if plid and not row.get("portrait"):
            try:
                from app.sim_engine.generation.player_headshots import merge_headshot_into_row  # noqa: WPS433

                pl_obj = _player_from_roster(session, plid)
                if pl_obj is not None:
                    row["portrait"] = merge_headshot_into_row(
                        {"id": plid, "player_id": plid, "name": str(row.get("player_name") or "")}, pl_obj
                    )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        qs_live: List[Dict[str, Any]] = []
        for q in list(row.get("questions") or []):
            if not isinstance(q, dict):
                qs_live.append(q)
                continue
            q2 = dict(q)
            rep = _REPORTER_BY_ID.get(str(q2.get("reporter_id") or "")) or {}
            info: Dict[str, Any] = {
                "role": str(rep.get("role") or "").replace("_", " "),
                "specialty": str(rep.get("specialty") or ""),
                "credibility": rep.get("credibility_base"),
            }
            rel = rel_store.get(f"{q2.get('reporter_id')}|{plid}") if isinstance(rel_store, dict) and plid else None
            if isinstance(rel, dict):
                fr = float(rel.get("friction", 25) or 25)
                tr = float(rel.get("trust", 50) or 50)
                info["trust"] = round(tr)
                info["friction"] = round(fr)
                info["relationship"] = "Has an edge" if fr >= 62 else "Friendly" if tr >= 66 else "Wary" if tr <= 40 else "Neutral"
            q2["reporter_info"] = info
            qs_live.append(q2)
        row["questions"] = qs_live
        old_rec = str(ctx.get("record_at_booking") or "")
        if old_rec and old_rec != rec:
            row["context_triggers"] = [
                {**t, "label": str(t.get("label") or "").replace(f"({old_rec})", f"(was {old_rec})")}
                if isinstance(t, dict) else t
                for t in list(row.get("context_triggers") or [])
            ]
        out.append(row)
    return out


def build_narrative_universe_payload(session: Any) -> Dict[str, Any]:
    """API payload for Storylines UI + player dossier media tabs."""
    migrate_session_storyline_state(session)
    mem = getattr(session, "player_narrative_memory", None) or {}
    eras = build_narrative_eras(session)
    utid = str(getattr(session, "user_team_id") or "")
    user_market = _market_profile_for_team(session, utid) if utid else MARKET_MEDIA_PROFILES["default"]
    recent_breaking = _collect_breaking_alerts(session)
    return {
        "reporters": list(MEDIA_REPORTERS),
        "agents": list(PLAYER_AGENTS),
        "story_arcs": list(getattr(session, "story_arcs", None) or [])[-40:],
        "social_posts": _static_social_feed_templates(),
        "reddit_threads": _static_reddit_thread_templates(),
        "reddit_engagement_pulse": list(getattr(session, "reddit_engagement_pulse", None) or [])[-20:],
        "world_events": list(getattr(session, "decision_event_log", None) or [])[-30:],
        "knowledge_graph": list(getattr(session, "knowledge_graph", None) or [])[-80:],
        "player_narrative_memory": dict(mem) if isinstance(mem, dict) else {},
        "press_conference_queue": _press_queue_with_live_context(session),
        "player_minds": _user_player_minds(session),
        "narrative_archive":list(getattr(session, "narrative_archive", None) or [])[-120:],
        "narrative_eras": eras,
        "prospect_social_profiles": dict(getattr(session, "prospect_social_profiles", None) or {}),
        "agent_relationships": dict(getattr(session, "agent_relationships", None) or {}),
        "user_market_profile": user_market,
        "market_profiles": MARKET_MEDIA_PROFILES,
        "active_arc_count": len(getattr(session, "story_arcs", None) or []),
        "breaking_alerts": recent_breaking,
    }


def player_narrative_profile(session: Any, player_id: str) -> Dict[str, Any]:
    """Single-player slice for roster/draft dossier media tab."""
    migrate_session_storyline_state(session)
    pid = str(player_id or "")
    mem = dict(getattr(session, "player_narrative_memory", None) or {})
    profile = dict(mem.get(pid) or {})
    arcs = [
        a for a in (getattr(session, "story_arcs", None) or [])
        if str(a.get("player_id") or "") == pid
    ]
    posts = [
        p for p in (getattr(session, "social_posts", None) or [])
        if pid and pid in str(p.get("related_headline") or "") + str(p.get("text") or "")
    ][-12:]
    return {
        "player_id": pid,
        "reputation_tags": list(profile.get("reputation_tags") or []),
        "headlines": list(profile.get("headlines") or []),
        "active_arc_id": profile.get("active_arc_id"),
        "media_heat": profile.get("media_heat"),
        "story_arcs": arcs[-6:],
        "social_posts": posts,
    }


# ---------------------------------------------------------------------------
# Extended Narrative Universe — knowledge graph, agents, press, markets,
# historical archive, prospect social, breaking-news signals.
# ---------------------------------------------------------------------------

PLAYER_AGENTS: List[Dict[str, Any]] = [
    {"id": "carter", "name": "Allan Carter", "agency": "Carter Hockey Group", "style": "leaker", "leak_tendency": 0.74, "negotiation": "aggressive"},
    {"id": "walsh", "name": "Patricia Walsh", "agency": "Walsh Sports", "style": "discreet", "leak_tendency": 0.09, "negotiation": "patient"},
    {"id": "kim", "name": "Daniel Kim", "agency": "Kim & Partners", "style": "leverage", "leak_tendency": 0.52, "negotiation": "competitive"},
    {"id": "rossi", "name": "Marco Bellini", "agency": "Northline Athletes", "style": "media_savvy", "leak_tendency": 0.38, "negotiation": "stable"},
    {"id": "blake", "name": "Jordan Blake", "agency": "Blake Advisory", "style": "disruptor", "leak_tendency": 0.61, "negotiation": "demanding"},
]

_AGENT_BY_ID = {a["id"]: a for a in PLAYER_AGENTS}

# Market intensity shapes heat amplification and media tone copy.
MARKET_MEDIA_PROFILES: Dict[str, Dict[str, Any]] = {
    "montreal": {"label": "Montreal", "pressure_mult": 1.48, "tone": "intense", "descriptor": "Fishbowl scrutiny"},
    "toronto": {"label": "Toronto", "pressure_mult": 1.42, "tone": "relentless", "descriptor": "National microscope"},
    "vancouver": {"label": "Vancouver", "pressure_mult": 1.28, "tone": "volatile", "descriptor": "Passionate and unforgiving"},
    "ottawa": {"label": "Ottawa", "pressure_mult": 1.18, "tone": "focused", "descriptor": "Capital-city pressure"},
    "edmonton": {"label": "Edmonton", "pressure_mult": 1.22, "tone": "hungry", "descriptor": "Star-driven expectations"},
    "calgary": {"label": "Calgary", "pressure_mult": 1.15, "tone": "traditional", "descriptor": "Old-school hockey town"},
    "winnipeg": {"label": "Winnipeg", "pressure_mult": 1.12, "tone": "loyal", "descriptor": "Small market, loud arena"},
    "boston": {"label": "Boston", "pressure_mult": 1.25, "tone": "demanding", "descriptor": "Championship standard"},
    "new_york": {"label": "New York", "pressure_mult": 1.35, "tone": "tabloid", "descriptor": "Back-page obsession"},
    "philadelphia": {"label": "Philadelphia", "pressure_mult": 1.20, "tone": "hostile", "descriptor": "Unfiltered fan base"},
    "chicago": {"label": "Chicago", "pressure_mult": 1.14, "tone": "proud", "descriptor": "Original Six weight"},
    "detroit": {"label": "Detroit", "pressure_mult": 1.10, "tone": "steady", "descriptor": "Hockeytown expectations"},
    "tampa": {"label": "Tampa Bay", "pressure_mult": 0.88, "tone": "calm", "descriptor": "Winner's patience"},
    "florida": {"label": "Florida", "pressure_mult": 0.78, "tone": "relaxed", "descriptor": "Sunbelt spotlight"},
    "arizona": {"label": "Arizona", "pressure_mult": 0.72, "tone": "quiet", "descriptor": "Low daily volume"},
    "default": {"label": "League", "pressure_mult": 1.0, "tone": "standard", "descriptor": "Standard NHL coverage"},
}

_CITY_TO_MARKET_KEY = {
    "montreal": "montreal", "montréal": "montreal", "toronto": "toronto", "vancouver": "vancouver",
    "ottawa": "ottawa", "edmonton": "edmonton", "calgary": "calgary", "winnipeg": "winnipeg",
    "boston": "boston", "buffalo": "new_york", "new york": "new_york", "brooklyn": "new_york",
    "philadelphia": "philadelphia", "chicago": "chicago", "detroit": "detroit",
    "tampa": "tampa", "tampa bay": "tampa", "miami": "florida", "sunrise": "florida",
    "fort lauderdale": "florida", "phoenix": "arizona", "utah": "default",
}


def _market_key_for_team(session: Any, team_id: str) -> str:
    tm = (getattr(session, "team_by_id", None) or {}).get(str(team_id or ""))
    if tm is None:
        return "default"
    city = str(getattr(tm, "city", "") or "").strip().lower()
    for fragment, key in _CITY_TO_MARKET_KEY.items():
        if fragment in city:
            return key
    name = str(getattr(tm, "name", "") or "").lower()
    for fragment, key in _CITY_TO_MARKET_KEY.items():
        if fragment in name:
            return key
    return "default"


def _market_profile_for_team(session: Any, team_id: str) -> Dict[str, Any]:
    key = _market_key_for_team(session, team_id)
    prof = dict(MARKET_MEDIA_PROFILES.get(key) or MARKET_MEDIA_PROFILES["default"])
    prof["market_key"] = key
    return prof


def _assign_knowledge_layers(session: Any, sl: Dict[str, Any]) -> Dict[str, Any]:
    """Separate facts from claims and track who knows what."""
    ktype = str(sl.get("knowledge_type") or "report")
    utid = str(getattr(session, "user_team_id") or "")
    tid = str(sl.get("team_id") or "")
    is_user = tid == utid and bool(tid)
    layers = {
        "world_fact": bool(sl.get("world_event_id")),
        "gm_private": is_user and ktype in ("fact", "report"),
        "team_internal": is_user,
        "league_office": bool(sl.get("legal_status") or sl.get("league_status")),
        "public": ktype in ("fact", "report", "corroborated_claim"),
        "media_claim": ktype in ("claim", "speculation", "corroborated_claim"),
    }
    if ktype == "fact":
        public_level = "confirmed"
    elif ktype == "corroborated_claim":
        public_level = "widely_reported"
    elif ktype == "claim":
        public_level = "rumour"
    elif ktype == "speculation":
        public_level = "chatter"
    else:
        public_level = "reported"
    gm_knows_more = is_user and ktype == "fact" and public_level != "confirmed"
    sl["knowledge_layers"] = layers
    sl["public_knowledge_level"] = sl.get("public_knowledge_level") or public_level
    sl["gm_knows_more"] = gm_knows_more
    sl["visibility"] = "public" if layers["public"] else ("team_only" if is_user else "private")
    graph = list(getattr(session, "knowledge_graph", None) or [])
    graph.append(
        {
            "world_event_id": sl.get("world_event_id"),
            "storyline_id": sl.get("storyline_id"),
            "team_id": tid,
            "player_id": sl.get("player_id"),
            "player_name": sl.get("player_name"),
            "headline": sl.get("headline"),
            "summary": sl.get("summary") or sl.get("description") or sl.get("short_summary"),
            "knowledge_type": ktype,
            "public_knowledge_level": sl.get("public_knowledge_level") or public_level,
            "source_label": sl.get("source_label") or sl.get("reporter_name") or "",
            "reporter_name": sl.get("reporter_name") or "",
            "outlet_name": sl.get("outlet_name") or "",
            "specialty": sl.get("narrative_angle") or sl.get("category"),
            "heat": sl.get("heat"),
            "category": sl.get("category"),
            "gm_knows_more": gm_knows_more,
            "calendar_iso": sl.get("calendar_iso"),
        }
    )
    session.knowledge_graph = graph[-250:]
    return sl


def _apply_market_media_tone(session: Any, sl: Dict[str, Any]) -> Dict[str, Any]:
    tid = str(sl.get("team_id") or getattr(session, "user_team_id") or "")
    prof = _market_profile_for_team(session, tid)
    mult = float(prof.get("pressure_mult") or 1.0)
    base_heat = int(sl.get("heat") or 0)
    sl["market_key"] = prof.get("market_key")
    sl["market_tone"] = prof.get("tone")
    sl["market_descriptor"] = prof.get("descriptor")
    sl["heat"] = int(_clamp(base_heat * mult, 5, 100))
    if mult >= 1.25 and not sl.get("short_summary"):
        sl["short_summary"] = str(sl.get("summary") or sl.get("headline") or "")
    return sl


def _agent_for_player(session: Any, player_id: str, rng: Optional[random.Random] = None) -> Dict[str, Any]:
    rel = dict(getattr(session, "agent_relationships", None) or {})
    pid = str(player_id or "")
    # One agent per player: the contract/negotiation engine's assignment
    # (player.agent_profile) is authoritative. This ledger used to pick its own
    # random agent, so leaks and negotiations could name two different agents.
    player = _player_from_roster(session, pid) if pid else None
    if player is not None:
        try:
            from app.sim_engine.franchise.player_agent_engine import ensure_player_agent  # noqa: WPS433

            aid = str((ensure_player_agent(player, session) or {}).get("id") or "")
        except Exception:
            aid = ""
        if aid in _AGENT_BY_ID:
            row = dict(rel.get(pid) or {"trust": 0.55, "gm_trust": 0.5})
            if row.get("agent_id") != aid:
                row["agent_id"] = aid
                rel[pid] = row
                session.agent_relationships = rel
            return _AGENT_BY_ID[aid]
    if pid and pid in rel:
        aid = str(rel[pid].get("agent_id") or "")
        if aid in _AGENT_BY_ID:
            return _AGENT_BY_ID[aid]
    r = rng or random.Random()
    agent = r.choice(PLAYER_AGENTS)
    if pid:
        rel[pid] = {"agent_id": agent["id"], "trust": 0.55, "gm_trust": 0.5}
        session.agent_relationships = rel
    return agent


def _maybe_agent_leak(session: Any, sl: Dict[str, Any], rng: Optional[random.Random] = None) -> None:
    """Agents occasionally leak partial truths — separate fact from public claim."""
    r = rng or random.Random()
    pid = str(sl.get("player_id") or "")
    if not pid:
        return
    agent = _agent_for_player(session, pid, r)
    leak = float(agent.get("leak_tendency") or 0.3)
    ctype = str(sl.get("cause_type") or "").upper()
    if ctype not in _CLAIM_CAUSE_TYPES and "trade" not in str(sl.get("category") or "").lower() and ctype not in (
        "CONTRACT_YEAR_HEAT",
        "PLAYER_ROLE_FRUSTRATION",
        "COACH_HOT_SEAT",
        "GM_JOB_SECURITY",
        "WINNING_CONCERN",
    ):
        return
    if r.random() > leak * 0.35:
        return
    posts = list(getattr(session, "social_posts", None) or [])
    reporter = _REPORTER_BY_ID.get("ellison", MEDIA_REPORTERS[0])
    posts.append(
        {
            "id": f"soc_leak_{uuid.uuid4().hex[:10]}",
            "arc_id": sl.get("arc_id"),
            "storyline_id": sl.get("storyline_id"),
            "author_type": "agent",
            "author_id": agent["id"],
            "author_name": agent["name"],
            "handle": f"@{agent['agency'].replace(' ', '')}",
            "verified": False,
            "text": "My client wants to stay — but we will explore every option.",
            "related_headline": str(sl.get("headline") or ""),
            "calendar_iso": sl.get("calendar_iso"),
            "heat": max(20, int(sl.get("heat") or 0) - 10),
            "knowledge_type": "claim",
            "leak_chain": [agent["id"], reporter["id"]],
            "likes": int(r.randint(400, 2400)),
            "reposts": int(r.randint(80, 600)),
            "replies": int(r.randint(120, 900)),
        }
    )
    session.social_posts = _trim_legacy_social_posts(posts, 200)


_PRESS_GOOD_WORDS = (
    "shuts out", "shutout", "hat trick", "milestone", "career-high", "career high", "breakout",
    "winning streak", "point streak", "goal streak", "on a run", "heater", "award", "named",
    "returns", "back in the lineup", "record", "wins", "scores", "first nhl", "clinch", "star of",
)
_PRESS_BAD_WORDS = (
    "slump", "drought", "injur", "benched", "scratched", "suspend", "struggl", "demand",
    "rumor", "rumour", "skid", "frustrat", "feud", "tension", "criticis", "cold", "losing",
    "concern", "doubt", "hot seat", "fired", "pointless", "minus", "upset", "angry", "goalless",
    "shopping", "shopped", "unhappy", "conduct", "arrest", "fight",
    "sidelined", "restless", "out with", "out for", "chants", "fire the", "boo", "slipping away",
    "frustrated", "blows up", "gone cold", "worst",
)
_PRESS_ROUTINE_WORDS = (
    "charity", "hospital", "community", "food-drive", "food drive", "fundraiser", "visit",
    "appearance", "youth camp", "school", "signs autographs", "first of the season",
    "practice", "morning skate", "birthday", "celebrity", "is a fan", "fan of", "celly",
    "personal goal", "recalled from", "assigned to", "trade offer from",
    "fans are", "fans slide", "fans climb", "rookie dinner", "dinner bill",
)


def _press_story_sentiment(sl: Dict[str, Any]) -> str:
    """good / bad from what the story is about. The tone field is mostly a writing style
    (narrative, analytical, chaos), so a shutout used to get 'how worried are you?'."""
    tone = str(sl.get("tone") or "").lower()
    if tone in ("positive", "hopeful"):
        return "good"
    if tone in ("negative", "outrage", "hostile", "critical"):
        return "bad"
    text = (str(sl.get("headline") or "") + " " + str(sl.get("summary") or "") + " " + str(sl.get("cause_type") or "")).lower()
    bad = sum(1 for w in _PRESS_BAD_WORDS if w in text)
    good = sum(1 for w in _PRESS_GOOD_WORDS if w in text)
    if bad > good:
        return "bad"
    if good > bad:
        return "good"
    return "bad" if str(sl.get("priority") or "") == "CRITICAL" else "good"


def _press_story_is_routine(sl: Dict[str, Any]) -> bool:
    """Community visits and first-goal blurbs don't bring the press to the GM."""
    text = (str(sl.get("headline") or "") + " " + str(sl.get("cause_type") or "")).lower()
    return any(w in text for w in _PRESS_ROUTINE_WORDS) or "COMMUNITY" in str(sl.get("cause_type") or "").upper()


def _press_topic_flags(sl: Dict[str, Any]) -> Dict[str, bool]:
    """Topic flags read from the story's cause and words, not only its category."""
    text = " ".join(
        str(sl.get(k) or "") for k in ("headline", "summary", "cause_type", "category", "type")
    ).lower()
    return {
        "injury": any(w in text for w in ("injur", "day-to-day", "long-term ir", "lower-body", "upper-body", " ir ")),
        "trade": any(w in text for w in ("trade", "rumor", "rumour", "shopp", "deadline", "demand")),
        "contract": any(w in text for w in ("contract", "extension", "re-sign", "resign", " ufa", " rfa", "cap hit", "negotiat")),
        "room": any(w in text for w in ("locker", "room", "teammate", "captain", "chemistry", "feud", "tension", "belonging")),
        "coach": any(w in text for w in ("coach", "hot seat", "system", "deployment", "benched", "scratched")),
    }


def _build_press_moment_context(session: Any, sl: Dict[str, Any]) -> Dict[str, Any]:
    """Snapshot team record / standings / storyline flags that drive press questions."""
    utid = str(getattr(session, "user_team_id", "") or "")
    w, l, o, rec = _team_record(session, utid)
    gp = max(0, w + l + o)
    win_pct = (w / gp) if gp else 0.0
    points_pct = ((w * 2 + o) / max(2, gp * 2)) if gp else 0.0
    ranks = _build_standings_rank_map(session)
    rank = int(ranks.get(utid) or 16)
    phase = str(getattr(session, "phase", "") or getattr(session, "ui_phase", "") or "regular")
    cause = str(sl.get("cause_type") or "").upper()
    category = str(sl.get("category") or "").lower()
    plid = str(sl.get("player_id") or "")
    trade_heat = 0
    if plid:
        player = _player_from_roster(session, plid)
        if player is not None:
            trade_heat = int(_ensure_player_storyline_state(player).get("trade_rumor_heat") or 0)
    topics = _press_topic_flags(sl)
    skind0, slen0 = _team_current_streak(session, utid)
    bad_story = _press_story_sentiment(sl) == "bad"

    triggers: Dict[str, bool] = {
        # A real skid is the current run of losses, not "4+ losses all season".
        "losing_skid": gp >= TEAM_GP_MIN and skind0 == "L" and slen0 >= 3,
        "cold_record": gp >= 8 and win_pct <= 0.42,
        "win_streak": gp >= 8 and skind0 == "W" and slen0 >= 4,
        "hot_team": gp >= 8 and win_pct >= 0.58,
        "playoff_race": gp >= 35 and 6 <= rank <= 12,
        "playoff_spot": gp >= 20 and rank <= 6,
        "bottom_feeder": gp >= 15 and rank >= 24,
        "trade_rumors": trade_heat >= 10 or topics["trade"],
        "player_focus": bool(plid),
        "coach_pressure": (gp >= TEAM_GP_MIN and skind0 == "L" and slen0 >= 4)
        or (gp >= 8 and win_pct <= 0.42)
        or "COACH" in cause
        or (topics["coach"] and bad_story),
        "injury_news": topics["injury"],
        "contract_news": topics["contract"],
        "locker_room": topics["room"] and bad_story,
        "storyline_heat": int(sl.get("heat") or 0) >= 55,
        "preseason": gp == 0,
    }
    trigger_labels: List[Dict[str, Any]] = []
    skind, slen = _team_current_streak(session, utid)
    if triggers["losing_skid"]:
        trigger_labels.append(
            {
                "code": "losing_skid",
                "label": f"Losing skid — {slen} straight ({rec})" if skind == "L" and slen >= 3 else f"Losing skid ({rec})",
            }
        )
    if triggers["cold_record"] and not triggers["losing_skid"]:
        trigger_labels.append({"code": "cold_record", "label": f"Cold record ({rec})"})
    if triggers["win_streak"]:
        trigger_labels.append(
            {
                "code": "win_streak",
                "label": f"Winning run — {slen} straight ({rec})" if skind == "W" and slen >= 3 else f"Winning run ({rec})",
            }
        )
    elif triggers["hot_team"]:
        trigger_labels.append({"code": "hot_team", "label": f"Strong record ({rec})"})
    if triggers["playoff_race"]:
        trigger_labels.append({"code": "playoff_race", "label": f"Playoff race (rank #{rank})"})
    if triggers["playoff_spot"]:
        trigger_labels.append({"code": "playoff_spot", "label": f"Playoff position (#{rank})"})
    if triggers["bottom_feeder"]:
        trigger_labels.append({"code": "bottom_feeder", "label": f"Bottom of standings (#{rank})"})
    if triggers["trade_rumors"]:
        trigger_labels.append({"code": "trade_rumors", "label": "Trade rumor heat"})
    if triggers["coach_pressure"]:
        trigger_labels.append({"code": "coach_pressure", "label": "Coach scrutiny"})
    if triggers["injury_news"]:
        trigger_labels.append({"code": "injury_news", "label": "Injury storyline"})
    if triggers["contract_news"]:
        trigger_labels.append({"code": "contract_news", "label": "Contract storyline"})
    if triggers["locker_room"]:
        trigger_labels.append({"code": "locker_room", "label": "Locker-room tension"})
    if triggers["storyline_heat"]:
        trigger_labels.append({"code": "storyline_heat", "label": "High media heat"})

    return {
        "record": rec,
        "wins": w,
        "losses": l,
        "otl": o,
        "games_played": gp,
        "win_pct": round(win_pct, 3),
        "points_pct": round(points_pct, 3),
        "league_rank": rank,
        "phase": phase,
        "cause_type": cause,
        "category": category,
        "trade_rumor_heat": trade_heat,
        "triggers": triggers,
        "trigger_labels": trigger_labels,
        "sentiment": _press_story_sentiment(sl),
    }


def _press_resp(qid: str, rid: str, label: str, description: str, tone: str) -> Dict[str, Any]:
    spec = _press_response_spec(qid, rid)
    return {
        "id": rid,
        "label": label,
        "description": description,
        "tone": tone,
        "effects": dict(spec.get("storyline_effects") or {}),
        "effect_preview": _build_press_effect_preview(spec),
    }


def _press_story_question(sl: Dict[str, Any], pname: str, *, positive: bool) -> str:
    """A reporter's actual question about the story, not the headline pasted in (P5)."""
    import re as _re

    head = str(sl.get("headline") or "")
    nums = _re.findall(r"\(([^)]*\d[^)]*)\)", head)
    figure = f" ({nums[0]})" if nums else ""
    has_player = bool(sl.get("player_id"))
    seed = _u_seed("pressq", sl.get("storyline_id"), head)
    if positive:
        pool = (
            [
                f"{pname} has been on a run{figure}. What changed for him?",
                f"Everyone's asking about {pname}{figure}. Is this the real level, or a hot stretch?",
                f"What are you seeing from {pname} behind the scenes that explains this{figure}?",
                f"Does {pname}'s play{figure} change his role going forward?",
            ]
            if has_player
            else [
                f"Things are clicking{figure}. What's behind it?",
                f"Is this group better than people thought{figure}?",
                f"What's the message to the room so this doesn't slip{figure}?",
            ]
        )
    else:
        pool = (
            [
                f"How worried are you about {pname}{figure}?",
                f"{pname}'s been under the microscope{figure}. What's your read on it?",
                f"Is {pname}'s situation affecting the room{figure}? What happens next?",
                f"Do you still have full confidence in {pname}{figure}?",
            ]
            if has_player
            else [
                f"Something's off{figure}. What are you going to do about it?",
                f"How much of this is on management{figure}?",
                f"Is the room still with the coaching staff{figure}?",
            ]
        )
    return pool[seed % len(pool)]


def _build_press_questions(sl: Dict[str, Any], session: Any, ctx: Optional[Dict[str, Any]] = None, _raw: bool = False) -> List[Any]:
    """Pick 2-3 press questions based on record, standings, and storyline moment."""
    headline = str(sl.get("headline") or "the situation")
    pname = str(sl.get("player_name") or "the player")
    reporter = _pick_reporter_for_storyline(sl, session)
    moment = dict(ctx or _build_press_moment_context(session, sl))
    triggers = dict(moment.get("triggers") or {})
    rec = str(moment.get("record") or "0-0-0")
    rank = int(moment.get("league_rank") or 16)

    def _q(
        qid: str,
        rep: Dict[str, Any],
        question: str,
        responses: List[Tuple[str, str, str, str]],
        requires: List[str],
        priority: int,
    ) -> Tuple[int, Dict[str, Any]]:
        active_tags = [code for code in requires if triggers.get(code)]
        return priority, {
            "id": qid,
            "reporter_id": rep["id"],
            "reporter_name": rep["name"],
            "outlet": rep.get("outlet") or "",
            "question": question,
            "requires_triggers": requires,
            "context_tags": active_tags,
            "responses": [_press_resp(qid, rid, label, desc, tone) for rid, label, desc, tone in responses],
        }

    ellison = _REPORTER_BY_ID.get("ellison", MEDIA_REPORTERS[0])
    candidates: List[Tuple[int, Dict[str, Any]]] = []

    if triggers.get("losing_skid") or triggers.get("cold_record"):
        candidates.append(
            _q(
                "q_record_losing",
                reporter,
                f"Your team sits at {rec}. What's your message to fans who are losing patience?",
                [
                    ("stay_course", "Stay the course", "Ask for patience — the process is intact.", "firm"),
                    ("acknowledge", "Acknowledge the skid", "Own the results without overreacting.", "diplomatic"),
                    ("changes", "Hint at changes", "Signal that something may give.", "honest"),
                ],
                ["losing_skid", "cold_record"],
                90,
            )
        )
    if triggers.get("win_streak") or triggers.get("hot_team"):
        candidates.append(
            _q(
                "q_record_winning",
                reporter,
                f"At {rec}, the room looks confident. How do you keep this run going?",
                [
                    ("credit_team", "Credit the room", "Praise buy-in and compete level.", "diplomatic"),
                    ("stay_humble", "Stay humble", "Downplay the streak — stay process-driven.", "neutral"),
                    ("raise_bar", "Raise the standard", "Push for more even while winning.", "firm"),
                ],
                ["win_streak", "hot_team"],
                88,
            )
        )
    if triggers.get("playoff_race") or triggers.get("playoff_spot"):
        candidates.append(
            _q(
                "q_playoff",
                reporter,
                f"With a {rec} record and playoff positioning on the line (rank #{rank}), what's the priority?",
                [
                    ("push_hard", "Push for the postseason", "Make the playoff race the clear focus.", "firm"),
                    ("one_game", "One game at a time", "Avoid looking too far ahead.", "neutral"),
                    ("honest_health", "Address health honestly", "Talk injuries and availability straight.", "diplomatic"),
                ],
                ["playoff_race", "playoff_spot"],
                84,
            )
        )
    if triggers.get("bottom_feeder"):
        candidates.append(
            _q(
                "q_rebuild",
                reporter,
                f"Sitting {rec} near the basement, are you still trying to win now or playing the long game?",
                [
                    ("compete", "We are competing", "Reject the tank narrative publicly.", "firm"),
                    ("honest_build", "Honest rebuild talk", "Frame the season as a development year.", "honest"),
                    ("deflect_future", "Deflect", "Refuse to label the season.", "neutral"),
                ],
                ["bottom_feeder"],
                80,
            )
        )
    if triggers.get("trade_rumors") and triggers.get("player_focus"):
        candidates.append(
            _q(
                "q_trade",
                ellison,
                f"Can you deny trade rumours swirling around {pname}?",
                [
                    ("deny", "Deny actively shopping", "State he is not being shopped.", "firm"),
                    ("neither_confirm", "Neither confirm nor deny", "Classic GM dodge — heat may rise.", "neutral"),
                    ("listen", "Acknowledge calls", "Admit teams have inquired.", "honest"),
                ],
                ["trade_rumors", "player_focus"],
                86,
            )
        )
    if triggers.get("coach_pressure"):
        candidates.append(
            _q(
                "q_coach",
                reporter,
                f"With the team at {rec}, do you still have full confidence in your coaching staff?",
                [
                    ("deflect", "Deflect", "Keep internal matters internal.", "neutral"),
                    ("support_staff", "Back the staff", "Reaffirm confidence in coaching decisions.", "firm"),
                    *(
                        [("support_player", f"Back {pname}", f"Publicly support {pname}.", "diplomatic")]
                        if sl.get("player_id")
                        else []
                    ),
                    ("no_comment", "Decline comment", "Silence — media will interpret.", "cold"),
                ],
                ["coach_pressure"],
                82,
            )
        )
    if triggers.get("injury_news"):
        candidates.append(
            _q(
                "q_injury",
                reporter,
                (
                    f"What can you share about {pname}'s status and the impact on the lineup?"
                    if sl.get("player_id")
                    else "What's the injury picture, and how does the lineup hold up?"
                ),
                [
                    ("optimistic", "Optimistic timeline", "Reassure without overpromising.", "diplomatic"),
                    ("no_timeline", "No timeline yet", "Keep details internal for now.", "neutral"),
                    ("transparent", "Be transparent", "Give the room a clear injury update.", "honest"),
                ],
                ["injury_news"],
                78,
            )
        )
    if triggers.get("contract_news") and triggers.get("player_focus"):
        candidates.append(
            _q(
                "q_contract",
                ellison,
                f"Where do contract talks stand with {pname}?",
                [
                    ("fair_talks", "Talks are ongoing", "Signal good-faith negotiations.", "diplomatic"),
                    ("focus_hockey", "Focus on hockey", "Deflect money questions.", "neutral"),
                    ("no_comment", "No comment", "Shut down contract speculation.", "cold"),
                ],
                ["contract_news", "player_focus"],
                76,
            )
        )
    if triggers.get("locker_room"):
        candidates.append(
            _q(
                "q_locker_room",
                reporter,
                "There is tension in the room. How united is this group right now?",
                [
                    ("united", "We are united", "Push a togetherness message.", "firm"),
                    ("internal", "Handle it internally", "Decline to air dirty laundry.", "neutral"),
                    ("accountability", "Demand accountability", "Call for standards publicly.", "honest"),
                ],
                ["locker_room"],
                74,
            )
        )

    if str(moment.get("sentiment") or _press_story_sentiment(sl)) == "good":
        candidates.append(
            _q(
                "q_story_good",
                reporter,
                _press_story_question(sl, pname, positive=True),
                [
                    ("praise", f"Praise {pname} publicly" if sl.get("player_id") else "Praise the group", "Give him the credit — confidence and goodwill rise.", "diplomatic"),
                    ("temper", "Keep expectations in check", "Stay measured — keeps him focused, less hype.", "neutral"),
                    ("credit_staff", "Credit the coaching staff", "Share the credit with the staff and system.", "firm"),
                ],
                ["storyline_heat", "player_focus"],
                72,
            )
        )
    else:
        candidates.append(
            _q(
                "q_story_concern",
                reporter,
                _press_story_question(sl, pname, positive=False),
                [
                    ("address", "Address it head-on", "Own the issue publicly and lay out a plan.", "honest"),
                    ("support_player", f"Back {pname}" if sl.get("player_id") else "Back the group", "Public vote of confidence.", "diplomatic"),
                    ("internal", "Handle it internally", "Don't air it out — the story lingers a bit.", "neutral"),
                    ("no_comment", "Decline comment", "Silence — the media fills the gap.", "cold"),
                ],
                ["storyline_heat", "player_focus"],
                70,
            )
        )
    candidates.append(
        _q(
            "q_fan_message",
            reporter,
            (
                "Camp is open. What should fans expect from this group?"
                if triggers.get("preseason")
                else f"Looking at the big picture at {rec}, what should fans take from this moment?"
            ),
            [
                ("trust_process", "Trust the process", "Ask for patience with the plan.", "neutral"),
                ("compete_daily", "Compete every night", "Focus on daily standards.", "firm"),
                ("no_comment", "Decline comment", "End the availability early.", "cold"),
            ],
            [],
            55,
        )
    )

    if _raw:
        return candidates
    candidates.sort(key=lambda row: -row[0])
    selected: List[Dict[str, Any]] = []
    seen_ids: set = set()
    # The story that called the availability always gets asked first — otherwise a
    # hot-streak presser was three generic questions about the team record.
    for _prio, question in candidates:
        if str(question.get("id") or "") in ("q_story_good", "q_story_concern"):
            question = dict(question)
            question["context_tags"] = list(question.get("context_tags") or []) or ["storyline_heat"]
            selected.append(question)
            seen_ids.add(str(question.get("id")))
            break
    # Coach-confidence and losing-record questions say the same thing; ask only one.
    if any(str(q.get("id")) == "q_record_losing" for _p, q in candidates):
        seen_ids.add("q_coach")
    for _prio, question in candidates:
        qid = str(question.get("id") or "")
        if not qid or qid in seen_ids:
            continue
        # Require at least one trigger match when triggers are listed, except fallback fan message.
        requires = list(question.get("requires_triggers") or [])
        if requires and not question.get("context_tags"):
            continue
        seen_ids.add(qid)
        selected.append(question)
        if len(selected) >= 3:
            break

    if not selected:
        selected.append(candidates[-1][1])
    return selected[:3]


def _press_answer_headline(question_id: str, response_id: str, entry: Dict[str, Any], tone: str) -> str:
    pname = str(entry.get("player_name") or "player")
    rec = str((entry.get("context") or {}).get("record") or "")
    qid = str(question_id or "")
    rid = str(response_id or "")
    by_pair = {
        ("q_record_losing", "stay_course"): f"GM asks for patience despite {rec} record",
        ("q_record_losing", "acknowledge"): f"GM acknowledges tough stretch at {rec}",
        ("q_record_losing", "changes"): "GM hints changes may be coming",
        ("q_record_winning", "credit_team"): f"GM credits room during {rec} run",
        ("q_record_winning", "raise_bar"): "GM raises standard during winning stretch",
        ("q_playoff", "push_hard"): "GM makes playoff push the clear priority",
        ("q_rebuild", "honest_build"): "GM frames season as long-term build",
        ("q_injury", "transparent"): f"GM gives injury update on {pname}",
        ("q_contract", "fair_talks"): f"GM says contract talks ongoing with {pname}",
        ("q_locker_room", "accountability"): "GM calls for locker-room accountability",
        ("q_rebuild", "compete"): "GM rejects tank talk: 'We are competing'",
        ("q_rebuild", "deflect_future"): "GM won't put a label on the season",
        ("q_record_winning", "stay_humble"): "GM keeps winning run in perspective",
        ("q_playoff", "one_game"): "GM: 'One game at a time'",
        ("q_playoff", "honest_health"): "GM gives honest health update ahead of stretch run",
        ("q_injury", "optimistic"): f"GM optimistic on {pname}'s return",
        ("q_injury", "no_timeline"): f"No timeline yet for {pname}",
        ("q_contract", "focus_hockey"): f"GM steers questions away from {pname}'s contract",
        ("q_contract", "no_comment"): f"GM won't discuss {pname}'s contract",
        ("q_locker_room", "united"): "GM insists the room is united",
        ("q_locker_room", "internal"): "GM keeps locker-room issues in-house",
        ("q_fan_message", "compete_daily"): "GM promises a compete level fans can count on",
        ("q_story_good", "praise"): f"GM heaps praise on {pname}",
        ("q_story_good", "temper"): f"GM keeps expectations in check for {pname}",
        ("q_story_good", "credit_staff"): "GM credits coaching staff",
        ("q_story_concern", "address"): "GM addresses concerns head-on",
        ("q_story_concern", "support_player"): f"GM publicly backs {pname}",
        ("q_story_concern", "internal"): "GM keeps it in-house",
        ("q_story_concern", "no_comment"): "GM declines comment — story gains traction",
    }
    if (qid, rid) in by_pair:
        return by_pair[(qid, rid)]
    fallback = {
        "deflect": "GM deflects questions amid growing media pressure",
        "support_staff": "GM strongly backs coaching staff",
        "support_player": f"GM publicly backs {pname}",
        "no_comment": "GM declines comment — story gains traction",
        "deny": "GM denies active trade talks",
        "neither_confirm": "GM refuses to deny trade speculation",
        "listen": "GM acknowledges trade interest",
        "stay_course": f"GM urges patience with {rec} record",
        "credit_team": "GM credits team compete level",
        "trust_process": "GM asks fans to trust the process",
        "clarify": "Pressed by reporters, GM clarifies",
        "stand_by": "GM stands by his answer",
        "shut_down": "GM shuts down follow-up questions",
    }
    return fallback.get(rid, fallback.get(tone, "GM addresses media"))


_PRESS_QUESTION_ALIASES: Dict[str, str] = {
    "q_storyline": "q_coach",
    "q_fan_message": "q_coach",
}


_PRESS_RESPONSE_SPECS: Dict[str, Dict[str, Any]] = {
    "q_coach:deflect": {
        "storyline_effects": {"media_pressure": 2, "fan_confidence": -1},
        "entity": {"state.media_stress": 4, "state.morale": -1},
        "reporter": {"friction": 3, "trust": -2},
        "fan_engagement": -0.8,
        "heat_delta": -2,
    },
    "q_coach:support_staff": {
        "storyline_effects": {"media_pressure": -3, "fan_confidence": 2, "coach_security": 3},
        "entity": {"state.coach_trust": 4},
        "team": {"unity": 3, "confidence": 2},
        "reporter": {"trust": 2, "friction": -1},
        "fan_engagement": 1.2,
        "heat_delta": -8,
    },
    "q_coach:support_player": {
        "storyline_effects": {"media_pressure": -3, "player_confidence": 4, "fan_confidence": 2},
        "entity": {"state.gm_trust": 6, "state.morale": 4, "state.confidence": 3, "state.media_stress": -3},
        "reporter": {"trust": 3, "friction": -2, "access": 2},
        "fan_engagement": 1.5,
        "heat_delta": -10,
    },
    "q_coach:no_comment": {
        "storyline_effects": {"media_pressure": 6, "fan_confidence": -4, "player_morale": -2},
        "entity": {"state.media_stress": 6, "state.gm_trust": -4, "state.morale": -2},
        "reporter": {"friction": 5, "access": -3, "trust": -3},
        "fan_engagement": -1.5,
        "heat_delta": 6,
    },
    "q_trade:deny": {
        "storyline_effects": {"media_pressure": -2, "trade_market_heat": -4},
        "entity": {"state.media_stress": -2, "state.gm_trust": 2},
        "trade_rumor_heat": -10,
        "reporter": {"trust": 1},
        "fan_engagement": 0.6,
        "heat_delta": -6,
    },
    "q_trade:neither_confirm": {
        "storyline_effects": {"media_pressure": 4, "trade_market_heat": 3},
        "entity": {"state.morale": -2, "state.media_stress": 3},
        "trade_rumor_heat": 8,
        "reporter": {"friction": 2},
        "fan_engagement": -0.5,
        "heat_delta": 4,
    },
    "q_trade:listen": {
        "storyline_effects": {"media_pressure": 3, "trade_market_heat": 6, "player_morale": -4},
        "entity": {"state.gm_trust": -5, "state.morale": -5, "state.media_stress": 4},
        "trade_rumor_heat": 14,
        "reporter": {"trust": 4, "access": 3},
        "fan_engagement": -1.2,
        "heat_delta": 3,
    },
    # Losing record questions
    "q_record_losing:stay_course": {
        "storyline_effects": {"media_pressure": 3, "fan_confidence": -2, "team_morale": 1},
        "entity": {"state.media_stress": 2},
        "team": {"unity": 1},
        "fan_engagement": -0.6,
        "heat_delta": -2,
    },
    "q_record_losing:acknowledge": {
        "storyline_effects": {"media_pressure": -1, "fan_confidence": 1, "team_morale": 2},
        "entity": {"state.gm_trust": 3, "state.media_stress": -2},
        "reporter": {"trust": 2},
        "fan_engagement": 0.8,
        "heat_delta": -5,
    },
    "q_record_losing:changes": {
        "storyline_effects": {"media_pressure": 5, "team_morale": -2, "coach_security": -3},
        "entity": {"state.media_stress": 4, "state.morale": -2},
        "team": {"tension": 4, "accountability": 3},
        "reporter": {"access": 3},
        "fan_engagement": 0.4,
        "heat_delta": 4,
    },
    # Winning record questions
    "q_record_winning:credit_team": {
        "storyline_effects": {"media_pressure": -3, "fan_confidence": 3, "team_morale": 4},
        "entity": {"state.morale": 3, "state.belonging": 3},
        "team": {"unity": 4, "confidence": 3},
        "fan_engagement": 1.8,
        "heat_delta": -8,
    },
    "q_record_winning:stay_humble": {
        "storyline_effects": {"media_pressure": -2, "fan_confidence": 1},
        "entity": {"state.focus": 2},
        "team": {"confidence": 1},
        "heat_delta": -4,
    },
    "q_record_winning:raise_bar": {
        "storyline_effects": {"media_pressure": 1, "team_morale": 1},
        "entity": {"state.focus": 4},
        "team": {"accountability": 3},
        "heat_delta": -2,
    },
    # Playoff race
    "q_playoff:push_hard": {
        "storyline_effects": {"fan_confidence": 2, "team_morale": 3, "media_pressure": 1},
        "entity": {"state.morale": 2, "state.focus": 3},
        "team": {"unity": 2},
        "fan_engagement": 1.4,
        "heat_delta": -4,
    },
    "q_playoff:one_game": {
        "storyline_effects": {"media_pressure": -2, "team_morale": 1},
        "entity": {"state.focus": 2},
        "heat_delta": -3,
    },
    "q_playoff:honest_health": {
        "storyline_effects": {"media_pressure": -1, "fan_confidence": 1},
        "entity": {"state.gm_trust": 3, "state.media_stress": -2},
        "reporter": {"trust": 2},
        "heat_delta": -5,
    },
    # Rebuild / bottom feeder
    "q_rebuild:compete": {
        "storyline_effects": {"fan_confidence": 1, "team_morale": 2, "media_pressure": 2},
        "entity": {"state.morale": 2, "state.focus": 2},
        "team": {"unity": 2},
        "heat_delta": -1,
    },
    "q_rebuild:honest_build": {
        "storyline_effects": {"media_pressure": 3, "fan_confidence": -2, "owner_patience": 2},
        "entity": {"state.gm_trust": 2, "state.media_stress": 2},
        "fan_engagement": -0.8,
        "heat_delta": 2,
    },
    "q_rebuild:deflect_future": {
        "storyline_effects": {"media_pressure": 4, "fan_confidence": -1},
        "entity": {"state.media_stress": 3},
        "heat_delta": 1,
    },
    # Injury
    "q_injury:optimistic": {
        "storyline_effects": {"media_pressure": -2, "fan_confidence": 2},
        "entity": {"state.morale": 2, "state.gm_trust": 2, "state.media_stress": -2},
        "heat_delta": -6,
    },
    "q_injury:no_timeline": {
        "storyline_effects": {"media_pressure": 2, "fan_confidence": -1},
        "entity": {"state.media_stress": 2},
        "reporter": {"friction": 2},
        "heat_delta": 0,
    },
    "q_injury:transparent": {
        "storyline_effects": {"media_pressure": -3, "fan_confidence": 2},
        "entity": {"state.gm_trust": 4, "state.media_stress": -3},
        "reporter": {"trust": 3, "access": 2},
        "heat_delta": -7,
    },
    # Contract
    "q_contract:fair_talks": {
        "storyline_effects": {"media_pressure": -2, "fan_confidence": 1},
        "entity": {"state.gm_trust": 4, "state.morale": 2},
        "heat_delta": -5,
    },
    "q_contract:focus_hockey": {
        "storyline_effects": {"media_pressure": 1},
        "entity": {"state.focus": 2},
        "heat_delta": -2,
    },
    "q_contract:no_comment": {
        "storyline_effects": {"media_pressure": 4, "fan_confidence": -2},
        "entity": {"state.media_stress": 4, "state.gm_trust": -2},
        "heat_delta": 3,
    },
    # Locker room
    "q_locker_room:united": {
        "storyline_effects": {"team_morale": 3, "room_tension": -3, "fan_confidence": 1},
        "entity": {"state.belonging": 4, "state.morale": 2},
        "team": {"unity": 4, "tension": -4},
        "heat_delta": -6,
    },
    "q_locker_room:internal": {
        "storyline_effects": {"media_pressure": 2, "room_tension": 1},
        "entity": {"state.media_stress": 2},
        "heat_delta": 0,
    },
    "q_locker_room:accountability": {
        "storyline_effects": {"team_morale": -1, "room_tension": -2, "media_pressure": 2},
        "entity": {"state.focus": 3},
        "team": {"accountability": 5, "tension": -2},
        "heat_delta": -3,
    },
    # Story-specific (good news)
    "q_story_good:praise": {
        "storyline_effects": {"media_pressure": -2, "player_confidence": 4, "fan_confidence": 2},
        "entity": {"state.confidence": 4, "state.morale": 3, "state.gm_trust": 3},
        "reporter": {"trust": 2},
        "fan_engagement": 1.2,
        "heat_delta": -4,
    },
    "q_story_good:temper": {
        "storyline_effects": {"media_pressure": -3},
        "entity": {"state.focus": 4, "state.media_stress": -2},
        "heat_delta": -6,
    },
    "q_story_good:credit_staff": {
        "storyline_effects": {"coach_security": 3, "fan_confidence": 1},
        "entity": {"state.coach_trust": 3, "state.morale": 1},
        "team": {"unity": 2},
        "heat_delta": -4,
    },
    # Story-specific (concern)
    "q_story_concern:address": {
        "storyline_effects": {"media_pressure": -2, "fan_confidence": 2},
        "entity": {"state.gm_trust": 2, "state.focus": 2, "state.media_stress": 1},
        "reporter": {"trust": 3, "access": 2},
        "fan_engagement": 1.0,
        "heat_delta": -8,
    },
    "q_story_concern:support_player": {
        "storyline_effects": {"media_pressure": -3, "player_confidence": 4, "fan_confidence": 1},
        "entity": {"state.gm_trust": 6, "state.morale": 4, "state.confidence": 3, "state.media_stress": -3},
        "reporter": {"trust": 2, "friction": -1},
        "fan_engagement": 0.8,
        "heat_delta": -6,
    },
    "q_story_concern:internal": {
        "storyline_effects": {"media_pressure": 1},
        "entity": {"state.media_stress": 1},
        "reporter": {"friction": 1},
        "heat_delta": -1,
    },
    "q_story_concern:no_comment": {
        "storyline_effects": {"media_pressure": 5, "fan_confidence": -3},
        "entity": {"state.media_stress": 5, "state.gm_trust": -3},
        "reporter": {"friction": 4, "access": -2},
        "fan_engagement": -1.2,
        "heat_delta": 5,
    },
    # Fan message fallback
    "q_fan_message:trust_process": {
        "storyline_effects": {"media_pressure": 1, "fan_confidence": 1},
        "entity": {"state.gm_trust": 2},
        "heat_delta": -2,
    },
    "q_fan_message:compete_daily": {
        "storyline_effects": {"team_morale": 2, "fan_confidence": 1},
        "entity": {"state.focus": 3},
        "team": {"accountability": 2},
        "heat_delta": -3,
    },
    "q_fan_message:no_comment": {
        "storyline_effects": {"media_pressure": 5, "fan_confidence": -3},
        "entity": {"state.media_stress": 5, "state.gm_trust": -3},
        "heat_delta": 5,
    },
}


# P3: trade-offs layered on top of the base specs so no answer is a free win and no
# answer is pure loss. Shielding a player, praising him or circling the wagons all cost
# something somewhere else (the room, his focus, your credibility with the beat).
_PRESS_RESPONSE_SPECS.update({
    "q_followup:clarify": {
        "storyline_effects": {"media_pressure": -3, "fan_confidence": 1},
        "entity": {"state.media_stress": -2, "state.gm_trust": 2},
        "reporter": {"trust": 3, "friction": -2},
        "heat_delta": -8,
    },
    "q_followup:stand_by": {
        "storyline_effects": {"media_pressure": 2},
        "entity": {"state.media_stress": 2},
        "reporter": {"friction": 2},
        "heat_delta": 2,
    },
    "q_followup:shut_down": {
        "storyline_effects": {"media_pressure": 4, "fan_confidence": -2},
        "entity": {"state.media_stress": 3, "state.gm_trust": -2},
        "reporter": {"friction": 5, "access": -2},
        "fan_engagement": -0.6,
        "heat_delta": 5,
    },
    "q_followup_trade:clarify": {
        "storyline_effects": {"media_pressure": -3, "trade_market_heat": -3},
        "entity": {"state.media_stress": -3, "state.gm_trust": 3},
        "reporter": {"trust": 3, "friction": -2},
        "trade_rumor_heat": -8,
        "heat_delta": -8,
    },
    "q_followup_trade:stand_by": {
        "storyline_effects": {"media_pressure": 2, "trade_market_heat": 2},
        "entity": {"state.media_stress": 3},
        "trade_rumor_heat": 4,
        "heat_delta": 2,
    },
    "q_followup_trade:shut_down": {
        "storyline_effects": {"media_pressure": 4, "trade_market_heat": 4},
        "entity": {"state.media_stress": 4, "state.gm_trust": -3},
        "reporter": {"friction": 5},
        "trade_rumor_heat": 8,
        "heat_delta": 5,
    },
})


_PRESS_TRADEOFFS: Dict[str, Dict[str, Any]] = {
    "q_coach:support_player": {"team": {"tension": 2}, "storyline_effects": {"coach_security": -2}},
    "q_coach:support_staff": {"entity": {"state.gm_trust": -3}},
    "q_coach:deflect": {"entity": {"state.focus": 1}},
    "q_trade:deny": {"reporter": {"trust": -2, "friction": 1}},
    "q_trade:listen": {"storyline_effects": {"fan_confidence": 1}},
    "q_trade:neither_confirm": {"entity": {"state.focus": 1}},
    "q_record_losing:stay_course": {"team": {"unity": 2}},
    "q_record_losing:acknowledge": {"team": {"accountability": -2}},
    "q_record_winning:credit_team": {"entity": {"state.focus": -2}, "team": {"accountability": -2}},
    "q_record_winning:raise_bar": {"entity": {"state.morale": -1}, "team": {"tension": 1}},
    "q_playoff:push_hard": {"entity": {"state.energy": -3}, "team": {"tension": 1}},
    "q_playoff:honest_health": {"storyline_effects": {"fan_confidence": -1}},
    "q_rebuild:compete": {"storyline_effects": {"owner_patience": -1}},
    "q_injury:optimistic": {"entity": {"state.focus": -2}, "reporter": {"friction": 1}},
    "q_injury:transparent": {"storyline_effects": {"trade_market_heat": 2}},
    "q_contract:fair_talks": {"entity": {"state.focus": -1}, "storyline_effects": {"media_pressure": 1}},
    "q_locker_room:united": {"team": {"accountability": -3}},
    "q_locker_room:internal": {"team": {"unity": 2}},
    "q_story_good:praise": {"entity": {"state.media_stress": 1}, "team": {"tension": 1}},
    "q_story_good:temper": {"entity": {"state.morale": -1}},
    "q_story_good:credit_staff": {"entity": {"state.confidence": -1}},
    "q_story_concern:support_player": {"team": {"accountability": -3}, "storyline_effects": {"fan_confidence": -2}},
    "q_story_concern:address": {"entity": {"state.morale": -1}},
    "q_fan_message:trust_process": {"storyline_effects": {"owner_patience": -1}},
    "q_fan_message:compete_daily": {"entity": {"state.energy": -2}},
}


def _merge_press_tradeoff(spec: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in spec.items()}
    for bucket, deltas in (extra or {}).items():
        if isinstance(deltas, dict):
            cur = dict(out.get(bucket) or {})
            for k, v in deltas.items():
                cur[k] = float(cur.get(k, 0) or 0) + float(v)
            out[bucket] = cur
        else:
            out[bucket] = deltas
    return out


def _press_response_spec(question_id: str, response_id: str) -> Dict[str, Any]:
    qid = str(question_id or "")
    rid = str(response_id or "")
    key = f"{qid}:{rid}"
    if key in _PRESS_RESPONSE_SPECS:
        return _merge_press_tradeoff(dict(_PRESS_RESPONSE_SPECS[key]), _PRESS_TRADEOFFS.get(key) or {})
    alias = _PRESS_QUESTION_ALIASES.get(qid)
    if alias:
        alias_key = f"{alias}:{rid}"
        if alias_key in _PRESS_RESPONSE_SPECS:
            return _merge_press_tradeoff(dict(_PRESS_RESPONSE_SPECS[alias_key]), _PRESS_TRADEOFFS.get(alias_key) or {})
    rid_l = rid.lower()
    if any(token in rid_l for token in ("no_comment", "cold", "silence", "decline")):
        return {
            "storyline_effects": {"media_pressure": 2, "fan_confidence": -2},
            "heat_delta": 4,
            "entity": {"state.media_stress": 2},
        }
    if any(token in rid_l for token in ("firm", "honest", "diplomatic", "support")):
        return {
            "storyline_effects": {"fan_confidence": 1, "player_morale": 1},
            "heat_delta": -4,
            "entity": {"state.gm_trust": 1, "state.morale": 1},
        }
    return {
        "storyline_effects": {"media_pressure": 1},
        "heat_delta": -1,
        "entity": {"state.media_stress": 1},
    }


def _build_press_effect_preview(spec: Dict[str, Any]) -> str:
    parts: List[str] = []
    storyline_effects = dict(spec.get("storyline_effects") or {})
    if spec.get("entity"):
        # The same player confidence / morale shows once, through the profile row.
        storyline_effects.pop("player_confidence", None)
        storyline_effects.pop("player_morale", None)
    if storyline_effects:
        parts.append(_effect_summary(storyline_effects))
    entity_labels = {
        "state.gm_trust": "GM trust",
        "state.morale": "Morale",
        "state.confidence": "Confidence",
        "state.media_stress": "Media stress",
        "state.coach_trust": "Coach trust",
    }
    entity_parts: List[str] = []
    for key, value in (spec.get("entity") or {}).items():
        try:
            delta = float(value)
        except (TypeError, ValueError):
            continue
        if abs(delta) < 0.01:
            continue
        label = entity_labels.get(str(key), str(key).replace("state.", "").replace("_", " ").title())
        sign = "+" if delta > 0 else ""
        entity_parts.append(f"{label} {sign}{delta:.0f}")
    if entity_parts:
        parts.append(" · ".join(entity_parts))
    team_labels = {"unity": "Room unity", "confidence": "Team confidence"}
    team_parts: List[str] = []
    for key, value in (spec.get("team") or {}).items():
        try:
            delta = float(value)
        except (TypeError, ValueError):
            continue
        if abs(delta) < 0.01:
            continue
        team_parts.append(f"{team_labels.get(str(key), str(key).replace('_', ' ').title())} {'+' if delta > 0 else ''}{delta:.0f}")
    if team_parts:
        parts.append(" · ".join(team_parts))
    trade_delta = spec.get("trade_rumor_heat")
    if trade_delta not in (None, 0):
        sign = "+" if int(trade_delta) > 0 else ""
        parts.append(f"Trade rumor heat {sign}{int(trade_delta)}")
    heat_delta = spec.get("heat_delta")
    if heat_delta not in (None, 0):
        sign = "+" if int(heat_delta) > 0 else ""
        parts.append(f"Story heat {sign}{int(heat_delta)}")
    return " · ".join(p for p in parts if p) or "No lasting effect"


def _apply_press_response_effects(
    session: Any,
    entry: Dict[str, Any],
    question: Dict[str, Any],
    response: Dict[str, Any],
    spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply press answer consequences to player, team, media, and trade rumor state."""
    receipts: Dict[str, Any] = {"profiles": [], "team": [], "media": [], "reporter": [], "relationships": []}
    utid = str(getattr(session, "user_team_id", "") or "")
    plid = str(entry.get("player_id") or "")
    player = _player_from_roster(session, plid) if plid else None

    storyline_effects = dict(spec.get("storyline_effects") or {})
    if storyline_effects and utid:
        _apply_storyline_effects(session, utid, plid, storyline_effects)
        # Everything the preview promised is reported back, not just the player rows.
        for key, val in storyline_effects.items():
            if key in ("player_confidence", "player_morale") and spec.get("entity"):
                continue  # shown once, through the player's own profile row
            try:
                fv = float(val)
            except (TypeError, ValueError):
                continue
            if abs(fv) >= 0.01:
                receipts["media"].append({"field": _EFFECT_LABELS.get(key, key.replace("_", " ").title()), "delta": fv})

    if plid:
        _u_sync_player_entities(session, player_id=plid, team_id=utid or None)
        entity = (getattr(session, "universe_players", None) or {}).get(plid) or {}
        for field, delta in (spec.get("entity") or {}).items():
            receipt = _u_apply_profile_delta(entity, str(field), float(delta))
            receipt["player_id"] = plid
            receipts["profiles"].append(receipt)
        if "state.morale" in (spec.get("entity") or {}):
            _u_push_morale_to_player(session, plid, float((entity.get("state") or {}).get("morale", 55) or 55))
    elif utid and spec.get("entity"):
        # A message to the whole room lands on everyone, at a third of the strength (P8).
        ents = getattr(session, "universe_players", None) or {}
        team = (getattr(session, "team_by_id", None) or {}).get(utid)
        touched = 0
        for pl in list(getattr(team, "roster", None) or []):
            ent = ents.get(str(getattr(pl, "id", "") or ""))
            if not isinstance(ent, dict):
                continue
            for field, delta in (spec.get("entity") or {}).items():
                _u_apply_profile_delta(ent, str(field), float(delta) * 0.35)
            if "state.morale" in (spec.get("entity") or {}):
                _u_push_morale_to_player(session, str(getattr(pl, "id", "")), float((ent.get("state") or {}).get("morale", 55) or 55))
            touched += 1
        if touched:
            receipts["relationships"] = [{"summary": f"Heard by {touched} players (a third of the effect each)"}]

    if player is not None and spec.get("trade_rumor_heat"):
        pst = _ensure_player_storyline_state(player)
        before = int(pst.get("trade_rumor_heat") or 0)
        after = max(0, min(100, before + int(spec["trade_rumor_heat"])))
        pst["trade_rumor_heat"] = after
        receipts["media"].append(
            {"field": "Trade rumor heat", "before": before, "after": after, "delta": after - before}
        )

    reporter_id = str(question.get("reporter_id") or "")
    if reporter_id and plid:
        rel = _u_reporter_relationship(session, reporter_id, plid)
        for field, delta in (spec.get("reporter") or {}).items():
            before = float(rel.get(field, 50.0) or 50.0)
            after = _u_clip(before + float(delta))
            rel[field] = after
            receipts["reporter"].append(
                {"field": f"Reporter {field}", "before": before, "after": after, "delta": round(after - before, 2)}
            )
        rel["interview_count"] = int(rel.get("interview_count", 0) or 0) + 1

    if utid and spec.get("team"):
        room = _u_rebuild_locker_room(session, utid)
        culture = room.get("culture") or {}
        for field, delta in (spec.get("team") or {}).items():
            before = float(culture.get(field, 50.0) or 50.0)
            after = _u_clip(before + float(delta))
            culture[field] = after
            receipts["team"].append(
                {"field": f"Room {field}", "before": before, "after": after, "delta": round(after - before, 2)}
            )

    fan_delta = spec.get("fan_engagement")
    if fan_delta not in (None, 0) and utid:
        try:
            apply_fan_engagement_delta(session, utid, float(fan_delta), source="press_conference")
            receipts["media"].append(
                {"field": "Fan sentiment", "before": None, "after": None, "delta": round(float(fan_delta), 2)}
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    heat_before = int(entry.get("heat") or 0)
    heat_delta = int(spec.get("heat_delta", -5))
    heat_after = max(15, min(100, heat_before + heat_delta))
    entry["heat"] = heat_after
    receipts["media"].append(
        {"field": "Story heat", "before": heat_before, "after": heat_after, "delta": heat_after - heat_before}
    )

    # P9: the agent relationship contract talks read. Once per conference, small.
    if player is not None and not entry.get("_agent_trust_applied"):
        tone_now = str(response.get("tone") or "neutral")
        rid_now = str(response.get("id") or "")
        bump = 0.02 if (rid_now in ("support_player", "praise") or tone_now == "diplomatic") else (-0.02 if rid_now == "no_comment" else 0.0)
        if bump:
            try:
                from app.sim_engine.franchise.player_agent_engine import ensure_player_agent, get_agent_gm_relationship  # noqa: WPS433

                agent = ensure_player_agent(player, session)
                arel = get_agent_gm_relationship(session, str(agent.get("id") or ""))
                before_t = float(arel.get("agent_gm_trust", 0.55) or 0.55)
                arel["agent_gm_trust"] = max(0.0, min(1.0, before_t + bump))
                entry["_agent_trust_applied"] = True
                receipts["profiles"].append({
                    "field": "Agent trust", "before": round(before_t * 100), "after": round(arel["agent_gm_trust"] * 100),
                    "delta": round(bump * 100), "player_id": plid,
                })
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
  # Legacy agent_relationships path — keep for agent-led storylines.
    rel = dict(getattr(session, "agent_relationships", None) or {})
    if plid and plid in rel:
        tone = str(response.get("tone") or "neutral")
        before = float(rel[plid].get("gm_trust") or 0.5)
        gm_trust_delta = 0.0
        if tone == "diplomatic" or str(response.get("id") or "") in ("support_player", "praise"):
            gm_trust_delta = 0.02
            rel[plid]["gm_trust"] = min(1.0, before + gm_trust_delta)
        elif tone in ("cold", "firm") and str(response.get("id") or "") == "no_comment":
            gm_trust_delta = -0.02
            rel[plid]["gm_trust"] = max(0.0, before + gm_trust_delta)
        session.agent_relationships = rel

    return receipts


PRESS_CONFERENCE_WINDOW_DAYS = 4

_PRESS_SKIP_SPEC: Dict[str, Any] = {
    "storyline_effects": {"media_pressure": 3, "fan_confidence": -1},
    "entity": {"state.media_stress": 2},
    "reporter": {"friction": 2},
    "fan_engagement": -0.5,
    "heat_delta": 3,
}


def expire_press_conferences(session: Any) -> int:
    """Close availabilities you never held. They used to stay 'pending' forever, which
    froze the press room (max 3 open) with questions about a months-old record."""
    queue = list(getattr(session, "press_conference_queue", None) or [])
    if not queue:
        return 0
    day = int(_u_current_meta(session)[0])
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    expired = 0
    for entry in queue:
        if str(entry.get("status") or "") not in ("pending", "in_progress"):
            continue
        created = entry.get("created_day")
        stale_season = entry.get("season") is not None and int(entry.get("season") or 0) != season
        if created is None:
            entry["status"] = "expired"  # legacy row with no clock — close quietly
            expired += 1
            continue
        if not stale_season and day <= int(entry.get("expires_day") or int(created) + PRESS_CONFERENCE_WINDOW_DAYS):
            continue
        entry["status"] = "expired"
        expired += 1
        if stale_season:
            continue
        if entry.get("deferred") and entry.get("pending_answers"):
            # Answers you gave still count; the rest read as a cut-short presser.
            try:
                entry["status"] = "in_progress"
                _settle_season_presser(session, entry, partial=True)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            entry["status"] = "expired"
            continue
        if bool(getattr(session, "_bulk_calendar_advance", False)):
            # You were simming ahead: the office put out a short statement instead (P4).
            # It still reads as dodging, at half the cost of a skip, so simming past
            # every availability isn't free.
            try:
                half: Dict[str, Any] = {
                    bucket: {k: float(v) * 0.5 for k, v in (_PRESS_SKIP_SPEC.get(bucket) or {}).items()}
                    for bucket in ("storyline_effects", "entity", "reporter")
                }
                half["fan_engagement"] = float(_PRESS_SKIP_SPEC.get("fan_engagement") or 0) * 0.5
                half["heat_delta"] = 1
                q0 = (entry.get("questions") or [{}])[0]
                entry["skip_receipts"] = _apply_press_response_effects(
                    session, entry, q0, {"id": "statement", "tone": "neutral"}, half
                )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            entry["coverage"] = list(entry.get("coverage") or []) + [{
                "headline": "Team issues brief statement",
                "summary": "The communications staff handled it while you were away. Reporters noted the GM wasn't there.",
            }]
            continue
        try:
            q0 = (entry.get("questions") or [{}])[0]
            receipts = _apply_press_response_effects(session, entry, q0, {"id": "skipped", "tone": "cold"}, _PRESS_SKIP_SPEC)
            entry["coverage"] = list(entry.get("coverage") or []) + [{
                "headline": "GM skips media availability",
                "summary": "Reporters ran the story without your side of it.",
            }]
            entry["skip_receipts"] = receipts
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if expired:
        closed = {str(e.get("id") or "") for e in queue if str(e.get("status") or "") == "expired"}
        for ev in list(getattr(session, "storyline_events", None) or []):
            if isinstance(ev, dict) and str(ev.get("press_conference_id") or "") in closed:
                ev["requires_action"] = False
    session.press_conference_queue = queue[-12:]
    return expired


def reconcile_requires_action(session: Any) -> int:
    """'On your desk' must mean there is something to do. Clear requires_action on stories
    with no choices, no pending decision and no open press conference."""
    pend = set()
    for d in list(getattr(session, "pending_decisions", None) or []):
        if isinstance(d, dict):
            pend.add(str((d.get("meta") or {}).get("storyline_id") or d.get("storyline_id") or ""))
    open_press = {
        str(p.get("id") or "")
        for p in (getattr(session, "press_conference_queue", None) or [])
        if str(p.get("status") or "") in ("pending", "in_progress")
    }
    cleared = 0
    for ev in list(getattr(session, "storyline_events", None) or []):
        if not isinstance(ev, dict) or not ev.get("requires_action"):
            continue
        sid = str(ev.get("storyline_id") or ev.get("id") or "")
        if sid in pend or str(ev.get("press_conference_id") or "") in open_press:
            continue
        if list(ev.get("action_options") or []) and str(ev.get("status") or "") not in ("resolved", "closed"):
            continue
        ev["requires_action"] = False
        cleared += 1
    return cleared


PRESS_MAX_PER_WEEK = 2

# Question families a callback can refer back to.
_PRESS_TOPIC_OF = {
    "q_trade": "trade", "q_followup_trade": "trade",
    "q_contract": "contract",
    "q_coach": "coach", "q_record_losing": "record", "q_record_winning": "record",
    "q_story_concern": "player", "q_story_good": "player",
    "q_rebuild": "direction", "q_fan_message": "direction",
    "q_locker_room": "room", "q_injury": "injury", "q_playoff": "record",
}


def _press_memory(session: Any) -> List[Dict[str, Any]]:
    mem = getattr(session, "press_memory", None)
    if not isinstance(mem, list):
        mem = []
        session.press_memory = mem
    return mem


def _personalize_press_questions(session: Any, sl: Dict[str, Any], questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Reporters remember: what you said last time, and how they feel about you."""
    today = int(_u_current_meta(session)[0])
    plid = str(sl.get("player_id") or "")
    mem = _press_memory(session)
    out = []
    for q in questions:
        q = dict(q)
        topic = _PRESS_TOPIC_OF.get(str(q.get("id") or ""), "")
        prior = next(
            (
                m for m in reversed(mem)
                if m.get("topic") == topic and topic
                and str(m.get("player_id") or "") == plid
                and today - int(m.get("day") or -999) <= 45
            ),
            None,
        )
        lead = ""
        if prior and prior.get("quote"):
            ago = today - int(prior.get("day") or today)
            when = "a few days ago" if ago <= 4 else ("last week" if ago <= 10 else "a few weeks back")
            lead = f"You told us {when}: “{prior['quote']}” Does that still hold? "
            q["callback"] = {"quote": prior["quote"], "day": prior.get("day"), "response_id": prior.get("response_id")}
        rel = {}
        if plid and q.get("reporter_id"):
            try:
                rel = _u_reporter_relationship(session, str(q["reporter_id"]), plid)
            except Exception:
                rel = {}
        friction = float(rel.get("friction", 50.0) or 50.0)
        trust = float(rel.get("trust", 50.0) or 50.0)
        if not lead and friction >= 62:
            lead = "You've dodged us before, so straight answer this time: "
            q["reporter_mood"] = "hostile"
        elif not lead and trust >= 66:
            lead = "Quick one, and I know you'll be straight with us: "
            q["reporter_mood"] = "friendly"
        if lead:
            body = str(q.get("question") or "")
            q["question"] = lead + body
        out.append(q)
    return out


def _maybe_queue_press_conference(session: Any, sl: Dict[str, Any]) -> None:
    utid = str(getattr(session, "user_team_id") or "")
    if str(sl.get("team_id") or "") != utid:
        return
    # Per-story availabilities every few days are retired: hot stories become material
    # for the season press conference (10 questions, roughly every two months).
    try:
        note_press_story(session, sl)
        maybe_schedule_season_presser(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return
    heat = int(sl.get("heat") or 0)
    priority = str(sl.get("priority") or "")
    if heat < 60 and priority != "CRITICAL":
        return
    if _press_story_is_routine(sl) and priority != "CRITICAL":
        return
    try:
        expire_press_conferences(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    queue = list(getattr(session, "press_conference_queue", None) or [])
    sid = str(sl.get("storyline_id") or "")
    if any(str(p.get("storyline_id") or "") == sid for p in queue):
        return
    # At most PRESS_MAX_PER_WEEK availabilities a week; only a CRITICAL story breaks in.
    today = int(_u_current_meta(session)[0])
    recent = [p for p in queue if today - int(p.get("created_day") or -99) < 7]
    if len(recent) >= PRESS_MAX_PER_WEEK and priority != "CRITICAL":
        return
    # The same player doesn't get two availabilities in three weeks.
    plid_new = str(sl.get("player_id") or "")
    if plid_new and any(
        str(p.get("player_id") or "") == plid_new and today - int(p.get("created_day") or -99) < 21 for p in queue
    ):
        return
    open_rows = [p for p in queue if str(p.get("status") or "") in ("pending", "in_progress")]
    if len(open_rows) >= 3:
        coolest = min(
            (p for p in open_rows if str(p.get("status") or "") == "pending"),
            key=lambda p: int(p.get("heat") or 0),
            default=None,
        )
        if coolest is None or heat < int(coolest.get("heat") or 0) + 10:
            return
        # The hotter story takes the slot; the cooler one is dropped quietly (P10).
        coolest["status"] = "superseded"
        for ev in list(getattr(session, "storyline_events", None) or []):
            if isinstance(ev, dict) and str(ev.get("press_conference_id") or "") == str(coolest.get("id") or ""):
                ev["requires_action"] = False
    press_id = f"press_{uuid.uuid4().hex[:10]}"
    press_ctx = _build_press_moment_context(session, sl)
    questions = _personalize_press_questions(session, sl, _build_press_questions(sl, session, press_ctx))
    queue.append(
        {
            "id": press_id,
            "storyline_id": sid,
            "arc_id": sl.get("arc_id"),
            "headline": sl.get("headline"),
            "summary": sl.get("summary") or sl.get("short_summary"),
            "heat": heat,
            "player_id": sl.get("player_id"),
            "player_name": sl.get("player_name"),
            "calendar_iso": sl.get("calendar_iso"),
            "status": "pending",
            "context": press_ctx,
            "context_triggers": list(press_ctx.get("trigger_labels") or []),
            "questions": questions,
            "requires_action": True,
            "created_day": int(_u_current_meta(session)[0]),
            "expires_day": int(_u_current_meta(session)[0]) + PRESS_CONFERENCE_WINDOW_DAYS,
            "season": int(getattr(session, "season_calendar_year", 0) or 0),
            "story_tone": str(sl.get("tone") or ""),
            "coverage": [],
        }
    )
    session.press_conference_queue = queue[-12:]
    sl["press_conference_id"] = press_id
    sl["requires_action"] = True
    # Answers live in the Press Room only — the story card links there instead of
    # duplicating six reporter answers under the headline.


def apply_press_conference_response(session: Any, press_id: str, question_id: str, response_id: str) -> Dict[str, Any]:
    """Resolve a press conference answer; returns headline for follow-up coverage."""
    migrate_session_storyline_state(session)
    pid = str(press_id or "")
    qid = str(question_id or "")
    rid = str(response_id or "")
    queue = list(getattr(session, "press_conference_queue", None) or [])
    entry = next((p for p in queue if str(p.get("id") or "") == pid), None)
    if entry is None:
        raise ValueError(f"Press conference not found: {pid}")
    if entry.get("deferred"):
        out = answer_season_presser(session, entry, qid, rid)
        session.press_conference_queue = queue
        return out
    question = next((q for q in (entry.get("questions") or []) if str(q.get("id") or "") == qid), None)
    if question is None:
        raise ValueError(f"Question not found: {qid}")
    response = next((r for r in (question.get("responses") or []) if str(r.get("id") or "") == rid), None)
    if response is None:
        raise ValueError(f"Response not found: {rid}")
    status_now = str(entry.get("status") or "pending")
    if status_now not in ("pending", "in_progress"):
        raise ValueError("That media availability is closed.")
    if qid in [str(x) for x in (entry.get("answered_questions") or [])]:
        raise ValueError("You already answered that question.")
    spec = _press_response_spec(qid, rid)
    answered = list(entry.get("answered_questions") or [])
    if qid not in answered:
        answered.append(qid)
    entry["answered_questions"] = answered
    entry["answered"] = {"question_id": qid, "response_id": rid, "tone": response.get("tone")}
    from app.sim_engine.franchise import press_fallout as _pf  # noqa: WPS433

    topic = _PRESS_TOPIC_OF.get(qid, "") or ("trade" if qid == "q_followup_trade" else "")
    quote = _pf.gm_quote(session, entry, qid, rid)
    followup = _pf.maybe_followup(session, entry, question, rid, topic)
    if followup is not None:
        entry["questions"] = list(entry.get("questions") or []) + [followup]
    all_answered = all(
        str(q.get("id") or "") in answered for q in (entry.get("questions") or [])
    )
    entry["status"] = "answered" if all_answered else "in_progress"
    session.press_conference_queue = queue
    receipts = _apply_press_response_effects(session, entry, question, response, spec)
    reaction = None
    fallout_notes: List[str] = []
    try:
        reaction = _pf.react(session, entry, qid, rid, quote)
        fallout_notes = _pf.room_fallout(session, entry, qid, rid, quote)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if topic:
        mem = _press_memory(session)
        mem.append({
            "player_id": str(entry.get("player_id") or ""), "topic": topic, "question_id": qid,
            "response_id": rid, "quote": quote, "day": int(_u_current_meta(session)[0]),
        })
        del mem[:-60]
    tone = str(response.get("tone") or "neutral")
    headline = _press_answer_headline(qid, rid, entry, tone)
    from app.sim_engine.franchise.state import _record_storyline  # noqa: WPS433

    _record_storyline(
        session,
        {
            "headline": headline,
            "summary": f"\u201c{quote}\u201d" + (f" {reaction}" if reaction else ""),
            "team_id": getattr(session, "user_team_id", ""),
            "player_id": entry.get("player_id"),
            "player_name": entry.get("player_name"),
            "storyline_id": entry.get("storyline_id"),
            "category": "decision",
            "type": "press_conference",
            "cause_type": "GM_PRESS_RESPONSE",
            "priority": "HIGH",
            "heat": int(entry.get("heat") or 0),
            "calendar_iso": entry.get("calendar_iso"),
        },
    )
    summary = _summarize_meeting_receipts(receipts, str(response.get("label") or ""))
    remaining = max(
        0,
        len([q for q in (entry.get("questions") or []) if str(q.get("id") or "") not in answered]),
    )
    effect_summary = summary["effect_summary"]
    entry["coverage"] = (list(entry.get("coverage") or []) + [{
        "question_id": qid,
        "response_label": str(response.get("label") or ""),
        "headline": headline,
        "quote": quote,
        "reaction": reaction,
        "fallout": fallout_notes,
        "summary": effect_summary,
    }])[-8:]
    session.press_conference_queue = queue
    if remaining:
        effect_summary = f"{effect_summary} · {remaining} question{'s' if remaining != 1 else ''} remaining"
    return {
        "headline": headline,
        "press_id": pid,
        "tone": tone,
        "response_label": str(response.get("label") or ""),
        "response_description": str(response.get("description") or ""),
        "receipts": receipts,
        "effect_summary": effect_summary,
        "message": summary["message"],
        "questions_remaining": remaining,
        "conference_complete": remaining == 0,
        "quote": quote,
        "reaction": reaction,
        "fallout": fallout_notes,
        "followup_added": followup is not None,
    }


def _archive_storyline_beat(session: Any, sl: Dict[str, Any]) -> None:
    archive = list(getattr(session, "narrative_archive", None) or [])
    season = int(getattr(session, "season_calendar_year", 2025) or 2025)
    archive.append(
        {
            "season": season,
            "season_label": f"{season}-{season + 1}",
            "headline": sl.get("headline"),
            "summary": sl.get("summary") or sl.get("short_summary"),
            "arc_id": sl.get("arc_id"),
            "storyline_id": sl.get("storyline_id"),
            "player_id": sl.get("player_id"),
            "player_name": sl.get("player_name"),
            "team_id": sl.get("team_id"),
            "heat": sl.get("heat"),
            "category": sl.get("category"),
            "calendar_iso": sl.get("calendar_iso"),
            "reporter_name": sl.get("reporter_name"),
        }
    )
    session.narrative_archive = archive[-600:]


def build_narrative_eras(session: Any) -> List[Dict[str, Any]]:
    archive = list(getattr(session, "narrative_archive", None) or [])
    by_season: Dict[int, List[Dict[str, Any]]] = {}
    for item in archive:
        s = int(item.get("season") or 0)
        if s <= 0:
            continue
        by_season.setdefault(s, []).append(item)
    eras: List[Dict[str, Any]] = []
    for season in sorted(by_season.keys()):
        items = by_season[season]
        top = sorted(items, key=lambda x: int(x.get("heat") or 0), reverse=True)[:8]
        themes: List[str] = []
        trade_hit = False
        deadline_hit = False
        injury_hit = False
        draft_hit = False
        legal_hit = False
        for item in items:
            tokens = {
                tok
                for field in (item.get("category"), item.get("headline"))
                for tok in re.split(r"[^a-z0-9]+", str(field or "").lower())
                if tok
            }
            trade_hit = trade_hit or "trade" in tokens
            deadline_hit = deadline_hit or "deadline" in tokens
            injury_hit = injury_hit or "injury" in tokens
            draft_hit = draft_hit or "draft" in tokens
            legal_hit = legal_hit or "legal" in tokens or "conduct" in tokens
        if trade_hit:
            themes.append("Trade deadline chaos" if deadline_hit else "Trade wire")
        if injury_hit:
            themes.append("Injury cloud")
        if draft_hit:
            themes.append("Draft obsession")
        if legal_hit:
            themes.append("Off-ice storm")
        eras.append(
            {
                "season": season,
                "label": f"{season}-{season + 1} Era",
                "story_count": len(items),
                "top_stories": top,
                "themes": themes[:4] or ["Season coverage"],
            }
        )
    session.narrative_eras = eras[-20:]
    return list(session.narrative_eras)


def seal_narrative_season(session: Any, season: Optional[int] = None) -> None:
    """Snapshot a completed season into the historical archive."""
    migrate_session_storyline_state(session)
    sy = int(season or getattr(session, "season_calendar_year", 2025) or 2025)
    sealed = list(getattr(session, "_narrative_sealed_seasons", None) or [])
    if sy in sealed:
        return
    build_narrative_eras(session)
    sealed.append(sy)
    session._narrative_sealed_seasons = sealed[-30:]


def _ensure_prospect_social_profile(session: Any, prospect_key: str, prospect_name: str, rng: random.Random) -> Dict[str, Any]:
    profiles = dict(getattr(session, "prospect_social_profiles", None) or {})
    if prospect_key in profiles:
        return profiles[prospect_key]
    handle_base = prospect_name.replace(" ", "").lower()[:12] or "prospect"
    personality = rng.choice(["polished", "awkward", "extremely_online", "private", "hype_beast"])
    profile = {
        "prospect_key": prospect_key,
        "prospect_name": prospect_name,
        "handle": f"@{handle_base}{rng.randint(10, 99)}",
        "personality": personality,
        "followers": rng.randint(1200, 85000) if personality != "private" else rng.randint(200, 3000),
        "following": rng.randint(80, 400),
        "bio": rng.choice([
            "Chasing the dream.",
            "Junior hockey · Draft eligible",
            "God first · Hockey second",
            "OHL · 🇨🇦",
            "",
        ]),
        "posts": [],
    }
    profiles[prospect_key] = profile
    session.prospect_social_profiles = profiles
    return profile


def generate_prospect_social_posts(session: Any, rng: Optional[random.Random] = None) -> int:
    """Prospect social auto-generation disabled — use static feed templates."""
    return 0


def _generate_prospect_social_posts_legacy(session: Any, rng: Optional[random.Random] = None) -> int:
    """Draft-season prospect Twitter — first-class social entities."""
    r = rng or random.Random()
    phase = str(getattr(session, "phase", "") or "").lower()
    month = 0
    cal = getattr(session, "nhl_calendar", None) or []
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    if 0 <= cur < len(cal):
        iso = str(cal[cur].get("iso") or "")
        if len(iso) >= 7:
            try:
                month = int(iso[5:7])
            except ValueError:
                month = 0
    if phase not in ("regular", "offseason", "preseason") and month not in (5, 6, 7, 8, 9, 10, 11):
        return 0
    ranks = dict(getattr(session, "draft_rank_prev", None) or {})
    if not ranks:
        return 0
    created = 0
    posts = list(getattr(session, "social_posts", None) or [])
    for key in list(ranks.keys())[:40]:
        if r.random() > 0.12:
            continue
        name = str(key).replace("_", " ").title()
        prof = _ensure_prospect_social_profile(session, str(key), name, r)
        templates = [
            "Proud of the guys tonight. Still work to do.",
            "Grateful for another opportunity to play in front of scouts.",
            "One shift at a time.",
            "Junior teammates know what's up 👀",
        ]
        if prof.get("personality") == "hype_beast":
            templates.append("Draft day can't come soon enough.")
        if prof.get("personality") == "extremely_online":
            templates.append("Why follow 20 NHL teams before the draft? Because hockey Twitter is undefeated.")
        text = r.choice(templates)
        posts.append(
            {
                "id": f"soc_prosp_{uuid.uuid4().hex[:10]}",
                "author_type": "prospect",
                "author_id": str(key),
                "author_name": name,
                "handle": prof.get("handle"),
                "verified": False,
                "text": text,
                "related_headline": f"Prospect watch: {name}",
                "calendar_iso": cal[cur].get("iso") if 0 <= cur < len(cal) else "",
                "heat": r.randint(8, 35),
                "knowledge_type": "social",
                "prospect_key": str(key),
                "likes": r.randint(200, 12000),
                "reposts": r.randint(20, 800),
                "replies": r.randint(10, 400),
            }
        )
        prof_posts = list(prof.get("posts") or [])
        prof_posts.append({"text": text, "iso": cal[cur].get("iso") if 0 <= cur < len(cal) else ""})
        prof["posts"] = prof_posts[-20:]
        created += 1
    session.social_posts = _trim_legacy_social_posts(posts, 200)
    return created


def _is_trade_desk_row(sl: Dict[str, Any]) -> bool:
    cat = str(sl.get("category") or sl.get("type") or "").lower()
    cause = str(sl.get("cause_type") or "").upper()
    headline = str(sl.get("headline") or sl.get("title") or "")
    if cat in ("personal_life", "locker_room", "injury", "performance"):
        return False
    if "TRADE" in cause or cause in ("CULPRIT_TRADED",):
        return True
    if cat in ("trade", "rumor") or "trade" in cat or "rumor" in cat:
        return True
    if re.search(r"\bacquires\b|\btraded to\b", headline, re.I):
        return True
    return False


def _trim_storyline_events(rows: List[Dict[str, Any]], limit: int = 420, protect_team_id: str = "") -> List[Dict[str, Any]]:
    clean = [s for s in rows if isinstance(s, dict)]
    if len(clean) <= limit:
        return clean
    stories = [s for s in clean if not _is_trade_desk_row(s)]
    trades = [s for s in clean if _is_trade_desk_row(s)]
    if protect_team_id:
        # League-wide noise must not push the user's own club out of the feed.
        mine = [s for s in stories if str(s.get("team_id") or "") == str(protect_team_id) or s.get("requires_action")][-160:]
        mine_ids = {id(s) for s in mine}
        others = [s for s in stories if id(s) not in mine_ids][-max(60, 300 - len(mine)):]
        keep_s = [s for s in stories if id(s) in mine_ids or id(s) in {id(o) for o in others}]
    else:
        keep_s = stories[-300:]
    keep_t = trades[-120:]
    merged = keep_s + keep_t
    merged.sort(key=lambda s: str(s.get("calendar_iso") or s.get("date") or s.get("calendar_day") or ""))
    return merged[-limit:]


def _is_routine_wire_trade(sl: Dict[str, Any], user_team_id: str) -> bool:
    headline = str(sl.get("headline") or "")
    if not re.search(r"\bacquires\b|\btraded to\b", headline, re.I):
        return False
    tid = str(sl.get("team_id") or sl.get("team") or "")
    related = {str(x) for x in (sl.get("related_teams") or sl.get("related_team_ids") or []) if x}
    if user_team_id and (tid == user_team_id or user_team_id in related):
        return False
    return True


def _breaking_news_signal(sl: Dict[str, Any], user_team_id: str = "") -> Optional[str]:
    utid = str(user_team_id or "")
    if _is_routine_wire_trade(sl, utid):
        return None
    priority = str(sl.get("priority") or "").upper()
    heat = int(sl.get("heat") or 0)
    cause = str(sl.get("cause_type") or "").upper()
    team_id = str(sl.get("team_id") or "")
    user_club = bool(utid and team_id == utid)
    if str(sl.get("type") or "").startswith("drama_life_"):
        # Life stories have their own page. Only a big name who needs you interrupts.
        return "breaking" if user_club and sl.get("requires_action") and str(sl.get("category") or "") == "life_story_star" else None
    crisis = cause in (
        "PLAYER_ARRESTED",
        "PLAYER_DEATH",
        "LEAGUE_SUSPENSION",
        "PLAYER_BANNED",
        "MAJOR_PUBLIC_ALTERCATION",
        "GAMBLING_VIOLATION",
    )
    # "League defining" is for genuine crises (or a critical story about YOUR club). Heat
    # alone inflated: CPU player-vs-reporter spats were all flagged league-defining.
    if crisis or (priority == "CRITICAL" and (user_club or heat >= 95)):
        return "league_defining"
    # Routine beats (form runs, life events, room pulse, contract-year chatter, media
    # spats) are never "breaking" — that label is for news that changes something.
    routine = cause in (
        "ROLLING_HOT", "ROLLING_COLD", "MINOR_LIFE_EVENT", "POSITIVE_LIFE_EVENT", "LOCKER_ROOM_PULSE",
        "ROOM_BELONGING", "CONTRACT_YEAR_HEAT", "WINNING_CONCERN", "PLAYER_REPORTER_CONFRONTATION",
        "STORYLINE_FOLLOWUP", "FIRST_GOAL", "COACH_HOT_SEAT", "GM_JOB_SECURITY",
    )
    if not user_club:
        if cause in ("TRADE_DEMAND", "TEAMMATE_FIGHT", "PLAYER_REPORTER_ALTERCATION") and heat >= 85:
            return "breaking"
        if priority == "CRITICAL" and not routine:
            return "breaking"
        return None
    if cause in ("TRADE_DEMAND", "TEAMMATE_FIGHT", "PLAYER_REPORTER_ALTERCATION"):
        return "breaking"
    if sl.get("requires_action"):
        return "breaking"
    if routine:
        return "developing" if heat >= 70 else None
    if heat >= 76 and priority in ("HIGH", "CRITICAL"):
        return "breaking"
    if heat >= 70:
        return "developing"
    return None


def _collect_breaking_alerts(session: Any) -> List[Dict[str, Any]]:
    utid = str(getattr(session, "user_team_id") or "")
    rows: List[Tuple[int, Dict[str, Any]]] = []
    seen: set = set()
    seen_heads: set = set()
    today_day = int(_u_current_meta(session)[0])
    for s in reversed(list(getattr(session, "storyline_events", None) or [])[-240:]):
        if not isinstance(s, dict):
            continue
        headline = str(s.get("headline") or s.get("title") or "").strip()
        if not headline:
            continue
        # Breaking means now: skip anything older than ~10 days, and repeat headlines.
        try:
            sd = s.get("calendar_day")
            if sd is not None and today_day - int(sd) > 10:
                continue
        except (TypeError, ValueError):
            pass
        hkey = headline.lower()
        if hkey in seen_heads:
            continue
        seen_heads.add(hkey)
        if _is_routine_wire_trade(s, utid):
            continue
        # Recompute rather than trust the level stamped at record time (older saves were
        # stamped under the inflated rule).
        level = _breaking_news_signal(s, utid) or ""
        if level not in ("breaking", "league_defining"):
            continue
        key = str(s.get("storyline_id") or s.get("id") or headline)
        if key in seen:
            continue
        seen.add(key)
        score = int(s.get("heat") or 0)
        if str(s.get("team_id") or "") == utid:
            score += 30
        if level == "league_defining":
            score += 40
        elif level == "breaking":
            score += 20
        rows.append((score, s, level))
    rows.sort(key=lambda item: -item[0])
    alerts = []
    for score, s, level in rows[:10]:
        alerts.append(
            {
                "headline": s.get("headline") or s.get("title"),
                "summary": s.get("summary") or s.get("short_summary") or "",
                "level": level,
                "storyline_id": s.get("storyline_id") or s.get("id"),
                "calendar_iso": s.get("calendar_iso") or s.get("date"),
                "category": s.get("category"),
                "player_name": s.get("player_name"),
                "team_id": s.get("team_id"),
            }
        )
    return alerts


def narrative_universe_daily_pass(
    session: Any,
    calendar_idx: int,
    day_meta: Dict[str, Any],
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Daily tick: prospect social, season seal check, refresh eras."""
    migrate_session_storyline_state(session)
    r = rng or random.Random()
    prospect_posts = generate_prospect_social_posts(session, r)
    phase = str(getattr(session, "phase", "") or "").lower()
    if phase == "offseason":
        seal_narrative_season(session)
    eras = build_narrative_eras(session)
    pending_press = len([p for p in (getattr(session, "press_conference_queue", None) or []) if str(p.get("status") or "") == "pending"])
    return {
        "prospect_social_created": prospect_posts,
        "narrative_eras": len(eras),
        "pending_press_conferences": pending_press,
    }


# ===========================================================================
# STORYLINE UNIVERSE V2
# Paste this complete section at the bottom of the existing storyline module.
#
# It is deliberately dictionary/session based so old franchise saves migrate
# without a schema migration and so every public payload remains JSON-safe.
# Existing entry points are wrapped at the bottom of this section.
# ===========================================================================

UNIVERSE_ENGINE_VERSION = 2
UNIVERSE_MAX_MEMORIES = 40
UNIVERSE_MAX_EVENTS = 300
UNIVERSE_MAX_INTERACTIONS = 120
UNIVERSE_MAX_SOCIAL_POSTS = 500
UNIVERSE_PERMANENT_ATTRIBUTE_CAP = 3.0

_UNIVERSE_LEGACY_MIGRATE = migrate_session_storyline_state
_UNIVERSE_LEGACY_DAILY_PASS = narrative_universe_daily_pass
_UNIVERSE_LEGACY_PAYLOAD = build_narrative_universe_payload
_UNIVERSE_LEGACY_PLAYER_PROFILE = player_narrative_profile
_UNIVERSE_LEGACY_ENRICH = enrich_storyline_for_narrative_universe

_UNIVERSE_CAUSE_TYPES = frozenset(
    {
        "PLAYER_INTERACTION",
        "PLAYER_REPORTER_CONFRONTATION",
        "PLAYER_REPORTER_ALTERCATION",
        "TEAMMATE_CONFLICT",
        "TEAMMATE_FIGHT",
        "LOCKER_ROOM_LEADERSHIP",
        "HIGH_CHARACTER_IMPACT",
        "LOW_CHARACTER_GAME_IMPACT",
        "PERSONAL_CONCERN",
        "PROMISE_KEPT",
        "PROMISE_BROKEN",
        "COMMUNITY_MOMENT",
        "HAT_TRICK",
        "SHUTOUT",
        "OT_WINNER",
        "FIRST_GOAL",
        "ON_ICE_ALTERCATION",
        "ROLLING_HOT",
        "ROLLING_COLD",
        "PLAYER_ROLE_FRUSTRATION",
        "CONTRACT_YEAR_HEAT",
        "ROOM_BELONGING",
        "WINNING_CONCERN",
        "LOCKER_ROOM_PULSE",
        "COACH_HOT_SEAT",
        "GM_JOB_SECURITY",
        "AHL_CALLUP",
        "AHL_SENDDOWN",
        "CAPTAINCY_PULSE",
    }
)
STORYLINE_CAUSE_TYPES = frozenset(set(STORYLINE_CAUSE_TYPES) | set(_UNIVERSE_CAUSE_TYPES))


NICHE_ABILITY_CATALOG: Dict[str, Dict[str, Any]] = {
    "glue_guy": {
        "label": "Glue Guy",
        "description": "Keeps teammates connected and limits morale spirals.",
        "room": {"unity": 3.0, "belonging": 4.0, "tension": -2.0},
        "game": {"team_composure": 0.20},
    },
    "mentor": {
        "label": "Mentor",
        "description": "Accelerates young teammates' habits and recovery from mistakes.",
        "room": {"development": 4.0, "accountability": 2.0},
        "game": {"rookie_composure": 0.35},
    },
    "peacemaker": {
        "label": "Peacemaker",
        "description": "Can defuse arguments before they split the room.",
        "room": {"tension": -4.0, "unity": 2.0},
        "game": {"discipline": 0.15},
    },
    "accountability_driver": {
        "label": "Accountability Driver",
        "description": "Raises practice standards even without star-level talent.",
        "room": {"accountability": 4.0, "work_ethic": 3.0},
        "game": {"effort": 0.25},
    },
    "culture_carrier": {
        "label": "Culture Carrier",
        "description": "Protects team identity during slumps and roster turnover.",
        "room": {"identity": 4.0, "unity": 2.0},
        "game": {"team_resilience": 0.25},
    },
    "media_shield": {
        "label": "Media Shield",
        "description": "Takes hard questions and keeps attention off vulnerable teammates.",
        "room": {"media_stress": -4.0, "leadership": 2.0},
        "game": {"pressure_resistance": 0.20},
    },
    "spark_plug": {
        "label": "Spark Plug",
        "description": "Can lift the bench with energy, contact, or a momentum shift.",
        "room": {"energy": 3.0},
        "game": {"momentum": 0.35},
    },
    "clutch_composure": {
        "label": "Clutch Composure",
        "description": "Stays calm in one-goal games and late high-pressure moments.",
        "room": {"confidence": 1.0},
        "game": {"late_game": 0.45, "composure": 0.25},
    },
    "penalty_kill_voice": {
        "label": "Penalty-Kill Voice",
        "description": "Organizes teammates and improves communication while shorthanded.",
        "room": {"accountability": 1.0},
        "game": {"penalty_kill": 0.40, "defensive_awareness": 0.20},
    },
    "faceoff_specialist": {
        "label": "Faceoff Specialist",
        "description": "Creates narrow situational value on important draws.",
        "room": {},
        "game": {"faceoffs": 0.55},
    },
    "power_play_quarterback": {
        "label": "Power-Play Quarterback",
        "description": "Reads pressure and organizes the top of a power play.",
        "room": {},
        "game": {"power_play": 0.45, "passing": 0.20},
    },
    "net_front_menace": {
        "label": "Net-Front Menace",
        "description": "Creates screens, rebounds, and frustration around the crease.",
        "room": {"energy": 1.0},
        "game": {"net_front": 0.50},
    },
    "agitator": {
        "label": "Agitator",
        "description": "Can draw opponents off their game, but may cross the line.",
        "room": {"tension": 1.0},
        "game": {"opponent_composure": -0.30, "penalty_risk": 0.20},
    },
    "streak_rider": {
        "label": "Streak Rider",
        "description": "Confidence strongly amplifies both hot and cold runs.",
        "room": {},
        "game": {"confidence_variance": 0.45},
    },
    "quiet_professional": {
        "label": "Quiet Professional",
        "description": "Provides a dependable example without needing status or attention.",
        "room": {"work_ethic": 2.0, "stability": 2.0},
        "game": {"effort_floor": 0.25},
    },
    "prankster": {
        "label": "Prankster",
        "description": "Keeps the room loose, provided the joke lands well.",
        "room": {"belonging": 2.0, "tension": -1.0},
        "game": {},
    },
    "volatile_competitor": {
        "label": "Volatile Competitor",
        "description": "Competes fiercely but can turn frustration against teammates or media.",
        "room": {"tension": 3.0},
        "game": {"effort": 0.20, "penalty_risk": 0.35},
    },
    "self_first": {
        "label": "Self-First Mentality",
        "description": "Personal status can override structure, trust, and team needs.",
        "room": {"unity": -3.0, "tension": 3.0},
        "game": {"passing": -0.20, "defensive_effort": -0.25},
    },
}

_UNIVERSE_ATTRIBUTE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "offensive_awareness": ("offensive_awareness", "off_awareness", "offense_awareness", "oaw"),
    "defensive_awareness": ("defensive_awareness", "def_awareness", "defense_awareness", "daw"),
    "passing": ("passing", "pass_accuracy", "playmaking"),
    "puck_control": ("puck_control", "puckcontrol", "hands"),
    "shot_accuracy": ("shot_accuracy", "wrist_accuracy", "shooting_accuracy"),
    "faceoffs": ("faceoffs", "faceoff", "draws"),
    "discipline": ("discipline", "poise"),
    "checking": ("checking", "body_checking", "physicality"),
    "shot_blocking": ("shot_blocking", "blocking", "shot_blocks"),
    "stick_checking": ("stick_checking", "stickchecking", "defensive_stick"),
    "speed": ("speed", "skating_speed"),
    "stamina": ("stamina", "endurance"),
    "agility": ("agility",),
    "rebound_control": ("rebound_control", "reboundcontrol"),
    "positioning": ("positioning", "goalie_positioning"),
}


def _u_seed(*parts: Any) -> int:
    raw = "|".join(str(p) for p in parts)
    return int(hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()[:16], 16)


def _u_reconcile_psych_morale(entity: Dict[str, Any], player: Any) -> None:
    """Fold direct edits to the in-game morale back into the profile (R2).

    Other systems (decision nudges, post-game win/loss morale, system-fit nudges, the
    chemistry tick) write Player.psych.morale directly. The profile used to overwrite
    those edits on its next push; now the drift since our last push is kept."""
    psych = getattr(player, "psych", None)
    pushed = getattr(player, "_u_pushed_morale", None)
    if psych is None or pushed is None:
        return
    try:
        cur = float(getattr(psych, "morale", 0.5) or 0.0)
        cur = cur * 100.0 if cur <= 1.5 else cur
        drift = cur - float(pushed)
    except (TypeError, ValueError):
        return
    if abs(drift) < 0.05:
        return
    state = entity.setdefault("state", {})
    state["morale"] = _u_clip(float(state.get("morale", 80) or 80) + drift)
    try:
        from app.sim_engine.world import morale as world_morale  # noqa: WPS433

        world_morale.push_to_psych(player, float(state["morale"]))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        setattr(player, "_u_pushed_morale", float(state["morale"]))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    _u_mark_psych_seen(player, "morale", float(state["morale"]))


def fan_mood_weekly_deltas(fan: float) -> Tuple[float, float]:
    """(morale, belonging) a club's players feel each week from the crowd."""
    f = float(fan)
    if f >= 85:
        return 1.0, 0.6
    if f >= 70:
        return 0.5, 0.3
    if f < 35:
        return -1.2, -0.6
    if f < 45:
        return -0.6, -0.3
    return 0.0, 0.0


def apply_fan_mood_to_roster(session: Any, team_id: str, fan: float) -> int:
    """Weekly: an electric building lifts the room; a hostile one wears on it.
    Belonging feeds trade-request pressure, so loyal fans also keep players settled."""
    d_morale, d_belong = fan_mood_weekly_deltas(fan)
    return nudge_roster_state(session, team_id, morale=d_morale, belonging=d_belong)


def nudge_roster_state(session: Any, team_id: str, *, morale: float = 0.0, belonging: float = 0.0) -> int:
    """Move morale / belonging for every active player on a club (fan-mood events)."""
    d_morale, d_belong = float(morale), float(belonging)
    if not d_morale and not d_belong:
        return 0
    entities = getattr(session, "universe_players", None) or {}
    moved = 0
    for pid, entity in entities.items():
        if str(entity.get("team_id") or "") != str(team_id) or not entity.get("active_roster", True):
            continue
        try:
            if d_morale:
                _u_apply_profile_delta(entity, "state.morale", d_morale)
                _u_push_morale_to_player(session, str(pid), float((entity.get("state") or {}).get("morale") or 80))
            if d_belong:
                _u_apply_profile_delta(entity, "state.belonging", d_belong)
            moved += 1
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return moved


def _u_mark_psych_seen(player: Any, field: str, value_100: float) -> None:
    """Remember the psych value the profile already agrees with (0–100).

    refresh_entity_from_player folds in only psych movement since this mark, so a
    profile delta that was never pushed to psych is not erased by the next refresh,
    and a value we pushed ourselves is not counted twice."""
    try:
        seen = getattr(player, "_u_psych_seen", None)
        if not isinstance(seen, dict):
            seen = {}
            setattr(player, "_u_psych_seen", seen)
        seen[str(field)] = float(value_100)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _u_push_morale_to_player(session: Any, player_id: str, morale_100: float) -> None:
    """Keep Player.psych.morale in lockstep with the universe 0–100 morale used by storylines."""
    player = _player_from_roster(session, str(player_id))
    if player is None:
        return
    value = _u_clip(morale_100)
    _u_mark_psych_seen(player, "morale", value)
    try:
        setattr(player, "_u_pushed_morale", float(value))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from app.sim_engine.world import morale as world_morale  # noqa: WPS433

        world_morale.push_to_psych(player, value)
        return
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    psych = getattr(player, "psych", None)
    if psych is not None and hasattr(psych, "morale"):
        try:
            psych.morale = max(0.0, min(1.0, value / 100.0))
        except Exception:
            return


def _u_push_confidence_to_player(session: Any, player_id: str, confidence_100: float) -> None:
    """Meeting confidence is 0–100. The skater the sim uses stores 0–1."""
    player = _player_from_roster(session, str(player_id))
    if player is None:
        return
    value = max(0.0, min(1.0, _u_clip(confidence_100) / 100.0))
    psych = getattr(player, "psych", None)
    if psych is None:
        return
    _u_mark_psych_seen(player, "confidence", value * 100.0)
    for attr in ("confidence", "confidence_level"):
        if hasattr(psych, attr):
            try:
                setattr(psych, attr, value)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)


def _sync_gm_trust_scales(session: Any, player_id: str) -> None:
    """One trust number: the 0–100 meeting score, the relationship ledger, and trade demand's 0–1 copy."""
    entity = (getattr(session, "universe_players", None) or {}).get(str(player_id)) or {}
    state = entity.get("state") or {}
    try:
        value = _u_clip(float(state.get("gm_trust", 55) or 55))
    except (TypeError, ValueError):
        return
    if isinstance(state, dict):
        state["gm_trust"] = value
    rel = entity.setdefault("gm_relationship", {})
    if isinstance(rel, dict):
        rel["trust"] = value
    player = _player_from_roster(session, str(player_id))
    if player is None:
        return
    pst = _ensure_player_storyline_state(player)
    pst["gm_trust"] = max(0.05, min(0.99, value / 100.0))


def _meeting_hold_active(entity: Dict[str, Any], day: int) -> bool:
    hold = entity.get("meeting_hold") if isinstance(entity, dict) else None
    if not isinstance(hold, dict):
        return False
    try:
        return int(hold.get("until_day") or 0) >= int(day)
    except (TypeError, ValueError):
        return False


def _hold_meeting_mood(entity: Dict[str, Any], day: int, days: int = 8) -> None:
    """Keep the mood from this meeting until the promise window ends."""
    if not isinstance(entity, dict):
        return
    state = entity.get("state") or {}
    entity["meeting_hold"] = {
        "until_day": int(day) + max(3, min(6, int(days))),
        "morale": float(state.get("morale", 55) or 55),
        "confidence": float(state.get("confidence", 55) or 55),
        "focus": float(state.get("focus", 60) or 60),
        "energy": float(state.get("energy", 70) or 70),
    }


def _refresh_open_promise_types(session: Any) -> None:
    by_player: Dict[str, List[str]] = {}
    for promise in getattr(session, "universe_promises", None) or []:
        if str(promise.get("status") or "") != "active":
            continue
        pid = str(promise.get("player_id") or "")
        if not pid:
            continue
        by_player.setdefault(pid, [])
        ptype = str(promise.get("type") or "")
        if ptype and ptype not in by_player[pid]:
            by_player[pid].append(ptype)
    entities = getattr(session, "universe_players", None) or {}
    for pid, entity in entities.items():
        if isinstance(entity, dict):
            entity["open_promise_types"] = list(by_player.get(str(pid)) or [])


def _u_clip(value: Any, lo: float = 0.0, hi: float = 100.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = lo
    return round(lo if number < lo else hi if number > hi else number, 2)


def _u_get(container: Any, key: str, default: Any = None) -> Any:
    if container is None:
        return default
    if isinstance(container, dict):
        return container.get(key, default)
    return getattr(container, key, default)


def _u_name(player: Any) -> str:
    ident = getattr(player, "identity", None)
    return str(getattr(player, "name", "") or _u_get(ident, "name", "") or "Player")


def _u_position(player: Any) -> str:
    ident = getattr(player, "identity", None)
    raw = getattr(player, "position", "") or _u_get(ident, "position", "") or "F"
    raw = getattr(raw, "value", raw)  # Position.G -> "G" (str(enum) gave "POSITION.G")
    out = str(raw or "F").upper()
    if out.startswith("POSITION."):
        out = out.split(".", 1)[1]
    return out or "F"


def _u_team_players(session: Any, team_id: str) -> List[Any]:
    team = (getattr(session, "team_by_id", None) or {}).get(str(team_id or ""))
    return list(getattr(team, "roster", None) or []) if team is not None else []


# Read-only payload builds open this so the league walk below runs once per build;
# the meetings payload synced ~190 players one by one, each walking every roster.
# Thread-local: a sim running on another API thread must never read this snapshot.
_U_ALL_PLAYERS_PASS = threading.local()


def _u_all_players(session: Any) -> List[Tuple[str, Any]]:
    held = getattr(_U_ALL_PLAYERS_PASS, "rows", None)
    if held is not None:
        rows = held.get(id(session))
        if rows is None:
            rows = _u_all_players_uncached(session)
            held[id(session)] = rows
        return list(rows)
    return _u_all_players_uncached(session)


def _u_all_players_uncached(session: Any, only: Optional[Set[str]] = None) -> List[Tuple[str, Any]]:
    """Every (club, player) once. ``only``: the same rows for just those clubs (earlier clubs
    are still walked, a player listed twice belongs to the first)."""
    rows: List[Tuple[str, Any]] = []
    seen = set()
    left = set(only) if only is not None else None
    for team_id, team in (getattr(session, "team_by_id", None) or {}).items():
        if left is not None:
            if not left:
                break
            if str(team_id) not in left:
                for bucket in ("roster", "ahl_roster"):
                    seen.update(str(getattr(p, "id", "") or "") for p in getattr(team, bucket, None) or [])
                continue
            left.discard(str(team_id))
        for bucket in ("roster", "ahl_roster"):
            for player in getattr(team, bucket, None) or []:
                pid = str(getattr(player, "id", "") or "")
                if not pid or pid in seen:
                    continue
                seen.add(pid)
                rows.append((str(team_id), player))
    return rows


def _u_current_meta(session: Any, calendar_idx: Optional[int] = None) -> Tuple[int, str, int]:
    day = int(calendar_idx if calendar_idx is not None else getattr(session, "calendar_cursor", 0) or 0)
    iso = ""
    calendar = getattr(session, "nhl_calendar", None) or []
    if 0 <= day < len(calendar):
        iso = str((calendar[day] or {}).get("iso") or "")
    season = int(getattr(session, "season_calendar_year", 2025) or 2025)
    return day, iso, season


def _u_read_numeric(player: Any, names: Tuple[str, ...], default: float = 50.0) -> float:
    containers = [player, getattr(player, "attributes", None), getattr(player, "ratings", None), getattr(player, "skills", None), getattr(player, "traits", None)]
    for container in containers:
        for name in names:
            value = _u_get(container, name, None)
            if value is None or value == "":
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            return number * 100.0 if -0.01 <= number <= 1.5 else number
    return float(default)


def _u_character(player: Any) -> float:
    try:
        return float(_player_character_0_100(player))
    except Exception:
        return _u_read_numeric(player, ("character", "professionalism", "sportsmanship"), 55.0)


def _u_psych_value(player: Any, names: Tuple[str, ...], default: float) -> float:
    psych = getattr(player, "psych", None)
    for name in names:
        value = _u_get(psych, name, None)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        return number * 100.0 if number <= 1.5 else number
    return default


def _u_contract_years(player: Any, season: int) -> int:
    contract = getattr(player, "contract", None)
    for name in ("years_remaining", "term_remaining", "remaining_years"):
        try:
            value = int(_u_get(contract, name, 0) or 0)
        except (TypeError, ValueError):
            value = 0
        if value > 0:
            return value
    try:
        expiry = int(_u_get(contract, "expiry_year", 0) or _u_get(contract, "expires", 0) or 0)
    except (TypeError, ValueError):
        expiry = 0
    return max(0, expiry - season) if expiry else 2


def _u_contract_satisfaction(session: Any, player: Any, entity: Dict[str, Any], season: int) -> Dict[str, float]:
    """One contract-satisfaction model (0–100) for every storyline reader.

    It used to be two unrelated writers on the same field: the life tick
    (38 + years_left × 18, so term alone decided it) and the coverage pass
    (100 − psych.contract_pressure). Components:
      security — years of term left (0 → 30, 4+ → 82)
      pay      — cap hit vs league market value: underpaid lowers it (20 … 80)
      pressure — psych.contract_pressure, the event-driven stress on the deal
    money_focus moves weight from security to pay; high ambition shaves a little."""
    personality = entity.get("personality") or {}
    years = _u_contract_years(player, season) if player is not None else 2
    security = _u_clip(30.0 + min(4, max(0, years)) * 13.0)
    pay = 55.0
    gap = 0.0
    cap_hit = _cap_hit_m(player) if player is not None else 0.0
    if player is not None and cap_hit > 0:
        try:
            from services.contract_economy import compute_market_value  # noqa: WPS433

            market = float(compute_market_value(player, getattr(getattr(session, "sim", None), "league", None)) or 0.0)
        except Exception:
            market = 0.0
        if market > 0:
            gap = max(-0.5, min(0.5, (cap_hit - market) / market))
            pay = 50.0 + gap * 60.0
    pressure = _u_psych_value(player, ("contract_pressure",), 50.0) if player is not None else 50.0
    money = float(personality.get("money_focus", 45)) / 100.0
    w_pay = 0.25 + 0.35 * money
    w_sec = 0.60 - 0.35 * money
    sat = w_sec * security + w_pay * pay + 0.15 * (100.0 - pressure)
    sat -= max(0.0, float(personality.get("ambition", 50)) - 70.0) * 0.18
    return {"satisfaction": round(_u_clip(sat), 1), "security": round(security, 1), "pay": round(pay, 1), "market_gap": round(gap, 3), "years_left": float(years)}


def _u_social_handle(name: str, player_id: str) -> str:
    base = "".join(ch for ch in name if ch.isalnum())[:15] or "Player"
    return f"@{base}{_u_seed(player_id, 'handle') % 90 + 10}"


def _u_trait_100(player: Any, *names: str, default: float = 50.0) -> float:
    """Read the chapter profile first, then PersonalityTraits, on one 0-100 axis."""
    profile = getattr(player, "attribute_profile", None)
    hidden = profile.get("hidden") if isinstance(profile, dict) else None
    chapters = profile.get("chapters") if isinstance(profile, dict) else None
    for name in names:
        for book in (hidden, chapters):
            if not isinstance(book, dict) or name not in book:
                continue
            try:
                number = float(book[name])
            except (TypeError, ValueError):
                continue
            return number * 100.0 if number <= 1.5 else number
    traits = getattr(player, "traits", None)
    psych = getattr(player, "psych", None)
    for name in names:
        value = None
        if traits is not None:
            value = getattr(traits, name, None)
        if value is None and psych is not None:
            value = getattr(psych, name, None)
        if value is None:
            value = _u_get(player, name, None)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        return number * 100.0 if number <= 1.5 else number
    return default


def _u_personality(player: Any, player_id: str) -> Dict[str, float]:
    """Wire Player.traits / Player.psych directly. Do not invent a second personality from a hash."""
    introversion = _u_trait_100(player, "introversion", default=50.0)
    loyalty = _u_trait_100(player, "loyalty", default=55.0)
    work_ethic = _u_trait_100(player, "work_ethic", "patience", default=55.0)
    chapters = {}
    profile = getattr(player, "attribute_profile", None)
    if isinstance(profile, dict) and isinstance(profile.get("chapters"), dict):
        chapters = profile["chapters"]
    try:
        chapter_character = float(chapters["character"]) if "character" in chapters else None
    except (TypeError, ValueError):
        chapter_character = None
    character = _u_clip(chapter_character if chapter_character is not None else _u_character(player))
    hidden = profile.get("hidden") if isinstance(profile, dict) else {}
    hidden = hidden if isinstance(hidden, dict) else {}
    # High emotional stability is low volatility. The chapter sheet has no
    # volatility field of its own, so the two stay one number.
    if "volatility" in hidden:
        volatility = _u_trait_100(player, "volatility", default=50.0)
    elif "emotional_stability" in hidden:
        volatility = 100.0 - _u_trait_100(player, "emotional_stability", default=50.0)
    else:
        volatility = _u_trait_100(player, "volatility", default=50.0)
    return {
        "character": character,
        "professionalism": _u_clip(work_ethic),
        "empathy": _u_clip(_u_trait_100(player, "family_priority", default=50.0) * 0.6 + (100.0 - _u_trait_100(player, "ego", default=50.0)) * 0.4),
        "accountability": _u_clip(_u_trait_100(player, "work_ethic", "coachability", default=55.0)),
        "loyalty": _u_clip(loyalty),
        "ego": _u_clip(_u_trait_100(player, "ego", default=50.0)),
        "volatility": _u_clip(float(volatility)),
        "competitiveness": _u_clip(_u_trait_100(player, "competitiveness", default=55.0)),
        "resilience": _u_clip(_u_trait_100(player, "resilience", "mental_toughness", default=55.0)),
        "leadership": _u_clip(_u_trait_100(player, "leadership", default=50.0)),
        "sociability": _u_clip(100.0 - introversion),
        "media_savvy": _u_clip(_u_trait_100(player, "media_comfort", default=50.0)),
        "ambition": _u_clip(_u_trait_100(player, "ambition", default=55.0)),
        "family_orientation": _u_clip(_u_trait_100(player, "family_priority", default=50.0)),
        "coachability": _u_clip(_u_trait_100(player, "coachability", default=55.0)),
        "money_focus": _u_clip(_u_trait_100(player, "money_focus", default=45.0)),
        "clutch": _u_clip(_u_trait_100(player, "clutch_tendency", default=50.0)),
    }


def _u_pick_niches(player: Any, personality: Dict[str, float], age: int, position: str) -> List[Dict[str, Any]]:
    ovr = _player_ovr99(player)
    candidates: List[Tuple[float, str]] = []
    candidates.append((personality["empathy"] + personality["sociability"] * 0.35, "glue_guy"))
    candidates.append((personality["professionalism"] + max(0, age - 27) * 3.0, "mentor"))
    candidates.append((personality["empathy"] + (100.0 - personality["volatility"]) * 0.45, "peacemaker"))
    candidates.append((personality["accountability"] + personality["competitiveness"] * 0.35, "accountability_driver"))
    candidates.append((personality["loyalty"] + personality["professionalism"] * 0.35, "culture_carrier"))
    candidates.append((personality["media_savvy"] + personality["leadership"] * 0.30, "media_shield"))
    candidates.append((personality["competitiveness"] + personality["sociability"] * 0.25, "spark_plug"))
    candidates.append((personality["resilience"] + personality["competitiveness"] * 0.35, "clutch_composure"))
    candidates.append((_u_read_numeric(player, ("defensive_awareness", "shot_blocking"), 50.0) + personality["leadership"] * 0.25, "penalty_kill_voice"))
    candidates.append((_u_read_numeric(player, ("faceoffs", "faceoff"), 45.0) + (8 if position == "C" else 0), "faceoff_specialist"))
    candidates.append((_u_read_numeric(player, ("passing", "offensive_awareness"), 50.0) + (8 if _pos_bucket(position) == "D" else 0), "power_play_quarterback"))
    candidates.append((_u_read_numeric(player, ("strength", "hand_eye", "checking"), 50.0), "net_front_menace"))
    candidates.append((personality["competitiveness"] + personality["volatility"] * 0.45, "agitator"))
    candidates.append((personality["ego"] + personality["resilience"] * 0.25, "streak_rider"))
    candidates.append((personality["professionalism"] + (100.0 - personality["ego"]) * 0.35, "quiet_professional"))
    candidates.append((personality["sociability"] + (100.0 - personality["volatility"]) * 0.20, "prankster"))
    if personality["volatility"] >= 62 and personality["competitiveness"] >= 62:
        candidates.append((personality["volatility"] + personality["competitiveness"] * 0.5, "volatile_competitor"))
    if personality["character"] <= 45 and personality["ego"] >= 62:
        candidates.append((personality["ego"] + (100.0 - personality["character"]), "self_first"))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    chosen: List[Dict[str, Any]] = []
    opposites = {
        "peacemaker": {"agitator", "volatile_competitor"},
        "agitator": {"peacemaker", "quiet_professional"},
        "volatile_competitor": {"peacemaker", "quiet_professional"},
        "quiet_professional": {"agitator", "volatile_competitor"},
    }
    for score, ability_id in candidates:
        if ability_id in {row["id"] for row in chosen}:
            continue
        held = {row["id"] for row in chosen}
        if opposites.get(ability_id, set()) & held:
            continue
        if score < 74.0 and len(chosen) >= 2:
            continue
        tier = 3 if score >= 125 else 2 if score >= 98 else 1
        meta = NICHE_ABILITY_CATALOG[ability_id]
        chosen.append(
            {
                "id": ability_id,
                "label": meta["label"],
                "tier": tier,
                "description": meta["description"],
                "room_effects": dict(meta.get("room") or {}),
                "game_effects": dict(meta.get("game") or {}),
            }
        )
        if len(chosen) >= (5 if ovr < 79 and personality["character"] >= 72 else 4):
            break
    return chosen


def _u_initial_concerns(player: Any, personality: Dict[str, float], age: int, season: int) -> Dict[str, Dict[str, Any]]:
    years = _u_contract_years(player, season)
    ovr = _player_ovr99(player)
    return {
        "role": {"label": "Role and ice time", "importance": _u_clip(45 + personality["ambition"] * 0.38), "satisfaction": 58.0, "trend": 0.0},
        "respect": {"label": "Respect from management", "importance": _u_clip(35 + personality["ego"] * 0.42), "satisfaction": 62.0, "trend": 0.0},
        "winning": {"label": "Competing for a winner", "importance": _u_clip(38 + personality["competitiveness"] * 0.48), "satisfaction": 55.0, "trend": 0.0},
        "contract": {"label": "Contract security", "importance": _u_clip(78 - years * 12 + personality["ambition"] * 0.18), "satisfaction": _u_clip(35 + years * 18), "trend": 0.0},
        "development": {"label": "Personal development", "importance": _u_clip(92 - max(0, age - 20) * 5), "satisfaction": 60.0 if ovr >= 76 else 48.0, "trend": 0.0},
        "home_life": {"label": "Home-life stability", "importance": _u_clip(35 + personality["family_orientation"] * 0.52), "satisfaction": 68.0, "trend": 0.0},
        "team_belonging": {"label": "Belonging in the room", "importance": _u_clip(40 + personality["sociability"] * 0.42), "satisfaction": 60.0, "trend": 0.0},
    }


def _u_create_player_entity(session: Any, team_id: str, player: Any) -> Dict[str, Any]:
    player_id = str(getattr(player, "id", "") or "")
    day, iso, season = _u_current_meta(session)
    age = _player_age(player)
    position = _u_position(player)
    personality = _u_personality(player, player_id)
    rng = random.Random(_u_seed("life", player_id))
    family_pull = float(personality.get("family_orientation", 50))
    vol = float(personality.get("volatility", 50))
    soc = float(personality.get("sociability", 50))
    rel_weights = [38, 36, 26]
    rel_weights[0] += max(0, 55 - family_pull) * 0.25
    rel_weights[2] += max(0, family_pull - 48) * 0.35
    relationship_status = rng.choices(["single", "partnered", "family_household"], weights=rel_weights)[0]
    dependents = 0 if relationship_status != "family_household" else rng.choice([1, 1, 2, 2, 3, 4])
    # Seeds sit above the meeting-issue thresholds (trust < 40, role <= 40, morale <= 45):
    # a player's grievances should come from what happens in the save, not the dice at creation.
    state = {
        # Content resting seed (~80). Grievances should come from the save, not dice.
        "morale": _u_psych_value(player, ("morale",), 80.0 + rng.uniform(-6, 8)),
        "confidence": _u_psych_value(player, ("confidence_level", "confidence"), 40.0 + float(personality.get("competitiveness", 50)) * 0.22 + rng.uniform(-12, 12)),
        "coach_trust": _u_psych_value(player, ("coach_trust",), 38.0 + float(personality.get("coachability", 50)) * 0.35 + rng.uniform(-10, 10)),
        "gm_trust": _u_clip(54.0 + rng.uniform(-8, 12)),
        "belonging": _u_clip(38.0 + soc * 0.28 + rng.uniform(-14, 16)),
        "energy": _u_clip(58.0 + rng.uniform(-16, 18)),
        "focus": _u_clip(50.0 + float(personality.get("professionalism", 50)) * 0.18 + rng.uniform(-14, 14)),
        "media_stress": _u_psych_value(player, ("media_stress",), 12.0 + (100.0 - float(personality.get("media_savvy", 50))) * 0.28 + vol * 0.08),
        "personal_stress": _u_clip(12.0 + vol * 0.22 + rng.uniform(-8, 18)),
        "role_satisfaction": _u_clip(58.0 + rng.uniform(-8, 14)),
    }
    return {
        "player_id": player_id,
        "player_name": _u_name(player),
        "team_id": str(team_id),
        "position": position,
        "age": age,
        "overall": round(_player_ovr99(player), 1),
        "created_season": season,
        "created_day": day,
        "last_tick_day": day,
        "personality": personality,
        "identity": {
            "name": _u_name(player),
            "age": age,
            "birth_city": str(getattr(getattr(player, "identity", None), "birth_city", "") or ""),
            "birth_country": str(getattr(getattr(player, "identity", None), "birth_country", "") or ""),
            "draft_year": int(getattr(getattr(player, "identity", None), "draft_year", 0) or 0),
            "draft_round": int(getattr(getattr(player, "identity", None), "draft_round", 0) or 0),
            "draft_pick": int(getattr(getattr(player, "identity", None), "draft_pick", 0) or 0),
            "position": position,
            "overall": round(_player_ovr99(player), 1),
        },
        "trusts": {
            "coach": round(_u_psych_value(player, ("coach_trust", "coach_relationship"), 55.0), 1),
            "gm": round(_u_psych_value(player, ("trust_in_management",), 55.0), 1),
            "teammates": round(_u_psych_value(player, ("trust_in_teammates",), 55.0), 1),
            "room": round(_u_psych_value(player, ("locker_room_fit",), 55.0), 1),
        },
        "personality_tags": [],
        "niche_abilities": _u_pick_niches(player, personality, age, position),
        "concerns": _u_initial_concerns(player, personality, age, season),
        "state": state,
        "life": {
            "relationship_status": relationship_status,
            "dependents": dependents,
            "home_stability": _u_clip(38 + float(personality.get("family_orientation", 50)) * 0.28 + rng.uniform(-22, 24)),
            "relocation_strain": _u_clip(rng.uniform(2, 28) + vol * 0.18),
            "community_connection": _u_clip(rng.uniform(8, 86) + (soc - 50) * 0.25),
            "city_attachment": _u_clip(rng.uniform(12, 78) + float(personality.get("loyalty", 50)) * 0.12),
            "financial_stress": _u_clip(rng.uniform(1, 42) + float(personality.get("money_focus", 45)) * 0.12),
            "sleep_quality": _u_clip(rng.uniform(38, 92) - vol * 0.12),
            "privacy_preference": "private" if soc <= 38 else ("public" if soc >= 68 else rng.choice(["private", "balanced", "public"])),
            "current_note": "Settling into the season.",
        },
        "social": {
            "handle": _u_social_handle(_u_name(player), player_id),
            "style": rng.choice(["quiet", "polished", "team_first", "playful", "online"]),
            "followers": int(max(700, _player_ovr99(player) ** 3 * rng.uniform(0.7, 3.5))),
            "fan_sentiment": 55.0,
            "last_post_day": -99,
        },
        "room_role": "member",
        "room_value": 50.0,
        "disruption_risk": 10.0,
        "reputation_tags": [],
        "memories": [],
        "attribute_ledger": [],
        "season_permanent_attribute_delta": {},
        "private": True,
        "last_updated_iso": iso,
    }


def _u_personality_tags(entity: Dict[str, Any]) -> List[str]:
    p = entity.get("personality") or {}
    tags: List[str] = []
    tests = [
        ("Team-first", p.get("character", 0) >= 64 and p.get("ego", 100) <= 54),
        ("Demanding", p.get("ambition", 0) >= 64),
        ("Emotionally volatile", p.get("volatility", 0) >= 64),
        ("Steady presence", p.get("resilience", 0) >= 64 and p.get("professionalism", 0) >= 60),
        ("Natural leader", p.get("leadership", 0) >= 64),
        ("Media savvy", p.get("media_savvy", 0) >= 64),
        ("Private personality", p.get("sociability", 100) <= 42),
        ("Highly coachable", p.get("coachability", 0) >= 66),
        ("Self-interested", p.get("character", 100) <= 46 and p.get("ego", 0) >= 60),
        ("Family-oriented", p.get("family_orientation", 0) >= 66),
        ("Money-driven", p.get("money_focus", 0) >= 66),
        ("Fierce competitor", p.get("competitiveness", 0) >= 68),
        ("Clutch", p.get("clutch", 0) >= 68),
        ("Thin-skinned", p.get("ego", 0) >= 68 and p.get("resilience", 100) <= 48),
    ]
    for label, applies in tests:
        if applies:
            tags.append(label)
    return tags[:5] or ["Balanced personality"]






def _u_pair_key(a: str, b: str) -> str:
    return "|".join(sorted((str(a), str(b))))


def _u_relationship(session: Any, team_id: str, a: str, b: str) -> Dict[str, Any]:
    rooms = getattr(session, "universe_locker_rooms", None) or {}
    room = rooms.setdefault(str(team_id), {})
    rels = room.setdefault("relationships", {})
    key = _u_pair_key(a, b)
    if key not in rels:
        entities = getattr(session, "universe_players", None) or {}
        pa = (entities.get(str(a)) or {}).get("personality") or {}
        pb = (entities.get(str(b)) or {}).get("personality") or {}
        rng = random.Random(_u_seed("relationship", key))
        compatibility = 54.0
        compatibility += (float(pa.get("empathy", 50)) + float(pb.get("empathy", 50)) - 100) * 0.10
        compatibility += (float(pa.get("character", 55)) + float(pb.get("character", 55)) - 100) * 0.09
        compatibility -= abs(float(pa.get("ego", 50)) - float(pb.get("ego", 50))) * 0.08
        compatibility -= (float(pa.get("volatility", 50)) + float(pb.get("volatility", 50)) - 100) * 0.06
        compatibility += rng.uniform(-14, 14)
        rels[key] = {
            "player_ids": [str(a), str(b)],
            "chemistry": _u_clip(compatibility),
            "trust": _u_clip(compatibility + rng.uniform(-8, 8)),
            "respect": _u_clip(compatibility + rng.uniform(-6, 12)),
            "tension": _u_clip(100 - compatibility + rng.uniform(-18, 4)),
            "familiarity": _u_clip(rng.uniform(18, 48)),
            "history": [],
        }
    rooms[str(team_id)] = room
    session.universe_locker_rooms = rooms
    return rels[key]


def _u_niche_ids(entity: Dict[str, Any]) -> List[str]:
    return [str(row.get("id") or "") for row in (entity.get("niche_abilities") or [])]


def _u_room_value(entity: Dict[str, Any]) -> Tuple[float, float]:
    p = entity.get("personality") or {}
    state = entity.get("state") or {}
    niches = _u_niche_ids(entity)
    positive = (
        float(p.get("character", 50)) * 0.22
        + float(p.get("professionalism", 50)) * 0.18
        + float(p.get("empathy", 50)) * 0.17
        + float(p.get("accountability", 50)) * 0.16
        + float(p.get("leadership", 50)) * 0.13
        + float(state.get("belonging", 50)) * 0.08
    )
    positive += sum(4.5 for n in niches if n in ("glue_guy", "mentor", "peacemaker", "culture_carrier", "accountability_driver", "quiet_professional"))
    disruption = max(0.0, 50.0 - float(p.get("character", 50))) * 0.72
    disruption += max(0.0, float(p.get("ego", 50)) - 62.0) * 0.35
    disruption += max(0.0, float(p.get("volatility", 50)) - 62.0) * 0.36
    disruption += max(0.0, 42.0 - float(state.get("role_satisfaction", 55))) * 0.35
    if "self_first" in niches:
        disruption += 12
    return _u_clip(positive), _u_clip(disruption)


def _u_compute_factions(player_ids: List[str], relationships: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    unseen = set(player_ids)
    factions: List[Dict[str, Any]] = []
    while unseen:
        seed = sorted(unseen)[0]
        stack = [seed]
        members: List[str] = []
        unseen.remove(seed)
        while stack:
            current = stack.pop()
            members.append(current)
            for candidate in list(unseen):
                rel = relationships.get(_u_pair_key(current, candidate)) or {}
                if float(rel.get("chemistry", 0)) >= 67 and float(rel.get("trust", 0)) >= 60:
                    unseen.remove(candidate)
                    stack.append(candidate)
        if len(members) >= 2:
            factions.append({"id": f"faction_{_u_seed(*members) % 100000}", "player_ids": sorted(members), "strength": min(100, 48 + len(members) * 9)})
    return sorted(factions, key=lambda row: (-len(row["player_ids"]), row["id"]))[:6]


def _u_rebuild_locker_room(session: Any, team_id: str) -> Dict[str, Any]:
    entities = getattr(session, "universe_players", None) or {}
    players = _u_team_players(session, team_id)
    player_ids = [str(getattr(p, "id", "") or "") for p in players if str(getattr(p, "id", "") or "")]
    rooms = getattr(session, "universe_locker_rooms", None) or {}
    old_room = dict(rooms.get(str(team_id)) or {})
    relationships = dict(old_room.get("relationships") or {})
    for i, first in enumerate(player_ids):
        for second in player_ids[i + 1:]:
            _u_relationship(session, team_id, first, second)
    old_room = dict((getattr(session, "universe_locker_rooms", None) or {}).get(str(team_id)) or {})
    relationships = dict(old_room.get("relationships") or {})
    active_rels = [relationships.get(_u_pair_key(a, b)) or {} for i, a in enumerate(player_ids) for b in player_ids[i + 1:]]
    rows: List[Dict[str, Any]] = []
    for player_id in player_ids:
        entity = entities.get(player_id) or {}
        value, disruption = _u_room_value(entity)
        entity["room_value"] = value
        entity["disruption_risk"] = disruption
        rows.append(entity)
    leaders = sorted(rows, key=lambda row: (-float(row.get("room_value", 0)), -float((row.get("personality") or {}).get("leadership", 0))))
    for entity in rows:
        niches = _u_niche_ids(entity)
        if entity in leaders[:2] and float(entity.get("room_value", 0)) >= 67:
            entity["room_role"] = "leadership_group"
        elif "glue_guy" in niches or "peacemaker" in niches:
            entity["room_role"] = "connector"
        elif "mentor" in niches:
            entity["room_role"] = "mentor"
        elif float(entity.get("disruption_risk", 0)) >= 50:
            entity["room_role"] = "disruptor_risk"
        else:
            entity["room_role"] = "member"
    avg_chem = sum(float(row.get("chemistry", 50)) for row in active_rels) / max(1, len(active_rels))
    avg_tension = sum(float(row.get("tension", 30)) for row in active_rels) / max(1, len(active_rels))
    avg_morale = sum(float((row.get("state") or {}).get("morale", 55)) for row in rows) / max(1, len(rows))
    avg_conf = sum(float((row.get("state") or {}).get("confidence", 55)) for row in rows) / max(1, len(rows))
    avg_prof = sum(float((row.get("personality") or {}).get("professionalism", 55)) for row in rows) / max(1, len(rows))
    avg_account = sum(float((row.get("personality") or {}).get("accountability", 55)) for row in rows) / max(1, len(rows))
    positive_niches = sum(1 for row in rows for n in _u_niche_ids(row) if n in ("glue_guy", "peacemaker", "culture_carrier", "quiet_professional"))
    disruptors = [row for row in rows if float(row.get("disruption_risk", 0)) >= 48]
    high_character_depth = [row for row in rows if float(row.get("overall", 99)) < 80 and float(row.get("room_value", 0)) >= 70]
    unity = _u_clip(avg_chem * 0.48 + avg_morale * 0.28 + 12 + positive_niches * 1.1 - len(disruptors) * 1.7)
    tension = _u_clip(avg_tension * 0.55 + len(disruptors) * 7 - positive_niches * 1.4)
    room = {
        **old_room,
        "team_id": str(team_id),
        "culture": {
            "unity": unity,
            "tension": tension,
            "confidence": _u_clip(avg_conf),
            "accountability": _u_clip(avg_account + len([r for r in rows if "accountability_driver" in _u_niche_ids(r)]) * 2),
            "work_ethic": _u_clip(avg_prof),
            "leadership": _u_clip(sum(float((r.get("personality") or {}).get("leadership", 50)) for r in leaders[:5]) / max(1, min(5, len(leaders)))),
            "belonging": _u_clip(sum(float((r.get("state") or {}).get("belonging", 55)) for r in rows) / max(1, len(rows))),
        },
        "relationships": relationships,
        "leadership_group": [row.get("player_id") for row in leaders[:5]],
        "high_character_depth_players": [row.get("player_id") for row in high_character_depth],
        "disruptor_risks": [row.get("player_id") for row in disruptors],
        "factions": _u_compute_factions(player_ids, relationships),
        "last_updated_day": _u_current_meta(session)[0],
    }
    rooms[str(team_id)] = room
    session.universe_locker_rooms = rooms
    return room


def _u_add_memory(entity: Dict[str, Any], *, kind: str, summary: str, day: int, iso: str, emotional_delta: float = 0.0, related_ids: Optional[List[str]] = None, public: bool = False) -> None:
    memories = list(entity.get("memories") or [])
    memories.append(
        {
            "id": f"mem_{uuid.uuid4().hex[:10]}",
            "kind": kind,
            "summary": summary,
            "calendar_day": day,
            "calendar_iso": iso,
            "emotional_delta": float(emotional_delta),
            "related_player_ids": list(related_ids or []),
            "public": bool(public),
        }
    )
    entity["memories"] = memories[-UNIVERSE_MAX_MEMORIES:]


def _u_apply_profile_delta(entity: Dict[str, Any], dotted_key: str, delta: float) -> Dict[str, Any]:
    pieces = dotted_key.split(".")
    node = entity
    for piece in pieces[:-1]:
        child = node.get(piece)
        if not isinstance(child, dict):
            child = {}
            node[piece] = child
        node = child
    leaf = pieces[-1]
    before = float(node.get(leaf, 50.0) or 0.0)
    after = _u_clip(before + float(delta))
    node[leaf] = after
    return {"field": dotted_key, "before": before, "after": after, "delta": round(after - before, 2)}


# Meeting outcomes name skills loosely ("skating", "passing"); Player.ratings uses detailed keys.
_UNIVERSE_RATING_GROUPS: Dict[str, Tuple[str, ...]] = {
    "skating": ("skg_speed", "skg_acceleration", "skg_agility", "skg_edge_work", "skg_explosiveness"),
    "speed": ("skg_speed", "skg_acceleration", "skg_top_speed_control"),
    "agility": ("skg_agility", "skg_edge_work", "skg_pivot_speed"),
    "hockey_sense": ("iqm_hockey_iq", "iqm_game_sense", "iqm_awareness", "pm_offensive_anticipation"),
    "offensive_awareness": ("off_offensive_awareness", "pm_offensive_read", "pm_offensive_anticipation"),
    "defensive_awareness": ("def_defensive_awareness", "def_defensive_reads", "def_gap_control"),
    "passing": ("pm_passing_accuracy", "pm_passing_vision", "pm_puck_distribution"),
    "puck_control": ("pc_puck_control", "pc_stickhandling", "pc_puck_protection"),
    "shot_accuracy": ("off_wrist_shot_accuracy", "off_puck_placement", "off_finishing"),
    "faceoffs": ("def_faceoffs",),
    "discipline": ("iqm_discipline",),
    "checking": ("phy_checking", "phy_strength", "def_board_battles"),
    "shot_blocking": ("def_shot_blocking",),
    "stick_checking": ("def_stick_checking", "def_interception_skill"),
    "stamina": ("phy_stamina", "phy_endurance"),
    "rebound_control": ("g_rebound_control_g",),
    "positioning": ("g_positioning",),
}


def _u_write_rating_group(player: Any, attribute: str, delta: float) -> Tuple[Optional[float], Optional[float], str]:
    ratings = getattr(player, "ratings", None)
    keys = [k for k in _UNIVERSE_RATING_GROUPS.get(attribute, ()) if isinstance(ratings, dict) and k in ratings]
    if not keys:
        return None, None, "ledger_only"
    befores, afters = [], []
    for k in keys:
        try:
            v = float(ratings[k])
        except (TypeError, ValueError):
            continue
        unit = 0.01 if v <= 1.5 else 1.0
        lo, hi = (0.0, 1.0) if unit == 0.01 else (1.0, 99.0)
        nv = max(lo, min(hi, v + float(delta) * unit))
        ratings[k] = nv
        befores.append(v / unit)
        afters.append(nv / unit)
    inv = getattr(player, "_invalidate_ovr_memo", None)
    if callable(inv):
        inv()
    if not befores:
        return None, None, "ledger_only"
    return round(sum(befores) / len(befores), 2), round(sum(afters) / len(afters), 2), f"ratings[{','.join(keys)}]"


def _u_write_actual_attribute(player: Any, attribute: str, delta: float) -> Tuple[Optional[float], Optional[float], str]:
    if attribute in _UNIVERSE_RATING_GROUPS:
        res = _u_write_rating_group(player, attribute, delta)
        if res[2] != "ledger_only":
            return res
    aliases = _UNIVERSE_ATTRIBUTE_ALIASES.get(attribute, (attribute,))
    containers: List[Tuple[str, Any]] = [
        ("attributes", getattr(player, "attributes", None)),
        ("ratings", getattr(player, "ratings", None)),
        ("skills", getattr(player, "skills", None)),
        ("player", player),
    ]
    for container_name, container in containers:
        if container is None:
            continue
        for alias in aliases:
            exists = alias in container if isinstance(container, dict) else hasattr(container, alias)
            if not exists:
                continue
            raw = _u_get(container, alias, None)
            try:
                before = float(raw)
            except (TypeError, ValueError):
                continue
            scale = 0.01 if -0.01 <= before <= 1.5 else 1.0
            lo, hi = (0.0, 1.0) if scale == 0.01 else (1.0, 99.0)
            after = max(lo, min(hi, before + float(delta) * scale))
            if isinstance(container, dict):
                container[alias] = after
            else:
                try:
                    setattr(container, alias, after)
                except Exception:
                    continue
            return before, after, f"{container_name}.{alias}"
    return None, None, "ledger_only"


def _u_apply_attribute_change(session: Any, player_id: str, change: Dict[str, Any], source_id: str) -> Dict[str, Any]:
    entities = getattr(session, "universe_players", None) or {}
    entity = entities.get(str(player_id)) or {}
    attribute = str(change.get("attribute") or "").strip()
    requested = float(change.get("delta") or 0.0)
    permanent = bool(change.get("permanent"))
    duration_games = int(change.get("duration_games") or 0)
    season = _u_current_meta(session)[2]
    if permanent:
        caps = entity.setdefault("season_permanent_attribute_delta", {})
        cap_key = f"{season}:{attribute}"
        used = float(caps.get(cap_key, 0.0) or 0.0)
        if requested > 0:
            actual_delta = min(requested, max(0.0, UNIVERSE_PERMANENT_ATTRIBUTE_CAP - used))
        else:
            actual_delta = max(requested, min(0.0, -UNIVERSE_PERMANENT_ATTRIBUTE_CAP - used))
        caps[cap_key] = round(used + actual_delta, 2)
    else:
        actual_delta = requested
    player = _player_from_roster(session, str(player_id))
    before: Optional[float] = None
    after: Optional[float] = None
    location = "ledger_only"
    if player is not None and permanent and attribute and actual_delta:
        before, after, location = _u_write_actual_attribute(player, attribute, actual_delta)
    elif player is not None and attribute and actual_delta and duration_games > 0:
        # Temporary boosts (a kept PP promise, a hot-hand bump) used to be written to the
        # ledger only and never touched the player. Apply for real and undo exactly what
        # landed, per rating key, after N games (player_directives.tick_temp_attributes).
        ratings = getattr(player, "ratings", None)
        snap = dict(ratings) if isinstance(ratings, dict) else {}
        before, after, location = _u_write_actual_attribute(player, attribute, actual_delta)
        moved: Dict[str, float] = {}
        if isinstance(ratings, dict):
            for k, v in ratings.items():
                try:
                    d = float(v) - float(snap.get(k, v))
                except (TypeError, ValueError):
                    continue
                if abs(d) > 1e-9:
                    moved[str(k)] = d
        if moved:
            temp = list(getattr(player, "_gm_temp_attrs", None) or [])
            temp.append({"attribute": attribute, "keys": moved, "games": int(duration_games), "reason": str(change.get("reason") or "")})
            try:
                setattr(player, "_gm_temp_attrs", temp[-12:])
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    receipt = {
        "id": f"attr_{uuid.uuid4().hex[:10]}",
        "source_id": source_id,
        "player_id": str(player_id),
        "attribute": attribute,
        "requested_delta": requested,
        "applied_delta": actual_delta,
        "permanent": permanent,
        "duration_games": duration_games,
        "before": before,
        "after": after,
        "location": location,
        "season": season,
    }
    ledger = list(entity.get("attribute_ledger") or [])
    ledger.append(receipt)
    entity["attribute_ledger"] = ledger[-60:]
    if not permanent and actual_delta and duration_games > 0:
        modifiers = dict(getattr(session, "universe_attribute_modifiers", None) or {})
        rows = list(modifiers.get(str(player_id)) or [])
        rows.append(
            {
                "id": receipt["id"],
                "source_id": source_id,
                "attribute": attribute,
                "delta": actual_delta,
                "games_remaining": duration_games,
                "reason": str(change.get("reason") or "Narrative interaction"),
            }
        )
        modifiers[str(player_id)] = rows[-16:]
        session.universe_attribute_modifiers = modifiers
    return receipt


def _u_change_relationship(session: Any, team_id: str, a: str, b: str, changes: Dict[str, Any], summary: str = "") -> List[Dict[str, Any]]:
    if not a or not b or a == b:
        return []
    rel = _u_relationship(session, team_id, a, b)
    receipts: List[Dict[str, Any]] = []
    for field, delta in changes.items():
        before = float(rel.get(field, 50.0) or 0.0)
        after = _u_clip(before + float(delta))
        rel[field] = after
        receipts.append({"field": field, "before": before, "after": after, "delta": round(after - before, 2)})
    if summary:
        history = list(rel.get("history") or [])
        history.append({"summary": summary, "calendar_day": _u_current_meta(session)[0]})
        rel["history"] = history[-16:]
    return receipts


def _u_reporter_relationship(session: Any, reporter_id: str, player_id: str) -> Dict[str, Any]:
    # Look up in place. Copying the whole table (every reporter x player) on each
    # read was ~10s per 10 sim days.
    store = getattr(session, "universe_reporter_relationships", None)
    if not isinstance(store, dict):
        store = {}
        session.universe_reporter_relationships = store
    key = f"{reporter_id}|{player_id}"
    if key not in store:
        rng = random.Random(_u_seed("reporter_relationship", key))
        store[key] = {
            "reporter_id": reporter_id,
            "player_id": player_id,
            "access": _u_clip(48 + rng.uniform(-12, 14)),
            "trust": _u_clip(52 + rng.uniform(-12, 12)),
            "friction": _u_clip(24 + rng.uniform(-10, 16)),
            "fairness_view": _u_clip(55 + rng.uniform(-12, 12)),
            "interview_count": 0,
            "history": [],
        }
    session.universe_reporter_relationships = store
    return store[key]


def _u_append_event(session: Any, event: Dict[str, Any]) -> None:
    rows = list(getattr(session, "universe_event_log", None) or [])
    rows.append(event)
    session.universe_event_log = rows[-UNIVERSE_MAX_EVENTS:]




def _u_player_post_text(entity: Dict[str, Any], kind: str) -> str:
    from app.sim_engine.franchise.social_copy_engine import compose_player_post  # noqa: WPS433

    mood_map = {
        "support": "grateful",
        "community": "grateful",
        "win": "win",
        "loss": "loss",
        "frustrated": "frustrated",
    }
    rng = random.Random(_u_seed(entity.get("player_id"), kind, _u_current_meta_placeholder(entity)))
    return compose_player_post(entity, mood_map.get(kind, "win"), rng)


def _flair_from_knowledge_type(ktype: str) -> str:
    k = str(ktype or "report").lower()
    if k == "fact":
        return "Confirmed"
    if k in ("claim", "corroborated_claim"):
        return "Rumor"
    if k == "speculation":
        return "Discussion"
    return "Analysis"


def _team_subreddit_name(session: Any, team_id: str) -> str:
    tm = (getattr(session, "team_by_id", None) or {}).get(str(team_id or ""))
    if tm is None:
        return "hockey"
    name = str(getattr(tm, "name", "") or getattr(tm, "city", "") or "Team")
    slug = re.sub(r"[^A-Za-z0-9]+", "", name.split()[-1] if name else "Team")
    return slug or "hockey"


def _resolve_subreddit(session: Any, sl: Dict[str, Any]) -> str:
    utid = str(getattr(session, "user_team_id") or "")
    tid = str(sl.get("team_id") or utid)
    cat = str(sl.get("category") or "").lower()
    if not tid or "league" in cat or int(sl.get("heat") or 0) >= 90 and not sl.get("player_id"):
        return "r/hockey"
    return f"r/{_team_subreddit_name(session, tid)}"


def _team_from_subreddit(subreddit: str) -> str:
    slug = str(subreddit or "").replace("r/", "").strip()
    return slug


def _reddit_thread_title(sl: Dict[str, Any], rng: random.Random, session: Any = None) -> str:
    from app.sim_engine.franchise.social_copy_engine import build_evidence_context, compose_reddit_thread_from_template  # noqa: WPS433

    ctx = build_evidence_context(sl, session)
    if rng.random() < 0.72:
        title, _ = compose_reddit_thread_from_template(sl, ctx, rng)
        if title:
            return title[:120]
    headline = str(sl.get("headline") or "Thread")
    ktype = str(sl.get("knowledge_type") or "")
    if ktype in ("claim", "speculation"):
        prefixes = ["[Rumor]", "Hearing that", "Is it just me or", "Real talk:"]
        return f"{rng.choice(prefixes)} {headline}"[:120]
    if ktype == "fact":
        return headline[:120]
    return f"Discussion: {headline}"[:120]


def _reddit_op_body(sl: Dict[str, Any], archetype: str, rng: random.Random, session: Any = None) -> str:
    from app.sim_engine.franchise.social_copy_engine import (  # noqa: WPS433
        build_evidence_context,
        compose_ambient_fan_post,
        compose_reddit_thread_from_template,
    )

    ctx = build_evidence_context(sl, session)
    if rng.random() < 0.68:
        _, body = compose_reddit_thread_from_template(sl, ctx, rng)
        if body:
            if archetype == "stats_nerd" and "[OC]" not in body:
                return f"{body} [OC] PPG {ctx.get('ppg')} through {ctx.get('games_played')} GP."[:900]
            if archetype == "old_guard":
                return f"{body} Back in my day we didn't need headlines for this."[:900]
            return body[:900]
    tone_map = {
        "diehard_optimist": "hype",
        "diehard_doomer": "outrage",
        "stats_nerd": "concern",
        "old_guard": "concern",
        "rival_troll": "outrage",
    }
    base = compose_ambient_fan_post(tone_map.get(archetype, "concern"), ctx, rng, sl)
    if archetype == "stats_nerd":
        return f"{base} [OC] PPG {ctx.get('ppg')} through {ctx.get('games_played')} GP."
    if archetype == "old_guard":
        return f"{base} Back in my day we didn't need headlines for this."
    return base


def _reddit_top_comments(session: Any, sl: Dict[str, Any], subreddit: str, rng: random.Random) -> Tuple[List[Dict[str, Any]], float]:
    from app.sim_engine.franchise.social_copy_engine import build_evidence_context, compose_ambient_fan_post  # noqa: WPS433

    ctx = build_evidence_context(sl, session)
    utid = str(getattr(session, "user_team_id") or "")
    is_user_team = subreddit != "r/hockey" and _team_subreddit_name(session, utid).lower() in subreddit.lower()
    comments: List[Dict[str, Any]] = []
    sentiments: List[float] = []
    archetypes = list(REDDIT_FAN_ARCHETYPES.keys())
    for i in range(rng.randint(2, 5)):
        if is_user_team and rng.random() < 0.35:
            arch = "rival_troll"
            rival_ids = [tid for tid in (getattr(session, "team_by_id", None) or {}) if str(tid) != utid]
            rival = rng.choice(rival_ids) if rival_ids else utid
            author = f"u/{_team_subreddit_name(session, rival)}Fan{rng.randint(10, 999)}"
            is_rival = True
            sent = -0.6
            tone = "outrage"
        else:
            arch = rng.choice([a for a in archetypes if a != "rival_troll"] or archetypes)
            author = f"u/{rng.choice(['PuckWatch', 'GlassSeats', 'ThirdLine', 'CapFriendly', 'OldTimer'])}{rng.randint(10, 9999)}"
            is_rival = False
            meta = REDDIT_FAN_ARCHETYPES.get(arch, {})
            tone = {"hopeful": "hype", "critical": "outrage", "analytical": "concern", "nostalgic": "concern", "hostile": "outrage"}.get(
                str(meta.get("tone")), "concern"
            )
            sent = {"hype": 0.7, "outrage": -0.65, "concern": -0.15, "meme": 0.2}.get(tone, 0.0)
        text = compose_ambient_fan_post(tone if tone != "meme" else "meme", ctx, rng)
        if i == 0 and str(sl.get("reporter_name") or ""):
            text = f"{text} ({sl.get('reporter_name')} had something on this too.)"
        up = int(rng.randint(12, 400) * float(REDDIT_FAN_ARCHETYPES.get(arch, {}).get("upvote_bias", 1.0)))
        comments.append({"author": author, "archetype": arch, "text": text[:280], "upvotes": up, "is_rival": is_rival})
        sentiments.append(sent)
    avg_sent = sum(sentiments) / max(1, len(sentiments))
    return comments, avg_sent


def _apply_reddit_sentiment_to_engagement(session: Any, thread: Dict[str, Any]) -> None:
    confidence = float(thread.get("upvote_ratio") or 0.75)
    weight = REDDIT_ENGAGEMENT_WEIGHT * confidence
    delta = float(thread.get("sentiment_score") or 0) * weight
    sub = str(thread.get("subreddit") or "r/hockey")
    utid = str(getattr(session, "user_team_id") or "")
    if sub == "r/hockey":
        team_id = utid
        scale = 0.3
    else:
        team_id = utid
        for tid in (getattr(session, "team_by_id", None) or {}):
            if _team_subreddit_name(session, str(tid)).lower() in sub.lower():
                team_id = str(tid)
                break
        scale = 1.0
    apply_fan_engagement_delta(session, team_id, delta * scale, source="reddit_thread")


def _u_add_reddit_thread(session: Any, sl: Dict[str, Any], rng: Optional[random.Random] = None) -> Optional[Dict[str, Any]]:
    heat = int(sl.get("heat") or 0)
    if heat < 15:
        return None
    r = rng or random.Random(_u_seed(sl.get("storyline_id"), "reddit", heat))
    subreddit = _resolve_subreddit(session, sl)
    ktype = str(sl.get("knowledge_type") or "report")
    flair = _flair_from_knowledge_type(ktype)
    if str(sl.get("reporter_id") or "") == "hart":
        flair = "Discussion"
    arch_key = r.choice(list(REDDIT_FAN_ARCHETYPES.keys()))
    if arch_key == "rival_troll" and subreddit == "r/hockey":
        arch_key = "stats_nerd"
    op_author = f"u/{r.choice(['ThrowawayGM', 'GlassSeats', 'ThirdLineTruth', 'CapWatcher', 'RinkRat'])}{r.randint(100, 9999)}"
    day, iso, _ = _u_current_meta(session)
    comments, comment_sent = _reddit_top_comments(session, sl, subreddit, r)
    op_sent = {"diehard_optimist": 0.5, "diehard_doomer": -0.55, "stats_nerd": 0.1, "old_guard": -0.1, "rival_troll": -0.7}.get(arch_key, 0.0)
    sentiment_score = (op_sent + comment_sent) / 2.0
    if ktype == "fact":
        upvote_ratio = round(r.uniform(0.88, 0.97), 2)
    elif ktype in ("claim", "speculation"):
        upvote_ratio = round(r.uniform(0.55, 0.75), 2)
    else:
        upvote_ratio = round(r.uniform(0.72, 0.88), 2)
    thread = {
        "thread_id": f"ih_{uuid.uuid4().hex[:10]}",
        "subreddit": subreddit,
        "title": _reddit_thread_title(sl, r, session),
        "op_author": op_author,
        "op_archetype": arch_key,
        "flair": flair,
        "body": _reddit_op_body(sl, arch_key, r, session),
        "upvotes": int(heat * 18 + r.randint(40, 800)),
        "upvote_ratio": upvote_ratio,
        "comment_count": len(comments) + r.randint(3, 40),
        "top_comments": comments,
        "storyline_id": str(sl.get("storyline_id") or sl.get("id") or ""),
        "knowledge_type": ktype,
        "sentiment_score": round(sentiment_score, 3),
        "created_at": iso,
        "calendar_day": day,
        "heat": heat,
        "player_id": sl.get("player_id"),
        "player_name": sl.get("player_name"),
        "source_trade_id": str(sl.get("source_trade_id") or sl.get("trade_id") or ""),
    }
    threads = list(getattr(session, "reddit_threads", None) or [])
    threads.append(thread)
    session.reddit_threads = _trim_legacy_social_posts(threads, UNIVERSE_MAX_REDDIT_THREADS)
    _apply_reddit_sentiment_to_engagement(session, thread)
    return thread


def _u_current_meta_placeholder(entity: Dict[str, Any]) -> Any:
    return entity.get("last_tick_day", 0)


def _u_add_social_post(session: Any, post: Dict[str, Any]) -> Dict[str, Any]:
    day, iso, _ = _u_current_meta(session)
    row = {
        "id": str(post.get("id") or f"soc_u_{uuid.uuid4().hex[:10]}"),
        "calendar_day": day,
        "calendar_iso": iso,
        "author_type": "fan",
        "author_name": "Hockey Fan",
        "handle": f"@PuckFan{_u_seed(day, uuid.uuid4().hex) % 9000 + 1000}",
        "verified": False,
        "text": "Hockey night.",
        "likes": 0,
        "reposts": 0,
        "replies": 0,
        "platform": "twitter_style_feed",
        **post,
    }
    posts = list(getattr(session, "social_posts", None) or [])
    posts.append(row)
    session.social_posts = _trim_legacy_social_posts(posts, UNIVERSE_MAX_SOCIAL_POSTS)
    return row


def _u_social_burst(session: Any, storyline: Dict[str, Any], event: Dict[str, Any], rng: random.Random) -> None:
    """Auto social burst disabled — static templates served via payload."""
    return


def _u_social_burst_legacy(session: Any, storyline: Dict[str, Any], event: Dict[str, Any], rng: random.Random) -> None:
    if not storyline:
        return
    from app.sim_engine.franchise.social_copy_engine import (  # noqa: WPS433
        build_evidence_context,
        compose_ambient_fan_post,
        compose_player_post,
        compose_reporter_post,
    )

    heat = int(storyline.get("heat") or 35)
    participants = list(event.get("participants") or [])
    entities = getattr(session, "universe_players", None) or {}
    reporter = _pick_reporter_for_storyline(storyline, session)
    root = _u_add_social_post(
        session,
        {
            "author_type": "reporter",
            "author_id": reporter["id"],
            "author_name": reporter["name"],
            "handle": f"@{reporter['name'].replace(' ', '')}",
            "verified": True,
            "outlet": reporter["outlet"],
            "text": compose_reporter_post(storyline, reporter, rng, session)[:280],
            "related_headline": storyline.get("headline"),
            "storyline_id": storyline.get("storyline_id"),
            "universe_event_id": event.get("id"),
            "sentiment": "reporting",
            "likes": rng.randint(180, 900) + heat * 35,
            "reposts": rng.randint(40, 220) + heat * 11,
            "replies": rng.randint(30, 180) + heat * 7,
        },
    )
    ctx = build_evidence_context(storyline, session)
    fan_sentiments = ["hype", "concern", "meme", "outrage"] if heat >= 60 else ["hype", "concern", "meme"]
    for index in range(2 + (1 if heat >= 60 else 0)):
        sent = rng.choice(fan_sentiments)
        _u_add_social_post(
            session,
            {
                "author_name": rng.choice(["Rink Rat", "Cap Space Enjoyer", "Fourth Line Truthers", "PuckWatch", "Hockey After Dark"]),
                "handle": f"@FanVoice{rng.randint(100, 9999)}",
                "text": compose_ambient_fan_post(sent, ctx, rng, storyline, reporter),
                "reply_to_id": root["id"] if index > 0 else None,
                "storyline_id": storyline.get("storyline_id"),
                "universe_event_id": event.get("id"),
                "sentiment": rng.choice(["supportive", "skeptical", "joking", "concerned"]),
                "likes": rng.randint(15, 900),
                "reposts": rng.randint(2, 120),
                "replies": rng.randint(1, 90),
            },
        )
    if participants and heat >= 42:
        entity = entities.get(str(participants[0])) or {}
        style = str((entity.get("social") or {}).get("style") or "quiet")
        if style != "quiet" and rng.random() < 0.48:
            mood = "frustrated" if heat >= 65 else "win"
            _u_add_social_post(
                session,
                {
                    "author_type": "player",
                    "author_id": entity.get("player_id"),
                    "author_name": entity.get("player_name"),
                    "handle": (entity.get("social") or {}).get("handle"),
                    "verified": True,
                    "text": compose_player_post(entity, mood, rng),
                    "reply_to_id": root["id"],
                    "storyline_id": storyline.get("storyline_id"),
                    "universe_event_id": event.get("id"),
                    "sentiment": "personal",
                    "likes": rng.randint(800, 18000),
                    "reposts": rng.randint(100, 2500),
                    "replies": rng.randint(120, 3200),
                },
            )
    _u_add_reddit_thread(session, storyline, rng)


def _u_choice(choice_id: str, label: str, description: str, outcome: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": choice_id, "label": label, "description": description, "outcome": outcome}


def _u_attach_interaction_trigger(session: Any, interaction: Dict[str, Any], score: float = 0.0) -> Dict[str, Any]:
    from app.sim_engine.franchise.storyline_procedural import build_interaction_trigger_context  # noqa: WPS433

    actor_id = str(interaction.get("actor_id") or interaction.get("player_id") or "")
    target_id = str(interaction.get("target_id") or "")
    team_id = str(interaction.get("team_id") or "")
    entities = getattr(session, "universe_players", None) or {}
    actor = entities.get(actor_id) or {}
    target = entities.get(target_id) if target_id else None
    room = _u_rebuild_locker_room(session, team_id) if team_id else {}
    rel_tension = 0.0
    if actor_id and target_id:
        for rel in (room.get("relationships") or {}).values():
            ids = [str(pid) for pid in (rel.get("player_ids") or [])]
            if actor_id in ids and target_id in ids:
                rel_tension = float(rel.get("tension", 0))
                break
    ctx = build_interaction_trigger_context(
        kind=str(interaction.get("kind") or ""),
        actor=actor,
        target=target,
        score=float(score or interaction.get("score") or 0),
        reporter_name=str(interaction.get("reporter_name") or ""),
        room_tension=float((room.get("culture") or {}).get("tension", 0)),
        rel_tension=rel_tension,
    )
    interaction["trigger_context"] = ctx
    reasons = list(ctx.get("reason_lines") or [])
    # Ground the complaint in his real numbers so it's never "frustrated" with no why.
    try:
        facts_pid = str(interaction.get("facts_player_id") or actor_id or "")
        facts = _u_player_fact_bits(session, facts_pid) if facts_pid else {}
        facts_ent = entities.get(facts_pid) or actor
        facts_name = str(facts_ent.get("player_name") or "").split(" ")[-1] or "His"
        st = actor.get("state") or {}
        hard: List[str] = []
        if facts.get("line"):
            hard.append(f"{facts_name} this season: {facts['line']}")
        if float(st.get("role_satisfaction", 60) or 60) < 50:
            hard.append(f"Role satisfaction {float(st.get('role_satisfaction')):.0f}/100 — usage below what he thinks he's earned")
        if float(st.get("morale", 55) or 55) < 45:
            hard.append(f"Morale {float(st.get('morale')):.0f}/100")
        if float(st.get("gm_trust", 60) or 60) < 45:
            hard.append(f"Trust in management {float(st.get('gm_trust')):.0f}/100")
        promises = [
            pr for pr in (getattr(session, "universe_promises", None) or [])
            if str(pr.get("player_id") or "") == actor_id and str(pr.get("status") or "") == "broken"
        ]
        if promises:
            hard.append(f"{len(promises)} broken promise{'s' if len(promises) != 1 else ''} on record")
        reasons = hard + [r for r in reasons if r not in hard]
        if hard and interaction.get("summary"):
            told = str(interaction["summary"]).rstrip()
            stop = "" if told[-1:] in ".!?\"'" else "."
            interaction["summary"] = f"{told}{stop} {'. '.join(hard[:2])}."
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    interaction["trigger_reasons"] = reasons
    interaction["trigger_reason"] = str(ctx.get("reason_text") or "") or (reasons[0] if reasons else "")
    return interaction


def _u_make_interaction(session: Any, team_id: str, kind: str, actor_id: str, target_id: str, rng: random.Random, score: float) -> Dict[str, Any]:
    entities = getattr(session, "universe_players", None) or {}
    actor = entities.get(actor_id) or {}
    target = entities.get(target_id) or {}
    actor_name = str(actor.get("player_name") or "Player")
    target_name = str(target.get("player_name") or "a teammate")
    day, iso, _ = _u_current_meta(session)
    interaction_id = f"int_{uuid.uuid4().hex[:12]}"
    base = {
        "id": interaction_id,
        "kind": kind,
        "team_id": str(team_id),
        "participants": [pid for pid in (actor_id, target_id) if pid],
        "actor_id": actor_id,
        "target_id": target_id,
        "calendar_day": day,
        "calendar_iso": iso,
        "expires_day": day + 3,
        "status": "pending",
        "score": round(score, 2),
        "requires_action": str(team_id) == str(getattr(session, "user_team_id", "") or ""),
        "private": False,
        "stakes": "medium",
        "dialogue": [],
        "choices": [],
        "default_choice_id": "observe",
    }
    if kind == "mentor_session":
        if target:
            target["_last_mentored_day"] = day
        base.update(
            {
                "title": f"{actor_name} takes {target_name} under his wing",
                "summary": (
                    f"{actor_name} sat down with {target_name} for extra film and practice work "
                    f"to sort out the mistakes creeping into his game."
                ),
                "facts_player_id": target_id,
                "private": True,
                "stakes": "low",
                "dialogue": [
                    {"speaker": actor_name, "text": "You don't need to solve the league in one shift. Read the first option and trust it."},
                    {"speaker": target_name, "text": "I’ve been forcing it. Show me what you’re seeing."},
                ],
                "choices": [
                    _u_choice("recognize_mentor", "Recognize the mentorship", "Give the veteran an explicit development role.", {"profile_changes": {"actor": {"state.belonging": 3, "state.morale": 2}, "target": {"state.confidence": 4}}, "relationship": {"trust": 6, "respect": 5, "tension": -3}, "attributes": [{"who": "target", "attribute": "offensive_awareness", "delta": 1, "permanent": False, "duration_games": 8, "reason": "Veteran mentorship"}], "public": False}),
                    _u_choice("let_players_lead", "Let the players own it", "The bond grows organically without management stepping in.", {"profile_changes": {"actor": {"state.belonging": 2}, "target": {"state.confidence": 3}}, "relationship": {"trust": 7, "respect": 4, "tension": -2}, "attributes": [{"who": "target", "attribute": "passing", "delta": 0.5, "permanent": False, "duration_games": 6, "reason": "Peer film work"}], "public": False}),
                ],
                "default_choice_id": "let_players_lead",
            }
        )
    elif kind == "glue_intervention":
        base.update(
            {
                "title": f"{actor_name} steadies the room",
                "summary": f"With tension building, {actor_name} pulls teammates together and keeps frustration from becoming a split.",
                "private": True,
                "stakes": "medium",
                "dialogue": [{"speaker": actor_name, "text": "We can be angry about the result without turning on each other. Say it now, then we move."}],
                "choices": [
                    _u_choice("empower", "Empower the leadership group", "Let the room solve the issue internally.", {"profile_changes": {"actor": {"state.belonging": 4, "state.coach_trust": 3}, "target": {"state.morale": 2}}, "relationship": {"trust": 5, "tension": -7}, "team_changes": {"unity": 4, "tension": -6}, "public": False}),
                    _u_choice("join_meeting", "Join the meeting", "Management reinforces the message but risks crowding the room.", {"profile_changes": {"actor": {"state.gm_trust": 3}, "target": {"state.gm_trust": 2}}, "relationship": {"trust": 3, "tension": -4}, "team_changes": {"accountability": 3, "tension": -3}, "public": False}),
                ],
                "default_choice_id": "empower",
            }
        )
    elif kind == "role_frustration":
        base.update(
            {
                "title": f"{actor_name} wants clarity on his role",
                "summary": f"{actor_name} asks for a direct conversation after feeling his role and status have slipped.",
                "private": True,
                "stakes": "high",
                "dialogue": [
                    {"speaker": actor_name, "text": "I can handle an honest answer. I can't handle not knowing what you expect from me."},
                    {"speaker": "GM", "text": "This is your chance to set expectations."},
                ],
                "choices": [
                    _u_choice("honest_role", "Give an honest role assessment", "Trust improves even if the answer is difficult.", {"profile_changes": {"actor": {"state.gm_trust": 5, "state.role_satisfaction": -1, "state.focus": 3}}, "public": False}),
                    _u_choice("promise_opportunity", "Promise a larger opportunity", "Morale rises now; failing to deliver will carry a larger cost.", {"profile_changes": {"actor": {"state.morale": 5, "state.gm_trust": 3}}, "promise": {"type": "role_opportunity", "player_id": actor_id, "due_games": 6, "description": "Give the player a meaningful lineup opportunity within six games."}, "public": False}),
                    _u_choice("challenge_player", "Challenge him to earn it", "A competitive player may respond, but trust can fall.", {"profile_changes": {"actor": {"state.gm_trust": -4, "state.focus": 4, "state.morale": -2}}, "attributes": [{"who": "actor", "attribute": "stamina", "delta": 0.5, "permanent": False, "duration_games": 4, "reason": "Role challenge"}], "public": False}),
                ],
                "default_choice_id": "honest_role",
            }
        )
    elif kind == "blame_game":
        base.update(
            {
                "title": f"{actor_name} and {target_name} trade blame",
                "summary": f"A video-session disagreement spills into the room as {actor_name} publicly blames {target_name} for a breakdown.",
                "stakes": "high",
                "dialogue": [
                    {"speaker": actor_name, "text": "I can't cover two assignments because somebody decides structure is optional."},
                    {"speaker": target_name, "text": "Say my name if you're going to make this about me."},
                ],
                "choices": [
                    _u_choice("private_mediation", "Mediate in private", "Address the behavior without creating public winners and losers.", {"profile_changes": {"actor": {"state.coach_trust": -1, "state.morale": -1}, "target": {"state.coach_trust": 2}}, "relationship": {"trust": -2, "respect": 2, "tension": -6}, "team_changes": {"tension": -4, "accountability": 2}, "public": False}),
                    _u_choice("hold_actor_accountable", f"Hold {actor_name} accountable", "Back team standards and risk alienating the instigator.", {"profile_changes": {"actor": {"state.morale": -5, "state.coach_trust": -3}, "target": {"state.morale": 3}}, "relationship": {"trust": -4, "respect": 1, "tension": 2}, "team_changes": {"accountability": 5, "tension": -1}, "public": True, "cause_type": "TEAMMATE_CONFLICT", "heat": 48}),
                    _u_choice("let_room_handle", "Let the room handle it", "Leadership may contain it, or the disagreement may deepen.", {"profile_changes": {"actor": {"state.gm_trust": -1}, "target": {"state.gm_trust": -1}}, "relationship": {"trust": -5, "tension": 7}, "team_changes": {"tension": 5}, "public": rng.random() < 0.35, "cause_type": "TEAMMATE_CONFLICT", "heat": 55}),
                ],
                "default_choice_id": "private_mediation",
            }
        )
    elif kind == "teammate_fight":
        base.update(
            {
                "title": f"Practice fight: {actor_name} and {target_name} separated by teammates",
                "summary": f"A high-intensity practice ends with punches exchanged between {actor_name} and {target_name}. The incident exposes a deeper split in the room.",
                "stakes": "critical",
                "dialogue": [
                    {"speaker": "Coach", "text": "Competing is one thing. Turning on your own teammate is another."},
                    {"speaker": actor_name, "text": "It had been building. I'm not pretending it hadn't."},
                ],
                "choices": [
                    _u_choice("discipline_both", "Discipline both players", "Set a clear standard, with a short-term morale cost.", {"profile_changes": {"actor": {"state.morale": -5, "state.coach_trust": -3}, "target": {"state.morale": -5, "state.coach_trust": -3}}, "relationship": {"trust": -8, "respect": -4, "tension": -5}, "team_changes": {"accountability": 6, "tension": -2}, "attributes": [{"who": "actor", "attribute": "discipline", "delta": -1, "permanent": False, "duration_games": 4, "reason": "Practice altercation"}, {"who": "target", "attribute": "discipline", "delta": -1, "permanent": False, "duration_games": 4, "reason": "Practice altercation"}], "public": True, "cause_type": "TEAMMATE_FIGHT", "heat": 78}),
                    _u_choice("leadership_repair", "Order a leadership-led repair", "Create a path back, but only if both players engage honestly.", {"profile_changes": {"actor": {"state.belonging": -2}, "target": {"state.belonging": -2}}, "relationship": {"trust": -4, "respect": 1, "tension": -10}, "team_changes": {"unity": -2, "tension": -6}, "public": True, "cause_type": "TEAMMATE_FIGHT", "heat": 66}),
                    _u_choice("separate_players", "Separate the players", "Stop immediate escalation without solving the underlying issue.", {"profile_changes": {"actor": {"state.morale": -2}, "target": {"state.morale": -2}}, "relationship": {"trust": -7, "tension": 4}, "team_changes": {"unity": -5, "tension": 5}, "public": True, "cause_type": "TEAMMATE_FIGHT", "heat": 82}),
                ],
                "default_choice_id": "discipline_both",
            }
        )
    elif kind in ("reporter_confrontation", "reporter_altercation"):
        from app.sim_engine.franchise.storyline_procedural import reporter_conflict_copy  # noqa: WPS433

        reporter = _u_pick_reporter_for_player_confrontation(
            session,
            actor_id,
            dict(actor.get("personality") or {}),
            rng,
            team_id=str(team_id),
        )
        physical = kind == "reporter_altercation"
        outlet = str(reporter.get("outlet") or "media")
        copy = reporter_conflict_copy(
            rng,
            actor_name,
            str(reporter["name"]),
            outlet,
            physical=physical,
            player_id=str(actor_id),
        )
        base.update(
            {
                "reporter_id": reporter["id"],
                "reporter_name": reporter["name"],
                "outlet_name": outlet,
                "reporter_frame": copy.get("frame") or "",
                "title": copy["title"],
                "summary": copy["summary"],
                "stakes": "critical" if physical else "high",
                "dialogue": [
                    {"speaker": reporter["name"], "text": "If the reporting is wrong, tell me exactly what is wrong."},
                    {"speaker": actor_name, "text": copy.get("player_line") or "You know what you're doing."},
                ],
                "choices": [
                    _u_choice("back_player_privately", "Back the player privately", "Support him while making public conduct expectations clear.", {"profile_changes": {"actor": {"state.gm_trust": 5, "state.media_stress": -4, "state.coach_trust": -1}}, "reporter_changes": {"friction": 6, "access": -8, "trust": -3}, "public": True, "cause_type": "PLAYER_REPORTER_ALTERCATION" if physical else "PLAYER_REPORTER_CONFRONTATION", "heat": 82 if physical else 62}),
                    _u_choice("public_accountability", "Hold the player accountable publicly", "Reduce institutional heat while risking player trust.", {"profile_changes": {"actor": {"state.gm_trust": -7, "state.morale": -4, "state.media_stress": 3}}, "reporter_changes": {"friction": -4, "access": 5, "trust": 4}, "team_changes": {"accountability": 4}, "attributes": [{"who": "actor", "attribute": "discipline", "delta": -1, "permanent": False, "duration_games": 5, "reason": "Media incident"}], "public": True, "cause_type": "PLAYER_REPORTER_ALTERCATION" if physical else "PLAYER_REPORTER_CONFRONTATION", "heat": 86 if physical else 68}),
                    _u_choice("joint_statement", "Arrange a joint statement", "Lower the temperature without declaring either side the winner.", {"profile_changes": {"actor": {"state.media_stress": -2, "state.gm_trust": 2}}, "reporter_changes": {"friction": -8, "access": 2, "trust": 1}, "team_changes": {"tension": -1}, "public": True, "cause_type": "PLAYER_REPORTER_CONFRONTATION", "heat": 48}),
                ],
                "default_choice_id": "joint_statement",
            }
        )
    elif kind == "personal_check_in":
        base.update(
            {
                "title": f"Private check-in with {actor_name}",
                "summary": f"Travel, home responsibilities, and hockey pressure are beginning to drain {actor_name}'s focus.",
                "private": True,
                "stakes": "medium",
                "dialogue": [{"speaker": actor_name, "text": "I'm not asking for special treatment. I just need a little room to get everything settled."}],
                "choices": [
                    _u_choice("support_day", "Offer a personal day", "Energy and trust improve at a small short-term readiness cost.", {"profile_changes": {"actor": {"state.personal_stress": -10, "state.energy": 7, "state.gm_trust": 5}}, "attributes": [{"who": "actor", "attribute": "stamina", "delta": -0.5, "permanent": False, "duration_games": 1, "reason": "Personal day"}], "public": False}),
                    _u_choice("support_resources", "Offer team support resources", "A balanced response that protects privacy.", {"profile_changes": {"actor": {"state.personal_stress": -6, "state.gm_trust": 4, "state.focus": 3}}, "public": False}),
                    _u_choice("hockey_first", "Tell him to compartmentalize", "No schedule cost, but the player may feel unseen.", {"profile_changes": {"actor": {"state.gm_trust": -6, "state.focus": 1, "state.personal_stress": 4}}, "public": False}),
                ],
                "default_choice_id": "support_resources",
            }
        )
    elif kind == "unheralded_leader":
        base.update(
            {
                "title": f"The value behind {actor_name}'s stat line",
                "summary": f"Coaches credit {actor_name} with stabilizing teammates, raising practice habits, and keeping the bench connected despite limited scoring production.",
                "private": False,
                "stakes": "low",
                "dialogue": [{"speaker": "Assistant Coach", "text": f"You won't find all of {actor_name}'s value in goals and assists. Take him out of this room and everybody feels it."}],
                "choices": [
                    _u_choice("recognize_publicly", "Recognize him publicly", "Raise belonging and status, with a small media boost.", {"profile_changes": {"actor": {"state.morale": 5, "state.belonging": 6, "state.gm_trust": 4}}, "team_changes": {"unity": 3}, "public": True, "cause_type": "HIGH_CHARACTER_IMPACT", "heat": 34}),
                    _u_choice("recognize_privately", "Recognize him privately", "Deepen trust without changing public expectations.", {"profile_changes": {"actor": {"state.morale": 4, "state.belonging": 4, "state.gm_trust": 6}}, "team_changes": {"unity": 2}, "public": False}),
                ],
                "default_choice_id": "recognize_privately",
            }
        )
    else:
        base.update(
            {
                "title": f"Locker-room conversation involving {actor_name}",
                "summary": f"A team interaction puts {actor_name}'s role and relationships in focus.",
                "choices": [_u_choice("observe", "Observe", "Let the interaction resolve naturally.", {"public": False})],
            }
        )
    return _u_attach_interaction_trigger(session, base, score)


def resolve_universe_interaction(session: Any, interaction_id: str, choice_id: str) -> Dict[str, Any]:
    """Resolve one EA-style conversation choice and return exact consequences."""
    migrate_session_storyline_state(session)
    all_rows = list(getattr(session, "universe_interactions", None) or [])
    interaction = next((row for row in all_rows if str(row.get("id") or "") == str(interaction_id)), None)
    if interaction is None:
        queue = list(getattr(session, "universe_interaction_queue", None) or [])
        interaction = next((row for row in queue if str(row.get("id") or "") == str(interaction_id)), None)
        if interaction is not None:
            all_rows.append(dict(interaction))
            session.universe_interactions = _u_trim_interactions(session, all_rows)
            interaction = next(
                (row for row in all_rows if str(row.get("id") or "") == str(interaction_id)),
                None,
            )
    if interaction is None:
        raise ValueError(f"Universe interaction not found: {interaction_id}")
    if str(interaction.get("status") or "") != "pending":
        raise ValueError(f"Universe interaction is already {interaction.get('status')}: {interaction_id}")
    choice = next((row for row in (interaction.get("choices") or []) if str(row.get("id") or "") == str(choice_id)), None)
    if choice is None:
        raise ValueError(f"Choice not found: {choice_id}")
    result = _u_apply_outcome(session, interaction, choice)
    session.universe_interactions = _u_trim_interactions(session, all_rows)
    session.universe_interaction_queue = [row for row in (getattr(session, "universe_interaction_queue", None) or []) if str(row.get("id") or "") != str(interaction_id)]
    return result


def _u_infer_role_satisfaction(session: Any, team_id: str, entity: Dict[str, Any]) -> float:
    roster_entities = [
        (getattr(session, "universe_players", None) or {}).get(str(getattr(player, "id", "") or "")) or {}
        for player in _u_team_players(session, team_id)
    ]
    ranked = sorted(roster_entities, key=lambda row: -float(row.get("overall", 0)))
    player_id = str(entity.get("player_id") or "")
    rank = next((i + 1 for i, row in enumerate(ranked) if str(row.get("player_id") or "") == player_id), len(ranked))
    expected = 78 if rank <= 3 else 68 if rank <= 8 else 58 if rank <= 14 else 50
    ambition = float((entity.get("personality") or {}).get("ambition", 50))
    ego = float((entity.get("personality") or {}).get("ego", 50))
    fallback = _u_clip(expected - max(0, ambition - 65) * 0.16 - max(0, ego - 70) * 0.18)
    if str(team_id) == str(getattr(session, "user_team_id", "") or "") and player_id:
        return _u_deployment_role_sat(session, player_id, team_id, fallback)
    return fallback






def record_universe_promise_progress(session: Any, player_id: str, promise_type: str, amount: int = 1) -> int:
    """Call from lineup/contract code when the GM delivers on a promise."""
    migrate_session_storyline_state(session)
    changed = 0
    for promise in getattr(session, "universe_promises", None) or []:
        if str(promise.get("status") or "") == "active" and str(promise.get("player_id") or "") == str(player_id) and str(promise.get("type") or "") == str(promise_type):
            promise["progress"] = int(promise.get("progress", 0) or 0) + int(amount)
            changed += 1
    return changed


def _u_notice_ignored_meeting(session: Any, interaction: Dict[str, Any], day: int) -> None:
    """Silence is an answer. Do not invent the reply he never heard."""
    interaction["status"] = "expired"
    pid = str(interaction.get("actor_id") or interaction.get("player_id") or "")
    entity = (getattr(session, "universe_players", None) or {}).get(pid) or {}
    name = str(interaction.get("player_name") or entity.get("player_name") or "A player")
    if entity:
        _u_apply_profile_delta(entity, "state.gm_trust", -3)
        _u_apply_profile_delta(entity, "state.morale", -2)
        _u_push_morale_to_player(session, pid, float((entity.get("state") or {}).get("morale") or 55))
        _sync_gm_trust_scales(session, pid)
    _u_notify_user_event(
        session,
        {
            "id": f"ignored_{interaction.get('id')}",
            "kind": "meeting_ignored",
            "player_id": pid,
            "player_name": name,
            "headline": f"{name} noticed you never answered",
            "summary": (
                f"{name} asked for a meeting and never heard back. "
                f"Trust in management -3, morale -2."
            ),
            "calendar_day": day,
        },
        presentation_level=2,
    )


def _u_expire_interactions(session: Any) -> int:
    day = _u_current_meta(session)[0]
    expired = 0
    for interaction in list(getattr(session, "universe_interactions", None) or []):
        if str(interaction.get("status") or "") != "pending" or int(interaction.get("expires_day", day + 1) or day + 1) >= day:
            continue
        if interaction.get("requires_action"):
            _u_notice_ignored_meeting(session, interaction, day)
            expired += 1
            continue
        choices = list(interaction.get("choices") or [])
        default_id = str(interaction.get("default_choice_id") or "")
        choice = next((row for row in choices if str(row.get("id") or "") == default_id), choices[0] if choices else None)
        if choice:
            _u_apply_outcome(session, interaction, choice)
        else:
            interaction["status"] = "expired"
        expired += 1
    # Queue rows can outlive their twin in universe_interactions (that list is trimmed),
    # so expire overdue queue rows directly — otherwise stale requests sit on the desk forever.
    live_ids = {str(r.get("id") or "") for r in (getattr(session, "universe_interactions", None) or [])}
    for row in list(getattr(session, "universe_interaction_queue", None) or []):
        if str(row.get("status") or "") != "pending" or str(row.get("id") or "") in live_ids:
            continue
        if int(row.get("expires_day", day + 1) or day + 1) >= day:
            continue
        if row.get("requires_action"):
            _u_notice_ignored_meeting(session, row, day)
            expired += 1
            continue
        choices = list(row.get("choices") or [])
        default_id = str(row.get("default_choice_id") or "")
        choice = next((c for c in choices if str(c.get("id") or "") == default_id), choices[0] if choices else None)
        try:
            if choice:
                _u_apply_outcome(session, row, choice)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        row["status"] = "expired"
        expired += 1
    session.universe_interaction_queue = [row for row in (getattr(session, "universe_interaction_queue", None) or []) if str(row.get("status") or "") == "pending"]
    return expired


def _u_generate_ambient_social(session: Any, rng: random.Random) -> int:
    entities = getattr(session, "universe_players", None) or {}
    by_team: Dict[str, List[Dict[str, Any]]] = {}
    for row in entities.values():
        if not bool(row.get("active_roster", True)):
            continue
        by_team.setdefault(str(row.get("team_id") or ""), []).append(row)
    team_ids = [tid for tid, rows in by_team.items() if rows]
    if not team_ids:
        return 0
    rng.shuffle(team_ids)
    created = 0
    day = _u_current_meta(session)[0]
    for tid in team_ids[:16]:
        if rng.random() > 0.48:
            continue
        entity = rng.choice(by_team[tid])
        social = entity.get("social") or {}
        if str(social.get("style") or "quiet") == "quiet" and rng.random() > 0.35:
            continue
        if day - int(social.get("last_post_day", -99) or -99) < 3:
            continue
        kind = "community" if float((entity.get("life") or {}).get("community_connection", 0)) >= 60 else rng.choice(["support", "win", "loss"])
        _u_add_social_post(
            session,
            {
                "author_type": "player",
                "author_id": entity.get("player_id"),
                "author_name": entity.get("player_name"),
                "handle": social.get("handle"),
                "verified": True,
                "text": _u_player_post_text(entity, kind),
                "sentiment": kind,
                "likes": rng.randint(300, 9000),
                "reposts": rng.randint(20, 900),
                "replies": rng.randint(15, 500),
            },
        )
        social["last_post_day"] = day
        entity["social"] = social
        created += 1
        if created >= 5:
            break
    return created


def _u_active_modifiers(session: Any, player_id: str) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    for row in (getattr(session, "universe_attribute_modifiers", None) or {}).get(str(player_id), []) or []:
        if int(row.get("games_remaining", 0) or 0) <= 0:
            continue
        attribute = str(row.get("attribute") or "")
        totals[attribute] = round(totals.get(attribute, 0.0) + float(row.get("delta") or 0.0), 2)
    return totals




def apply_universe_game_context(sim_inputs: Dict[str, Any], context: Dict[str, Any], *, side: str = "team") -> Dict[str, Any]:
    """Merge a universe context into a generic dict used by a game simulator."""
    result = dict(sim_inputs or {})
    prefix = f"{side}_" if side else ""
    probability_key = f"{prefix}win_probability"
    if probability_key in result:
        result[probability_key] = max(0.01, min(0.99, float(result[probability_key]) + float(context.get("win_probability_delta", 0))))
    elif "win_probability" in result:
        result["win_probability"] = max(0.01, min(0.99, float(result["win_probability"]) + float(context.get("win_probability_delta", 0))))
    result[f"{prefix}universe_team_modifiers"] = dict(context.get("team_modifiers") or {})
    existing_players = dict(result.get(f"{prefix}player_modifiers") or {})
    for player_id, changes in (context.get("player_modifiers") or {}).items():
        row = dict(existing_players.get(player_id) or {})
        for field, delta in changes.items():
            row[field] = round(float(row.get(field, 0) or 0) + float(delta), 3)
        existing_players[player_id] = row
    result[f"{prefix}player_modifiers"] = existing_players
    result[f"{prefix}universe_context_id"] = context.get("id")
    return result


def build_universe_matchup_context(session: Any, home_team_id: str, away_team_id: str, game_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build both sides together so probability changes remain complementary."""
    meta = dict(game_meta or {})
    base_game_id = str(meta.get("game_id") or f"matchup_{home_team_id}_{away_team_id}_{_u_current_meta(session)[0]}")
    # One game asks twice (stat modifiers, then win-probability scales) with nothing in
    # between that touches the universe. Reuse the first build for the second ask.
    memo_key = (
        str(home_team_id),
        str(away_team_id),
        _u_current_meta(session)[0],
        len(getattr(session, "universe_event_log", None) or []),
        len(getattr(session, "universe_interactions", None) or []),
    )
    memo = getattr(session, "_u_matchup_memo", None)
    if isinstance(memo, tuple) and len(memo) == 3 and memo[0] == memo_key:
        home = {**memo[1], "id": f"{base_game_id}:home"}
        away = {**memo[2], "id": f"{base_game_id}:away"}
        try:
            contexts = dict(getattr(session, "universe_game_contexts", None) or {})
            contexts[home["id"]] = home
            contexts[away["id"]] = away
            session.universe_game_contexts = dict(list(contexts.items())[-60:])
        except Exception:
            pass
    else:
        # Only these two clubs' rooms feed this game. The daily pass still runs one full
        # league sync a day; a full sync per game (~900 players) was the slowest step of a sim.
        home = build_universe_game_context(
            session,
            home_team_id,
            away_team_id,
            {**meta, "game_id": f"{base_game_id}:home"},
            _sync_only_team_ids={str(home_team_id), str(away_team_id)},
        )
        away = build_universe_game_context(
            session,
            away_team_id,
            home_team_id,
            {**meta, "game_id": f"{base_game_id}:away"},
            _sync_only_team_ids={str(home_team_id)},
        )
        try:
            session._u_matchup_memo = (memo_key, home, away)
        except Exception:
            pass
    net_home_delta = float(home.get("win_probability_delta", 0)) - float(away.get("win_probability_delta", 0))
    return {
        "id": base_game_id,
        "home_team_id": str(home_team_id),
        "away_team_id": str(away_team_id),
        "home": home,
        "away": away,
        "home_win_probability_delta": round(max(-0.18, min(0.18, net_home_delta)), 4),
        "explanation": f"The two locker rooms create a net home-team probability adjustment of {net_home_delta * 100:+.1f} percentage points.",
    }


def apply_universe_matchup_context(sim_inputs: Dict[str, Any], matchup: Dict[str, Any]) -> Dict[str, Any]:
    """Apply a full matchup context to common home/away simulation inputs."""
    result = dict(sim_inputs or {})
    delta = float(matchup.get("home_win_probability_delta", 0) or 0)
    if "home_win_probability" in result:
        home_probability = max(0.01, min(0.99, float(result["home_win_probability"]) + delta))
        result["home_win_probability"] = home_probability
        if "away_win_probability" in result:
            result["away_win_probability"] = round(1.0 - home_probability, 6)
    result["home_universe_team_modifiers"] = dict((matchup.get("home") or {}).get("team_modifiers") or {})
    result["away_universe_team_modifiers"] = dict((matchup.get("away") or {}).get("team_modifiers") or {})
    result["home_player_modifiers"] = dict((matchup.get("home") or {}).get("player_modifiers") or {})
    result["away_player_modifiers"] = dict((matchup.get("away") or {}).get("player_modifiers") or {})
    result["universe_matchup_context_id"] = matchup.get("id")
    return result


def _promise_navigate(promise_type: str, player_id: str) -> Dict[str, Any]:
    """Where the GM has to go to keep this promise."""
    pid = str(player_id or "")
    table = {
        "role_opportunity": ("edit_lines", "even_strength", "Open Edit Lines and move him up"),
        "power_play_opportunity": ("power_play", "power_play", "Open the power play and put him on a unit"),
        "penalty_kill_opportunity": ("penalty_kill", "penalty_kill", "Open the penalty kill and give him reps"),
        "goalie_start_opportunity": ("edit_lines", "goalies", "Open Edit Lines and make him the starter"),
        "call_up_opportunity": ("ahl_center", "call_up", "Open the AHL list and call him up"),
        "mentor_assignment": ("edit_lines", "even_strength", "Open Edit Lines and put a younger teammate on his line"),
        "winning_commitment": ("trade", "trade", "Open the trade floor and add a real difference-maker"),
    }
    screen, unit, label = table.get(
        str(promise_type),
        ("cap_ledger", "contract", "Open the cap desk"),
    )
    return {"screen": screen, "unit": unit, "player_id": pid, "label": label}


# A "make us more competitive" promise is delivered by a real lift in the lineup's top
# end, not by any single 80+ arrival (a lateral 80-for-82 swap used to count).
WINNING_PROMISE_CORE_OVR_GAIN = 0.6


def _team_core_ovr(team: Any) -> Optional[float]:
    """Mean OVR of the dressed core: best 12 F, 6 D and 1 G on the NHL roster."""
    if team is None:
        return None
    fwd: List[float] = []
    dmen: List[float] = []
    gk: List[float] = []
    for p in list(getattr(team, "roster", None) or []):
        if getattr(p, "retired", False):
            continue
        bucket = _pos_bucket(_u_position(p))
        ovr = float(_player_ovr99(p) or 0)
        (gk if bucket == "G" else dmen if bucket == "D" else fwd).append(ovr)
    core = sorted(fwd, reverse=True)[:12] + sorted(dmen, reverse=True)[:6] + sorted(gk, reverse=True)[:1]
    return round(sum(core) / len(core), 2) if core else None


def _u_promise_snapshot(session: Any, player_id: str) -> Dict[str, Any]:
    """Where the player stands right now: lineup slot, special teams, games, roster level."""
    snap: Dict[str, Any] = {
        "on_nhl": False,
        "line_rank": None,
        "pp_unit": 0,
        "pk_unit": 0,
        "scratched": False,
        "injured": False,
        "gp": 0,
        "starts": None,
        "toi_min": None,
        "is_starter_slot": False,
    }
    utid = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(utid)
    player = _player_from_roster(session, str(player_id))
    if team is None or player is None:
        return snap
    snap["on_nhl"] = any(p is player for p in list(getattr(team, "roster", None) or []))
    snap["injured"] = bool(getattr(player, "injured", False) or getattr(player, "injury", None) or int(getattr(player, "_world_injury_games_remaining", 0) or 0) > 0)
    st = (getattr(session, "player_season_stats", None) or {}).get(str(player_id)) or {}
    try:
        snap["gp"] = int(st.get("gp") or 0)
    except Exception:
        snap["gp"] = 0
    for key in ("starts", "gs", "goalie_starts"):
        if st.get(key) not in (None, ""):
            try:
                snap["starts"] = int(st.get(key) or 0)
            except (TypeError, ValueError):
                pass
            break
    try:
        toi_sec = float(st.get("toi_sec") or 0)
        gp = int(snap["gp"] or 0)
        if gp > 0 and toi_sec > 0:
            snap["toi_min"] = round(toi_sec / gp / 60.0, 2)
    except (TypeError, ValueError):
        pass
    if snap["on_nhl"]:
        try:
            from app.sim_engine.franchise.trade_stability_engine import resolve_player_deployment

            d = resolve_player_deployment(session, player, team)
            rank = int(getattr(d, "ev_line_rank", 0) or 0)
            snap["line_rank"] = rank if rank > 0 else None
            snap["pp_unit"] = int(getattr(d, "pp_unit", 0) or 0)
            snap["pk_unit"] = int(getattr(d, "pk_unit", 0) or 0)
            snap["scratched"] = bool(getattr(d, "scratched", False))
            if getattr(d, "avg_toi_min", None) not in (None, 0):
                snap["toi_min"] = round(float(d.avg_toi_min), 2)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    org_ids = []
    for bucket in ("roster", "ahl_roster", "prospect_pool", "echl_roster"):
        for p in list(getattr(team, bucket, None) or []):
            oid = str(getattr(p, "id", "") or "")
            if oid:
                org_ids.append(oid)
    snap["org_ids"] = sorted(set(org_ids))
    snap["roster_ids"] = sorted(str(getattr(p, "id", "") or "") for p in list(getattr(team, "roster", None) or []))
    snap["core_ovr"] = _team_core_ovr(team)
    lines = getattr(session, "lines", None)
    if isinstance(lines, dict):
        block = lines.get("even_strength") if isinstance(lines.get("even_strength"), dict) else lines
        inner = block.get("lines") if isinstance(block, dict) and isinstance(block.get("lines"), dict) else block
        if isinstance(inner, dict):
            for unit in inner.get("goalies") or []:
                if isinstance(unit, dict):
                    slots = unit.get("slots") or {}
                    if str(slots.get("Starter") or "") == str(player_id):
                        snap["is_starter_slot"] = True
    return snap


def _u_promise_how_to(promise_type: str) -> str:
    return {
        "role_opportunity": "Move him up a line in Edit Lines and keep him there.",
        "power_play_opportunity": "Play 30 seconds of PP in a game (60 on a promised PP1).",
        "penalty_kill_opportunity": "Play 30 seconds of PK in a game (60 on a promised PK1).",
        "goalie_start_opportunity": "Make him the starter. Relief appearances do not count.",
        "call_up_opportunity": "Call him up to the NHL roster.",
        "mentor_assignment": "Dress him with the younger teammate assigned to his line.",
        "winning_commitment": "Add an 80+ player who was not already in the organization.",
    }.get(str(promise_type), "Deliver what you promised before the deadline.")


def create_universe_promise(session: Any, promise_spec: Dict[str, Any], default_player_id: str = "", source_id: Any = None) -> Optional[Dict[str, Any]]:
    """Single place promises are created (meetings, interactions, storyline decisions)."""
    pid = str(promise_spec.get("player_id") or default_player_id or "")
    if not pid:
        return None
    day = _u_current_meta(session)[0]
    promises = list(getattr(session, "universe_promises", None) or [])
    due_games = int(promise_spec.get("due_games") or 5)
    ptype = str(promise_spec.get("type") or "")
    for existing in promises:
        if str(existing.get("status") or "") == "active" and str(existing.get("player_id") or "") == pid and str(existing.get("type") or "") == ptype:
            existing["games_remaining"] = max(int(existing.get("games_remaining") or 0), due_games)
            existing["description"] = promise_spec.get("description") or existing.get("description")
            existing["how_to"] = _u_promise_how_to(ptype)
            existing["navigate"] = _promise_navigate(ptype, pid)
            if ptype in _st_roles.PROMISES:
                existing["required_progress"] = 1
                existing["target_unit"] = min(int(existing.get("target_unit") or 2), int(promise_spec.get("target_unit") or 2))
            else:
                existing["required_progress"] = max(int(existing.get("required_progress") or 1), due_games)
            _refresh_open_promise_types(session)
            return existing
    promise = {
        "id": f"promise_{uuid.uuid4().hex[:10]}",
        "interaction_id": source_id,
        "type": ptype,
        "player_id": pid,
        "player_name": str(((getattr(session, "universe_players", None) or {}).get(pid) or {}).get("player_name") or ""),
        "description": promise_spec.get("description"),
        "created_day": day,
        "games_remaining": due_games,
        "status": "active",
        "progress": 0,
        "success_potential_delta": float(promise_spec.get("success_potential_delta", 0) or 0),
        "success_readiness": float(promise_spec.get("success_readiness", 0) or 0),
        "failure_readiness": float(promise_spec.get("failure_readiness", 0) or 0),
        "success_attribute": promise_spec.get("success_attribute"),
        "success_attribute_delta": float(promise_spec.get("success_attribute_delta", 0) or 0),
        "required_progress": 1 if ptype in _st_roles.PROMISES else max(1, due_games),
        "target_unit": promise_spec.get("target_unit"),
        "how_to": _u_promise_how_to(ptype),
        "navigate": _promise_navigate(ptype, pid),
        "games_paused": 0,
    }
    if ptype == "mentor_assignment":
        mentee = _pick_mentee_id(session, pid)
        if mentee:
            promise["mentee_id"] = mentee
    try:
        promise["baseline"] = _u_promise_snapshot(session, pid)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    promises.append(promise)
    active = [row for row in promises if str(row.get("status") or "") == "active"]
    done = [row for row in promises if str(row.get("status") or "") != "active"]
    session.universe_promises = active + done[-max(0, 80 - len(active)):]
    _refresh_open_promise_types(session)
    return promise


def _pick_mentee_id(session: Any, mentor_id: str) -> str:
    utid = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(utid)
    best_id = ""
    best_age = 99
    for player in list(getattr(team, "roster", None) or []):
        pid = str(getattr(player, "id", "") or "")
        if not pid or pid == str(mentor_id):
            continue
        if str(_u_position(player)).upper() == "G":
            continue
        age = _player_age(player)
        if age < best_age:
            best_age = age
            best_id = pid
    return best_id if best_age <= 24 else ""


def _u_promise_required(promise_type: str, due_games: int) -> int:
    due = max(1, int(due_games or 1))
    if promise_type in ("call_up_opportunity", "winning_commitment"):
        return 1
    return due


def _unit_improved(now_unit: Any, base_unit: Any) -> bool:
    """Special-teams ranks use 1 as the top unit. 0 means he is not on a unit."""
    try:
        now_u = int(now_unit or 0)
        base_u = int(base_unit or 0)
    except (TypeError, ValueError):
        return False
    if now_u <= 0:
        return False
    if base_u <= 0:
        return True
    return now_u < base_u


def _rank_better(now_rank: Any, base_rank: Any) -> bool:
    try:
        n = int(now_rank)
        b = int(base_rank)
    except (TypeError, ValueError):
        return False
    return n > 0 and b > 0 and n < b


def _shares_line(session: Any, a_id: str, b_id: str) -> bool:
    lines = getattr(session, "lines", None)
    if not isinstance(lines, dict):
        return False
    block = lines.get("even_strength") if isinstance(lines.get("even_strength"), dict) else lines
    inner = block.get("lines") if isinstance(block, dict) and isinstance(block.get("lines"), dict) else block
    if not isinstance(inner, dict):
        return False
    for group in ("forwards", "defense"):
        for unit in inner.get(group) or []:
            if not isinstance(unit, dict):
                continue
            slots = [str(v) for v in (unit.get("slots") or {}).values() if v]
            if str(a_id) in slots and str(b_id) in slots:
                return True
    return False


def _u_promise_progress_tick(session: Any, promise: Dict[str, Any]) -> bool:
    """Credit a promise when the lineup actually changed. Returns True when this tick only stored a baseline."""
    pid = str(promise.get("player_id") or "")
    base = dict(promise.get("baseline") or {})
    if not base:
        promise["baseline"] = _u_promise_snapshot(session, pid)
        promise["_baseline_only"] = True
        return True
    now = _u_promise_snapshot(session, pid)
    promise["_could_not_play"] = bool(now.get("scratched") or now.get("injured"))
    ptype = str(promise.get("type") or "")
    delivered = False
    if ptype == "role_opportunity":
        dressed = now.get("on_nhl") and not now.get("scratched") and not now.get("injured")
        promoted = _rank_better(now.get("line_rank"), base.get("line_rank"))
        try:
            toi_up = (
                now.get("toi_min") is not None
                and base.get("toi_min") is not None
                and float(now["toi_min"]) >= float(base["toi_min"]) + 1.5
            )
        except (TypeError, ValueError):
            toi_up = False
        pp_up = _unit_improved(now.get("pp_unit"), base.get("pp_unit"))
        delivered = bool(dressed and (promoted or toi_up or pp_up))
    elif ptype in _st_roles.PROMISES:
        return False  # Credited only by completed boxes.
    elif ptype == "goalie_start_opportunity":
        if now.get("starts") is not None:
            last = promise.get("_last_starts", base.get("starts"))
            try:
                delivered = int(now.get("starts") or 0) > int(last if last is not None else -1)
            except (TypeError, ValueError):
                delivered = False
            promise["_last_starts"] = int(now.get("starts") or 0)
        else:
            delivered = bool(now.get("is_starter_slot") and now.get("on_nhl") and not now.get("scratched") and not now.get("injured"))
    elif ptype == "call_up_opportunity":
        delivered = bool(now.get("on_nhl"))
    elif ptype == "mentor_assignment":
        mentee = str(promise.get("mentee_id") or "")
        dressed = now.get("on_nhl") and not now.get("scratched")
        delivered = bool(dressed and mentee and _shares_line(session, pid, mentee))
    elif ptype == "winning_commitment" and base.get("core_ovr") is not None and now.get("core_ovr") is not None:
        delivered = float(now["core_ovr"]) >= float(base["core_ovr"]) + WINNING_PROMISE_CORE_OVR_GAIN
    elif ptype == "winning_commitment":
        # Promises made before core_ovr was snapshotted keep the old rule.
        added = set(now.get("roster_ids") or []) - set(base.get("org_ids") or base.get("roster_ids") or [])
        for aid in added:
            pl = _player_from_roster(session, aid)
            if pl is not None and _player_ovr99(pl) >= 80:
                delivered = True
                break
    else:
        delivered = False
    if delivered:
        promise["progress"] = int(promise.get("progress", 0) or 0) + 1
    return False


def credit_line_promises(session: Any) -> None:
    """Saving the sheet can keep a promise before the next game, and the desk's role number updates now."""
    team_id = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(team_id)
    # Progress is credited per game played (_u_advance_game_based_state). A sheet save only
    # flags that the change is in place, so the desk can show it before puck drop (M3).
    for promise in list(getattr(session, "universe_promises", None) or []):
        if str(promise.get("status") or "") != "active" or not promise.get("baseline"):
            continue
        try:
            preview = dict(promise)
            preview["progress"] = 0
            _u_promise_progress_tick(session, preview)
            promise["delivered_on_sheet"] = int(preview.get("progress") or 0) > 0
        except Exception:
            continue
    for player in list(getattr(team, "roster", None) or []):
        pid = str(getattr(player, "id", "") or "")
        entity = (getattr(session, "universe_players", None) or {}).get(pid)
        if not isinstance(entity, dict):
            continue
        try:
            _u_sync_role_from_deployment(session, pid, team_id, entity)
        except Exception:
            continue


def _latest_promise_nav(session: Any, player_id: str) -> Optional[Dict[str, Any]]:
    for promise in reversed(list(getattr(session, "universe_promises", None) or [])):
        if str(promise.get("player_id") or "") != str(player_id):
            continue
        if str(promise.get("status") or "") != "active":
            continue
        nav = promise.get("navigate")
        if isinstance(nav, dict) and nav.get("screen"):
            return dict(nav)
    return None


def _u_advance_game_based_state(session: Any, team_id: str) -> None:
    modifiers = dict(getattr(session, "universe_attribute_modifiers", None) or {})
    for player in _u_team_players(session, team_id):
        player_id = str(getattr(player, "id", "") or "")
        rows = list(modifiers.get(player_id) or [])
        for row in rows:
            row["games_remaining"] = max(0, int(row.get("games_remaining", 0) or 0) - 1)
        modifiers[player_id] = [row for row in rows if int(row.get("games_remaining", 0) or 0) > 0]
    session.universe_attribute_modifiers = modifiers
    if str(team_id) != str(getattr(session, "user_team_id", "") or ""):
        return
    if getattr(session, "_universe_user_games_counted", None) is not None:
        session._universe_user_games_counted = int(session._universe_user_games_counted) + 1
    team = (getattr(session, "team_by_id", None) or {}).get(str(team_id))
    roster_ids = {str(getattr(p, "id", "") or "") for p in list(getattr(team, "roster", None) or [])}
    roster_ids |= {str(getattr(p, "id", "") or "") for p in list(getattr(team, "ahl_roster", None) or [])}
    for promise in getattr(session, "universe_promises", None) or []:
        if str(promise.get("status") or "") != "active":
            continue
        pid = str(promise.get("player_id") or "")
        entity = (getattr(session, "universe_players", None) or {}).get(pid) or {}
        on_club = pid in roster_ids or str(entity.get("team_id") or "") == str(team_id)
        if not on_club or promise.get("type") in _st_roles.PROMISES:
            continue
        baseline_only = False
        try:
            baseline_only = bool(_u_promise_progress_tick(session, promise))
        except Exception:
            baseline_only = False
        ptype = str(promise.get("type") or "")
        pause = ptype in ("role_opportunity", "power_play_opportunity", "penalty_kill_opportunity", "goalie_start_opportunity", "mentor_assignment")
        if baseline_only or (pause and promise.get("_could_not_play")):
            promise["games_paused"] = int(promise.get("games_paused") or 0) + 1
            due = max(1, int(promise.get("due_games") or promise.get("games_remaining") or 1))
            if int(promise.get("games_paused") or 0) >= due and int(promise.get("progress") or 0) <= 0:
                promise["status"] = "waived"
                promise["games_remaining"] = 0
            continue
        promise["games_remaining"] = max(0, int(promise.get("games_remaining", 0) or 0) - 1)


def apply_universe_postgame(session: Any, team_id: str, game_result: Dict[str, Any], rng: Optional[random.Random] = None) -> Dict[str, Any]:
    """Record how character affected a completed game and create follow-up beats."""
    migrate_session_storyline_state(session)
    _u_sync_player_entities(session, refresh_team_ids={str(team_id)})
    day, iso, season = _u_current_meta(session)
    local_rng = rng or random.Random(_u_seed("postgame", season, day, team_id, game_result.get("game_id", "")))
    won = bool(game_result.get("won"))
    if "result" in game_result:
        won = str(game_result.get("result") or "").upper() in ("W", "WIN")
    entities = getattr(session, "universe_players", None) or {}
    room = _u_rebuild_locker_room(session, str(team_id))
    player_stats = dict(game_result.get("player_stats") or {})
    if not player_stats:
        try:
            from app.sim_engine.franchise.storyline_stat_bridge import player_stat_map_from_box  # noqa: WPS433

            player_stats = player_stat_map_from_box(game_result)
        except Exception:
            player_stats = {}
    notable: List[Dict[str, Any]] = []
    # How the team is doing sets the room's mood. A winning club's resting morale sits
    # higher, so one quiet night on the scoresheet cannot make a contender's room sour.
    try:
        _tw, _tl, _to, _ = _team_record(session, str(team_id))
        _tgp = int(_tw) + int(_tl) + int(_to)
        team_form = ((int(_tw) + 0.5 * int(_to)) / _tgp - 0.5) if _tgp >= 5 else 0.0
    except Exception:
        team_form = 0.0
    for player in _u_team_players(session, str(team_id)):
        player_id = str(getattr(player, "id", "") or "")
        entity = entities.get(player_id) or {}
        personality = entity.get("personality") or {}
        state = entity.get("state") or {}
        stats = player_stats.get(player_id) or {}
        goals = int(stats.get("goals", stats.get("g", 0)) or 0)
        assists = int(stats.get("assists", stats.get("a", 0)) or 0)
        pts = int(stats.get("points", goals + assists) or 0)
        sog = int(stats.get("sog", stats.get("shots", 0)) or 0)
        pim = int(stats.get("penalty_minutes", stats.get("pim", 0)) or 0)
        toi = int(stats.get("toi_sec", 0) or 0)
        is_goalie = bool(stats.get("is_goalie")) or str(stats.get("position") or "").upper() == "G"
        morale_delta = 1.5 if won else -1.4
        confidence_delta = 1.1 if won else -1.0
        if is_goalie:
            ga = int(stats.get("ga", stats.get("goals_against", 0)) or 0)
            saves = int(stats.get("saves", 0) or 0)
            sa = saves + ga
            sv = (saves / sa) if sa > 0 else 0.0
            if bool(stats.get("shutout")) or (ga == 0 and sa >= 18):
                morale_delta += 5.5
                confidence_delta += 4.0
            elif sv >= 0.930 and sa >= 20:
                morale_delta += 3.2
                confidence_delta += 2.4
            elif sv <= 0.860 and sa >= 18:
                morale_delta -= 4.0
                confidence_delta -= 3.2
            elif ga >= 5:
                morale_delta -= 2.6
        else:
            if pts >= 3:
                morale_delta += 4.8
                confidence_delta += 3.4
            elif pts == 2:
                morale_delta += 2.6
                confidence_delta += 1.8
            elif pts == 1:
                morale_delta += 1.2
                confidence_delta += 0.8
            elif toi >= 900 and pts == 0 and not won:
                # Going pointless in a win is not a grievance; it stings after a loss.
                morale_delta -= 1.0
            if goals >= 2:
                morale_delta += 1.4
            if sog >= 6 and pts == 0:
                morale_delta -= 0.8
                confidence_delta -= 0.6
        # Franchise Command "Mood Swings": how hard one night moves a player's mood.
        try:
            from app.sim_engine.world.morale import morale_swing  # noqa: WPS433

            morale_delta *= morale_swing()
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if pim >= 4:
            state["media_stress"] = _u_clip(float(state.get("media_stress", 25)) + 1.5)
        # Morale has a resting level set by his situation (role, trust in management,
        # temperament). Without the pull back toward it every slump ratcheted morale down
        # for good and the whole roster drifted into "frustrated".
        hold = entity.get("meeting_hold") if _meeting_hold_active(entity, day) else None
        if isinstance(hold, dict):
            cur_m = float(state.get("morale", 55))
            anchor_m = float(hold.get("morale") or cur_m)
            state["morale"] = _u_clip(cur_m + morale_delta * 0.7 + (anchor_m - cur_m) * 0.04)
            cur_c = float(state.get("confidence", 55))
            anchor_c = float(hold.get("confidence") or cur_c)
            state["confidence"] = _u_clip(cur_c + confidence_delta * 0.7 + (anchor_c - cur_c) * 0.04)
        else:
            baseline = (
                78.0
                + team_form * 14.0
                + (float(state.get("role_satisfaction", 58)) - 55.0) * 0.25
                + (float(state.get("gm_trust", 60)) - 58.0) * 0.15
                + (float(personality.get("resilience", 55)) - 55.0) * 0.12
            )
            baseline = max(55.0, min(92.0, baseline))
            cur_m = float(state.get("morale", 80))
            if morale_delta > 0 and cur_m > baseline:
                # Above his resting level, good nights add less.
                morale_delta *= max(0.0, 1.0 - (cur_m - baseline) / 12.0)
            pull = 0.12 if cur_m > baseline else 0.08
            state["morale"] = _u_clip(cur_m + morale_delta + (baseline - cur_m) * pull)
            cur_c = float(state.get("confidence", 55))
            state["confidence"] = _u_clip(cur_c + confidence_delta + (55.0 - cur_c) * 0.06)
        entity["state"] = state
        _u_push_morale_to_player(session, player_id, float(state["morale"]))
        _u_push_confidence_to_player(session, player_id, float(state["confidence"]))
        low_character_risk = max(0.0, 48 - float(personality.get("character", 55))) * 0.006 + max(0.0, 48 - float(state.get("role_satisfaction", 55))) * 0.004 + max(0.0, float((room.get("culture") or {}).get("tension", 35)) - 55) * 0.002
        if not won and local_rng.random() < min(0.28, low_character_risk):
            state["coach_trust"] = _u_clip(float(state.get("coach_trust", 55)) - 4)
            event = {"id": f"uve_{uuid.uuid4().hex[:10]}", "kind": "selfish_game_moment", "team_id": str(team_id), "participants": [player_id], "player_id": player_id}
            summary = f"Video review identifies a low-effort recovery and a frustration penalty from {entity.get('player_name')}, turning a difficult game into a character concern."
            storyline = _u_record_storyline(session, event=event, headline=f"{entity.get('player_name')}'s frustration hurts the team", summary=summary, cause_type="LOW_CHARACTER_GAME_IMPACT", category="performance", heat=52, public=True)
            if storyline:
                _u_social_burst(session, storyline, event, local_rng)
            _u_apply_attribute_change(session, player_id, {"attribute": "discipline", "delta": -1, "permanent": False, "duration_games": 3, "reason": "Selfish postgame concern"}, event["id"])
            notable.append({"type": "low_character_cost", "player_id": player_id, "storyline": storyline})
        high_character = float(entity.get("room_value", 0)) >= 72 and float(entity.get("overall", 99)) < 80
        quiet_boxscore = int(stats.get("points", 0) or 0) == 0
        if high_character and quiet_boxscore and local_rng.random() < (0.08 if won else 0.035):
            event = {"id": f"uve_{uuid.uuid4().hex[:10]}", "kind": "winning_detail", "team_id": str(team_id), "participants": [player_id], "player_id": player_id}
            summary = f"Coaches highlight {entity.get('player_name')}'s bench communication, detail away from the puck, and calming shift as a hidden part of the result."
            storyline = _u_record_storyline(session, event=event, headline=f"The winning detail behind {entity.get('player_name')}'s quiet night", summary=summary, cause_type="HIGH_CHARACTER_IMPACT", category="locker_room", heat=28, public=local_rng.random() < 0.55)
            state["belonging"] = _u_clip(float(state.get("belonging", 55)) + 2)
            notable.append({"type": "high_character_value", "player_id": player_id, "storyline": storyline})
    culture = room.get("culture") or {}
    culture["confidence"] = _u_clip(float(culture.get("confidence", 50)) + (3 if won else -3))
    culture["unity"] = _u_clip(float(culture.get("unity", 50)) + (1.2 if won else -0.8))
    culture["tension"] = _u_clip(float(culture.get("tension", 35)) + (-1.0 if won else 1.4))
    _u_advance_game_based_state(session, str(team_id))
    return {"team_id": str(team_id), "won": won, "notable_character_events": notable, "locker_room": dict(culture)}


def _u_public_entity(entity: Dict[str, Any], *, include_private: bool) -> Dict[str, Any]:
    result = dict(entity)
    if not include_private:
        result.pop("life", None)
        result.pop("concerns", None)
        result.pop("memories", None)
    return result


def team_locker_room_profile(session: Any, team_id: str) -> Dict[str, Any]:
    migrate_session_storyline_state(session)
    _u_sync_player_entities(session)
    room = _u_rebuild_locker_room(session, str(team_id))
    entities = getattr(session, "universe_players", None) or {}
    user_team = str(team_id) == str(getattr(session, "user_team_id", "") or "")
    roster = [
        _u_public_entity(entities.get(str(getattr(player, "id", "") or "")) or {}, include_private=user_team)
        for player in _u_team_players(session, str(team_id))
    ]
    return {**room, "players": roster}


def player_universe_profile(session: Any, player_id: str) -> Dict[str, Any]:
    migrate_session_storyline_state(session)
    entities_pre = getattr(session, "universe_players", None) or {}
    entity_pre = dict(entities_pre.get(str(player_id)) or {})
    team_id = str(entity_pre.get("team_id") or "")
    if team_id:
        _u_sync_player_entities(session, team_id=team_id)
    else:
        _u_sync_player_entities(session, player_id=str(player_id))
    entity = dict((getattr(session, "universe_players", None) or {}).get(str(player_id)) or {})
    team_id = str(entity.get("team_id") or team_id or "")
    room = _u_rebuild_locker_room(session, team_id) if team_id else {}
    relationships: List[Dict[str, Any]] = []
    entities = getattr(session, "universe_players", None) or {}
    for rel in (room.get("relationships") or {}).values():
        ids = list(rel.get("player_ids") or [])
        if str(player_id) not in ids:
            continue
        other_id = ids[0] if ids[1] == str(player_id) else ids[1]
        relationships.append({**rel, "other_player_id": other_id, "other_player_name": (entities.get(other_id) or {}).get("player_name")})
    relationships.sort(key=lambda row: (-float(row.get("tension", 0)), -float(row.get("chemistry", 0))))
    reporter_rows = [row for row in (getattr(session, "universe_reporter_relationships", None) or {}).values() if str(row.get("player_id") or "") == str(player_id)]
    promises = [row for row in (getattr(session, "universe_promises", None) or []) if str(row.get("player_id") or "") == str(player_id)]
    user_team = str(getattr(session, "user_team_id", "") or "")
    include_private = str(entity.get("team_id") or "") == user_team
    player_obj = _player_from_roster(session, str(player_id))
    human_dossier = build_human_dossier_payload(
        session,
        entity,
        player_obj,
        include_private=include_private,
    )
    return {
        **entity,
        "relationships": relationships,
        "reporter_relationships": reporter_rows,
        "active_modifiers": _u_active_modifiers(session, str(player_id)),
        "promises": promises,
        "human_dossier": human_dossier,
    }


def _u_ingest_existing_storyline(session: Any, storyline: Dict[str, Any]) -> None:
    player_id = str(storyline.get("player_id") or "")
    if not player_id:
        return
    entity = (getattr(session, "universe_players", None) or {}).get(player_id)
    if not entity:
        player = _player_from_roster(session, player_id)
        if player is None:
            return
        team_id = str(storyline.get("team_id") or "")
        entity = _u_create_player_entity(session, team_id, player)
        session.universe_players[player_id] = entity
    day, iso, _ = _u_current_meta(session)
    heat = int(storyline.get("heat") or 30)
    tone = str(storyline.get("tone") or "neutral").lower()
    emotional = -max(1, heat / 15) if tone == "negative" else max(1, heat / 20) if tone == "positive" else 0
    _u_add_memory(entity, kind="storyline", summary=str(storyline.get("headline") or "Media story"), day=day, iso=iso, emotional_delta=emotional, public=True)
    if tone == "negative":
        _u_apply_profile_delta(entity, "state.media_stress", min(7, heat / 16))
    elif tone == "positive":
        _u_apply_profile_delta(entity, "state.confidence", min(4, heat / 24))
    reporter_id = str(storyline.get("reporter_id") or "")
    if reporter_id:
        rel = _u_reporter_relationship(session, reporter_id, player_id)
        rel["interview_count"] = int(rel.get("interview_count", 0) or 0) + 1
        if tone == "negative":
            rel["friction"] = _u_clip(float(rel.get("friction", 25)) + heat * 0.045)
            rel["trust"] = _u_clip(float(rel.get("trust", 50)) - heat * 0.025)


def build_narrative_universe_v2_payload(session: Any) -> Dict[str, Any]:
    migrate_session_storyline_state(session)
    entities = _u_sync_player_entities(session)
    user_team_id = str(getattr(session, "user_team_id", "") or "")
    room = _u_rebuild_locker_room(session, user_team_id) if user_team_id else {}
    pending = [row for row in (getattr(session, "universe_interaction_queue", None) or []) if str(row.get("status") or "") == "pending"]
    active_promises = [row for row in (getattr(session, "universe_promises", None) or []) if str(row.get("status") or "") == "active"]
    user_players = [row for row in entities.values() if str(row.get("team_id") or "") == user_team_id and bool(row.get("active_roster", True))]
    user_players.sort(key=lambda row: (-float(row.get("room_value", 0)), str(row.get("player_name") or "")))
    feed = _static_social_feed_templates()
    reddit = _static_reddit_thread_templates()
    burner: Dict[str, Any] = {}
    try:
        from app.sim_engine.franchise.burner_engine import burner_state_payload  # noqa: WPS433

        burner = burner_state_payload(session)
    except Exception:
        burner = dict(getattr(session, "gm_burner_account", None) or {})
    extra: Dict[str, Any] = {}
    try:
        from app.sim_engine.franchise.storyline_coverage import coverage_payload_fields  # noqa: WPS433

        extra = coverage_payload_fields(session)
    except Exception:
        extra = {}
    return {
        "engine_version": UNIVERSE_ENGINE_VERSION,
        "players": user_players,
        "player_entity_count": len(entities),
        "locker_room": room,
        "locker_rooms": dict(getattr(session, "universe_locker_rooms", None) or {}),
        "interaction_queue": pending,
        "recent_interactions": list(getattr(session, "universe_interactions", None) or [])[-30:],
        "reporter_relationships": dict(getattr(session, "universe_reporter_relationships", None) or {}),
        "active_promises": active_promises,
        "attribute_modifiers": dict(getattr(session, "universe_attribute_modifiers", None) or {}),
        "recent_universe_events": list(getattr(session, "universe_event_log", None) or [])[-60:],
        "twitter_feed": feed,
        "social_feed": feed,
        "reddit_threads": reddit,
        "reddit_engagement_pulse": list(getattr(session, "reddit_engagement_pulse", None) or [])[-20:],
        "gm_burner_account": burner,
        "daily_snapshots": list(getattr(session, "universe_daily_snapshots", None) or [])[-60:],
        "hallmark_panels": {
            "room_pulse": dict(room.get("culture") or {}),
            "unheralded_leaders": [row for row in user_players if float(row.get("overall", 99)) < 80 and float(row.get("room_value", 0)) >= 70][:6],
            "character_risks": [row for row in user_players if float(row.get("disruption_risk", 0)) >= 45][:6],
            "decisions_waiting": len(pending),
            "active_promises": len(active_promises),
        },
        **extra,
    }


# ---------------------------------------------------------------------------
# Backward-compatible public wrappers. Existing callers receive their original
# fields plus Universe V2 fields; no route or save-file rewrite is required.
# ---------------------------------------------------------------------------

def _scratch_tolerance_cleanup_v1(session: Any) -> None:
    """One pass: drop scratch/role-cut OVR hits that a tolerant or depth player should not carry."""
    if getattr(session, "_scratch_tolerance_cleanup_v1", False):
        return
    try:
        setattr(session, "_scratch_tolerance_cleanup_v1", True)
    except Exception:
        return
    utid = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(utid)
    if team is None:
        return
    try:
        from app.sim_engine.franchise.role_acceptance import scratch_tolerance
        from app.sim_engine.franchise.storyline_conduct import _ensure_modifiers
        from app.sim_engine.franchise.trade_stability_engine import deserved_depth_standing
    except Exception:
        return
    causes = ("PLAYER_SCRATCHED_BY_USER", "PLAYER_ROLE_REDUCED")
    for pl in list(getattr(team, "roster", None) or []):
        try:
            tol = float(scratch_tolerance(pl, team, session) or 0.0)
            standing = deserved_depth_standing(pl, team)
            earned_top = bool(standing and not standing.get("extra") and int(standing.get("rank") or 9) <= 2)
        except Exception:
            continue
        if tol < 0.35 and earned_top:
            continue
        for mod in _ensure_modifiers(pl):
            if mod.get("resolved"):
                continue
            if str(mod.get("cause_type") or "") not in causes:
                continue
            mod["resolved"] = True
            mod["games_remaining"] = 0


def migrate_session_storyline_state(session: Any) -> None:
    _UNIVERSE_LEGACY_MIGRATE(session)
    _u_migrate_v2(session)
    _scratch_tolerance_cleanup_v1(session)


UNIVERSE_BULK_PASS_EVERY_DAYS = 7


def _u_cpu_morale_management(session: Any, rng: random.Random) -> int:
    """R5: CPU front offices talk to unhappy players too. A low-morale CPU player has a
    daily chance of a staff conversation that lifts him a little (more with a better coach
    relationship); an occasional sharp word trims the very top so CPU morale stays in a
    believable band instead of 7–98."""
    utid = str(getattr(session, "user_team_id", "") or "")
    ents = getattr(session, "universe_players", None) or {}
    moved = 0
    for team_id, player in _u_all_players(session):
        if str(team_id) == utid:
            continue
        pid = str(getattr(player, "id", "") or "")
        ent = ents.get(pid)
        if not isinstance(ent, dict):
            continue
        state = ent.get("state") or {}
        m = float(state.get("morale", 55) or 55)
        if m < 38 and rng.random() < 0.22:
            lift = 2.0 + max(0.0, float(state.get("coach_trust", 55) or 55) - 50.0) * 0.06
            state["morale"] = _u_clip(m + lift)
        elif m > 88 and rng.random() < 0.10:
            state["morale"] = _u_clip(m - 1.5)
        else:
            continue
        ent["state"] = state
        _u_push_morale_to_player(session, pid, float(state["morale"]))
        moved += 1
    return moved


def bulk_universe_catchup(session: Any, calendar_idx: int, day_meta: Optional[Dict[str, Any]] = None, *, force: bool = False) -> Dict[str, Any]:
    """R1: multi-day sims switch the daily player-life pass off for speed. This keeps the
    layer alive: promises count every game your club played, and the full daily pass
    (expiry, life ticks, promise resolution, state-based demands) runs weekly and at the end."""
    out: Dict[str, Any] = {"games_counted": 0, "pass_ran": False}
    utid = str(getattr(session, "user_team_id", "") or "")
    if utid:
        try:
            w, l, o, _ = _team_record(session, utid)
            gp = int(w) + int(l) + int(o)
            counted = getattr(session, "_universe_user_games_counted", None)
            if counted is None or int(counted) > gp:
                counted = gp
            missing = max(0, gp - int(counted))
            session._universe_user_games_counted = int(counted)
            for _ in range(min(missing, 40)):
                _u_advance_game_based_state(session, utid)  # bumps the counter itself
            session._universe_user_games_counted = gp
            out["games_counted"] = missing
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    last = int(getattr(session, "_universe_bulk_pass_idx", -999) or -999)
    if force or int(calendar_idx) - last >= UNIVERSE_BULK_PASS_EVERY_DAYS:
        session._universe_bulk_pass_idx = int(calendar_idx)
        try:
            narrative_universe_v2_daily_pass(session, int(calendar_idx), dict(day_meta or {}), None)
            out["pass_ran"] = True
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return out


def narrative_universe_daily_pass(session: Any, calendar_idx: int, day_meta: Dict[str, Any], rng: Optional[random.Random] = None) -> Dict[str, Any]:
    legacy = _UNIVERSE_LEGACY_DAILY_PASS(session, calendar_idx, day_meta, rng)
    expanded = narrative_universe_v2_daily_pass(session, calendar_idx, day_meta, rng)
    return {**dict(legacy or {}), "universe_v2": expanded}


def enrich_storyline_for_narrative_universe(session: Any, event: Dict[str, Any]) -> Dict[str, Any]:
    migrate_session_storyline_state(session)
    enriched = settle_story_effects(_UNIVERSE_LEGACY_ENRICH(session, event))
    _u_ingest_existing_storyline(session, enriched)
    return enriched


def settle_story_effects(story: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only applied effects on a story, and mark the ones that are just news."""
    has_player = bool(story.get("player_id"))
    if story.get("effects"):
        story["effects"] = real_story_effects(story["effects"], has_player=has_player)
        if story["effects"] and not story.get("effect_summary"):
            story["effect_summary"] = _effect_summary(story["effects"], has_player=has_player)
        if story["effects"] and not story.get("effect_lines"):
            story["effect_lines"] = [
                {"key": k, "label": _EFFECT_LABELS[k], "value": v} for k, v in story["effects"].items() if k in _EFFECT_LABELS and v
            ]
    if isinstance(story.get("action_options"), list):
        story["action_options"] = [
            {**o, "effects": real_story_effects(o.get("effects"), has_player=has_player)} if isinstance(o, dict) else o
            for o in story["action_options"]
        ]
    story["news_only"] = not (
        story.get("effects") or story.get("effect_summary") or story.get("overall_delta") or story.get("ovr_modifier")
        or story.get("action_options") or story.get("impact_lines") or story.get("games_remaining")
    )
    return story


def build_narrative_universe_payload(session: Any) -> Dict[str, Any]:
    opened = getattr(_U_ALL_PLAYERS_PASS, "rows", None) is None
    if opened:
        _U_ALL_PLAYERS_PASS.rows = {}
    try:
        legacy = _UNIVERSE_LEGACY_PAYLOAD(session)
        expanded = build_narrative_universe_v2_payload(session)
    finally:
        if opened:
            _U_ALL_PLAYERS_PASS.rows = None
    merged = {**dict(legacy or {}), **expanded, "legacy_narrative": legacy}
    merged["breaking_alerts"] = _collect_breaking_alerts(session)
    return merged


def player_narrative_profile(session: Any, player_id: str) -> Dict[str, Any]:
    legacy = _UNIVERSE_LEGACY_PLAYER_PROFILE(session, player_id)
    expanded = player_universe_profile(session, player_id)
    return {**dict(legacy or {}), **expanded, "legacy_media_profile": legacy}


# ========================= STORYLINE UNIVERSE V3 PATCH =========================
# Paste this block at the VERY BOTTOM of the existing storyline module.
# Later Python definitions override the V2 implementations without deleting old code.

UNIVERSE_ENGINE_VERSION = 3
# Off-ice scandals (arrests, bans, gambling). Most seasons the league has none.
# Team sanctions are not part of this budget — those only follow a deliberate act.
UNIVERSE_MAJOR_EVENTS_MIN = 0
UNIVERSE_MAJOR_EVENTS_MAX = 1
UNIVERSE_MAJOR_EVENT_SEASON_CHANCE = 0.08
UNIVERSE_POTENTIAL_SEASON_CAP = 2.5
UNIVERSE_READINESS_MIN = -25.0
UNIVERSE_READINESS_MAX = 6.0

_V3_CAUSE_TYPES = frozenset(
    {
        "MINOR_LIFE_EVENT",
        "POSITIVE_LIFE_EVENT",
        "PLAYER_MEETING_REQUEST",
        "REQUEST_MORE_ICE",
        "REQUEST_PP_TIME",
        "REQUEST_STARTING_ROLE",
        "CONTRACT_CLARITY_REQUEST",
        "DEVELOPMENT_MEETING",
        "WINNING_CONCERN",
        "TRADE_PROPOSAL_EXPOSURE",
        "PRIVATE_TRADE_DEMAND",
        "TRADE_DEMAND",
        "PLAYER_ARRESTED",
        "LEAGUE_SUSPENSION",
        "PLAYER_BANNED",
        "MAJOR_PUBLIC_ALTERCATION",
        "GAMBLING_VIOLATION",
        "PLAYER_DEATH",
        "ILLEGAL_TEAM_WORKOUTS",
        "UNDER_TABLE_PAYMENTS",
        "CAP_CIRCUMVENTION",
        "EXECUTIVE_MISCONDUCT",
    }
)
STORYLINE_CAUSE_TYPES = frozenset(set(STORYLINE_CAUSE_TYPES) | set(_V3_CAUSE_TYPES))
STORYLINE_CAUSE_TYPES = frozenset(set(STORYLINE_CAUSE_TYPES) | {"PROSPECT_RISING", "PROSPECT_FALLING"})
STORYLINE_CAUSE_TYPES = frozenset(
    set(STORYLINE_CAUSE_TYPES)
    | {
        "DRAFT_CONSENSUS",
        "DRAFT_SEASON_LINE",
        "DRAFT_QUIET_FAVOURITE",
        "DRAFT_WJC",
        "DRAFT_GOALIE",
        "DRAFT_OWN_PROSPECT",
        "DRAFT_LOTTERY",
        "DRAFT_CHARACTER",
        "DRAFT_HIDDEN_GEM",
        "DRAFT_CLASS",
    }
)
_CLAIM_CAUSE_TYPES = frozenset(set(_CLAIM_CAUSE_TYPES) | {"PRIVATE_TRADE_DEMAND", "TRADE_DEMAND", "TRADE_PROPOSAL_EXPOSURE"})
_FACT_CAUSE_TYPES = frozenset(
    set(_FACT_CAUSE_TYPES)
    | {
        "PLAYER_ARRESTED",
        "LEAGUE_SUSPENSION",
        "PLAYER_BANNED",
        "MAJOR_PUBLIC_ALTERCATION",
        "GAMBLING_VIOLATION",
        "PLAYER_DEATH",
        "ILLEGAL_TEAM_WORKOUTS",
        "UNDER_TABLE_PAYMENTS",
        "CAP_CIRCUMVENTION",
        "EXECUTIVE_MISCONDUCT",
        "DRAFT_CONSENSUS",
        "DRAFT_SEASON_LINE",
        "DRAFT_QUIET_FAVOURITE",
        "DRAFT_WJC",
        "DRAFT_GOALIE",
        "DRAFT_OWN_PROSPECT",
        "DRAFT_LOTTERY",
        "DRAFT_CHARACTER",
        "DRAFT_HIDDEN_GEM",
        "DRAFT_CLASS",
    }
)

# Minor life events are generated procedurally via storyline_procedural.evaluate_life_event_rules.


# ---------------------------------------------------------------------------
# Human Universe V3.1 — persistent life, pressure tiers, dossier, agent memory
# ---------------------------------------------------------------------------

def _u_tier_label(value: float, *, invert: bool = False) -> str:
    v = float(value or 50)
    if invert:
        v = 100.0 - v
    if v >= 92:
        return "Elite"
    if v >= 82:
        return "Very High"
    if v >= 72:
        return "High"
    if v >= 62:
        return "Above Average"
    if v >= 48:
        return "Average"
    if v >= 38:
        return "Below Average"
    if v >= 28:
        return "Low"
    return "Very Low"


def _u_pressure_tier(pressure: float) -> int:
    p = float(pressure or 0)
    if p < 18:
        return 0
    if p < 35:
        return 1
    if p < 52:
        return 2
    if p < 68:
        return 3
    return 4


def _u_pressure_tier_label(tier: int) -> str:
    return {
        0: "Settled",
        1: "Uneasy",
        2: "Frustrated",
        3: "Relationship Breaking",
        4: "Crisis",
    }.get(int(tier), "Settled")


def _u_family_id(player_id: str, slot: str) -> str:
    return f"fam_{player_id}_{slot}"


def _u_migrate_entity_life(entity: Dict[str, Any], rng: random.Random) -> None:
    """Expand legacy flat life dict once — never reroll on GET."""
    life = entity.setdefault("life", {})
    if life.get("life_v31"):
        return
    player_id = str(entity.get("player_id") or "")
    rel_status = str(life.get("relationship_status") or "single")
    dependents = int(life.get("dependents") or 0)
    personality = entity.get("personality") or {}

    if rel_status in ("partnered", "family_household", "engaged", "married") and not isinstance(life.get("partner"), dict):
        life["partner"] = {
            "id": _u_family_id(player_id, "partner"),
            "name": str(life.get("partner_name") or "Partner"),
            "relationship_strength": _u_clip(68 + rng.uniform(-8, 12)),
            "relocation_satisfaction": _u_clip(float(life.get("city_satisfaction") or 62)),
            "city_satisfaction": _u_clip(float(life.get("city_satisfaction") or 62)),
            "relocation_tolerance": _u_clip(55 + rng.uniform(-15, 20)),
            "status": "married" if rel_status == "married" else "engaged" if rel_status == "engaged" else "partner",
        }

    if not isinstance(life.get("children"), list):
        children: List[Dict[str, Any]] = []
        for i in range(dependents):
            children.append(
                {
                    "id": _u_family_id(player_id, f"child_{i}"),
                    "age_bracket": rng.choice(["infant", "toddler", "school_age", "teen"]),
                    "city_adjustment": _u_clip(55 + rng.uniform(-12, 15)),
                    "school_stability": _u_clip(60 + rng.uniform(-10, 10)),
                    "health_stress": _u_clip(rng.uniform(0, 8)),
                }
            )
        life["children"] = children

    life.setdefault(
        "parents",
        {
            "proximity_score": _u_clip(rng.uniform(25, 75)),
            "importance": _u_clip(float(personality.get("family_orientation", 55))),
            "support_strength": _u_clip(55 + rng.uniform(-15, 20)),
        },
    )
    life.setdefault("city_attachment", _u_clip(float(life.get("community_connection") or 40)))
    life.setdefault("home_owned", bool(life.get("home_owned", False)))
    life.setdefault("housing", "owned" if life.get("home_owned") else "rented")

    if not isinstance(life.get("friends"), list):
        life["friends"] = [
            {
                "id": f"fr_{player_id}_home",
                "name": "Hometown friend",
                "kind": "hometown",
                "closeness": _u_clip(48 + rng.uniform(0, 32)),
                "influence": "positive/supportive",
                "stage": "friend",
                "last_contact_day": -99,
            },
            {
                "id": f"fr_{player_id}_local",
                "name": "Local friend",
                "kind": "local",
                "closeness": _u_clip(35 + rng.uniform(0, 28)),
                "influence": "neutral",
                "stage": "acquaintance",
                "last_contact_day": -99,
            },
        ]

    entity.setdefault(
        "mental_wellbeing",
        {
            "state": "stable",
            "wellbeing_score": _u_clip(72 - float((entity.get("state") or {}).get("personal_stress", 25)) * 0.25),
            "last_shift_day": -1,
            "private": True,
        },
    )
    entity.setdefault("human_pressure", {"score": 0.0, "tier": 0, "tier_label": "Settled", "drivers": []})
    life["life_v31"] = True


def _u_memory_weight(entity: Dict[str, Any], kind: str) -> float:
    weights = {
        "betrayal": 1.0,
        "broken_promise": 0.95,
        "trade_exposure": 0.85,
        "gm_support": 0.9,
        "family_accommodation": 0.88,
        "gratitude": 0.75,
        "embarrassment": 0.65,
        "support": 0.7,
        "playoff_success": 0.55,
    }
    total = 0.0
    for mem in list(entity.get("memories") or [])[-24:]:
        mk = str(mem.get("kind") or "")
        if mk == kind or kind in mk:
            age_days = max(1, abs(int(mem.get("calendar_day") or 0)))
            decay = 0.985 ** min(400, age_days)
            total += float(mem.get("emotional_delta") or 0) * decay * weights.get(kind, 0.5)
    return total


def _u_agent_org_ledger(session: Any) -> Dict[str, Dict[str, Any]]:
    book = getattr(session, "universe_agent_org_relationships", None)
    if not isinstance(book, dict):
        book = {}
        session.universe_agent_org_relationships = book
    return book


def _u_agent_org_trust(session: Any, agent_id: str, team_id: str) -> float:
    if not agent_id or not team_id:
        return 55.0
    key = f"{agent_id}:{team_id}"
    row = _u_agent_org_ledger(session).get(key) or {}
    return float(row.get("trust") or row.get("fairness") or 55.0)


def _u_adjust_agent_org_trust(session: Any, agent_id: str, team_id: str, delta: float, reason: str = "") -> None:
    if not agent_id or not team_id:
        return
    book = _u_agent_org_ledger(session)
    key = f"{agent_id}:{team_id}"
    row = dict(book.get(key) or {})
    before = float(row.get("trust") or 55.0)
    after = _u_clip(before + float(delta))
    row.update({"agent_id": agent_id, "team_id": team_id, "trust": after, "fairness": after, "last_reason": reason})
    history = list(row.get("history") or [])
    history.append({"delta": round(delta, 2), "reason": reason, "trust_after": after})
    row["history"] = history[-16:]
    book[key] = row


def _u_compute_human_pressure(
    entity: Dict[str, Any],
    *,
    room: Optional[Dict[str, Any]] = None,
    agent_org_trust: float = 55.0,
) -> Dict[str, Any]:
    """Competing forces — no single variable triggers escalation alone."""
    state = entity.get("state") or {}
    life = entity.get("life") or {}
    personality = entity.get("personality") or {}
    concerns = entity.get("concerns") or {}

    role_sat = float(state.get("role_satisfaction", 58))
    win_sat = float((concerns.get("winning") or {}).get("satisfaction", 55))
    gm_trust = float(state.get("gm_trust", 65))
    coach_trust = float(state.get("coach_trust", 60))
    belonging = float(state.get("belonging", 60))
    personal_stress = float(state.get("personal_stress", 28))
    media_stress = float(state.get("media_stress", 28))

    role_pressure = max(0.0, (55 - role_sat) * 0.55)
    if float(personality.get("competitiveness", 50)) >= 75 and win_sat >= 62:
        role_pressure *= 0.55
    if float(personality.get("loyalty", 50)) >= 72 and gm_trust >= 58:
        role_pressure *= 0.68

    losing_pressure = max(0.0, (50 - win_sat) * 0.42) * (float(personality.get("competitiveness", 50)) / 100.0)
    trust_pressure = max(0.0, (58 - gm_trust) * 0.35 + (55 - coach_trust) * 0.22)
    life_pressure = max(0.0, personal_stress - 35) * 0.38 + max(0.0, float(life.get("relocation_strain") or 0) - 20) * 0.28
    city_pressure = max(0.0, (55 - float(life.get("city_attachment") or 40)) * 0.22)
    social_pressure = max(0.0, (52 - belonging) * 0.30)

    partner = life.get("partner") if isinstance(life.get("partner"), dict) else {}
    if partner:
        city_pressure += max(0.0, (50 - float(partner.get("city_satisfaction") or 55)) * 0.18)

    memory_pressure = -_u_memory_weight(entity, "gm_support") * 0.12 + _u_memory_weight(entity, "betrayal") * 0.15
    agent_pressure = max(0.0, (55 - agent_org_trust) * 0.12)

    volatility_amp = 1.0 + max(0.0, float(personality.get("volatility", 40)) - 65) * 0.008
    resilience_damp = 1.0 - max(0.0, float(personality.get("resilience", 55)) - 70) * 0.006

    # Small grumbles are part of any season. Each source only counts past a tolerance,
    # so nine mild 3-point gripes no longer add up to "Frustrated" with no reason given.
    def _past(v: float, tol: float = 3.0) -> float:
        return max(0.0, float(v) - tol)

    raw = (
        _past(role_pressure * 1.15)
        + _past(losing_pressure)
        + _past(trust_pressure)
        + _past(life_pressure)
        + _past(city_pressure)
        + _past(social_pressure)
        + max(0.0, media_stress - 50.0) * 0.12
        + memory_pressure
        + _past(agent_pressure)
    ) * volatility_amp * resilience_damp

    score = _u_clip(raw, 0.0, 100.0)
    tier = _u_pressure_tier(score)
    drivers = []
    for label, val in (
        ("Role", role_pressure),
        ("Winning", losing_pressure),
        ("Management trust", trust_pressure),
        ("Home life", life_pressure),
        ("City fit", city_pressure),
        ("Belonging", social_pressure),
    ):
        if val >= 8:
            drivers.append({"label": label, "pressure": round(val, 1)})
    drivers.sort(key=lambda row: -float(row["pressure"]))
    if not drivers and tier > 1:
        # Never "Frustrated" without a reason we can name.
        tier = 1
    return {"score": round(score, 1), "tier": tier, "tier_label": _u_pressure_tier_label(tier), "drivers": drivers[:4]}


def _u_tick_mental_wellbeing(entity: Dict[str, Any], day: int) -> None:
    """Mental wellbeing separate from character/morality."""
    state = entity.get("state") or {}
    life = entity.get("life") or {}
    personality = entity.get("personality") or {}
    mw = entity.setdefault("mental_wellbeing", {"state": "stable", "wellbeing_score": 70.0})

    stress = float(state.get("personal_stress", 28))
    sleep = float(life.get("sleep_quality", 68))
    home = float(life.get("home_stability", 65))
    social = float(state.get("belonging", 60))
    media = float(state.get("media_stress", 28))
    resilience = float(personality.get("resilience", 55))

    target = _u_clip(78 - stress * 0.35 - max(0, 62 - sleep) * 0.18 - max(0, 60 - home) * 0.12 - media * 0.08 + social * 0.06 + resilience * 0.08)
    prev = float(mw.get("wellbeing_score") or target)
    score = _u_clip(prev * 0.88 + target * 0.12)

    if score >= 68:
        label = "stable"
    elif score >= 55:
        label = "strained"
    elif score >= 42:
        label = "overloaded"
    elif score >= 30:
        label = "withdrawn"
    elif score >= 18:
        label = "acute_concern"
    else:
        label = "recovering" if prev < score else "acute_concern"

    mw["wellbeing_score"] = round(score, 1)
    mw["state"] = label
    mw["last_shift_day"] = day
    mw["private"] = True


def _u_mutate_life_from_event(entity: Dict[str, Any], spec: Dict[str, Any], rng: random.Random, day: int) -> None:
    """Life events must change persistent state — not just temporary deltas."""
    life = entity.setdefault("life", {})
    event_id = str(spec.get("id") or "")
    player_id = str(entity.get("player_id") or "")
    state = entity.setdefault("state", {})

    if event_id == "breakup":
        life["relationship_status"] = "single"
        life.pop("partner", None)
        life["home_stability"] = _u_clip(float(life.get("home_stability", 65)) - 12)
        state["personal_stress"] = _u_clip(float(state.get("personal_stress", 30)) + 8)
    elif event_id == "engagement":
        life["relationship_status"] = "engaged"
        partner = life.get("partner") if isinstance(life.get("partner"), dict) else {}
        partner.setdefault("id", _u_family_id(player_id, "partner"))
        partner["status"] = "engaged"
        life["partner"] = partner
    elif event_id == "wedding":
        life["relationship_status"] = "married"
        partner = life.get("partner") if isinstance(life.get("partner"), dict) else {"id": _u_family_id(player_id, "partner")}
        partner["status"] = "married"
        life["partner"] = partner
        life["home_stability"] = _u_clip(float(life.get("home_stability", 65)) + 8)
    elif event_id == "new_child":
        life["relationship_status"] = "family_household"
        life["dependents"] = int(life.get("dependents") or 0) + 1
        children = list(life.get("children") or [])
        children.append(
            {
                "id": _u_family_id(player_id, f"child_{len(children)}"),
                "age_bracket": "infant",
                "city_adjustment": _u_clip(50 + rng.uniform(-8, 10)),
                "school_stability": 70.0,
                "health_stress": 0.0,
            }
        )
        life["children"] = children
        life["sleep_quality"] = _u_clip(float(life.get("sleep_quality", 70)) - 8)
    elif event_id == "pregnancy_news":
        partner = life.get("partner") if isinstance(life.get("partner"), dict) else {}
        partner["expecting"] = True
        life["partner"] = partner
    elif event_id == "buys_home":
        life["home_owned"] = True
        life["housing"] = "owned"
        life["city_attachment"] = _u_clip(float(life.get("city_attachment") or 40) + 10)
        life["home_stability"] = _u_clip(float(life.get("home_stability", 65)) + 10)
        life["relocation_strain"] = _u_clip(float(life.get("relocation_strain") or 15) + 6)
    elif event_id == "family_settles":
        life["relocation_strain"] = _u_clip(max(0.0, float(life.get("relocation_strain") or 15) - 10))
        life["city_attachment"] = _u_clip(float(life.get("city_attachment") or 40) + 6)
        partner = life.get("partner") if isinstance(life.get("partner"), dict) else {}
        if partner:
            partner["city_satisfaction"] = _u_clip(float(partner.get("city_satisfaction") or 55) + 8)
            life["partner"] = partner
    elif event_id == "child_relocation":
        children = list(life.get("children") or [])
        if children:
            children[0]["city_adjustment"] = _u_clip(float(children[0].get("city_adjustment") or 55) - 12)
            life["children"] = children
    elif event_id == "old_friend_visit":
        friends = list(life.get("friends") or [])
        if friends:
            friends[0]["closeness"] = _u_clip(float(friends[0].get("closeness") or 45) + 6)
            friends[0]["last_contact_day"] = day
            life["friends"] = friends
    elif event_id == "poor_sleep":
        life["sleep_quality"] = _u_clip(float(life.get("sleep_quality", 70)) - 10)
    elif event_id == "unexpected_expense":
        life["financial_stress"] = _u_clip(float(life.get("financial_stress") or 10) + 8)
    elif event_id == "family_difficulty":
        children = list(life.get("children") or [])
        if children:
            children[0]["health_stress"] = _u_clip(float(children[0].get("health_stress") or 0) + 12)
            life["children"] = children
        state["personal_stress"] = _u_clip(float(state.get("personal_stress", 30)) + 6)

    recent = list(life.get("major_life_events") or [])
    recent.append({"id": event_id, "day": day, "severity": str(spec.get("event_tier") or "minor")})
    life["major_life_events"] = recent[-20:]


def _u_set_player_leave(
    session: Any,
    player_id: str,
    *,
    leave_type: str,
    days_min: int,
    days_max: int,
    reason_public: str,
    rng: random.Random,
) -> None:
    """Personal/family/mental-health leave — not injury."""
    day, iso, _ = _u_current_meta(session)
    duration = rng.randint(int(days_min), int(days_max))
    book = getattr(session, "universe_player_availability", None) or {}
    book[str(player_id)] = {
        "status": leave_type,
        "reason_public": reason_public,
        "return_day": day + duration,
        "calendar_iso": iso,
        "private_detail": True,
    }
    session.universe_player_availability = book


def _u_character_descriptor_tags(personality: Dict[str, Any]) -> List[str]:
    """The two traits furthest from average for this player.

    Checking loyal and low-volatility first made every professional skater
    print the same line. Distance from 50 picks what actually separates him.
    """

    def _v(key: str, default: float = 50.0) -> float:
        try:
            return float(personality.get(key, default))
        except (TypeError, ValueError):
            return default

    axes = (
        ("loyalty", "Loyal", "Restless"),
        ("volatility", "Fiery", "Even-keeled"),
        ("competitiveness", "Relentless", "Easy-going"),
        ("ambition", "Wants a bigger job", "Content in his role"),
        ("leadership", "Room leader", "Follows the room"),
        ("ego", "Needs recognition", "Low maintenance"),
        ("family_orientation", "Family-first", "Career-first"),
        ("sociability", "Outgoing", "Keeps to himself"),
        ("media_savvy", "Comfortable publicly", "Avoids the spotlight"),
        ("money_focus", "Chases the money", "Money is secondary"),
        ("coachability", "Takes coaching", "Hard to coach"),
        ("professionalism", "Detail-driven", "Casual about details"),
        ("resilience", "Steady under pressure", "Wears adversity"),
    )
    scored = []
    for key, high, low in axes:
        dist = _v(key) - 50.0
        if abs(dist) < 8:
            continue
        scored.append((abs(dist), high if dist > 0 else low))
    scored.sort(key=lambda item: (-item[0], item[1]))
    labels: List[str] = []
    for _dist, label in scored:
        if label not in labels:
            labels.append(label)
        if len(labels) == 2:
            break
    return labels


def _u_scout_confidence_for_trait(base_confidence: float, trait_value: float, interviews: int = 0) -> Tuple[str, int]:
    """Prospect scouting — blur unknowns, never expose exact hidden values."""
    conf = _u_clip(base_confidence + interviews * 4, 20, 95)
    if conf < 45:
        return "Unknown", int(conf)
    if conf < 58:
        return "Mixed reports", int(conf)
    return _u_tier_label(trait_value), int(conf)


def build_human_dossier_payload(
    session: Any,
    entity: Dict[str, Any],
    player: Any = None,
    *,
    scouting_mode: bool = False,
    scout_confidence: float = 82.0,
    include_private: bool = True,
) -> Dict[str, Any]:
    """Readable GM/scouting language — not raw 0-100 dumps."""
    if player is not None:
        personality = _u_personality(player, str(entity.get("player_id") or ""))
        entity["personality"] = personality
    else:
        personality = dict(entity.get("personality") or {})
    state = dict(entity.get("state") or {})
    life = dict(entity.get("life") or {}) if include_private else {}
    pressure = dict(entity.get("human_pressure") or {})
    mw = dict(entity.get("mental_wellbeing") or {}) if include_private else {}
    base_ovr = float(entity.get("overall") or _player_ovr99(player or object()))
    readiness_delta = 0.0
    mods = _u_active_modifiers(session, str(entity.get("player_id") or ""))
    if isinstance(mods, dict):
        readiness_delta += float(mods.get("ovr") or mods.get("overall") or mods.get("ovr_delta") or 0)
    elif isinstance(mods, list):
        for mod in mods:
            if isinstance(mod, dict):
                readiness_delta += float(mod.get("ovr_delta") or 0)
    current_ovr = round(_u_clip(base_ovr + readiness_delta, 1, 99), 1)

    char_tier = _u_tier_label(float(personality.get("character", 55)))
    descriptors = _u_character_descriptor_tags(personality)

    def trait_row(key: str, label: str, invert: bool = False) -> Dict[str, Any]:
        val = float(personality.get(key, 50))
        if scouting_mode:
            tier, conf = _u_scout_confidence_for_trait(scout_confidence, val)
            return {"label": label, "tier": tier, "confidence": conf}
        return {"label": label, "tier": _u_tier_label(val, invert=invert)}

    character_block = {
        "headline": char_tier,
        "summary_line": " · ".join(descriptors[:3]) if descriptors else "",
        "descriptors": descriptors,
        "traits": [
            trait_row("competitiveness", "Competitive Drive"),
            trait_row("professionalism", "Professionalism"),
            trait_row("leadership", "Leadership"),
            trait_row("loyalty", "Loyalty"),
            trait_row("volatility", "Volatility"),
            trait_row("family_orientation", "Family Priority"),
            trait_row("resilience", "Mental Resilience"),
            trait_row("sociability", "Social Fit"),
        ],
        "values": [
            trait_row("family_orientation", "Family"),
            trait_row("competitiveness", "Winning"),
            trait_row("money_focus", "Money"),
            trait_row("ambition", "Career Ambition"),
            trait_row("loyalty", "Loyalty"),
        ],
    }

    life_summary = "Limited information"
    if include_private and life:
        rel = str(life.get("relationship_status") or "single")
        deps = int(life.get("dependents") or 0)
        if rel == "married":
            life_summary = f"Married · {deps} dependent{'s' if deps != 1 else ''}" if deps else "Married"
        elif rel == "family_household":
            life_summary = f"Family household · {deps} child{'ren' if deps != 1 else ''}"
        elif rel == "engaged":
            life_summary = "Engaged"
        elif rel == "partnered":
            life_summary = "Partnered"
        else:
            life_summary = "Single"

    payload: Dict[str, Any] = {
        "player_id": str(entity.get("player_id") or getattr(player, "id", "") or ""),
        "player_name": str(entity.get("player_name") or _u_name(player or object()) or "Player"),
        "identity": {
            "player_id": str(entity.get("player_id") or getattr(player, "id", "") or ""),
            "name": str(entity.get("player_name") or _u_name(player or object()) or "Player"),
            "position": str(entity.get("position") or _u_position(player or object())),
            "overall": current_ovr,
        },
        "character": character_block,
        "current_state": {
            "morale_tier": _u_tier_label(float(state.get("morale", 55))),
            "confidence_tier": _u_tier_label(float(state.get("confidence", 55))),
            "readiness_delta": round(readiness_delta, 2),
            "base_ovr": round(base_ovr, 1),
            "current_ovr": current_ovr,
            "pressure_tier": int(pressure.get("tier") or 0),
            "pressure_label": str(pressure.get("tier_label") or "Settled"),
            "role_satisfaction_tier": _u_tier_label(float(state.get("role_satisfaction", 55))),
        },
        "life": {
            "summary": life_summary,
            "city_attachment_tier": _u_tier_label(float(life.get("city_attachment") or 40)) if include_private else "Limited information",
            "home_stability_tier": _u_tier_label(float(life.get("home_stability") or 60)) if include_private else "Limited information",
            "relocation_tier": _u_tier_label(float(life.get("relocation_strain") or 20), invert=True) if include_private else "Limited information",
        },
        "pressure_drivers": list(pressure.get("drivers") or []),
    }
    if include_private:
        payload["mental_wellbeing"] = {
            "state": str(mw.get("state") or "stable"),
            "tier": _u_tier_label(float(mw.get("wellbeing_score") or 65)),
            "private": True,
        }
    if scouting_mode:
        payload["scouting"] = {
            "confidence": int(_u_clip(scout_confidence, 20, 95)),
            "character_read": char_tier if scout_confidence >= 50 else "Mixed reports",
        }
    return payload


def apply_trade_universe_relocation(
    session: Any,
    *,
    player_id: str,
    from_team_id: str,
    to_team_id: str,
    player_requested: bool = False,
    stability_promised: bool = False,
    newborn_recent: bool = False,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    """Human relocation consequences after a trade completes."""
    _u_migrate_v2(session)
    entities = getattr(session, "universe_players", None) or {}
    entity = entities.get(str(player_id))
    if not entity:
        return {"applied": False}
    local_rng = rng or random.Random(_u_seed("trade_reloc", player_id, to_team_id))
    life = entity.setdefault("life", {})
    state = entity.setdefault("state", {})
    day, iso, _ = _u_current_meta(session)

    if not newborn_recent:
        for ev in reversed(list(life.get("major_life_events") or [])):
            if str(ev.get("id") or "") == "new_child" and day - int(ev.get("day") or 0) <= 45:
                newborn_recent = True
                break

    strain = 8.0 + local_rng.uniform(0, 12)
    if newborn_recent:
        strain += 14.0
    if player_requested:
        strain -= 10.0
    if stability_promised and not player_requested:
        strain += 18.0

    life["relocation_strain"] = _u_clip(float(life.get("relocation_strain") or 15) + strain)
    life["city_attachment"] = _u_clip(max(15.0, float(life.get("city_attachment") or 40) - 8 - strain * 0.25))
    partner = life.get("partner") if isinstance(life.get("partner"), dict) else {}
    if partner:
        partner["city_satisfaction"] = _u_clip(float(partner.get("city_satisfaction") or 55) - 10 - strain * 0.2)
        life["partner"] = partner
    for child in list(life.get("children") or []):
        child["city_adjustment"] = _u_clip(float(child.get("city_adjustment") or 55) - 8)

    gm_delta = -min(18.0, strain * 0.55) if stability_promised and not player_requested else (-4.0 if not player_requested else 4.0)
    state["gm_trust"] = _u_clip(float(state.get("gm_trust", 65)) + gm_delta)
    entity["team_id"] = str(to_team_id)

    summary = "Relocation stress after trade"
    if player_requested:
        summary = "Trade aligned with player's relocation preference"
        _u_add_memory(entity, kind="gratitude", summary=summary, day=day, iso=iso, emotional_delta=4.0)
    elif stability_promised:
        summary = "Player feels organization broke stability promise with trade timing"
        _u_add_memory(entity, kind="betrayal", summary=summary, day=day, iso=iso, emotional_delta=-8.0)
    else:
        _u_add_memory(entity, kind="trade_relocation", summary=summary, day=day, iso=iso, emotional_delta=-3.0)

    try:
        from app.sim_engine.franchise.player_agent_engine import ensure_player_agent  # noqa: WPS433

        player = _player_from_roster(session, player_id)
        if player is not None:
            agent = ensure_player_agent(player, session)
            agent_id = str(agent.get("id") or "")
            if agent_id:
                _u_adjust_agent_org_trust(session, agent_id, from_team_id, gm_delta * 0.65, reason=summary)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    entities[player_id] = entity
    session.universe_players = entities
    return {"applied": True, "relocation_strain": life.get("relocation_strain"), "gm_trust_delta": gm_delta}


def _u_migrate_v2(session: Any) -> None:
    """V3-compatible save migration. Safe for old V2 saves."""
    defaults = {
        "universe_engine_version": UNIVERSE_ENGINE_VERSION,
        "universe_players": {},
        "universe_locker_rooms": {},
        "universe_interactions": [],
        "universe_interaction_queue": [],
        "universe_event_log": [],
        "universe_reporter_relationships": {},
        "universe_attribute_modifiers": {},
        "universe_readiness_modifiers": {},
        "universe_promises": [],
        "universe_trade_demands": [],
        "universe_team_sanctions": [],
        "universe_cap_penalties": {},
        "universe_forfeited_picks": [],
        "universe_player_availability": {},
        "universe_agent_org_relationships": {},
        "universe_major_event_state": {},
        "universe_daily_snapshots": [],
        "universe_game_contexts": {},
        "_universe_last_daily_tick": -1,
    }
    for key, default in defaults.items():
        if getattr(session, key, None) is None:
            if isinstance(default, dict):
                setattr(session, key, default.copy())
            elif isinstance(default, list):
                setattr(session, key, list(default))
            else:
                setattr(session, key, default)
    session.universe_engine_version = UNIVERSE_ENGINE_VERSION
    # Old saves: sanctions issued before cap/pick/fine enforcement existed get applied once.
    if not getattr(session, "_u_sanction_effects_synced", False) and getattr(getattr(session, "sim", None), "league", None) is not None:
        try:
            sync_universe_sanction_effects(session)
            session._u_sanction_effects_synced = True
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


def _u_personality_for_day(session: Any, player: Any, player_id: str) -> Dict[str, float]:
    """``_u_personality`` cached for the current calendar day. Each game re-synced both
    rooms, deriving every player's personality from his traits ~50 times a sim day."""
    day = getattr(session, "calendar_cursor", None)
    held = getattr(session, "_u_personality_day_cache", None)
    if not (isinstance(held, tuple) and len(held) == 2 and held[0] == day and isinstance(held[1], dict)):
        held = (day, {})
        try:
            session._u_personality_day_cache = held
        except Exception:
            return _u_personality(player, player_id)
    cache = held[1]
    key = (player_id, id(player))
    hit = cache.get(key)
    if hit is None:
        # A new day rarely changes who he is: same traits, same answer.
        sig = _u_personality_inputs(player)
        prev = _U_PERSONALITY_HELD.get(id(player))
        if prev is not None and prev[0] is player and prev[1] == sig:
            hit = prev[2]
        else:
            hit = _u_personality(player, player_id)
            if len(_U_PERSONALITY_HELD) > 6000:
                _U_PERSONALITY_HELD.clear()
            _U_PERSONALITY_HELD[id(player)] = (player, sig, dict(hit))
        cache[key] = dict(hit)
        return dict(hit)
    return dict(hit)


#: id(player) -> (player, inputs, personality). Process memory only.
_U_PERSONALITY_HELD: Dict[int, Any] = {}


def _u_personality_inputs(player: Any) -> Tuple[Any, ...]:
    profile = getattr(player, "attribute_profile", None)
    prof = profile if isinstance(profile, dict) else {}
    out: List[Any] = []
    for book in (prof.get("hidden"), prof.get("chapters"), getattr(getattr(player, "traits", None), "__dict__", None),
                 getattr(getattr(player, "psych", None), "__dict__", None)):
        out.append((tuple(book), [dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v for v in book.values()])
                   if isinstance(book, dict) else None)
    own = getattr(player, "__dict__", {})
    out.append([own.get(k) for k in _U_TRAIT_NAMES])
    if "character" not in (prof.get("chapters") or {}):
        out.append(_u_character(player))  # then it is worked out from more than the fields above
    return tuple(out)


_U_TRAIT_NAMES = (
    "introversion", "loyalty", "work_ethic", "patience", "volatility", "emotional_stability", "family_priority", "ego",
    "coachability", "competitiveness", "resilience", "mental_toughness", "leadership", "media_comfort", "character",
    "ambition", "clutch", "clutch_tendency", "money_focus", "greed", "adaptability", "confidence", "pressure_handling", "personality",
)


def _u_sync_player_entities(
    session: Any,
    *,
    player_id: Optional[str] = None,
    team_id: Optional[str] = None,
    refresh_team_ids: Optional[Set[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Sync real players into Universe state while preserving V3 mental/life ledgers.

    Optional player_id / team_id scopes avoid syncing the entire league on single-player reads.
    ``refresh_team_ids`` re-syncs exactly the rows a full sync would produce for those clubs
    (NHL + AHL buckets, same dedupe), for callers that just ran a full sync and have since
    changed only those clubs' locker rooms.
    """
    _u_migrate_v2(session)
    entities = dict(getattr(session, "universe_players", None) or {})
    active_ids: List[str] = []
    scope_player = str(player_id or "").strip()
    scope_team = str(team_id or "").strip()
    player_rows: List[Tuple[str, Any]] = []
    if refresh_team_ids is not None:
        wanted = {str(t) for t in refresh_team_ids}
        if getattr(_U_ALL_PLAYERS_PASS, "rows", None) is not None:
            player_rows = [(tid, p) for tid, p in _u_all_players(session) if str(tid) in wanted]
        else:
            player_rows = _u_all_players_uncached(session, wanted)
    elif scope_player:
        player = _player_from_roster(session, scope_player)
        if player is not None:
            found_team = scope_team
            if not found_team:
                for tid, p in _u_all_players(session):
                    if str(getattr(p, "id", "") or "") == scope_player:
                        found_team = str(tid)
                        break
            if found_team:
                player_rows = [(found_team, player)]
    elif scope_team:
        for player in _u_team_players(session, scope_team):
            pid = str(getattr(player, "id", "") or "")
            if pid:
                player_rows.append((scope_team, player))
    else:
        player_rows = list(_u_all_players(session))
    full_sync = not scope_player and not scope_team and refresh_team_ids is None
    for team_id, player in player_rows:
        player_id = str(getattr(player, "id", "") or "")
        active_ids.append(player_id)
        entity = dict(entities.get(player_id) or {})
        if not entity:
            entity = _u_create_player_entity(session, team_id, player)
        entity["player_name"] = _u_name(player)
        entity["team_id"] = str(team_id)
        entity["position"] = _u_position(player)
        entity["age"] = _player_age(player)
        entity["overall"] = round(_player_ovr99(player), 1)
        entity.setdefault("state", {})
        entity.setdefault("life", {})
        entity.setdefault("social", {})
        entity.setdefault("concerns", {})
        entity.setdefault("memories", [])
        entity.setdefault("attribute_ledger", [])
        entity.setdefault("potential_ledger", [])
        entity.setdefault("reputation_tags", [])
        entity.setdefault("season_permanent_attribute_delta", {})
        entity.setdefault("season_potential_delta", {})
        entity["state"].setdefault("character_modifier", 0.0)
        entity["state"].setdefault("mental_ovr", None)
        _u_reconcile_psych_morale(entity, player)
        entity["life"].setdefault("last_minor_event_day", -999)
        entity["life"].setdefault("minor_event_history", [])
        base_personality = _u_personality_for_day(session, player, player_id)
        base_personality["character"] = _u_clip(
            float(base_personality.get("character", 55))
            + float(entity["state"].get("character_modifier", 0.0) or 0.0)
        )
        entity["personality"] = base_personality
        ident = getattr(player, "identity", None)
        entity["identity"] = {
            "name": _u_name(player),
            "age": entity["age"],
            "birth_city": str(getattr(ident, "birth_city", "") or ""),
            "birth_country": str(getattr(ident, "birth_country", "") or ""),
            "draft_year": int(getattr(ident, "draft_year", 0) or 0),
            "draft_round": int(getattr(ident, "draft_round", 0) or 0),
            "draft_pick": int(getattr(ident, "draft_pick", 0) or 0),
            "position": entity["position"],
            "overall": entity["overall"],
        }
        entity["trusts"] = {
            "coach": round(_u_psych_value(player, ("coach_trust", "coach_relationship"), 55.0), 1),
            "gm": round(_u_psych_value(player, ("trust_in_management",), float((entity.get("state") or {}).get("gm_trust", 55))), 1),
            "teammates": round(_u_psych_value(player, ("trust_in_teammates",), 55.0), 1),
            "room": round(_u_psych_value(player, ("locker_room_fit",), float((entity.get("state") or {}).get("belonging", 55))), 1),
        }
        entity["personality_tags"] = _u_personality_tags(entity)
        _u_migrate_entity_life(entity, random.Random(_u_seed("life_migrate", player_id)))
        try:
            from app.sim_engine.franchise.player_agent_engine import ensure_player_agent  # noqa: WPS433

            agent = ensure_player_agent(player, session)
            agent_id = str(agent.get("id") or "")
            agent_trust = _u_agent_org_trust(session, agent_id, str(team_id)) if agent_id else 55.0
        except Exception:
            agent_trust = 55.0
        room = (getattr(session, "universe_locker_rooms", None) or {}).get(str(team_id)) or {}
        entity["human_pressure"] = _u_compute_human_pressure(entity, room=room, agent_org_trust=agent_trust)
        entities[player_id] = entity
    if full_sync:
        active_set = set(active_ids)
        for player_id, entity in entities.items():
            entity["active_roster"] = player_id in active_set
    else:
        for player_id in active_ids:
            if player_id in entities:
                entities[player_id]["active_roster"] = True
    session.universe_players = entities
    return entities


def _u_mental_ovr(entity: Dict[str, Any], player: Any = None) -> float:
    """Use future Mental OVR if present; otherwise derive a stable temporary fallback."""
    state = entity.get("state") or {}
    for candidate in (
        state.get("mental_ovr"),
        entity.get("mental_ovr"),
        getattr(player, "mental_ovr", None) if player is not None else None,
        getattr(getattr(player, "psych", None), "mental_ovr", None) if player is not None else None,
    ):
        if candidate is None or candidate == "":
            continue
        try:
            value = float(candidate)
            return _u_clip(value * 100.0 if value <= 1.5 else value, 1.0, 99.0)
        except (TypeError, ValueError):
            pass
    personality = entity.get("personality") or {}
    return _u_clip(
        float(personality.get("resilience", 55)) * 0.28
        + float(personality.get("professionalism", 55)) * 0.17
        + float(state.get("confidence", 55)) * 0.23
        + float(state.get("focus", 60)) * 0.18
        + float(state.get("morale", 55)) * 0.14,
        1.0,
        99.0,
    )


def _u_apply_readiness_modifier(
    session: Any,
    player_id: str,
    *,
    source_id: str,
    ovr_delta: float,
    days: int,
    reason: str,
    stat_modifiers: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Apply day-based effective-OVR/stat effects without rewriting base hockey talent."""
    store = dict(getattr(session, "universe_readiness_modifiers", None) or {})
    rows = list(store.get(str(player_id)) or [])
    clamped = round(max(UNIVERSE_READINESS_MIN, min(UNIVERSE_READINESS_MAX, float(ovr_delta))), 2)
    receipt = {
        "id": f"ready_{uuid.uuid4().hex[:10]}",
        "source_id": str(source_id),
        "player_id": str(player_id),
        "ovr_delta": clamped,
        "days_remaining": max(1, int(days)),
        "reason": str(reason),
        "stat_modifiers": {str(k): float(v) for k, v in (stat_modifiers or {}).items()},
    }
    rows.append(receipt)
    store[str(player_id)] = rows[-20:]
    session.universe_readiness_modifiers = store

    # Mirror readiness onto roster OVR modifiers so UI + sim share one impact path.
    player = _player_from_roster(session, str(player_id))
    if player is not None and abs(clamped) >= 0.75:
        try:
            from app.sim_engine.franchise.storyline_conduct import (  # noqa: WPS433
                apply_temporary_ovr_modifier,
                build_impact_storyline_fields,
            )

            sync_amt = int(round(clamped))
            if sync_amt == 0:
                sync_amt = -1 if clamped < 0 else 1
            # Roughly a game every other day.
            duration_games = max(2, min(24, int(round(int(days) / 2.0))))
            meta = apply_temporary_ovr_modifier(
                player,
                source=str(source_id or "UNIVERSE_READINESS"),
                amount=int(sync_amt),
                reason=str(reason or "Storyline readiness"),
                duration_games=duration_games,
                storyline_id=str(source_id or ""),
                cause_type="UNIVERSE_READINESS",
                cause_event_id=str(source_id or ""),
                modifier_type="storyline_readiness",
            )
            if meta:
                receipt.update(build_impact_storyline_fields(meta))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return receipt


def _u_active_readiness(session: Any, player_id: str) -> Dict[str, Any]:
    total_ovr = 0.0
    stats: Dict[str, float] = {}
    sources: List[Dict[str, Any]] = []
    for row in (getattr(session, "universe_readiness_modifiers", None) or {}).get(str(player_id), []) or []:
        if int(row.get("days_remaining", 0) or 0) <= 0:
            continue
        total_ovr += float(row.get("ovr_delta", 0) or 0)
        for key, value in (row.get("stat_modifiers") or {}).items():
            stats[str(key)] = stats.get(str(key), 0.0) + float(value or 0)
        sources.append(row)
    return {
        "ovr_delta": round(max(UNIVERSE_READINESS_MIN, min(UNIVERSE_READINESS_MAX, total_ovr)), 2),
        "stat_modifiers": {k: round(v, 3) for k, v in stats.items()},
        "sources": sources,
    }


def _u_tick_readiness_modifiers(session: Any, days: int = 1) -> int:
    store = dict(getattr(session, "universe_readiness_modifiers", None) or {})
    expired = 0
    step = max(1, int(days))
    for player_id, rows in list(store.items()):
        kept: List[Dict[str, Any]] = []
        for row in rows or []:
            row["days_remaining"] = int(row.get("days_remaining", 0) or 0) - step
            if row["days_remaining"] > 0:
                kept.append(row)
            else:
                expired += 1
        if kept:
            store[player_id] = kept
        else:
            store.pop(player_id, None)
    session.universe_readiness_modifiers = store
    return expired


def _u_write_potential(player: Any, delta_99: float) -> Tuple[Optional[float], Optional[float], str]:
    """Best-effort writer for the project's known potential field names."""
    for container_name, container in (
        ("player", player),
        ("development", getattr(player, "development", None)),
        ("ratings", getattr(player, "ratings", None)),
    ):
        if container is None:
            continue
        for name in ("dev_potential", "potential", "dev_ceiling"):
            exists = name in container if isinstance(container, dict) else hasattr(container, name)
            if not exists:
                continue
            raw = _u_get(container, name, None)
            if callable(raw):
                continue
            try:
                before = float(raw)
            except (TypeError, ValueError):
                continue
            if before <= 1.5:
                after = max(0.01, min(1.0, before + float(delta_99) / 99.0))
            else:
                after = max(1.0, min(99.0, before + float(delta_99)))
            if isinstance(container, dict):
                container[name] = after
            else:
                try:
                    setattr(container, name, after)
                except Exception:
                    continue
            return before, after, f"{container_name}.{name}"
    return None, None, "ledger_only"


def _u_apply_potential_change(session: Any, player_id: str, delta: float, source_id: str, reason: str) -> Dict[str, Any]:
    """Capped long-term potential movement for genuine development/life arcs."""
    entities = getattr(session, "universe_players", None) or {}
    entity = entities.get(str(player_id)) or {}
    season = _u_current_meta(session)[2]
    caps = entity.setdefault("season_potential_delta", {})
    key = str(season)
    used = float(caps.get(key, 0.0) or 0.0)
    requested = float(delta)
    if requested >= 0:
        applied = min(requested, max(0.0, UNIVERSE_POTENTIAL_SEASON_CAP - used))
    else:
        applied = max(requested, min(0.0, -UNIVERSE_POTENTIAL_SEASON_CAP - used))
    caps[key] = round(used + applied, 3)
    player = _player_from_roster(session, str(player_id))
    before = after = None
    location = "ledger_only"
    if player is not None and abs(applied) > 0.0001:
        before, after, location = _u_write_potential(player, applied)
    receipt = {
        "id": f"pot_{uuid.uuid4().hex[:10]}",
        "source_id": str(source_id),
        "player_id": str(player_id),
        "requested_delta": requested,
        "applied_delta": round(applied, 3),
        "before": before,
        "after": after,
        "location": location,
        "reason": str(reason),
        "season": season,
    }
    ledger = list(entity.get("potential_ledger") or [])
    ledger.append(receipt)
    entity["potential_ledger"] = ledger[-40:]
    return receipt


def _u_notify_user_event(
    session: Any,
    event: Dict[str, Any],
    *,
    presentation_level: int = 1,
    force_league: bool = False,
) -> None:
    """Central notification router: 1=inbox, 2=banner, 3=popup, 4=blocking breaking news."""
    _ensure_session_event_lists(session)
    user_team_id = str(getattr(session, "user_team_id", "") or "")
    team_id = str(event.get("team_id") or "")
    if not force_league and user_team_id and team_id and team_id != user_team_id:
        return
    day, iso, _ = _u_current_meta(session)
    event_id = str(event.get("id") or f"uve_{uuid.uuid4().hex[:10]}")
    notif_id = f"universe_notif:{event_id}"
    if not any(str((row.get("id") if isinstance(row, dict) else row) or "") == notif_id for row in (session.notifications or [])):
        text = str(event.get("summary") or event.get("description") or "").strip()
        who = str(event.get("player_name") or "").strip()
        if who and who.split(" ")[-1].lower() not in text.lower():
            text = f"{who}: {text}"
        if len(text) > 280:
            # Cut on a word, not mid-number ("... 16:31 a night, +9; Trust").
            text = text[:279].rsplit(" ", 1)[0].rstrip(",;:·-") + "…"
        session.notifications.append(
            {
                "id": notif_id,
                "type": "breaking_news" if presentation_level >= 4 else "player_meeting" if event.get("requires_action") else "storyline",
                "priority": "CRITICAL" if presentation_level >= 4 else "HIGH" if presentation_level >= 2 else "MEDIUM",
                "title": str(event.get("notification_title") or event.get("headline") or event.get("title") or "Franchise update")[:110],
                "text": text,
                "date": iso or day,
                "calendar_day": day,
                "calendar_iso": iso,
                "team_id": team_id,
                "player_id": str(event.get("player_id") or event.get("actor_id") or ""),
                "source": "storyline_universe_v3",
                "presentation_level": int(presentation_level),
                "storyline_id": event.get("storyline_id"),
                "interaction_id": event.get("interaction_id") or event.get("id") if event.get("requires_action") else None,
            }
        )
        session.notifications = session.notifications[-180:]
    if presentation_level < 3:
        return
    popup_id = f"universe_popup:{event_id}"
    if any(str(row.get("id") or "") == popup_id for row in session.pending_ui_popups):
        return
    session.pending_ui_popups.append(
        {
            "id": popup_id,
            "kind": "breaking_news" if presentation_level >= 4 else "player_meeting",
            "blocking": presentation_level >= 4,
            "severity": "catastrophic" if str(event.get("event_tier")) == "catastrophic" else "major" if presentation_level >= 4 else "significant",
            "title": str(event.get("popup_title") or event.get("notification_title") or ("BREAKING NEWS" if presentation_level >= 4 else "PLAYER MEETING")),
            "headline": str(event.get("headline") or event.get("title") or "Franchise update"),
            "summary": str(event.get("summary") or event.get("description") or ""),
            "description": str(event.get("summary") or event.get("description") or ""),
            "team_id": team_id,
            "player_id": str(event.get("player_id") or event.get("actor_id") or ""),
            "player_name": str(event.get("player_name") or ""),
            "calendar_day": day,
            "calendar_iso": iso,
            "presentation_level": int(presentation_level),
            "requires_decision": bool(event.get("requires_action")),
            "interaction_id": event.get("interaction_id") or (event.get("id") if event.get("requires_action") else None),
            "storyline_id": event.get("storyline_id"),
            "choices": list(event.get("choices") or []),
            "effect_summary": str(event.get("effect_summary") or ""),
            "impact_lines": list(event.get("impact_lines") or []),
            "impact_reason": str(event.get("impact_reason") or ""),
            "overall_before": event.get("overall_before"),
            "overall_after": event.get("overall_after"),
            "overall_delta": event.get("overall_delta"),
            "base_overall": event.get("base_overall"),
            "effective_overall": event.get("effective_overall"),
            "cause_type": event.get("cause_type"),
            "is_user_team": True,
        }
    )
    session.pending_ui_popups = session.pending_ui_popups[-30:]


def _u_record_storyline(session: Any, *, event: Dict[str, Any], headline: str, summary: str, cause_type: str, category: str, heat: int, public: bool = True) -> Optional[Dict[str, Any]]:
    """V3 storyline writer: event tier controls severity; heat only controls media attention."""
    record_private = bool(event.get("record_private_storyline"))
    if not public and not record_private:
        return None
    day, iso, _ = _u_current_meta(session)
    participants = list(event.get("participants") or [])
    player_id = str(participants[0] if participants else event.get("player_id") or "")
    entities = getattr(session, "universe_players", None) or {}
    entity = entities.get(player_id) or {}
    team_id = str(event.get("team_id") or entity.get("team_id") or "")
    event_id = str(event.get("id") or f"uve_{uuid.uuid4().hex[:10]}")
    try:
        cause_event_id = record_decision_event(
            session,
            {
                "event_type": cause_type,
                "team_id": team_id,
                "player_id": player_id,
                "player_name": entity.get("player_name") or event.get("player_name"),
                "calendar_day": day,
                "calendar_iso": iso,
                "universe_event_id": event_id,
                "event_tier": event.get("event_tier"),
            },
        )
    except Exception:
        cause_event_id = event_id
    tier = str(event.get("event_tier") or "minor").lower()
    severity_map = {"ambient": "minor", "minor": "minor", "developing": "mid", "major": "major", "catastrophic": "crisis"}
    priority_map = {"ambient": "LOW", "minor": "MEDIUM", "developing": "HIGH", "major": "HIGH", "catastrophic": "CRITICAL"}
    tone = str(event.get("tone") or "")
    if not tone:
        tone = "negative" if cause_type in (
            "TEAMMATE_CONFLICT", "TEAMMATE_FIGHT", "PLAYER_REPORTER_ALTERCATION", "PROMISE_BROKEN",
            "LOW_CHARACTER_GAME_IMPACT", "PLAYER_ARRESTED", "LEAGUE_SUSPENSION", "PLAYER_BANNED",
            "MAJOR_PUBLIC_ALTERCATION", "GAMBLING_VIOLATION", "PLAYER_DEATH", "UNDER_TABLE_PAYMENTS",
            "CAP_CIRCUMVENTION", "ILLEGAL_TEAM_WORKOUTS", "EXECUTIVE_MISCONDUCT", "TRADE_DEMAND"
        ) else "positive" if cause_type in ("HIGH_CHARACTER_IMPACT", "PROMISE_KEPT", "COMMUNITY_MOMENT", "POSITIVE_LIFE_EVENT") else "neutral"
    visibility = str(event.get("visibility") or ("public" if public else "team_only"))
    knowledge_type = str(event.get("knowledge_type") or ("fact" if cause_type in _FACT_CAUSE_TYPES else "claim" if cause_type in _CLAIM_CAUSE_TYPES else "report"))
    public_level = str(event.get("public_knowledge_level") or ("confirmed" if visibility == "public" and knowledge_type == "fact" else "widely_reported" if visibility == "public" else "private"))
    heat_val = int(heat)
    utid = str(getattr(session, "user_team_id") or "")
    if team_id and team_id == utid:
        heat_val += 18
    if cause_type in (
        "HAT_TRICK",
        "TEAMMATE_FIGHT",
        "PLAYER_REPORTER_ALTERCATION",
        "TRADE_DEMAND",
        "PLAYER_ARRESTED",
        "LEAGUE_SUSPENSION",
    ):
        heat_val += 14
    if _is_routine_wire_trade({"headline": headline, "team_id": team_id}, utid):
        heat_val = min(heat_val, 48)
    heat_val = int(_u_clip(heat_val, 5, 100))
    row = {
        "id": f"story_{uuid.uuid4().hex[:12]}",
        "storyline_id": "",
        "type": str(event.get("kind") or category),
        "category": category,
        "cause_type": cause_type,
        "cause_event_id": cause_event_id,
        "universe_event_id": event_id,
        "team_id": team_id,
        "team_name": _team_display(session, team_id) if team_id else "League",
        "player_id": player_id,
        "player_name": entity.get("player_name") or event.get("player_name") or "",
        "related_player_ids": participants,
        "headline": headline,
        "title": headline,
        "summary": summary,
        "short_summary": summary[:180],
        "description": summary,
        "tone": tone,
        "priority": priority_map.get(tier, "MEDIUM"),
        "severity": severity_map.get(tier, "minor"),
        "event_tier": tier,
        "mechanical_severity": int(event.get("mechanical_severity") or 10),
        "visibility": visibility,
        "heat": heat_val,
        "credibility": int(event.get("credibility") or 90),
        "calendar_day": day,
        "calendar_iso": iso,
        "date": iso or day,
        "source": "storyline_universe_v3",
        "effects": dict(event.get("effects") or {}),
        "stable_key": str(event.get("stable_key") or ""),
        "knowledge_type": knowledge_type,
        "public_knowledge_level": public_level,
        "source_label": event.get("source_label") or "",
        "reporter_name": event.get("reporter_name") or "",
        "outlet_name": event.get("outlet_name") or "",
        "evidence": dict(event.get("evidence") or {}),
        "personality_tags": list(entity.get("personality_tags") or []),
        "top_concerns": list(entity.get("top_concerns") or []),
        "trusts": dict(entity.get("trusts") or {}),
        **lane_flags(
            classify_story_lane(
                cause_type=cause_type,
                category=category,
                knowledge_type=knowledge_type,
                public_level=public_level,
                heat=heat,
                legal_status=str(event.get("legal_status") or ""),
                incident_family=str(event.get("incident_family") or ""),
            )
        ),
    }
    for key in (
        "overall_before",
        "overall_after",
        "overall_delta",
        "base_overall",
        "effective_overall",
        "effect_summary",
        "impact_reason",
        "impact_lines",
        "readiness_delta",
        "effect_lines",
        "effect_days",
    ):
        if event.get(key) is not None:
            row[key] = event.get(key)
    if not row.get("effect_summary") and event.get("resolution", {}).get("readiness"):
        try:
            row["effect_summary"] = _summarize_meeting_receipts(dict(event.get("resolution") or {})).get("effect_summary")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    trigger_context = event.get("trigger_context")
    if isinstance(trigger_context, dict) and trigger_context:
        row["trigger_context"] = trigger_context
        row["trigger_reason"] = str(event.get("trigger_reason") or trigger_context.get("reason_text") or "")
        row["trigger_reasons"] = list(event.get("trigger_reasons") or trigger_context.get("reason_lines") or [])
    row["storyline_id"] = row["id"]
    brk = _breaking_news_signal(row, utid)
    if brk:
        row["breaking_level"] = brk
    before = len(getattr(session, "storyline_events", None) or [])
    try:
        from app.sim_engine.franchise.state import _record_storyline  # noqa: WPS433
        _record_storyline(session, row)
    except (ImportError, ModuleNotFoundError):
        from app.sim_engine.franchise.storyline_copy import claim_league_story_slot  # noqa: WPS433

        if public and not claim_league_story_slot(session, row, user_club=bool(utid and team_id == utid)):
            return None
        enriched = settle_story_effects(_UNIVERSE_LEGACY_ENRICH(session, row))
        existing = list(getattr(session, "storyline_events", None) or [])
        existing.append(enriched)
        session.storyline_events = _trim_storyline_events(
            existing, protect_team_id=str(getattr(session, "user_team_id", "") or "")
        )
    if len(getattr(session, "storyline_events", None) or []) <= before:
        return None
    return row


def _u_life_event_allowed(entity: Dict[str, Any], spec: Dict[str, Any]) -> bool:
    life = entity.get("life") or {}
    relationship = str(life.get("relationship_status") or "single")
    dependents = int(life.get("dependents", 0) or 0)
    if spec.get("requires_partnered") and relationship == "single":
        return False
    if spec.get("requires_dependents") and dependents <= 0:
        return False
    return True


def _u_generate_minor_life_events(session: Any, rng: random.Random, days: int = 1) -> int:
    """Generate diverse small positive/negative off-ice events with subtle real sim effects.

    ``days`` is how many calendar days this roll stands for: bulk sims run the director
    once per several days, so the daily chance is compounded over the span."""
    user_team_id = str(getattr(session, "user_team_id", "") or "")
    entities = getattr(session, "universe_players", None) or {}
    bulk_burst = bool(getattr(session, "_bulk_narrative_life_burst", False))
    created = 0
    day, iso, _ = _u_current_meta(session)
    if bulk_burst and user_team_id:
        teams = [(user_team_id, (getattr(session, "team_by_id", None) or {}).get(user_team_id))]
        teams = [t for t in teams if t[1] is not None]
    else:
        teams = list((getattr(session, "team_by_id", None) or {}).items())
        teams.sort(key=lambda item: 0 if str(item[0]) == user_team_id else 1)
    for team_id_raw, team in teams:
        team_id = str(team_id_raw)
        for player in list(getattr(team, "roster", None) or []):
            player_id = str(getattr(player, "id", "") or "")
            entity = entities.get(player_id)
            if not entity or getattr(player, "retired", False):
                continue
            life = entity.get("life") or {}
            last = int(life.get("last_minor_event_day", -999) or -999)
            vol = float((entity.get("personality") or {}).get("volatility", 50))
            # Life beats are seasoning, not the meal: ~1 user-team beat every 2-3 days.
            # Life stories (services/life_stories) carry the drama now; these stay in the background.
            cooldown = 6 if bulk_burst else (10 if vol >= 62 else 15)
            if 0 <= day - last < cooldown:
                continue
            if bulk_burst and team_id != user_team_id:
                continue
            if bulk_burst:
                chance = 0.22
            else:
                chance = (0.04 if team_id == user_team_id else 0.03) * (0.75 + vol / 100.0)
                span = max(1, min(int(days), day - last if last > -999 else int(days)))
                if span > 1:
                    chance = 1.0 - (1.0 - chance) ** span
            if rng.random() > chance:
                continue
            positive = rng.random() < 0.52
            from app.sim_engine.franchise.storyline_procedural import evaluate_life_event_rules  # noqa: WPS433

            spec = evaluate_life_event_rules(entity, rng, positive=positive)
            if not spec:
                continue
            # The same beat for the same player within a month read as a broken
            # record ("Tanev's living situation is unsettled" three times).
            recent_rules = dict(life.get("recent_life_rules") or {})
            if day - int(recent_rules.get(str(spec.get("rule_id") or spec["id"]), -999) or -999) < 30:
                continue
            recent_rules[str(spec.get("rule_id") or spec["id"])] = day
            life["recent_life_rules"] = {k: v for k, v in recent_rules.items() if day - int(v) < 60}
            entity["life"] = life
            event_id = f"life_{spec['id']}_{player_id}_{day}"
            _u_mutate_life_from_event(entity, spec, rng, day)
            leave_cfg = spec.get("leave") if isinstance(spec.get("leave"), dict) else None
            if leave_cfg and rng.random() < float(leave_cfg.get("chance") or 0):
                _u_set_player_leave(
                    session,
                    player_id,
                    leave_type=str(leave_cfg.get("type") or "personal_leave"),
                    days_min=int(leave_cfg.get("days_min") or 2),
                    days_max=int(leave_cfg.get("days_max") or 5),
                    reason_public=str(leave_cfg.get("reason_public") or "Unavailable — Personal Leave"),
                    rng=rng,
                )
            # 2.6x made random off-ice beats the biggest morale driver on the roster.
            from app.sim_engine.franchise.storyline_procedural import LIFE_EVENT_DAYS_MULT, LIFE_EVENT_DRAMA  # noqa: WPS433

            drama = LIFE_EVENT_DRAMA
            for field, delta in (spec.get("profile") or {}).items():
                _u_apply_profile_delta(entity, str(field), float(delta) * drama)
            char_delta = float(spec.get("character", 0) or 0)
            if char_delta:
                _u_apply_profile_delta(entity, "state.character_modifier", char_delta * drama)
            readiness = _u_apply_readiness_modifier(
                session,
                player_id,
                source_id=event_id,
                ovr_delta=float(spec.get("ovr", 0) or 0) * drama,
                days=max(3, int(round(int(spec.get("days", 3) or 3) * LIFE_EVENT_DAYS_MULT))),
                reason=str(spec.get("summary") or spec.get("headline") or "Minor life event"),
                stat_modifiers={str(k): float(v) * drama for k, v in (spec.get("attrs") or {}).items()},
            )
            potential_receipt = None
            if positive and int(entity.get("age", 30) or 30) <= 25 and rng.random() < float(spec.get("potential_chance", 0) or 0):
                potential_receipt = _u_apply_potential_change(
                    session,
                    player_id,
                    float(spec.get("potential", 0) or 0),
                    event_id,
                    str(spec.get("summary") or "Positive stability/development event"),
                )
            life["last_minor_event_day"] = day
            history = list(life.get("minor_event_history") or [])
            history.append({"id": event_id, "event_type": spec["id"], "positive": positive, "calendar_day": day, "calendar_iso": iso})
            life["minor_event_history"] = history[-30:]
            entity["life"] = life
            headline = str(spec.get("headline") or "")
            summary = str(spec.get("summary") or "")
            public = bool(positive and float(spec.get("public_chance", 0) or 0) > 0 and rng.random() < float(spec.get("public_chance", 0) or 0))
            if positive and not public and float(spec.get("public_chance", 0) or 0) <= 0:
                public = rng.random() < 0.35
            if not positive:
                public = True
            # Other clubs' depth players' home lives aren't news. Stars' are.
            if public and team_id != user_team_id and float(entity.get("overall") or 0) < 84:
                public = False
            trigger_context = dict(spec.get("trigger_context") or {})
            event = {
                "id": event_id,
                "kind": spec["id"],
                "team_id": team_id,
                "player_id": player_id,
                "player_name": entity.get("player_name"),
                "participants": [player_id],
                "headline": headline,
                "summary": summary,
                "tone": "positive" if positive else "negative",
                "event_tier": "minor",
                "mechanical_severity": 10 if positive else 12,
                "visibility": "public" if public else "team_only",
                "knowledge_type": "fact",
                "record_private_storyline": team_id == user_team_id,
                "evidence": {"readiness": readiness, "potential": potential_receipt},
                # Real applied deltas as data; the summary stays prose.
                "effect_lines": list(spec.get("effect_lines") or []),
                "effect_days": int(spec.get("effect_days") or 0),
                "effect_summary": str(spec.get("effect_summary") or ""),
                "trigger_context": trigger_context,
                "trigger_reason": trigger_context.get("reason_text"),
                "trigger_reasons": list(trigger_context.get("reason_lines") or []),
            }
            _u_append_event(session, {**event, "calendar_day": day, "calendar_iso": iso})
            _u_add_memory(entity, kind=spec["id"], summary=summary, day=day, iso=iso, emotional_delta=2.0 if positive else -2.0, public=public)
            storyline = _u_record_storyline(
                session,
                event=event,
                headline=headline,
                summary=summary,
                cause_type="POSITIVE_LIFE_EVENT" if positive else "MINOR_LIFE_EVENT",
                category="personal_life",
                heat=int(spec.get("heat", 10) or 10),
                public=public,
            )
            if storyline:
                event["storyline_id"] = storyline.get("storyline_id")
            if team_id == user_team_id:
                _u_notify_user_event(session, event, presentation_level=1)
            created += 1
            if created >= (72 if bulk_burst else 36):
                return created
    return created


PLAYER_MEETING_REQUEST_COOLDOWN_DAYS = 12
PLAYER_MEETING_REQUEST_POOL_SIZE = 5


def _u_pending_meeting_actor_ids(session: Any, team_id: str) -> set:
    return {
        str(row.get("actor_id") or row.get("player_id") or "")
        for row in (getattr(session, "universe_interaction_queue", None) or [])
        if str(row.get("status") or "") == "pending" and str(row.get("team_id") or "") == str(team_id)
    }


def _u_player_in_contract_year(session: Any, player_id: str) -> bool:
    player = _player_from_roster(session, str(player_id))
    if player is None:
        return False
    try:
        return bool(_gm_contract_info(player).get("expiring"))
    except Exception:
        return False


def _u_player_in_user_org(session: Any, player_id: str) -> bool:
    """Only current organization players (user NHL + AHL) can be in a meeting (D3)."""
    pid = str(player_id or "")
    if not pid:
        return False
    return any(row[0] == pid for row in _gm_user_org_players(session))


def _u_purge_stale_meetings(session: Any) -> int:
    """Drop queued/active meetings for players who left the organization
    (traded, released, walked in free agency, retired) and contract-year asks from
    players who have since signed long-term."""
    utid = str(getattr(session, "user_team_id", "") or "")
    org = {row[0] for row in _gm_user_org_players(session)}
    if not org:
        return 0
    n = 0
    for r in list(getattr(session, "universe_interaction_queue", None) or []):
        if str(r.get("status") or "") != "pending" or str(r.get("team_id") or "") != utid:
            continue
        actor = str(r.get("actor_id") or r.get("player_id") or "")
        target = str(r.get("target_id") or "")
        ents = getattr(session, "universe_players", None) or {}
        # Targets can be reporters; only a teammate target has to still be with us.
        target_gone = bool(target) and target in ents and target not in org
        if (actor and actor not in org) or target_gone:
            r["status"] = "withdrawn"
            r["withdrawn_reason"] = "left_organization"
            n += 1
            continue
        if str(r.get("kind") or "") == "contract_clarity" and actor and not _u_player_in_contract_year(session, actor):
            r["status"] = "withdrawn"
            r["withdrawn_reason"] = "signed_long_term"
            n += 1
    active = getattr(session, "gm_active_meetings", None)
    if isinstance(active, dict):
        for mid, m in list(active.items()):
            if isinstance(m, dict) and str(m.get("player_id") or "") and str(m.get("player_id")) not in org:
                active.pop(mid, None)
                n += 1
    return n


def _u_player_can_request_meeting(session: Any, player_id: str, day: int) -> bool:
    """Block repeat meeting requests from the same player too frequently."""
    pid = str(player_id or "").strip()
    if not pid:
        return False
    entity = (getattr(session, "universe_players", None) or {}).get(pid) or {}
    if int(entity.get("meeting_attention_cleared_until_day") or 0) > int(day):
        return False
    last_request = int(entity.get("last_player_meeting_request_day") or 0)
    if last_request and int(day) - last_request < PLAYER_MEETING_REQUEST_COOLDOWN_DAYS:
        return False
    last_resolved = int(entity.get("last_gm_meeting_resolved_day") or 0)
    if last_resolved and int(day) - last_resolved < PLAYER_MEETING_REQUEST_COOLDOWN_DAYS:
        return False
    return True


def _u_pick_weighted_meeting_candidate(
    candidates: List[Tuple[float, str, str, str]],
    rng: random.Random,
    *,
    pool_size: int = PLAYER_MEETING_REQUEST_POOL_SIZE,
) -> Optional[Tuple[float, str, str, str]]:
    """Rotate meeting requests instead of always picking the highest-scored player."""
    if not candidates:
        return None
    pool = list(candidates[: max(1, int(pool_size))])
    weights = [max(1.0, float(row[0])) for row in pool]
    return rng.choices(pool, weights=weights, k=1)[0]


def _u_deployment_role_sat(session: Any, player_id: str, team_id: str, fallback: float) -> float:
    """Role satisfaction from what actually happens on the ice (real TOI vs the minutes his
    depth-chart standing has earned). The stored universe value drifted on its own, so a
    22-minute first-line centre could still 'ask for more ice time'."""
    try:
        from app.sim_engine.franchise.trade_stability_engine import infer_role_satisfaction_from_deployment

        player = _player_from_roster(session, player_id)
        team = (getattr(session, "team_by_id", None) or {}).get(str(team_id))
        if player is None or team is None:
            return float(fallback)
        if not any(p is player for p in list(getattr(team, "roster", None) or [])):
            return float(fallback)  # minors / not on the NHL roster — no NHL deployment to read
        val = infer_role_satisfaction_from_deployment(player, team, session)
        return float(val) if val is not None else float(fallback)
    except Exception:
        return float(fallback)


def _u_sync_role_from_deployment(session: Any, player_id: str, team_id: str, entity: Dict[str, Any]) -> float:
    """Write the deployment-based role satisfaction back into the entity so every screen agrees."""
    try:
        from app.sim_engine.franchise.role_acceptance import scratch_tolerance

        player = _player_from_roster(session, player_id)
        team = (getattr(session, "team_by_id", None) or {}).get(str(team_id))
        if player is not None and team is not None:
            scratch_tolerance(player, team, session, entity=entity)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    state = entity.setdefault("state", {}) if isinstance(entity, dict) else {}
    real = _u_deployment_role_sat(session, player_id, team_id, float(state.get("role_satisfaction", 60) or 60))
    if isinstance(state, dict):
        state["role_satisfaction"] = round(real, 1)
    return real


def _u_interaction_candidates(session: Any, team_id: str, rng: random.Random) -> List[Tuple[float, str, str, str]]:
    """V3 candidate list with specific role/contract/development meeting families."""
    day, _, _ = _u_current_meta(session)
    entities = getattr(session, "universe_players", None) or {}
    room = _u_rebuild_locker_room(session, team_id)
    player_ids = [str(getattr(p, "id", "") or "") for p in _u_team_players(session, team_id)]
    user_team_id = str(getattr(session, "user_team_id", "") or "")
    is_user_team = str(team_id) == user_team_id
    pending_actors = _u_pending_meeting_actor_ids(session, team_id) if is_user_team else set()
    candidates: List[Tuple[float, str, str, str]] = []
    for player_id in player_ids:
        if is_user_team and player_id in pending_actors:
            continue
        if is_user_team and not _u_player_can_request_meeting(session, player_id, day):
            continue
        entity = entities.get(player_id) or {}
        state = entity.get("state") or {}
        personality = entity.get("personality") or {}
        concerns = entity.get("concerns") or {}
        niches = _u_niche_ids(entity)
        role_sat = _u_sync_role_from_deployment(session, player_id, team_id, entity) if entity else float(state.get("role_satisfaction", 60))
        pos = str(entity.get("position") or "F").upper()
        _ambition = float(personality.get("ambition", 50))
        _age = int(entity.get("age", 28) or 28)
        demand = _st_roles.request_for(session, player_id) if pos != "G" else ""
        if demand:
            candidates.append((92 + _st_roles.pressure(session, player_id), f"request_{demand}_time", player_id, ""))
        elif role_sat < 45:
            kind = "request_starting_role" if pos == "G" else "request_more_ice"
            candidates.append((80 - role_sat + _ambition * 0.24, kind, player_id, ""))
        elif role_sat < 58 and _age >= 25 and _ambition >= 62:
            # Not angry, but an ambitious veteran on fewer minutes than he thinks he's
            # earned knocks on the door before it becomes a problem. Role satisfaction
            # rarely goes under 45 on a sensible lineup, so this was a dead branch before.
            kind = "request_starting_role" if pos == "G" else "request_more_ice"
            candidates.append((60 + (58 - role_sat) * 1.4 + (_ambition - 62) * 0.25, kind, player_id, ""))
        contract = concerns.get("contract") or {}
        # Contract / free-agency talk only from players in the final year of a deal
        # with no extension signed: a guy locked up long-term has nothing to ask (D2).
        if (
            float(contract.get("satisfaction", 60)) < 38
            and float(contract.get("importance", 50)) >= 58
            and _u_player_in_contract_year(session, player_id)
        ):
            candidates.append((72 - float(contract.get("satisfaction", 60)) + float(personality.get("money_focus", 45)) * 0.20, "contract_clarity", player_id, ""))
        elif (
            is_user_team
            and _u_player_in_contract_year(session, player_id)
            and float(entity.get("overall", 0) or 0) >= 80
            and int(day) >= 60
        ):
            # A good player in the last year of his deal wants to know where he stands.
            candidates.append((56 + (float(entity.get("overall", 80) or 80) - 80) * 0.9 + float(personality.get("money_focus", 45)) * 0.08, "contract_clarity", player_id, ""))
        winning = concerns.get("winning") or {}
        # Winning satisfaction is 25 + 70 × points%: a .390 club sits near 52. The old bar
        # (34) needed a sub-.130 team, so this meeting never happened.
        if float(winning.get("satisfaction", 60)) < 52 and float(personality.get("competitiveness", 50)) >= 62:
            candidates.append((58 + (52 - float(winning.get("satisfaction", 60))) * 1.2 + float(personality.get("competitiveness", 50)) * 0.12, "winning_concern_meeting", player_id, ""))
        development = concerns.get("development") or {}
        if int(entity.get("age", 30) or 30) <= 24 and float(development.get("satisfaction", 60)) < 52:
            candidates.append((60 + (52 - float(development.get("satisfaction", 60))) * 1.3 + float(personality.get("ambition", 50)) * 0.10, "development_meeting", player_id, ""))
        if float(state.get("personal_stress", 25)) > 58:
            candidates.append((float(state.get("personal_stress", 25)) + 8, "personal_check_in", player_id, ""))
        char = _u_player_story_character(session, player_id, entity)
        vol = float(personality.get("volatility", 40))
        media_savvy = float(personality.get("media_savvy", 50))
        if (
            char < 68
            and int(day) - int(getattr(session, "_last_reporter_clash_day", -99) or -99) not in range(0, LEAGUE_REPORTER_CLASH_GAP_DAYS)
            and _u_player_conflict_story_allowed(entity, day, cooldown_days=REPORTER_CONFRONTATION_COOLDOWN_DAYS)
        ):
            reporter = _u_pick_reporter_for_player_confrontation(session, player_id, personality, rng, team_id=team_id)
            reporter_rel = _u_reporter_relationship(session, str(reporter["id"]), player_id)
            media_score = (
                float(state.get("media_stress", 25))
                + float(reporter_rel.get("friction", 20)) * 0.45
                + max(0.0, vol - 45.0) * 0.38
                + max(0.0, 58.0 - char) * 0.32
                - max(0.0, media_savvy - 62.0) * 0.28
            )
            if char >= 58:
                media_score -= (char - 58.0) * 0.85
            if media_score > 84 and vol >= 52 and char < 62:
                kind = (
                    "reporter_altercation"
                    if media_score > 122 and vol > 78 and char < 48 and rng.random() < 0.12
                    else "reporter_confrontation"
                )
                candidates.append((media_score, kind, player_id, ""))
        if float(entity.get("overall", 99)) < 80 and float(entity.get("room_value", 0)) >= 72:
            candidates.append((float(entity.get("room_value", 0)) - 8, "unheralded_leader", player_id, ""))
        if "mentor" in niches or "glue_guy" in niches or "peacemaker" in niches:
            # One rookie was getting "mentored" by every veteran all season: the
            # pick was always the youngest player. Skip anyone mentored in the last
            # 30 days and choose among the young players who could use it.
            possible_targets = [
                pid for pid in player_ids
                if pid != player_id
                and day - int((entities.get(pid) or {}).get("_last_mentored_day", -999) or -999) >= 30
            ]
            if possible_targets:
                _young = sorted(
                    possible_targets,
                    key=lambda pid: float((entities.get(pid) or {}).get("age", 27)) + float(((entities.get(pid) or {}).get("state") or {}).get("confidence", 55)) * 0.08,
                )[:3]
                target_id = rng.choice(_young)
                target = entities.get(target_id) or {}
                if "mentor" in niches and int(target.get("age", 30)) <= 24:
                    candidates.append((58 + max(0, 52 - float((target.get("state") or {}).get("confidence", 55))), "mentor_session", player_id, target_id))
                if ("glue_guy" in niches or "peacemaker" in niches) and float((room.get("culture") or {}).get("tension", 30)) >= 44:
                    candidates.append((62 + float((room.get("culture") or {}).get("tension", 30)) * 0.35, "glue_intervention", player_id, target_id))
    for rel in (room.get("relationships") or {}).values():
        ids = list(rel.get("player_ids") or [])
        if len(ids) != 2 or any(pid not in entities for pid in ids):
            continue
        if is_user_team and any(pid in pending_actors or not _u_player_can_request_meeting(session, pid, day) for pid in ids):
            continue
        a = entities[ids[0]]
        b = entities[ids[1]]
        if not _u_player_conflict_story_allowed(a, day) or not _u_player_conflict_story_allowed(b, day):
            continue
        if not _u_pair_conflict_story_allowed(rel, day):
            continue
        tension = float(rel.get("tension", 0))
        volatility = (float((a.get("personality") or {}).get("volatility", 40)) + float((b.get("personality") or {}).get("volatility", 40))) / 2
        char_a = _u_player_story_character(session, ids[0], a)
        char_b = _u_player_story_character(session, ids[1], b)
        character_floor = min(char_a, char_b)
        niches_a = set(_u_niche_ids(a))
        niches_b = set(_u_niche_ids(b))
        disruptive = bool(
            niches_a & {"agitator", "volatile_competitor", "self_first"}
            or niches_b & {"agitator", "volatile_competitor", "self_first"}
        )
        peacemaker_present = bool(niches_a & {"peacemaker", "glue_guy"} or niches_b & {"peacemaker", "glue_guy"})
        if peacemaker_present and tension < 78:
            continue
        if tension >= 68 and (character_floor < 50 or (disruptive and character_floor < 58)):
            fight_ok = (
                disruptive
                and tension >= 84
                and volatility >= 74
                and character_floor < 46
                and rng.random() < 0.18
            )
            kind = "teammate_fight" if fight_ok else "blame_game"
            score = tension + volatility * 0.35 + max(0.0, 52.0 - character_floor) * 0.45
            if disruptive:
                score += 6.0
            candidates.append((score, kind, ids[0], ids[1]))
    candidates.sort(key=lambda row: (-row[0], row[1], row[2]))
    if is_user_team:
        # Media friction scores are unbounded and were drowning out every real player
        # concern (role, contract, development). Keep the two loudest, capped.
        media_kinds = ("reporter_confrontation", "reporter_altercation")
        kept_media = 0
        trimmed: List[Tuple[float, str, str, str]] = []
        for row in candidates:
            if row[1] in media_kinds:
                if kept_media >= 2:
                    continue
                kept_media += 1
                row = (min(float(row[0]), 88.0), row[1], row[2], row[3])
            trimmed.append(row)
        candidates = sorted(trimmed, key=lambda row: (-row[0], row[1], row[2]))
    return candidates


def _u_make_extended_interaction(session: Any, team_id: str, kind: str, actor_id: str, target_id: str, rng: random.Random, score: float) -> Dict[str, Any]:
    """Build new specific meeting types; fall back to the existing V2 scene builder."""
    if kind not in {"request_more_ice", "request_pp_time", "request_pk_time", "request_starting_role", "contract_clarity", "winning_concern_meeting", "development_meeting"}:
        return _u_make_interaction(session, team_id, kind, actor_id, target_id, rng, score)
    entity = (getattr(session, "universe_players", None) or {}).get(actor_id) or {}
    name = str(entity.get("player_name") or "Player")
    day, iso, _ = _u_current_meta(session)
    interaction = {
        "id": f"int_{uuid.uuid4().hex[:12]}",
        "kind": kind,
        "team_id": str(team_id),
        "participants": [actor_id],
        "actor_id": actor_id,
        "target_id": "",
        "player_id": actor_id,
        "player_name": name,
        "calendar_day": day,
        "calendar_iso": iso,
        "expires_day": day + 3,
        "status": "pending",
        "score": round(score, 2),
        "requires_action": str(team_id) == str(getattr(session, "user_team_id", "") or ""),
        "private": True,
        "stakes": "high",
        "dialogue": [],
        "choices": [],
        "default_choice_id": "honest",
        "event_tier": "minor",
        "notification_title": "PLAYER MEETING REQUEST",
    }
    if kind == "request_more_ice":
        interaction.update({
            "title": f"{name} asks for more ice time",
            "summary": f"{name} thinks he has earned more minutes, and he wants a straight answer from you.",
            "dialogue": [{"speaker": name, "text": "I want more responsibility. If you think I haven't earned it, tell me exactly what I need to do."}],
            "choices": [
                _u_choice("honest", "Give an honest assessment", "Explain the current role and what must improve.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.focus": 2}}, "readiness_changes": [{"who": "actor", "ovr_delta": 0.25, "days": 5, "reason": "Clear role expectations", "stats": {"toi_readiness": 0.02}}], "public": False}),
                _u_choice("promise", "Promise a bigger opportunity", "Morale jumps now, but the promise must be delivered.", {"profile_changes": {"actor": {"state.morale": 5, "state.confidence": 3, "state.gm_trust": 4}}, "promise": {"type": "role_opportunity", "player_id": actor_id, "due_games": 5, "description": "Increased even-strength usage.", "success_readiness": 0.6, "failure_readiness": -2.5}, "relationship": {"trust": 4}, "public": False}),
                _u_choice("decline", "Tell him the role is earned", "Push back without offering a timetable.", {"profile_changes": {"actor": {"state.gm_trust": -6, "state.morale": -5, "state.focus": 2}}, "readiness_changes": [{"who": "actor", "ovr_delta": -1.0, "days": 10, "reason": "Frustration after role meeting", "stats": {"offensive_awareness": -0.35}}], "public": False}),
            ],
        })
    elif kind in ("request_pp_time", "request_pk_time"):
        key = kind.split("_")[1]
        role = _st_roles.book(session).get(actor_id, {}).get("roles", {}).get(key, {})
        rank = role.get("expected") or 2
        unit = f"{'first' if rank == 1 else 'second'} {'power play' if key == 'pp' else 'penalty kill'}"
        seconds = 60 if rank == 1 else 30
        interaction.update({
            "title": f"{name} wants time on the {unit}",
            "summary": role.get("reason") or f"{name} wants a larger special-teams role.",
            "dialogue": [{"speaker": name, "text": f"I want a shot on the {unit}. Can you give me real minutes there?"}],
            "choices": [
                _u_choice("honest", f"Explain the {unit} decision", "Set expectations without making a promise.", {"profile_changes": {"actor": {"state.gm_trust": 3, "state.focus": 2}}, "public": False}),
                _u_choice("promise", f"Promise him the {unit}", f"Play {seconds} seconds in one of eight games with opportunities.", {"profile_changes": {"actor": {"state.morale": 4, "state.confidence": 2}}, "promise": {"type": _st_roles.KINDS[key] + "_opportunity", "target_unit": rank, "player_id": actor_id, "due_games": 8, "description": f"Give him {seconds} seconds on {unit} in a game.", "success_potential_delta": 0.5, "success_attribute": "offensive_awareness" if key == "pp" else "defensive_awareness", "success_attribute_delta": 0.4, "failure_readiness": -2.0}, "public": False}),
                _u_choice("decline", "Decline the request", "Keep the current units intact.", {"profile_changes": {"actor": {"state.morale": -3, "state.gm_trust": -3}}, "readiness_changes": [{"who": "actor", "ovr_delta": -0.6, "days": 7, "reason": f"{unit} role frustration", "stats": {"shot_involvement" if key == "pp" else "defensive_effort": -0.015}}], "public": False}),
            ],
        })
    elif kind == "request_starting_role":
        interaction.update({
            "title": f"{name} wants more starts",
            "summary": f"{name} believes his play warrants a larger share of the crease.",
            "dialogue": [{"speaker": name, "text": "I want the net more often. I think I've earned the chance to run with it."}],
            "choices": [
                _u_choice("honest", "Explain the goalie plan", "Give a clear workload explanation.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.focus": 2}}, "public": False}),
                _u_choice("promise", "Promise more starts", "A real opportunity can raise confidence and development.", {"profile_changes": {"actor": {"state.confidence": 4, "state.morale": 3}}, "promise": {"type": "goalie_start_opportunity", "player_id": actor_id, "due_games": 6, "description": "Give the goalie a meaningful run of starts.", "success_potential_delta": 0.35, "failure_readiness": -2.5}, "public": False}),
                _u_choice("decline", "Stay with the current starter", "The hierarchy remains unchanged.", {"profile_changes": {"actor": {"state.morale": -4, "state.gm_trust": -3}}, "readiness_changes": [{"who": "actor", "ovr_delta": -0.8, "days": 10, "reason": "Goalie role frustration", "stats": {"goalie_positioning": -0.3}}], "public": False}),
            ],
        })
    elif kind == "contract_clarity":
        interaction.update({
            "title": f"{name} wants contract clarity",
            "summary": f"{name} asks where he stands before contract uncertainty becomes a distraction.",
            "dialogue": [{"speaker": name, "text": "I don't need a number today. I need to know whether I'm part of the plan."}],
            "choices": [
                _u_choice("honest", "Be direct", "Give an honest view of the club's plans.", {"profile_changes": {"actor": {"state.gm_trust": 5, "state.focus": 2}}, "public": False}),
                _u_choice("commit", "Express commitment", "Reassure the player without promising contract terms.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.morale": 3}}, "readiness_changes": [{"who": "actor", "ovr_delta": 0.4, "days": 7, "reason": "Contract reassurance"}], "public": False}),
                _u_choice("deflect", "Avoid committing", "Keep flexibility, but uncertainty grows.", {"profile_changes": {"actor": {"state.gm_trust": -5, "state.media_stress": 2}}, "readiness_changes": [{"who": "actor", "ovr_delta": -0.65, "days": 10, "reason": "Contract uncertainty", "stats": {"focus": -0.2}}], "public": False}),
            ],
        })
    elif kind == "winning_concern_meeting":
        interaction.update({
            "title": f"{name} wants to talk about the club's direction",
            "summary": f"{name} is increasingly concerned about whether the team is positioned to compete.",
            "dialogue": [{"speaker": name, "text": "I want to win. I need to understand what we're building toward."}],
            "choices": [
                _u_choice("honest", "Explain the plan", "A concrete explanation can stabilize trust.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.focus": 2}}, "public": False}),
                _u_choice("promise_compete", "Promise to improve the roster", "Creates a meaningful management promise.", {"profile_changes": {"actor": {"state.morale": 3, "state.gm_trust": 3}}, "promise": {"type": "winning_commitment", "player_id": actor_id, "due_games": 12, "description": "Show meaningful progress toward a more competitive team.", "success_readiness": 0.75, "failure_readiness": -3.0}, "public": False}),
                _u_choice("dismiss", "Tell him to focus on playing", "The issue is pushed back onto the player.", {"profile_changes": {"actor": {"state.gm_trust": -8, "state.morale": -5, "state.belonging": -2}}, "readiness_changes": [{"who": "actor", "ovr_delta": -1.2, "days": 14, "reason": "Winning concern dismissed"}], "public": False}),
            ],
        })
    else:
        interaction.update({
            "title": f"{name} asks about his development plan",
            "summary": f"{name} wants a clearer path for his next stage of development.",
            "dialogue": [{"speaker": name, "text": "Tell me what the organization needs me to become. I want a real plan."}],
            "choices": [
                _u_choice("honest", "Set a clear development plan", "Specific expectations increase focus.", {"profile_changes": {"actor": {"state.focus": 4, "state.gm_trust": 3}}, "readiness_changes": [{"who": "actor", "ovr_delta": 0.35, "days": 8, "reason": "Clear development plan"}], "potential_changes": [{"who": "actor", "delta": 0.2, "reason": "Development plan alignment"}], "public": False}),
                _u_choice("skills_focus", "Assign focused skills work", "Target one area and build confidence through repetition.", {"profile_changes": {"actor": {"state.confidence": 3}}, "attributes": [{"who": "actor", "attribute": "offensive_awareness", "delta": 0.4, "permanent": False, "duration_games": 8, "reason": "Focused development work"}], "potential_changes": [{"who": "actor", "delta": 0.25, "reason": "Focused development opportunity"}], "public": False}),
                _u_choice("wait", "Tell him to be patient", "No change to the development plan.", {"profile_changes": {"actor": {"state.gm_trust": -2, "state.morale": -1}}, "public": False}),
            ],
        })
    return _u_attach_interaction_trigger(session, interaction, score)


def _u_apply_outcome(session: Any, interaction: Dict[str, Any], choice: Dict[str, Any]) -> Dict[str, Any]:
    """V3 outcome router: profile, relationships, stats, readiness, potential, promises and coverage."""
    outcome = dict(choice.get("outcome") or {})
    entities = getattr(session, "universe_players", None) or {}
    actor_id = str(interaction.get("actor_id") or "")
    target_id = str(interaction.get("target_id") or "")
    team_id = str(interaction.get("team_id") or "")
    kind = str(interaction.get("kind") or "")
    is_player_meeting = bool(interaction.get("requires_action")) or kind in _PLAYER_MEETING_KINDS
    if is_player_meeting and actor_id:
        meeting_entity = entities.get(actor_id) or {}
        if meeting_entity:
            personality = dict(meeting_entity.get("personality") or {})
            outcome = _scale_negative_meeting_outcome(outcome, personality)
            state = meeting_entity.get("state") or {}
            rel = meeting_entity.get("gm_relationship") or {}
            outcome = _u_trust_scale_outcome(
                outcome,
                {"gm_trust": state.get("gm_trust", rel.get("trust", 55)), "trust": rel.get("trust", state.get("gm_trust", 55))},
                personality,
            )
    day, iso, _ = _u_current_meta(session)
    receipts: Dict[str, Any] = {"profiles": [], "relationships": [], "attributes": [], "potential": [], "readiness": [], "reporter": [], "team": []}
    role_ids = {"actor": actor_id, "target": target_id}
    for role, changes in (outcome.get("profile_changes") or {}).items():
        player_id = role_ids.get(str(role), str(role))
        entity = entities.get(player_id)
        if not entity:
            continue
        for field, delta in (changes or {}).items():
            receipt = _u_apply_profile_delta(entity, str(field), float(delta))
            receipt["player_id"] = player_id
            receipts["profiles"].append(receipt)
            if str(field) == "state.morale":
                _u_push_morale_to_player(session, player_id, float(receipt.get("after") or 55))
        _u_add_memory(entity, kind=str(interaction.get("kind") or "interaction"), summary=str(interaction.get("summary") or "Team interaction"), day=day, iso=iso, emotional_delta=sum(float(v) for v in (changes or {}).values()), related_ids=[pid for pid in (actor_id, target_id) if pid and pid != player_id], public=bool(outcome.get("public")))
    if actor_id and target_id and outcome.get("relationship"):
        receipts["relationships"] = _u_change_relationship(session, team_id, actor_id, target_id, dict(outcome["relationship"]), str(interaction.get("title") or "Interaction"))
    room = _u_rebuild_locker_room(session, team_id) if team_id else {}
    culture = room.get("culture") or {}
    for field, delta in (outcome.get("team_changes") or {}).items():
        before = float(culture.get(field, 50.0) or 0.0)
        after = _u_clip(before + float(delta))
        culture[field] = after
        receipts["team"].append({"field": field, "before": before, "after": after, "delta": round(after - before, 2)})
    for change in outcome.get("attributes") or []:
        who = str(change.get("who") or "actor")
        player_id = role_ids.get(who, who)
        if player_id:
            receipts["attributes"].append(_u_apply_attribute_change(session, player_id, change, str(interaction.get("id") or "interaction")))
    for change in outcome.get("potential_changes") or []:
        who = str(change.get("who") or "actor")
        player_id = role_ids.get(who, who)
        if player_id:
            receipts["potential"].append(_u_apply_potential_change(session, player_id, float(change.get("delta") or 0), str(interaction.get("id") or "interaction"), str(change.get("reason") or "Narrative development")))
    for change in outcome.get("readiness_changes") or []:
        who = str(change.get("who") or "actor")
        player_id = role_ids.get(who, who)
        if player_id:
            receipts["readiness"].append(_u_apply_readiness_modifier(session, player_id, source_id=str(interaction.get("id") or "interaction"), ovr_delta=float(change.get("ovr_delta") or 0), days=int(change.get("days") or 5), reason=str(change.get("reason") or "Narrative readiness"), stat_modifiers=dict(change.get("stats") or {})))
    reporter_id = str(interaction.get("reporter_id") or "")
    if reporter_id and actor_id:
        rel = _u_reporter_relationship(session, reporter_id, actor_id)
        for field, delta in (outcome.get("reporter_changes") or {}).items():
            before = float(rel.get(field, 50.0) or 0.0)
            after = _u_clip(before + float(delta))
            rel[field] = after
            receipts["reporter"].append({"field": field, "before": before, "after": after, "delta": round(after - before, 2)})
        rel["interview_count"] = int(rel.get("interview_count", 0) or 0) + 1
        history = list(rel.get("history") or [])
        history.append({"interaction_id": interaction.get("id"), "choice_id": choice.get("id"), "calendar_day": day})
        rel["history"] = history[-20:]
    promise_spec = outcome.get("promise")
    if isinstance(promise_spec, dict):
        promise = create_universe_promise(session, promise_spec, actor_id, interaction.get("id"))
        if promise:
            receipts["promise_id"] = promise["id"]
    interaction["status"] = "resolved"
    interaction["resolved_day"] = day
    interaction["resolved_iso"] = iso
    interaction["selected_choice_id"] = choice.get("id")
    interaction["resolution"] = receipts
    interaction["effects"] = {"team_morale": sum(r.get("delta", 0) for r in receipts["team"] if r.get("field") in ("unity", "confidence")), "room_tension": sum(r.get("delta", 0) for r in receipts["team"] if r.get("field") == "tension")}
    cause_type = str(outcome.get("cause_type") or ("PLAYER_INTERACTION" if outcome.get("public") else ""))
    impact = _build_impact_payload_from_receipts(session, actor_id, receipts, cause_type=cause_type)
    interaction["impact"] = impact
    storyline = None
    if bool(outcome.get("public")):
        event_payload = {
            **interaction,
            "event_tier": "major" if str(interaction.get("stakes")) == "critical" else "minor",
            **{k: v for k, v in impact.items() if k not in interaction},
        }
        storyline = _u_record_storyline(
            session,
            event=event_payload,
            headline=str(interaction.get("title") or "Team interaction"),
            summary=str(interaction.get("summary") or "A team interaction became public."),
            cause_type=cause_type or "PLAYER_INTERACTION",
            category="locker_room" if "reporter" not in str(interaction.get("kind") or "") else "media",
            heat=int(outcome.get("heat") or 38),
            public=True,
        )
        if storyline:
            _u_social_burst(session, storyline, interaction, random.Random(_u_seed(interaction.get("id"), choice.get("id"))))
            _u_enqueue_story_impact_popup(session, storyline, impact, interaction=interaction)
    _u_append_event(session, {"id": interaction.get("id"), "kind": interaction.get("kind"), "team_id": team_id, "participants": interaction.get("participants"), "choice_id": choice.get("id"), "calendar_day": day, "calendar_iso": iso, "public": bool(outcome.get("public")), "receipts": receipts})
    if is_player_meeting and actor_id:
        meeting_entity = entities.get(actor_id) or {}
        if meeting_entity:
            hold_days = 8
            if isinstance(outcome.get("promise"), dict):
                hold_days = max(8, int((outcome.get("promise") or {}).get("due_games") or 8))
            _hold_meeting_mood(meeting_entity, day, hold_days)
            _u_push_confidence_to_player(session, actor_id, float((meeting_entity.get("state") or {}).get("confidence") or 55))
            _sync_gm_trust_scales(session, actor_id)
            _apply_meeting_harsh_fallout(
                session,
                meeting_entity,
                actor_id,
                team_id,
                outcome,
                dict(meeting_entity.get("personality") or {}),
                receipts,
                source_id=str(interaction.get("id") or "player_meeting"),
                is_public=bool(outcome.get("public")),
            )
    conflict_kind = str(interaction.get("kind") or "")
    if conflict_kind in ("teammate_fight", "blame_game", "reporter_confrontation", "reporter_altercation"):
        for pid in (actor_id, target_id):
            if not pid:
                continue
            ent = entities.get(pid) or {}
            if ent:
                ent["last_conflict_story_day"] = int(day)
        if actor_id and target_id and team_id:
            pair_rel = _u_relationship(session, team_id, actor_id, target_id)
            pair_rel["last_conflict_story_day"] = int(day)
    if conflict_kind in ("reporter_confrontation", "reporter_altercation"):
        session._last_reporter_clash_day = int(day)
    if storyline and conflict_kind in ("reporter_confrontation", "reporter_altercation"):
        _enqueue_storyline_followup(
            session,
            due_day=day + 1 + (abs(_stable_hash(str(interaction.get("id") or actor_id))) % 3),
            kind="reporter_response",
            team_id=team_id,
            player_id=actor_id,
            player_name=str(interaction.get("player_name") or (entities.get(actor_id) or {}).get("player_name") or "Player"),
            reporter_name=str(interaction.get("reporter_name") or ""),
            outlet=str(interaction.get("outlet_name") or ""),
            frame=str(interaction.get("reporter_frame") or ""),
        )
    return {"interaction": interaction, "receipts": receipts, "storyline": storyline}


def _u_trim_interactions(session: Any, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Cap the league-wide list without dropping the user's open requests (M8)."""
    if len(rows) <= UNIVERSE_MAX_INTERACTIONS:
        return rows
    utid = str(getattr(session, "user_team_id", "") or "")
    keep_ids = {
        id(r) for r in rows
        if str(r.get("team_id") or "") == utid and str(r.get("status") or "") == "pending"
    }
    budget = max(0, UNIVERSE_MAX_INTERACTIONS - len(keep_ids))
    others = [r for r in rows if id(r) not in keep_ids]
    tail = {id(r) for r in others[-budget:]} if budget else set()
    return [r for r in rows if id(r) in keep_ids or id(r) in tail]


def _u_queue_or_resolve(session: Any, interaction: Dict[str, Any]) -> None:
    """Queue user meetings and always surface them through the notification system."""
    day, _, _ = _u_current_meta(session)
    rows = list(getattr(session, "universe_interactions", None) or [])
    rows.append(interaction)
    session.universe_interactions = _u_trim_interactions(session, rows)
    if interaction.get("requires_action"):
        queue = list(getattr(session, "universe_interaction_queue", None) or [])
        if not any(str(row.get("id") or "") == str(interaction.get("id") or "") for row in queue):
            queue.append(interaction)
        session.universe_interaction_queue = queue[-12:]
        actor_id = str(interaction.get("actor_id") or interaction.get("player_id") or "")
        if actor_id:
            entity = (getattr(session, "universe_players", None) or {}).get(actor_id) or {}
            if entity:
                entity["last_player_meeting_request_day"] = int(day)
        # Every request to meet pops up: low and medium stakes went to the inbox only
        # (high to a banner), so most requests expired without the GM ever seeing them.
        level = 3
        _u_notify_user_event(session, {**interaction, "interaction_id": interaction.get("id"), "headline": interaction.get("title"), "notification_title": interaction.get("notification_title") or "PLAYER MEETING REQUEST"}, presentation_level=level)
        return
    choices = list(interaction.get("choices") or [])
    default_id = str(interaction.get("default_choice_id") or "")
    choice = next((row for row in choices if str(row.get("id") or "") == default_id), choices[0] if choices else None)
    if choice:
        _u_apply_outcome(session, interaction, choice)


def _u_generate_daily_interactions(session: Any, rng: random.Random) -> int:
    from app.sim_engine.franchise.trade_stability_engine import (  # noqa: WPS433
        deployment_pass_begin,
        deployment_pass_end,
    )

    # Team-level deployment facts are cached for the length of this pass only.
    deployment_pass_begin()
    try:
        return _u_generate_daily_interactions_impl(session, rng)
    finally:
        deployment_pass_end()


def _u_generate_daily_interactions_impl(session: Any, rng: random.Random) -> int:
    user_team_id = str(getattr(session, "user_team_id", "") or "")
    created = 0
    team_ids = list((getattr(session, "team_by_id", None) or {}).keys())
    if user_team_id in team_ids:
        team_ids.remove(user_team_id)
        team_ids.insert(0, user_team_id)
    _today = _u_current_meta(session)[0]
    try:
        _u_purge_stale_meetings(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    pending = len([
        row for row in (getattr(session, "universe_interaction_queue", None) or [])
        if str(row.get("status") or "") == "pending"
        and int(row.get("expires_day", _today + 1) or _today + 1) >= int(_today)
    ])
    for team_id_raw in team_ids:
        team_id = str(team_id_raw)
        is_user = team_id == user_team_id
        # Cheap gates first: building a club's candidate list is the costly part, and most
        # days a CPU club produces nothing anyway.
        if is_user and pending >= 2:
            continue
        if is_user:
            day_now, _, _ = _u_current_meta(session)
            last_req = int(getattr(session, "_last_user_meeting_request_day", -99) or -99)
            # A room doesn't line up at the GM's door every day — one real request every few days.
            if 0 <= int(day_now) - last_req < 4:
                continue
        roll = rng.uniform(0, 100)
        if roll > (60 if is_user else 28):
            continue
        candidates = _u_interaction_candidates(session, team_id, rng)
        if not candidates:
            continue
        threshold = 52 if is_user else 61
        picked = _u_pick_weighted_meeting_candidate(candidates, rng)
        if picked is None:
            continue
        score, kind, actor_id, target_id = picked
        if score + rng.uniform(-12, 12) < threshold:
            continue
        interaction = _u_make_extended_interaction(session, team_id, kind, actor_id, target_id, rng, score)
        _u_queue_or_resolve(session, interaction)
        created += 1
        if is_user:
            pending += 1
            try:
                session._last_user_meeting_request_day = int(_u_current_meta(session)[0])
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            continue
        if created >= 8:
            break
    return created


def _u_user_org_player_ids(session: Any) -> Optional[Set[str]]:
    """Player ids in the user's organization (NHL + AHL), or None when there is no user club."""
    utid = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(utid) if utid else None
    if team is None:
        return None
    ids: Set[str] = set()
    for bucket in ("roster", "ahl_roster", "injured_reserve", "scratches", "echl_roster"):
        for p in getattr(team, bucket, None) or []:
            if getattr(p, "retired", False):
                continue
            pid = str(getattr(p, "id", "") or "")
            if pid:
                ids.add(pid)
    return ids


def _u_tick_promises(session: Any) -> Dict[str, int]:
    """Resolve promises with long-term potential rewards and readiness fallout."""
    promises = list(getattr(session, "universe_promises", None) or [])
    counts = {"kept": 0, "broken": 0, "waived": 0, "void": 0}
    day, iso, _ = _u_current_meta(session)
    org_ids = _u_user_org_player_ids(session)
    for promise in promises:
        status = str(promise.get("status") or "")
        player_id = str(promise.get("player_id") or "")
        entity = (getattr(session, "universe_players", None) or {}).get(player_id) or {}
        if status == "active" and org_ids is not None and player_id and player_id not in org_ids:
            # He was traded, released or retired. Game counts only tick for players on
            # the club, so the promise used to sit "active" forever and kept blocking
            # storyline decisions for him. The move itself carries the fallout
            # (apply_trade_universe_relocation), so voiding adds no extra penalty.
            promise["status"] = "void"
            promise["resolved_day"] = day
            promise["games_remaining"] = 0
            if entity:
                _u_add_memory(entity, kind="promise_void", summary=f"Management promise ended when he left the club: {promise.get('description')}", day=day, iso=iso)
            counts["void"] += 1
            continue
        if status == "waived" and not promise.get("_waived_applied"):
            if entity:
                _u_apply_profile_delta(entity, "state.gm_trust", -1)
                _sync_gm_trust_scales(session, player_id)
            promise["_waived_applied"] = True
            counts["waived"] += 1
            continue
        if status != "active" or int(promise.get("games_remaining", 1) or 0) > 0:
            continue
        fulfilled = int(promise.get("progress", 0) or 0) >= int(promise.get("required_progress", 1) or 1)
        promise["status"] = "kept" if fulfilled else "broken"
        promise["resolved_day"] = day
        delta = 8 if fulfilled else -6
        _u_apply_profile_delta(entity, "state.gm_trust", delta)
        _u_apply_profile_delta(entity, "state.morale", 6 if fulfilled else -4)
        if entity:
            _hold_meeting_mood(entity, day, 8)
            _u_push_morale_to_player(session, player_id, float((entity.get("state") or {}).get("morale") or 55))
            _sync_gm_trust_scales(session, player_id)
        if fulfilled and float(promise.get("success_potential_delta", 0) or 0):
            _u_apply_potential_change(session, player_id, float(promise.get("success_potential_delta") or 0), str(promise.get("id")), "Management delivered a development/role promise")
        readiness_delta = float(promise.get("success_readiness", 0) if fulfilled else promise.get("failure_readiness", 0) or 0)
        if readiness_delta:
            _u_apply_readiness_modifier(session, player_id, source_id=str(promise.get("id")), ovr_delta=readiness_delta, days=10 if fulfilled else 21, reason=f"Management promise {promise['status']}")
        if fulfilled and promise.get("success_attribute") and float(promise.get("success_attribute_delta", 0) or 0):
            _u_apply_attribute_change(session, player_id, {"attribute": promise.get("success_attribute"), "delta": float(promise.get("success_attribute_delta") or 0), "permanent": False, "duration_games": 10, "reason": "Promise delivered"}, str(promise.get("id")))
        _u_add_memory(entity, kind=promise["status"], summary=f"Management promise {promise['status']}: {promise.get('description')}", day=day, iso=iso, emotional_delta=delta, public=not fulfilled)
        event = {"id": f"uve_{uuid.uuid4().hex[:10]}", "kind": f"promise_{promise['status']}", "team_id": entity.get("team_id"), "participants": [player_id], "player_id": player_id, "player_name": entity.get("player_name"), "event_tier": "minor" if fulfilled else "developing", "tone": "positive" if fulfilled else "negative"}
        _u_append_event(session, {**event, "calendar_day": day, "calendar_iso": iso, "promise_id": promise.get("id")})
        storyline = _u_record_storyline(session, event=event, headline=f"Management promise {promise['status']} with {entity.get('player_name') or 'player'}", summary=str(promise.get("description") or "A management promise reached its deadline."), cause_type="PROMISE_KEPT" if fulfilled else "PROMISE_BROKEN", category="management", heat=32 if fulfilled else 67, public=not fulfilled or bool(promise.get("public")))
        if storyline:
            event["storyline_id"] = storyline.get("storyline_id")
        if str(entity.get("team_id") or "") == str(getattr(session, "user_team_id", "") or ""):
            _u_notify_user_event(session, {**event, "headline": f"Promise {promise['status']}: {entity.get('player_name') or 'player'}", "summary": str(promise.get("description") or "")}, presentation_level=1 if fulfilled else 2)
        counts[promise["status"]] += 1
    session.universe_promises = promises
    _refresh_open_promise_types(session)
    return counts


# Trade rumour heat (0–100) at which a first rejected proposal counts as public.
TRADE_FALLOUT_PUBLIC_HEAT = 25


def _trade_fallout_magnitude(session: Any, player: Any, attempt_count: int) -> Tuple[int, int, int, str, int]:
    """Scale trade fallout by future Mental OVR, personality and repeated exposure."""
    player_id = str(getattr(player, "id", "") or "")
    entity = (getattr(session, "universe_players", None) or {}).get(player_id) or {}
    char = _player_character_0_100(player)
    mental = _u_mental_ovr(entity, player)
    personality = entity.get("personality") or {}
    pst = _ensure_player_storyline_state(player)
    heat = int(pst.get("trade_rumor_heat") or 0)
    fragility = max(0.0, min(1.0, (80.0 - mental) / 55.0))
    volatility = float(personality.get("volatility", 50)) / 100.0
    professionalism = float(personality.get("professionalism", 55)) / 100.0
    gm_trust_drop = int(round(3 + attempt_count * 2.2 + fragility * 8 + volatility * 3 - professionalism * 2))
    morale_drop = int(round(2 + attempt_count * 2.0 + fragility * 10 + volatility * 2))
    base_penalty = 0.5 + attempt_count * 0.85 + heat * 0.018
    ovr_mod = int(round(base_penalty * (0.65 + fragility * 2.6)))
    if mental < 45:
        ovr_mod += 2
    if mental < 30 and attempt_count >= 2:
        ovr_mod += 3
    ovr_mod = max(1, min(18, ovr_mod))
    duration_days = int(round(7 + attempt_count * 7 + fragility * 52 + max(0, 50 - char) * 0.35))
    duration_days = max(7, min(120, duration_days))
    if attempt_count <= 1 and heat < TRADE_FALLOUT_PUBLIC_HEAT:
        # One rejected proposal that never became a public rumour is routine market
        # work; the player only senses it. Repeat exposure or public heat is the real hit.
        gm_trust_drop = max(1, gm_trust_drop // 2)
        morale_drop = max(1, morale_drop // 2)
        ovr_mod = min(ovr_mod, 1)
        duration_days = min(duration_days, 14)
    severity = "minor" if ovr_mod <= 2 else "mid" if ovr_mod <= 6 else "major"
    if entity:
        _u_apply_profile_delta(entity, "state.gm_trust", -float(gm_trust_drop))
        _sync_gm_trust_scales(session, player_id)
    else:
        pst["gm_trust"] = _clamp(float(pst.get("gm_trust", 0.72)) - gm_trust_drop * 0.01)
    pst["last_trade_mental_ovr"] = round(mental, 1)
    pst["last_trade_readiness_penalty"] = -ovr_mod
    pst["last_trade_recovery_days"] = duration_days
    return morale_drop, gm_trust_drop, ovr_mod, severity, duration_days


def _build_trade_rejected_storyline(
    session: Any,
    *,
    player: Any,
    player_id: str,
    player_name: str,
    team_id: str,
    partner_team_id: str,
    attempt_count: int,
    cause_event_id: str,
    calendar_iso: str,
    cur_day: int,
    trade_id: str = "",
) -> Optional[Dict[str, Any]]:
    tname = _team_display(session, team_id)
    partner = _team_display(session, partner_team_id)
    morale_drop, gm_trust_drop, ovr_mod, severity, duration_days = _trade_fallout_magnitude(session, player, attempt_count)
    mental = _u_mental_ovr((getattr(session, "universe_players", None) or {}).get(player_id) or {}, player)
    if attempt_count >= 4:
        headline = f"{player_name} camp pushing for clarity after repeated trade talks"
        body = f"{tname} has now included {player_name} in repeated trade proposals. The latest discussion with {partner} failed, and the relationship with management is under real strain."
        cause_type = "PLAYER_REPEATEDLY_SHOPPED"
    elif attempt_count >= 2:
        headline = f"Another failed proposal increases tension around {player_name}"
        body = f"{tname}'s attempt to move {player_name} to {partner} was rejected. This is the {_ordinal(attempt_count)} submitted proposal involving him this season."
        cause_type = "PLAYER_REPEATEDLY_SHOPPED"
    else:
        headline = f"Trade proposal involving {player_name} creates an internal ripple"
        body = f"{tname} included {player_name} in a submitted proposal to {partner}. The deal failed, and the player now has to process the fact that management considered moving him."
        cause_type = "TRADE_REJECTED"
    stable_key = f"{cause_type}|{player_id}|{cause_event_id}"
    return {
        "id": _storyline_id(stable_key),
        "storyline_id": _storyline_id(stable_key),
        "stable_key": stable_key,
        "type": "trade_fallout",
        "category": "trade",
        "cause_type": cause_type,
        "cause_event_id": cause_event_id,
        "culprit_player_id": player_id,
        "player_id": player_id,
        "player_name": player_name,
        "affected_player_ids": [player_id],
        "participants": [player_id],
        "team_id": team_id,
        "team_name": tname,
        "severity": severity,
        "event_tier": "major" if ovr_mod >= 7 else "developing" if ovr_mod >= 3 else "minor",
        "mechanical_severity": min(95, 15 + ovr_mod * 5),
        "priority": "HIGH" if ovr_mod >= 4 else "MEDIUM",
        "tone": "negative",
        "headline": headline,
        "title": headline,
        "description": body,
        "short_summary": body[:180],
        "summary": body,
        "cause": f"User submitted a TradeHub proposal involving {player_name}; {partner} rejected it.",
        "calendar_iso": calendar_iso,
        "calendar_day": cur_day,
        "date": calendar_iso or cur_day,
        "source": "TradeHub Fallout",
        "source_label": "TradeHub Fallout",
        "effects": {"player_morale": -float(morale_drop), "gm_trust": -float(gm_trust_drop), "room_tension": float(2 + min(8, attempt_count)), "trade_market_heat": float(2 + attempt_count)},
        "ovr_modifier": -int(ovr_mod),
        "readiness_duration_days": duration_days,
        "mental_ovr_at_event": round(mental, 1),
        "recovery_conditions": ["Win games together", "Restore a meaningful role", "Meet with player privately", "Trade player if relationship is broken", "Allow time to pass"],
        "resolution_condition": "relationship_recovers_or_player_traded",
        "status": "active",
        "resolved": False,
        "requires_action": attempt_count >= 2 or ovr_mod >= 4,
        "visibility": "team_only",
        "knowledge_type": "fact",
        "public_knowledge_level": "private",
        "trade_id": str(trade_id or ""),
        "source_trade_id": str(trade_id or ""),
    }


def record_trade_hub_evaluation(
    session: Any,
    evaluation: Dict[str, Any],
    assets_by_team: Dict[str, List[Dict[str, Any]]],
    *,
    proposal_submitted: bool = False,
) -> List[Dict[str, Any]]:
    """Track every submitted user trade proposal and apply Mental-OVR-driven fallout when players learn."""
    if not proposal_submitted:
        return []
    migrate_session_storyline_state(session)
    _u_sync_player_entities(session)
    utid = str(getattr(session, "user_team_id", "") or "")
    if not utid:
        return []
    accepted = bool(evaluation.get("accepted"))
    partner_id = ""
    for tid in (evaluation.get("participating_teams") or evaluation.get("team_ids") or []):
        if str(tid) != utid:
            partner_id = str(tid)
            break
    if not partner_id:
        for tid in (assets_by_team or {}).keys():
            if str(tid) != utid:
                partner_id = str(tid)
                break
    generated: List[Dict[str, Any]] = []
    cur, iso, season = _u_current_meta(session)
    trade_id = str(evaluation.get("trade_id") or "")
    if not trade_id:
        trade_id = f"trade_{cur}_{uuid.uuid4().hex[:8]}"
        evaluation["trade_id"] = trade_id
    rejection_kind = _classify_trade_rumor_verdict(evaluation)
    for pid, pname, player in _outgoing_user_players(session, assets_by_team):
        pst = _ensure_player_storyline_state(player)
        pst["proposal_submission_count"] = int(pst.get("proposal_submission_count", 0) or 0) + 1
        pst["last_proposed_day"] = cur
        pst["last_trade_rumor_context"] = _trade_rumor_context_key(partner_id, str(evaluation.get("verdict") or ""))
        eid = record_decision_event(session, {"event_type": "TRADE_ATTEMPTED_BY_USER", "date": iso or cur, "calendar_day": cur, "team_id": utid, "player_ids": [pid], "player_id": pid, "player_name": pname, "target_team_id": partner_id, "accepted": accepted, "proposal_submitted": True, "proposal_submission_count": pst["proposal_submission_count"]})
        if accepted:
            continue
        if rejection_kind == "technical_no_fallout":
            continue
        if rejection_kind == "soft_blocked":
            pst["trade_rumor_heat"] = min(100, int(pst.get("trade_rumor_heat") or 0) + 1)
            continue
        cooldown_active = _is_trade_rumor_cooldown_active(pst, cur_day=cur, season=season)
        if cooldown_active:
            continue
        pst["trade_attempt_count"] = int(pst.get("trade_attempt_count") or 0) + 1
        pst["trade_rumor_heat"] = min(100, int(pst.get("trade_rumor_heat") or 0) + 12)
        pst["last_trade_rumor_day"] = cur
        pst["last_trade_rumor_week"] = cur // 7
        pst["last_trade_rumor_season"] = season
        attempt_n = int(pst["trade_attempt_count"])
        sl = _build_trade_rejected_storyline(session, player=player, player_id=pid, player_name=pname, team_id=utid, partner_team_id=partner_id, attempt_count=attempt_n, cause_event_id=eid, calendar_iso=iso, cur_day=cur, trade_id=trade_id)
        if not sl:
            continue
        _apply_storyline_effects(session, utid, pid, dict(sl.get("effects") or {}))
        readiness = _u_apply_readiness_modifier(session, pid, source_id=eid, ovr_delta=float(sl.get("ovr_modifier") or 0), days=int(sl.get("readiness_duration_days") or 14), reason=str(sl.get("cause") or "Trade proposal fallout"), stat_modifiers={"focus": -0.25 * abs(float(sl.get("ovr_modifier") or 0)), "shot_involvement": -0.004 * abs(float(sl.get("ovr_modifier") or 0)), "assist_involvement": -0.003 * abs(float(sl.get("ovr_modifier") or 0))})
        event = {**sl, "id": f"trade_exposure_{pid}_{cur}_{attempt_n}", "kind": "trade_proposal_exposure", "participants": [pid], "record_private_storyline": True, "evidence": {"readiness": readiness, "attempt_count": attempt_n}}
        story = _u_record_storyline(session, event=event, headline=sl["headline"], summary=sl["description"], cause_type="TRADE_PROPOSAL_EXPOSURE", category="trade", heat=35 + min(35, attempt_n * 9), public=False)
        if story:
            sl["storyline_id"] = story.get("storyline_id")
        _u_notify_user_event(session, {**event, "headline": sl["headline"], "summary": sl["description"], "requires_action": bool(sl.get("requires_action"))}, presentation_level=2 if sl.get("requires_action") else 1)
        generated.append(sl)
        try:
            from app.sim_engine.franchise.trade_stability_engine import apply_trade_hub_exposure  # noqa: WPS433

            apply_trade_hub_exposure(
                session,
                player,
                attempt_n=attempt_n,
                rejection_kind=rejection_kind,
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return generated


def _u_create_trade_demand(session: Any, player_id: str, reason: str, rng: random.Random) -> Optional[Dict[str, Any]]:
    """Create a private major trade demand; low-character players can leak immediately."""
    demands = list(getattr(session, "universe_trade_demands", None) or [])
    if any(str(row.get("player_id") or "") == str(player_id) and str(row.get("status") or "") == "active" for row in demands):
        return None
    entity = (getattr(session, "universe_players", None) or {}).get(str(player_id)) or {}
    player = _player_from_roster(session, str(player_id))
    if not entity or player is None:
        return None
    team_id = str(entity.get("team_id") or "")
    day, iso, season = _u_current_meta(session)
    character = float((entity.get("personality") or {}).get("character", _player_character_0_100(player)))
    mental = _u_mental_ovr(entity, player)
    agent = _agent_for_player(session, str(player_id), rng)
    leak_tendency = float(agent.get("leak_tendency") or 0.3)
    immediate_leak_chance = 0.0
    if character < 35:
        immediate_leak_chance = min(0.92, 0.62 + leak_tendency * 0.30)
    elif character < 45:
        immediate_leak_chance = 0.18 + leak_tendency * 0.18
    demand_id = f"trade_demand_{player_id}_{season}_{day}"
    demand = {
        "id": demand_id,
        "kind": "private_trade_demand",
        "event_tier": "major",
        "mechanical_severity": 72,
        "team_id": team_id,
        "player_id": str(player_id),
        "player_name": entity.get("player_name"),
        "participants": [str(player_id)],
        "headline": f"{entity.get('player_name') or 'Player'} formally requests a trade",
        "summary": str(reason),
        "reason": str(reason),
        "created_day": day,
        "calendar_iso": iso,
        "leak_day": day + 7,
        "status": "active",
        "public": False,
        "visibility": "gm_private",
        "knowledge_type": "fact",
        "public_knowledge_level": "private",
        "agent_id": agent.get("id"),
        "mental_ovr": round(mental, 1),
        "character": round(character, 1),
        "immediate_leak_chance": round(immediate_leak_chance, 3),
    }
    demands.append(demand)
    session.universe_trade_demands = demands[-60:]
    _u_apply_profile_delta(entity, "state.gm_trust", -12)
    _u_apply_profile_delta(entity, "state.morale", -8)
    penalty = -max(3.0, min(12.0, 3.0 + (70.0 - mental) * 0.16))
    _u_apply_readiness_modifier(session, str(player_id), source_id=demand_id, ovr_delta=penalty, days=45 if mental >= 55 else 75, reason="Unresolved trade demand", stat_modifiers={"focus": -1.2, "shot_involvement": -0.04, "assist_involvement": -0.035})
    _u_append_event(session, {**demand, "calendar_day": day})
    if team_id == str(getattr(session, "user_team_id", "") or ""):
        _u_notify_user_event(session, {**demand, "notification_title": "URGENT PLAYER MEETING", "requires_action": True}, presentation_level=3)
    if rng.random() < immediate_leak_chance:
        _u_publish_trade_demand(session, demand, leaked_by="player_camp")
    return demand


def _u_publish_trade_demand(session: Any, demand: Dict[str, Any], *, leaked_by: str) -> Optional[Dict[str, Any]]:
    if bool(demand.get("public")):
        return None
    demand["public"] = True
    demand["visibility"] = "public"
    demand["public_knowledge_level"] = "widely_reported"
    demand["knowledge_type"] = "corroborated_claim"
    demand["leaked_by"] = leaked_by
    name = str(demand.get("player_name") or "Player")
    team_id = str(demand.get("team_id") or "")
    headline = f"Sources: {name} has asked {_team_display(session, team_id)} for a trade"
    summary = f"Multiple sources now say {name} formally requested a move. Management had been given time to handle the matter privately before it became public."
    event = {**demand, "headline": headline, "summary": summary, "event_tier": "major", "mechanical_severity": 78, "source_label": "Mark Ellison · NorthStar Hockey", "reporter_name": "Mark Ellison", "outlet_name": "NorthStar Hockey", "credibility": 88}
    storyline = _u_record_storyline(session, event=event, headline=headline, summary=summary, cause_type="TRADE_DEMAND", category="trade", heat=88, public=True)
    if storyline:
        demand["storyline_id"] = storyline.get("storyline_id")
        event["storyline_id"] = storyline.get("storyline_id")
    _u_notify_user_event(session, event, presentation_level=4, force_league=True)
    return storyline


def _u_tick_trade_demands(session: Any, rng: random.Random) -> Dict[str, int]:
    day = _u_current_meta(session)[0]
    leaked = 0
    active = 0
    for demand in list(getattr(session, "universe_trade_demands", None) or []):
        if str(demand.get("status") or "") != "active":
            continue
        active += 1
        if not bool(demand.get("public")) and day >= int(demand.get("leak_day", day + 1) or day + 1):
            _u_publish_trade_demand(session, demand, leaked_by="reporter_deadline")
            leaked += 1
    return {"active": active, "leaked": leaked}


def _u_maybe_create_trade_demand_from_state(session: Any, rng: random.Random) -> int:
    """Deprecated — unified trade_demand_engine.process_trade_demand_day owns formal demands."""
    return 0

    # Legacy V3 path retained below for reference but unreachable.
    created = 0
    season = _u_current_meta(session)[2]
    for team_id, player in _u_all_players(session):
        player_id = str(getattr(player, "id", "") or "")
        entity = (getattr(session, "universe_players", None) or {}).get(player_id) or {}
        state = entity.get("state") or {}
        concerns = entity.get("concerns") or {}
        pst = _ensure_player_storyline_state(player)
        if int(pst.get("trade_demand_season", -1) or -1) == season:
            continue
        role_sat = float(state.get("role_satisfaction", 60))
        gm_trust = float(state.get("gm_trust", 60))
        winning_sat = float((concerns.get("winning") or {}).get("satisfaction", 60))
        attempts = int(pst.get("trade_attempt_count", 0) or 0)
        competitiveness = float((entity.get("personality") or {}).get("competitiveness", 55))
        severe = (role_sat <= 24 and gm_trust <= 42) or attempts >= 3 or (winning_sat <= 23 and competitiveness >= 78 and gm_trust <= 48)
        if not severe or rng.random() > 0.055:
            continue
        reason = "The player no longer believes his role and relationship with management can be repaired." if role_sat <= 24 else "Repeated trade exposure has convinced the player that a move is necessary." if attempts >= 3 else "The player no longer believes the club's competitive direction matches his career goals."
        if _u_create_trade_demand(session, player_id, reason, rng):
            pst["trade_demand_season"] = season
            created += 1
            if created >= 1:
                break
    return created


def resolve_universe_trade_demands_after_trade(session: Any, moved_players: List[Dict[str, Any]]) -> int:
    """Call beside resolve_culprit_traded_storylines after a completed trade."""
    moved = {str(row.get("asset_id") or row.get("player_id") or "") for row in moved_players or []}
    resolved = 0
    for demand in getattr(session, "universe_trade_demands", None) or []:
        if str(demand.get("player_id") or "") in moved and str(demand.get("status") or "") == "active":
            demand["status"] = "resolved"
            demand["resolution"] = "player_traded"
            demand["resolved_day"] = _u_current_meta(session)[0]
            resolved += 1
    return resolved


def _u_set_player_availability(session: Any, player_id: str, *, status: str, reason: str, days: int = 0, games: int = 0) -> Dict[str, Any]:
    store = dict(getattr(session, "universe_player_availability", None) or {})
    row = {"player_id": str(player_id), "status": str(status), "reason": str(reason), "days_remaining": max(0, int(days)), "games_remaining": max(0, int(games)), "active": True}
    store[str(player_id)] = row
    session.universe_player_availability = store
    # This store is read by nothing outside storylines, so a "suspension" here used to be
    # headline only: the player kept dressing. Mirror it onto the real conduct flags the
    # lineup, roster status and game ticker use, so he sits, shows Suspended, and serves it.
    if str(status) in ("suspended", "banned", "investigative_leave"):
        player = _player_from_roster(session, str(player_id))
        if player is not None:
            served = max(0, int(games)) or (max(1, int(round(int(days) / 2.2))) if int(days) > 0 else 0)
            if str(status) == "banned":
                served = max(served, 84)
                setattr(player, "_unavailable_long", True)
            setattr(player, "_unavailable_reason", str(reason))
            if served > 0:
                try:
                    cur = int(getattr(player, "_world_conduct_games_remaining", 0) or 0)
                    setattr(player, "_world_conduct_games_remaining", max(cur, served))
                    setattr(
                        player,
                        "_world_conduct_status",
                        "league_suspended" if str(status) != "investigative_leave" else "administrative_leave",
                    )
                    row["games_remaining"] = max(int(row.get("games_remaining") or 0), served)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
    return row


def universe_player_is_available(session: Any, player_id: str) -> bool:
    row = (getattr(session, "universe_player_availability", None) or {}).get(str(player_id)) or {}
    if not row or not row.get("active"):
        return True
    return str(row.get("status") or "available") not in ("suspended", "banned", "investigative_leave", "deceased")


def _u_tick_player_availability_days(session: Any, days: int = 1) -> int:
    store = dict(getattr(session, "universe_player_availability", None) or {})
    cleared = 0
    step = max(1, int(days))
    for row in store.values():
        if not row.get("active"):
            continue
        if int(row.get("games_remaining", 0) or 0) > 0:
            # Games are served on the real player flag (ticked by the game loop).
            pl = _player_from_roster(session, str(row.get("player_id") or ""))
            if pl is not None:
                row["games_remaining"] = int(getattr(pl, "_world_conduct_games_remaining", 0) or 0)
        if int(row.get("days_remaining", 0) or 0) > 0:
            row["days_remaining"] = max(0, int(row.get("days_remaining") or 0) - step)
        if int(row.get("days_remaining", 0) or 0) <= 0 and int(row.get("games_remaining", 0) or 0) <= 0 and str(row.get("status")) != "deceased":
            row["active"] = False
            row["status"] = "available"
            cleared += 1
    session.universe_player_availability = store
    return cleared


def tick_universe_player_availability_after_game(session: Any, player_ids: List[str]) -> int:
    """Game-loop hook: decrement suspension/ban games for the involved clubs."""
    store = dict(getattr(session, "universe_player_availability", None) or {})
    changed = 0
    for player_id in player_ids or []:
        row = store.get(str(player_id))
        if not row or not row.get("active"):
            continue
        if int(row.get("games_remaining", 0) or 0) > 0:
            row["games_remaining"] = int(row.get("games_remaining") or 0) - 1
            changed += 1
        if int(row.get("games_remaining", 0) or 0) <= 0 and int(row.get("days_remaining", 0) or 0) <= 0 and str(row.get("status")) != "deceased":
            row["active"] = False
            row["status"] = "available"
    session.universe_player_availability = store
    return changed


def _u_apply_team_sanction(session: Any, team_id: str, event_type: str, rng: random.Random, event_id: str) -> Dict[str, Any]:
    """Persist fictional league sanctions; cap/draft engines can consume the dedicated ledgers."""
    sanctions = list(getattr(session, "universe_team_sanctions", None) or [])
    cap_penalties = dict(getattr(session, "universe_cap_penalties", None) or {})
    forfeited = list(getattr(session, "universe_forfeited_picks", None) or [])
    season = _u_current_meta(session)[2]
    sanction: Dict[str, Any] = {"id": f"sanction_{uuid.uuid4().hex[:10]}", "source_event_id": event_id, "team_id": str(team_id), "event_type": event_type, "season": season, "active": True, "fine_m": 0.0, "cap_penalty_m": 0.0, "forfeited_picks": []}
    if event_type == "ILLEGAL_TEAM_WORKOUTS":
        sanction["fine_m"] = round(rng.uniform(0.25, 1.5), 2)
        if rng.random() < 0.18:
            pick = {"team_id": str(team_id), "draft_year": season + 1, "round": 2, "source_event_id": event_id}
            forfeited.append(pick)
            sanction["forfeited_picks"].append(pick)
    elif event_type == "UNDER_TABLE_PAYMENTS":
        sanction["fine_m"] = round(rng.uniform(2.0, 8.0), 2)
        sanction["cap_penalty_m"] = round(rng.uniform(3.0, 7.5), 2)
        pick = {"team_id": str(team_id), "draft_year": season + 1, "round": 1, "source_event_id": event_id}
        forfeited.append(pick)
        sanction["forfeited_picks"].append(pick)
    elif event_type == "CAP_CIRCUMVENTION":
        sanction["fine_m"] = round(rng.uniform(1.0, 5.0), 2)
        sanction["cap_penalty_m"] = round(rng.uniform(2.0, 6.0), 2)
        if rng.random() < 0.55:
            pick = {"team_id": str(team_id), "draft_year": season + 1, "round": 1, "source_event_id": event_id}
            forfeited.append(pick)
            sanction["forfeited_picks"].append(pick)
    else:
        sanction["fine_m"] = round(rng.uniform(0.5, 4.0), 2)
    if sanction["cap_penalty_m"]:
        cap_penalties[str(team_id)] = round(float(cap_penalties.get(str(team_id), 0) or 0) + float(sanction["cap_penalty_m"]), 2)
    sanctions.append(sanction)
    session.universe_team_sanctions = sanctions[-80:]
    session.universe_cap_penalties = cap_penalties
    session.universe_forfeited_picks = forfeited[-80:]
    # The ledgers above used to be read by nothing: make the penalty bite.
    _u_enforce_sanction(session, sanction)
    return sanction


def _u_upcoming_forfeit_draft_year(session: Any, requested: int) -> int:
    """A pick can't be stripped from a draft that is already running or finished."""
    year = int(requested)
    state = getattr(session, "draft_state", None)
    if isinstance(state, dict) and state.get("draft_started"):
        try:
            live_year = int(state.get("draft_year") or 0)
        except (TypeError, ValueError):
            live_year = 0
        if live_year and year <= live_year:
            year = live_year + 1
    return year


def _u_enforce_sanction(session: Any, sanction: Dict[str, Any]) -> Dict[str, Any]:
    """Apply one sanction's cap penalty, pick forfeitures and fine to the real game state.

    Idempotent: every effect is stamped on ``sanction["applied"]`` (and the pick row
    carries the sanction id), so re-running for old saves never double-charges.
    """
    if not isinstance(sanction, dict):
        return {}
    applied = dict(sanction.get("applied") or {})
    team_id = str(sanction.get("team_id") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(team_id)
    sid = str(sanction.get("id") or "")
    try:
        season = int(sanction.get("season") or _u_current_meta(session)[2])
    except (TypeError, ValueError):
        season = _u_current_meta(session)[2]

    # Cap penalty: season-scoped charge read by the cap snapshot (cap_engine).
    cap_m = float(sanction.get("cap_penalty_m") or 0.0)
    if cap_m > 0 and team is not None and not applied.get("cap"):
        rows = [r for r in (getattr(team, "sanction_cap_penalties", None) or []) if isinstance(r, dict)]
        if not any(str(r.get("sanction_id")) == sid for r in rows):
            rows.append({"sanction_id": sid, "season": season, "amount_m": round(cap_m, 2), "event_type": sanction.get("event_type")})
        try:
            setattr(team, "sanction_cap_penalties", rows[-20:])
            applied["cap"] = {"season": season, "season_label": f"{season}-{(season + 1) % 100:02d}", "amount_m": round(cap_m, 2)}
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    # Forfeited picks: strip the pick from the registry so the draft skips it.
    league = getattr(getattr(session, "sim", None), "league", None)
    pick_results = list(applied.get("picks") or [])
    done_keys = {(int(p.get("requested_year") or 0), int(p.get("round") or 0), int(p.get("idx") or 0)) for p in pick_results}
    for idx, pick in enumerate(list(sanction.get("forfeited_picks") or [])):
        if not isinstance(pick, dict):
            continue
        try:
            req_year = int(pick.get("draft_year") or season + 1)
            rnd = int(pick.get("round") or 1)
        except (TypeError, ValueError):
            continue
        if (req_year, rnd, idx) in done_keys or pick.get("applied_pick_id") or pick.get("status") == "forfeited":
            continue
        result: Dict[str, Any] = {"idx": idx, "requested_year": req_year, "round": rnd, "status": "no_pick_owned"}
        if league is not None:
            try:
                from app.sim_engine.trades.trade_pick_registry import forfeit_team_pick

                row = forfeit_team_pick(
                    league,
                    team_id,
                    draft_year=_u_upcoming_forfeit_draft_year(session, req_year),
                    round_num=rnd,
                    source_id=f"{sid}:{idx}",
                    reason=str(sanction.get("event_type") or "league_sanction"),
                )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
                row = None
            if row:
                result.update({
                    "status": "forfeited",
                    "pick_id": row.get("pick_id"),
                    "year": int(row.get("year") or req_year),
                    "original_team_id": str(row.get("original_team_id") or team_id),
                })
                pick["applied_pick_id"] = row.get("pick_id")
                pick["applied_year"] = int(row.get("year") or req_year)
                pick["status"] = "forfeited"
        else:
            continue
        pick_results.append(result)
    if pick_results:
        applied["picks"] = pick_results

    # Fine: charged as a club expense for that season (league_operations finances).
    fine_m = float(sanction.get("fine_m") or 0.0)
    if fine_m > 0 and not applied.get("fine"):
        applied["fine"] = {"season": season, "amount_m": round(fine_m, 2)}

    sanction["applied"] = applied
    return applied


def sync_universe_sanction_effects(session: Any) -> int:
    """Back-fill enforcement for sanctions issued before penalties were wired (old saves)."""
    changed = 0
    for sanction in getattr(session, "universe_team_sanctions", None) or []:
        if not isinstance(sanction, dict):
            continue
        before = repr(sanction.get("applied"))
        _u_enforce_sanction(session, sanction)
        if repr(sanction.get("applied")) != before:
            changed += 1
    # Keep the flat pick ledger in step with what actually happened.
    by_source: Dict[str, List[Dict[str, Any]]] = {}
    for sanction in getattr(session, "universe_team_sanctions", None) or []:
        if isinstance(sanction, dict):
            by_source[str(sanction.get("source_event_id") or "")] = list(sanction.get("forfeited_picks") or [])
    for pick in getattr(session, "universe_forfeited_picks", None) or []:
        if not isinstance(pick, dict) or pick.get("status"):
            continue
        for twin in by_source.get(str(pick.get("source_event_id") or ""), []):
            if int(twin.get("round") or 0) == int(pick.get("round") or 0) and twin.get("status"):
                pick["status"] = twin.get("status")
                pick["applied_pick_id"] = twin.get("applied_pick_id")
                pick["applied_year"] = twin.get("applied_year")
                break
    return changed


def team_league_fines_m(session: Any, team_id: str, season: int) -> float:
    """Total league fines charged to ``team_id`` for ``season`` (storyline sanctions)."""
    total = 0.0
    for sanction in getattr(session, "universe_team_sanctions", None) or []:
        if not isinstance(sanction, dict) or str(sanction.get("team_id") or "") != str(team_id):
            continue
        try:
            if int(sanction.get("season") or 0) != int(season):
                continue
            total += max(0.0, float(sanction.get("fine_m") or 0.0))
        except (TypeError, ValueError):
            continue
    return round(total, 2)


def _u_major_event_state_for_season(session: Any, rng: random.Random) -> Dict[str, Any]:
    season = _u_current_meta(session)[2]
    state = dict(getattr(session, "universe_major_event_state", None) or {})
    if int(state.get("season", -1) or -1) != season:
        deterministic = random.Random(_u_seed("major_event_budget", season))
        # About one season in twelve. A target of 1 used to be chased until it landed,
        # so a sanction or an arrest showed up every year.
        target = 1 if deterministic.random() < UNIVERSE_MAJOR_EVENT_SEASON_CHANCE else 0
        state = {"season": season, "target": target, "generated": 0, "last_event_day": -999, "event_ids": []}
        session.universe_major_event_state = state
    elif int(state.get("target") or 0) > UNIVERSE_MAJOR_EVENTS_MAX:
        # Saves from the old 3–5 a year quota stop chasing the rest of that quota.
        state["target"] = min(int(state.get("generated") or 0), UNIVERSE_MAJOR_EVENTS_MAX)
        session.universe_major_event_state = state
    return state


def _u_conduct_risk(entity: Dict[str, Any], player: Any) -> float:
    """Relative chance a player is the subject of a conduct incident (≥ 0.02, so nobody is immune)."""
    p = entity.get("personality") or {}
    state = entity.get("state") or {}
    char = float(p.get("character", _player_character_0_100(player) if player is not None else 55))
    vol = float(p.get("volatility", 50))
    media = float(state.get("media_stress", 28))
    base = (max(0.0, 100.0 - char) / 100.0) ** 2
    return max(0.02, base * (0.5 + vol / 100.0) * (1.0 + media / 200.0))


def _u_run_major_league_event_pass(session: Any, rng: random.Random, days: int = 1) -> int:
    """League-wide scheduler: most seasons have no off-ice scandal. Never one per team."""
    state = _u_major_event_state_for_season(session, rng)
    target = int(state.get("target", 4) or 4)
    generated = int(state.get("generated", 0) or 0)
    if generated >= target:
        return 0
    day, iso, season = _u_current_meta(session)
    if day - int(state.get("last_event_day", -999) or -999) < 14:
        return 0
    calendar_len = max(day + 1, len(getattr(session, "nhl_calendar", None) or []))
    remaining_days = max(1, calendar_len - day)
    remaining_events = max(1, target - generated)
    chance_today = min(0.12, max(0.0035, remaining_events / remaining_days * 1.25))
    # Bulk sims run this pass once per several days: roll for the whole span.
    span = max(1, int(days))
    if span > 1:
        chance_today = 1.0 - (1.0 - chance_today) ** span
    if rng.random() > chance_today:
        return 0
    teams = [(str(tid), tm) for tid, tm in (getattr(session, "team_by_id", None) or {}).items()]
    if not teams:
        return 0
    event_id = f"major_{season}_{day}_{uuid.uuid4().hex[:8]}"
    # Team fines, cap penalties and forfeited picks are not rolled here. A club is
    # sanctioned only after it actually does the thing (cap plot, tampering, an
    # under-the-table payment) in the espionage ledger.
    storyline = None
    event: Dict[str, Any]
    nhl_players: List[Tuple[str, Any]] = []
    for team_id, team in teams:
        for player in list(getattr(team, "roster", None) or []):
            if not getattr(player, "retired", False):
                nhl_players.append((team_id, player))
    if not nhl_players:
        return 0
    # Conduct incidents follow conduct risk instead of landing on a uniformly random
    # player: low character, volatility, media stress and money pressure raise it.
    ents = getattr(session, "universe_players", None) or {}
    risks = [_u_conduct_risk(ents.get(str(getattr(pl, "id", "") or "")) or {}, pl) for _, pl in nhl_players]
    team_id, player = rng.choices(nhl_players, weights=risks, k=1)[0]
    player_id = str(getattr(player, "id", "") or "")
    entity = ents.get(player_id) or {}
    name = str(entity.get("player_name") or _u_name(player))
    p_traits = entity.get("personality") or {}
    money = float(p_traits.get("money_focus", 45))
    vol = float(p_traits.get("volatility", 50))
    # Type weights lean on the trait that plausibly drives each incident. A random
    # player death is no longer rolled as routine league news (weight was 0.01).
    pool = [
        ("PLAYER_ARRESTED", 1.35),
        ("LEAGUE_SUSPENSION", 1.25),
        ("PLAYER_BANNED", 0.06),
        ("MAJOR_PUBLIC_ALTERCATION", 1.15 * (0.6 + vol / 100.0)),
        ("GAMBLING_VIOLATION", 0.08 * (0.5 + money / 100.0)),
        ("PLAYER_DEATH", 0.0),
    ]
    total = sum(weight for _, weight in pool)
    pick = rng.random() * total
    acc = 0.0
    event_type = pool[-1][0]
    for key, weight in pool:
        acc += weight
        if pick <= acc:
            event_type = key
            break
    mental = _u_mental_ovr(entity, player)

    def _is_g(pl: Any) -> bool:
        pos = getattr(getattr(pl, "identity", None), "position", None)
        return str(getattr(pos, "value", pos) or "").upper().split(".")[-1] in ("G", "GOALIE")

    if event_type in ("LEAGUE_SUSPENSION", "MAJOR_PUBLIC_ALTERCATION") and _is_g(player):
        # On-ice discipline (head shots, boarding, line brawls) lands on skaters.
        skaters = [(t, pl) for t, pl in nhl_players if not _is_g(pl)]
        if skaters:
            sk_risk = [_u_conduct_risk(ents.get(str(getattr(pl, "id", "") or "")) or {}, pl) for _, pl in skaters]
            team_id, player = rng.choices(skaters, weights=sk_risk, k=1)[0]
            player_id = str(getattr(player, "id", "") or "")
            entity = ents.get(player_id) or {}
            name = str(entity.get("player_name") or _u_name(player))
            mental = _u_mental_ovr(entity, player)
    if event_type == "PLAYER_ARRESTED":
        headline = f"{name} arrested; league and team reviewing situation"
        summary = f"The club has confirmed that {name} was arrested. The player is away from team activities while the matter is reviewed."
        availability = _u_set_player_availability(session, player_id, status="investigative_leave", reason="Arrest / league review", days=rng.randint(5, 14))
        ovr_delta, days = -max(3, min(6, 4 + (60 - mental) * 0.05)), rng.randint(30, 60)
    elif event_type == "LEAGUE_SUSPENSION":
        # Most Player Safety bans are 1-3 games; 4-6 is rare and reserved for the worst.
        games = rng.choices((1, 2, 3, 4, 5, 6), weights=(30, 30, 20, 10, 6, 4), k=1)[0]
        cause = rng.choice((
            "an illegal check to the head",
            "a boarding major",
            "a knee-on-knee hit",
            "abuse of an official",
            "instigating a line brawl",
        ))
        foe = ""
        try:
            recent = list(getattr(session, "game_results", None) or [])[-40:]
            for box in reversed(recent):
                if not isinstance(box, dict):
                    continue
                hid = str(box.get("home_id") or box.get("home_team_id") or "")
                aid = str(box.get("away_id") or box.get("away_team_id") or "")
                if str(team_id) not in (hid, aid):
                    continue
                other_id = aid if str(team_id) == hid else hid
                other = (getattr(session, "team_by_id", None) or {}).get(other_id)
                foe = str(
                    getattr(other, "abbreviation", None)
                    or getattr(other, "abbr", None)
                    or getattr(other, "name", None)
                    or ""
                )
                break
        except Exception:
            foe = ""
        against = f" against {foe}" if foe else ""
        issued = iso or "today"
        headline = f"{name} suspended {games} game{'' if int(games) == 1 else 's'} for {cause}{against}"
        summary = f"On {issued}, {name} was suspended {games} game{'' if int(games) == 1 else 's'} for {cause}{against}."
        availability = _u_set_player_availability(session, player_id, status="suspended", reason=cause, games=games)
        ovr_delta, days = -max(1, min(3, 1 + (58 - mental) * 0.04)), rng.randint(14, 28)
    elif event_type == "PLAYER_BANNED":
        days_banned = rng.randint(180, 365)
        headline = f"League imposes long-term ban on {name}"
        summary = f"The league has banned {name} from competition while a major disciplinary matter is resolved."
        availability = _u_set_player_availability(session, player_id, status="banned", reason="Long-term league ban", days=days_banned)
        ovr_delta, days = -max(6, min(10, 7 + (55 - mental) * 0.06)), days_banned
    elif event_type == "MAJOR_PUBLIC_ALTERCATION":
        games = rng.randint(1, 3)
        headline = f"Major public altercation puts {name} under league review"
        summary = f"Video of a serious public altercation involving {name} has triggered immediate team and league discipline."
        availability = _u_set_player_availability(session, player_id, status="suspended", reason="Major public altercation", games=games)
        ovr_delta, days = -max(2, min(4, 2 + (55 - mental) * 0.05)), rng.randint(21, 40)
    elif event_type == "GAMBLING_VIOLATION":
        games = rng.randint(10, 25)
        headline = f"League announces major gambling-policy suspension for {name}"
        summary = f"A league investigation found a serious gambling-policy violation. {name} has been suspended for {games} games."
        availability = _u_set_player_availability(session, player_id, status="suspended", reason="Gambling-policy violation", games=games)
        ovr_delta, days = -max(3, min(6, 4 + (55 - mental) * 0.05)), rng.randint(40, 80)
    else:
        headline = f"League mourns the death of {name}"
        summary = f"The organization and league have announced that {name} has died. The player is permanently removed from competition."
        try:
            from services.player_mourning import on_player_death  # noqa: WPS433

            _tm = (getattr(session, "team_by_id", None) or {}).get(team_id)
            if _tm is not None and player is not None:
                _ob = on_player_death(session, player, _tm, "a sudden illness")
                summary = f"{_ob.get('cause_story', summary)} {_ob.get('survived_by', '')}".strip()
        except Exception:
            _swallowed_log.debug("mourning setup failed", exc_info=True)
        availability = _u_set_player_availability(session, player_id, status="deceased", reason="Player deceased")
        try:
            setattr(player, "retired", True)
            setattr(player, "career_ended", True)
            setattr(player, "_universe_deceased", True)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        entity.setdefault("life", {})["status"] = "deceased"
        entity["active_roster"] = False
        ovr_delta, days = 0.0, 1
    readiness = None
    if ovr_delta:
        readiness = _u_apply_readiness_modifier(session, player_id, source_id=event_id, ovr_delta=ovr_delta, days=days, reason=summary, stat_modifiers={"focus": -2.0, "composure": -1.5, "shot_involvement": -0.06, "assist_involvement": -0.05})
    _u_apply_profile_delta(entity, "state.morale", -14 if event_type != "PLAYER_DEATH" else 0)
    _u_apply_profile_delta(entity, "state.confidence", -10 if event_type != "PLAYER_DEATH" else 0)
    _u_apply_profile_delta(entity, "state.media_stress", 25 if event_type != "PLAYER_DEATH" else 0)
    event = {"id": event_id, "kind": event_type.lower(), "event_tier": "catastrophic" if event_type == "PLAYER_DEATH" else "major", "mechanical_severity": 100 if event_type == "PLAYER_DEATH" else 90, "team_id": team_id, "player_id": player_id, "player_name": name, "participants": [player_id], "headline": headline, "summary": summary, "tone": "negative", "visibility": "public", "knowledge_type": "fact", "public_knowledge_level": "confirmed", "source_label": "League Desk", "incident_family": "major_player_conduct", "evidence": {"availability": availability, "readiness": readiness, "mental_ovr": mental}}
    storyline = _u_record_storyline(session, event=event, headline=headline, summary=summary, cause_type=event_type, category="major_news", heat=100 if event_type == "PLAYER_DEATH" else 94, public=True)
    # Team-wide shock for the most serious player events.
    tm = (getattr(session, "team_by_id", None) or {}).get(team_id)
    st = getattr(tm, "state", None) if tm is not None else None
    if st is not None:
        try:
            shock = 0.20 if event_type == "PLAYER_DEATH" else 0.07
            st.team_morale = _clamp(float(getattr(st, "team_morale", 0.5)) - shock)
            st.organizational_pressure = _clamp(float(getattr(st, "organizational_pressure", 0.5)) + (0.20 if event_type != "PLAYER_DEATH" else 0.12))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if storyline:
        event["storyline_id"] = storyline.get("storyline_id")
    _u_append_event(session, {**event, "calendar_day": day, "calendar_iso": iso})
    _u_notify_user_event(session, event, presentation_level=4, force_league=True)
    state["generated"] = generated + 1
    state["last_event_day"] = day
    ids = list(state.get("event_ids") or [])
    ids.append(event_id)
    state["event_ids"] = ids[-10:]
    session.universe_major_event_state = state
    return 1


def _u_tick_player_life(session: Any, team_id: str, entity: Dict[str, Any], rng: random.Random, days: int = 1) -> None:
    """State simulation only. Actual discrete life events are generated separately by V3.

    ``days`` compounds the per-day pulls when one tick covers several days (bulk sims)."""
    day, iso, season = _u_current_meta(session)
    if int(entity.get("last_tick_day", -1) or -1) == day:
        return
    span = max(1, int(days))

    def pull(rate: float) -> float:
        return 1.0 - (1.0 - rate) ** span

    state = entity.get("state") or {}
    life = entity.get("life") or {}
    personality = entity.get("personality") or {}
    state["character_modifier"] = round(float(state.get("character_modifier", 0) or 0) * (0.992 ** span), 3)
    previous_role = float(state.get("role_satisfaction", 58))
    role_target = _u_infer_role_satisfaction(session, team_id, entity)
    state["role_satisfaction"] = _u_clip(previous_role + (role_target - previous_role) * pull(0.18))
    home_stability = float(life.get("home_stability", 65))
    relocation = float(life.get("relocation_strain", 15))
    sleep = float(life.get("sleep_quality", 68))
    personal_target = _u_clip(30 + relocation * 0.30 + max(0, 60 - home_stability) * 0.36 + max(0, 62 - sleep) * 0.28)
    held = _meeting_hold_active(entity, _u_current_meta(session)[0])
    stress_keep = 0.94 if held else 0.86
    stress_pull = 0.06 if held else 0.14
    jitter = rng.uniform(-0.4, 0.4) if held else rng.uniform(-1.8, 1.8)
    stress_pull = pull(stress_pull)
    stress_keep = 1.0 - stress_pull
    state["personal_stress"] = _u_clip(float(state.get("personal_stress", 30)) * stress_keep + personal_target * stress_pull + jitter)
    if held:
        anchor_energy = float((entity.get("meeting_hold") or {}).get("energy") or state.get("energy", 70))
        state["energy"] = _u_clip(float(state.get("energy", 70)) * 0.92 + anchor_energy * 0.08)
    else:
        state["energy"] = _u_clip(float(state.get("energy", 70)) + (sleep - 65) * 0.035 - float(state.get("personal_stress", 30)) * 0.012 + rng.uniform(-1.2, 1.2))
    focus_formula = 48 + float(state.get("confidence", 55)) * 0.24 + float(state.get("energy", 70)) * 0.20 - float(state.get("personal_stress", 30)) * 0.14
    if held:
        state["focus"] = _u_clip(float(state.get("focus", 60)) * 0.82 + focus_formula * 0.18)
    else:
        state["focus"] = _u_clip(focus_formula)
    life["relocation_strain"] = _u_clip(relocation - 0.18 * span)
    life["community_connection"] = _u_clip(float(life.get("community_connection", 35)) + rng.uniform(0, 0.25) * span)
    life["current_note"] = "Travel and home responsibilities are competing with hockey focus." if float(state.get("personal_stress", 0)) >= 68 else "Home life is stable."
    concerns = entity.get("concerns") or {}
    role_concern = concerns.get("role") or {}
    role_concern["trend"] = round(float(state.get("role_satisfaction", 58)) - previous_role, 2)
    role_concern["satisfaction"] = float(state.get("role_satisfaction", 58))
    concerns["role"] = role_concern
    home_concern = concerns.get("home_life") or {}
    home_before = float(home_concern.get("satisfaction", 65))
    home_after = _u_clip(home_stability - relocation * 0.35)
    home_concern.update({"satisfaction": home_after, "trend": round(home_after - home_before, 2)})
    concerns["home_life"] = home_concern
    contract_model = _u_contract_satisfaction(session, _player_from_roster(session, str(entity.get("player_id") or "")), entity, season)
    contract_concern = concerns.get("contract") or {}
    old_contract = float(contract_concern.get("satisfaction", 55))
    contract_after = float(contract_model["satisfaction"])
    contract_concern.update({"satisfaction": contract_after, "trend": round(contract_after - old_contract, 2), "model": contract_model})
    concerns["contract"] = contract_concern
    w, l, o, _ = _team_record(session, team_id)
    gp = w + l + o
    points_pct = (w * 2 + o) / max(2, gp * 2)
    winning = concerns.get("winning") or {}
    old_win = float(winning.get("satisfaction", 55))
    win_after = _u_clip(25 + points_pct * 70)
    winning.update({"satisfaction": win_after, "trend": round(win_after - old_win, 2)})
    concerns["winning"] = winning
    belonging = concerns.get("team_belonging") or {}
    old_belong = float(belonging.get("satisfaction", 60))
    belong_after = float(state.get("belonging", 60))
    belonging.update({"satisfaction": belong_after, "trend": round(belong_after - old_belong, 2)})
    concerns["team_belonging"] = belonging
    entity["top_concerns"] = sorted([{"id": key, **value, "pressure": round(float(value.get("importance", 50)) * (100 - float(value.get("satisfaction", 50))) / 100, 1)} for key, value in concerns.items()], key=lambda row: (-float(row.get("pressure", 0)), row["id"]))[:3]
    _u_tick_mental_wellbeing(entity, day)
    try:
        from app.sim_engine.franchise.player_agent_engine import ensure_player_agent  # noqa: WPS433

        player_obj = _player_from_roster(session, str(entity.get("player_id") or ""))
        agent_id = ""
        if player_obj is not None:
            agent_id = str((ensure_player_agent(player_obj, session) or {}).get("id") or "")
        agent_trust = _u_agent_org_trust(session, agent_id, str(team_id)) if agent_id else 55.0
    except Exception:
        agent_trust = 55.0
    room = (getattr(session, "universe_locker_rooms", None) or {}).get(str(team_id)) or {}
    entity["human_pressure"] = _u_compute_human_pressure(entity, room=room, agent_org_trust=agent_trust)
    entity["state"] = state
    entity["life"] = life
    entity["concerns"] = concerns
    entity["last_tick_day"] = day
    entity["last_updated_iso"] = iso


def narrative_universe_v2_daily_pass(session: Any, calendar_idx: int, day_meta: Dict[str, Any], rng: Optional[random.Random] = None) -> Dict[str, Any]:
    """V3 daily director: lives, meetings, trade-demand deadlines, minor events and 3-5 league-wide major events."""
    _u_migrate_v2(session)
    if _int_attr(session, "_universe_last_daily_tick") == int(calendar_idx):
        return {"already_processed": True, "calendar_day": int(calendar_idx), "generated_interactions": 0}
    entities = _u_sync_player_entities(session)
    season = int(getattr(session, "season_calendar_year", 2025) or 2025)
    local_rng = rng or random.Random(_u_seed("universe_daily_v3", season, calendar_idx, getattr(session, "user_team_id", "")))
    # Bulk sims run this director once per UNIVERSE_BULK_PASS_EVERY_DAYS: day-counted
    # timers must advance by the days actually elapsed, not by one per pass (a 5-day
    # readiness hit used to last ~35 days in a sim-to-date).
    last_tick = _int_attr(session, "_universe_last_daily_tick")
    elapsed_days = max(1, min(60, int(calendar_idx) - last_tick)) if last_tick >= 0 else 1
    readiness_expired = _u_tick_readiness_modifiers(session, elapsed_days)
    availability_cleared = _u_tick_player_availability_days(session, elapsed_days)
    for team_id, player in _u_all_players(session):
        entity = entities.get(str(getattr(player, "id", "") or ""))
        if entity:
            _u_tick_player_life(session, team_id, entity, local_rng, elapsed_days)
    for team_id in (getattr(session, "team_by_id", None) or {}).keys():
        _u_rebuild_locker_room(session, str(team_id))
    try:
        from app.sim_engine.franchise.player_mind import tick_minds  # noqa: WPS433

        tick_minds(session, elapsed_days)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from app.sim_engine.franchise.development_goals import tick as _tick_goals  # noqa: WPS433

        _tick_goals(session, elapsed_days)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    minor_life =_u_generate_minor_life_events(session, local_rng, elapsed_days)
    try:
        _u_cpu_morale_management(session, local_rng)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    followups = _process_storyline_followups(session)
    expired = _u_expire_interactions(session)
    _expire_gm_meetings(session)
    try:
        expire_press_conferences(session)
        reconcile_requires_action(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        maybe_schedule_season_presser(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    interactions = _u_generate_daily_interactions(session, local_rng)
    cpu_meetings = 0
    try:
        from app.sim_engine.franchise.cpu_meetings import run_cpu_meetings  # noqa: WPS433

        _plans.tick_farm(session, elapsed_days)
        cpu_meetings = run_cpu_meetings(session, local_rng, elapsed_days)
    except Exception:
        _swallowed_log.warning("CPU club meetings failed", exc_info=True)
    try:
        _u_teammate_chatter(session, local_rng, elapsed_days)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    trade_demands_created = _u_maybe_create_trade_demand_from_state(session, local_rng)
    trade_demand_tick = _u_tick_trade_demands(session, local_rng)
    major_events = _u_run_major_league_event_pass(session, local_rng, elapsed_days)
    social_created = _u_generate_ambient_social(session, local_rng)
    promise_counts = _u_tick_promises(session)
    coverage_stats: Dict[str, Any] = {}
    try:
        from app.sim_engine.franchise.storyline_coverage import run_coverage_daily_pass  # noqa: WPS433
        coverage_stats = run_coverage_daily_pass(session, local_rng)
    except Exception:
        coverage_stats = {}
    user_team_id = str(getattr(session, "user_team_id", "") or "")
    user_room = (getattr(session, "universe_locker_rooms", None) or {}).get(user_team_id) or {}
    snapshots = list(getattr(session, "universe_daily_snapshots", None) or [])
    snapshots.append({"calendar_day": int(calendar_idx), "calendar_iso": str(day_meta.get("iso") or ""), "team_id": user_team_id, "culture": dict(user_room.get("culture") or {}), "pending_interactions": len(getattr(session, "universe_interaction_queue", None) or []), "minor_life_events": minor_life, "major_events": major_events})
    session.universe_daily_snapshots = snapshots[-120:]
    session._universe_last_daily_tick = int(calendar_idx)
    return {
        "already_processed": False,
        "calendar_day": int(calendar_idx),
        "player_entities": len(entities),
        "locker_rooms": len(getattr(session, "universe_locker_rooms", None) or {}),
        "generated_interactions": interactions,
        "cpu_meetings": cpu_meetings,
        "minor_life_events": minor_life,
        "storyline_followups": followups,
        "major_league_events": major_events,
        "trade_demands_created": trade_demands_created,
        "trade_demands_active": trade_demand_tick["active"],
        "trade_demands_leaked": trade_demand_tick["leaked"],
        "expired_interactions": expired,
        "readiness_modifiers_expired": readiness_expired,
        "availability_cleared": availability_cleared,
        "ambient_social_created": social_created,
        "promises_kept": promise_counts["kept"],
        "promises_broken": promise_counts["broken"],
        "pending_interactions": len(getattr(session, "universe_interaction_queue", None) or []),
        "coverage": coverage_stats,
    }


def build_universe_game_context(
    session: Any,
    team_id: str,
    opponent_id: str = "",
    game_meta: Optional[Dict[str, Any]] = None,
    *,
    _sync_only_team_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """V3 sim bridge with effective OVR and stat-specific fingerprints for realData generation."""
    migrate_session_storyline_state(session)
    if _sync_only_team_ids is not None:
        _u_sync_player_entities(session, refresh_team_ids=_sync_only_team_ids)
    else:
        _u_sync_player_entities(session)
    room = _u_rebuild_locker_room(session, str(team_id))
    culture = room.get("culture") or {}
    entities = getattr(session, "universe_players", None) or {}
    player_modifiers: Dict[str, Dict[str, Any]] = {}
    hidden_contributors: List[Dict[str, Any]] = []
    risks: List[Dict[str, Any]] = []
    glue_count = 0
    disruptor_tax = 0.0
    readiness_team_tax = 0.0
    for player in _u_team_players(session, str(team_id)):
        player_id = str(getattr(player, "id", "") or "")
        entity = entities.get(player_id) or {}
        state = entity.get("state") or {}
        personality = entity.get("personality") or {}
        niches = _u_niche_ids(entity)
        morale = float(state.get("morale", 55))
        confidence = float(state.get("confidence", 55))
        focus = float(state.get("focus", 60))
        energy = float(state.get("energy", 70))
        character = float(personality.get("character", 55))
        role_satisfaction = float(state.get("role_satisfaction", 55))
        mental = _u_mental_ovr(entity, player)
        effort = (morale - 50) * 0.028 + (focus - 50) * 0.024 + (energy - 65) * 0.018
        composure = (confidence - 50) * 0.028 + (float(personality.get("resilience", 50)) - 50) * 0.022 + (mental - 55) * 0.010
        discipline = (character - 50) * 0.016 - max(0, float(personality.get("volatility", 50)) - 55) * 0.028
        passing = 0.0
        defensive_effort = 0.0
        penalty_risk = 0.0
        if character < 45 and role_satisfaction < 46:
            defensive_effort -= (45 - character) * 0.020 + (46 - role_satisfaction) * 0.014
            passing -= max(0, float(personality.get("ego", 50)) - 60) * 0.014
            penalty_risk += max(0, float(personality.get("volatility", 50)) - 58) * 0.018
            disruptor_tax += float(entity.get("disruption_risk", 0)) * 0.00032
            risks.append({"player_id": player_id, "player_name": entity.get("player_name"), "risk": "Frustration may become selfish decisions", "severity": round(float(entity.get("disruption_risk", 0)), 1)})
        for ability in entity.get("niche_abilities") or []:
            tier_mult = 0.72 + int(ability.get("tier", 1) or 1) * 0.28
            game = ability.get("game_effects") or {}
            effort += float(game.get("effort", 0)) * tier_mult
            effort = max(effort, float(game.get("effort_floor", -99)) * tier_mult)
            composure += float(game.get("composure", 0)) * tier_mult
            discipline += float(game.get("discipline", 0)) * tier_mult
            passing += float(game.get("passing", 0)) * tier_mult
            defensive_effort += float(game.get("defensive_effort", 0)) * tier_mult
            penalty_risk += float(game.get("penalty_risk", 0)) * tier_mult
        if any(n in niches for n in ("glue_guy", "mentor", "peacemaker", "culture_carrier", "quiet_professional")):
            glue_count += 1
        temporary = _u_active_modifiers(session, player_id)
        readiness = _u_active_readiness(session, player_id)
        readiness_ovr = float(readiness.get("ovr_delta", 0) or 0)
        readiness_stats = dict(readiness.get("stat_modifiers") or {})
        readiness_team_tax += max(0.0, -readiness_ovr) * 0.00045
        overall_equivalent = effort * 0.36 + composure * 0.22 + discipline * 0.14 + passing * 0.14 + defensive_effort * 0.14 + readiness_ovr
        specific = {
            "shooting": readiness_stats.pop("shooting", 0.0),
            "shot_accuracy": readiness_stats.pop("shot_accuracy", 0.0),
            "puck_control": readiness_stats.pop("puck_control", 0.0),
            "offensive_awareness": readiness_stats.pop("offensive_awareness", 0.0),
            "defensive_awareness": readiness_stats.pop("defensive_awareness", 0.0),
            "speed": readiness_stats.pop("speed", 0.0),
            "agility": readiness_stats.pop("agility", 0.0),
            "stamina": readiness_stats.pop("stamina", 0.0),
            "faceoffs": readiness_stats.pop("faceoffs", 0.0),
            "goalie_positioning": readiness_stats.pop("goalie_positioning", readiness_stats.pop("positioning", 0.0)),
            "rebound_control": readiness_stats.pop("rebound_control", 0.0),
            "shot_involvement": readiness_stats.pop("shot_involvement", readiness_ovr * 0.016),
            "assist_involvement": readiness_stats.pop("assist_involvement", readiness_ovr * 0.014),
            "turnover_risk": readiness_stats.pop("turnover_risk", max(0.0, -readiness_ovr) * 0.010),
            "toi_readiness": readiness_stats.pop("toi_readiness", readiness_ovr * 0.010),
        }
        player_modifiers[player_id] = {
            "available": universe_player_is_available(session, player_id),
            "mental_ovr": round(mental, 2),
            "readiness_ovr_delta": round(readiness_ovr, 2),
            "effort": round(effort, 3),
            "composure": round(composure, 3),
            "discipline": round(discipline, 3),
            "passing": round(passing, 3),
            "defensive_effort": round(defensive_effort, 3),
            "penalty_risk": round(max(0.0, penalty_risk + max(0.0, -readiness_ovr) * 0.004), 3),
            "overall_equivalent": round(max(-8.0, min(8.0, overall_equivalent)), 3),
            **specific,
            **readiness_stats,
            **temporary,
        }
        if float(entity.get("overall", 99)) < 80 and float(entity.get("room_value", 0)) >= 70:
            hidden_contributors.append({"player_id": player_id, "player_name": entity.get("player_name"), "overall": entity.get("overall"), "room_value": entity.get("room_value"), "impact": "Raises the emotional and effort floor of teammates"})
    unity = float(culture.get("unity", 50))
    tension = float(culture.get("tension", 35))
    confidence = float(culture.get("confidence", 50))
    leadership = float(culture.get("leadership", 50))
    accountability = float(culture.get("accountability", 50))
    win_delta = ((unity - 50) * 0.00115 + (confidence - 50) * 0.00088 + (leadership - 50) * 0.00062 + (accountability - 50) * 0.00048 - max(0, tension - 35) * 0.00120 + min(0.028, glue_count * 0.0032) - disruptor_tax - min(0.08, readiness_team_tax))
    win_delta = max(-0.16, min(0.16, win_delta))
    context_id = str((game_meta or {}).get("game_id") or f"gamectx_{team_id}_{_u_current_meta(session)[0]}")
    context = {
        "id": context_id,
        "team_id": str(team_id),
        "opponent_id": str(opponent_id or ""),
        "calendar_day": _u_current_meta(session)[0],
        "win_probability_delta": round(win_delta, 4),
        "team_modifiers": {"chemistry": round((unity - 50) / 25, 3), "composure": round((confidence + leadership - 100) / 50, 3), "discipline": round((accountability - tension) / 50, 3), "effort_floor": round((accountability + unity - 100) / 55, 3)},
        "player_modifiers": player_modifiers,
        "hidden_contributors": hidden_contributors,
        "character_risks": risks,
        "locker_room_snapshot": dict(culture),
        "explanation": f"Locker-room, mental and readiness state changes win probability by {win_delta * 100:+.1f} percentage points.",
    }
    contexts = dict(getattr(session, "universe_game_contexts", None) or {})
    contexts[context_id] = context
    session.universe_game_contexts = dict(list(contexts.items())[-60:])
    return context


def _fallout_team_label(session: Any, team_id: Any) -> Dict[str, Any]:
    tid = str(team_id or "")
    by_id = getattr(session, "team_by_id", None) or {}
    team = by_id.get(tid)
    if team is None and tid.isdigit():
        team = by_id.get(int(tid))
    city = str(getattr(team, "city", "") or "") if team is not None else ""
    nick = str(getattr(team, "name", "") or "") if team is not None else ""
    name = f"{city} {nick}".strip() or tid
    abbr = str(getattr(team, "abbreviation", "") or getattr(team, "abbr", "") or "") if team is not None else ""
    return {"team_id": tid, "team_name": name, "team_abbr": abbr, "is_user": tid == str(getattr(session, "user_team_id", "") or "")}


def _active_nhl_suspensions(session: Any) -> List[Dict[str, Any]]:
    """NHLers currently sitting games: on-ice discipline plus off-ice conduct bans."""
    rows: List[Dict[str, Any]] = []
    seen: set = set()
    teams = getattr(session, "team_by_id", None) or {}
    try:
        from app.sim_engine.franchise.conduct_incidents import list_league_suspensions

        for row in list_league_suspensions(session, team_by_id=teams):
            if not isinstance(row, dict):
                continue
            games = int(row.get("games_remaining") or 0)
            if games <= 0:
                continue
            pid = str(row.get("player_id") or "")
            seen.add(pid)
            rows.append(dict(row))
    except Exception:
        _swallowed_log.debug("suspension list failed", exc_info=True)
    store = getattr(session, "universe_player_availability", None) or {}
    uplayers = getattr(session, "universe_players", None) or {}
    for tid, team in teams.items():
        abbr = str(getattr(team, "abbreviation", None) or getattr(team, "abbr", None) or tid)
        for pl in list(getattr(team, "roster", None) or []):
            pid = str(getattr(pl, "id", "") or "")
            if not pid or pid in seen:
                continue
            try:
                games = int(getattr(pl, "_world_conduct_games_remaining", 0) or 0)
            except (TypeError, ValueError):
                games = 0
            if games <= 0:
                continue
            avail = store.get(pid) if isinstance(store, dict) else None
            avail = avail if isinstance(avail, dict) else {}
            ent = uplayers.get(pid) if isinstance(uplayers, dict) else None
            ent = ent if isinstance(ent, dict) else {}
            ident = getattr(pl, "identity", None)
            name = str(
                avail.get("player_name")
                or getattr(ident, "name", None)
                or getattr(pl, "name", None)
                or ent.get("player_name")
                or pid
            )
            rows.append({
                "player_id": pid,
                "player_name": name,
                "team_id": str(tid),
                "team_abbr": abbr,
                "category": str(avail.get("status") or getattr(pl, "_world_conduct_status", None) or "Suspended"),
                "reason": str(avail.get("reason") or "League suspension"),
                "games_remaining": games,
                "games_initial": games,
                "status": "serving",
            })
            seen.add(pid)
    rows.sort(key=lambda r: (-int(r.get("games_remaining") or 0), str(r.get("player_name") or "")))
    return rows


def _enrich_fallout_payload(session: Any, base: Dict[str, Any]) -> None:
    """Fallout tab: names instead of raw ids, and which rows belong to the user's club."""
    uplayers = getattr(session, "universe_players", None) or {}
    season_now = _u_current_meta(session)[2]
    sanctions = []
    for row in list(base.get("team_sanctions") or []):
        if not isinstance(row, dict):
            continue
        r = dict(row)
        r.update(_fallout_team_label(session, r.get("team_id")))
        try:
            ssn = int(r.get("season") or 0)
        except (TypeError, ValueError):
            ssn = 0
        # A fine from a past season is history. Only this season's penalty is still hanging.
        if ssn and ssn < int(season_now):
            r["active"] = False
        sanctions.append(r)
    base["team_sanctions"] = sanctions
    picks = []
    for row in list(base.get("forfeited_picks") or []):
        if not isinstance(row, dict):
            continue
        r = dict(row)
        r.update(_fallout_team_label(session, r.get("team_id")))
        picks.append(r)
    base["forfeited_picks"] = picks
    caps = []
    for tid, amt in dict(base.get("cap_penalties") or {}).items():
        try:
            val = float(amt or 0)
        except (TypeError, ValueError):
            continue
        if val <= 0:
            continue
        r = {"amount_m": round(val, 2)}
        r.update(_fallout_team_label(session, tid))
        caps.append(r)
    # Season-scoped rows straight from what the cap snapshot charges (team ledger), so
    # an expired penalty from last season no longer reads as if it still bites.
    season_now = _u_current_meta(session)[2]
    seasonal: List[Dict[str, Any]] = []
    for sanction in sanctions:
        try:
            amt = float(sanction.get("cap_penalty_m") or 0.0)
            ssn = int(sanction.get("season") or season_now)
        except (TypeError, ValueError):
            continue
        if amt <= 0:
            continue
        applied_cap = (sanction.get("applied") or {}).get("cap") if isinstance(sanction.get("applied"), dict) else None
        r = {
            "sanction_id": sanction.get("id"),
            "amount_m": round(amt, 2),
            "season": ssn,
            "season_label": f"{ssn}-{(ssn + 1) % 100:02d}",
            "status": "active" if ssn == season_now else ("expired" if ssn < season_now else "pending"),
            "applied": bool(applied_cap),
            "event_type": sanction.get("event_type"),
        }
        r.update(_fallout_team_label(session, sanction.get("team_id")))
        seasonal.append(r)
    base["cap_penalty_rows"] = seasonal if seasonal else caps
    base["fallout_season"] = season_now
    base["fallout_season_label"] = f"{season_now}-{(season_now + 1) % 100:02d}"
    avail: Dict[str, Any] = {}
    for pid, row in dict(base.get("player_availability") or {}).items():
        if not isinstance(row, dict):
            continue
        r = dict(row)
        pobj = _player_from_roster(session, str(pid))
        ent = uplayers.get(str(pid)) if isinstance(uplayers, dict) else None
        ent = ent if isinstance(ent, dict) else {}
        if not r.get("player_name"):
            nm = ""
            if pobj is not None:
                nm = str(getattr(getattr(pobj, "identity", None), "name", None) or getattr(pobj, "name", "") or "")
            r["player_name"] = nm or str(ent.get("name") or ent.get("player_name") or "")
        tid = r.get("team_id") or ent.get("team_id") or (getattr(pobj, "team_id", None) if pobj is not None else None)
        if tid:
            r.update(_fallout_team_label(session, tid))
        if pobj is not None:
            # Fallout cards show the face of who is sitting (real NHL photo when known).
            try:
                from app.sim_engine.generation.player_headshots import merge_headshot_into_row  # noqa: WPS433

                r = merge_headshot_into_row(r, pobj)
                r.setdefault("position", str(getattr(pobj, "position", "") or getattr(getattr(pobj, "identity", None), "position", "") or ""))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            r["player_id"] = str(pid)
        avail[str(pid)] = r
    base["player_availability"] = avail
    try:
        base["nhl_suspensions"] = _active_nhl_suspensions(session)
    except Exception:
        _swallowed_log.debug("nhl suspension fallout failed", exc_info=True)
        base["nhl_suspensions"] = []


# Extend the existing V2 payload instead of replacing its UI contract.
_UNIVERSE_V2_PAYLOAD_BEFORE_V3 = build_narrative_universe_v2_payload

def build_narrative_universe_v2_payload(session: Any) -> Dict[str, Any]:
    base = dict(_UNIVERSE_V2_PAYLOAD_BEFORE_V3(session) or {})
    state = dict(getattr(session, "universe_major_event_state", None) or {})
    base.update(
        {
            "universe_engine_version": UNIVERSE_ENGINE_VERSION,
            "trade_demands": list(getattr(session, "universe_trade_demands", None) or [])[-30:],
            "team_sanctions": list(getattr(session, "universe_team_sanctions", None) or [])[-30:],
            "cap_penalties": dict(getattr(session, "universe_cap_penalties", None) or {}),
            "forfeited_picks": list(getattr(session, "universe_forfeited_picks", None) or [])[-30:],
            "player_availability": dict(getattr(session, "universe_player_availability", None) or {}),
            "agent_org_relationships": dict(getattr(session, "universe_agent_org_relationships", None) or {}),
            "major_event_budget": state,
        }
    )
    user_tid = str(getattr(session, "user_team_id", "") or "")
    dossiers: Dict[str, Any] = {}
    for row in list(base.get("players") or []):
        pid = str(row.get("player_id") or "")
        if not pid or str(row.get("team_id") or "") != user_tid:
            continue
        entity = (getattr(session, "universe_players", None) or {}).get(pid) or row
        player_obj = _player_from_roster(session, pid)
        dossiers[pid] = build_human_dossier_payload(session, entity, player_obj, include_private=True)
    if dossiers:
        base["human_dossiers"] = dossiers
        if not base.get("player_dossiers"):
            base["player_dossiers"] = list(dossiers.values())
    try:
        _enrich_fallout_payload(session, base)
    except Exception as exc:
        _log.warning("fallout enrich failed: %s", exc)
    try:
        base["player_meetings"] = build_player_meetings_payload(session)
    except Exception as exc:
        _log.warning("player_meetings payload failed: %s", exc)
        base["player_meetings"] = {}
    return base


# ========================= PLAYER MEETINGS / GM RELATIONSHIP SYSTEM =========================

GM_MEETING_HISTORY_MAX = 120
GM_MEETING_PRAISE_COOLDOWN_DAYS = 12
GM_MEETING_DEFAULT_COOLDOWN_DAYS = 6
GM_MEETING_NTC_COOLDOWN_DAYS = 21


def _ensure_gm_meeting_state(session: Any) -> None:
    if not hasattr(session, "gm_meeting_history") or session.gm_meeting_history is None:
        session.gm_meeting_history = []
    if not hasattr(session, "gm_active_meetings") or session.gm_active_meetings is None:
        session.gm_active_meetings = {}


def _gm_user_org_players(session: Any) -> List[Tuple[str, Any, str]]:
    """(player_id, player_obj, roster_bucket) for the meeting club's NHL + AHL."""
    utid = _meeting_team_id(session)
    by_id = getattr(session, "team_by_id", None) or {}
    team = by_id.get(utid)
    if team is None:
        raw = getattr(session, "user_team_id", None)
        team = by_id.get(raw)
    if team is None and utid.isdigit():
        team = by_id.get(int(utid))
    if team is None:
        return []
    rows: List[Tuple[str, Any, str]] = []
    seen: set = set()
    for bucket in ("roster", "ahl_roster", "injured_reserve", "scratches"):
        for player in getattr(team, bucket, None) or []:
            pid = str(getattr(player, "id", "") or "")
            if not pid or pid in seen or getattr(player, "retired", False):
                continue
            seen.add(pid)
            rows.append((pid, player, bucket or "roster"))
    return rows


def _gm_entity(session: Any, player_id: str) -> Dict[str, Any]:
    migrate_session_storyline_state(session)
    _u_sync_player_entities(session, player_id=str(player_id))
    entities = getattr(session, "universe_players", None) or {}
    entity = entities.get(str(player_id))
    if entity is None:
        player = _player_from_roster(session, str(player_id))
        if player is None:
            return {}
        utid = str(getattr(session, "user_team_id", "") or "")
        entity = _u_create_player_entity(session, utid, player)
        entities[str(player_id)] = entity
        session.universe_players = entities
    return entity


def _gm_extension_years(player: Any) -> int:
    """Years on an already-signed extension that starts after the current deal."""
    try:
        from services.contract_economy import normalize_contract_payload  # noqa: WPS433

        c = normalize_contract_payload(player) or {}
    except Exception:
        c = getattr(player, "contract", None) or {}
        c = c if isinstance(c, dict) else {}
    pe = c.get("pending_extension") if isinstance(c, dict) else None
    if not isinstance(pe, dict):
        return 0
    try:
        if float(pe.get("aav_m") or pe.get("cap_hit_m") or 0) <= 0:
            return 0
        return max(0, int(pe.get("years_remaining") or pe.get("years") or 0))
    except (TypeError, ValueError):
        return 0


def _gm_contract_info(player: Any) -> Dict[str, Any]:
    info = _gm_contract_info_base(player)
    # A player who already signed his extension is not heading to free agency (D2).
    ext = _gm_extension_years(player) if player is not None else 0
    if ext > 0:
        info["current_years_remaining"] = info.get("years_remaining")
        info["years_remaining"] = float(info.get("years_remaining") or 0) + ext
        info["expiring"] = False
        info["has_extension"] = True
        info["extension_years"] = ext
    return info


def _gm_contract_info_base(player: Any) -> Dict[str, Any]:
    try:
        from services.contract_economy import (  # noqa: WPS433
            _contract_years_remaining,
            has_nmc,
            has_ntc,
            player_cap_hit_millions,
        )

        yrs = float(_contract_years_remaining(player))
        nmc = bool(has_nmc(player))
        full_ntc = bool(has_ntc(player))
        try:
            from services.contract_economy import _modified_ntc_team_count

            modified = _modified_ntc_team_count(player) > 0
        except Exception:
            modified = False
        if nmc:
            label = "NMC"
        elif modified:
            label = "M-NTC"
        elif full_ntc:
            label = "NTC"
        else:
            label = "None"
        return {
            "years_remaining": yrs,
            "aav_m": float(player_cap_hit_millions(player) or 0),
            "expiring": yrs <= 1.05,
            "has_ntc": full_ntc,
            "has_nmc": nmc,
            "has_trade_protection": full_ntc or nmc or modified,
            "clause_label": label,
        }
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    c = getattr(player, "contract", None) or {}
    if not isinstance(c, dict):
        c = {}
    clause = str(c.get("clause") or c.get("clause_type") or c.get("ntc_mode") or "").upper()
    modified = "M-NTC" in clause or "MNTC" in clause or "MODIFIED" in clause or int(c.get("modified_no_trade_teams") or 0) > 0
    has_nmc = bool(c.get("no_move_clause") or c.get("nmc") or (not modified and ("NMC" in clause or "NO MOVE" in clause)))
    has_ntc = bool(
        not has_nmc and not modified and (
            c.get("no_trade_clause") or c.get("ntc") or "NO TRADE" in clause or (clause == "NTC" or clause.endswith(" NTC"))
        )
    )
    years_left = float(c.get("years_remaining") or c.get("term_years_remaining") or 0)
    expiring = years_left <= 1.05
    return {
        "years_remaining": years_left,
        "aav_m": float(c.get("aav_m") or c.get("cap_hit_m") or 0),
        "expiring": expiring,
        "has_ntc": has_ntc,
        "has_nmc": has_nmc,
        "has_trade_protection": has_ntc or has_nmc,
        "clause_label": "NMC" if has_nmc else ("M-NTC" if modified else ("NTC" if has_ntc else "None")),
    }


_ICE_PROMISE_BY_TOPIC = {
    "discuss_ice_time": "role_opportunity",
    "offer_increased_ice_time": "role_opportunity",
    "explain_reduced_ice_time": "role_opportunity",
    "discuss_line_assignment": "role_opportunity",
    "discuss_promotion": "role_opportunity",
    "offer_pp_opportunity": "power_play_opportunity",
    "explain_pp_removal": "power_play_opportunity",
    "offer_pk_opportunity": "penalty_kill_opportunity",
    "discuss_goalie_workload": "goalie_start_opportunity",
}


def _meeting_team_id(session: Any) -> str:
    """The club holding the meeting: yours, or a CPU club while cpu_meetings runs one."""
    return str(getattr(session, "_meeting_club_id", None) or getattr(session, "user_team_id", "") or "")


# Conversations that give a permanent gain: one a season, so repeating them is not a way to raise a player.
GM_ONCE_PER_SEASON = frozenset({"set_development_priority", "discuss_development_plan"})


def _gm_on_cooldown(entity: Dict[str, Any], interaction_type: str, day: int) -> bool:
    cooldowns = dict(entity.get("meeting_cooldowns") or {})
    last = int(cooldowns[interaction_type]) if cooldowns.get(interaction_type) is not None else -999
    if last > day:
        return False  # the calendar restarted: that was last season
    if interaction_type in GM_ONCE_PER_SEASON and last >= 0:
        return True
    extra = GM_MEETING_PRAISE_COOLDOWN_DAYS if interaction_type == "praise_performance" else GM_MEETING_NTC_COOLDOWN_DAYS if interaction_type == "ask_ntc_waiver" else GM_MEETING_DEFAULT_COOLDOWN_DAYS
    return day - last < extra


def _gm_set_cooldown(entity: Dict[str, Any], interaction_type: str, day: int) -> None:
    cooldowns = dict(entity.get("meeting_cooldowns") or {})
    cooldowns[str(interaction_type)] = int(day)
    entity["meeting_cooldowns"] = cooldowns


def _gm_broken_promises(session: Any, player_id: str) -> int:
    return sum(
        1
        for p in (getattr(session, "universe_promises", None) or [])
        if str(p.get("player_id") or "") == str(player_id) and str(p.get("status") or "") == "broken"
    )


def _gm_attention_cleared(entity: Dict[str, Any], day: int) -> bool:
    return int(entity.get("meeting_attention_cleared_until_day") or 0) > int(day)


def _gm_mark_attention_addressed(session: Any, player_id: str, *, days: int = 21, swing: float = 0.0) -> None:
    if not player_id:
        return
    entity = _gm_entity(session, player_id)
    if not entity:
        return
    day = _u_current_meta(session)[0]
    entity["last_gm_meeting_resolved_day"] = int(day)
    if float(swing) < -1.0:
        return
    entity["meeting_attention_cleared_until_day"] = int(day) + int(days)


def _gm_should_flag_attention(
    *,
    requested: bool,
    cleared: bool,
    rel: Dict[str, Any],
    row: Dict[str, Any],
) -> bool:
    """Only flag players who truly need a GM conversation — not every low-morale roster member."""
    if requested:
        return True
    if cleared:
        return False
    if int(row.get("broken_promise_count") or 0) > 0:
        return True
    if row.get("trade_concern"):
        return True
    label = str(rel.get("label") or "")
    if label in ("Strained", "Broken"):
        return True
    if row.get("has_active_promise") and label in ("Strained", "Broken", "Neutral"):
        gm_trust = int(rel.get("gm_trust") or 55)
        if gm_trust < 48:
            return True
    return False


def _gm_attention_reasons(
    requested: bool,
    rel: Dict[str, Any],
    row: Dict[str, Any],
) -> List[Dict[str, Any]]:
    reasons: List[Dict[str, Any]] = []
    if requested:
        reasons.append({"code": "requested", "label": "Requested a private meeting"})
    broken = int(row.get("broken_promise_count") or 0)
    if broken:
        reasons.append(
            {
                "code": "broken_promise",
                "label": f"{broken} broken promise{'s' if broken != 1 else ''}",
            }
        )
    if row.get("trade_concern"):
        reasons.append({"code": "trade_rumor", "label": "Active trade rumor heat"})
    if row.get("has_active_promise"):
        reasons.append({"code": "open_promise", "label": "Open management promise"})
    label = str(rel.get("label") or "")
    if label in ("Strained", "Broken"):
        reasons.append({"code": "relationship", "label": f"{label} relationship with management"})
    morale = int(rel.get("morale") or 55)
    if morale <= 32:
        reasons.append({"code": "low_morale", "label": f"Morale critically low ({morale})"})
    return reasons


def _gm_meeting_trigger_reasons(ctx: Dict[str, Any], interaction_type: str) -> List[Dict[str, Any]]:
    reasons: List[Dict[str, Any]] = []
    state = dict(ctx.get("state") or {})
    rel = dict(ctx.get("relationship") or {})

    def add(code: str, label: str, stat: Optional[str] = None, value: Optional[float] = None) -> None:
        reasons.append(
            {
                "code": code,
                "label": label,
                "stat": stat,
                "value": round(float(value)) if value is not None else None,
            }
        )

    morale = float(state.get("morale", 55))
    if morale <= 42:
        add("low_morale", "Morale has dropped", "morale", morale)
    role = float(state.get("role_satisfaction", 55))
    if role <= 48:
        add("role_unhappy", "Unhappy with current role", "role_satisfaction", role)
    if ctx.get("struggling"):
        add("slump", "Recent performance slump")
    if int(ctx.get("trade_rumor_heat") or 0) >= 10:
        add("trade_rumors", f"Trade rumor heat ({int(ctx['trade_rumor_heat'])})")
    if rel.get("label") in ("Strained", "Broken"):
        add("relationship", f"{rel.get('label')} relationship with management")
    stress = float(state.get("personal_stress", 30))
    if stress >= 50:
        add("personal_stress", "Elevated off-ice stress", "personal_stress", stress)
    if interaction_type in ("repair_relationship", "personal_wellbeing_check") and not reasons:
        add("relationship_check", "Relationship needs attention")
    if not reasons:
        add("routine", "Routine check-in")
    return reasons[:5]


def _gm_relationship_summary(entity: Dict[str, Any], session: Any, player_id: str) -> Dict[str, Any]:
    state = dict(entity.get("state") or {})
    trusts = dict(entity.get("trusts") or {})
    gm_trust = float(state.get("gm_trust") or trusts.get("gm") or 55)
    morale = float(state.get("morale") or 55)
    role_sat = float(state.get("role_satisfaction") or 55)
    broken = _gm_broken_promises(session, player_id)
    active_promises = [
        p for p in (getattr(session, "universe_promises", None) or [])
        if str(p.get("player_id") or "") == str(player_id) and str(p.get("status") or "") == "active"
    ]
    score = gm_trust * 0.62 + morale * 0.18 + role_sat * 0.08 + max(0, 100 - broken * 14) * 0.12
    # Calibrated so a default relationship (trust ~55, morale ~55, no broken promises)
    # reads Neutral — the old bands called almost everyone "Strained".
    if score >= 78:
        label, tone = "Strong", "positive"
    elif score >= 68:
        label, tone = "Good", "positive"
    elif score >= 56:
        label, tone = "Neutral", "neutral"
    elif score >= 44:
        label, tone = "Strained", "negative"
    else:
        label, tone = "Broken", "negative"
    notes: List[str] = []
    if role_sat < 45:
        notes.append("wants a larger role")
    if broken:
        notes.append(f"still frustrated by {broken} broken promise{'s' if broken != 1 else ''}")
    if gm_trust >= 72:
        notes.append("trusts your communication")
    elif gm_trust < 40:
        notes.append("skeptical of management")
    if active_promises:
        notes.append(f"{len(active_promises)} open promise{'s' if len(active_promises) != 1 else ''}")
    detail = " · ".join(notes[:2]) if notes else "No major friction on file."
    return {
        "label": label,
        "tone": tone,
        "detail": detail,
        "gm_trust": int(round(gm_trust)),
        "morale": int(round(morale)),
        "role_satisfaction": int(round(role_sat)),
        "broken_promises": broken,
        "active_promise_count": len(active_promises),
    }


def build_ovr_trend_explanation(session: Any, player_id: str) -> Dict[str, Any]:
    """Build hockey-language OVR trend explanation from real readiness/performance state."""
    migrate_session_storyline_state(session)
    entity = _gm_entity(session, player_id)
    player = _player_from_roster(session, player_id)
    if not entity:
        return {"direction": "flat", "factors": [], "summary": "Insufficient data for a trend read."}
    base_ovr = float(entity.get("overall") or _player_ovr99(player or object()))
    readiness = _u_active_readiness(session, player_id)
    readiness_ovr = float(readiness.get("ovr_delta") or 0)
    state = dict(entity.get("state") or {})
    factors: List[Dict[str, str]] = []
    direction = "flat"
    if readiness_ovr >= 1.2:
        direction = "up"
    elif readiness_ovr <= -1.2:
        direction = "down"
    conf = float(state.get("confidence") or 55)
    if conf >= 68:
        factors.append({"kind": "confidence", "text": "Confidence is running high after recent results."})
    elif conf <= 42:
        factors.append({"kind": "confidence", "text": "Confidence has declined and is affecting current readiness."})
    role_sat = float(state.get("role_satisfaction") or 55)
    if role_sat <= 42:
        factors.append({"kind": "role", "text": "Current deployment gives fewer meaningful touches than the player expects."})
    elif role_sat >= 68 and direction == "up":
        factors.append({"kind": "role", "text": "Increased usage is helping the player play to his strengths."})
    for row in (readiness.get("modifiers") or []):
        reason = str(row.get("reason") or row.get("source") or "Recent form")
        delta = float(row.get("ovr_delta") or 0)
        if abs(delta) >= 0.4:
            factors.append({"kind": "readiness", "text": f"{reason} ({delta:+.1f} readiness)." if delta else reason})
    pst = _ensure_player_storyline_state(player) if player is not None else {}
    if int(pst.get("last_trade_readiness_penalty") or 0) < 0:
        factors.append({"kind": "trade", "text": "Trade talk or uncertainty has weighed on readiness."})
    age = float(entity.get("age") or _player_age(player or object()) or 28)
    if age >= 33 and direction == "down":
        factors.append({"kind": "age", "text": "Age curve is a factor — recovery and peak burst take longer."})
    perm = dict(entity.get("season_permanent_attribute_delta") or {})
    dev_gain = sum(float(v) for v in perm.values() if float(v) > 0)
    if dev_gain >= 0.5:
        factors.append({"kind": "development", "text": "Underlying skills have improved this season — permanent development, not just a hot stretch."})
    if not factors:
        factors.append({"kind": "baseline", "text": "Core attributes are stable; current rating reflects ordinary readiness variance."})
    headline = "WHY YOUR GAME IS TRENDING UP" if direction == "up" else "WHY YOUR GAME IS TRENDING DOWN" if direction == "down" else "CURRENT FORM SNAPSHOT"
    return {
        "direction": direction,
        "base_ovr": round(base_ovr, 1),
        "readiness_delta": round(readiness_ovr, 2),
        "current_ovr": round(_u_clip(base_ovr + readiness_ovr, 1, 99), 1),
        "headline": headline,
        "factors": factors[:6],
        "permanent_note": "Permanent attribute changes are separate from temporary readiness swings." if dev_gain >= 0.5 else "",
    }


def _gm_scoring_drought(player: Any, pos: str, is_goalie: bool) -> bool:
    """A drought is a long stretch without points, not a confidence dip."""
    if is_goalie or player is None:
        return False
    stats = getattr(player, "season_stats", None) or getattr(player, "stats", None) or {}
    if not isinstance(stats, dict):
        return False
    try:
        gp = int(stats.get("gp") or stats.get("games") or stats.get("games_played") or 0)
        pts = int(stats.get("points") or (int(stats.get("goals") or 0) + int(stats.get("assists") or 0)))
    except (TypeError, ValueError):
        return False
    if gp < 8:
        return False
    floor = 0.12 if str(pos or "").upper().startswith("D") else 0.28
    return (pts / gp) < floor


def _gm_build_context(session: Any, player_id: str) -> Dict[str, Any]:
    entity = _gm_entity(session, player_id)
    player = _player_from_roster(session, player_id)
    if entity:
        _u_sync_role_from_deployment(session, player_id, _meeting_team_id(session), entity)
    day, iso, season = _u_current_meta(session)
    state = dict(entity.get("state") or {})
    personality = dict(entity.get("personality") or {})
    life = dict(entity.get("life") or {})
    contract = _gm_contract_info(player) if player is not None else {}
    ovr_trend = build_ovr_trend_explanation(session, player_id)
    pst = _ensure_player_storyline_state(player) if player is not None else {}
    pos = _u_position(player) if player is not None else str(entity.get("position") or "F").upper()
    if pos.startswith("POSITION."):
        pos = pos.split(".", 1)[1]
    if entity and entity.get("position") != pos:
        entity["position"] = pos
    is_goalie = pos == "G"
    bucket = ""
    for _pid, _pl, _b in _gm_user_org_players(session):
        if _pid == str(player_id):
            bucket = _b
            break
    on_nhl = bucket in ("roster", "injured_reserve", "scratches")
    deploy = None
    if player is not None and on_nhl:
        try:
            from app.sim_engine.franchise.trade_stability_engine import resolve_player_deployment

            _team = (getattr(session, "team_by_id", None) or {}).get(_meeting_team_id(session))
            deploy = resolve_player_deployment(session, player, _team) if _team is not None else None
        except Exception:
            deploy = None
    try:
        from app.sim_engine.franchise.player_agent_engine import ensure_player_agent, agent_public_view

        agent = agent_public_view(player, session) if player is not None else {}
    except Exception:
        agent = {}
    return {
        "session": session,
        "player_id": str(player_id),
        "entity": entity,
        "player": player,
        "day": day,
        "iso": iso,
        "state": state,
        "personality": personality,
        "life": life,
        "contract": contract,
        "ovr_trend": ovr_trend,
        "pst": pst,
        "position": pos,
        "is_goalie": is_goalie,
        "agent": agent,
        "relationship": _gm_relationship_summary(entity, session, player_id),
        "trade_rumor_heat": int(pst.get("trade_rumor_heat") or 0),
        "trade_attempts": int(pst.get("trade_attempt_count") or 0),
        "scoring_drought": _gm_scoring_drought(player, pos, is_goalie),
        "struggling": ovr_trend.get("direction") == "down" or float(state.get("morale", 55)) <= 42,
        "improving": ovr_trend.get("direction") == "up",
        "injured": bool(getattr(player, "injured", False) or getattr(player, "injury", None)),
        "age": float(entity.get("age") or 26),
        "roster_bucket": bucket,
        "on_nhl": on_nhl,
        "on_ahl": bucket == "ahl_roster",
        "pp_unit": int(getattr(deploy, "pp_unit", 0) or 0),
        "pp_toi": float(getattr(deploy, "pp_toi_min_pg", 0.0) or 0.0),
        "lines_saved": str(getattr(deploy, "line_source", "") or "") not in ("", "roster_projection"),
        "on_pp": int(getattr(deploy, "pp_unit", 0) or 0) > 0,
        "pk_unit": int(getattr(deploy, "pk_unit", 0) or 0),
        "scratched": bool(getattr(deploy, "scratched", False)),
        "line_rank": int(getattr(deploy, "ev_line_rank", 0) or 0),
    }


from app.sim_engine.franchise import special_teams_roles as _st_roles
from app.sim_engine.franchise import meeting_situations as _situations  # noqa: E402
from app.sim_engine.franchise import meeting_plans as _plans  # noqa: E402


GM_MEETING_CATEGORIES = (
    ("situations", "Game Situations"),
    ("role", "Role & Usage"),
    ("performance", "Performance"),
    ("development", "Development & OVR"),
    ("contract", "Contract & Future"),
    ("trade", "Trade & Movement"),
    ("team", "Team & Relationships"),
    ("personal", "Personal"),
    ("social", "Social Media"),
)


def _gm_choice(cid: str, label: str, detail: str, outcome: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": cid, "label": label, "detail": detail, "outcome": outcome}


_MEETING_RELATIONSHIP_STATE_MAP = {
    "trust": ("state.gm_trust", 1.0),
    "respect": ("state.morale", 1.0),
    "loyalty": ("state.belonging", 0.55),
    "honesty": ("state.gm_trust", 1.0),
    "communication": ("state.gm_trust", 1.0),
}

_PLAYER_MEETING_KINDS = frozenset({
    "request_more_ice",
    "request_pp_time",
    "request_pk_time",
    "request_starting_role",
    "contract_clarity",
    "winning_concern_meeting",
    "development_meeting",
    "player_meeting_request",
})


def _meeting_harshness_score(outcome: Dict[str, Any]) -> float:
    harsh = 0.0
    for changes in (outcome.get("profile_changes") or {}).values():
        for key, delta in (changes or {}).items():
            try:
                d = float(delta)
            except (TypeError, ValueError):
                continue
            if str(key).endswith("_stress"):
                d = -d  # less stress is good news: it used to count as a harsh answer
            if d < 0:
                harsh += abs(d)
    for key, delta in (outcome.get("relationship") or {}).items():
        try:
            d = float(delta)
        except (TypeError, ValueError):
            continue
        if str(key) == "grievance" and d > 0:
            harsh += d * 0.85
        elif d < 0:
            harsh += abs(d) * 0.7
    return round(harsh, 2)


def _meeting_personality_neg_mult(personality: Dict[str, Any]) -> float:
    vol = float((personality or {}).get("volatility", 50))
    amb = float((personality or {}).get("ambition", 50))
    return round(1.3 + max(0.0, vol - 58) * 0.02 + max(0.0, amb - 68) * 0.012, 3)


def _meeting_personality_pos_mult(personality: Dict[str, Any]) -> float:
    loyalty = float((personality or {}).get("loyalty", 50))
    vol = float((personality or {}).get("volatility", 50))
    return round(max(0.75, min(1.45, 0.85 + (loyalty - 50) * 0.008 - (vol - 50) * 0.006)), 3)


def _scale_negative_meeting_outcome(outcome: Dict[str, Any], personality: Dict[str, Any]) -> Dict[str, Any]:
    """Personality changes how hard a meeting lands, in both directions."""
    scaled = dict(outcome)
    neg_mult = _meeting_personality_neg_mult(personality)
    pos_mult = _meeting_personality_pos_mult(personality)
    profile_changes: Dict[str, Any] = {}
    for role, changes in (outcome.get("profile_changes") or {}).items():
        role_changes = dict(changes or {})
        for field, delta in list(role_changes.items()):
            try:
                d = float(delta)
            except (TypeError, ValueError):
                continue
            if d < 0:
                role_changes[field] = round(d * neg_mult, 2)
            elif d > 0:
                role_changes[field] = round(d * pos_mult, 2)
        profile_changes[str(role)] = role_changes
    scaled["profile_changes"] = profile_changes
    relationship: Dict[str, Any] = {}
    for key, delta in (outcome.get("relationship") or {}).items():
        try:
            d = float(delta)
        except (TypeError, ValueError):
            relationship[str(key)] = delta
            continue
        k = str(key)
        if k == "grievance" and d > 0:
            relationship[k] = round(d * neg_mult, 2)
        elif d < 0:
            relationship[k] = round(d * neg_mult, 2)
        elif d > 0:
            relationship[k] = round(d * pos_mult, 2)
        else:
            relationship[k] = d
    scaled["relationship"] = relationship
    return scaled


def _mirror_meeting_relationship_to_state(
    entity: Dict[str, Any],
    player_id: str,
    key: str,
    delta: float,
    receipts: Dict[str, Any],
) -> None:
    """GM relationship ledger changes must also hit visible player state."""
    try:
        d = float(delta)
    except (TypeError, ValueError):
        return
    if abs(d) < 0.01:
        return
    mapping = _MEETING_RELATIONSHIP_STATE_MAP.get(str(key))
    if mapping:
        state_key, scale = mapping
        receipt = _u_apply_profile_delta(entity, state_key, d * scale)
        receipt["player_id"] = player_id
        receipts.setdefault("profiles", []).append(receipt)
        return
    if str(key) == "grievance" and d > 0:
        for state_key, scale in (
            ("state.morale", -0.75),
            ("state.gm_trust", -0.4),
            ("state.media_stress", 0.35),
        ):
            receipt = _u_apply_profile_delta(entity, state_key, d * scale)
            receipt["player_id"] = player_id
            receipts.setdefault("profiles", []).append(receipt)


def _apply_meeting_harsh_fallout(
    session: Any,
    entity: Dict[str, Any],
    player_id: str,
    team_id: str,
    outcome: Dict[str, Any],
    personality: Dict[str, Any],
    receipts: Dict[str, Any],
    *,
    source_id: str,
    is_public: bool = False,
) -> None:
    """Secondary consequences for confrontational or dismissive meeting answers."""
    harshness = _meeting_harshness_score(outcome)
    if harshness < 3.5:
        return
    neg_mult = _meeting_personality_neg_mult(personality)
    extra_morale = -min(8.0, harshness * 0.42 * neg_mult)
    if extra_morale <= -1.0:
        receipt = _u_apply_profile_delta(entity, "state.morale", extra_morale)
        receipt["player_id"] = player_id
        receipts.setdefault("profiles", []).append(receipt)
    if harshness >= 5.0:
        ovr_penalty = -min(1.8, 0.14 * harshness * neg_mult)
        readiness = _u_apply_readiness_modifier(
            session,
            player_id,
            source_id=source_id,
            ovr_delta=ovr_penalty,
            days=min(16, int(6 + harshness)),
            reason="Friction after difficult meeting",
        )
        receipts.setdefault("readiness", []).append(readiness)
    if harshness >= 6.5:
        focus_hit = -min(5.0, harshness * 0.28)
        receipt = _u_apply_profile_delta(entity, "state.focus", focus_hit)
        receipt["player_id"] = player_id
        receipts.setdefault("profiles", []).append(receipt)
    if harshness >= 7.5 and float((personality or {}).get("volatility", 50)) >= 62:
        receipt = _u_apply_profile_delta(entity, "state.media_stress", min(8.0, harshness * 0.35))
        receipt["player_id"] = player_id
        receipts.setdefault("profiles", []).append(receipt)
    if team_id and harshness >= 8.0 and is_public:
        room = _u_rebuild_locker_room(session, team_id)
        culture = room.get("culture") or {}
        before = float(culture.get("tension", 30.0) or 30.0)
        after = _u_clip(before + min(6.0, harshness * 0.35))
        culture["tension"] = after
        receipts.setdefault("team", []).append(
            {"field": "tension", "before": before, "after": after, "delta": round(after - before, 2)}
        )


def _u_player_fact_bits(session: Any, player_id: str) -> Dict[str, Any]:
    """Real numbers about a player (season line, usage) so meetings and complaints can cite them."""
    st = dict(((getattr(session, "player_season_stats", None) or {}).get(str(player_id)) or {}))
    gp = int(st.get("gp") or 0)
    out: Dict[str, Any] = {"gp": gp}
    if gp <= 0:
        return out
    pos = str(st.get("position") or "").upper()
    if pos == "G":
        sa = float(st.get("shots_against") or st.get("goalie_shots_against") or 0)
        ga = float(st.get("goalie_ga") or st.get("ga") or 0)
        sv = (sa - ga) / sa if sa > 0 else 0.0
        out.update({"goalie": True, "sv": sv, "w": int(st.get("w") or 0), "l": int(st.get("l") or 0)})
        out["line"] = f"{out['w']}-{out['l']} with a {f'{sv:.3f}'.lstrip('0')} save percentage in {gp} game{'' if gp == 1 else 's'}"
        return out
    toi = float(st.get("toi_sec") or 0) / gp
    g, a, pts = int(st.get("g") or 0), int(st.get("a") or 0), int(st.get("pts") or 0)
    pm = int(st.get("plus_minus") or 0)
    out.update({"toi": toi, "g": g, "a": a, "pts": pts, "pm": pm, "ppg": pts / gp})
    out["toi_txt"] = f"{int(toi // 60)}:{int(toi % 60):02d}"
    out["line"] = f"{g}-{a}-{pts} in {gp} games, {out['toi_txt']} a night, {pm:+d}"
    return out


def _u_meeting_fact_sentence(facts: Dict[str, Any], category: str) -> str:
    if not facts.get("gp"):
        return ""
    if facts.get("goalie"):
        return f"I'm {facts['line']}."
    if category == "role":
        return f"I'm playing {facts['toi_txt']} a night with {facts['pts']} points in {facts['gp']} games."
    if category == "performance":
        return f"{facts['g']} goals, {facts['pts']} points through {facts['gp']} games and I'm a {facts['pm']:+d}."
    if category in ("contract", "trade"):
        return f"I've given you {facts['pts']} points in {facts['gp']} games this year."
    return ""


_MEETING_OPENERS = {
    "low": ("Honestly, I've been in a bad spot.", "I'll be straight with you — I'm not happy.", "It's been a tough stretch for me."),
    "mid": ("Thanks for making the time.", "Glad we're doing this.", "Okay, let's talk."),
    "high": ("Feeling good right now, so happy to talk.", "Things are rolling — what's up?", "Good timing, I'm in a good place."),
}


def _u_dynamic_player_line(ctx: Dict[str, Any], base_line: str, category: str, interaction_type: str) -> str:
    """Player opening line that reflects his mood, temperament and real numbers."""
    state = ctx.get("state") or {}
    p = ctx.get("personality") or {}
    morale = float(state.get("morale", 55) or 55)
    mood = "low" if morale < 42 else "high" if morale >= 66 else "mid"
    rng = random.Random(_u_seed("gm_meet_line", ctx.get("player_id"), interaction_type, ctx.get("day")))
    opener = rng.choice(_MEETING_OPENERS[mood])
    if float(p.get("volatility", 50)) >= 70 and mood == "low":
        opener = rng.choice(("I'm not going to sugarcoat it — this is frustrating.", "I've been biting my tongue for a while."))
    fact = _u_meeting_fact_sentence(_u_player_fact_bits(ctx.get("session"), str(ctx.get("player_id") or "")), category)
    return " ".join(x for x in (opener, base_line, fact) if x)


def _u_meeting_reaction_line(name: str, net: float, personality: Dict[str, Any], seed: str) -> str:
    rng = random.Random(seed)
    volatile = float(personality.get("volatility", 50)) >= 68
    loyal = float(personality.get("loyalty", 50)) >= 70
    if net >= 5:
        pool = ("That means a lot. I won't let you down.", "Appreciate it. I'm all in.", "That's exactly what I needed to hear.")
    elif net >= 1:
        pool = ("Fair enough. I can work with that.", "Okay. I hear you.", "Alright — that helps.")
    elif net > -3:
        pool = ("I'll take it, I guess.", "Not what I hoped, but I understand.", "Fine. We'll see how it plays out.")
    else:
        pool = (
            ("That's garbage and you know it.", "Then I don't know what we're doing here.", "Unbelievable.")
            if volatile
            else ("I'm disappointed, honestly.", "That's hard to hear.", "I expected more than that.")
        )
        if loyal:
            pool = ("That stings. I'll keep working, but it stings.",) + tuple(pool[:2])
    return f"{name}: \u201c{rng.choice(pool)}\u201d"


def _u_trust_scale_outcome(outcome: Dict[str, Any], rel: Dict[str, Any], personality: Dict[str, Any]) -> Dict[str, Any]:
    """Positive effects land harder when he trusts you, softer when he doesn't."""
    trust = float((rel or {}).get("gm_trust", (rel or {}).get("trust", 55)) or 55)
    factor = max(0.55, min(1.35, 0.55 + trust / 100.0 * 0.85))
    out = dict(outcome)
    pcs: Dict[str, Any] = {}
    for role, changes in (outcome.get("profile_changes") or {}).items():
        rc = dict(changes or {})
        for k, v in list(rc.items()):
            try:
                d = float(v)
            except (TypeError, ValueError):
                continue
            if d > 0:
                rc[k] = round(d * factor, 2)
        pcs[str(role)] = rc
    out["profile_changes"] = pcs
    return out


def _meeting_upside(outcome: Dict[str, Any]) -> float:
    """How much good a choice is trying to do (sum of positive deltas, grievance relief)."""
    up = 0.0
    for changes in (outcome.get("profile_changes") or {}).values():
        for delta in (changes or {}).values():
            try:
                d = float(delta)
            except (TypeError, ValueError):
                continue
            if d > 0:
                up += d
    for key, delta in (outcome.get("relationship") or {}).items():
        try:
            d = float(delta)
        except (TypeError, ValueError):
            continue
        if str(key) == "grievance":
            up += max(0.0, -d)
        elif d > 0:
            up += d
    return up


def _meeting_belief_chance(session: Any, ctx: Dict[str, Any], interaction_type: str) -> float:
    """Chance he actually buys what the GM is selling.

    Words alone used to always land, so a GM could talk anyone into anything. Now a
    player weighs who is talking: trust, his own character and ego, an open grievance,
    and how often he has heard this pitch lately.
    """
    rel = ctx.get("relationship") or {}
    personality = ctx.get("personality") or {}
    entity = ctx.get("entity") or {}
    trust = float(rel.get("trust", (entity.get("state") or {}).get("gm_trust", 55)) or 55)
    grievance = float(rel.get("grievance", 0) or 0)
    character = float(personality.get("character", 55) or 55)
    ego = float(personality.get("ego", 50) or 50)
    player_id = str(ctx.get("player_id") or "")
    day = int(ctx.get("day") or 0)
    recent = 0
    for h in (getattr(session, "gm_meeting_history", None) or [])[-40:]:
        if str(h.get("player_id") or "") != player_id:
            continue
        try:
            if day - int(h.get("calendar_day", h.get("day", day)) or day) <= 21:
                recent += 1
        except (TypeError, ValueError):
            continue
    chance = (
        0.30
        + trust / 200.0
        + (character - 50.0) / 250.0
        - (ego - 50.0) / 220.0
        - grievance / 220.0
        - 0.09 * recent
    )
    # Promises of more ice or a bigger role are cheap to say; he wants to see it first.
    if any(k in str(interaction_type) for k in ("offer_increased", "promotion", "pp_opportunity", "reassure", "repair")):
        chance -= 0.06
    return max(0.12, min(0.9, chance))


def _gm_unconvinced_outcome(outcome: Dict[str, Any]) -> Dict[str, Any]:
    """He heard it and didn't buy it: most of the upside is gone and trust dips a little."""
    out = dict(outcome)
    pc = {}
    for bucket, changes in (outcome.get("profile_changes") or {}).items():
        new_changes = {}
        for field, delta in (changes or {}).items():
            try:
                d = float(delta)
            except (TypeError, ValueError):
                new_changes[field] = delta
                continue
            new_changes[field] = round(d * 0.2, 2) if d > 0 else d
        pc[bucket] = new_changes
    out["profile_changes"] = pc
    rel = {}
    for key, delta in (outcome.get("relationship") or {}).items():
        try:
            d = float(delta)
        except (TypeError, ValueError):
            rel[key] = delta
            continue
        if str(key) == "grievance":
            rel[key] = round(d * 0.2, 2) if d < 0 else d
        else:
            rel[key] = round(d * 0.2, 2) if d > 0 else d
    rel["trust"] = round(float(rel.get("trust", 0) or 0) - 1.5, 2)
    out["relationship"] = rel
    return out


def _gm_apply_meeting_outcome(session: Any, ctx: Dict[str, Any], interaction_type: str, choice: Dict[str, Any]) -> Dict[str, Any]:
    entity = ctx["entity"]
    player_id = ctx["player_id"]
    day, iso = ctx["day"], ctx["iso"]
    personality = dict(ctx.get("personality") or {})
    outcome = _scale_negative_meeting_outcome(dict(choice.get("outcome") or {}), personality)
    outcome = _u_trust_scale_outcome(outcome, ctx.get("relationship") or {}, personality)
    believed = True
    belief_chance = 1.0
    scene_reaction = str(choice.get("scene_reaction") or "")
    if scene_reaction in ("opens_up", "receptive"):
        # The room already decided: he left believing you. A second hidden roll that says
        # otherwise is what made "what changed" contradict his last line.
        believed = True
    elif scene_reaction in ("bristles", "boils_over", "walked_out"):
        believed = False  # finalize already cut the upside to match how he left
    elif _meeting_upside(outcome) >= 2.0:
        belief_chance = _meeting_belief_chance(session, ctx, interaction_type)
        roll = random.Random(_u_seed("belief", player_id, day, interaction_type, choice.get("id", ""))).random()
        believed = roll < belief_chance
        if not believed:
            outcome = _gm_unconvinced_outcome(outcome)
    # Take in morale moves from games and chemistry first, so the meeting is not blamed for them.
    if ctx.get("player") is not None:
        _u_reconcile_psych_morale(entity, ctx["player"])
    morale_before = float((entity.get("state") or {}).get("morale", 55) or 55)
    fake_interaction = {
        "id": f"gm_{uuid.uuid4().hex[:10]}",
        "kind": interaction_type,
        "team_id": _meeting_team_id(session),
        "actor_id": player_id,
        "player_id": player_id,
        "player_name": str(entity.get("player_name") or "Player"),
        "summary": str(choice.get("label") or interaction_type),
    }
    applied = _u_apply_outcome(session, fake_interaction, {**choice, "outcome": outcome})
    receipts = dict((applied or {}).get("receipts") or applied or {})
    # _u_apply_outcome re-syncs universe entities (fresh dict objects). Writing the
    # ledger / cooldown / morale read to the pre-sync dict silently lost all of it.
    live = (getattr(session, "universe_players", None) or {}).get(str(player_id))
    if isinstance(live, dict):
        entity = live
        ctx["entity"] = live
    _gm_set_cooldown(entity, interaction_type, day)
    # Meetings change the actual player: morale feeds the game sim, and a big swing either
    # way shows up in his readiness for the next stretch of games.
    morale_after = float((entity.get("state") or {}).get("morale", 55) or 55)
    _u_push_morale_to_player(session, player_id, morale_after)
    swing = morale_after - morale_before
    # A good talk lifts his game for a while, but not again for three weeks: repeated pep talks add nothing.
    last_lift = int(entity.get("last_meeting_lift_day", -999) or -999)
    lift_ready = not (0 <= int(day) - last_lift < 21)
    if swing <= -3.5 or (swing >= 3.5 and lift_ready):
        if swing > 0:
            entity["last_meeting_lift_day"] = int(day)
        receipts.setdefault("readiness", []).append(
            _u_apply_readiness_modifier(
                session, player_id, source_id=str(fake_interaction["id"]),
                ovr_delta=round(max(-1.2, min(1.0, swing * 0.12)), 2), days=8,
                reason="Lifted by the meeting" if swing > 0 else "Rattled by the meeting",
                stat_modifiers={},
            )
        )
    rel = entity.setdefault("gm_relationship", {})
    for key, delta in (outcome.get("relationship") or {}).items():
        before = float(rel.get(key, 55))
        delta = float(delta)
        if delta > 0 and str(key) in ("negotiation_goodwill", "loyalty", "trust") and before > 55.0:
            # Words wear thin: the warmer he already is, the less another meeting adds.
            delta *= max(0.15, 1.0 - (before - 55.0) / 40.0)
        after = _u_clip(before + delta)
        rel[key] = after
        mapped = _MEETING_RELATIONSHIP_STATE_MAP.get(str(key))
        already = False
        if mapped:
            state_key = str(mapped[0])
            for bucket in (outcome.get("profile_changes") or {}).values():
                if isinstance(bucket, dict) and state_key in bucket:
                    already = True
                    break
        if mapped and not already:
            _mirror_meeting_relationship_to_state(entity, player_id, str(key), float(delta), receipts)
        elif str(key) == "grievance":
            receipts.setdefault("profiles", []).append({
                "field": "grievance",
                "before": round(before, 1),
                "after": round(after, 1),
                "delta": round(after - before, 1),
                "player_id": player_id,
            })
            _mirror_meeting_relationship_to_state(entity, player_id, str(key), float(delta), receipts)
        elif not mapped:
            receipts.setdefault("profiles", []).append({
                "field": str(key),
                "before": round(before, 1),
                "after": round(after, 1),
                "delta": round(after - before, 1),
                "player_id": player_id,
            })
    state_now = entity.setdefault("state", {})
    if state_now.get("gm_trust") is not None:
        rel["trust"] = float(state_now.get("gm_trust") or 55)
    _sync_gm_trust_scales(session, player_id)
    if outcome.get("clear_broken_promises"):
        for row in getattr(session, "universe_promises", None) or []:
            if str(row.get("player_id") or "") == str(player_id) and str(row.get("status") or "") == "broken":
                row["status"] = "forgiven"
    if outcome.get("clear_short_injury"):
        player = ctx.get("player")
        remaining = 99
        if player is not None:
            try:
                remaining = int(getattr(player, "_world_injury_games_remaining", 0) or 0)
            except (TypeError, ValueError):
                remaining = 99
            if remaining <= 3:
                setattr(player, "_world_injury_games_remaining", 0)
                for flag in ("injured", "on_ir", "is_ir"):
                    if hasattr(player, flag):
                        setattr(player, flag, False)
                if hasattr(player, "injury"):
                    setattr(player, "injury", None)
            else:
                create_universe_promise(
                    session,
                    {
                        "type": "role_opportunity",
                        "player_id": player_id,
                        "due_games": max(4, remaining),
                        "description": "Return to the lineup when the injury clears.",
                        "success_readiness": 0.35,
                    },
                    player_id,
                    str(fake_interaction.get("id") or "gm_meeting"),
                )
    if scene_reaction not in ("opens_up", "receptive"):  # he took it well: no second penalty
        _apply_meeting_harsh_fallout(
            session,
            entity,
            player_id,
            str(fake_interaction.get("team_id") or ""),
            outcome,
            personality,
            receipts,
            source_id=str(fake_interaction.get("id") or "gm_meeting"),
            is_public=bool(outcome.get("public")),
        )
    summary = _summarize_meeting_receipts(receipts, str(choice.get("label") or ""))
    net_feel = swing + float(sum(float(v) for v in (outcome.get("relationship") or {}).values() if isinstance(v, (int, float))) * 0.4)
    reaction = _u_meeting_reaction_line(
        str(entity.get("player_name") or "Player"), net_feel, personality,
        f"react|{player_id}|{interaction_type}|{choice.get('id')}|{day}",
    )
    summary["message"] = f"{reaction} {summary.get('message') or ''}".strip()
    history_row = {
        "id": fake_interaction["id"],
        "player_id": player_id,
        "player_name": entity.get("player_name"),
        "interaction_type": interaction_type,
        "initiator": "gm",
        "choice_id": choice.get("id"),
        "choice_label": choice.get("label"),
        "calendar_day": day,
        "calendar_iso": iso,
        "relationship_snapshot": _gm_relationship_summary(entity, session, player_id),
        "receipts": receipts,
    }
    if not getattr(session, "_meeting_club_id", None):  # CPU meetings keep their own log
        hist = list(getattr(session, "gm_meeting_history", None) or [])
        hist.append(history_row)
        session.gm_meeting_history = hist[-GM_MEETING_HISTORY_MAX:]
    _u_add_memory(
        entity,
        kind="gm_meeting",
        summary=f"GM meeting — {interaction_type.replace('_', ' ')}: {choice.get('label')}",
        day=day,
        iso=iso,
        emotional_delta=float(sum((outcome.get("relationship") or {}).values()) or 0),
        public=bool(outcome.get("public")),
    )
    hold_days = 4
    if isinstance(outcome.get("promise"), dict):
        hold_days = min(6, max(4, int((outcome.get("promise") or {}).get("due_games") or 4)))
    _hold_meeting_mood(entity, day, hold_days)
    _u_push_confidence_to_player(session, player_id, float((entity.get("state") or {}).get("confidence") or 55))
    nav = _latest_promise_nav(session, player_id)
    impact = build_meeting_impact(
        receipts,
        player_name=str(entity.get("player_name") or "Player"),
        choice_label=str(choice.get("label") or ""),
        promise_made=bool(outcome.get("promise")),
    )
    if outcome.get("promise_softened"):
        impact.setdefault("notes", []).append("The promise still stands. He heard you pull it back, so the ask is shorter.")
    if scene_reaction:
        pass  # the room's verdict already says whether he bought it; no second, conflicting note
    elif not believed:
        name_short = str(entity.get("player_name") or "He").split()[-1]
        reaction = random.Random(_u_seed("unconvinced", player_id, day)).choice((
            f"{name_short} nods, but it does not reach his eyes. \"I have heard that before.\"",
            f'"Words are easy," {name_short} says. "Show me."',
            f'{name_short} listens, says little, and leaves unconvinced.',
        ))
        impact.setdefault("notes", []).append(
            f"He didn't buy it (about {int(round(belief_chance * 100))}% chance he would). "
            "Trust, his ego, any grievance, and how often you've pitched him decide it."
        )
    elif belief_chance < 1.0:
        impact.setdefault("notes", []).append(f"He bought it (about {int(round(belief_chance * 100))}% chance).")
    return {
        "ok": True,
        "believed": believed,
        "history": history_row,
        "receipts": receipts,
        "relationship": _gm_relationship_summary(entity, session, player_id),
        "message": summary["message"],
        "effect_summary": summary["effect_summary"],
        "choice_label": choice.get("label"),
        "player_reaction": reaction,
        "morale_change": round(swing, 1),
        "impact": impact,
        "navigate": nav,
        "player_id": player_id,
        "player_name": entity.get("player_name"),
    }


def _dev_priority_extra(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """More development priorities than skating and hockey sense, cut for his position."""
    def mk(cid: str, label: str, detail: str, attribute: str) -> Dict[str, Any]:
        return _gm_choice(cid, label, detail, {"profile_changes": {"actor": {"state.focus": 2}}, "attributes": [{"who": "actor", "attribute": attribute, "delta": 0.6, "permanent": True, "reason": f"{label[11:].capitalize()} priority"}], "relationship": {"communication": 2}})
    if ctx.get("is_goalie"):
        return [mk("rebounds", "Prioritize rebound control", "Kill second chances.", "rebound_control"),
                mk("positioning", "Prioritize positioning", "Square to the shooter.", "positioning")]
    out = [mk("shooting", "Prioritize shooting", "Quicker, more accurate release.", "shot_accuracy"),
           mk("defence", "Prioritize defence", "Own-zone reads and coverage.", "defensive_awareness"),
           mk("strength", "Prioritize strength", "Win more battles.", "checking")]
    if str(ctx.get("position") or "").upper() == "C":
        out.append(mk("faceoffs", "Prioritize faceoffs", "Start with the puck.", "faceoffs"))
    return out


def _gm_build_interaction(session: Any, ctx: Dict[str, Any], interaction_type: str) -> Optional[Dict[str, Any]]:
    """Build one GM-initiated meeting template with player response + GM choices."""
    entity = ctx["entity"]
    name = str(entity.get("player_name") or "Player")
    if interaction_type in _situations.SCENES:
        scene = _situations.SCENES[interaction_type]
        if not _situations.eligible(scene, ctx) or _gm_on_cooldown(entity, interaction_type, ctx["day"]):
            return None
        return {
            **_situations.build_scene(scene, ctx, interaction_type, name),
            "id": f"gmmeet_{uuid.uuid4().hex[:12]}", "initiator": "gm",
            "player_id": ctx["player_id"], "player_name": name, "status": "pending",
            "relationship": ctx["relationship"], "expires_day": ctx["day"] + 5,
            "trigger_reasons": _gm_meeting_trigger_reasons(ctx, interaction_type),
        }
    if interaction_type in _plans.TOPICS:
        plan = None if _gm_on_cooldown(entity, interaction_type, ctx["day"]) else _plans.build_template(session, ctx, interaction_type)
        if plan is None:
            return None
        return {
            "id": f"gmmeet_{uuid.uuid4().hex[:12]}", "interaction_type": interaction_type, "category": plan["category"],
            "title": plan["title"], "initiator": "gm", "player_id": ctx["player_id"], "player_name": name, "status": "pending",
            "scripted": True,
            "dialogue": [{"speaker": "GM", "text": plan["gm_line"]}, {"speaker": name, "text": plan["player_line"]}],
            "choices": plan["choices"], "relationship": ctx["relationship"], "expires_day": ctx["day"] + 5,
            "trigger_reasons": _gm_meeting_trigger_reasons(ctx, interaction_type),
        }
    p = ctx["personality"]
    rel = ctx["relationship"]
    ambitious = float(p.get("ambition", 50)) >= 70
    templates: Dict[str, Dict[str, Any]] = {}

    def _reg(iid: str, cat: str, title: str, player_line: str, choices: List[Dict[str, Any]], available: bool = True):
        templates[iid] = {"id": iid, "category": cat, "title": title, "player_line": player_line, "choices": choices, "available": available}

    # Role / usage (1-12)
    _reg("discuss_ice_time", "role", "Discuss current ice time", "I want to understand where I stand. Am I getting a fair look?", [
        _gm_choice("honest", "Give an honest assessment", "Explain deployment honestly.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.focus": 2}}, "relationship": {"trust": 3}}),
        _gm_choice("promise", "Promise to revisit usage", "Creates a role opportunity promise.", {"profile_changes": {"actor": {"state.morale": 4, "state.gm_trust": 2}}, "promise": {"type": "role_opportunity", "player_id": ctx["player_id"], "due_games": 6, "description": "Meaningful lineup opportunity within six games.", "success_readiness": 0.5, "failure_readiness": -2.0}, "relationship": {"trust": 2}}),
        _gm_choice("firm", "Hold the current structure", "Keep hierarchy intact.", {"profile_changes": {"actor": {"state.gm_trust": -6, "state.morale": -5, "state.focus": 2}}, "relationship": {"trust": -6, "respect": -2}, "readiness_changes": [{"who": "actor", "ovr_delta": -0.9, "days": 10, "reason": "Role frustration after meeting"}]}),
    ], not ctx["is_goalie"] and ctx["on_nhl"])
    _reg("offer_increased_ice_time", "role", "Offer increased ice time", "If you're serious about giving me more, I need to know what that looks like.", [
        _gm_choice("commit", "Commit to increased usage", "Promise meaningful minutes.", {"profile_changes": {"actor": {"state.morale": 5, "state.confidence": 3}}, "promise": {"type": "role_opportunity", "player_id": ctx["player_id"], "due_games": 5, "description": "Increased even-strength usage.", "success_readiness": 0.6, "failure_readiness": -2.5}, "relationship": {"trust": 4}}),
        _gm_choice("conditional", "Make it conditional on performance", "Earn-it message.", {"profile_changes": {"actor": {"state.focus": 3, "state.gm_trust": 1}}, "relationship": {"respect": 2}}),
    ], ctx["on_nhl"] and not ctx["is_goalie"] and float(ctx["state"].get("role_satisfaction") or 55) <= 58)
    _reg("explain_reduced_ice_time", "role", "Explain reduced ice time", "My minutes dropped. I'd like the truth.", [
        _gm_choice("transparent", "Explain coaching decision", "Transparency builds trust.", {"profile_changes": {"actor": {"state.gm_trust": 3}}, "relationship": {"trust": 3, "honesty": 2}}),
        _gm_choice("performance", "Tie it to recent performance", "Accountability framing.", {"profile_changes": {"actor": {"state.focus": 2, "state.morale": -1}}, "relationship": {"respect": 1}}),
        _gm_choice("deflect", "Defer to coaching staff", "Avoids direct answer.", {"profile_changes": {"actor": {"state.gm_trust": -7, "state.morale": -3}}, "relationship": {"trust": -6, "communication": -3}}),
    ], ctx["on_nhl"] and float(ctx["state"].get("role_satisfaction") or 55) <= 52)
    _reg("discuss_line_assignment", "role", "Discuss line assignment", "Where do you see me fitting in the lineup?", [
        _gm_choice("top_six", "Discuss top-six path", "Offensive role clarity.", {"profile_changes": {"actor": {"state.confidence": 2, "state.focus": 2}}, "relationship": {"communication": 3}}),
        _gm_choice("depth", "Explain depth role", "Honest depth conversation.", {"profile_changes": {"actor": {"state.morale": -1, "state.gm_trust": 2}}, "relationship": {"honesty": 2}}),
    ], ctx["on_nhl"] and not ctx["is_goalie"])
    _reg("discuss_promotion", "role", "Discuss promotion to higher line", "I think I've outgrown my current line.", [
        _gm_choice("support", "Agree — promotion coming", "Boost confidence.", {"profile_changes": {"actor": {"state.morale": 4, "state.confidence": 3}}, "promise": {"type": "role_opportunity", "player_id": ctx["player_id"], "due_games": 4, "description": "Promotion to a higher line.", "success_readiness": 0.45}, "relationship": {"trust": 3}}),
        _gm_choice("wait", "Not yet — keep proving it", "Patience required.", {"profile_changes": {"actor": {"state.morale": -2 if ambitious else 0}}, "relationship": {"respect": 1 if not ambitious else -2}}),
    ], (ctx["improving"] or ambitious) and ctx["on_nhl"] and not ctx["is_goalie"] and ctx["line_rank"] != 1)
    _reg("discuss_demotion", "role", "Discuss demotion", "Moving down a line stings. Talk to me.", [
        _gm_choice("accountability", "Accountability conversation", "Performance-linked.", {"profile_changes": {"actor": {"state.focus": 3, "state.morale": -2}}, "relationship": {"respect": 2}}),
        _gm_choice("support", "Support through adjustment", "Soft landing.", {"profile_changes": {"actor": {"state.gm_trust": 2, "state.belonging": 2}}, "relationship": {"loyalty": 2}}),
    ], ctx["on_nhl"] and not ctx["is_goalie"] and (ctx["struggling"] or float(ctx["state"].get("role_satisfaction") or 55) <= 48))
    _reg("offer_pp_opportunity", "role", "Offer power-play opportunity", "Put me on the power play and I'll produce.", [
        _gm_choice("promise_pp", "Promise PP look", "Special teams promise.", {"profile_changes": {"actor": {"state.morale": 4}}, "promise": {"type": "power_play_opportunity", "player_id": ctx["player_id"], "due_games": 8, "description": "Meaningful PP usage.", "success_readiness": 0.5, "failure_readiness": -2.0}, "relationship": {"trust": 3}}),
        _gm_choice("deny", "PP spots are earned", "Hierarchy held.", {"profile_changes": {"actor": {"state.morale": -5, "state.confidence": -2}}, "relationship": {"trust": -4}, "readiness_changes": [{"who": "actor", "ovr_delta": -0.7, "days": 8, "reason": "Special teams frustration"}]}),
    ], not ctx["is_goalie"] and ctx["on_nhl"] and not ctx["on_pp"])
    _reg("explain_pp_removal", "role", "Explain removal from power play", "I lost my PP spot. Why?", [
        _gm_choice("explain", "Explain decision", "Direct answer.", {"profile_changes": {"actor": {"state.gm_trust": 2}}, "relationship": {"honesty": 2}}),
        _gm_choice("challenge", "Challenge him to earn it back", "Competitive framing.", {"profile_changes": {"actor": {"state.focus": 3, "state.confidence": -1}}, "relationship": {"respect": 1}}),
    ], not ctx["is_goalie"] and ctx["on_nhl"] and ctx["pp_unit"] == 0 and ctx["pp_toi"] >= 1.5)
    _reg("offer_pk_opportunity", "role", "Offer penalty-kill opportunity", "I can help on the kill if you trust me.", [
        _gm_choice("yes", "Offer PK reps", "Defensive trust.", {"profile_changes": {"actor": {"state.belonging": 3, "state.confidence": 2}}, "promise": {"type": "penalty_kill_opportunity", "player_id": ctx["player_id"], "due_games": 8, "description": "Meaningful penalty-kill usage.", "success_readiness": 0.4, "failure_readiness": -1.5}, "relationship": {"trust": 2}}),
        _gm_choice("no", "Stay at even strength", "Role unchanged.", {"profile_changes": {"actor": {"state.morale": -1}}, "relationship": {}}),
    ], not ctx["is_goalie"] and ctx["on_nhl"] and ctx["pk_unit"] == 0)
    _reg("discuss_healthy_scratch", "role", "Discuss healthy scratch", "Being scratched hurts. What's the message?", [
        _gm_choice("development", "Development / reset", "Temporary bench.", {"profile_changes": {"actor": {"state.focus": 2, "state.morale": -3}}, "relationship": {"communication": 2}}),
        _gm_choice("performance", "Performance decision", "Hard truth.", {"profile_changes": {"actor": {"state.morale": -4, "state.focus": 3}}, "relationship": {"respect": 1}}),
    ], ctx["on_nhl"] and ctx["scratched"])
    _reg("discuss_return_lineup", "role", "Discuss returning to lineup", "I'm ready to come back. What's the plan?", [
        _gm_choice("welcome", "Welcome back with defined role", "Clear return path.", {"profile_changes": {"actor": {"state.morale": 4, "state.confidence": 3}}, "clear_short_injury": True, "relationship": {"trust": 3}}),
        _gm_choice("earn", "Earn the spot back", "Competition message.", {"profile_changes": {"actor": {"state.focus": 3}}, "relationship": {"respect": 2}}),
    ], ctx["injured"])
    _reg("discuss_goalie_workload", "role", "Discuss goalie starting workload", "I want clarity on the crease rotation.", [
        _gm_choice("promise_starts", "Promise a run of starts", "Starter opportunity.", {"profile_changes": {"actor": {"state.confidence": 4}}, "promise": {"type": "goalie_start_opportunity", "player_id": ctx["player_id"], "due_games": 6, "description": "Meaningful starting workload.", "success_readiness": 0.4, "failure_readiness": -2.5}, "relationship": {"trust": 3}}),
        _gm_choice("platoon", "Explain platoon plan", "Shared net.", {"profile_changes": {"actor": {"state.gm_trust": 2}}, "relationship": {"communication": 2}}),
    ], ctx["is_goalie"] and ctx["on_nhl"])

    # Performance (13-20)
    _reg("praise_performance", "performance", "Praise recent performance", "Appreciate you noticing — means something.", [
        _gm_choice("specific", "Be specific about what worked", "Targeted praise.", {"profile_changes": {"actor": {"state.confidence": 3, "state.morale": 2}}, "relationship": {"respect": 2}}),
        _gm_choice("team", "Praise team-first play", "Culture reinforcement.", {"profile_changes": {"actor": {"state.belonging": 3}}, "relationship": {"loyalty": 2}}),
    ], ctx["improving"] and not _gm_on_cooldown(entity, "praise_performance", ctx["day"]))
    _reg("challenge_performance", "performance", "Challenge poor performance", "I know I haven't been good enough.", [
        _gm_choice("direct", "Direct accountability", "High standards.", {"profile_changes": {"actor": {"state.focus": 4, "state.morale": -4, "state.confidence": -1}}, "relationship": {"respect": 2, "trust": -2}}),
        _gm_choice("support", "Challenge with support", "Tough love.", {"profile_changes": {"actor": {"state.focus": 3, "state.gm_trust": 1}}, "relationship": {"trust": 2}}),
    ], ctx["struggling"])
    _reg("ask_struggles", "performance", "Ask what is causing struggles", "Honestly? A few things are off.", [
        _gm_choice("listen", "Listen and validate", "Open door.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.personal_stress": -3}}, "relationship": {"communication": 4}}),
        _gm_choice("fix_role", "Offer role adjustment", "Structural fix.", {"profile_changes": {"actor": {"state.morale": 2}}, "promise": {"type": "role_opportunity", "player_id": ctx["player_id"], "due_games": 7, "description": "Adjusted role to help production.", "success_readiness": 0.4}, "relationship": {"trust": 3}}),
    ], ctx["struggling"])
    _reg("discuss_scoring_drought", "performance", "Discuss scoring drought", "The points aren't coming. I'm aware.", [
        _gm_choice("stay_confident", "Keep shooting — trust process", "Confidence support.", {"profile_changes": {"actor": {"state.confidence": 2}}, "relationship": {"trust": 2}}),
        _gm_choice("usage_change", "Discuss usage to break drought", "Tactical help.", {"profile_changes": {"actor": {"state.focus": 2, "state.morale": 1}}, "relationship": {"communication": 3}}),
    ], ctx["scoring_drought"] and not ctx["is_goalie"])
    _reg("discuss_defensive_struggles", "performance", "Discuss defensive struggles", "My defensive game hasn't been sharp.", [
        _gm_choice("film", "Commit to video work", "Development focus.", {"profile_changes": {"actor": {"state.focus": 3}}, "relationship": {"respect": 2}}),
        _gm_choice("pairing", "Discuss pairing support", "Structural help.", {"profile_changes": {"actor": {"state.belonging": 2}}, "relationship": {"trust": 2}}),
    ], ctx["struggling"] and not ctx["is_goalie"])
    _reg("discuss_improvement", "performance", "Discuss recent improvement", "Feels like things are clicking again.", [
        _gm_choice("encourage", "Encourage the trend", "Positive reinforcement.", {"profile_changes": {"actor": {"state.confidence": 3, "state.morale": 2}}, "relationship": {"trust": 2}}),
        _gm_choice("raise_bar", "Raise the standard", "Push higher.", {"profile_changes": {"actor": {"state.focus": 3, "state.ambition": 1}}, "relationship": {"respect": 3}}),
    ], ctx["improving"])
    _reg("discuss_consistency", "performance", "Discuss consistency", "I know I need to be more consistent.", [
        _gm_choice("routine", "Discuss routine / habits", "Process focus.", {"profile_changes": {"actor": {"state.focus": 3}}, "relationship": {"communication": 2}}),
        _gm_choice("pressure", "Acknowledge pressure", "Empathy.", {"profile_changes": {"actor": {"state.personal_stress": -2, "state.gm_trust": 2}}, "relationship": {"trust": 2}}),
    ], ctx["struggling"] or float(ctx["state"].get("confidence") or 70) < 62)
    _reg("discuss_playoff_performance", "performance", "Discuss playoff performance", "Playoffs are a different animal.", [
        _gm_choice("belief", "Express belief in playoff game", "Big moment trust.", {"profile_changes": {"actor": {"state.confidence": 4, "state.morale": 2}}, "relationship": {"trust": 3}}),
        _gm_choice("prep", "Discuss playoff prep plan", "Preparation focus.", {"profile_changes": {"actor": {"state.focus": 3}}, "relationship": {"respect": 2}}),
    ], str(getattr(session, "phase", "") or "") in ("playoffs", "playoff_ready"))

    # Social media (something he posted, liked, unfollowed or ran from a burner)
    _soc_inc = (entity.get("social") or {}).get("incident") if isinstance((entity.get("social") or {}).get("incident"), dict) else {}
    _soc_kind = str(_soc_inc.get("kind") or "")
    _soc_live = bool(_soc_inc) and not _soc_inc.get("handled") and _soc_kind not in ("guarantee_win",) and (int(ctx["day"]) - int(_soc_inc.get("day") or -999)) <= 14 and int(ctx["day"]) >= int(_soc_inc.get("day") or 0)
    _soc_lines = {
        "rant": "I know why I'm here. The post. I was fired up after that one.",
        "rant_coach": "Yeah, I posted it. I'm not going to pretend I didn't mean some of it.",
        "rant_teammates": "I know the guys saw it. I know how it looks.",
        "rant_fans": "I shouldn't have gone after the fans. I know. But they were brutal.",
        "unfollow": "Yeah, I unfollowed. You want to know why? Look at how I've been treated here.",
        "like": "It was one like. At two in the morning. Are we really doing this?",
        "burner_unmasked": "I know. The account. I don't really know what to say.",
        "guarantee_fail": "Go ahead. Say it. I guaranteed it and we lost.",
        "cryptic": "It was a sunset. That's it. ...Mostly.",
    }
    _reg("address_social_post", "social", "Your social media post", _soc_lines.get(_soc_kind, "I'm guessing this is about what I posted."), [
        _gm_choice("take_it_down", "Demand he take it down and apologize", "Public apology, line drawn.", {"profile_changes": {"actor": {"state.gm_trust": -3, "state.morale": -3, "state.media_stress": -6}}, "relationship": {"respect": 2, "trust": -2}, "social_action": "take_it_down"}),
        _gm_choice("back_him", "Back him publicly", "You've got his back, the room notices.", {"profile_changes": {"actor": {"state.gm_trust": 5, "state.morale": 4, "state.media_stress": 3}}, "relationship": {"trust": 4, "loyalty": 2}, "social_action": "back_him"}),
        _gm_choice("posting_ban", "Ban him from posting for three weeks", "Phone stays in the bag. Standard is the standard.", {"profile_changes": {"actor": {"state.gm_trust": -6, "state.morale": -5, "state.focus": 4, "state.media_stress": -4}}, "relationship": {"respect": 1, "trust": -4}, "social_action": "posting_ban"}),
        _gm_choice("laugh_off", "Laugh it off — it's the internet", "Keep it light, move on.", {"profile_changes": {"actor": {"state.morale": 2, "state.media_stress": -2}}, "relationship": {"communication": 2}, "social_action": "laugh_off"}),
    ], _soc_live)

    # Development / OVR (21-28)
    ovr_factors = ctx["ovr_trend"].get("factors") or []
    ovr_line = ovr_factors[0]["text"] if ovr_factors else "My game feels about the same."
    _reg("explain_ovr_rising", "development", "Explain why overall is rising", f"I've felt the difference. {ovr_line}", [
        _gm_choice("credit", "Credit his work", "Ownership.", {"profile_changes": {"actor": {"state.confidence": 3, "state.morale": 2}}, "relationship": {"respect": 3}}),
        _gm_choice("demand_more", "Demand he keep pushing", "Higher bar.", {"profile_changes": {"actor": {"state.focus": 3}}, "relationship": {"respect": 2}}),
    ], ctx["ovr_trend"].get("direction") == "up")
    _reg("explain_ovr_falling", "development", "Explain why overall is falling", f"I know something's off. {ovr_line}", [
        _gm_choice("support", "Support through slump", "Safety.", {"profile_changes": {"actor": {"state.gm_trust": 3, "state.morale": 2}}, "relationship": {"trust": 3}}),
        _gm_choice("accountability", "Accountability for readiness", "Standards.", {"profile_changes": {"actor": {"state.focus": 3, "state.confidence": -1}}, "relationship": {"respect": 2}}),
    ], ctx["ovr_trend"].get("direction") == "down")
    _reg("discuss_development_plan", "development", "Discuss development plan", "Tell me what the organization needs me to become.", [
        _gm_choice("clear_plan", "Set a clear plan", "Development clarity.", {"profile_changes": {"actor": {"state.focus": 4, "state.gm_trust": 3}}, "potential_changes": [{"who": "actor", "delta": 0.2, "reason": "Development plan alignment"}], "relationship": {"communication": 4}}),
        _gm_choice("skills", "Assign focused skills work", "Targeted growth.", {"profile_changes": {"actor": {"state.confidence": 2}}, "relationship": {"respect": 2}}),
    ], float(ctx["age"]) <= 27)
    _reg("set_development_priority", "development", "Set development priority", "Which part of my game should I prioritize?", [
        _gm_choice("skating", "Prioritize skating", "Skating focus.", {"profile_changes": {"actor": {"state.energy": 2, "state.focus": 2}}, "attributes": [{"who": "actor", "attribute": "skating", "delta": 0.6, "permanent": True, "reason": "Skating priority"}], "relationship": {"communication": 2}}),
        _gm_choice("hockey_sense", "Prioritize hockey sense", "IQ focus.", {"profile_changes": {"actor": {"state.focus": 3}}, "attributes": [{"who": "actor", "attribute": "hockey_sense", "delta": 0.6, "permanent": True, "reason": "Hockey sense priority"}], "relationship": {"communication": 2}}),
    ] + _dev_priority_extra(ctx), float(ctx["age"]) <= 26)
    _reg("discuss_stalled_development", "development", "Discuss stalled development", "I feel like I've plateaued.", [
        _gm_choice("patience", "Explain patience", "Timeline.", {"profile_changes": {"actor": {"state.gm_trust": 1}}, "relationship": {"honesty": 2}}),
        _gm_choice("opportunity", "Promise opportunity to break through", "Chance to grow.", {"profile_changes": {"actor": {"state.morale": 3}}, "promise": {"type": "role_opportunity", "player_id": ctx["player_id"], "due_games": 10, "description": "Development opportunity in lineup.", "success_potential_delta": 0.3}, "relationship": {"trust": 3}}),
    ], float(ctx["age"]) <= 28 and not ctx["improving"])
    _reg("discuss_aging_decline", "development", "Discuss aging / decline", "I know the clock is ticking.", [
        _gm_choice("veteran_role", "Discuss veteran leadership role", "New value path.", {"profile_changes": {"actor": {"state.belonging": 3, "state.morale": 2}}, "relationship": {"loyalty": 3}}),
        _gm_choice("honest", "Honest conversation about minutes", "Transparent.", {"profile_changes": {"actor": {"state.gm_trust": 3}}, "relationship": {"honesty": 3}}),
    ], float(ctx["age"]) >= 32)
    _reg("discuss_conditioning", "development", "Discuss conditioning / readiness", "I'll do whatever it takes to be ready.", [
        _gm_choice("staff", "Connect with training staff", "Support.", {"profile_changes": {"actor": {"state.energy": 4, "state.focus": 2}}, "relationship": {"trust": 2}}),
        _gm_choice("expect", "Set clear expectations", "Standards.", {"profile_changes": {"actor": {"state.focus": 3}}, "relationship": {"respect": 2}}),
    ], float(ctx["state"].get("energy") or 70) <= 62 or float(ctx["state"].get("personal_stress") or 0) >= 40)
    _reg("discuss_injury_recovery", "development", "Discuss recovery after injury", "I'm doing everything to get back right.", [
        _gm_choice("no_rush", "No rush — health first", "Trust.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.personal_stress": -3}}, "relationship": {"loyalty": 3}}),
        _gm_choice("timeline", "Discuss return timeline", "Planning.", {"profile_changes": {"actor": {"state.focus": 2}}, "relationship": {"communication": 2}}),
    ], ctx["injured"])

    # Contract (29-36)
    _reg("ask_extension_interest", "contract", "Ask about extension interest", "I'm open to talking about staying — depending on the terms.", [
        _gm_choice("interested", "Express mutual interest", "Goodwill for negotiations.", {"profile_changes": {"actor": {"state.morale": 3, "state.gm_trust": 3}}, "relationship": {"negotiation_goodwill": 5, "loyalty": 3}}),
        _gm_choice("noncommittal", "Stay noncommittal", "Flexibility.", {"profile_changes": {"actor": {"state.gm_trust": -2}}, "relationship": {"negotiation_goodwill": -2}}),
    ], ctx["contract"].get("expiring") or ctx["contract"].get("years_remaining", 0) <= 2)
    _reg("long_term_plans", "contract", "Tell player they are part of long-term plans", "That's what I needed to hear.", [
        _gm_choice("commit", "Commit to long-term vision", "Security.", {"profile_changes": {"actor": {"state.morale": 4, "state.belonging": 3}}, "relationship": {"loyalty": 4, "negotiation_goodwill": 4}}),
        _gm_choice("cautious", "Cautious optimism", "Measured.", {"profile_changes": {"actor": {"state.gm_trust": 1}}, "relationship": {"honesty": 1}}),
    ], not ctx["contract"].get("expiring"))
    _reg("future_uncertain", "contract", "Tell player future is uncertain", "That's hard to hear.", [
        _gm_choice("honest", "Be direct about cap/depth chart", "Transparency.", {"profile_changes": {"actor": {"state.gm_trust": 2, "state.morale": -3}}, "relationship": {"honesty": 3, "negotiation_goodwill": -2}}),
        _gm_choice("soften", "Soften with respect", "Dignity.", {"profile_changes": {"actor": {"state.morale": -1}}, "relationship": {"respect": 2}}),
    ], ctx["contract"].get("expiring"))
    _reg("discuss_role_next_season", "contract", "Discuss expected role next season", "What role do you see for me next year?", [
        _gm_choice("top_role", "Top-six / top-pair role", "Ambitious plan.", {"profile_changes": {"actor": {"state.confidence": 3, "state.morale": 2}}, "relationship": {"communication": 3}}),
        _gm_choice("depth", "Depth / specialist role", "Honest depth.", {"profile_changes": {"actor": {"state.morale": -2 if ambitious else 1}}, "relationship": {"honesty": 2}}),
    ], ctx["contract"].get("expiring") or int(ctx["contract"].get("years_remaining") or 9) <= 2)
    _reg("discuss_upcoming_fa", "contract", "Discuss upcoming free agency", "Free agency is on my mind.", [
        _gm_choice("priority", "Say he's a priority to re-sign", "Retention signal.", {"profile_changes": {"actor": {"state.morale": 3}}, "relationship": {"negotiation_goodwill": 5, "loyalty": 3}}),
        _gm_choice("open", "Keep options open", "Neutral.", {"profile_changes": {"actor": {"state.gm_trust": -1}}, "relationship": {"negotiation_goodwill": -1}}),
    ], ctx["contract"].get("expiring"))
    _reg("hometown_discount", "contract", "Ask for hometown discount", "I've given a lot to this organization.", [
        _gm_choice("ask", "Ask him to take less to stay", "Real ask — if he agrees, his next deal with you is below market.", {"profile_changes": {"actor": {"state.morale": 0}}, "relationship": {}, "hometown_discount_request": True}),
        _gm_choice("respect", "Respect his market value", "No discount push.", {"profile_changes": {"actor": {"state.gm_trust": 2}}, "relationship": {"respect": 3}}),
    ], bool(ctx["contract"].get("expiring")) and ctx["on_nhl"])
    _reg("contract_expectations", "contract", "Discuss contract expectations", "Let's talk about what fair looks like.", [
        _gm_choice("listen", "Listen to expectations", "Open negotiation tone.", {"profile_changes": {"actor": {"state.gm_trust": 2}}, "relationship": {"negotiation_goodwill": 3, "communication": 3}}),
        _gm_choice("anchor", "Anchor below market", "Hard line.", {"profile_changes": {"actor": {"state.morale": -5, "state.gm_trust": -3}}, "relationship": {"negotiation_goodwill": -6, "grievance": 5}}),
    ], ctx["contract"].get("years_remaining", 0) <= 2)
    _reg("discuss_retirement", "contract", "Discuss retirement / future plans", "I'm thinking about how much longer I want to do this.", [
        _gm_choice("support", "Support whatever he decides", "Dignity.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.belonging": 3}}, "relationship": {"loyalty": 4}}),
        _gm_choice("win_now", "Ask for one more push", "Competitive ask.", {"profile_changes": {"actor": {"state.morale": 1, "state.focus": 2}}, "relationship": {"respect": 2}}),
    ], float(ctx["age"]) >= 34)

    # Trade / movement (37-44)
    _reg("ask_trade_welcome", "trade", "Ask whether player would welcome a trade", "If it's the right situation, I'm willing to listen.", [
        _gm_choice("explore", "Explore mutual interest", "Trade openness.", {"profile_changes": {"actor": {"state.morale": 1}}, "relationship": {"trust": 1}}),
        _gm_choice("stay", "Encourage staying", "Commitment.", {"profile_changes": {"actor": {"state.belonging": 2}}, "relationship": {"loyalty": 2}}),
    ], ctx["struggling"] or float(ctx["state"].get("role_satisfaction") or 55) <= 45)
    _reg("tell_being_shopped", "trade", "Tell player they are being shopped", "So it's true — you're shopping me.", [
        _gm_choice("honest", "Confirm with honesty", "Transparency.", {"profile_changes": {"actor": {"state.morale": -5, "state.gm_trust": -6}}, "relationship": {"trust": -8, "grievance": 6}}),
        _gm_choice("context", "It's the business side", "Business framing.", {"profile_changes": {"actor": {"state.morale": -3, "state.gm_trust": -3}}, "relationship": {"trust": -4}}),
    ], ctx["trade_attempts"] >= 1 or ctx["trade_rumor_heat"] >= 20)
    _reg("reassure_not_shopped", "trade", "Reassure player they are not being shopped", "Good — I needed to hear that.", [
        _gm_choice("firm", "Firm reassurance", "Trust rebuild.", {"profile_changes": {"actor": {"state.morale": 3, "state.gm_trust": 4}}, "relationship": {"trust": 5, "loyalty": 3}}),
        _gm_choice("vague", "Vague reassurance", "Weak trust.", {"profile_changes": {"actor": {"state.gm_trust": -2 if rel.get('broken_promises') else 1}}, "relationship": {"trust": -2 if rel.get("broken_promises") else 1}}),
    ], ctx["trade_rumor_heat"] >= 8)
    _waiver_hint = ""
    if ctx["contract"].get("has_trade_protection") and ctx.get("player") is not None:
        try:
            from app.sim_engine.trades.clause_consent import preview_waiver_chance

            _team_w = (getattr(session, "team_by_id", None) or {}).get(_meeting_team_id(session))
            _pv = preview_waiver_chance(session, ctx["player"], _team_w)
            _waiver_hint = f"Odds he agrees: ~{round(float(_pv['chance']) * 100)}%"
            if _pv.get("notes"):
                _waiver_hint += " (" + ", ".join(str(n) for n in _pv["notes"][:3]) + ")"
            _waiver_hint += ". A no locks the ask until the next window."
        except Exception:
            _waiver_hint = ""
    _reg("ask_ntc_waiver", "trade", f"Ask player to waive his {ctx['contract'].get('clause_label') or 'NTC/NMC'}", "That's a big ask. I need a good reason.", [
        _gm_choice("destination", "Make the case for waiving", _waiver_hint or "Ask him to open up his trade protection.", {"profile_changes": {"actor": {"state.media_stress": 2}}, "relationship": {"trust": -2}, "ntc_waiver_request": True}),
        _gm_choice("withdraw", "Withdraw the request", "Preserve relationship.", {"profile_changes": {"actor": {"state.gm_trust": 2}}, "relationship": {"trust": 2}}),
    ], ctx["contract"].get("has_trade_protection") and not _gm_on_cooldown(entity, "ask_ntc_waiver", ctx["day"]))
    _reg("ask_preferred_destinations", "trade", "Ask for preferred destinations", "If a move happens, here's what I'd consider.", [
        _gm_choice("listen", "Listen to list", "Intel gathering.", {"profile_changes": {"actor": {"state.gm_trust": 1}}, "relationship": {"communication": 2}}),
        _gm_choice("discourage", "Discourage trade talk", "Shut down.", {"profile_changes": {"actor": {"state.morale": -2}}, "relationship": {"trust": -2}}),
    ], ctx["contract"].get("has_trade_protection") or ctx["trade_rumor_heat"] >= 15)
    _reg("discuss_ahl_assignment", "trade", "Discuss AHL assignment", "Sending me down is a message.", [
        _gm_choice("development", "Frame as development", "Soft landing.", {"profile_changes": {"actor": {"state.focus": 2, "state.morale": -4}}, "relationship": {"communication": 2}}),
        _gm_choice("performance", "Performance-based", "Accountability.", {"profile_changes": {"actor": {"state.morale": -5, "state.focus": 3}}, "relationship": {"respect": 1, "grievance": 3}}),
    ], ctx["on_nhl"] and ctx["struggling"] and float(ctx["age"]) <= 28)
    _reg("discuss_call_up", "trade", "Discuss call-up opportunity", "I'm ready for the NHL.", [
        _gm_choice("soon", "Call-up is possible soon", "Hope.", {"profile_changes": {"actor": {"state.morale": 4, "state.confidence": 3}}, "promise": {"type": "call_up_opportunity", "player_id": ctx["player_id"], "due_games": 14, "description": "Evaluate for NHL call-up.", "success_readiness": 0.5}, "relationship": {"trust": 3}}),
        _gm_choice("work", "Keep working in AHL", "Patience.", {"profile_changes": {"actor": {"state.focus": 2, "state.morale": -1}}, "relationship": {"respect": 1}}),
    ], ctx["on_ahl"])
    _reg("address_trade_rumors", "trade", "Address trade rumors", "The rumors are everywhere. What's true?", [
        _gm_choice("deny", "Deny active talks", "Media calm.", {"profile_changes": {"actor": {"state.media_stress": -2}}, "relationship": {"trust": 2 if ctx["trade_attempts"] == 0 else -4}}),
        _gm_choice("acknowledge", "Acknowledge uncertainty", "Honest.", {"profile_changes": {"actor": {"state.gm_trust": 2, "state.morale": -2}}, "relationship": {"honesty": 3}}),
    ], ctx["trade_rumor_heat"] >= 10)

    # Team / relationships (45-48)
    _reg("ask_coaching_relationship", "team", "Ask about coaching relationship", "My relationship with the coach is… complicated.", [
        _gm_choice("mediate", "Offer to mediate with coach", "Bridge building.", {"profile_changes": {"actor": {"state.coach_trust": 3, "state.gm_trust": 3}}, "relationship": {"communication": 3}}),
        _gm_choice("support_coach", "Back coaching staff", "Hierarchy.", {"profile_changes": {"actor": {"state.coach_trust": 1, "state.morale": -1}}, "relationship": {"respect": 1}}),
    ], float(ctx["state"].get("coach_trust") or 55) <= 48)
    _reg("ask_locker_room_concerns", "team", "Ask about locker-room concerns", "There are some things in the room worth discussing.", [
        _gm_choice("listen", "Listen confidentially", "Safe space.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.belonging": 2}}, "relationship": {"trust": 4}}),
        _gm_choice("address", "Promise to address with leadership", "Action.", {"profile_changes": {"actor": {"state.morale": 2}}, "relationship": {"trust": 3}}),
    ], float(ctx["state"].get("belonging") or 70) <= 58 or float(ctx["state"].get("morale") or 70) <= 52)
    _reg("discuss_leadership", "team", "Discuss leadership / captaincy", "Leadership matters to this team.", [
        _gm_choice("praise_leader", "Praise leadership impact", "Recognition.", {"profile_changes": {"actor": {"state.confidence": 3, "state.morale": 2}}, "relationship": {"respect": 3}}),
        _gm_choice("expect_more", "Expect more vocal leadership", "Challenge.", {"profile_changes": {"actor": {"state.focus": 3}}, "relationship": {"respect": 2}}),
    ], float(p.get("leadership", 50)) >= 65)
    _reg("ask_mentor_younger", "team", "Ask player to mentor younger teammate", "I can help the young guys.", [
        _gm_choice("assign", "Assign mentorship role", "Culture building.", {"profile_changes": {"actor": {"state.belonging": 3, "state.morale": 2}}, "promise": {"type": "mentor_assignment", "player_id": ctx["player_id"], "due_games": 15, "description": "Mentor a younger teammate.", "success_readiness": 0.3}, "relationship": {"loyalty": 3}}),
        _gm_choice("decline", "Not the right time", "Pass.", {"profile_changes": {"actor": {"state.morale": -1}}, "relationship": {}}),
    ], float(p.get("leadership", 50)) >= 60 or float(entity.get("room_value") or 0) >= 65)

    # Personal (49-50)
    _reg("personal_wellbeing_check", "personal", "Check in on personal wellbeing", "I appreciate you asking off the ice.", [
        _gm_choice("support", "Offer support resources", "Care.", {"profile_changes": {"actor": {"state.personal_stress": -6, "state.gm_trust": 5}}, "relationship": {"trust": 5, "loyalty": 2}}),
        _gm_choice("boundaries", "Respect privacy", "Space.", {"profile_changes": {"actor": {"state.gm_trust": 2}}, "relationship": {"respect": 2}}),
    ], float(ctx["state"].get("personal_stress") or 30) >= 45 or float(ctx["life"].get("relocation_strain") or 0) >= 40)
    _reg("repair_relationship", "personal", "Repair relationship / clear the air", "We should talk about where things stand between us.", [
        _gm_choice("apologize", "Apologize for past friction", "Accountability.", {"profile_changes": {"actor": {"state.gm_trust": 6, "state.morale": 3}}, "relationship": {"trust": 6, "grievance": -8}, "clear_broken_promises": True}),
        _gm_choice("reset", "Reset expectations together", "Fresh start.", {"profile_changes": {"actor": {"state.gm_trust": 4, "state.focus": 2}}, "relationship": {"communication": 4}}),
        _gm_choice("deflect", "Minimize past issues", "Avoidance.", {"profile_changes": {"actor": {"state.gm_trust": -6, "state.morale": -3}}, "relationship": {"trust": -7, "grievance": 4}}),
    ], rel.get("label") in ("Strained", "Broken") or rel.get("broken_promises", 0) > 0)

    if str(interaction_type).startswith("habit_"):
        try:
            from app.sim_engine.franchise.player_directives import build_templates as _dir_templates  # noqa: WPS433

            for _t in _dir_templates(ctx, _gm_choice):
                templates[_t["id"]] = _t
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if interaction_type in ("set_development_goal", "set_potential_goal"):
        try:
            from app.sim_engine.franchise.development_goals import build_templates as _goal_templates  # noqa: WPS433

            for _t in _goal_templates(session, ctx, _gm_choice):
                templates[_t["id"]] = _t
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if str(interaction_type).startswith("program_"):
        try:
            from app.sim_engine.franchise.player_directives import build_program_templates as _prog_templates  # noqa: WPS433

            for _t in _prog_templates(ctx, _gm_choice):
                templates[_t["id"]] = _t
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if str(interaction_type).startswith("rolepact_"):
        try:
            from app.sim_engine.franchise.role_acceptance import build_templates as _role_templates  # noqa: WPS433

            for _t in _role_templates(ctx, _gm_choice):
                templates[_t["id"]] = _t
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    tpl = templates.get(interaction_type)
    if interaction_type in ("offer_pp_opportunity", "offer_pk_opportunity") and ctx["on_nhl"] and not ctx["is_goalie"]:
        key = interaction_type.split("_")[1]
        role = _st_roles.book(session).get(ctx["player_id"], {}).get("roles", {}).get(key, {})
        rank = role.get("expected") or 2
        unit = key.upper() + str(rank)
        seconds = 60 if rank == 1 else 30
        tpl.update(title=f"Discuss {unit} minutes", available=True,
                   player_line=f"I want real shifts on {unit}. What would it take to earn those minutes?")
        choice = tpl["choices"][0]
        choice.update(label=f"Commit to {unit}", detail=f"Play {seconds} seconds in one of eight games with opportunities.")
        choice["outcome"]["promise"].update(target_unit=rank, description=f"Give him {seconds} seconds on {unit} in a game.")
    if tpl is None:
        return None
    if interaction_type == "discuss_call_up":
        bucket = ""
        for pid, pl, b in _gm_user_org_players(session):
            if pid == ctx["player_id"]:
                bucket = b
                break
        if bucket != "ahl_roster":
            return None
    if not tpl.get("available", True):
        return None
    if _gm_on_cooldown(entity, interaction_type, ctx["day"]):
        return None
    meeting_id = f"gmmeet_{uuid.uuid4().hex[:12]}"
    meeting = {
        "id": meeting_id,
        "interaction_type": interaction_type,
        "category": tpl["category"],
        "title": tpl["title"],
        "initiator": "gm",
        "player_id": ctx["player_id"],
        "player_name": name,
        "status": "pending",
        "dialogue": [
            {"speaker": "GM", "text": tpl["title"] + "."},
            {"speaker": name, "text": _u_dynamic_player_line(ctx, tpl["player_line"], tpl["category"], interaction_type)},
        ],
        "choices": tpl["choices"],
        "ovr_explanation": ctx["ovr_trend"] if interaction_type in ("explain_ovr_rising", "explain_ovr_falling") else None,
        "relationship": rel,
        "trigger_reasons": _gm_meeting_trigger_reasons(ctx, interaction_type),
        "expires_day": ctx["day"] + 5,
    }
    return meeting


def get_available_gm_interactions(session: Any, player_id: str) -> List[Dict[str, Any]]:
    day, _, _ = _u_current_meta(session)
    cache = dict(getattr(session, "_gm_interactions_cache", None) or {})
    cache_key = f"{player_id}:situ1:{day}"
    if cache_key in cache:
        return list(cache[cache_key])
    # Only today's entries are ever valid — don't let the cache grow inside the save.
    cache = {k: v for k, v in cache.items() if str(k).endswith(f":{day}")}
    ctx = _gm_build_context(session, player_id)
    if not ctx.get("entity"):
        return []
    catalog_ids = [
        *_situations.SCENES,
        *_plans.TOPIC_IDS,
        "address_social_post",
        "discuss_ice_time", "offer_increased_ice_time", "explain_reduced_ice_time", "discuss_line_assignment",
        "discuss_promotion", "discuss_demotion", "offer_pp_opportunity", "explain_pp_removal", "offer_pk_opportunity",
        "discuss_healthy_scratch", "discuss_return_lineup", "discuss_goalie_workload",
        "praise_performance", "challenge_performance", "ask_struggles", "discuss_scoring_drought",
        "discuss_defensive_struggles", "discuss_improvement", "discuss_consistency", "discuss_playoff_performance",
        "explain_ovr_rising", "explain_ovr_falling", "discuss_development_plan", "set_development_priority",
        "discuss_stalled_development", "discuss_aging_decline", "discuss_conditioning", "discuss_injury_recovery",
        "set_development_goal", "set_potential_goal",
        "ask_extension_interest", "long_term_plans", "future_uncertain", "discuss_role_next_season",
        "discuss_upcoming_fa", "hometown_discount", "contract_expectations", "discuss_retirement",
        "ask_trade_welcome", "tell_being_shopped", "reassure_not_shopped", "ask_ntc_waiver",
        "ask_preferred_destinations", "discuss_ahl_assignment", "discuss_call_up", "address_trade_rumors",
        "ask_coaching_relationship", "ask_locker_room_concerns", "discuss_leadership", "ask_mentor_younger",
        "personal_wellbeing_check", "repair_relationship",
        # On-ice habits / development focus (player_directives.py)
        "habit_shoot_more", "habit_shoot_less", "habit_pass_more", "habit_pass_less",
        "habit_play_physical", "habit_focus_defense", "habit_develop_playmaking",
        # Role acceptance (role_acceptance.py)
        "rolepact_bottom_six", "rolepact_fourth_line", "rolepact_third_pair", "rolepact_shutdown",
        "rolepact_pp_specialist", "rolepact_backup_goalie",
        # Programs (player_directives.py): archetype conversions, skill camps, character programs, life check-ins
        "program_arch_sniper", "program_arch_playmaker", "program_arch_power", "program_arch_two_way_f", "program_arch_grinder",
        "program_arch_offensive_d", "program_arch_defensive_d", "program_arch_two_way_d",
        "program_skill_shooting", "program_skill_skating", "program_skill_passing", "program_skill_defense",
        "program_skill_strength", "program_skill_iq", "program_skill_goalie",
        "program_rehab", "program_aa", "program_anger", "program_counseling", "program_life_checkin",
    ]
    available: List[Dict[str, Any]] = []
    for iid in catalog_ids:
        built = _gm_build_interaction(session, ctx, iid)
        if built is None:
            continue
        cat_label = next((lbl for cid, lbl in GM_MEETING_CATEGORIES if cid == built["category"]), built["category"])
        available.append({"id": iid, "category": built["category"], "category_label": cat_label, "title": built["title"]})
    cache[cache_key] = available
    session._gm_interactions_cache = cache
    return available


def _gm_invalidate_interactions(session: Any, player_id: str) -> None:
    cache = dict(getattr(session, "_gm_interactions_cache", None) or {})
    pref = f"{player_id}:"
    session._gm_interactions_cache = {k: v for k, v in cache.items() if not str(k).startswith(pref)}


def _u_record_meeting_walkout(session: Any, ctx: Dict[str, Any], meeting: Dict[str, Any]) -> None:
    """A walk-out is news: it lands on the wire and, for a star, the trade-demand pressure."""
    entity = ctx.get("entity") or {}
    name = str(entity.get("player_name") or meeting.get("player_name") or "Player")
    pid = str(ctx.get("player_id") or "")
    try:
        event = {"id": f"uve_{uuid.uuid4().hex[:10]}", "kind": "meeting_walkout", "team_id": str(getattr(session, "user_team_id", "") or ""),
                 "participants": [pid], "player_id": pid, "player_name": name, "event_tier": "developing", "tone": "negative"}
        _u_record_storyline(
            session, event=event,
            headline=f"{name} storms out of meeting with GM",
            summary=f"Sources say a closed-door meeting about his {str(meeting.get('category') or 'role')} ended with {name} walking out.",
            cause_type="MEETING_WALKOUT", category="management", heat=66, public=True,
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    player = ctx.get("player")
    if player is not None:
        try:
            pst = _ensure_player_storyline_state(player)
            pst["meeting_walkouts"] = int(pst.get("meeting_walkouts") or 0) + 1
            pst["trade_rumor_heat"] = max(0, min(100, int(pst.get("trade_rumor_heat") or 0) + 8))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


def start_gm_player_meeting(session: Any, player_id: str, interaction_type: str) -> Dict[str, Any]:
    _ensure_gm_meeting_state(session)
    migrate_session_storyline_state(session)
    if not _u_player_in_user_org(session, str(player_id)):
        raise ValueError("He's no longer in your organization.")
    ctx = _gm_build_context(session, player_id)
    if not ctx.get("entity"):
        raise ValueError("Player not found in organization.")
    for open_id, open_m in list((getattr(session, "gm_active_meetings", None) or {}).items()):
        if (
            isinstance(open_m, dict)
            and str(open_m.get("player_id") or "") == str(player_id)
            and str(open_m.get("status") or "") != "resolved"
        ):
            # Same topic: pick the conversation back up where you left it.
            if str(open_m.get("interaction_type") or "") == str(interaction_type):
                return {"ok": True, "meeting": open_m, "resumed": True}
            # A different topic used to silently reopen the old one (you picked "ice time",
            # got the goalie-workload talk, and your answer was filed under it). Close the
            # unfinished one with no effects and start what the GM actually asked for.
            _gm_abandon_meeting(session, str(open_id), open_m)
    # He has to want to talk. An angry player refuses; one who thinks he's being moved
    # sends his agent; an unhappy one shows up but keeps it short.
    from app.sim_engine.franchise import player_mind as _mind  # noqa: WPS433

    will = _mind.willingness(ctx.get("entity"))
    if will["mode"] == "refuse":
        _mind.ledger_append(session, "meeting_refused", str(player_id), will["reason"], {"type": str(interaction_type)})
        raise ValueError(f"{ctx['entity'].get('player_name') or 'He'} declined the meeting. {will['reason']}")
    meeting = _gm_build_interaction(session, ctx, str(interaction_type))
    if meeting is None:
        # The menu may have been built before this player's situation changed.
        _gm_invalidate_interactions(session, str(player_id))
        raise ValueError("That conversation is not available for this player right now.")
    try:
        from app.sim_engine.franchise import meeting_conversation as _mconv  # noqa: WPS433

        topic = _gm_meeting_topic(str(interaction_type), str(meeting.get("category") or ""))
        _mconv.dress_opening(session, ctx, meeting, topic, _u_player_fact_bits(session, ctx["player_id"]))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if will["mode"] in ("agent", "curt"):
        meeting["attendance"] = will["mode"]
        meeting["attendance_note"] = will["reason"]
        if will["mode"] == "agent":
            meeting["via_agent"] = True
    active = dict(getattr(session, "gm_active_meetings", None) or {})
    active[str(meeting["id"])] = meeting
    session.gm_active_meetings = active
    return {"ok": True, "meeting": meeting}


def _gm_abandon_meeting(session: Any, meeting_id: str, meeting: Dict[str, Any]) -> None:
    """Drop an unfinished GM meeting (no effects) and note it in the history."""
    active = dict(getattr(session, "gm_active_meetings", None) or {})
    active.pop(str(meeting_id), None)
    session.gm_active_meetings = active
    try:
        hist = list(getattr(session, "gm_meeting_history", None) or [])
        hist.append({
            "id": f"gm_abandon_{str(meeting_id)[-8:]}",
            "player_id": str(meeting.get("player_id") or ""),
            "player_name": str(meeting.get("player_name") or ""),
            "interaction_type": str(meeting.get("interaction_type") or ""),
            "initiator": "gm",
            "choice_id": "",
            "choice_label": "Left unfinished",
            "status": "abandoned",
            "calendar_day": int(_u_current_meta(session)[0]),
            "summary": f"You moved on from \"{meeting.get('title') or 'the conversation'}\" before it was settled.",
        })
        session.gm_meeting_history = hist[-GM_MEETING_HISTORY_MAX:]
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _soften_meeting_outcome(node: Any) -> None:
    if isinstance(node, dict):
        node.pop("readiness_changes", None)
        promise = node.get("promise")
        if isinstance(promise, dict):
            promise["due_games"] = max(2, int(promise.get("due_games") or 5) - 2)
            if promise.get("failure_readiness") not in (None, ""):
                promise["failure_readiness"] = round(float(promise.get("failure_readiness") or 0) * 0.5, 2)
            node["promise_softened"] = True
        for key, value in list(node.items()):
            if key == "promise":
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value) < 0:
                node[key] = round(float(value) * 0.4, 2)
            else:
                _soften_meeting_outcome(value)
    elif isinstance(node, list):
        for item in node:
            _soften_meeting_outcome(item)


def _gm_meeting_topic(interaction_type: str, category: str) -> str:
    iid = str(interaction_type or "")
    cat = str(category or "")
    if iid.startswith("habit_") or iid.startswith(("program_arch_", "program_skill_")):
        return "performance"
    if iid.startswith("program_"):
        return "room"
    if cat == "role" or any(bit in iid for bit in ("ice", "line", "promotion", "demotion", "pp_", "pk_", "scratch", "workload", "call_up", "ahl")):
        return "role"
    if cat == "performance" or any(bit in iid for bit in ("praise", "challenge", "struggle", "scoring", "defensive", "consistency", "ovr", "conditioning", "injury")):
        return "performance"
    if cat == "contract" or any(bit in iid for bit in ("extension", "contract", "fa", "discount", "retirement", "long_term")):
        return "contract"
    if cat == "trade" or any(bit in iid for bit in ("trade", "shopped", "ntc", "destination", "rumor")):
        return "trade"
    return "room"


def _gm_player_pushback(choice: Dict[str, Any], facts: Dict[str, Any], topic: str) -> str:
    """Second player line answers the choice the GM just made, using his real numbers."""
    label = str(choice.get("label") or "that").rstrip(".")
    if facts.get("goalie") and facts.get("line"):
        cited = f"I'm {facts['line']}."
    elif facts.get("gp"):
        cited = f"I'm at {facts.get('line')}."
    else:
        cited = ""
    if topic == "role":
        ask = "So is that the ice and the line I should expect this week, or are you moving me?"
    elif topic == "performance":
        ask = "What do you want different from me in the next game?"
    elif topic == "contract":
        ask = "Where does that leave the deal — term, money, or both?"
    elif topic == "trade":
        ask = "Am I in your plans here, or should I be ready to go?"
    else:
        ask = "What do you need from me in the room before the next game?"
    return " ".join(bit for bit in (f"Alright. {label}.", cited, ask) if bit)


def _gm_followup_choices(choice: Dict[str, Any], *, topic: str = "room") -> List[Dict[str, Any]]:
    """Second beat answers the question he just asked. Confirm keeps the answer; soften eases it; press makes him answer back."""
    base = copy.deepcopy(choice.get("outcome") or {})
    soft = copy.deepcopy(base)
    _soften_meeting_outcome(soft)
    soft_rel = dict(soft.get("relationship") or {})
    soft_rel["trust"] = int(soft_rel.get("trust") or 0) + 2
    soft["relationship"] = soft_rel
    hard = copy.deepcopy(base)
    hard_rel = dict(hard.get("relationship") or {})
    hard_rel["respect"] = int(hard_rel.get("respect") or 0) + 1
    hard["relationship"] = hard_rel
    cid = str(choice.get("id") or "choice")
    label = str(choice.get("label") or "what I just said")
    by_topic = {
        "role": (
            ("That's your ice this week", "The minutes and the line I just laid out are the sheet."),
            ("I'll find you another shift", "Play the next one the right way and the ice goes up. I'm not writing it in pen."),
            ("Tell me the job you heard", "Say the role back so we don't leave with two different sheets."),
        ),
        "performance": (
            ("That's the standard", f"{label}. That's what I want in the next game."),
            ("One stretch doesn't bury you", "I'm not nailing you to this run. Show me the next game."),
            ("Walk me through the chances", "Tell me which ones you think you left out there."),
        ),
        "contract": (
            ("That's where the deal stands", f"{label}. That's the number and the term on the table."),
            ("I'll look at the number again", "I'll take another pass at the structure before this goes to your agent."),
            ("Tell me the term you want", "Say the years and the role you're actually asking for."),
        ),
        "trade": (
            ("That's the situation", f"{label}. That's where this stands."),
            ("You're not on the block tonight", "I'm not making a call on you before the next game."),
            ("Name the places you'd accept", "If it comes to that, tell me where you'd go."),
        ),
        "room": (
            ("That's what I need from you", f"{label}. That's the ask."),
            ("We'll pick this up after the game", "I'm not dragging this out. Play, then we talk again."),
            ("Say it back to me", "Repeat what you heard so the room gets one version."),
        ),
    }
    lines = by_topic.get(topic) or by_topic["room"]
    outcomes = (base, soft, hard)
    suffixes = ("confirm", "soften", "press")
    return [
        _gm_choice(f"{cid}__{suffix}", text, detail, outcome)
        for (text, detail), outcome, suffix in zip(lines, outcomes, suffixes)
    ]


def _rewrite_canned_meeting_beats(session: Any) -> None:
    """Meetings already on the second beat were saved with the old three buttons. Rewrite those in place."""
    active = getattr(session, "gm_active_meetings", None) or {}
    if not isinstance(active, dict):
        return
    for meeting in active.values():
        if not isinstance(meeting, dict) or int(meeting.get("beat") or 0) < 1:
            continue
        choices = list(meeting.get("choices") or [])
        if not any(str(c.get("label") or "") == "That's the call" for c in choices):
            continue
        confirm = next((c for c in choices if str(c.get("id") or "").endswith("__confirm")), None)
        if not isinstance(confirm, dict):
            continue
        cid = str(confirm.get("id") or "")
        base_id = cid[: -len("__confirm")] if cid.endswith("__confirm") else cid
        dialogue = list(meeting.get("dialogue") or [])
        gm_text = ""
        for line in reversed(dialogue):
            if isinstance(line, dict) and str(line.get("speaker") or "") == "GM":
                gm_text = str(line.get("text") or "")
                break
        topic = _gm_meeting_topic(
            str(meeting.get("interaction_type") or ""),
            str(meeting.get("category") or ""),
        )
        synthetic = {
            "id": base_id or "choice",
            "label": gm_text or "what I just said",
            "outcome": dict(confirm.get("outcome") or {}),
        }
        reply = _gm_player_pushback(
            synthetic,
            _u_player_fact_bits(session, str(meeting.get("player_id") or "")),
            topic,
        )
        name = str(meeting.get("player_name") or "Player")
        for line in reversed(dialogue):
            if not isinstance(line, dict):
                continue
            text = str(line.get("text") or "")
            if str(line.get("speaker") or "") == name or text.endswith("this week."):
                line["text"] = reply
                break
        meeting["dialogue"] = dialogue
        meeting["choices"] = _gm_followup_choices(synthetic, topic=topic)


def resolve_gm_player_meeting(session: Any, meeting_id: str, choice_id: str) -> Dict[str, Any]:
    _ensure_gm_meeting_state(session)
    active = dict(getattr(session, "gm_active_meetings", None) or {})
    meeting = active.get(str(meeting_id))
    if meeting is None:
        raise ValueError(f"Active GM meeting not found: {meeting_id}")
    choice = next((c for c in (meeting.get("choices") or []) if str(c.get("id")) == str(choice_id)), None)
    if choice is None:
        raise ValueError(f"Choice not found: {choice_id}")
    from app.sim_engine.franchise import meeting_conversation as _mconv  # noqa: WPS433

    topic = _gm_meeting_topic(
        str(meeting.get("interaction_type") or ""),
        str(meeting.get("category") or ""),
    )
    if int(meeting.get("beat") or 0) < 1:
        name = str(meeting.get("player_name") or "Player")
        facts = _u_player_fact_bits(session, str(meeting.get("player_id") or ""))
        ctx0 = _gm_build_context(session, str(meeting.get("player_id") or ""))
        if not meeting.get("conversation"):
            _mconv.dress_opening(session, ctx0, meeting, topic, facts)
            choice = next((c for c in (meeting.get("choices") or []) if str(c.get("id")) == str(choice_id)), choice)
        _mconv.react(session, ctx0, meeting, choice, topic, facts)
        active[str(meeting_id)] = meeting
        session.gm_active_meetings = active
        last = (meeting.get("dialogue") or [{}])[-1]
        return {
            "ok": True,
            "continued": True,
            "meeting": meeting,
            "message": str(last.get("text") or ""),
            "player_name": name,
            "player_id": meeting.get("player_id"),
        }
    ctx = _gm_build_context(session, str(meeting.get("player_id") or ""))
    choice, scene = _mconv.finalize(session, ctx, meeting, choice)
    outcome = dict(choice.get("outcome") or {})
    result = _gm_apply_meeting_outcome(session, ctx, str(meeting.get("interaction_type") or ""), choice)
    result["scene"] = scene
    _meeting_impact_from_scene(result.get("impact"), scene)
    result["conversation"] = {**dict(meeting.get("conversation") or {}), "tension": scene.get("tension_end"), "reaction": scene.get("reaction")}
    if scene.get("walked_out"):
        _u_record_meeting_walkout(session, ctx, meeting)
    if outcome.get("social_action") and not scene.get("walked_out"):
        try:
            from services.player_social_engine import apply_social_meeting_choice  # noqa: WPS433

            apply_social_meeting_choice(session, str(meeting.get("player_id") or ""), str(outcome.get("social_action")))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if outcome.get("ntc_waiver_request"):
        player = ctx.get("player")
        utid = str(getattr(session, "user_team_id", "") or "")
        team = (getattr(session, "team_by_id", None) or {}).get(utid)
        try:
            # One source of truth: consent is recorded (and honored by trade rules),
            # deterministic per player + window, and a "no" can't be re-asked in that window.
            from app.sim_engine.trades.clause_consent import request_clause_waiver

            waiver = request_clause_waiver(
                session, player, source_team=team, destination_team=None, origin="meeting",
                team_by_id=getattr(session, "team_by_id", None), context={"meeting_request": True},
            )
            result["ntc_waiver"] = {**waiver, "meeting_context": True}
            odds = waiver.get("accept_chance")
            odds_txt = f" (odds were ~{round(float(odds) * 100)}%)" if odds is not None else ""
            if waiver.get("accepted"):
                result["message"] = (
                    waiver.get("message")
                    or f"{meeting.get('player_name')} agreed to waive his {waiver.get('clause_label') or 'clause'}{odds_txt}. You can trade him this window."
                )
            elif waiver.get("can_request") is False and waiver.get("reason"):
                result["message"] = str(waiver.get("reason"))
            else:
                why = str(waiver.get("reason") or "").strip()
                again = str(waiver.get("reask_after_label") or "").strip()
                result["message"] = (
                    f"{meeting.get('player_name')} won't waive his {waiver.get('clause_label') or 'clause'}{odds_txt}"
                    + (f" — {why}" if why else "")
                    + (f". You can ask again after {again}." if again else ".")
                )
        except Exception as exc:
            result["ntc_waiver"] = {"error": str(exc)}
    if outcome.get("hometown_discount_request"):
        try:
            from services.negotiation_meetings import ask_hometown_discount  # noqa: WPS433

            hd = ask_hometown_discount(session, str(meeting.get("player_id") or ""))
            result["hometown_discount"] = hd
            if hd.get("message"):
                result["message"] = str(hd["message"])
        except Exception as exc:
            result["hometown_discount"] = {"error": str(exc)}
    if outcome.get("meeting_plan"):
        plan_res = _plans.apply_from_meeting(session, ctx, outcome, scene)
        if plan_res:
            result["plan"] = plan_res
            result["message"] = str(plan_res["message"])
            if isinstance(result.get("impact"), dict):
                result["impact"].setdefault("notes", []).insert(0, str(plan_res["message"]))
    if outcome.get("gm_directive"):
        try:
            from app.sim_engine.franchise.player_directives import apply_from_meeting as _apply_directive  # noqa: WPS433

            dres = _apply_directive(session, ctx, outcome, scene)
            if dres:
                result["directive"] = dres
                if dres.get("message"):
                    result["message"] = str(dres["message"])
                    imp = result.get("impact")
                    if isinstance(imp, dict):
                        imp.setdefault("notes", []).insert(0, str(dres["message"]))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if outcome.get("gm_program"):
        try:
            from app.sim_engine.franchise.player_directives import apply_program as _apply_program  # noqa: WPS433

            pres = _apply_program(session, ctx, outcome, scene)
            if pres:
                result["program"] = pres
                if pres.get("message"):
                    result["message"] = str(pres["message"])
                    imp = result.get("impact")
                    if isinstance(imp, dict):
                        imp.setdefault("notes", []).insert(0, str(pres["message"]))
                        for ln in list(pres.get("life_report") or [])[1:8]:
                            imp["notes"].append(str(ln))
            _gm_invalidate_interactions(session, str(meeting.get("player_id") or ""))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if outcome.get("devgoal") or outcome.get("potgoal"):
        try:
            from app.sim_engine.franchise.development_goals import apply_from_meeting as _apply_goal  # noqa: WPS433

            gres = _apply_goal(session, ctx, outcome, scene)
            if gres:
                result["development_goal"] = gres
                if gres.get("message"):
                    result["message"] = str(gres["message"])
                    imp = result.get("impact")
                    if isinstance(imp, dict):
                        imp.setdefault("notes", []).insert(0, str(gres["message"]))
            _gm_invalidate_interactions(session, str(meeting.get("player_id") or ""))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if outcome.get("gm_role_pact"):
        try:
            from app.sim_engine.franchise.role_acceptance import apply_from_meeting as _apply_role  # noqa: WPS433

            rres = _apply_role(session, ctx, outcome, scene)
            if rres:
                result["role_pact"] = rres
                if rres.get("message"):
                    result["message"] = str(rres["message"])
                    imp = result.get("impact")
                    if isinstance(imp, dict):
                        imp.setdefault("notes", []).insert(0, str(rres["message"]))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    meeting["status"] = "resolved"
    active.pop(str(meeting_id), None)
    session.gm_active_meetings = active
    _gm_mark_attention_addressed(
        session,
        str(meeting.get("player_id") or ""),
        swing=float(result.get("morale_change") or 0),
    )
    _gm_invalidate_interactions(session, str(meeting.get("player_id") or ""))
    return result


def resolve_player_meeting_interaction(session: Any, interaction_id: str, choice_id: str) -> Dict[str, Any]:
    """Resolve a player-initiated universe meeting and record GM meeting history."""
    _ensure_gm_meeting_state(session)
    migrate_session_storyline_state(session)
    all_rows = list(getattr(session, "universe_interactions", None) or [])
    interaction_pre = next((row for row in all_rows if str(row.get("id") or "") == str(interaction_id)), None)
    if interaction_pre is None:
        interaction_pre = next(
            (row for row in (getattr(session, "universe_interaction_queue", None) or []) if str(row.get("id") or "") == str(interaction_id)),
            None,
        )
    player_id = str((interaction_pre or {}).get("player_id") or (interaction_pre or {}).get("actor_id") or "")
    if player_id:
        _gm_entity(session, player_id)
    choice_pre = next(
        (c for c in ((interaction_pre or {}).get("choices") or []) if str(c.get("id") or "") == str(choice_id)),
        None,
    )
    choice_label = str((choice_pre or {}).get("label") or choice_id)
    if (
        interaction_pre is not None
        and str(interaction_pre.get("status") or "pending") == "pending"
        and player_id
        and str(interaction_pre.get("team_id") or "") == str(getattr(session, "user_team_id", "") or "")
        and not _u_player_in_user_org(session, player_id)
    ):
        interaction_pre["status"] = "withdrawn"
        interaction_pre["withdrawn_reason"] = "left_organization"
        raise ValueError("He's no longer in your organization — that request was withdrawn.")
    if interaction_pre is not None and str(interaction_pre.get("status") or "pending") != "pending":
        # M9: a request that already expired or was answered can't be reopened.
        raise ValueError(f"That meeting is already {interaction_pre.get('status')}.")
    from app.sim_engine.franchise import meeting_conversation as _mconv  # noqa: WPS433

    req_topic = _gm_meeting_topic(str((interaction_pre or {}).get("kind") or ""), str((interaction_pre or {}).get("category") or ""))
    if interaction_pre is not None and player_id:
        ent_name = str(((getattr(session, "universe_players", None) or {}).get(player_id) or {}).get("player_name") or "")
        if ent_name and not interaction_pre.get("player_name"):
            interaction_pre["player_name"] = ent_name  # M7: requests carried no name
    if interaction_pre is not None and int(interaction_pre.get("beat") or 0) < 1 and choice_pre is not None:
        name = str(interaction_pre.get("player_name") or "Player")
        if not interaction_pre.get("id"):
            interaction_pre["id"] = str(interaction_id)
        ctx_req = _gm_build_context(session, player_id) if player_id else {}
        if ctx_req.get("entity"):
            facts = _u_player_fact_bits(session, player_id)
            if not interaction_pre.get("conversation"):
                _mconv.dress_opening(session, ctx_req, interaction_pre, req_topic, facts)
                choice_pre = next((c for c in (interaction_pre.get("choices") or []) if str(c.get("id")) == str(choice_id)), choice_pre)
            # M7: the second beat follows the topic he raised, not generic room lines.
            _mconv.react(session, ctx_req, interaction_pre, choice_pre, req_topic, facts)
        else:
            dialogue = list(interaction_pre.get("dialogue") or [])
            dialogue.append({"speaker": "GM", "text": choice_label})
            interaction_pre["dialogue"] = dialogue
            interaction_pre["beat"] = 1
            interaction_pre["choices"] = _gm_followup_choices(choice_pre, topic=req_topic)
        dialogue = list(interaction_pre.get("dialogue") or [])
        return {
            "ok": True,
            "continued": True,
            "meeting": interaction_pre,
            "interaction": interaction_pre,
            "message": dialogue[-1]["text"] if dialogue else "",
            "player_name": name,
            "player_id": str(interaction_pre.get("player_id") or interaction_pre.get("actor_id") or ""),
        }
    scene: Dict[str, Any] = {}
    if interaction_pre is not None and choice_pre is not None and interaction_pre.get("conversation") and player_id:
        ctx_fin = _gm_build_context(session, player_id)
        if ctx_fin.get("entity"):
            final_choice, scene = _mconv.finalize(session, ctx_fin, interaction_pre, choice_pre)
            interaction_pre["choices"] = [
                final_choice if str(c.get("id")) == str(choice_id) else c for c in (interaction_pre.get("choices") or [])
            ]
            # Keep the queue copy in step so whichever row resolves applies the final outcome.
            for row in list(getattr(session, "universe_interaction_queue", None) or []):
                if str(row.get("id") or "") == str(interaction_id) and row is not interaction_pre:
                    row["choices"] = interaction_pre["choices"]
            if scene.get("walked_out"):
                _u_record_meeting_walkout(session, ctx_fin, interaction_pre)
    result = resolve_universe_interaction(session, interaction_id, choice_id)
    interaction = dict(result.get("interaction") or {})
    player_id = str(interaction.get("player_id") or interaction.get("actor_id") or player_id)
    entity = _gm_entity(session, player_id) if player_id else {}
    receipts = dict(result.get("receipts") or {})
    summary = _summarize_meeting_receipts(receipts, choice_label)
    day, iso, _ = _u_current_meta(session)
    hist = list(getattr(session, "gm_meeting_history", None) or [])
    hist.append({
        "id": str(interaction.get("id") or interaction_id),
        "player_id": player_id,
        "player_name": interaction.get("player_name") or entity.get("player_name"),
        "interaction_type": interaction.get("kind"),
        "initiator": "player",
        "choice_id": choice_id,
        "choice_label": choice_label,
        "calendar_day": day,
        "calendar_iso": iso,
        "relationship_snapshot": _gm_relationship_summary(entity, session, player_id) if player_id else {},
        "receipts": receipts,
    })
    session.gm_meeting_history = hist[-GM_MEETING_HISTORY_MAX:]
    swing = 0.0
    for row in receipts.get("profiles") or []:
        if str(row.get("field") or "") in ("state.morale", "Morale"):
            try:
                swing += float(row.get("delta") or 0)
            except (TypeError, ValueError):
                pass
    if player_id:
        _gm_mark_attention_addressed(session, player_id, swing=swing)
    pname = str(interaction.get("player_name") or entity.get("player_name") or "Player")
    nav = _latest_promise_nav(session, player_id) if player_id else None
    out = {
        "ok": True,
        **result,
        "message": summary["message"],
        "effect_summary": summary["effect_summary"],
        "choice_label": choice_label,
        "relationship": _gm_relationship_summary(entity, session, player_id) if player_id else {},
        "impact": build_meeting_impact(
            receipts,
            player_name=pname,
            choice_label=choice_label,
            promise_made=bool(((choice_pre or {}).get("outcome") or {}).get("promise")),
        ),
        "navigate": nav,
        "player_id": player_id,
        "player_name": pname,
        "scene": scene or None,
    }
    _meeting_impact_from_scene(out.get("impact"), scene)
    return out


# ---------------------------------------------------------------------------
# Meetings office: explicit issues (what's wrong + which meeting fixes it) and
# positive openings, so the GM can see at a glance what needs doing.
# ---------------------------------------------------------------------------

#: Trade-stability pressure → meetings that address it, best first.
_MEETING_FIX_BY_PRESSURE: Dict[str, Tuple[str, ...]] = {
    "role": ("offer_increased_ice_time", "discuss_ice_time", "explain_reduced_ice_time", "discuss_goalie_workload", "discuss_healthy_scratch", "discuss_promotion", "discuss_line_assignment", "discuss_call_up"),
    "performance": ("discuss_ice_time", "offer_increased_ice_time", "discuss_promotion"),
    "contract": ("contract_expectations", "ask_extension_interest", "discuss_upcoming_fa"),
    "management": ("repair_relationship", "ask_locker_room_concerns"),
    "coach": ("ask_coaching_relationship", "repair_relationship"),
    "trade_exposure": ("reassure_not_shopped", "address_trade_rumors"),
    "personal": ("personal_wellbeing_check",),
    "human_life": ("personal_wellbeing_check",),
    "belonging": ("ask_locker_room_concerns", "repair_relationship"),
    "winning": ("ask_locker_room_concerns", "long_term_plans"),
    "organizational": ("long_term_plans", "ask_locker_room_concerns"),
    "development": ("discuss_development_plan", "discuss_stalled_development"),
    "temperament": ("ask_struggles", "repair_relationship"),
    "broken_promise": ("repair_relationship",),
    "demand_history": ("repair_relationship", "long_term_plans"),
}

_MEETING_SEVERITY_RANK = {"critical": 3, "warning": 2, "watch": 1}

_POSITIVE_REQUEST_TOKENS = ("mentor", "leader", "praise", "thank", "celebrat", "milestone", "bond", "captain", "community")
_NEGATIVE_REQUEST_KINDS = frozenset({
    "request_more_ice", "request_pp_time", "request_pk_time", "request_starting_role", "contract_clarity", "winning_concern_meeting",
})


def _gm_portrait_row(player: Any, pid: str, name: str = "", position: str = "", age: Any = None) -> Dict[str, Any]:
    """Headshot identity for the Meetings UI — same seam the roster uses (NHL photo + flag)."""
    row: Dict[str, Any] = {"id": str(pid), "player_id": str(pid)}
    if name:
        row["name"] = name
    if position:
        row["position"] = position
    if age is not None:
        row["age"] = age
    if player is None:
        return row
    ident = getattr(player, "identity", None)
    for src in (ident, player):
        if src is None:
            continue
        for key in ("nationality", "country", "birth_country"):
            val = getattr(src, key, None)
            if val:
                row.setdefault("nationality", str(getattr(val, "value", val)))
    try:
        from app.sim_engine.generation.player_headshots import merge_headshot_into_row

        row = merge_headshot_into_row(row, player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return row


def _gm_request_tone(kind: str) -> str:
    k = str(kind or "").lower()
    if k in _NEGATIVE_REQUEST_KINDS or "complain" in k or "demand" in k or "concern" in k:
        return "negative"
    if any(tok in k for tok in _POSITIVE_REQUEST_TOKENS):
        return "positive"
    return "neutral"


def _gm_stability_row(session: Any, player_id: str) -> Dict[str, Any]:
    try:
        from app.sim_engine.franchise.trade_stability_engine import ensure_trade_stability_state

        book = ensure_trade_stability_state(session)
        row = book.get(str(player_id))
        return dict(row) if isinstance(row, dict) else {}
    except Exception:
        return {}


def _gm_player_issues_and_openings(
    session: Any,
    *,
    player_id: str,
    entity: Dict[str, Any],
    rel: Dict[str, Any],
    contract: Dict[str, Any],
    ovr_trend: Dict[str, Any],
    trade_rumor_heat: int,
    player_promises: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(issues, openings) for one player. Each carries the numbers behind it and a
    suggested meeting (only one the player can actually be offered today)."""
    state = dict(entity.get("state") or {})
    personality = dict(entity.get("personality") or {})
    try:
        avail = get_available_gm_interactions(session, player_id)
    except Exception:
        avail = []
    titles = {str(a.get("id")): str(a.get("title") or a.get("id")) for a in avail}

    def fix_for(candidates: Tuple[str, ...]) -> Optional[Dict[str, str]]:
        for iid in candidates:
            if iid in titles:
                return {"interaction_id": iid, "label": titles[iid]}
        return None

    issues: List[Dict[str, Any]] = []
    openings: List[Dict[str, Any]] = []

    def issue(code: str, severity: str, category: str, headline: str, detail: str, fixes: Tuple[str, ...] = ()) -> None:
        issues.append({
            "code": code,
            "severity": severity,
            "category": category,
            "headline": headline,
            "detail": detail,
            "fix": fix_for(fixes) if fixes else None,
        })

    def opening(code: str, category: str, headline: str, detail: str, fixes: Tuple[str, ...]) -> None:
        fx = fix_for(fixes)
        if fx is None:
            return  # nothing to act on today — don't clutter the good-news column
        openings.append({"code": code, "category": category, "headline": headline, "detail": detail, "fix": fx})

    morale = float(state.get("morale") if state.get("morale") is not None else 55)
    gm_trust = float(rel.get("gm_trust") or 55)
    role_sat = float(rel.get("role_satisfaction") or 55)
    stress = float(state.get("personal_stress") if state.get("personal_stress") is not None else 30)
    broken = int(rel.get("broken_promises") or 0)

    stab = _gm_stability_row(session, player_id)
    pressures = dict(stab.get("pressures") or {})
    top_key = max(pressures.items(), key=lambda kv: float(kv[1] or 0), default=("", 0))[0] if pressures else ""
    try:
        from app.sim_engine.franchise.trade_stability_engine import primary_complaint_from_pressures

        complaint = primary_complaint_from_pressures(pressures) if pressures else ""
    except Exception:
        complaint = str(top_key).replace("_", " ")
    top_fixes = _MEETING_FIX_BY_PRESSURE.get(top_key, ())

    # --- problems -----------------------------------------------------------
    level = int(stab.get("escalation_level") or 0)
    if level >= 1:
        score = stab.get("trade_stability_score")
        head = {1: "Growing frustration", 2: "Disconnecting from the club"}.get(level, "At risk of demanding a trade")
        issue(
            "stability",
            "warning" if level == 1 else "critical",
            "trade",
            head,
            (f"What's eating him: {complaint}." if complaint else "He's unhappy here and hasn't said exactly why.")
            + (
                " He's close to asking out."
                if score is not None and float(score) < 30
                else " It's building, but it can still be talked down."
                if level == 1
                else " He's pulling away from the group."
            ),
            # Always end with conversations every player can be offered, so a critical
            # stability issue never shows up with no way to act on it.
            top_fixes + ("repair_relationship", "ask_locker_room_concerns", "long_term_plans"),
        )
    if broken:
        issue(
            "broken_promise",
            "critical" if broken >= 2 else "warning",
            "team",
            f"You broke {broken} promise{'s' if broken != 1 else ''} to him",
            "Every broken promise cuts his trust in management. Clear the air before it hardens.",
            ("repair_relationship",),
        )
    if gm_trust < 40:
        issue(
            "low_trust",
            "critical" if gm_trust < 28 else "warning",
            "team",
            "Doesn't trust management",
            (
                "He doesn't believe what management tells him anymore."
                if gm_trust < 28
                else "He's stopped taking your word at face value."
            )
            + (f" The relationship reads as {str(rel.get('label') or '').lower()}." if rel.get("label") else ""),
            ("repair_relationship", "ask_locker_room_concerns"),
        )
    if morale <= 45:
        issue(
            "low_morale",
            "critical" if morale <= 25 else "warning",
            "personal",
            "Morale is low" if morale > 25 else "Morale has collapsed",
            ("He's in a bad place" if morale <= 25 else "He's down")
            + (f", mostly over {complaint}." if complaint else ", and it's showing in the room."),
            top_fixes + ("ask_struggles", "personal_wellbeing_check"),
        )
    if role_sat <= 40:
        issue(
            "role",
            "warning",
            "role",
            "Unhappy with his role",
            "He thinks he's earned more minutes or a bigger job than he's getting.",
            _MEETING_FIX_BY_PRESSURE["role"],
        )
    if trade_rumor_heat >= 15:
        issue(
            "trade_rumors",
            "warning" if trade_rumor_heat >= 30 else "watch",
            "trade",
            "Trade rumours are getting to him",
            "His name keeps coming up in trade talk and he's reading all of it."
            if trade_rumor_heat >= 30
            else "He's started noticing his name in trade chatter.",
            _MEETING_FIX_BY_PRESSURE["trade_exposure"],
        )
    if stress >= 55:
        issue(
            "personal_stress",
            "warning" if stress >= 68 else "watch",
            "personal",
            "Dealing with off-ice stress",
            "Life away from the rink is weighing on him." if stress >= 68 else "Something away from the rink has him distracted.",
            ("personal_wellbeing_check",),
        )
    expiring = bool(contract.get("expiring")) or int(contract.get("years_remaining") or 9) <= 1
    if expiring and str(rel.get("label") or "") in ("Strained", "Broken"):
        issue(
            "walk_risk",
            "warning",
            "contract",
            "Expiring contract and unhappy — could walk",
            (
                f"His deal is up after this season and things between you are {str(rel.get('label') or 'strained').lower()}."
                + (" A big ego and an open market is a bad mix." if float(personality.get("ego", 50) or 50) >= 65
                   else " He's loyal by nature, so there's still time." if float(personality.get("loyalty", 50) or 50) >= 65
                   else " Other teams will notice.")
            ),
            ("discuss_upcoming_fa", "contract_expectations", "long_term_plans"),
        )
    for p in player_promises:
        left = p.get("games_remaining")
        try:
            left_i = int(left) if left is not None else None
        except (TypeError, ValueError):
            left_i = None
        need = int(p.get("required_progress", 1) or 1)
        have = int(p.get("progress", 0) or 0)
        if left_i is not None and left_i <= 3 and have < need:
            issue(
                "promise_due",
                "warning" if need - have > left_i else "watch",
                "role",
                "A promise is coming due",
                f"{str(p.get('description') or p.get('type') or 'Promise')} — delivered {have}/{need} games, "
                f"{left_i} game{'s' if left_i != 1 else ''} left. {_u_promise_how_to(str(p.get('type') or ''))}",
            )

    # --- good news ----------------------------------------------------------
    if ovr_trend.get("direction") == "up":
        opening(
            "hot",
            "performance",
            "Playing his best hockey",
            "His overall is trending up — recognition now boosts confidence and trust.",
            ("praise_performance", "explain_ovr_rising", "discuss_improvement"),
        )
    if expiring and str(rel.get("label") or "") in ("Strong", "Good"):
        opening(
            "extension_window",
            "contract",
            "Extension window is open",
            "He's happy here and his deal is ending — goodwill now makes the negotiation easier.",
            ("ask_extension_interest", "long_term_plans", "discuss_upcoming_fa"),
        )
    if float(personality.get("leadership", 50) or 50) >= 65 and morale >= 60 and gm_trust >= 55:
        opening(
            "leader",
            "team",
            "A leader in the room",
            "Give him a bigger voice — mentoring or leadership recognition strengthens the room.",
            ("plan_mentor", "ask_mentor_younger", "discuss_leadership"),
        )
    if int(entity.get("age") or 30) <= 23 and ovr_trend.get("direction") != "down" and morale >= 55:
        opening(
            "development",
            "development",
            "Young and ready to grow",
            "A clear development plan now pays off in his growth curve.",
            ("plan_raise_overall", "plan_rookie", "discuss_development_plan", "set_development_priority", "program_skill_skating", "program_skill_shooting"),
        )
    # Known off-ice problems: rehab, AA, anger management.
    _iss = entity.get("issues") if isinstance(entity.get("issues"), dict) else {}
    _issue_fix = {"substance": ("program_rehab",), "alcohol": ("program_aa", "program_rehab"), "anger": ("program_anger",)}
    _issue_name = {"substance": "Substance problem", "alcohol": "Drinking problem", "anger": "Anger and discipline problem"}
    for _k, _row in _iss.items():
        if not isinstance(_row, dict) or not _row.get("known") or float(_row.get("severity") or 0) < 12:
            continue
        _sev = float(_row.get("severity") or 0)
        issue(
            f"issue_{_k}",
            "critical" if _sev >= 60 else "warning",
            "personal",
            _issue_name.get(_k, _k),
            f"{int(_row.get('incidents') or 0)} incident(s) so far. Untreated, it costs him on the ice and can blow up publicly.",
            _issue_fix.get(_k, ()),
        )

    # Things a planned talk can actually change.
    if "plan_mental" in titles and float(state.get("confidence") or 50) <= 25:
        issue(
            "confidence", "watch", "development",
            "Low on confidence", "He's second-guessing himself, and it shows in his games.",
            ("plan_mental",),
        )
    if "plan_rest" in titles and float(state.get("energy") or 60) <= 38:
        issue(
            "worn_down", "watch", "performance", "He's running on empty",
            "Too much hockey, not enough rest. Tired players play worse and get hurt.", ("plan_rest",),
        )
    if "plan_settle_in" in titles:
        issue(
            "new_here", "watch", "personal", "Still finding his feet here",
            "He's new to the club and hasn't settled in yet.", ("plan_settle_in",),
        )

    issues.sort(key=lambda i: -_MEETING_SEVERITY_RANK.get(i["severity"], 0))
    return issues, openings


def _league_meetings(session: Any) -> List[Dict[str, Any]]:
    try:
        from app.sim_engine.franchise.cpu_meetings import recent_meetings  # noqa: WPS433

        return recent_meetings(session, 12)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return []


def build_player_meetings_payload(session: Any) -> Dict[str, Any]:
    """Full Player Meetings office payload for frontend."""
    _ensure_gm_meeting_state(session)
    migrate_session_storyline_state(session)
    try:
        _u_purge_stale_meetings(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    utid = str(getattr(session, "user_team_id", "") or "")
    # V3 narrative build already full-syncs entities; scope to user org only.
    _u_sync_player_entities(session, team_id=utid or None)
    day, iso, _ = _u_current_meta(session)
    roster_rows: List[Dict[str, Any]] = []
    needs_attention: List[Dict[str, Any]] = []
    good_news: List[Dict[str, Any]] = []
    pending_player = list(getattr(session, "universe_interaction_queue", None) or [])
    # Logic check on role requests: a player already getting (or beating) the minutes his
    # standing earns doesn't get to complain about ice time — withdraw stale asks.
    for r in pending_player:
        if str(r.get("status") or "") != "pending" or str(r.get("team_id") or "") != utid:
            continue
        if str(r.get("kind") or "") not in ("request_more_ice", "request_pp_time", "request_pk_time", "request_starting_role"):
            continue
        rpid = str(r.get("player_id") or r.get("actor_id") or "")
        ent = _gm_entity(session, rpid) if rpid else {}
        real_role = _u_sync_role_from_deployment(session, rpid, utid, ent) if ent else 50.0
        if real_role >= 60.0:
            r["status"] = "withdrawn"
            r["withdrawn_reason"] = "deployment_matches_role"
    # Requests open in the meeting room: set the scene (tension, stakes, options cut for him).
    for r in pending_player:
        if str(r.get("status") or "") != "pending" or str(r.get("team_id") or "") != utid or r.get("conversation"):
            continue
        rpid = str(r.get("player_id") or r.get("actor_id") or "")
        if not rpid:
            continue
        try:
            from app.sim_engine.franchise import meeting_conversation as _mconv  # noqa: WPS433

            ctx_r = _gm_build_context(session, rpid)
            if ctx_r.get("entity"):
                if not r.get("player_name"):
                    r["player_name"] = str(ctx_r["entity"].get("player_name") or "")
                _mconv.dress_opening(
                    session, ctx_r, r,
                    _gm_meeting_topic(str(r.get("kind") or ""), str(r.get("category") or "")),
                    _u_player_fact_bits(session, rpid),
                )
                for twin in list(getattr(session, "universe_interactions", None) or []):
                    if str(twin.get("id") or "") == str(r.get("id") or "") and twin is not r:
                        for k in ("dialogue", "choices", "conversation", "player_name"):
                            twin[k] = r.get(k)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    pending_player = [
        dict(r) for r in pending_player
        if str(r.get("status") or "") == "pending"
        and str(r.get("team_id") or "") == utid
        and int(r.get("expires_day", day + 1) or day + 1) >= int(day)
    ]
    active_promises = [p for p in (getattr(session, "universe_promises", None) or []) if str(p.get("status") or "") == "active"]
    broken_promises = [p for p in (getattr(session, "universe_promises", None) or []) if str(p.get("status") or "") == "broken"]
    for pid, player, bucket in _gm_user_org_players(session):
        entity = _gm_entity(session, pid)
        if entity:
            _u_sync_role_from_deployment(session, pid, utid, entity)
        rel = _gm_relationship_summary(entity, session, pid)
        contract = _gm_contract_info(player)
        ovr_trend = build_ovr_trend_explanation(session, pid)
        pst = _ensure_player_storyline_state(player)
        try:
            from app.sim_engine.franchise.player_agent_engine import ensure_player_agent, agent_public_view
            agent = agent_public_view(player, session)
        except Exception:
            agent = {}
        requested = any(str(r.get("player_id") or r.get("actor_id") or "") == pid for r in pending_player)
        has_active_promise = any(str(p.get("player_id") or "") == pid for p in active_promises)
        broken_promise_count = sum(1 for p in broken_promises if str(p.get("player_id") or "") == pid)
        trade_concern = int(pst.get("trade_rumor_heat") or 0) >= 15
        row = {
            "player_id": pid,
            "player_name": str(entity.get("player_name") or _u_name(player)),
            "position": str(entity.get("position") or _u_position(player)),
            "age": int(entity.get("age") or _player_age(player)),
            "overall": int(round(float(entity.get("overall") or _player_ovr99(player)))),
            "ovr_trend": ovr_trend.get("direction"),
            "readiness_delta": ovr_trend.get("readiness_delta"),
            "roster_bucket": bucket,
            "morale_tier": _u_tier_label(float((entity.get("state") or {}).get("morale", 55))),
            "relationship": rel,
            "contract": contract,
            "agent": agent,
            "requested_meeting": requested,
            "has_active_promise": has_active_promise,
            "broken_promise_count": broken_promise_count,
            "trade_concern": trade_concern,
            "concern_label": rel.get("detail"),
        }
        row["attention_reasons"] = _gm_attention_reasons(requested, rel, row)
        issues, openings = _gm_player_issues_and_openings(
            session,
            player_id=pid,
            entity=entity,
            rel=rel,
            contract=contract,
            ovr_trend=ovr_trend,
            trade_rumor_heat=int(pst.get("trade_rumor_heat") or 0),
            player_promises=[p for p in active_promises if str(p.get("player_id") or "") == pid],
        )
        top_sev = issues[0]["severity"] if issues else ""
        row["portrait_row"] = _gm_portrait_row(player, pid, row["player_name"], row["position"], row["age"])
        row["issues"] = issues
        row["openings"] = openings
        row["top_severity"] = top_sev
        row["severity_rank"] = _MEETING_SEVERITY_RANK.get(top_sev, 0)
        row["mood"] = (
            "negative" if top_sev in ("critical", "warning")
            else "positive" if openings
            else "neutral"
        )
        roster_rows.append(row)
        cleared = _gm_attention_cleared(entity, day)
        # A real problem (warning/critical) or a pending request puts him on the desk. A
        # meeting that just addressed him hides him until something new comes up — unless
        # it's critical.
        if requested or top_sev == "critical" or (top_sev == "warning" and not cleared):
            needs_attention.append(row)
        elif openings and not cleared:
            good_news.append(row)
    needs_attention.sort(key=lambda r: (-r["severity_rank"], -len(r["issues"]), -float(r.get("overall") or 0)))
    good_news.sort(key=lambda r: (-len(r["openings"]), -float(r.get("overall") or 0)))
    # Player-initiated requests: real name (the actor), tone, and whether he's upset.
    for req in pending_player:
        rpid = str(req.get("player_id") or req.get("actor_id") or "")
        nm = str(req.get("player_name") or "").strip()
        if (not nm or nm.lower() == "player") and rpid:
            ent = _gm_entity(session, rpid)
            nm = str((ent or {}).get("player_name") or nm or "Player")
        req["player_name"] = nm or "Player"
        req["tone"] = _gm_request_tone(str(req.get("kind") or ""))
        if rpid:
            req["portrait_row"] = _gm_portrait_row(_player_from_roster(session, rpid), rpid, req["player_name"])
    hist = list(getattr(session, "gm_meeting_history", None) or [])[-40:]
    _rewrite_canned_meeting_beats(session)
    active_gm = list((getattr(session, "gm_active_meetings", None) or {}).values())
    return {
        "calendar_day": day,
        "calendar_iso": iso,
        "summary": {
            "critical": sum(1 for r in roster_rows if r["top_severity"] == "critical"),
            "warning": sum(1 for r in roster_rows if r["top_severity"] == "warning"),
            "watch": sum(1 for r in roster_rows if r["top_severity"] == "watch"),
            "good_news": len(good_news),
            "requests": len(pending_player),
            "content": sum(1 for r in roster_rows if not r["issues"]),
        },
        "needs_attention": needs_attention,
        "good_news": good_news,
        "roster": sorted(roster_rows, key=lambda r: (-r["severity_rank"], -int(r.get("requested_meeting") or 0), -float(r.get("overall") or 0))),
        "player_requests": pending_player,
        "active_gm_meetings": active_gm,
        "promises": {
            "active": active_promises,
            "broken": broken_promises[-20:],
            "fulfilled": [p for p in (getattr(session, "universe_promises", None) or []) if str(p.get("status") or "") == "kept"][-20:],
        },
        "history": hist,
        "league_meetings": _league_meetings(session),
        "categories": [{"id": cid, "label": lbl} for cid, lbl in GM_MEETING_CATEGORIES],
    }


# ---------------------------------------------------------------------------
# Living room: how each player feels (and why), and teammates who talk to each other.
# Everything here reads real state (morale, confidence, record, pressure, family,
# availability); nothing is invented for flavour without a cause behind it.
# ---------------------------------------------------------------------------

LIFE_FEED_MAX = 24
CHATTER_PAIRS_PER_DAY = 2


def _u_player_team_id(session: Any, player_id: str) -> str:
    for tid, team in (getattr(session, "team_by_id", None) or {}).items():
        for p in getattr(team, "roster", None) or []:
            if str(getattr(p, "id", "") or "") == str(player_id):
                return str(tid)
    return ""


def _u_team_form(session: Any, team_id: str) -> Tuple[float, str]:
    """(win share minus .500, record text); 0.0 until five games are in."""
    try:
        w, l, o, rec = _team_record(session, str(team_id))
        gp = int(w) + int(l) + int(o)
        if gp < 5:
            return 0.0, str(rec)
        return (int(w) + 0.5 * int(o)) / gp - 0.5, str(rec)
    except Exception:
        return 0.0, ""


def _u_short_name(player: Any) -> str:
    name = str(getattr(player, "name", "") or "")
    return name.split()[-1] if name else "He"


def _u_bond_key(a: str, b: str) -> str:
    return "|".join(sorted((str(a), str(b))))


def _u_bond(session: Any, a: str, b: str) -> float:
    return float((getattr(session, "universe_bonds", None) or {}).get(_u_bond_key(a, b), 50.0))


def _u_shift_bond(session: Any, a: str, b: str, delta: float) -> float:
    book = dict(getattr(session, "universe_bonds", None) or {})
    key = _u_bond_key(a, b)
    book[key] = _u_clip(float(book.get(key, 50.0)) + float(delta))
    session.universe_bonds = book
    return float(book[key])


def _u_life_post(entity: Dict[str, Any], *, day: int, iso: str, text: str, tone: str, with_id: str = "", with_name: str = "") -> None:
    feed = list(entity.get("life_feed") or [])
    feed.append({"day": int(day), "iso": str(iso), "text": str(text), "tone": str(tone), "with_id": str(with_id), "with_name": str(with_name)})
    entity["life_feed"] = feed[-LIFE_FEED_MAX:]


_PRESSURE_REASON = {
    "Role": "Unhappy with his role",
    "Winning": "Wants to win now",
    "Management trust": "Doubts the front office",
    "Home life": "Strain at home",
    "City fit": "Not settled in the city",
    "Belonging": "Doesn't feel part of the room",
}


def player_emotion(session: Any, player_id: str, entity: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Current feeling with the reasons behind it."""
    entity = entity or (getattr(session, "universe_players", None) or {}).get(str(player_id)) or {}
    state = entity.get("state") or {}
    life = entity.get("life") or {}
    player = _player_from_roster(session, str(player_id))
    morale = float(state.get("morale", 60) or 60)
    confidence = float(state.get("confidence", 55) or 55)
    why: List[str] = []
    team_id = _u_player_team_id(session, str(player_id))
    form, rec = _u_team_form(session, team_id) if team_id else (0.0, "")
    if rec and form >= 0.1:
        why.append(f"The team is winning ({rec})")
    elif rec and form <= -0.1:
        why.append(f"The losing is wearing on him ({rec})")
    try:
        pressure = _u_compute_human_pressure(entity)
    except Exception:
        pressure = {"drivers": [], "tier": 0}
    for d in (pressure.get("drivers") or [])[:2]:
        label = str(d.get("label") or "")
        why.append(_PRESSURE_REASON.get(label, label))
    suspended = int(getattr(player, "_world_conduct_games_remaining", 0) or 0) if player is not None else 0
    injured = int(getattr(player, "_world_injury_games_remaining", 0) or 0) if player is not None else 0
    recent = [m for m in (entity.get("memories") or [])[-4:] if abs(float(m.get("emotional_delta") or 0)) >= 2]
    if recent:
        summary = str(recent[-1].get("summary") or "")
        summary = summary.split(" Effect:")[0].split(" (")[0].strip().rstrip(".")
        if summary:
            lift = float(recent[-1].get("emotional_delta") or 0) > 0
            why.append(("Lately: " if lift else "Weighing on him: ") + summary)
    partner = life.get("partner") if isinstance(life.get("partner"), dict) else None
    if partner and float(partner.get("relationship_strength") or 60) >= 75:
        why.append("Things are good at home")
    if suspended > 0:
        feeling, tone = "Restless", "warn"
        why.insert(0, f"Serving a suspension ({suspended} game{'s' if suspended != 1 else ''} left)")
    elif injured > 0:
        feeling, tone = "Restless", "warn"
        why.insert(0, f"Out injured ({injured} game{'s' if injured != 1 else ''})")
    elif morale >= 90 and confidence >= 60:
        feeling, tone = "Fired up", "good"
    elif morale >= 80:
        feeling, tone = "Happy", "good"
    elif morale >= 68:
        feeling, tone = "Content", "neutral"
    elif morale >= 52:
        feeling, tone = "Restless", "warn"
    elif pressure.get("drivers"):
        feeling, tone = "Frustrated", "bad"
    else:
        feeling, tone = "Down", "bad"
    if confidence <= 35:
        why.append("His confidence is shaken")
    seen: set = set()
    reasons = []
    for r in why:
        if r and r not in seen:
            seen.add(r)
            reasons.append(r)
    return {"feeling": feeling, "tone": tone, "morale": round(morale), "confidence": round(confidence), "why": reasons[:4]}


def _u_chatter_topic(a: Any, b: Any, ea: Dict[str, Any], eb: Dict[str, Any], form: float, rng: random.Random) -> Tuple[str, str, float, float, float]:
    """(text, tone, bond delta, morale delta a, morale delta b) for one conversation.

    Every topic that fits the pair's real situation is a candidate; one is picked, so a
    winning room still has family talk, mentoring and road dinners, not one line on repeat.
    """
    na, nb = _u_short_name(a), _u_short_name(b)
    sa, sb = ea.get("state") or {}, eb.get("state") or {}
    pa, pb = ea.get("personality") or {}, eb.get("personality") or {}
    ma, mb = float(sa.get("morale", 60) or 60), float(sb.get("morale", 60) or 60)
    age_a, age_b = int(getattr(a, "age", 25) or 25), int(getattr(b, "age", 25) or 25)
    life_a, life_b = ea.get("life") or {}, eb.get("life") or {}
    options: List[Tuple[float, Tuple[str, str, float, float, float]]] = []
    # A teammate who is down gets picked up by one who cares. Most important, so heavy.
    if mb <= 45 and float(pa.get("empathy", 50)) >= 55 and ma >= 55:
        options.append((5.0, (f'{na} pulled {nb} aside after practice. "Shake it off, we need you," he said. {nb} left lighter.', "good", 4.0, 0.5, 3.0)))
    if ma <= 45 and float(pb.get("empathy", 50)) >= 55 and mb >= 55:
        options.append((5.0, (f"{nb} took {na} for coffee to talk it through. {na} opened up about what is eating at him.", "good", 4.0, 3.0, 0.5)))
    if (age_a >= 30 and age_b <= 22) or (age_b >= 30 and age_a <= 22):
        vet, kid = (na, nb) if age_a >= 30 else (nb, na)
        options.append((2.0, (f"{vet} has been staying late with {kid}, walking him through video. {kid} called him the best teammate he has had.", "good", 3.5, 1.0, 1.5)))
    if form >= 0.1:
        options.append((1.5, (f'{na} and {nb} were laughing on the bus after another win. "This room feels different," {nb} said.', "good", 2.5, 1.0, 1.0)))
        options.append((1.0, (f"{na} and {nb} argued over who gets the player-of-the-game belt next. Nobody is complaining about the standings.", "good", 2.0, 0.8, 0.8)))
    if form <= -0.1:
        if float(pa.get("volatility", 40)) >= 65 and float(pb.get("volatility", 40)) >= 65:
            options.append((3.0, (f"{na} and {nb} snapped at each other in the room after another loss. Teammates had to step in.", "bad", -6.0, -1.5, -1.5)))
        options.append((2.0, (f'{na} and {nb} stayed behind after the loss. "We are better than this," {na} said. {nb} agreed.', "neutral", 2.0, -0.5, -0.5)))
    if int(life_a.get("dependents") or 0) and int(life_b.get("dependents") or 0):
        options.append((1.5, (f"{na} and {nb} swapped stories about their kids before warmups. Their families are planning a weekend together.", "good", 3.0, 0.8, 0.8)))
    elif int(life_a.get("dependents") or 0) or int(life_b.get("dependents") or 0):
        dad, other = (na, nb) if int(life_a.get("dependents") or 0) else (nb, na)
        options.append((1.0, (f"{dad} showed {other} videos of his kids on the flight. {other} has been told he is babysitting on the next off day.", "good", 2.0, 0.6, 0.4)))
    nat_a = str(getattr(a, "nationality", "") or "")
    if nat_a and nat_a == str(getattr(b, "nationality", "") or ""):
        options.append((1.2, (f"{na} and {nb} went out for dinner on the road, talking about home.", "good", 2.5, 0.6, 0.6)))
    if float(pa.get("sociability", 50)) >= 65 or float(pb.get("sociability", 50)) >= 65:
        host = na if float(pa.get("sociability", 50)) >= float(pb.get("sociability", 50)) else nb
        options.append((1.0, (f"{host} talked {na if host == nb else nb} into a round of golf on the off day. Long walk, a lot of laughing.", "good", 2.5, 0.5, 0.5)))
    options.append((1.0, (f"{na} and {nb} played cards on the flight. Small stuff, but the room is closer for it.", "neutral", 1.2, 0.3, 0.3)))
    weights = [w for w, _ in options]
    return rng.choices([o for _, o in options], weights=weights, k=1)[0]


def _u_teammate_chatter(session: Any, rng: random.Random, elapsed_days: int = 1) -> int:
    """Each day a couple of pairs on your club talk. Bonds and moods move a little."""
    team_id = str(getattr(session, "user_team_id", "") or "")
    if not team_id:
        return 0
    entities = getattr(session, "universe_players", None) or {}
    players = [p for p in _u_team_players(session, team_id) if str(getattr(p, "id", "") or "") in entities]
    if len(players) < 4:
        return 0
    day, iso, _ = _u_current_meta(session)
    form, _rec = _u_team_form(session, team_id)
    made = 0
    used: set = set()
    for _ in range(min(8, CHATTER_PAIRS_PER_DAY * max(1, int(elapsed_days)))):
        pool = [p for p in players if str(getattr(p, "id", "")) not in used]
        if len(pool) < 2:
            used.clear()
            pool = list(players)
        a = rng.choice(pool)
        aid = str(getattr(a, "id", ""))
        # Lean toward players who already get along, so friendships form.
        others = [p for p in pool if p is not a]
        weights = [0.5 + _u_bond(session, aid, str(getattr(p, "id", ""))) / 50.0 for p in others]
        b = rng.choices(others, weights=weights, k=1)[0]
        bid = str(getattr(b, "id", ""))
        ea, eb = entities.get(aid) or {}, entities.get(bid) or {}
        text, tone, bond_d, ma_d, mb_d = _u_chatter_topic(a, b, ea, eb, form, rng)
        _u_shift_bond(session, aid, bid, bond_d)
        for ent, delta, other, other_name in (
            (ea, ma_d, bid, str(getattr(b, "name", ""))),
            (eb, mb_d, aid, str(getattr(a, "name", ""))),
        ):
            st = ent.setdefault("state", {})
            cur = float(st.get("morale", 60) or 60)
            if delta > 0:
                # A good chat matters less to a player who is already flying.
                delta *= max(0.0, min(1.0, (85.0 - cur) / 25.0))
            st["morale"] = _u_clip(cur + delta)
            _u_life_post(ent, day=day, iso=iso, text=text, tone=tone, with_id=other, with_name=other_name)
        _u_push_morale_to_player(session, aid, float((ea.get("state") or {}).get("morale", 60)))
        _u_push_morale_to_player(session, bid, float((eb.get("state") or {}).get("morale", 60)))
        used.update((aid, bid))
        made += 1
    return made


def player_closest_teammates(session: Any, player_id: str, n: int = 3) -> List[Dict[str, Any]]:
    book = getattr(session, "universe_bonds", None) or {}
    rows = []
    for key, val in book.items():
        a, _, b = str(key).partition("|")
        if str(player_id) not in (a, b):
            continue
        other = b if a == str(player_id) else a
        pl = _player_from_roster(session, other)
        if pl is None:
            continue
        rows.append({"player_id": other, "name": str(getattr(pl, "name", "") or ""), "bond": round(float(val))})
    rows.sort(key=lambda r: -r["bond"])
    close = [r for r in rows if r["bond"] >= 55][:n]
    friction = [r for r in reversed(rows) if r["bond"] <= 40][:1]
    return close + friction


def get_player_meeting_detail(session: Any, player_id: str) -> Dict[str, Any]:
    ctx = _gm_build_context(session, player_id)
    profile = player_universe_profile(session, player_id)
    day, _, _ = _u_current_meta(session)
    cache = dict(getattr(session, "_gm_interactions_cache", None) or {})
    cache_key = f"{player_id}:situ1:{day}"
    if cache_key in cache:
        available = list(cache[cache_key])
    else:
        available = get_available_gm_interactions(session, player_id)
    return {
        "player_id": player_id,
        "profile": profile,
        "relationship": ctx.get("relationship"),
        "ovr_explanation": ctx.get("ovr_trend"),
        "available_interactions": available,
        "memories": list((ctx.get("entity") or {}).get("memories") or [])[-12:],
        "promises": [p for p in (getattr(session, "universe_promises", None) or []) if str(p.get("player_id") or "") == str(player_id)],
        "history": [h for h in (getattr(session, "gm_meeting_history", None) or []) if str(h.get("player_id") or "") == str(player_id)][-15:],
        "emotion": player_emotion(session, str(player_id), ctx.get("entity")),
        "life_feed": list(reversed(list(((ctx.get("entity") or {}).get("life_feed") or [])[-10:]))),
        "closest_teammates": player_closest_teammates(session, str(player_id)),
        "directives": _gm_directives_view(ctx.get("player"), day, session) + _gm_goals_view(session, str(player_id)),
        "programs": _gm_programs_view(session, ctx),
    }


def _gm_goals_view(session: Any, player_id: str) -> List[Dict[str, Any]]:
    try:
        from app.sim_engine.franchise.development_goals import goals_view  # noqa: WPS433

        return goals_view(session, player_id)
    except Exception:
        return []


def _gm_programs_view(session: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from app.sim_engine.franchise.player_directives import programs_view  # noqa: WPS433

        return programs_view(session, ctx.get("player"), ctx.get("entity"))
    except Exception:
        return {}


def _gm_directives_view(player: Any, day: int, session: Any = None) -> List[Dict[str, Any]]:
    try:
        from app.sim_engine.franchise.player_directives import directives_view  # noqa: WPS433

        rows = directives_view(player, day, session) if player is not None else []
    except Exception:
        rows = []
    try:
        from app.sim_engine.franchise.role_acceptance import role_pact_view  # noqa: WPS433

        rows = list(rows) + role_pact_view(player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return rows


# ===========================================================================
# Season press conferences
# ---------------------------------------------------------------------------
# One full press conference roughly every two months instead of a small
# availability every few days. Ten questions are drawn at random from what is
# actually going on (record, streaks, standings, the hottest stories, trade
# rumours, injuries, top scorer, starting goalie, kids, the deadline...).
# Answers are locked in with no effect until all ten are answered and the GM
# wraps it up; then every impact lands at once. Never pauses the sim.
# ===========================================================================

PRESS_SEASON_INTERVAL_DAYS = 60
PRESS_SEASON_QUESTIONS = 10
PRESS_SEASON_WINDOW_DAYS = 14
PRESS_SEASON_MAX = 4


def _sp_base_qid(qid: str) -> str:
    return str(qid or "").split("__", 1)[0]


_SP_TONE_SPECS: Dict[str, Dict[str, Any]] = {
    "diplomatic": {"storyline_effects": {"fan_confidence": 2, "media_pressure": -1}, "team": {"unity": 1}, "reporter": {"trust": 1}, "heat_delta": -3},
    "neutral": {"storyline_effects": {"media_pressure": -1}, "heat_delta": -2},
    "firm": {"storyline_effects": {"fan_confidence": 1, "media_pressure": 1}, "team": {"confidence": 2}, "heat_delta": -1},
    "honest": {"storyline_effects": {"fan_confidence": -1, "media_pressure": -2}, "reporter": {"trust": 3}, "heat_delta": -4},
    "cold": {"storyline_effects": {"fan_confidence": -2, "media_pressure": 3}, "reporter": {"friction": 3, "trust": -1}, "heat_delta": 4},
}


def _sp_spec(tone: str, **extra: Dict[str, Any]) -> Dict[str, Any]:
    base = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (_SP_TONE_SPECS.get(tone) or _SP_TONE_SPECS["neutral"]).items()}
    return _merge_press_tradeoff(base, extra)


# id -> (reporter id, [(rid, label, description, tone, extra-spec)])
_SP_BANK: Dict[str, Tuple[str, List[Tuple[str, str, str, str, Dict[str, Any]]]]] = {
    "q_sp_top_scorer": ("knox", [
        ("praise_star", "Put him on a pedestal", "Call him the best player on the ice most nights.", "diplomatic",
         {"entity": {"state.confidence": 3, "state.morale": 3, "state.gm_trust": 2}, "storyline_effects": {"fan_confidence": 1}}),
        ("team_first", "It's a team effort", "Spread the credit around the room.", "neutral", {"team": {"unity": 2}}),
        ("raise_bar", "He can give more", "Say there's another level in him.", "firm",
         {"entity": {"state.confidence": -1, "state.gm_trust": -1}, "team": {"confidence": 1}}),
    ]),
    "q_sp_goalie": ("howe", [
        ("back_goalie", "He's our guy", "Full public backing of the starter.", "diplomatic",
         {"entity": {"state.confidence": 4, "state.gm_trust": 3, "state.media_stress": -2}}),
        ("compete_net", "The net is earned", "Say the crease is open to competition.", "firm",
         {"entity": {"state.confidence": -2, "state.media_stress": 2}, "team": {"confidence": 1}}),
        ("honest_goalie", "He knows he can be better", "Straight talk on his numbers.", "honest",
         {"entity": {"state.media_stress": 1, "state.gm_trust": 1}}),
    ]),
    "q_sp_deadline": ("ellison", [
        ("buyer", "We're buyers", "Tell the market you're adding.", "firm",
         {"storyline_effects": {"fan_confidence": 3, "media_pressure": 2}, "team": {"confidence": 2}}),
        ("patient", "We'll stay disciplined", "No panic moves either way.", "neutral", {}),
        ("seller", "Everything's on the table", "Admit you'd listen on anyone.", "honest",
         {"storyline_effects": {"fan_confidence": -3}, "team": {"unity": -2}}),
    ]),
    "q_sp_youth": ("petrov", [
        ("push_kid", "Throw him into the fire", "More minutes, more responsibility.", "firm",
         {"entity": {"state.confidence": 3, "state.media_stress": 2}}),
        ("protect_kid", "Bring him along slowly", "Shield him from expectations.", "diplomatic",
         {"entity": {"state.media_stress": -3, "state.morale": 2}}),
        ("earn_it", "He has to earn it", "Ice time is earned, not given.", "honest",
         {"entity": {"state.morale": -1}, "team": {"confidence": 1}}),
    ]),
    "q_sp_cap": ("reid", [
        ("flexible", "We have room to work", "Signal flexibility to make moves.", "firm", {"storyline_effects": {"fan_confidence": 2}}),
        ("tight", "It's tight, and that's fine", "Defend the current structure.", "neutral", {}),
        ("no_comment", "Not getting into numbers", "Shut down cap talk.", "cold", {}),
    ]),
    "q_sp_expectations": ("morin", [
        ("playoffs_or_bust", "Playoffs or bust", "Set the bar publicly.", "firm",
         {"storyline_effects": {"fan_confidence": 3, "media_pressure": 3}, "team": {"confidence": 2}}),
        ("measured_goal", "Keep improving every week", "Avoid putting a number on it.", "neutral", {}),
        ("honest_gap", "We're not there yet", "Be candid about the gap.", "honest",
         {"storyline_effects": {"fan_confidence": -2}, "team": {"confidence": -1}}),
    ]),
    "q_sp_leadership": ("morin", [
        ("praise_core", "Our leaders are driving this", "Credit the veteran core.", "diplomatic", {"team": {"unity": 3}}),
        ("everyone_leads", "Everyone has a voice", "No hierarchy talk.", "neutral", {"team": {"unity": 1}}),
        ("need_more", "We need more from the leaders", "Call out the core publicly.", "firm",
         {"team": {"unity": -2, "confidence": 1}}),
    ]),
    "q_sp_system": ("knox", [
        ("back_system", "The system works", "Full support for the coach's structure.", "diplomatic",
         {"storyline_effects": {"coach_security": 3}, "team": {"confidence": 1}}),
        ("tweaks", "Small tweaks coming", "Hint at adjustments without blame.", "neutral", {"storyline_effects": {"coach_security": 1}}),
        ("questions", "We're evaluating everything", "Leave the staff hanging a little.", "honest",
         {"storyline_effects": {"coach_security": -4, "media_pressure": 2}}),
    ]),
    "q_sp_schedule": ("okada", [
        ("rest", "We'll manage minutes", "Load management for the stretch.", "neutral", {"team": {"confidence": 1}}),
        ("no_excuses", "No excuses", "Schedule doesn't matter.", "firm", {"team": {"confidence": 2}, "storyline_effects": {"media_pressure": 1}}),
        ("joke", "Ask the league office", "Crack a joke about the schedule.", "diplomatic", {"reporter": {"trust": 2}}),
    ]),
    "q_sp_ownership": ("lee", [
        ("aligned", "Ownership and I are aligned", "Project stability up top.", "diplomatic", {"storyline_effects": {"fan_confidence": 2}}),
        ("mandate", "The mandate is to win", "Say there's pressure from above.", "firm",
         {"storyline_effects": {"media_pressure": 2, "fan_confidence": 1}}),
        ("no_comment", "Those talks stay private", "Decline to discuss ownership.", "cold", {}),
    ]),
    "q_sp_hot_take": ("hart", [
        ("laugh_off", "Laugh it off", "Don't dignify it.", "diplomatic", {"reporter": {"trust": 1}}),
        ("fire_back", "Fire back", "Go after the take on air.", "firm",
         {"storyline_effects": {"media_pressure": 3, "fan_confidence": 2}, "reporter": {"friction": 4}, "heat_delta": 3}),
        ("ignore", "Move on", "Next question.", "cold", {}),
    ]),
    "q_sp_fans": ("beaumont", [
        ("thank_fans", "Thank the fans", "Credit the building and the support.", "diplomatic",
         {"storyline_effects": {"fan_confidence": 3}, "fan_engagement": 1.5}),
        ("earn_support", "We have to earn it", "Say the team owes them more.", "honest",
         {"storyline_effects": {"fan_confidence": 1}, "team": {"confidence": 1}}),
        ("focus_ice", "Our focus is the ice", "Keep it about hockey.", "neutral", {}),
    ]),
}

for _qid, (_rep, _resps) in _SP_BANK.items():
    for _rid, _lbl, _desc, _tone, _extra in _resps:
        _PRESS_RESPONSE_SPECS.setdefault(f"{_qid}:{_rid}", _sp_spec(_tone, **(_extra or {})))


def _sp_user_team(session: Any) -> Any:
    utid = str(getattr(session, "user_team_id", "") or "")
    tb = getattr(session, "team_by_id", None) or {}
    t = tb.get(utid)
    if t is not None:
        return t
    league = getattr(getattr(session, "sim", None), "league", None)
    for team in list(getattr(league, "teams", None) or []):
        if str(getattr(team, "team_id", "") or getattr(team, "id", "")) == utid:
            return team
    return None


def _sp_pinfo(p: Any) -> Tuple[str, str, int, str]:
    ident = getattr(p, "identity", None)
    name = str(getattr(ident, "name", None) or getattr(p, "name", "") or "")
    pos = getattr(ident, "position", None) if ident is not None else getattr(p, "position", "")
    pos = str(getattr(pos, "value", pos) or "").upper()
    age = int(getattr(ident, "age", None) or getattr(p, "age", 0) or 0)
    return str(getattr(p, "id", "") or ""), name, age, pos


def _sp_roster_lines(session: Any) -> List[Dict[str, Any]]:
    team = _sp_user_team(session)
    stats = getattr(session, "player_season_stats", None) or {}
    out: List[Dict[str, Any]] = []
    for p in list(getattr(team, "roster", None) or []):
        pid, name, age, pos = _sp_pinfo(p)
        st = dict(stats.get(pid) or {})
        gp = int(st.get("gp") or 0)
        g, a = int(st.get("g") or 0), int(st.get("a") or 0)
        pts = int(st.get("pts") or (g + a))
        sa = float(st.get("sa") or st.get("shots_against") or 0)
        sv = float(st.get("saves") or st.get("sv") or 0)
        svp = (sv / sa) if sa > 0 else None
        if svp is None and st.get("sv_pct") is not None:
            try:
                raw = float(st.get("sv_pct"))
                svp = raw / 100.0 if raw > 1.5 else raw
            except Exception:
                svp = None
        out.append({"id": pid, "name": name, "age": age, "pos": pos, "gp": gp, "g": g, "a": a, "pts": pts, "sv_pct": svp})
    return out


def note_press_story(session: Any, sl: Dict[str, Any]) -> None:
    """Remember the user club's hot stories as material for the next press conference."""
    utid = str(getattr(session, "user_team_id", "") or "")
    if str(sl.get("team_id") or "") != utid:
        return
    if int(sl.get("heat") or 0) < 45 and str(sl.get("priority") or "") != "CRITICAL":
        return
    if _press_story_is_routine(sl) and int(sl.get("heat") or 0) < 70:
        return
    day = int(_u_current_meta(session)[0])
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    pool = [r for r in list(getattr(session, "press_topic_pool", None) or [])
            if int(r.get("season") or 0) == season and day - int(r.get("day") or 0) <= 75]
    sid = str(sl.get("storyline_id") or "")
    pool = [r for r in pool if str(r.get("storyline_id") or "") != sid]
    keep = ("storyline_id", "headline", "summary", "short_summary", "heat", "player_id", "player_name",
            "cause_type", "category", "tone", "priority", "type", "team_id", "position", "arc_id")
    row = {k: sl.get(k) for k in keep if sl.get(k) is not None}
    row["day"], row["season"] = day, season
    pool.append(row)
    pool.sort(key=lambda r: int(r.get("heat") or 0), reverse=True)
    session.press_topic_pool = pool[:24]


def _sp_q(qid: str, rep_id: str, question: str, responses: List[Tuple[str, str, str, str]], **meta: Any) -> Dict[str, Any]:
    rep = _REPORTER_BY_ID.get(rep_id) or MEDIA_REPORTERS[1]
    base = _sp_base_qid(qid)
    q = {
        "id": qid,
        "reporter_id": rep["id"],
        "reporter_name": rep["name"],
        "outlet": rep.get("outlet") or "",
        "reporter_info": {"role": str(rep.get("role") or "").replace("_", " "), "credibility": rep.get("credibility_base")},
        "question": question,
        "requires_triggers": [],
        "context_tags": [],
        "responses": [_press_resp(base, rid, label, desc, tone) for rid, label, desc, tone in responses],
    }
    q.update({k: v for k, v in meta.items() if v is not None})
    return q


def _sp_bank_q(qid: str, question: str, **meta: Any) -> Dict[str, Any]:
    rep, resps = _SP_BANK[_sp_base_qid(qid)]
    return _sp_q(qid, rep, question, [(r[0], r[1], r[2], r[3]) for r in resps], **meta)


def _sp_build_questions(session: Any, rng: Any, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    utid = str(getattr(session, "user_team_id", "") or "")
    triggers = dict(ctx.get("triggers") or {})
    rec = str(ctx.get("record") or "0-0-0")
    rank = int(ctx.get("league_rank") or 16)
    gp = int(ctx.get("games_played") or 0)
    chosen: List[Dict[str, Any]] = []
    used: set = set()

    def add(q: Dict[str, Any], key: Optional[str] = None) -> bool:
        k = key or _sp_base_qid(q["id"])
        if k in used or len(chosen) >= PRESS_SEASON_QUESTIONS:
            return False
        used.add(k)
        chosen.append(q)
        return True

    # 1) The hottest stories about your club (player stories get the player's name).
    pool = list(getattr(session, "press_topic_pool", None) or [])
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    pool = [r for r in pool if int(r.get("season") or 0) == season]
    top = pool[:8]
    rng.shuffle(top)
    top.sort(key=lambda r: int(r.get("heat") or 0) + rng.random() * 25, reverse=True)
    story_n = 0
    seen_players: set = set()
    for n, sl in enumerate(top):
        if story_n >= 4:
            break
        plid = str(sl.get("player_id") or "")
        if plid and plid in seen_players:
            continue
        try:
            sctx = _build_press_moment_context(session, sl)
            cands = _build_press_questions(sl, session, sctx, _raw=True)
        except Exception:
            _swallowed_log.debug("presser story question failed", exc_info=True)
            continue
        picks = [q for _p, q in cands if str(q.get("id")) in ("q_story_good", "q_story_concern")]
        extra = [q for _p, q in cands if str(q.get("id")) in ("q_trade", "q_injury", "q_contract") and q.get("context_tags")]
        if extra and rng.random() < 0.6:
            picks = [rng.choice(extra)] + picks
        if not picks:
            continue
        q = dict(picks[0])
        q["id"] = f"{_sp_base_qid(q['id'])}__s{n}"
        q["player_id"] = sl.get("player_id")
        q["player_name"] = sl.get("player_name")
        q["storyline_id"] = sl.get("storyline_id")
        q["topic_label"] = str(sl.get("headline") or "")[:90]
        if add(q, key=f"story:{sl.get('storyline_id')}"):
            story_n += 1
            if plid:
                seen_players.add(plid)

    # 2) Team-state questions that fit right now (record, race, rebuild, coach, room).
    try:
        team_sl = {"team_id": utid, "heat": 40, "headline": "", "category": "team", "storyline_id": f"presser_team_{season}"}
        team_cands = _build_press_questions(team_sl, session, ctx, _raw=True)
    except Exception:
        team_cands = []
    team_qs = [q for _p, q in team_cands
               if str(q.get("id")) not in ("q_story_good", "q_story_concern", "q_fan_message", "q_trade", "q_contract", "q_injury")
               and q.get("context_tags")]
    rng.shuffle(team_qs)
    for q in team_qs[:3]:
        add(dict(q))

    # 3) Context bank: real names and numbers from your season.
    lines = _sp_roster_lines(session)
    bank: List[Dict[str, Any]] = []
    skaters = [l for l in lines if l["pos"] != "G" and l["gp"] >= 3]
    if skaters:
        ts = max(skaters, key=lambda l: (l["pts"], l["g"]))
        if ts["pts"] > 0:
            bank.append(_sp_bank_q("q_sp_top_scorer",
                                   f"{ts['name']} leads the team with {ts['pts']} points ({ts['g']}G, {ts['a']}A). Is he getting enough credit around the league?",
                                   player_id=ts["id"], player_name=ts["name"]))
    goalies = [l for l in lines if l["pos"] == "G" and l["gp"] >= 3]
    if goalies:
        g = max(goalies, key=lambda l: l["gp"])
        if g["sv_pct"]:
            svs = f"{g['sv_pct']:.3f}".lstrip("0")
            mood = "Is he your guy down the stretch?" if g["sv_pct"] >= 0.905 else "Is the crease a concern?"
            bank.append(_sp_bank_q("q_sp_goalie", f"{g['name']} is sitting at a {svs} save percentage in {g['gp']} starts. {mood}",
                                   player_id=g["id"], player_name=g["name"]))
    kids = [l for l in lines if 0 < l["age"] <= 22 and l["gp"] >= 3]
    if kids:
        k = max(kids, key=lambda l: (l["gp"], l["pts"]))
        bank.append(_sp_bank_q("q_sp_youth",
                               f"{k['name']} is {k['age']} and has {k['pts']} point{'' if k['pts'] == 1 else 's'} in {k['gp']} games. How hard do you push him from here?",
                               player_id=k["id"], player_name=k["name"]))
    try:
        from app.sim_engine.trades.trade_deadline import days_to_deadline

        league = getattr(getattr(session, "sim", None), "league", None)
        day = int(_u_current_meta(session)[0])
        max_d = max(40, int(getattr(session, "nhl_regular_season_last_index", 0) or 0))
        dl = int(days_to_deadline(league, day, max_d))
        if 0 <= dl <= 45:
            stance = "Buyer or seller?" if 8 <= rank <= 20 else ("Adding for a run?" if rank < 8 else "Time to sell?")
            bank.append(_sp_bank_q("q_sp_deadline", f"The trade deadline is {dl} days out and you're {rec}. {stance}"))
    except Exception:
        _swallowed_log.debug("presser deadline lookup failed", exc_info=True)
    exp_q = (
        f"You're {rec}, #{rank} in the league. Is this a playoff team?" if gp >= 10
        else "Early days. What does success look like for this group this season?"
    )
    bank.append(_sp_bank_q("q_sp_expectations", exp_q))
    bank.append(_sp_bank_q("q_sp_leadership", "Who's driving the leadership in that room right now?"))
    bank.append(_sp_bank_q("q_sp_system",
                           "Is the coach's system the right fit for this roster?" if not triggers.get("hot_team")
                           else "The system looks dialled in. What's clicking?"))
    bank.append(_sp_bank_q("q_sp_cap", "How much flexibility do you actually have under the cap right now?"))
    bank.append(_sp_bank_q("q_sp_schedule", "There's a heavy stretch of games coming. How do you manage the workload?"))
    bank.append(_sp_bank_q("q_sp_ownership", "Has ownership given you a mandate for this season?"))
    bank.append(_sp_bank_q("q_sp_fans",
                           "The building has been loud lately. What do you say to the fans?" if not triggers.get("cold_record")
                           else "Fans are restless. What do you say to them?"))
    hot = (
        f"Hot Take TV says this team is a fraud at {rec}. Your response?" if triggers.get("hot_team") or triggers.get("win_streak")
        else f"Hot Take TV says someone should lose their job over {rec}. Your response?"
    )
    bank.append(_sp_bank_q("q_sp_hot_take", hot))
    # Player-specific bank questions first (they carry real numbers), then a random spread.
    named = [q for q in bank if q.get("player_id") or _sp_base_qid(q["id"]) == "q_sp_deadline"]
    rest = [q for q in bank if q not in named]
    rng.shuffle(named)
    rng.shuffle(rest)
    for q in named + rest:
        add(q)

    # 4) Always a closer for the fans if there's still room.
    if len(chosen) < PRESS_SEASON_QUESTIONS:
        try:
            fan = next((q for _p, q in team_cands if str(q.get("id")) == "q_fan_message"), None)
            if fan:
                add(dict(fan))
        except Exception:
            pass
    # Lead with the record / big picture, then mix the rest.
    head = [q for q in chosen if _sp_base_qid(q["id"]) in ("q_record_losing", "q_record_winning", "q_rebuild", "q_playoff")][:1]
    tail = [q for q in chosen if q not in head]
    rng.shuffle(tail)
    return head + tail


def _sp_title(session: Any, count: int, gp: int) -> str:
    try:
        from app.sim_engine.trades.trade_deadline import days_to_deadline

        league = getattr(getattr(session, "sim", None), "league", None)
        day = int(_u_current_meta(session)[0])
        max_d = max(40, int(getattr(session, "nhl_regular_season_last_index", 0) or 0))
        dl = int(days_to_deadline(league, day, max_d))
        if 0 <= dl <= 14:
            return "Trade deadline press conference"
    except Exception:
        pass
    if count == 0:
        return "Early-season press conference"
    if gp >= 60:
        return "Stretch-run press conference"
    return "Mid-season press conference"


def maybe_schedule_season_presser(session: Any) -> Optional[Dict[str, Any]]:
    phase = str(getattr(session, "phase", "") or "").lower()
    if not any(k in phase for k in ("regular", "in_season", "preseason")):
        return None
    queue = list(getattr(session, "press_conference_queue", None) or [])
    if any(p.get("deferred") and str(p.get("status") or "") in ("pending", "in_progress") for p in queue):
        return None
    day = int(_u_current_meta(session)[0])
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    st = dict(getattr(session, "press_season_state", None) or {})
    if int(st.get("season") or 0) != season:
        st = {"season": season, "count": 0, "last_day": None}
    utid = str(getattr(session, "user_team_id", "") or "")
    w, l, o, _rec = _team_record(session, utid)
    gp = w + l + o
    count = int(st.get("count") or 0)
    if count >= PRESS_SEASON_MAX:
        return None
    last = st.get("last_day")
    if count == 0:
        if gp < 4:
            return None
    elif last is not None and 0 <= day - int(last) < PRESS_SEASON_INTERVAL_DAYS:
        return None
    import random as _random

    rng = _random.Random(f"presser|{getattr(session, 'session_id', '')}|{season}|{count}|{day}")
    team_sl = {"team_id": utid, "heat": 40, "headline": "", "category": "team"}
    ctx = _build_press_moment_context(session, team_sl)
    questions = _sp_build_questions(session, rng, ctx)
    if len(questions) < 3:
        return None
    press_id = f"press_{uuid.uuid4().hex[:10]}"
    title = _sp_title(session, count, gp)
    rec = str(ctx.get("record") or "")
    entry = {
        "id": press_id,
        "storyline_id": press_id,
        "kind": "season_presser",
        "deferred": True,
        "headline": title,
        "summary": (
            f"The whole media pack is in. {len(questions)} questions on where the club stands at {rec}. "
            "Your answers lock in as you go; nothing lands until you wrap up the presser."
        ),
        "heat": 50,
        "player_id": None,
        "player_name": None,
        "status": "pending",
        "context": ctx,
        "context_triggers": list(ctx.get("trigger_labels") or []),
        "questions": questions,
        "picks": {},
        "pending_answers": [],
        "answered_questions": [],
        "requires_action": True,
        "created_day": day,
        "expires_day": day + PRESS_SEASON_WINDOW_DAYS,
        "season": season,
        "coverage": [],
    }
    queue.append(entry)
    session.press_conference_queue = queue[-12:]
    st.update({"count": count + 1, "last_day": day})
    session.press_season_state = st
    try:
        pops = list(getattr(session, "pending_ui_popups", None) or [])
        pops.append({
            "id": f"pop_{uuid.uuid4().hex[:12]}",
            "kind": "breaking_news",
            "source_label": "Press Room",
            "theme": "info",
            "headline": f"{title} scheduled",
            "summary": f"{len(questions)} questions are waiting in the Press Room. You have {PRESS_SEASON_WINDOW_DAYS} days to hold it.",
            "actions": [{"id": "storylines", "label": "Go to the Press Room", "primary": True}],
        })
        session.pending_ui_popups = pops
    except Exception:
        _swallowed_log.debug("presser popup failed", exc_info=True)
    return entry


def _sp_condense(rows: List[Any]) -> List[Any]:
    out: List[Any] = []
    index: Dict[Any, int] = {}
    for r in rows or []:
        if not isinstance(r, dict) or "delta" not in r:
            out.append(r)
            continue
        key = tuple(sorted((k, str(v)) for k, v in r.items() if k not in ("delta", "before", "after", "value")))
        if key in index:
            cur = out[index[key]]
            try:
                cur["delta"] = float(cur.get("delta") or 0) + float(r.get("delta") or 0)
            except Exception:
                pass
            if "after" in r:
                cur["after"] = r["after"]
        else:
            index[key] = len(out)
            out.append(dict(r))
    return [r for r in out if not (isinstance(r, dict) and "delta" in r and abs(float(r.get("delta") or 0)) < 0.01)]


def _settle_season_presser(session: Any, entry: Dict[str, Any], *, partial: bool = False) -> Dict[str, Any]:
    from app.sim_engine.franchise import press_fallout as _pf  # noqa: WPS433

    total: Dict[str, List[Any]] = {"profiles": [], "team": [], "media": [], "reporter": [], "relationships": []}
    coverage: List[Dict[str, Any]] = []
    qmap = {str(q.get("id")): q for q in (entry.get("questions") or [])}
    quotes: List[str] = []
    fallout_all: List[str] = []
    for ans in list(entry.get("pending_answers") or []):
        qid, rid = str(ans.get("question_id")), str(ans.get("response_id"))
        q = qmap.get(qid)
        if q is None:
            continue
        resp = next((r for r in (q.get("responses") or []) if str(r.get("id")) == rid), None)
        if resp is None:
            continue
        base = _sp_base_qid(qid)
        view = dict(entry)
        view.update({
            "id": f"{entry.get('id')}:{qid}",
            "player_id": q.get("player_id"),
            "player_name": q.get("player_name"),
            "storyline_id": q.get("storyline_id") or entry.get("id"),
        })
        spec = _press_response_spec(base, rid)
        try:
            rc = _apply_press_response_effects(session, view, q, resp, spec)
            for k, v in (rc or {}).items():
                if isinstance(v, list):
                    total.setdefault(k, []).extend(v)
        except Exception:
            _swallowed_log.debug("presser effect failed", exc_info=True)
        try:
            quote = _pf.gm_quote(session, view, base, rid)
        except Exception:
            quote = ""
        reaction = None
        fallout: List[str] = []
        try:
            reaction = _pf.react(session, view, base, rid, quote)
            fallout = list(_pf.room_fallout(session, view, base, rid, quote) or [])
        except Exception:
            _swallowed_log.debug("presser fallout failed", exc_info=True)
        topic = _PRESS_TOPIC_OF.get(base, "")
        if topic:
            mem = _press_memory(session)
            mem.append({"player_id": str(q.get("player_id") or ""), "topic": topic, "question_id": base,
                        "response_id": rid, "quote": quote, "day": int(_u_current_meta(session)[0])})
            del mem[:-60]
        tone = str(resp.get("tone") or "neutral")
        try:
            headline = _press_answer_headline(base, rid, view, tone)
        except Exception:
            headline = str(resp.get("label") or "")
        if quote:
            quotes.append(quote)
        fallout_all.extend(fallout)
        coverage.append({
            "question_id": qid,
            "question": str(q.get("question") or ""),
            "response_label": str(resp.get("label") or ""),
            "headline": headline,
            "quote": quote,
            "reaction": reaction,
            "fallout": fallout,
        })
    receipts = {k: _sp_condense(v) for k, v in total.items()}
    summary = _summarize_meeting_receipts(receipts, "")
    entry["coverage"] = coverage
    entry["settled"] = True
    entry["status"] = "answered" if not partial else "expired"
    entry["requires_action"] = False
    entry["settled_receipts"] = receipts
    n = len(coverage)
    headline = (
        f"GM wraps up {str(entry.get('headline') or 'press conference').lower()}" if not partial
        else f"GM cut the {str(entry.get('headline') or 'press conference').lower()} short"
    )
    try:
        from app.sim_engine.franchise.state import _record_storyline  # noqa: WPS433

        _record_storyline(session, {
            "headline": headline,
            "summary": (f"“{quotes[0]}” " if quotes else "") + f"{n} questions answered on the record.",
            "team_id": getattr(session, "user_team_id", ""),
            "category": "decision",
            "type": "press_conference",
            "cause_type": "GM_PRESS_RESPONSE",
            "priority": "HIGH",
            "heat": 50,
        })
    except Exception:
        _swallowed_log.debug("presser storyline failed", exc_info=True)
    return {
        "headline": headline,
        "press_id": str(entry.get("id") or ""),
        "tone": "neutral",
        "response_label": f"{n} answers",
        "receipts": receipts,
        "effect_summary": summary.get("effect_summary") or "",
        "message": summary.get("message") or "",
        "questions_remaining": 0,
        "conference_complete": True,
        "quote": quotes[0] if quotes else "",
        "reaction": None,
        "fallout": fallout_all[:6],
        "followup_added": False,
        "deferred": True,
        "coverage": coverage,
    }


def answer_season_presser(session: Any, entry: Dict[str, Any], question_id: str, response_id: str) -> Dict[str, Any]:
    qid, rid = str(question_id or ""), str(response_id or "")
    if str(entry.get("status") or "pending") not in ("pending", "in_progress"):
        raise ValueError("That press conference is over.")
    qs = list(entry.get("questions") or [])
    total = len(qs)
    if qid == "__finish__":
        answered = {str(a.get("question_id")) for a in (entry.get("pending_answers") or [])}
        if len(answered) < total:
            raise ValueError(f"Answer all {total} questions before you wrap up ({len(answered)}/{total}).")
        return _settle_season_presser(session, entry)
    q = next((x for x in qs if str(x.get("id")) == qid), None)
    if q is None:
        raise ValueError(f"Question not found: {qid}")
    resp = next((r for r in (q.get("responses") or []) if str(r.get("id")) == rid), None)
    if resp is None:
        raise ValueError(f"Response not found: {rid}")
    pend = [a for a in list(entry.get("pending_answers") or []) if str(a.get("question_id")) != qid]
    pend.append({"question_id": qid, "response_id": rid})
    entry["pending_answers"] = pend
    picks = dict(entry.get("picks") or {})
    picks[qid] = {"response_id": rid, "label": str(resp.get("label") or ""), "tone": str(resp.get("tone") or "")}
    entry["picks"] = picks
    # The answered list drives the UI; nothing is applied until the wrap-up.
    entry["answered_questions"] = [str(a.get("question_id")) for a in pend]
    entry["status"] = "in_progress"
    n = len(pend)
    return {
        "headline": f"Answer locked in · {n}/{total}",
        "press_id": str(entry.get("id") or ""),
        "tone": str(resp.get("tone") or ""),
        "response_label": str(resp.get("label") or ""),
        "receipts": {},
        "effect_summary": (
            "Nothing lands yet. The full impact hits when you wrap up."
            if n < total else "All questions answered. Wrap up the presser to see the impact."
        ),
        "message": "",
        "questions_remaining": max(0, total - n),
        "conference_complete": False,
        "quote": "",
        "reaction": None,
        "fallout": [],
        "followup_added": False,
        "deferred": True,
    }
