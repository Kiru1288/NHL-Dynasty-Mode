"""GM on-ice / development directives set in player meetings.

Shoot More, Shoot Less, Pass More, Pass Less, Play More Physical, Focus Defense and
Develop Playmaking are real levers, not flavour:

* In-game directives are stored on the player (``player.gm_directives``) and merged
  into the per-game franchise stat modifiers (``prime_franchise_game_stat_modifiers``).
  The engine reads them through ``_gm_franchise_alloc_mult``:
  ``shot_selection`` (who shoots inside a deployed five), ``shot_involvement`` (shot
  volume), ``assist_involvement`` (primary/secondary assist share), ``physical_play``
  (hit share) and ``defensive_effort`` / ``defensive_awareness`` (suppression, blocks).
* Development focus biases ``allocate_growth_to_attributes`` toward the matching
  attribute group (playmaking keys for Develop Playmaking).

Whether it sticks depends on the player: coachability, professionalism and trust in the
GM help; ego, volatility and being asked to play against type (a sniper told to shoot
less) hurt. He accepts (full effect), pushes back but tries (half effect), or refuses
(no effect, trust hit).
"""
from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

DIRECTIVE_SLOT = {
    "habit_shoot_more": "shot_mix",
    "habit_shoot_less": "shot_mix",
    "habit_pass_more": "shot_mix",
    "habit_pass_less": "shot_mix",
    "habit_play_physical": "physical",
    "habit_focus_defense": "defense",
    "habit_develop_playmaking": "dev_focus",
}

# Engine modifier deltas at full strength.
DIRECTIVE_MODS: Dict[str, Dict[str, float]] = {
    "habit_shoot_more": {"shot_selection": 0.24, "shot_involvement": 0.12, "assist_involvement": -0.06},
    "habit_shoot_less": {"shot_selection": -0.24, "shot_involvement": -0.12, "assist_involvement": 0.12},
    "habit_pass_more": {"assist_involvement": 0.26, "shot_selection": -0.10},
    "habit_pass_less": {"assist_involvement": -0.18, "shot_selection": 0.10},
    "habit_play_physical": {"physical_play": 0.32, "defensive_effort": 0.04},
    "habit_focus_defense": {"defensive_effort": 0.14, "defensive_awareness": 0.05, "shot_involvement": -0.06, "shot_selection": -0.08, "assist_involvement": -0.04},
    "habit_develop_playmaking": {"assist_involvement": 0.04},
}

# Growth-allocation bias: attribute key prefixes -> multiplier.
DEV_FOCUS_BIAS: Dict[str, Dict[str, float]] = {
    "habit_develop_playmaking": {"pm_": 1.85, "iqm_hockey_iq": 1.3, "iqm_game_sense": 1.3},
    "habit_focus_defense": {"def_": 1.3},
    "habit_play_physical": {"phy_": 1.25},
    "habit_shoot_more": {"off_": 1.15},
}

TITLES = {
    "habit_shoot_more": "Tell him to shoot more",
    "habit_shoot_less": "Tell him to shoot less",
    "habit_pass_more": "Ask him to pass more",
    "habit_pass_less": "Tell him to stop passing up shots",
    "habit_play_physical": "Ask him to play more physical",
    "habit_focus_defense": "Ask him to focus on defense",
    "habit_develop_playmaking": "Develop his playmaking",
}

SHORT = {
    "habit_shoot_more": "Shoot More",
    "habit_shoot_less": "Shoot Less",
    "habit_pass_more": "Pass More",
    "habit_pass_less": "Pass Less",
    "habit_play_physical": "Play Physical",
    "habit_focus_defense": "Focus Defense",
    "habit_develop_playmaking": "Develop Playmaking",
}

EFFECT_TEXT = {
    "habit_shoot_more": "He looks for his shot first: more shot attempts, fewer assists.",
    "habit_shoot_less": "He defers to linemates: fewer shots, more set-ups.",
    "habit_pass_more": "He hunts the extra pass: bigger share of assists, fewer shots.",
    "habit_pass_less": "He stops passing up looks: more shots, fewer assists.",
    "habit_play_physical": "He finishes his checks: more hits, a bit more defensive bite.",
    "habit_focus_defense": "He plays a tighter 200-foot game: better suppression and blocks, less offence.",
    "habit_develop_playmaking": "His development reps go into passing, vision and puck distribution.",
}

DIRECTIVE_IDS: Tuple[str, ...] = tuple(DIRECTIVE_SLOT.keys())
HABIT_DAYS = 90


def _rng(*parts: Any) -> random.Random:
    h = hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return random.Random(int(h[:12], 16))


def _f(v: Any, d: float = 50.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def _avg(player: Any, prefix: str) -> float:
    r = getattr(player, "ratings", None) or {}
    vals = []
    for k, v in r.items():
        if str(k).startswith(prefix):
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                continue
    return sum(vals) / len(vals) if vals else 60.0


def player_profile(player: Any) -> Dict[str, float]:
    return {
        "shoot": _avg(player, "off_"),
        "pass": _avg(player, "pm_"),
        "phys": _avg(player, "phy_"),
        "def": _avg(player, "def_"),
    }


def misfit(directive: str, player: Any) -> float:
    """0 = natural fit, 1 = against everything he is."""
    if player is None:
        return 0.3
    pr = player_profile(player)
    gap = pr["shoot"] - pr["pass"]  # + = shooter
    if directive == "habit_shoot_less":
        return max(0.0, min(1.0, (gap + 2) / 10.0))
    if directive == "habit_pass_less":
        return max(0.0, min(1.0, (-gap + 2) / 10.0))
    if directive == "habit_shoot_more":
        return max(0.0, min(0.8, (-gap - 2) / 12.0))
    if directive == "habit_pass_more":
        return max(0.0, min(0.8, (gap - 2) / 12.0))
    if directive == "habit_play_physical":
        return max(0.0, min(1.0, (68.0 - pr["phys"]) / 16.0))
    if directive == "habit_focus_defense":
        return max(0.0, min(0.9, (pr["shoot"] - pr["def"]) / 16.0))
    if directive == "habit_develop_playmaking":
        return max(0.0, min(0.6, gap / 16.0))
    return 0.3


def _is_goalie(ctx: Dict[str, Any]) -> bool:
    return bool(ctx.get("is_goalie"))


def directive_available(ctx: Dict[str, Any], directive: str) -> bool:
    if _is_goalie(ctx):
        return False
    player = ctx.get("player")
    current = active_directives(player)
    slot = DIRECTIVE_SLOT[directive]
    cur = current.get(slot) or {}
    if str(cur.get("id") or "") == directive and cur.get("accepted") in ("accepted", "partial"):
        return False  # already in place
    if directive == "habit_develop_playmaking":
        return float(ctx.get("age") or 26) <= 30
    return bool(ctx.get("on_nhl") or ctx.get("on_ahl"))


# ---------------------------------------------------------------------------
# Meeting templates
# ---------------------------------------------------------------------------

_PLAYER_LINES = {
    "habit_shoot_more": ("You want me shooting more?", "So I've been passing it off too much.", "More shots, huh."),
    "habit_shoot_less": ("You're telling me to shoot less?", "So I'm shooting too much.", "Less shooting. Okay..."),
    "habit_pass_more": ("You want me moving the puck more.", "So I'm holding it too long.", "Pass more, got it — or tell me why."),
    "habit_pass_less": ("You think I'm passing up shots.", "So I should be shooting those.", "I'm too unselfish, is what you're saying."),
    "habit_play_physical": ("You want me hitting more.", "More physical, huh.", "You want me finishing checks."),
    "habit_focus_defense": ("You want me thinking defence first.", "So my own zone needs work.", "Defence first. Okay."),
    "habit_develop_playmaking": ("You want me working on my playmaking.", "So vision and passing, that's the focus.", "Playmaking. I can get behind that — maybe."),
}


def build_templates(ctx: Dict[str, Any], gm_choice: Any) -> List[Dict[str, Any]]:
    """Register-ready template dicts for ``_gm_build_interaction``."""
    out: List[Dict[str, Any]] = []
    for did in DIRECTIVE_IDS:
        short = SHORT[did]
        choices = [
            gm_choice("explain", "Explain it with video and numbers", f"Show him why {short.lower()} helps. Best odds he buys in.",
                      {"profile_changes": {"actor": {"state.focus": 2, "state.gm_trust": 1}}, "relationship": {"communication": 2},
                       "gm_directive": did, "directive_style": "explain"}),
            gm_choice("insist", "Make it a team directive", "Non-negotiable. Full effect if he complies; proud players resent it.",
                      {"profile_changes": {"actor": {"state.focus": 2}}, "relationship": {"respect": 1},
                       "gm_directive": did, "directive_style": "insist"}),
            gm_choice("suggest", "Frame it as a suggestion", "Low pressure. Easier on the relationship, smaller effect.",
                      {"profile_changes": {"actor": {"state.gm_trust": 1}}, "relationship": {"trust": 1},
                       "gm_directive": did, "directive_style": "suggest"}),
        ]
        out.append({
            "id": did,
            "category": "development",
            "title": TITLES[did],
            "player_line": _PLAYER_LINES[did][0],
            "choices": choices,
            "available": directive_available(ctx, did),
            "directive_effect": EFFECT_TEXT[did],
        })
    return out


def directive_opening_pool(mc: Dict[str, Any], itype: str) -> Sequence[str]:
    """His opening when the GM brings a directive. Shaped by how badly it fits him."""
    fit = _f(mc.get("directive_misfit"), 0.3)
    base = list(_PLAYER_LINES.get(itype) or ("Okay. What's this about?",))
    if fit >= 0.6:
        extra = {
            "habit_shoot_less": ("Shooting is literally why I'm in this league.", "My shot's the best thing I've got."),
            "habit_pass_less": ("I make plays. That's my game.", "Setting guys up is what I do best."),
            "habit_play_physical": ("I'm not a banger. You know that, right?", "Running around hitting guys isn't my game."),
            "habit_focus_defense": ("I'm here to score.", "Defence first? That's not why you got me."),
            "habit_shoot_more": ("I'm a pass-first guy. Always have been.",),
            "habit_pass_more": ("I'm a shooter. The puck's supposed to come to me.",),
            "habit_develop_playmaking": ("I'm a finisher, though.",),
        }.get(itype) or ()
        return tuple(f"{a} {b}" for a in base[:2] for b in extra) or tuple(base)
    if fit <= 0.15:
        return tuple(f"{a} Honestly, I've been thinking the same thing." for a in base[:2]) + tuple(base)
    return tuple(base)


def directive_reaction_tail(mc: Dict[str, Any], itype: str, reaction: str, seed: str) -> str:
    warm = reaction in ("opens_up", "receptive")
    pools = {
        "habit_shoot_more": (("I'll put more pucks on net.", "Shoot first. Got it."), ("Fine, I'll fire it. If it's wide, that's on you.",)),
        "habit_shoot_less": (("I'll look for the extra pass.", "Alright, I'll pick my spots."), ("Telling a shooter not to shoot. Okay.",)),
        "habit_pass_more": (("I'll move it quicker.", "I'll find the open guy."), ("So the puck's a hot potato now.",)),
        "habit_pass_less": (("I'll take the look when it's there.", "If I've got it, I'm shooting it."), ("Fine. Don't complain when I miss.",)),
        "habit_play_physical": (("I'll finish my checks.", "Okay. They'll feel me out there."), ("I'll hit people. Don't be surprised when I take penalties.",)),
        "habit_focus_defense": (("I'll take care of my own end first.", "Okay, defence first."), ("So I'm a checker now.",)),
        "habit_develop_playmaking": (("I'll put the reps in on my passing.", "Vision work, every day. Got it."), ("I'll do the drills. Doesn't mean I like it.",)),
    }.get(itype)
    if not pools:
        return ""
    pool = pools[0] if warm else pools[1]
    return pool[_rng(seed, "dt").randrange(len(pool))]


# ---------------------------------------------------------------------------
# Applying the directive
# ---------------------------------------------------------------------------

def active_directives(player: Any) -> Dict[str, Dict[str, Any]]:
    raw = getattr(player, "gm_directives", None) if player is not None else None
    return dict(raw) if isinstance(raw, dict) else {}


def _current_day(session: Any) -> int:
    try:
        return int(getattr(session, "calendar_cursor", 0) or 0)
    except Exception:
        return 0


def acceptance(ctx: Dict[str, Any], directive: str, style: str, scene: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    p = dict(ctx.get("personality") or {})
    st = dict(ctx.get("state") or {})
    player = ctx.get("player")
    mf = misfit(directive, player)
    coach = _f(p.get("coachability"), 55)
    pro = _f(p.get("professionalism"), 55)
    ego = _f(p.get("ego"), 50)
    vol = _f(p.get("volatility"), 45)
    trust = _f(st.get("gm_trust"), 55)
    age = _f(ctx.get("age"), 26)
    score = 0.42 * coach + 0.26 * pro + 0.22 * trust - 0.22 * ego - 0.10 * vol - 34.0 * mf + 18.0
    if style == "explain":
        score += 8
    elif style == "insist":
        score += 4 - max(0.0, ego - 60) * 0.35
    elif style == "suggest":
        score += 2
    if age <= 23:
        score += 5  # young players do what they're told
    if age >= 32 and directive in ("habit_play_physical", "habit_develop_playmaking"):
        score -= 6
    reaction = str((scene or {}).get("reaction") or "")
    score += {"opens_up": 10, "receptive": 4, "guarded": -3, "bristles": -10, "boils_over": -22}.get(reaction, 0)
    score += _rng(ctx.get("player_id"), directive, _current_day(ctx.get("session")), "acc").uniform(-6, 6)
    if score >= 56:
        verdict = "accepted"
    elif score >= 40:
        verdict = "partial"
    else:
        verdict = "refused"
    # Match how he left the room (see role_acceptance.acceptance).
    if reaction == "opens_up" and verdict != "accepted":
        verdict = "accepted" if score >= 48 else "partial"
    elif reaction == "receptive" and verdict == "refused":
        verdict = "partial"
    elif reaction in ("bristles", "boils_over") and verdict == "accepted":
        verdict = "partial"
    strength = {"accepted": 1.0, "partial": 0.5, "refused": 0.0}[verdict]
    if style == "suggest":
        strength *= 0.7
    return {"verdict": verdict, "strength": round(strength, 2), "score": round(score, 1), "misfit": round(mf, 2)}


def apply_from_meeting(session: Any, ctx: Dict[str, Any], outcome: Dict[str, Any], scene: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    directive = str(outcome.get("gm_directive") or "")
    if directive not in DIRECTIVE_SLOT:
        return {}
    player = ctx.get("player")
    name = str((ctx.get("entity") or {}).get("player_name") or "He")
    last = name.split()[-1] if name else "He"
    if player is None:
        return {"ok": False, "message": "Directive not applied: player not found."}
    style = str(outcome.get("directive_style") or "explain")
    walked = bool((scene or {}).get("walked_out"))
    res = acceptance(ctx, directive, style, scene)
    if walked:
        res.update({"verdict": "refused", "strength": 0.0})
    day = _current_day(session)
    book = active_directives(player)
    slot = DIRECTIVE_SLOT[directive]
    if res["verdict"] != "refused":
        book[slot] = {
            "id": directive,
            "label": SHORT[directive],
            "strength": res["strength"],
            "accepted": res["verdict"],
            "style": style,
            "set_day": day,
            "until_day": day + (HABIT_DAYS if slot != "dev_focus" else 365),
            "baseline": _season_line(session, player),
        }
        try:
            setattr(player, "gm_directives", book)
            cache = getattr(player, "_gm_runtime_cache", None)
            if isinstance(cache, dict):
                cache.clear()
        except Exception:
            pass
    entity = ctx.get("entity") or {}
    state = entity.get("state") if isinstance(entity, dict) else None
    if isinstance(state, dict):
        if res["verdict"] == "refused":
            state["gm_trust"] = max(0.0, _f(state.get("gm_trust"), 55) - 3)
            state["morale"] = max(0.0, _f(state.get("morale"), 55) - 2)
        elif res["verdict"] == "accepted":
            state["focus"] = min(100.0, _f(state.get("focus"), 60) + 2)
    pct = int(round(res["strength"] * 100))
    if res["verdict"] == "accepted":
        msg = f"{last} buys in: “{SHORT[directive]}” is now part of his game ({pct}% effect). {EFFECT_TEXT[directive]}"
    elif res["verdict"] == "partial":
        msg = f"{last} pushes back but says he'll try. “{SHORT[directive]}” applied at {pct}% effect. {EFFECT_TEXT[directive]}"
    else:
        msg = f"{last} refuses to change his game. No directive applied; his trust in you dipped."
    return {
        "ok": True,
        "directive": directive,
        "label": SHORT[directive],
        "verdict": res["verdict"],
        "strength": res["strength"],
        "misfit": res["misfit"],
        "effect": EFFECT_TEXT[directive],
        "message": msg,
        "active": directives_view(player, day, session),
    }


_TRACK = ("gp", "g", "a", "sog", "hit", "blk")
# Which numbers prove each directive is (or isn't) working, and which way they should move.
_TRACK_FOR = {
    "habit_shoot_more": (("sog", "Shots/gm", 1),),
    "habit_shoot_less": (("sog", "Shots/gm", -1), ("a", "Assists/gm", 1)),
    "habit_pass_more": (("a", "Assists/gm", 1), ("sog", "Shots/gm", -1)),
    "habit_pass_less": (("sog", "Shots/gm", 1), ("a", "Assists/gm", -1)),
    "habit_play_physical": (("hit", "Hits/gm", 1),),
    "habit_focus_defense": (("blk", "Blocks/gm", 1), ("sog", "Shots/gm", -1)),
}


def _season_line(session: Any, player: Any) -> Dict[str, float]:
    pid = str(getattr(player, "id", "") or "")
    row = (getattr(session, "player_season_stats", None) or {}).get(pid) or {}
    out = {}
    for k in _TRACK:
        alt = {"gp": "games_played", "g": "goals", "a": "assists", "sog": "shots", "hit": "hits", "blk": "blocks"}[k]
        try:
            out[k] = float(row.get(k, row.get(alt, 0)) or 0)
        except (TypeError, ValueError):
            out[k] = 0.0
    return out


def _box_split(session: Any, pid: str, set_day: int) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Totals from this season's box scores, before and since the talk (works for directives
    set before baselines existed too)."""
    before = {k: 0.0 for k in _TRACK}
    since = {k: 0.0 for k in _TRACK}
    for box in list(getattr(session, "game_results", None) or []):
        if not isinstance(box, dict):
            continue
        try:
            d = int(box.get("day") if box.get("day") is not None else box.get("calendar_day"))
        except (TypeError, ValueError):
            continue
        for side in ("home_skaters", "away_skaters"):
            for r in box.get(side) or []:
                if not isinstance(r, dict) or str(r.get("player_id") or "") != pid:
                    continue
                bucket = since if d >= set_day else before
                bucket["gp"] += 1
                for k in ("g", "a", "sog", "hit", "blk"):
                    try:
                        bucket[k] += float(r.get(k) or 0)
                    except (TypeError, ValueError):
                        pass
    return before, since


def directive_results(session: Any, player: Any, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Per-game rates before the talk vs since, for the numbers the directive should move."""
    if session is None or str(row.get("id")) not in _TRACK_FOR:
        return None
    pid = str(getattr(player, "id", "") or "")
    try:
        set_day = int(row.get("set_day") or 0)
    except (TypeError, ValueError):
        set_day = 0
    b, n = _box_split(session, pid, set_day)
    if b["gp"] <= 0 and isinstance(row.get("baseline"), dict):
        base = row["baseline"]
        now = _season_line(session, player)
        b = {k: float(base.get(k) or 0) for k in _TRACK}
        n = {k: max(0.0, now[k] - b[k]) for k in _TRACK}
    gp_b, gp_n = b["gp"], n["gp"]
    lines = []
    for key, label, want in _TRACK_FOR[str(row.get("id"))]:
        before = (b[key] / gp_b) if gp_b > 0 else None
        since = (n[key] / gp_n) if gp_n > 0 else None
        verdict = "waiting"
        if before is not None and since is not None and gp_n >= 3:
            change = (since - before) / max(0.15, before)
            verdict = "working" if change * want >= 0.08 else "not yet" if change * want > -0.08 else "opposite"
        lines.append({"stat": key, "label": label, "before": None if before is None else round(before, 2),
                      "since": None if since is None else round(since, 2), "want": "up" if want > 0 else "down", "verdict": verdict})
    if gp_n < 3:
        note = f"{int(gp_n)} game{'s' if gp_n != 1 else ''} since the talk. Give it a few more."
    else:
        ok = sum(1 for l in lines if l["verdict"] == "working")
        note = ("It's showing up in his numbers." if ok == len(lines) else
                "Partly showing up." if ok else "Not showing up yet. Small samples swing; check back in a week.")
    return {"games_before": int(gp_b), "games_since": int(gp_n), "lines": lines, "note": note}


def directives_view(player: Any, day: Optional[int] = None, session: Any = None) -> List[Dict[str, Any]]:
    rows = []
    for slot, row in active_directives(player).items():
        if not isinstance(row, dict):
            continue
        if day is not None and int(row.get("until_day") or 0) < int(day):
            continue
        rows.append({
            "slot": slot,
            "id": row.get("id"),
            "label": row.get("label") or SHORT.get(str(row.get("id")), ""),
            "strength": row.get("strength"),
            "accepted": row.get("accepted"),
            "effect": EFFECT_TEXT.get(str(row.get("id")), ""),
            "until_day": row.get("until_day"),
            "days_left": (int(row.get("until_day") or 0) - int(day)) if day is not None else None,
            "results": directive_results(session, player, row),
        })
    return rows


def directive_modifiers(player: Any, day: Optional[int] = None) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for row in active_directives(player).values():
        if not isinstance(row, dict):
            continue
        if day is not None and int(row.get("until_day") or 0) < int(day):
            continue
        strength = _f(row.get("strength"), 0.0)
        for k, v in (DIRECTIVE_MODS.get(str(row.get("id"))) or {}).items():
            out[k] = out.get(k, 0.0) + float(v) * strength
    return out


def tick_temp_attributes(player: Any) -> None:
    """One game off each temporary meeting/promise attribute boost; undo it when it runs out."""
    rows = list(getattr(player, "_gm_temp_attrs", None) or [])
    if not rows:
        return
    keep = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row["games"] = int(row.get("games") or 0) - 1
        if row["games"] > 0:
            keep.append(row)
            continue
        ratings = getattr(player, "ratings", None)
        if isinstance(ratings, dict):
            for k, d in dict(row.get("keys") or {}).items():
                try:
                    ratings[k] = float(ratings.get(k, 0.0)) - float(d)
                except (TypeError, ValueError):
                    continue
            inv = getattr(player, "_invalidate_ovr_memo", None)
            if callable(inv):
                try:
                    inv()
                except Exception:
                    pass
    try:
        setattr(player, "_gm_temp_attrs", keep)
        cache = getattr(player, "_gm_runtime_cache", None)
        if isinstance(cache, dict):
            cache.clear()
    except Exception:
        pass


# An accepted role is played with conviction: an overqualified forward who embraces the
# fourth line brings energy, hits and defensive bite instead of sulking.
ROLE_PACT_MODS: Dict[str, Dict[str, float]] = {
    "rolepact_fourth_line": {"effort": 0.08, "physical_play": 0.22, "defensive_effort": 0.10},
    "rolepact_bottom_six": {"effort": 0.06, "physical_play": 0.15, "defensive_effort": 0.06},
    "rolepact_third_pair": {"effort": 0.04, "defensive_effort": 0.08},
    "rolepact_shutdown": {"defensive_effort": 0.14, "defensive_awareness": 0.05},
    "rolepact_pp_specialist": {"effort": 0.03},
}


def role_pact_game_mods(player: Any) -> Dict[str, float]:
    kind = str(getattr(player, "_role_accept_kind", "") or "")
    if not kind or getattr(player, "_role_accepted_until_day", None) is None:
        return {}
    s = 1.0 if str(getattr(player, "_role_accept_verdict", "") or "") == "accepted" else 0.5
    return {k: v * s for k, v in (ROLE_PACT_MODS.get(kind) or {}).items()}


def _plan_mods(player: Any) -> Dict[str, float]:
    if not getattr(player, "gm_programs", None):
        return {}
    from app.sim_engine.franchise.meeting_plans import game_mods  # noqa: WPS433

    return game_mods(player)


def merge_into_game_context(session: Any, context: Dict[str, Any]) -> Dict[str, Any]:
    """Add directive deltas onto the per-game player modifier rows (both sides)."""
    day = _current_day(session)
    team_by_id = getattr(session, "team_by_id", None) or {}
    for side, tid_key in (("home", "home_team_id"), ("away", "away_team_id")):
        team = team_by_id.get(str(context.get(tid_key) or ""))
        if team is None:
            continue
        block = context.setdefault(side, {})
        mods = dict(block.get("player_modifiers") or {})
        ents = getattr(session, "universe_players", None) or {}
        for p in list(getattr(team, "roster", None) or []):
            if getattr(p, "_gm_temp_attrs", None):
                tick_temp_attributes(p)
            pid = str(getattr(p, "id", "") or "")
            d: Dict[str, float] = {}
            if isinstance(getattr(p, "gm_directives", None), dict):
                d = dict(directive_modifiers(p, day))
            if getattr(p, "gm_programs", None):
                try:
                    tick_programs(session, p)
                except Exception:
                    pass
            for extra in (issue_game_mods(ents.get(pid)), role_pact_game_mods(p), _plan_mods(p)):
                for k, v in extra.items():
                    d[k] = d.get(k, 0.0) + v
            if not d:
                continue
            row = dict(mods.get(pid) or {})
            for k, v in d.items():
                row[k] = float(row.get(k, 0.0) or 0.0) + v
            mods[pid] = row
        block["player_modifiers"] = mods
    return context


def dev_focus_seed_bias(player: Any, seed: Dict[str, float], skill_keys: Sequence[str]) -> Dict[str, float]:
    """Tilt seasonal growth toward the GM's development focus."""
    book = active_directives(player)
    if not book:
        return seed
    out = dict(seed)
    for row in book.values():
        if not isinstance(row, dict):
            continue
        bias = DEV_FOCUS_BIAS.get(str(row.get("id")))
        if not bias:
            continue
        strength = _f(row.get("strength"), 0.0)
        if strength <= 0:
            continue
        base = max((abs(float(v)) for v in out.values()), default=1.0)
        for key in skill_keys:
            k = str(key)
            for pref, mult in bias.items():
                if k == pref or (pref.endswith("_") and k.startswith(pref)):
                    m = 1.0 + (float(mult) - 1.0) * strength
                    cur = abs(float(out.get(k, 0.0)))
                    if cur <= 0 and pref == "pm_" and str(row.get("id")) == "habit_develop_playmaking":
                        cur = base * 0.55  # make sure playmaking keys enter the focus set
                    if cur > 0:
                        out[k] = cur * m
                    break
    return out


# ===========================================================================
# GM programs: archetype conversions, skill camps, character programs (rehab,
# anger management, AA, counselling) and life check-ins. Programs run game by
# game (``tick_programs`` from ``merge_into_game_context``) or day by day
# (``daily_issue_pass`` from the coverage pass), and every one of them changes
# the real player: ratings, archetype, personality, availability.
# ===========================================================================

ARCH_TARGETS: Dict[str, Dict[str, Any]] = {
    "program_arch_sniper": {"arch": "SNIPER", "label": "Sniper", "pos": "F", "up": ("off_",), "down": ("pm_",)},
    "program_arch_playmaker": {"arch": "PLAYMAKER", "label": "Playmaker", "pos": "F", "up": ("pm_",), "down": ("off_",)},
    "program_arch_power": {"arch": "POWER_FORWARD", "label": "Power forward", "pos": "F", "up": ("phy_", "off_"), "down": ("skg_",)},
    "program_arch_two_way_f": {"arch": "TWO_WAY_F", "label": "Two-way forward", "pos": "F", "up": ("def_", "iqm_"), "down": ("off_",)},
    "program_arch_grinder": {"arch": "GRINDER", "label": "Grinder / energy forward", "pos": "F", "up": ("phy_", "def_"), "down": ("pm_",)},
    "program_arch_offensive_d": {"arch": "OFFENSIVE_D", "label": "Offensive defenceman", "pos": "D", "up": ("off_", "pm_"), "down": ("def_",)},
    "program_arch_defensive_d": {"arch": "DEFENSIVE_D", "label": "Shutdown defenceman", "pos": "D", "up": ("def_", "phy_"), "down": ("off_",)},
    "program_arch_two_way_d": {"arch": "TWO_WAY", "label": "Two-way defenceman", "pos": "D", "up": ("def_", "pm_"), "down": ()},
}

SKILL_CAMPS: Dict[str, Dict[str, Any]] = {
    "program_skill_shooting": {"label": "Shooting clinic", "keys": ("off_",), "goalie": False, "text": "Release, accuracy and finishing reps with a shooting coach."},
    "program_skill_skating": {"label": "Power-skating coach", "keys": ("skg_",), "goalie": False, "text": "Stride, edges and acceleration work every off-day."},
    "program_skill_passing": {"label": "Playmaking sessions", "keys": ("pm_",), "goalie": False, "text": "Vision, puck movement and passing under pressure."},
    "program_skill_defense": {"label": "Defensive-zone camp", "keys": ("def_",), "goalie": False, "text": "Gap control, stick work and reads in his own end."},
    "program_skill_strength": {"label": "Strength program", "keys": ("phy_",), "goalie": False, "text": "Weight-room plan to win more battles. Tiring in-season."},
    "program_skill_iq": {"label": "Video and hockey-IQ work", "keys": ("iqm_",), "goalie": False, "text": "Film study on positioning and decisions."},
    "program_skill_goalie": {"label": "Goalie coach intensive", "keys": ("g_",), "goalie": True, "text": "Tracking, rebound control and positioning with the goalie coach."},
}

CHAR_PROGRAMS: Dict[str, Dict[str, Any]] = {
    "program_rehab": {"label": "Inpatient rehab", "issue": ("substance", "alcohol"), "text": "A few weeks away from the team at a treatment centre. The best shot at real recovery."},
    "program_aa": {"label": "Alcohol recovery program (AA)", "issue": ("alcohol",), "text": "Meetings, a sponsor and accountability while he keeps playing."},
    "program_anger": {"label": "Anger management", "issue": ("anger",), "text": "Sessions with a specialist on triggers and on-ice discipline."},
    "program_counseling": {"label": "Counselling and mentorship", "issue": (), "text": "Regular sessions on maturity, habits and professionalism."},
}

ISSUE_LABEL = {"substance": "substance use", "alcohol": "drinking", "anger": "anger and discipline"}
PROGRAM_IDS: Tuple[str, ...] = tuple(ARCH_TARGETS) + tuple(SKILL_CAMPS) + tuple(CHAR_PROGRAMS) + ("program_life_checkin",)

PROGRAM_TITLES: Dict[str, str] = {
    **{k: f"Convert him into a {v['label'].lower()}" for k, v in ARCH_TARGETS.items()},
    **{k: f"Enrol him in a {v['label'].lower()}" for k, v in SKILL_CAMPS.items()},
    "program_rehab": "Get him into rehab",
    "program_aa": "Get him into an alcohol recovery program",
    "program_anger": "Send him to anger management",
    "program_counseling": "Set up counselling and mentorship",
    "program_life_checkin": "Check in on his life away from the rink",
}


def _programs(player: Any) -> Dict[str, Dict[str, Any]]:
    raw = getattr(player, "gm_programs", None) if player is not None else None
    return dict(raw) if isinstance(raw, dict) else {}


def _set_programs(player: Any, book: Dict[str, Any]) -> None:
    try:
        setattr(player, "gm_programs", book)
    except Exception:
        pass


def _pos_bucket(ctx: Dict[str, Any]) -> str:
    if ctx.get("is_goalie"):
        return "G"
    return "D" if str(ctx.get("position") or "").upper() in ("D", "LD", "RD") else "F"


def _arch_of(player: Any) -> str:
    return str(getattr(player, "archetype", "") or getattr(player, "_dev_archetype", "") or "").upper()


def entity_issues(entity: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    raw = (entity or {}).get("issues")
    return dict(raw) if isinstance(raw, dict) else {}


def _active_issue(entity: Dict[str, Any], kinds: Sequence[str], known_only: bool = True) -> Optional[str]:
    iss = entity_issues(entity)
    best = None
    for k in kinds:
        row = iss.get(k) or {}
        if float(row.get("severity") or 0) >= 12 and (row.get("known") or not known_only):
            if best is None or float(row.get("severity") or 0) > float((iss.get(best) or {}).get("severity") or 0):
                best = k
    return best


MAX_CAMPS_PER_SEASON = 2
CAMP_FATIGUE = 0.9


def _camps_this_season(ctx: Dict[str, Any]) -> int:
    row = (ctx.get("entity") or {}).get("skill_camps_season")
    season = int(getattr(ctx.get("session"), "season_calendar_year", 0) or 0)
    return int(row.get("count") or 0) if isinstance(row, dict) and int(row.get("season") or 0) == season else 0


def program_available(ctx: Dict[str, Any], pid: str) -> bool:
    player = ctx.get("player")
    entity = ctx.get("entity") or {}
    if player is None:
        return False
    book = _programs(player)
    if pid == "program_life_checkin":
        return True
    if pid in ARCH_TARGETS:
        spec = ARCH_TARGETS[pid]
        if "archetype" in book or float(ctx.get("age") or 30) > 31 or _pos_bucket(ctx) != spec["pos"]:
            return False
        return _arch_of(player) != spec["arch"] and bool(ctx.get("on_nhl") or ctx.get("on_ahl"))
    if pid in SKILL_CAMPS:
        spec = SKILL_CAMPS[pid]
        if "skill" in book or bool(spec["goalie"]) != bool(ctx.get("is_goalie")):
            return False
        if _camps_this_season(ctx) >= MAX_CAMPS_PER_SEASON:
            return False
        return bool(ctx.get("on_nhl") or ctx.get("on_ahl"))
    if pid in CHAR_PROGRAMS:
        if "character" in book:
            return False
        spec = CHAR_PROGRAMS[pid]
        if pid == "program_counseling":
            pers = ctx.get("personality") or {}
            return float(pers.get("character", 60) or 60) < 55 or float(pers.get("professionalism", 60) or 60) < 45
        issue = _active_issue(entity, spec["issue"])
        if not issue:
            return False
        if pid == "program_rehab" and issue == "alcohol":
            return float((entity_issues(entity).get("alcohol") or {}).get("severity") or 0) >= 55
        return True
    return False


_PROGRAM_PLAYER_LINES = {
    "arch": ("You want to change what kind of player I am?", "So you see me playing a different way.", "A new role for my game. Tell me more."),
    "skill": ("Extra work? I'm listening.", "You think that part of my game needs help.", "More reps. Okay."),
    "program_rehab": ("Rehab? You think it's that bad?", "I don't... okay. Who told you?", "I can handle it on my own."),
    "program_aa": ("Meetings? I'm not an alcoholic.", "So people have been talking.", "I know I've been going out too much."),
    "program_anger": ("Anger management. Seriously?", "I lose it sometimes. I know.", "Is this about the other day?"),
    "program_counseling": ("Counselling? I'm fine.", "You think I need to grow up.", "Okay. What's this about?"),
    "program_life_checkin": ("Off the ice? Sure.", "Things are... fine, mostly.", "You want to know how I'm doing? Nobody asks that."),
}


def _line_key(pid: str) -> str:
    return "arch" if pid in ARCH_TARGETS else "skill" if pid in SKILL_CAMPS else pid


def build_program_templates(ctx: Dict[str, Any], gm_choice: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for pid in PROGRAM_IDS:
        if pid in ARCH_TARGETS or pid in SKILL_CAMPS:
            choices = [
                gm_choice("plan", "Lay out the plan with the coaches", "Clear plan, real buy-in. Best odds.",
                          {"profile_changes": {"actor": {"state.focus": 2, "state.gm_trust": 1}}, "relationship": {"communication": 2},
                           "gm_program": pid, "program_style": "plan"}),
                gm_choice("sell", "Sell what it means for his career and contract", "Appeals to ambition and money.",
                          {"profile_changes": {"actor": {"state.morale": 1}}, "relationship": {"respect": 1},
                           "gm_program": pid, "program_style": "sell"}),
                gm_choice("order", "Make it mandatory", "He does it either way. Proud players resent it.",
                          {"profile_changes": {"actor": {"state.focus": 1}}, "relationship": {},
                           "gm_program": pid, "program_style": "order"}),
            ]
            cat = "development"
        elif pid == "program_life_checkin":
            choices = [
                gm_choice("listen", "Just ask how life is going", "Easy and warm. He shares what he wants to.",
                          {"profile_changes": {"actor": {"state.gm_trust": 2}}, "relationship": {"trust": 2},
                           "gm_program": pid, "program_style": "listen"}),
                gm_choice("family", "Ask about family and home", "Opens up the home front.",
                          {"profile_changes": {"actor": {"state.belonging": 2}}, "relationship": {"communication": 2},
                           "gm_program": pid, "program_style": "family"}),
                gm_choice("direct", "Ask straight out if something's wrong", "Best chance he tells you the hard stuff; can put him on guard.",
                          {"profile_changes": {"actor": {"state.focus": 1}}, "relationship": {"honesty": 2},
                           "gm_program": pid, "program_style": "direct"}),
            ]
            cat = "personal"
        else:
            choices = [
                gm_choice("support", "We're behind you, whatever it takes", "Compassion first. Best for trust; he may still hesitate.",
                          {"profile_changes": {"actor": {"state.gm_trust": 3}}, "relationship": {"trust": 3, "loyalty": 2},
                           "gm_program": pid, "program_style": "support"}),
                gm_choice("family", "Bring in his family and agent", "A quiet intervention with the people he trusts.",
                          {"profile_changes": {"actor": {"state.belonging": 2}}, "relationship": {"communication": 2},
                           "gm_program": pid, "program_style": "family"}),
                gm_choice("ultimatum", "Get help or you don't play", "Forces the issue. Works on some, breaks trust with others.",
                          {"profile_changes": {"actor": {"state.gm_trust": -2, "state.focus": 2}}, "relationship": {"respect": 1},
                           "gm_program": pid, "program_style": "ultimatum"}),
            ]
            cat = "personal"
        out.append({
            "id": pid, "category": cat, "title": PROGRAM_TITLES[pid],
            "player_line": _PROGRAM_PLAYER_LINES[_line_key(pid)][0],
            "choices": choices, "available": program_available(ctx, pid),
        })
    return out


def program_opening_pool(mc: Dict[str, Any], itype: str) -> Sequence[str]:
    return _PROGRAM_PLAYER_LINES.get(_line_key(itype)) or ("Okay. What's this about?",)


def program_gm_opener(itype: str) -> Sequence[str]:
    if itype in ARCH_TARGETS:
        lab = ARCH_TARGETS[itype]["label"].lower()
        return (f"I think your best path in this league is as a {lab}, and I want to build you into one.",
                f"The coaches and I see you as a {lab}. Let's talk about getting you there.")
    if itype in SKILL_CAMPS:
        lab = SKILL_CAMPS[itype]["label"].lower()
        return (f"I want to set you up with a {lab}. It's an investment in you.",)
    if itype == "program_life_checkin":
        return ("No hockey today. I just want to know how you're doing.", "Forget the game for a minute. How's life?")
    if itype in CHAR_PROGRAMS:
        return ("This stays in this room. I'm worried about you, and I want to get you some help.",
                "I care about you more than about any game. We need to talk about what's been going on.")
    return ("Let's talk.",)


def program_reaction_tail(mc: Dict[str, Any], itype: str, reaction: str, seed: str) -> str:
    warm = reaction in ("opens_up", "receptive")
    if itype in CHAR_PROGRAMS:
        pool = (("Okay. I'll go. Thank you for not giving up on me.", "I didn't want to admit it. I'll do it."),
                ("I don't need this. But fine.", "You're making a bigger deal of it than it is."))
    elif itype == "program_life_checkin":
        pool = (("Thanks for asking. Really.", "It's good to talk about something other than hockey."),
                ("It's fine. Can I go?", "Not much to say."))
    else:
        pool = (("Let's do it. I want to be that guy.", "Okay. I'm in."), ("I'll do the work. We'll see.", "Fine. Don't expect miracles."))
    p = pool[0] if warm else pool[1]
    return p[_rng(seed, "pt").randrange(len(p))]


def _program_acceptance(ctx: Dict[str, Any], pid: str, style: str, scene: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    p = dict(ctx.get("personality") or {})
    st = dict(ctx.get("state") or {})
    coach = _f(p.get("coachability"), 55)
    pro = _f(p.get("professionalism"), 55)
    ego = _f(p.get("ego"), 50)
    trust = _f(st.get("gm_trust"), 55)
    amb = _f(p.get("ambition"), 55)
    age = _f(ctx.get("age"), 26)
    score = 0.36 * coach + 0.22 * pro + 0.24 * trust - 0.16 * ego + 14.0
    if pid in ARCH_TARGETS:
        score += 6 if age <= 24 else (-6 if age >= 29 else 0)
        score += {"plan": 6, "sell": 3 + max(0.0, amb - 60) * 0.25, "order": 2 - max(0.0, ego - 60) * 0.3}.get(style, 0)
    elif pid in SKILL_CAMPS:
        score += 8  # extra work is an easy yes for most
        score += {"plan": 4, "sell": 3, "order": 1}.get(style, 0)
    elif pid in CHAR_PROGRAMS:
        iss = entity_issues(ctx.get("entity"))
        sev = max([_f((iss.get(k) or {}).get("severity"), 0) for k in CHAR_PROGRAMS[pid]["issue"]] or [30.0])
        score -= sev * 0.18  # denial grows with the problem
        score += {"support": 8, "family": 10 + _f(p.get("family_orientation"), 50) * 0.08, "ultimatum": 4 + max(0.0, pro - 55) * 0.2 - max(0.0, ego - 60) * 0.35}.get(style, 0)
    reaction = str((scene or {}).get("reaction") or "")
    score += {"opens_up": 10, "receptive": 4, "guarded": -3, "bristles": -10, "boils_over": -22}.get(reaction, 0)
    score += _rng(ctx.get("player_id"), pid, ctx.get("day"), "pacc").uniform(-6, 6)
    verdict = "accepted" if score >= 52 else "partial" if score >= 38 else "refused"
    if style in ("order", "ultimatum") and verdict == "refused" and pid not in CHAR_PROGRAMS:
        verdict = "partial"  # mandatory: he goes through the motions
    if reaction == "opens_up" and verdict != "accepted":
        verdict = "accepted" if score >= 44 else "partial"
    elif reaction == "receptive" and verdict == "refused":
        verdict = "partial"
    elif reaction in ("bristles", "boils_over") and verdict == "accepted":
        verdict = "partial"
    return {"verdict": verdict, "strength": {"accepted": 1.0, "partial": 0.5, "refused": 0.0}[verdict], "score": round(score, 1)}


def _arch_games(age: float) -> int:
    return 30 if age <= 23 else 40 if age <= 27 else 50 if age <= 30 else 60


def apply_program(session: Any, ctx: Dict[str, Any], outcome: Dict[str, Any], scene: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    pid = str(outcome.get("gm_program") or "")
    if pid not in PROGRAM_IDS:
        return {}
    player = ctx.get("player")
    entity = ctx.get("entity") or {}
    name = str(entity.get("player_name") or "He")
    last = name.split()[-1] if name else "He"
    if player is None:
        return {"ok": False, "message": "Program not applied: player not found."}
    if pid == "program_life_checkin":
        return life_checkin(session, ctx, str(outcome.get("program_style") or "listen"), scene)
    style = str(outcome.get("program_style") or "plan")
    walked = bool((scene or {}).get("walked_out"))
    res = _program_acceptance(ctx, pid, style, scene)
    if walked:
        res.update({"verdict": "refused", "strength": 0.0})
    day = _current_day(session)
    book = _programs(player)
    state = entity.get("state") if isinstance(entity, dict) else None
    if res["verdict"] == "refused":
        if isinstance(state, dict):
            state["gm_trust"] = max(0.0, _f(state.get("gm_trust"), 55) - (5 if pid in CHAR_PROGRAMS else 3))
        msg = (f"{last} refuses. He says he doesn't have a problem. You can try again in a few weeks."
               if pid in CHAR_PROGRAMS else f"{last} isn't interested in changing his game right now.")
        return {"ok": True, "program": pid, "verdict": "refused", "message": msg}
    age = _f(ctx.get("age"), 26)
    if pid in ARCH_TARGETS:
        spec = ARCH_TARGETS[pid]
        games = _arch_games(age)
        book["archetype"] = {"id": pid, "label": spec["label"], "target": spec["arch"], "from": _arch_of(player),
                             "strength": res["strength"], "accepted": res["verdict"], "set_day": day, "games": 0, "games_needed": games}
        msg = (f"{last} {'buys in' if res['verdict'] == 'accepted' else 'agrees, half-heartedly'}: the conversion to {spec['label'].lower()} starts now. "
               f"Over about {games} games his training shifts toward that game, and once it takes he's listed as a {spec['label'].lower()}.")
    elif pid in SKILL_CAMPS:
        spec = SKILL_CAMPS[pid]
        games = 25
        book["skill"] = {"id": pid, "label": spec["label"], "strength": res["strength"], "accepted": res["verdict"],
                         "set_day": day, "games": 0, "games_needed": games}
        entity["skill_camps_season"] = {"season": int(getattr(session, "season_calendar_year", 0) or 0), "count": _camps_this_season({**ctx, "session": session}) + 1}
        msg = f"{last} starts the {spec['label'].lower()}: {spec['text']} Runs about {games} games, and the extra work tires him."
    else:
        spec = CHAR_PROGRAMS[pid]
        issue = _active_issue(entity, spec["issue"]) if spec["issue"] else ""
        row: Dict[str, Any] = {"id": pid, "label": spec["label"], "issue": issue, "strength": res["strength"],
                               "accepted": res["verdict"], "set_day": day, "games": 0}
        if pid == "program_rehab":
            r = _rng(ctx.get("player_id"), "rehab", day)
            days = r.randint(21, 35)
            row["end_day"] = day + days
            reg = dict(getattr(session, "_gm_rehab", None) or {})
            reg[str(ctx.get("player_id") or "")] = day + days
            try:
                session._gm_rehab = reg
            except Exception:
                pass
            try:
                from app.sim_engine.franchise.storyline_engine import _u_set_player_leave  # noqa: WPS433

                _u_set_player_leave(session, str(ctx.get("player_id") or ""), leave_type="personal_leave", days_min=days,
                                    days_max=days, reason_public="Unavailable — Personal Leave (player assistance program)", rng=r)
            except Exception:
                pass
            msg = (f"{last} {'agrees' if res['verdict'] == 'accepted' else 'reluctantly agrees'} to enter treatment. "
                   f"He'll be away about {days} days; the team is listing it as personal leave to protect his privacy.")
        else:
            row["games_needed"] = 45 if pid == "program_aa" else 30
            msg = f"{last} {'commits to' if res['verdict'] == 'accepted' else 'grudgingly starts'} {spec['label'].lower()}. {spec['text']}"
        book["character"] = row
        if isinstance(state, dict):
            state["gm_trust"] = min(100.0, _f(state.get("gm_trust"), 55) + (4 if style in ("support", "family") else 0))
    _set_programs(player, book)
    return {"ok": True, "program": pid, "verdict": res["verdict"], "strength": res["strength"], "message": msg}


def _nudge(player: Any, prefixes: Sequence[str], delta: float) -> float:
    ratings = getattr(player, "ratings", None)
    if not isinstance(ratings, dict) or not prefixes or not delta:
        return 0.0
    moved = 0.0
    for k, v in list(ratings.items()):
        if not str(k).startswith(tuple(prefixes)):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv <= 1.5:
            continue  # 0-1 scaled keys are not hockey ratings
        nv = max(1.0, min(99.0, fv + delta))
        ratings[k] = nv
        moved += nv - fv
    inv = getattr(player, "_invalidate_ovr_memo", None)
    if callable(inv):
        try:
            inv()
        except Exception:
            pass
    return moved


def _player_ovr_display(player: Any) -> Optional[float]:
    try:
        from app.sim_engine.franchise.storyline_conduct import get_base_ovr_display  # noqa: WPS433

        return float(get_base_ovr_display(player))
    except Exception:
        return None


def _notify(session: Any, player: Any, headline: str, summary: str, tone: str = "positive", popup: bool = True) -> None:
    """A story on the desk, and for your own player a pop-up (respects alert settings)."""
    pid = str(getattr(player, "id", "") or "")
    try:
        from app.sim_engine.franchise.storyline_engine import _u_record_storyline  # noqa: WPS433

        ents = getattr(session, "universe_players", None) or {}
        e = ents.get(pid) or {}
        _u_record_storyline(session, event={"id": f"prog_{pid}_{_current_day(session)}_{abs(hash(headline)) % 10000}",
                                            "kind": "gm_program", "team_id": str(e.get("team_id") or ""), "player_id": pid,
                                            "player_name": e.get("player_name"), "participants": [pid], "tone": tone,
                                            "event_tier": "minor", "record_private_storyline": True},
                            headline=headline, summary=summary, cause_type="GM_PROGRAM", category="development", heat=40, public=True)
        utid = str(getattr(session, "user_team_id", "") or "")
        if popup and str(e.get("team_id") or "") == utid:
            from services.franchise_sim import _append_showcase_popup  # noqa: WPS433

            _append_showcase_popup(session, f"gm_program:{pid}:{headline[:40]}", {
                "kind": "breaking_news", "gm_alert": True, "team_id": utid, "player_id": pid,
                "player_name": e.get("player_name"), "source_label": "Player Development", "title": "PLAYER DEVELOPMENT",
                "headline": headline, "summary": summary, "theme": "positive" if tone == "positive" else "warning",
            })
    except Exception:
        pass


def tick_programs(session: Any, player: Any) -> Dict[str, float]:
    """One game of every running program. Returns extra per-game stat modifiers (anger)."""
    book = _programs(player)
    mods: Dict[str, float] = {}
    if not book:
        return mods
    changed = False
    arch = book.get("archetype")
    if isinstance(arch, dict):
        spec = ARCH_TARGETS.get(str(arch.get("id")))
        s = _f(arch.get("strength"), 0.0)
        if spec and s > 0:
            _nudge(player, spec["up"], 0.045 * s)
            _nudge(player, spec["down"], -0.02 * s)
            arch["games"] = int(arch.get("games") or 0) + 1
            if arch["games"] >= int(arch.get("games_needed") or 40):
                before = _player_ovr_display(player)
                old = _arch_of(player)
                try:
                    setattr(player, "archetype", spec["arch"])
                    if hasattr(player, "_dev_archetype"):
                        setattr(player, "_dev_archetype", spec["arch"])
                    inv = getattr(player, "_invalidate_ovr_memo", None)
                    if callable(inv):
                        inv()
                except Exception:
                    pass
                after = _player_ovr_display(player)
                nm = str(getattr(player, "name", "") or "He")
                ovr_txt = f" OVR {before:.0f} → {after:.0f}." if before is not None and after is not None else ""
                _notify(session, player, f"{nm} is now a {spec['label'].lower()}",
                        f"The conversion is done: {nm} went from {old.replace('_', ' ').title() or 'his old role'} to {spec['label'].lower()} "
                        f"after {arch['games']} games of reworked training.{ovr_txt}")
                book.pop("archetype", None)
        changed = True
    sk = book.get("skill")
    if isinstance(sk, dict):
        spec = SKILL_CAMPS.get(str(sk.get("id")))
        s = _f(sk.get("strength"), 0.0)
        if spec and s > 0:
            age = _f(getattr(getattr(player, "identity", None), "age", None) or getattr(player, "age", None), 26)
            per = 0.05 * s * (1.0 if age <= 26 else 0.75 if age <= 31 else 0.5)
            _nudge(player, spec["keys"], per)
            from app.sim_engine.world.fatigue import get_fatigue, set_fatigue  # noqa: WPS433

            set_fatigue(player, get_fatigue(player) + CAMP_FATIGUE)  # extra work tires him
            sk["gained"] = round(_f(sk.get("gained"), 0.0) + per, 3)
            sk["games"] = int(sk.get("games") or 0) + 1
            if sk["games"] >= int(sk.get("games_needed") or 25):
                nm = str(getattr(player, "name", "") or "He")
                _notify(session, player, f"{nm} finishes his {spec['label'].lower()}",
                        f"About +{sk['gained']:.1f} across those ratings after {sk['games']} games of extra work.")
                book.pop("skill", None)
        changed = True
    if "plan" in book:
        from app.sim_engine.franchise.meeting_plans import tick as _tick_plan  # noqa: WPS433

        changed = _tick_plan(session, player, book) or changed
    ch = book.get("character")
    if isinstance(ch, dict) and str(ch.get("id")) != "program_rehab":
        s = _f(ch.get("strength"), 0.0)
        ch["games"] = int(ch.get("games") or 0) + 1
        ents = getattr(session, "universe_players", None) or {}
        e = ents.get(str(getattr(player, "id", "") or "")) or {}
        iss = entity_issues(e)
        pers = e.setdefault("personality", {}) if isinstance(e, dict) else {}
        if ch.get("id") == "program_aa" and "alcohol" in iss:
            iss["alcohol"]["severity"] = max(0.0, _f(iss["alcohol"].get("severity"), 0) - 1.3 * s)
        elif ch.get("id") == "program_anger":
            if "anger" in iss:
                iss["anger"]["severity"] = max(0.0, _f(iss["anger"].get("severity"), 0) - 1.6 * s)
            if isinstance(pers, dict):
                pers["volatility"] = max(5.0, _f(pers.get("volatility"), 50) - 0.2 * s)
            _nudge(player, ("iqm_discipline",), 0.05 * s)
        elif ch.get("id") == "program_counseling" and isinstance(pers, dict):
            pers["character"] = min(95.0, _f(pers.get("character"), 50) + 0.2 * s)
            pers["professionalism"] = min(95.0, _f(pers.get("professionalism"), 50) + 0.18 * s)
        if iss and isinstance(e, dict):
            e["issues"] = iss
        if ch["games"] >= int(ch.get("games_needed") or 30):
            nm = str(getattr(player, "name", "") or "He")
            _notify(session, player, f"{nm} completes {ch.get('label', 'his program').lower()}",
                    "The staff say the change is real. He'll need support to keep it that way.", popup=True)
            if ch.get("id") in ("program_aa", "program_anger") and isinstance(pers, dict):
                pers["character"] = min(95.0, _f(pers.get("character"), 50) + 3 * s)
            book.pop("character", None)
        changed = True
    if changed:
        _set_programs(player, book)
    return mods


def issue_game_mods(entity: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Untreated issues show up on the ice: anger = penalties, drinking/substances = flat legs."""
    iss = entity_issues(entity)
    out: Dict[str, float] = {}
    a = _f((iss.get("anger") or {}).get("severity"), 0)
    if a >= 12:
        out["penalty_risk"] = round(a / 220.0, 3)
    sub = max(_f((iss.get("alcohol") or {}).get("severity"), 0), _f((iss.get("substance") or {}).get("severity"), 0))
    if sub >= 25:
        out["effort"] = round(-sub / 900.0, 3)
    return out


# --- Issues: who has them, incidents, rehab completion -----------------------

def _seed_issues(entity: Dict[str, Any]) -> None:
    if entity.get("issues_seeded"):
        return
    entity["issues_seeded"] = True
    pers = entity.get("personality") or {}
    char = _f(pers.get("character"), 60)
    vol = _f(pers.get("volatility"), 45)
    pro = _f(pers.get("professionalism"), 55)
    soc = _f(pers.get("sociability"), 50)
    r = _rng(entity.get("player_id"), "issues")
    iss: Dict[str, Any] = {}
    if r.random() < 0.02 + max(0.0, vol - 60) / 220 + max(0.0, 50 - char) / 450:
        iss["anger"] = {"severity": round(r.uniform(30, 80), 1), "known": False, "incidents": 0}
    if r.random() < 0.012 + max(0.0, 45 - pro) / 550 + max(0.0, soc - 72) / 700:
        iss["alcohol"] = {"severity": round(r.uniform(30, 85), 1), "known": False, "incidents": 0}
    if r.random() < 0.006 + max(0.0, 40 - char) / 650 + max(0.0, vol - 68) / 800:
        iss["substance"] = {"severity": round(r.uniform(35, 85), 1), "known": False, "incidents": 0}
    if iss:
        entity["issues"] = iss


_INCIDENTS = {
    "alcohol": (
        ("{name} misses morning skate after a late night", "{name} was a no-show at the morning skate. Teammates covered for him, but the coaches know why.", 1.6, 4),
        ("{name} sent home from a road trip", "The team sent {name} home early for 'violating team rules'. People around the team say it was drinking-related.", 2.4, 6),
    ),
    "substance": (
        ("{name} away from the team for personal reasons", "{name} has missed practice two days running. The team won't say why, and that silence is its own story.", 2.2, 6),
        ("Concern grows around {name}", "Several people close to {name} are worried about his health and his circle away from the rink.", 1.8, 5),
    ),
    "anger": (
        ("{name} and a teammate had to be separated at practice", "Words turned into shoves at practice. {name} has been on a short fuse lately.", 0.8, 3),
        ("{name} smashes a stick in the tunnel after the loss", "Another blow-up from {name}, this time in front of reporters. The room is tired of it.", 0.6, 2),
    ),
}


def daily_issue_pass(session: Any, rng: random.Random) -> int:
    """Seed issues once per player, roll incidents, finish rehab stays. Cheap: one pass."""
    ents = getattr(session, "universe_players", None) or {}
    day = _current_day(session)
    utid = str(getattr(session, "user_team_id", "") or "")
    n = 0
    try:
        from app.sim_engine.franchise.storyline_engine import _player_from_roster, _u_apply_readiness_modifier, _u_apply_profile_delta  # noqa: WPS433
    except Exception:
        return 0
    for pid, e in ents.items():
        if not isinstance(e, dict):
            continue
        _seed_issues(e)
        iss = entity_issues(e)
        player = None
        # Rehab stay ends.
        rehab_book = getattr(session, "_gm_rehab", None) or {}
        if str(pid) in rehab_book and day >= int(rehab_book.get(str(pid)) or 0):
            rehab_book.pop(str(pid), None)
            session._gm_rehab = rehab_book
            player = _player_from_roster(session, str(pid))
            book = _programs(player) if player is not None else {}
            ch = book.get("character") if isinstance(book, dict) else None
            if isinstance(ch, dict) and ch.get("id") == "program_rehab":
                s = _f(ch.get("strength"), 0.5)
                pers = e.setdefault("personality", {})
                r = _rng(pid, "rehab_out", day)
                ok = r.random() < (0.45 + 0.35 * s + _f(pers.get("coachability"), 55) / 500)
                for k in ("substance", "alcohol"):
                    if k in iss:
                        iss[k]["severity"] = round(_f(iss[k].get("severity"), 0) * (0.2 if ok else 0.55), 1)
                        iss[k]["sober_since"] = day
                pers["character"] = min(95.0, _f(pers.get("character"), 50) + (6 if ok else 2))
                pers["professionalism"] = min(95.0, _f(pers.get("professionalism"), 50) + (5 if ok else 2))
                e["issues"] = iss
                book.pop("character", None)
                _set_programs(player, book)
                nm = str(e.get("player_name") or "He")
                _notify(session, player, f"{nm} returns to the team after treatment",
                        (f"{nm} completed his program and looks healthier than he has in months. Teammates gave him a standing ovation in the room."
                         if ok else f"{nm} is back, but people close to him say the work isn't finished. The staff will keep him close."),
                        tone="positive" if ok else "neutral")
        if not iss or str(e.get("team_id") or "") == "":
            continue
        book = _programs(player) if player is not None else {}
        in_treat = isinstance(book.get("character"), dict)
        for kind, row in iss.items():
            sev = _f(row.get("severity"), 0)
            if sev < 12:
                continue
            p = (0.010 if kind != "anger" else 0.008) * sev / 100.0 * (0.4 if in_treat else 1.0)
            if rng.random() >= p:
                continue
            opts = _INCIDENTS.get(kind) or ()
            if not opts:
                continue
            hl, sm, ovr_hit, days = opts[1 if sev >= 65 and rng.random() < 0.5 else 0]
            nm = str(e.get("player_name") or "Player")
            row["known"] = True
            row["incidents"] = int(row.get("incidents") or 0) + 1
            row["last_incident_day"] = day
            try:
                _u_apply_readiness_modifier(session, str(pid), source_id=f"issue_{kind}_{pid}_{day}", ovr_delta=-ovr_hit,
                                            days=days, reason=hl.format(name=nm))
                _u_apply_profile_delta(e, "state.focus", -5.0)
                _u_apply_profile_delta(e, "state.energy", -4.0 if kind != "anger" else 0.0)
                if kind == "anger":
                    _u_apply_profile_delta(e, "state.belonging", -4.0)
            except Exception:
                pass
            mine = str(e.get("team_id") or "") == utid
            if mine or _f(e.get("overall"), 0) >= 82:
                if player is None:
                    player = _player_from_roster(session, str(pid))
                if player is not None:
                    _notify(session, player, hl.format(name=nm),
                            sm.format(name=nm) + (" You can now offer him help in a private meeting." if mine else ""),
                            tone="negative", popup=mine)
            n += 1
        e["issues"] = iss
    return n


# --- Life check-in -------------------------------------------------------------

def life_checkin(session: Any, ctx: Dict[str, Any], style: str, scene: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    e = ctx.get("entity") or {}
    life = e.get("life") or {}
    st = e.get("state") or {}
    name = str(e.get("player_name") or "He")
    first = name.split()[0]
    lines: List[str] = []
    rs = str(life.get("relationship_status") or "single")
    kids = len(life.get("children") or []) or int(life.get("dependents") or 0)
    partner = life.get("partner") or {}
    lines.append({"single": "Single.", "partnered": f"In a relationship{' (' + str(partner.get('name')) + ')' if partner.get('name') and partner.get('name') != 'Partner' else ''}.",
                  "family_household": "Married with a family."}.get(rs, rs.replace('_', ' ').capitalize() + ".")
                 + (f" {kids} kid{'s' if kids != 1 else ''}." if kids else ""))
    lines.append(f"Home: {'owns a place' if life.get('home_owned') else 'renting'}; "
                 f"{'loves the city' if _f(life.get('city_attachment'), 60) >= 65 else 'still settling in' if _f(life.get('city_attachment'), 60) >= 45 else 'not attached to the city'}.")
    if partner and _f(partner.get("city_satisfaction"), 60) < 45:
        lines.append("His partner isn't happy in the city.")
    if _f(life.get("financial_stress"), 30) >= 60:
        lines.append("Money is a worry: an investment went bad or family depends on him.")
    if _f(life.get("sleep_quality"), 70) < 45:
        lines.append("Not sleeping well.")
    if _f(st.get("personal_stress"), 30) >= 55:
        lines.append(f"Carrying a lot of stress (stress {round(_f(st.get('personal_stress'), 0))}).")
    friends = [f for f in (life.get("friends") or []) if isinstance(f, dict)]
    bad = [f for f in friends if "negative" in str(f.get("influence") or "")]
    if bad:
        lines.append(f"Hangs around with people the staff don't trust ({len(bad)}).")
    hist = list(life.get("minor_event_history") or [])[-2:]
    for h in hist:
        et = str(h.get("event_type") or "").replace("_", " ")
        if et:
            lines.append(f"Recently: {et}.")
    # Hidden issues: does he tell you?
    iss = entity_issues(e)
    revealed = []
    trust = _f(st.get("gm_trust"), 55)
    reaction = str((scene or {}).get("reaction") or "")
    for kind, row in iss.items():
        if row.get("known") or _f(row.get("severity"), 0) < 12:
            continue
        chance = 0.15 + trust / 250 + {"direct": 0.25, "family": 0.1, "listen": 0.05}.get(style, 0) + (0.2 if reaction in ("opens_up", "receptive") else -0.15 if reaction in ("bristles", "boils_over") else 0)
        if _rng(ctx.get("player_id"), kind, ctx.get("day"), "reveal").random() < chance:
            row["known"] = True
            revealed.append(kind)
            lines.append(f"He admitted he's been struggling with {ISSUE_LABEL.get(kind, kind)}. You can offer him a program now.")
        elif _f(row.get("severity"), 0) >= 50:
            lines.append(f"Something's off. {first} dodged a couple of questions; the staff suspect {ISSUE_LABEL.get(kind, kind)}.")
    for kind, row in iss.items():
        if row.get("known") and kind not in revealed and _f(row.get("severity"), 0) >= 12:
            lines.append(f"Still dealing with {ISSUE_LABEL.get(kind, kind)} (severity {round(_f(row.get('severity'), 0))}).")
        elif row.get("known") and _f(row.get("severity"), 0) < 12:
            lines.append(f"Doing well on {ISSUE_LABEL.get(kind, kind)}; the staff are encouraged.")
    if iss:
        e["issues"] = iss
    e["gm_life_report"] = {"day": _current_day(session), "lines": lines}
    return {"ok": True, "program": "program_life_checkin", "verdict": "accepted", "life_report": lines,
            "message": f"How {first} is doing: " + " ".join(lines[:3])}


def programs_view(session: Any, player: Any, entity: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    rows = []
    for slot, row in _programs(player).items():
        if not isinstance(row, dict):
            continue
        need = row.get("games_needed")
        rows.append({
            "slot": slot, "id": row.get("id"), "label": row.get("label"), "accepted": row.get("accepted"),
            "strength": row.get("strength"), "games": row.get("games"), "games_needed": need,
            "end_day": row.get("end_day"), "target": row.get("target"), "from": row.get("from"),
            "progress": (min(1.0, int(row.get("games") or 0) / max(1, int(need))) if need else
                         (min(1.0, (_current_day(session) - int(row.get("set_day") or 0)) / max(1, int(row.get("end_day") or 1) - int(row.get("set_day") or 0)))
                          if row.get("end_day") else None)),
        })
    results = [{"id": r.get("id"), "label": r.get("label"), "result": r.get("result"), "text": r.get("text")}
               for r in reversed((entity or {}).get("meeting_plan_results") or [])][:5]
    known = [{"kind": k, "label": ISSUE_LABEL.get(k, k), "severity": round(_f(v.get("severity"), 0)), "incidents": int(v.get("incidents") or 0)}
             for k, v in entity_issues(entity).items() if v.get("known")]
    return {"programs": rows, "results": results, "issues": known, "life_report": (entity or {}).get("gm_life_report"),
            "archetype": _arch_of(player).replace("_", " ").title() if player is not None else ""}
