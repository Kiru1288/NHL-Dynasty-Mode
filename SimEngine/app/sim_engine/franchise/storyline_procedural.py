"""Procedural narrative copy and life-event rule engine.

Headlines and summaries are composed from player life state, personality tags,
and numeric gates — not static pick_line pools or catalog dicts.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.sim_engine.franchise.storyline_copy import (
    format_sv_pct,
    normalize_save_pct,
    valid_goalie_heater_sv,
    valid_goalie_meltdown_sv,
)

ScoreFn = Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]], float]
PredicateFn = Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]], bool]

_SCORE_LABELS = {
    "character": "Character",
    "volatility": "Volatility",
    "personal_stress": "Personal stress",
    "role_satisfaction": "Role satisfaction",
    "media_stress": "Media stress",
    "tension": "Tension",
    "media_score": "Media pressure score",
    "production_ppg": "Points per game",
    "expected_ppg": "Expected P/GP",
    "overall": "Overall",
    "points_delta": "Points vs expected",
    "save_pct": "Save %",
    "expected_save_pct": "Expected save %",
    "team_points_pct": "Team points %",
    "streak": "Streak length",
    "family_orientation": "Family orientation",
    "home_stability": "Home stability",
    "sleep_quality": "Sleep quality",
    "community_connection": "Community connection",
    "contract_satisfaction": "Contract satisfaction",
    "winning_satisfaction": "Winning satisfaction",
    "room_value": "Locker-room value",
    "candidate_score": "Trigger score",
}


def _ord(n: Any) -> str:
    v = int(n or 0)
    return f"{v}" + ("th" if 10 <= v % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(v % 10, "th"))


def _stable_hash(value):
    """Process-stable replacement for built-in hash() (salted per process via PYTHONHASHSEED)."""
    import hashlib as _hl

    return int.from_bytes(_hl.sha256(str(value).encode("utf-8")).digest()[:8], "big", signed=True)


def _clip(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return lo if value < lo else hi if value > hi else value


def _name(entity: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> str:
    if ctx and ctx.get("name"):
        return str(ctx["name"])
    return str(entity.get("player_name") or "Player")


def _state(entity: Dict[str, Any]) -> Dict[str, Any]:
    return dict(entity.get("state") or {})


def _personality(entity: Dict[str, Any]) -> Dict[str, Any]:
    return dict(entity.get("personality") or {})


def _life(entity: Dict[str, Any]) -> Dict[str, Any]:
    return dict(entity.get("life") or {})


def _tags(entity: Dict[str, Any]) -> List[str]:
    tags = list(entity.get("personality_tags") or [])
    for row in entity.get("niche_abilities") or []:
        t = str(row.get("id") or "")
        if t and t not in tags:
            tags.append(t)
    for n in entity.get("niche_ids") or entity.get("niches") or []:
        t = str(n)
        if t and t not in tags:
            tags.append(t)
    return tags[:6]


def build_trigger_context(
    *,
    cause_type: str = "",
    rule_id: str = "",
    stype: str = "",
    kind: str = "",
    scores: Optional[Dict[str, float]] = None,
    thresholds: Optional[Dict[str, float]] = None,
    tags: Optional[List[str]] = None,
    reporter: str = "",
    **extra: Any,
) -> Dict[str, Any]:
    ctx: Dict[str, Any] = {
        "cause_type": cause_type,
        "rule_id": rule_id,
        "stype": stype,
        "kind": kind,
        "scores": {k: round(float(v), 2) for k, v in (scores or {}).items()},
        "thresholds": {k: round(float(v), 2) for k, v in (thresholds or {}).items()},
        "tags": list(tags or []),
        "reporter": reporter,
    }
    ctx.update(extra)
    ctx["reason_lines"] = trigger_reason_lines(ctx)
    ctx["reason_text"] = format_trigger_reason(ctx)
    return ctx


def trigger_reason_lines(ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    lines: List[Dict[str, Any]] = []
    cause = str(ctx.get("cause_type") or ctx.get("stype") or ctx.get("kind") or "").strip()
    if cause:
        lines.append({"code": "cause", "label": "Cause", "value": cause.replace("_", " ")})
    scores = dict(ctx.get("scores") or {})
    thresholds = dict(ctx.get("thresholds") or {})
    for key, val in scores.items():
        label = _SCORE_LABELS.get(key, key.replace("_", " ").title())
        thr = thresholds.get(key)
        if thr is not None:
            lines.append({"code": key, "label": label, "value": f"{val:.0f} (gate {thr:.0f})"})
        else:
            lines.append({"code": key, "label": label, "value": f"{val:.0f}"})
    for tag in ctx.get("tags") or []:
        lines.append({"code": "tag", "label": str(tag).replace("_", " "), "value": None})
    reporter = str(ctx.get("reporter") or "").strip()
    if reporter:
        lines.append({"code": "reporter", "label": "Reporter voice", "value": reporter})
    rule_id = str(ctx.get("rule_id") or "").strip()
    if rule_id:
        lines.append({"code": "rule", "label": "Life rule", "value": rule_id.replace("_", " ")})
    return lines[:8]


def format_trigger_reason(ctx: Dict[str, Any]) -> str:
    parts: List[str] = []
    for line in trigger_reason_lines(ctx):
        val = line.get("value")
        if val:
            parts.append(f"{line['label']}: {val}")
        elif line.get("label"):
            parts.append(str(line["label"]))
    return " · ".join(parts)


# ---------------------------------------------------------------------------
# Procedural performance-story copy (replaces pick_line pools)
# ---------------------------------------------------------------------------

def compose_data_story_copy(stype: str, ctx: Dict[str, Any], rng: random.Random, *, body: bool = False) -> str:
    name = str(ctx.get("name") or "Player")
    team = str(ctx.get("team") or "the club")
    role = str(ctx.get("role") or "player")
    ovr = float(ctx.get("ovr") or 0)
    gp = int(ctx.get("gp") or 0)
    pts = int(ctx.get("pts") or 0)
    ppg = float(ctx.get("ppg") or 0)
    exp_pts = float(ctx.get("exp_pts") or 0)
    exp_ppg = exp_pts / max(1, gp)
    record = str(ctx.get("record") or "")
    cap = float(ctx.get("cap") or 0)
    age = int(ctx.get("age") or 25)
    goals = int(ctx.get("goals") or 0)
    save_pct = normalize_save_pct(ctx.get("save_pct"), ctx.get("sv"), ctx.get("sv_pct"))
    exp_sv = normalize_save_pct(ctx.get("expected_save_pct"), ctx.get("exp_sv"))
    sv_txt = format_sv_pct(save_pct)
    exp_txt = format_sv_pct(exp_sv)
    streak = int(ctx.get("streak") or 0)
    gaa = float(ctx.get("gaa") or 0)
    rank = int(ctx.get("league_rank") or ctx.get("rank") or 0)
    str(ctx.get("opponent") or "")
    contract_year = bool(ctx.get("contract_year"))

    if stype == "star_underperforming":
        if body:
            return (
                f"{name} ({round(ovr)} OVR) has {pts} point{'' if int(pts) == 1 else 's'} in {gp} games ({ppg:.2f} P/GP). "
                f"For a {role} at that rating the model expected roughly {exp_ppg:.2f} P/GP ({exp_pts:.0f} total)."
            )
        lead = rng.choice(
            [
                f"{name}'s scoring pace ({ppg:.2f} P/GP) trails his {round(ovr)}-OVR profile",
                f"Production gap: {name} at {pts} PTS through {gp} GP vs {exp_pts:.0f} projected",
                f"{team} star {name} running well below expected output ({ppg:.2f} vs {exp_ppg:.2f} P/GP)",
            ]
        )
        return lead

    if stype == "rookie_breakout":
        if body:
            return (
                f"{name} ({age}) is producing at {ppg:.2f} P/GP across {gp} games — "
                f"above the {exp_ppg:.2f} P/GP baseline for his profile."
            )
        return rng.choice(
            [
                f"Rookie surge: {name} at {ppg:.2f} P/GP after {gp} games",
                f"{name} outpacing development curve ({pts} PTS, {ppg:.2f} P/GP)",
                f"Young {role} {name} forcing a larger role conversation",
            ]
        )

    if stype == "superstar_carrying":
        rank_bit = f", {_ord(rank)} in the league" if rank else ""
        if body:
            extra = f" on a {record} club{rank_bit}" if record else ""
            if contract_year:
                extra += " with a contract year looming"
            return (
                f"{name} is driving the {team} offense with {pts} point{'' if int(pts) == 1 else 's'} in {gp} games"
                f"{extra}. Teammates have not matched that pace."
            )
        options = [
            f"{name} carrying the {team} attack ({pts} PTS in {gp} GP)",
            f"Offensive load falling on {name} ({ppg:.2f} P/GP)",
            f"{team} leaning heavily on {name}",
        ]
        if record:
            options.append(f"{name} producing through a {record} slog for {team}")
        if rank >= 20:
            options.append(f"Award-race case: {name} keeping {team} relevant")
        if contract_year:
            options.append(f"Contract-year heater: {name} carrying {team}")
        if ctx.get("pp_pts"):
            options.append(f"PP engine: {name} generating {team}'s extra-man offense")
        return rng.choice(options)

    if stype == "contract_pressure":
        cap_m = cap / 1_000_000 if cap > 1000 else cap  # callers pass either dollars or millions
        if body:
            return (
                f"{name} has {pts} point{'' if int(pts) == 1 else 's'} in {gp} games on a ${cap_m:.2f}M cap hit. "
                f"A player with his rating would usually have about {exp_pts:.0f}."
            )
        return rng.choice(
            [
                f"{name} is not living up to a ${cap_m:.2f}M cap hit",
                f"Pressure builds on {name} and his ${cap_m:.2f}M deal",
            ]
        )

    if stype == "goalie_meltdown":
        if not valid_goalie_meltdown_sv(save_pct):
            return ""
        if body:
            baseline = f" vs a {exp_txt} expected baseline" if exp_txt else ""
            gaa_bit = f" and {gaa:.2f} GAA" if gaa else ""
            return f"{name}'s save percentage ({sv_txt}){gaa_bit} is well below profile{baseline} across {gp} starts."
        return rng.choice(
            [
                f"Goaltending concern: {name} at {sv_txt} through {gp} GP",
                f"{name}'s form ({sv_txt} SV%) lagging expected {exp_txt or 'baseline'}",
                f"{team} net unsettled as {name} struggles ({sv_txt})",
            ]
        )

    if stype == "goalie_heater":
        if not valid_goalie_heater_sv(save_pct):
            return ""
        if body:
            gaa_bit = f" and {gaa:.2f} GAA" if gaa else ""
            extra = f" against a {exp_txt} expected mark" if exp_txt else ""
            return f"{name} is outperforming his profile at {sv_txt}{gaa_bit} over {gp} games{extra}."
        options = [
            f"Hot goaltending: {name} at {sv_txt}",
            f"{name} stealing games for {team} ({sv_txt} SV%)",
            f"Net confidence rising behind {name} ({sv_txt})",
        ]
        if gaa:
            options.append(f"{name} at {sv_txt} / {gaa:.2f} GAA through {gp} starts")
        if record:
            options.append(f"{team}'s crease story: {name} {sv_txt} while club sits {record}")
        return rng.choice(options)

    if stype == "backup_taking_net":
        if body:
            return f"Usage trends suggest {name}'s workload is shifting as the backup pushes for more starts."
        return rng.choice(
            [
                f"Net competition intensifies around {name}",
                f"{team} goaltending rotation in flux",
                f"Backup pushing {name} for starts",
            ]
        )

    if stype in ("surprise_team", "hot_streak_team"):
        if body:
            return f"{team} sits at {record} with momentum building across the roster."
        return rng.choice(
            [
                f"{team} exceeding expectations ({record})",
                f"Surprise surge: {team} at {record}",
                f"{team}'s fast start drawing league attention",
            ]
        )

    if stype in ("contender_collapse", "cold_streak_team"):
        if body:
            return f"{team} has dropped to {record} after a difficult stretch."
        return rng.choice(
            [
                f"{team} sliding ({record})",
                f"Expectations clash with results for {team}",
                f"{team}'s form raising internal questions",
            ]
        )

    if stype == "playoff_race":
        if body:
            return f"{team} ({record}) is locked in a tight playoff positioning fight."
        return f"Playoff-race pressure on {team} ({record})"

    if stype == "losing_skid":
        if streak >= 2:
            if body:
                return f"{team}: {streak} straight losses ({record})."
            return f"{team} on a {streak}-game skid ({record})"
        # No verified streak length: never print "0-game" — talk about the record instead.
        if body:
            return f"{team} is {record} and has struggled recently."
        return f"{team} struggling at {record}"

    if stype == "win_streak":
        if streak >= 2:
            if body:
                return f"{team}: {streak} straight wins ({record})."
            return f"{team} riding a {streak}-game win streak ({record})"
        if body:
            return f"{team} is {record} and playing well."
        return f"{team} on a run at {record}"

    if stype == "goal_drought":
        if body:
            return f"{name} has {goals} goals in {gp} games — below the expected rate for a {round(ovr)}-OVR {role}."
        return f"Scoring drought: {name} with {goals} G in {gp} GP"

    if stype == "veteran_fade":
        if body:
            return f"Veteran {name} ({age}) is producing at {ppg:.2f} P/GP, below his historical baseline."
        return f"Age curve questions around {name} ({ppg:.2f} P/GP)"

    if body:
        return f"{name} storyline developing around {team}."
    return f"{name} — developing story for {team}"


_COMMUNITY_HOOKS = (
    "a hospital visit with the {team} Foundation",
    "a local rink clinic for kids",
    "the club's community skate",
    "a charity food-drive stop downtown",
    "a veterans' hospital appearance",
    "an after-school hockey program",
)


def community_event_copy(name: str, team: str, player_id: str = "") -> Tuple[str, str]:
    seed = abs(_stable_hash(str(player_id or name)))
    hook = _COMMUNITY_HOOKS[seed % len(_COMMUNITY_HOOKS)]
    known = str(team or "").strip()
    if "{team}" in hook and (not known or known.lower() in ("the club", "club", "the team")):
        hook = "a children's hospital visit"  # "the the club Foundation" when no team name
    hook = hook.format(team=known)
    headline = f"{name} spends a day on {hook}"
    summary = f"{name} spent time on {hook}. Teammates say those days still matter in the room."
    return headline, summary


def compose_shutout_copy(
    *,
    goalie_name: str,
    team: str,
    opponent: str = "",
    record: str = "",
    league_rank: int = 0,
    prior_shutouts: int = 0,
    snapped_skid: bool = False,
) -> Tuple[str, str]:
    gname = str(goalie_name or "").strip() or "the starter"
    team_n = str(team or "the club")
    opp = str(opponent or "the opponent")
    if prior_shutouts >= 2:
        headline = f"{gname} posts shutout No. {prior_shutouts + 1} in a week — Vezina buzz for {team_n}"
        summary = f"Coaches are pointing to {gname} as the reason {team_n} is stacking zeros. {opp} did not solve him."
        return headline, summary
    if prior_shutouts >= 1:
        headline = f"{gname} blanks {opp} again as {team_n} ride the crease"
        summary = f"Back-to-back shutout form from {gname}. The room is rallying around the starter."
        return headline, summary
    if snapped_skid:
        headline = f"{gname} snaps {team_n}'s skid with a shutout of {opp}"
        summary = f"{team_n} needed a reset. {gname} provided it with a clean sheet."
        return headline, summary
    if 1 <= league_rank <= 3:
        headline = f"First-place {team_n}: {gname} shuts out {opp}"
        summary = f"At {record or 'the top of the table'}, {gname} added another shutout to a contender's crease."
        return headline, summary
    if 7 <= league_rank <= 16:
        headline = f"Wildcard-race shutout: {gname} blanks {opp}"
        summary = f"{team_n} ({record or 'in the mix'}) grabbed a huge point-race result behind {gname}."
        return headline, summary
    headline = f"{gname} shuts out {opp}"
    summary = f"{team_n} blanked {opp} behind {gname}."
    return headline, summary


_REPORTER_FRAMES = (
    (
        "coverage",
        "{actor} confronts {reporter} over a hit piece",
        "{actor} challenges {reporter} ({outlet}) after a week of critical coverage.",
        "You're turning every answer into a crisis.",
    ),
    (
        "trade_rumor",
        "{actor} corners {reporter} about trade chatter",
        "{actor} is angry {reporter} ({outlet}) put his name in a trade rumor without sourcing the room.",
        "You don't get to shop me in print.",
    ),
    (
        "coach_criticism",
        "{actor} pushes back on {reporter}'s coaching take",
        "{actor} tells {reporter} ({outlet}) to stop using him as a proxy to bury the staff.",
        "Leave the bench out of it. Talk to me.",
    ),
    (
        "contract",
        "{actor} clashes with {reporter} over contract noise",
        "{actor} is tired of {reporter} ({outlet}) framing every shift as leverage for the next deal.",
        "I'm playing hockey. Stop writing my negotiation.",
    ),
    (
        "leak",
        "{actor} accuses {reporter} of locker-room leaks",
        "{actor} believes {reporter} ({outlet}) is printing closed-door details that never should have left the room.",
        "Someone in here is talking. Don't print it like it's nothing.",
    ),
    (
        "treatment",
        "{actor} calls out {reporter} for poor media treatment",
        "{actor} says {reporter} ({outlet}) has been baiting him in scrums and twisting the quotes.",
        "Ask the question once. Don't ambush me.",
    ),
)


def reporter_conflict_copy(
    rng: random.Random,
    actor_name: str,
    reporter_name: str,
    outlet: str,
    *,
    physical: bool = False,
    player_id: str = "",
) -> Dict[str, str]:
    if physical:
        return {
            "frame": "altercation",
            "title": f"Media hallway altercation involving {actor_name}",
            "summary": (
                f"A heated exchange between {actor_name} and {reporter_name} ({outlet}) "
                f"turns into a brief shoving incident before security intervenes."
            ),
            "player_line": "It had been building. I'm not pretending it hadn't.",
        }
    seed = abs(_stable_hash(f"{player_id}|{actor_name}|{reporter_name}"))
    if rng is not None:
        seed ^= rng.randrange(1, 10_000)
    idx = seed % len(_REPORTER_FRAMES)
    _fid, title_t, summary_t, line = _REPORTER_FRAMES[idx]
    ctx = {"actor": actor_name, "reporter": reporter_name, "outlet": outlet or "media"}
    return {
        "frame": _fid,
        "title": title_t.format(**ctx),
        "summary": summary_t.format(**ctx),
        "player_line": line,
    }


def reporter_followup_copy(
    actor_name: str,
    reporter_name: str,
    outlet: str,
    frame: str = "",
) -> Tuple[str, str]:
    outlet_n = outlet or "the outlet"
    if frame == "trade_rumor":
        return (
            f"{reporter_name} answers {actor_name}: the rumor stays in print",
            f"{reporter_name} ({outlet_n}) declined to walk back the trade chatter. Teammates are telling {actor_name} to let it die.",
        )
    if frame == "leak":
        return (
            f"Room split after {actor_name}'s leak accusation",
            f"Veterans privately warned {actor_name} that going after {reporter_name} over a leak makes the dressing room smaller.",
        )
    return (
        f"{reporter_name} responds to {actor_name}'s scrum",
        f"{reporter_name} ({outlet_n}) said the questions were fair. {actor_name}'s teammates are treating it as a one-day story.",
    )


def build_data_story_trigger_context(
    stype: str,
    ctx: Dict[str, Any],
    evidence: Dict[str, Any],
    cause: str = "",
) -> Dict[str, Any]:
    scores: Dict[str, float] = {}
    thresholds: Dict[str, float] = {}
    gp = max(1, int(ctx.get("gp") or evidence.get("games_played") or 1))
    ppg = float(ctx.get("ppg") or evidence.get("points_per_game") or 0)
    exp_pts = float(ctx.get("exp_pts") or evidence.get("expected_points") or 0)
    exp_ppg = exp_pts / gp
    ovr = float(ctx.get("ovr") or evidence.get("overall") or 0)

    if stype == "star_underperforming":
        scores["production_ppg"] = ppg
        scores["expected_ppg"] = exp_ppg
        scores["overall"] = ovr
        scores["points_delta"] = float(evidence.get("points") or ctx.get("pts") or 0) - exp_pts
        thresholds["production_ppg"] = exp_ppg * 0.62
    elif stype == "rookie_breakout":
        scores["production_ppg"] = ppg
        scores["expected_ppg"] = exp_ppg
        scores["overall"] = ovr
        thresholds["production_ppg"] = max(0.55, exp_ppg * 1.45)
    elif stype in ("goalie_meltdown", "goalie_heater"):
        sv_n = normalize_save_pct(evidence.get("save_pct"), ctx.get("save_pct"), ctx.get("sv"))
        exp_n = normalize_save_pct(evidence.get("expected_save_pct"), ctx.get("expected_save_pct"), ctx.get("exp_sv"))
        if sv_n is not None:
            scores["save_pct"] = sv_n
        if exp_n is not None:
            scores["expected_save_pct"] = exp_n
    elif stype in ("losing_skid", "win_streak"):
        scores["streak"] = float(ctx.get("streak") or evidence.get("streak") or 0)
        thresholds["streak"] = 3.0
    elif stype in ("surprise_team", "contender_collapse", "playoff_race"):
        scores["team_points_pct"] = float(evidence.get("points_pct") or ctx.get("points_pct") or 0)

    cause_type = {
        "star_underperforming": "PLAYER_LOW_PRODUCTION",
        "rookie_breakout": "ROOKIE_BREAKOUT",
        "superstar_carrying": "SUPERSTAR_CARRY",
        "contract_pressure": "CONTRACT_DISPUTE",
        "goalie_meltdown": "GOALIE_BAD_FORM",
        "goalie_heater": "GOALIE_HEATER",
        "losing_skid": "LOSING_STREAK",
        "win_streak": "WINNING_STREAK",
    }.get(stype, stype.upper())

    return build_trigger_context(
        cause_type=cause_type,
        stype=stype,
        scores=scores,
        thresholds=thresholds,
        cause_detail=cause[:200] if cause else "",
    )


def pick_line_with_trigger(
    rng: random.Random,
    stype: str,
    ctx: Dict[str, Any],
    evidence: Optional[Dict[str, Any]] = None,
    *,
    body: bool = False,
    cause: str = "",
) -> Tuple[str, Dict[str, Any]]:
    text = compose_data_story_copy(stype, ctx, rng, body=body)
    trigger = build_data_story_trigger_context(stype, ctx, evidence or {}, cause)
    return text, trigger


# ---------------------------------------------------------------------------
# Life-event rule engine (replaces MINOR_*_LIFE_EVENTS catalogs)
# ---------------------------------------------------------------------------

def _partnered(life: Dict[str, Any]) -> bool:
    return str(life.get("relationship_status") or "single") not in ("single", "")


_LIFE_HEADLINES = {
    "family_stress_spillover": ("Things at home are hard for {name} right now, people close to him say",
                                "{name} has had a lot on his plate away from the rink",
                                "Teammates rallying around {name} through a tough stretch at home"),
    "sleep_recovery_hit": ("{name} has looked exhausted at morning skate",
                           "Running on fumes: {name} isn't sleeping, and it shows",
                           "Late nights and early flights are catching up with {name}"),
    "media_backlash": ("{name} is reading the comments, and it's getting to him",
                       "The online pile-on is getting under {name}'s skin",
                       "{name} deleted the app after the latest fan meltdown, friends say"),
    "relocation_family_strain": ("The move hasn't been easy on {name}'s family",
                                 "{name}'s family still hasn't settled into the new city",
                                 "Homesick? {name}'s family is struggling with the move"),
    "housing_instability": ("{name} is still living out of a hotel",
                            "{name}'s house hunt has turned into a saga",
                            "Moving boxes and short-term rentals: {name} still isn't settled"),
    "partner_friction": ("Trouble at home for {name}? Friends say things are tense",
                         "{name} has been noticeably quiet lately, and it isn't about hockey",
                         "People around {name} say his personal life is in a rough patch"),
    "financial_pinch": ("{name}'s side business has turned into a headache",
                        "That restaurant investment isn't going well for {name}",
                        "{name} got burned on an investment, people around him say"),
    "family_milestone": ("Big news at home has {name} walking on air",
                         "{name} is all smiles after some family news",
                         "Good things are happening off the ice for {name}"),
    "belonging_reset": ("{name} just bought a place, and he's telling everyone he's staying",
                        "{name} is falling for the city, friends say",
                        "Putting down roots: {name} is finally feeling at home"),
    "mentorship_click": ("A veteran took {name} under his wing, and it's working",
                         "Who's been mentoring {name}? The answer surprised people",
                         "{name}'s new mentor is a big reason for his turnaround"),
    "confidence_surge": ("{name} is walking with a swagger again",
                         "Something clicked for {name}, and teammates can tell",
                         "{name} is the loosest guy in the room right now"),
}


def _compose_life_headline(rule_id: str, entity: Dict[str, Any], fields: Dict[str, float], positive: bool) -> str:
    """Life beats read like what people actually say about a player, not a stat readout."""
    import zlib

    name = _name(entity)
    if rule_id == "community_lift":
        headline, _ = community_event_copy(name, str((entity.get("team_name") or entity.get("team") or "the club")), str(entity.get("player_id") or entity.get("id") or ""))
        return headline
    opts = _LIFE_HEADLINES.get(rule_id)
    if opts:
        seed = zlib.crc32(f"{name}|{rule_id}|{len((entity.get('life') or {}).get('minor_event_history') or [])}".encode("utf-8"))
        return opts[seed % len(opts)].format(name=name)
    if positive:
        return f"Good things are happening off the ice for {name}"
    return f"Something's bothering {name} away from the rink"


# How hard a life beat actually lands (storyline_engine applies these to the rule's
# base deltas and duration). The effect note quotes the applied numbers.
LIFE_EVENT_DRAMA = 1.6
LIFE_EVENT_DAYS_MULT = 1.35

_EFFECT_LABELS = {
    "morale": "morale",
    "focus": "focus",
    "confidence": "confidence",
    "energy": "energy",
    "belonging": "sense of belonging",
    "personal_stress": "stress",
    "media_stress": "media stress",
}


def life_effect_days(rule: Optional[Dict[str, Any]]) -> int:
    """How long the applied life-event modifier lasts (same formula storyline_engine applies)."""
    if not isinstance(rule, dict) or not rule.get("days"):
        return 0
    return max(3, int(round(int(rule.get("days") or 0) * LIFE_EVENT_DAYS_MULT)))


def life_effect_lines(rule: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Structured effects of a life beat, from the rule's real (applied) deltas.

    These used to be glued onto the prose ("Effect: morale +4.8, ..."); the story text now
    stays newspaper copy and the UI renders these as small stat lines."""
    if not isinstance(rule, dict):
        return []
    out: List[Dict[str, Any]] = []
    for key, val in (rule.get("profile") or {}).items():
        field = str(key).split(".")[-1]
        label = _EFFECT_LABELS.get(field)
        if label and abs(float(val)) >= 0.5:
            out.append({"key": field, "label": label, "value": round(float(val) * LIFE_EVENT_DRAMA, 1)})
    for key, val in (rule.get("attrs") or {}).items():
        if abs(float(val)) >= 0.1:
            out.append(
                {
                    "key": str(key),
                    "label": f"{str(key).replace('_', ' ')} rating",
                    "value": round(float(val) * LIFE_EVENT_DRAMA, 1),
                }
            )
    return out[:5]


def _effect_note(rule: Optional[Dict[str, Any]]) -> str:
    """Plain-text effect line ('Morale +4.8 · Focus -3.2 · 6 days') for receipts/tooltips.

    Not used in story prose any more; see ``life_effect_lines``."""
    lines = life_effect_lines(rule)
    if not lines:
        return ""
    parts = [f"{row['label'].capitalize()} {row['value']:+g}" for row in lines[:4]]
    days = life_effect_days(rule)
    if days:
        parts.append(f"{days} day{'s' if days != 1 else ''}")
    return " · ".join(parts)


def _compose_life_summary(
    rule_id: str,
    entity: Dict[str, Any],
    fields: Dict[str, float],
    positive: bool,
    rule: Optional[Dict[str, Any]] = None,
) -> str:
    """Newspaper copy: who, what happened, and how it is showing up at the rink.

    Numbers stay out of the prose (no "(home stability 37/100)" or "Effect: morale +4.8");
    the real deltas travel as ``effect_lines`` on the spec and the UI shows them as stat
    lines. The wording still follows the underlying readings (how severe it reads)."""
    name = _name(entity)
    first = name.split(" ")[0] if name else "He"
    stress = float(fields.get("personal_stress", 0) or 0)
    if rule_id == "family_stress_spillover":
        weight = "heavily" if stress >= 80 else "noticeably"
        return (
            f"{name} is dealing with something at home, and for a player who puts family first it is weighing "
            f"{weight} on him at the rink. Coaches say his focus has drifted in practice."
        )
    if rule_id == "sleep_recovery_hit":
        bad = float(fields.get("sleep_quality", 60) or 60) < 40
        return (
            f"{name} {'has barely been sleeping' if bad else 'has not been sleeping well'}, and the training "
            f"staff has flagged slower recovery between games. Expect them to manage his workload for a few days."
        )
    if rule_id == "media_backlash":
        return (
            f"Criticism online has gotten under {name}'s skin. People around the team say he has been reading "
            f"the noise, and for a player who runs hot that rarely ends quietly."
        )
    if rule_id == "relocation_family_strain":
        return (
            f"{first}'s family is still settling into the city, and the adjustment is taking a toll on him. "
            f"Teammates say he has been quieter than usual."
        )
    if rule_id == "housing_instability":
        severe = float(fields.get("home_stability", 60) or 60) < 35
        return (
            f"{name}'s living situation is {'a mess right now' if severe else 'unsettled'}, and it is adding "
            f"background stress between games. The club has offered to help him get settled."
        )
    if rule_id == "partner_friction":
        return f"{name} is going through a rough patch at home, and people in the room say it is carrying into his week."
    if rule_id == "financial_pinch":
        return (
            f"An unexpected expense is weighing on {name}. It is not a crisis, but those close to him say "
            f"it has been on his mind."
        )
    if rule_id == "homesick_signal":
        return f"{name} is homesick, and teammates have noticed he is quieter in the room and keeps to himself on the road."
    if rule_id == "community_lift":
        _, summary = community_event_copy(
            name,
            str((entity.get("team_name") or entity.get("team") or "the club")),
            str(entity.get("player_id") or entity.get("id") or ""),
        )
        return summary
    if rule_id == "family_milestone":
        return f"Good news at home has {name} in great spirits, and it is showing around the team."
    if rule_id == "belonging_reset":
        return f"{name}'s family has settled in, and he says he finally feels at home in the city."
    if rule_id == "mentorship_click":
        return f"A veteran in the room has taken {name} under his wing, and the coaches say it is showing in practice."
    if rule_id == "confidence_surge":
        return f"{name} is playing with real swagger after a big moment with the fans, and the coaches have noticed."
    if rule_id == "roots_in_city":
        return f"{name} has bought a home in the city, a sign he plans to stay a while."
    if positive:
        return f"Things are going well for {name} away from the rink, and it is showing in his mood around the team."
    return f"{name} has something on his mind away from the rink, and those around him say it is showing."


def _life_rule(
    rule_id: str,
    *,
    positive: bool,
    predicate: PredicateFn,
    weight: ScoreFn,
    profile: Dict[str, float],
    ovr: float,
    days: int,
    heat: int,
    mutation_id: str = "",
    requires_partnered: bool = False,
    requires_dependents: bool = False,
    requires_single: bool = False,
    attrs: Optional[Dict[str, float]] = None,
    character: float = 0.0,
    public_chance: float = 0.0,
    potential_chance: float = 0.0,
    potential: float = 0.0,
    leave: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "id": mutation_id or rule_id,
        "rule_id": rule_id,
        "positive": positive,
        "predicate": predicate,
        "weight": weight,
        "profile": profile,
        "ovr": ovr,
        "attrs": dict(attrs or {}),
        "days": days,
        "heat": heat,
        "character": character,
        "requires_partnered": requires_partnered,
        "requires_dependents": requires_dependents,
        "requires_single": requires_single,
        "public_chance": public_chance,
        "potential_chance": potential_chance,
        "potential": potential,
        "leave": leave,
    }


def _life_fields(entity: Dict[str, Any]) -> Dict[str, float]:
    state = _state(entity)
    life = _life(entity)
    p = _personality(entity)
    concerns = dict(entity.get("concerns") or {})
    contract = dict(concerns.get("contract") or {})
    winning = dict(concerns.get("winning") or {})
    return {
        "personal_stress": float(state.get("personal_stress", 25)),
        "media_stress": float(state.get("media_stress", 25)),
        "role_satisfaction": float(state.get("role_satisfaction", 60)),
        "character": float(p.get("character", 55)),
        "volatility": float(p.get("volatility", 40)),
        "family_orientation": float(p.get("family_orientation", 50)),
        "media_savvy": float(p.get("media_savvy", 50)),
        "money_focus": float(p.get("money_focus", 45)),
        "home_stability": float(life.get("home_stability", 65)),
        "sleep_quality": float(life.get("sleep_quality", 68)),
        "relocation_strain": float(life.get("relocation_strain", 15)),
        "community_connection": float(life.get("community_connection", 35)),
        "financial_stress": float(life.get("financial_stress", 10)),
        "contract_satisfaction": float(contract.get("satisfaction", 60)),
        "winning_satisfaction": float(winning.get("satisfaction", 55)),
        "belonging": float(state.get("belonging", 55)),
        "confidence": float(state.get("confidence", 55)),
        "energy": float(state.get("energy", 70)),
    }


def _build_life_event_rules() -> List[Dict[str, Any]]:
    def f(entity, life, state, p):
        return _life_fields(entity)

    return [
        _life_rule(
            "family_stress_spillover",
            positive=False,
            predicate=lambda e, life, state, p: (
                f(e, life, state, p)["personal_stress"] > 68 and f(e, life, state, p)["family_orientation"] > 55
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["personal_stress"] + f(e, life, state, p)["family_orientation"] * 0.35,
            profile={"state.personal_stress": 4.0, "state.focus": -2.5, "state.morale": -2.0},
            ovr=-0.55,
            days=6,
            heat=11,
            mutation_id="family_difficulty",
            requires_dependents=True,
        ),
        _life_rule(
            "sleep_recovery_hit",
            positive=False,
            predicate=lambda e, life, state, p: (
                f(e, life, state, p)["sleep_quality"] < 52 and f(e, life, state, p)["energy"] < 58
            ),
            weight=lambda e, life, state, p: (62 - f(e, life, state, p)["sleep_quality"]) + (58 - f(e, life, state, p)["energy"]),
            profile={"state.energy": -3.0, "state.focus": -2.0},
            ovr=-0.4,
            days=2,
            heat=7,
            mutation_id="poor_sleep",
            attrs={"stamina": -0.35},
        ),
        _life_rule(
            "media_backlash",
            positive=False,
            predicate=lambda e, life, state, p: (
                f(e, life, state, p)["media_stress"] > 58
                and f(e, life, state, p)["volatility"] > 52
                and f(e, life, state, p)["character"] < 62
            ),
            weight=lambda e, life, state, p: (
                f(e, life, state, p)["media_stress"] + f(e, life, state, p)["volatility"] * 0.4 + (62 - f(e, life, state, p)["character"]) * 0.5
            ),
            profile={"state.media_stress": 3.0, "state.confidence": -1.5},
            ovr=-0.35,
            days=5,
            heat=13,
            mutation_id="social_media_noise",
            character=-0.15,
            attrs={"discipline": -0.2},
        ),
        _life_rule(
            "relocation_family_strain",
            positive=False,
            predicate=lambda e, life, state, p: (
                f(e, life, state, p)["relocation_strain"] > 42 and int(life.get("dependents") or 0) > 0
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["relocation_strain"] + 20,
            profile={"state.personal_stress": 4.0, "state.belonging": -2.0},
            ovr=-0.5,
            days=9,
            heat=10,
            mutation_id="child_relocation",
            requires_dependents=True,
        ),
        _life_rule(
            "housing_instability",
            positive=False,
            predicate=lambda e, life, state, p: f(e, life, state, p)["home_stability"] < 48,
            weight=lambda e, life, state, p: 70 - f(e, life, state, p)["home_stability"],
            profile={"state.personal_stress": 2.0, "state.energy": -1.0},
            ovr=-0.25,
            days=4,
            heat=6,
            mutation_id="home_repairs",
        ),
        _life_rule(
            "partner_friction",
            positive=False,
            predicate=lambda e, life, state, p: (
                _partnered(life) and f(e, life, state, p)["personal_stress"] > 60 and f(e, life, state, p)["home_stability"] < 55
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["personal_stress"] + (55 - f(e, life, state, p)["home_stability"]),
            profile={"state.morale": -2.0, "state.personal_stress": 3.0},
            ovr=-0.35,
            days=4,
            heat=9,
            mutation_id="partner_argument",
            requires_partnered=True,
        ),
        _life_rule(
            "financial_pinch",
            positive=False,
            predicate=lambda e, life, state, p: (
                f(e, life, state, p)["financial_stress"] > 38 or (
                    f(e, life, state, p)["money_focus"] > 62 and f(e, life, state, p)["contract_satisfaction"] < 45
                )
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["financial_stress"] + max(0, f(e, life, state, p)["money_focus"] - 55),
            profile={"state.personal_stress": 2.0, "state.morale": -1.0},
            ovr=-0.2,
            days=5,
            heat=5,
            mutation_id="unexpected_expense",
        ),
        _life_rule(
            "homesick_signal",
            positive=False,
            predicate=lambda e, life, state, p: (
                not _partnered(life) and f(e, life, state, p)["relocation_strain"] > 36 and f(e, life, state, p)["belonging"] < 50
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["relocation_strain"] + (50 - f(e, life, state, p)["belonging"]),
            profile={"state.morale": -2.5, "state.belonging": -2.0},
            ovr=-0.4,
            days=7,
            heat=10,
            mutation_id="homesick",
            requires_single=True,
        ),
        _life_rule(
            "community_lift",
            positive=True,
            predicate=lambda e, life, state, p: (
                f(e, life, state, p)["community_connection"] > 58 and f(e, life, state, p)["character"] > 55
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["community_connection"] + f(e, life, state, p)["character"] * 0.3,
            profile={"state.morale": 3.0, "state.belonging": 4.0, "state.confidence": 1.0},
            ovr=0.25,
            days=7,
            heat=22,
            mutation_id="charity_success",
            character=0.5,
            public_chance=0.28,
        ),
        _life_rule(
            "family_milestone",
            positive=True,
            predicate=lambda e, life, state, p: (
                _partnered(life) and f(e, life, state, p)["personal_stress"] < 42 and f(e, life, state, p)["family_orientation"] > 58
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["family_orientation"] + (42 - f(e, life, state, p)["personal_stress"]),
            profile={"state.morale": 4.0, "state.belonging": 2.0, "state.personal_stress": -2.0},
            ovr=0.35,
            days=8,
            heat=18,
            mutation_id="pregnancy_news",
            requires_partnered=True,
            public_chance=0.45,
            potential_chance=0.12,
            potential=0.15,
        ),
        _life_rule(
            "belonging_reset",
            positive=True,
            predicate=lambda e, life, state, p: (
                f(e, life, state, p)["home_stability"] > 68 and f(e, life, state, p)["relocation_strain"] < 28
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["home_stability"] - f(e, life, state, p)["relocation_strain"],
            profile={"state.belonging": 4.0, "state.personal_stress": -3.0, "state.focus": 1.5},
            ovr=0.3,
            days=10,
            heat=12,
            mutation_id="family_settles",
            character=0.2,
            potential_chance=0.15,
            potential=0.2,
        ),
        _life_rule(
            "confidence_surge",
            positive=True,
            predicate=lambda e, life, state, p: (
                f(e, life, state, p)["confidence"] > 68 and f(e, life, state, p)["winning_satisfaction"] > 60
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["confidence"] + f(e, life, state, p)["winning_satisfaction"] * 0.25,
            profile={"state.confidence": 2.0, "state.morale": 2.0},
            ovr=0.2,
            days=4,
            heat=10,
            mutation_id="fan_moment",
            public_chance=0.35,
        ),
        _life_rule(
            "roots_in_city",
            positive=True,
            predicate=lambda e, life, state, p: (
                f(e, life, state, p)["belonging"] > 62 and not bool(life.get("home_owned"))
            ),
            weight=lambda e, life, state, p: f(e, life, state, p)["belonging"],
            profile={"state.belonging": 4.0, "state.personal_stress": -2.0},
            ovr=0.25,
            days=10,
            heat=16,
            mutation_id="buys_home",
            character=0.25,
            public_chance=0.35,
        ),
        _life_rule(
            "mentorship_click",
            positive=True,
            predicate=lambda e, life, state, p: (
                int(e.get("age", 30) or 30) <= 24 and f(e, life, state, p)["confidence"] < 52 and "mentor" in _tags(e)
            ),
            weight=lambda e, life, state, p: (52 - f(e, life, state, p)["confidence"]) + 20,
            profile={"state.confidence": 2.0, "state.focus": 2.0},
            ovr=0.25,
            days=6,
            heat=10,
            mutation_id="mentor_connection",
            character=0.2,
            attrs={"offensive_awareness": 0.25},
            potential_chance=0.2,
            potential=0.3,
        ),
    ]


_LIFE_EVENT_RULES: List[Dict[str, Any]] = _build_life_event_rules()


def life_event_allowed(entity: Dict[str, Any], spec: Dict[str, Any]) -> bool:
    life = _life(entity)
    relationship = str(life.get("relationship_status") or "single")
    dependents = int(life.get("dependents", 0) or 0)
    if spec.get("requires_partnered") and relationship == "single":
        return False
    if spec.get("requires_dependents") and dependents <= 0:
        return False
    if spec.get("requires_single") and relationship != "single":
        return False
    return True


def evaluate_life_event_rules(
    entity: Dict[str, Any],
    rng: random.Random,
    *,
    positive: bool,
) -> Optional[Dict[str, Any]]:
    """Return the highest-weight matching life-event spec with procedural copy attached."""
    life = _life(entity)
    state = _state(entity)
    p = _personality(entity)
    fields = _life_fields(entity)
    matches: List[Tuple[float, Dict[str, Any]]] = []
    for rule in _LIFE_EVENT_RULES:
        if bool(rule.get("positive")) != bool(positive):
            continue
        if not life_event_allowed(entity, rule):
            continue
        try:
            if not rule["predicate"](entity, life, state, p):
                continue
        except (TypeError, ValueError, KeyError):
            continue
        try:
            weight = float(rule["weight"](entity, life, state, p))
        except (TypeError, ValueError, KeyError):
            weight = 1.0
        matches.append((weight, rule))
    if not matches:
        return None
    matches.sort(key=lambda row: -row[0])
    top_weight = matches[0][0]
    band = [row for row in matches if row[0] >= top_weight - 8]
    rule = rng.choice(band)[1]
    rule_id = str(rule.get("rule_id") or rule.get("id"))
    headline = _compose_life_headline(rule_id, entity, fields, positive)
    summary = _compose_life_summary(rule_id, entity, fields, positive, rule)
    trigger = build_trigger_context(
        cause_type="POSITIVE_LIFE_EVENT" if positive else "MINOR_LIFE_EVENT",
        rule_id=rule_id,
        scores={k: fields[k] for k in fields if k in rule.get("profile", {}) or k in ("personal_stress", "character", "volatility", "family_orientation", "media_stress", "home_stability")},
        thresholds={},
        tags=_tags(entity),
    )
    spec = {k: v for k, v in rule.items() if k not in ("predicate", "weight", "rule_id")}
    spec["headline"] = headline
    spec["summary"] = summary
    spec["effect_lines"] = life_effect_lines(rule)
    spec["effect_days"] = life_effect_days(rule)
    spec["effect_summary"] = _effect_note(rule)
    spec["trigger_context"] = trigger
    return spec


def build_interaction_trigger_context(
    *,
    kind: str,
    actor: Dict[str, Any],
    target: Optional[Dict[str, Any]] = None,
    score: float = 0.0,
    reporter_name: str = "",
    room_tension: float = 0.0,
    rel_tension: float = 0.0,
) -> Dict[str, Any]:
    state = _state(actor)
    p = _personality(actor)
    scores: Dict[str, float] = {
        "character": float(p.get("character", 55)),
        "volatility": float(p.get("volatility", 40)),
        "personal_stress": float(state.get("personal_stress", 25)),
        "role_satisfaction": float(state.get("role_satisfaction", 60)),
        "media_stress": float(state.get("media_stress", 25)),
        "candidate_score": float(score),
    }
    thresholds: Dict[str, float] = {}
    if kind in ("reporter_confrontation", "reporter_altercation"):
        thresholds["media_stress"] = 58.0
        thresholds["volatility"] = 52.0
        thresholds["character"] = 62.0
    if kind in ("blame_game", "teammate_fight"):
        scores["tension"] = float(rel_tension or room_tension)
        thresholds["tension"] = 68.0
        thresholds["character"] = 50.0
    if kind == "role_frustration" or kind.startswith("request_"):
        thresholds["role_satisfaction"] = 45.0
    if kind == "personal_check_in":
        thresholds["personal_stress"] = 65.0
    cause_type = {
        "reporter_altercation": "PLAYER_REPORTER_ALTERCATION",
        "reporter_confrontation": "PLAYER_REPORTER_CONFRONTATION",
        "teammate_fight": "TEAMMATE_FIGHT",
        "blame_game": "TEAMMATE_CONFLICT",
        "unheralded_leader": "HIGH_CHARACTER_IMPACT",
    }.get(kind, "PLAYER_INTERACTION")
    return build_trigger_context(
        cause_type=cause_type,
        kind=kind,
        scores=scores,
        thresholds=thresholds,
        tags=_tags(actor),
        reporter=reporter_name,
    )
