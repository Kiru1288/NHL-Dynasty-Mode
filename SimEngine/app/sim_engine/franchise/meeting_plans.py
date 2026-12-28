"""Meeting topics that become a plan the sim actually runs.

A plan starts in a GM meeting (yours or a CPU club's: same topics, same rules). It costs
something while it runs, and when it ends it can work, fall flat or backfire. The odds come
from the player: how coachable and professional he is, how he took the meeting, his age.

* Running plans live in ``player.gm_programs["plan"]`` (one at a time) and move one step per
  team game (``tick`` from ``player_directives.tick_programs``).
* Gains are real rating changes. All gains a player gets from plans in one season share one
  budget (``SEASON_OVR_BUDGET``), and each topic can be used once a season, so talking to a
  player over and over is not a way to raise him.
* Short-term costs and boosts use the normal overall modifiers, so they show up as the small
  number beside his overall, with the reason in his file.
"""
from __future__ import annotations

import hashlib
import random
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

SEASON_OVR_BUDGET = 1.6
CAUSE = "MEETING_PLAN"


class Choice(NamedTuple):
    id: str
    label: str
    detail: str
    say: str
    reply: str
    approach: str
    games: int = 0                      # 0 = settled on the spot
    difficulty: float = 0.0             # taken off the chance it works
    ovr: float = 0.0                    # overall gained if it works
    keys: Tuple[str, ...] = ()          # rating groups the gain goes to ("weak"/"best" are picked per player)
    mods: Dict[str, float] = {}         # per-game sim modifiers while it runs
    drain: float = 0.0                  # tiredness per game while it runs
    cost: int = 0                       # overall while it runs
    state: Dict[str, float] = {}        # felt right after the meeting
    win: Dict[str, float] = {}          # extra state / personality change if it works
    lose: Dict[str, float] = {}         # if it backfires


class Topic(NamedTuple):
    category: str
    title: str
    gm: str
    player: str
    when: Callable[[Dict[str, Any]], bool]
    choices: Tuple[Choice, ...]


# ----------------------------------------------------------------- helpers
def _rng(*parts: Any) -> random.Random:
    return random.Random(int(hashlib.md5("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12], 16))


def _f(v: Any, d: float = 50.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return d


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _ovr(p: Any) -> float:
    try:
        v = p.ovr() if callable(getattr(p, "ovr", None)) else getattr(p, "ovr", 0)
        v = float(v or 0)
    except Exception:
        return 0.0
    return v * 99.0 if v <= 1.5 else v


def _avg(p: Any, prefix: str) -> float:
    vals = [float(v) for k, v in (getattr(p, "ratings", None) or {}).items()
            if str(k).startswith(prefix) and isinstance(v, (int, float)) and float(v) > 1.5]
    return sum(vals) / len(vals) if vals else 50.0


GROUP_LABEL = {
    "off_": "scoring", "def_": "defending", "pm_": "playmaking", "skg_": "skating",
    "phy_": "strength", "iqm_": "hockey sense", "pc_": "puck control", "g_": "goaltending",
    "def_faceoffs": "faceoffs", "def_shot_blocking": "shot blocking",
    "iqm_discipline": "discipline", "iqm_composure": "composure", "iqm_consistency": "consistency",
    "per_media_handling": "handling the media",
}
_SKATER_GROUPS = ("off_", "def_", "pm_", "skg_", "phy_", "iqm_")


def _ranked_groups(p: Any, goalie: bool) -> List[str]:
    """Rating groups from weakest to strongest."""
    return ["g_"] if goalie else sorted(_SKATER_GROUPS, key=lambda g: _avg(p, g))


def _groups_for(p: Any, keys: Sequence[str], goalie: bool) -> Tuple[str, ...]:
    ranked = _ranked_groups(p, goalie)
    out: List[str] = []
    for k in keys:
        if k == "weak":
            out.append(ranked[0])
        elif k == "best":
            out.append(ranked[-1])
        elif k == "all":
            out.extend(ranked)
        else:
            out.append(k)
    return tuple(dict.fromkeys(out))


def _season(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 0) or 0)


def _day(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or 0)


def _entity(session: Any, pid: str) -> Dict[str, Any]:
    e = (getattr(session, "universe_players", None) or {}).get(str(pid))
    return e if isinstance(e, dict) else {}


def _book(p: Any) -> Dict[str, Any]:
    raw = getattr(p, "gm_programs", None) if p is not None else None
    return dict(raw) if isinstance(raw, dict) else {}


def _save_book(p: Any, book: Dict[str, Any]) -> None:
    try:
        p.gm_programs = book
    except Exception:
        pass


def _season_row(entity: Dict[str, Any], season: int) -> Dict[str, Any]:
    row = entity.get("meeting_plan_season")
    if not isinstance(row, dict) or int(row.get("season") or 0) != season:
        row = {"season": season, "used": [], "gained": 0.0}
        entity["meeting_plan_season"] = row
    return row


def _team_of(session: Any, ctx: Dict[str, Any]) -> Any:
    tid = str((ctx.get("entity") or {}).get("team_id") or "")
    return (getattr(session, "team_by_id", None) or {}).get(tid)


def raise_ratings(p: Any, keys: Sequence[str], target_ovr: float, max_shift: float = 6.0) -> float:
    """Move the given rating groups until his overall has moved by about ``target_ovr``."""
    from app.sim_engine.franchise.player_directives import _nudge  # noqa: WPS433

    if p is None or not target_ovr or not keys:
        return 0.0
    before = _ovr(p)
    step = 1.0 if target_ovr > 0 else -1.0
    _nudge(p, keys, step)
    per = abs(_ovr(p) - before)
    if per < 0.004:  # single ratings barely move the overall: the rating itself is the gain
        extra = min(max_shift, abs(target_ovr) * 6.0) - 1.0
    else:
        extra = min(max_shift, abs(target_ovr) / per) - 1.0
    _nudge(p, keys, step * extra)
    cache = getattr(p, "_gm_runtime_cache", None)
    if isinstance(cache, dict):
        cache.clear()
    return round(_ovr(p) - before, 2)


def _short_term(p: Any, amount: int, games: int, reason: str, sid: str) -> None:
    from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier  # noqa: WPS433

    apply_temporary_ovr_modifier(p, source="meeting", amount=int(amount), reason=reason,
                                 duration_games=int(games), storyline_id=sid, cause_type=CAUSE)


def _feel(session: Any, pid: str, changes: Dict[str, float], mult: float = 1.0) -> None:
    """State changes ("state.x"), personality ("personality.x") and home life ("life.x")."""
    if not changes:
        return
    from app.sim_engine.franchise import storyline_engine as se  # noqa: WPS433

    ent = _entity(session, pid)
    if not ent:
        return
    for key, delta in changes.items():
        se._u_apply_profile_delta(ent, key if "." in key else f"state.{key}", float(delta) * mult)
    state = ent.get("state") or {}
    se._u_push_morale_to_player(session, pid, _f(state.get("morale"), 55))
    se._u_push_confidence_to_player(session, pid, _f(state.get("confidence"), 55))
    se._sync_gm_trust_scales(session, pid)


def _tire(p: Any, amount: float) -> None:
    from app.sim_engine.world.fatigue import get_fatigue, set_fatigue  # noqa: WPS433

    set_fatigue(p, get_fatigue(p) + amount)


# ----------------------------------------------------------------- situation
def _stats(session: Any, pid: str) -> Dict[str, Any]:
    row = (getattr(session, "player_season_stats", None) or {}).get(str(pid))
    return row if isinstance(row, dict) else {}


def _mentor_for(team: Any, ctx: Dict[str, Any], session: Any) -> Any:
    best, best_v = None, 55.0
    for q in list(getattr(team, "roster", None) or []):
        qid = str(getattr(q, "id", "") or "")
        e = _entity(session, qid)
        if qid == str(ctx.get("player_id")) or _f(e.get("age"), 0) < 28:
            continue
        pers = e.get("personality") or {}
        v = 0.6 * _f(pers.get("leadership")) + 0.4 * _f(pers.get("professionalism"))
        if v > best_v:
            best, best_v = q, v
    return best


def _linemate_for(team: Any, p: Any) -> Any:
    """The teammate he shares the most ice with."""
    games = getattr(p, "chemistry_games", None)
    if not isinstance(games, dict):
        return None
    mates = {str(getattr(q, "id", "") or ""): q for q in list(getattr(team, "roster", None) or [])}
    for qid, n in sorted(games.items(), key=lambda kv: -_f(kv[1], 0)):
        q = mates.get(str(qid))
        if q is not None and _f(n, 0) >= 1 and _position(q) != "G":
            return q
    return None


def _position(p: Any) -> str:
    pos = getattr(p, "position", None)
    return str(getattr(pos, "value", pos) or "").upper()


def _points_pct(session: Any, team_id: str) -> Optional[float]:
    from app.sim_engine.franchise import storyline_engine as se  # noqa: WPS433

    w, l, o, _ = se._team_record(session, team_id)
    gp = w + l + o
    return (2 * w + o) / (2.0 * gp) if gp >= 8 else None


def _deadline_in(session: Any) -> Optional[int]:
    cached = getattr(session, "_trade_deadline_idx_cache", None)
    if isinstance(cached, tuple) and len(cached) > 1 and cached[1] is not None:
        return int(cached[1]) - _day(session)
    return None


def situation(session: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """The facts the topics are offered on."""
    p, ent = ctx.get("player"), ctx.get("entity") or {}
    team = _team_of(session, ctx)
    st = _stats(session, ctx.get("player_id"))
    gp = int(st.get("gp") or 0)
    talk = (getattr(session, "meeting_team_talks", None) or {}).get(str(ent.get("team_id") or ""))
    talk_ready = not (isinstance(talk, list) and talk[0] == _season(session) and 0 <= _day(session) - int(talk[1]) < 21)
    acquired = getattr(p, "last_acquired_day", None)
    from app.sim_engine.world.fatigue import get_fatigue  # noqa: WPS433

    return {
        **ctx,
        "phase": str(getattr(session, "phase", "") or ""),
        "gp": gp,
        "pim_pg": _f(st.get("pim"), 0) / gp if gp else 0.0,
        "energy": _f((ctx.get("state") or {}).get("energy"), 70),
        "fatigue": get_fatigue(p) if p is not None else 0.0,
        "injury_games": int(getattr(p, "_world_injury_games_remaining", 0) or 0),
        "new_here": acquired is not None and 0 <= _day(session) - int(_f(acquired, -999)) <= 40,
        "pos": _position(p),
        "pts_pct": _points_pct(session, str(ent.get("team_id") or "")),
        "deadline_in": _deadline_in(session),
        "mentor": _mentor_for(team, ctx, session) if ctx.get("on_nhl") and _f(ctx.get("age"), 30) <= 23 else None,
        "linemate": _linemate_for(team, p) if ctx.get("on_nhl") and not ctx.get("is_goalie") else None,
        "talk_ready": talk_ready,
        "career_gp": int(_f(getattr(p, "career_games_played", None) or (ctx.get("entity") or {}).get("career_gp"), 0)),
        "budget": SEASON_OVR_BUDGET - _f(_season_row(ent, _season(session)).get("gained"), 0) if ent else 0.0,
    }


def _regular(c: Dict[str, Any]) -> bool:
    return c["phase"] == "regular"


def _healthy_nhl(c: Dict[str, Any]) -> bool:
    return bool(c.get("on_nhl")) and not c["injury_games"] and c["phase"] in ("regular", "preseason", "playoffs", "playoff_ready")


def _trait(c: Dict[str, Any], key: str, d: float = 50.0) -> float:
    return _f((c.get("personality") or {}).get(key), d)


def _mind(c: Dict[str, Any], key: str, d: float = 50.0) -> float:
    return _f((c.get("state") or {}).get(key), d)


# ----------------------------------------------------------------- topics
TOPICS: Dict[str, Topic] = {
    # --- getting better ---
    "plan_raise_overall": Topic(
        "development", "Make a plan to raise his overall",
        "I think there's another level in your game. I want to build a plan to get you there.",
        "I'm listening. What would that look like?",
        lambda c: (c["on_nhl"] or c["on_ahl"]) and not c["injury_games"] and _f(c["age"]) <= 32 and c["phase"] in ("regular", "preseason"),
        (Choice("weak", "Fix his weakest area", "30 games. If it works: about +1 overall, all in his weakest area. If not: his confidence drops.",
                "We're going after the weakest part of your game. Every practice, for the next thirty games.",
                "That's the part I hate working on. How will we know it's working?", "firm",
                games=30, difficulty=0.10, ovr=0.9, keys=("weak",), drain=1.0, state={"focus": 2}, lose={"confidence": -7, "morale": -3}),
         Choice("best", "Sharpen his best skill", "24 games. Better odds, smaller gain: about +0.5 overall.",
                "You already do one thing better than most. Let's make it the best in the league.",
                "I like that. Do I get the ice time to use it?", "support",
                games=24, difficulty=-0.05, ovr=0.5, keys=("best",), drain=0.6, state={"confidence": 2}, lose={"confidence": -4}),
         Choice("all", "Push everything at once", "40 games of heavy work. Big upside, long odds, and he'll play tired: -1 overall while it runs.",
                "I want all of it. Skating, details, the gym. Forty hard games.",
                "All of it, while we're playing? What happens when my legs go?", "firm",
                games=40, difficulty=0.24, ovr=1.4, keys=("all",), drain=1.8, cost=-1, lose={"confidence": -8, "morale": -5, "energy": -8}))),
    "plan_faceoffs": Topic(
        "development", "Work on his faceoffs",
        "I want you starting with the puck more often. Let's talk about your draws.",
        "Some nights I feel it, some nights I'm guessing.",
        lambda c: c["pos"] == "C" and _healthy_nhl(c),
        (Choice("reps", "Extra draws after practice", "15 games. If it works: a clear jump in faceoffs. A little tiring.",
                "Twenty extra draws after every practice, against our best guys.", "Who's taking them against me?", "honest",
                games=15, ovr=0.7, keys=("def_faceoffs",), drain=0.6, state={"focus": 2}, lose={"confidence": -2}),
         Choice("film", "Study the other centres", "15 games. Smaller gain, no wear on his legs.",
                "Watch every centre we play. Learn what they do on their strong side.", "I can do that on the plane. Is that enough on its own?", "honest",
                games=15, difficulty=-0.08, ovr=0.4, keys=("def_faceoffs",), state={"focus": 1}))),
    "plan_shot_blocking": Topic(
        "development", "Ask him to block more shots",
        "I need more guys willing to get in front of pucks. I want you to be one of them.",
        "I'll do it. It hurts, but I'll do it.",
        lambda c: _healthy_nhl(c) and not c["is_goalie"] and (c["pos"] in ("D", "LD", "RD") or bool(c.get("pk_unit"))),
        (Choice("every", "Every shot, every night", "20 games. Better defending now, but he could end up banged up (-2 overall for a few games).",
                "If it's going to the net, I want you in front of it.", "And when I can't close my hand the next morning?", "firm",
                games=20, ovr=0.8, keys=("def_shot_blocking",), mods={"defensive_effort": 0.10}, drain=1.2, state={"focus": 2}, lose={"_banged_up": 1}),
         Choice("smart", "Pick his spots", "20 games. Smaller gain, much safer.",
                "Penalty kill and late leads. The rest of the time, take the lane and let the goalie see it.", "So you trust me to read it?", "support",
                games=20, difficulty=-0.12, ovr=0.4, keys=("def_shot_blocking",), mods={"defensive_effort": 0.04}, state={"gm_trust": 1}))),
    "plan_discipline": Topic(
        "performance", "Cut down his penalties",
        "We're killing too many of your penalties. That has to change.",
        "Half of those are soft calls. But I hear you.",
        lambda c: _healthy_nhl(c) and not c["is_goalie"] and ((c["gp"] >= 10 and c["pim_pg"] >= 0.8) or _trait(c, "volatility") >= 66),
        (Choice("smart", "Stay hard, lose the stick fouls", "20 games. Fewer penalties, slightly fewer hits.",
                "Keep the edge. Lose the hooks and the slashes.", "What about when a guy takes a run at one of ours?", "honest",
                games=20, ovr=0.6, keys=("iqm_discipline",), mods={"penalty_risk": -0.18, "physical_play": -0.05}, win={"personality.volatility": -4}),
         Choice("zero", "Next one, you sit", "20 games. Far fewer penalties, but he plays softer and resents it.",
                "Next bad one, you watch from upstairs.", "So I'm supposed to play scared?", "firm",
                games=20, difficulty=0.06, ovr=0.8, keys=("iqm_discipline",), mods={"penalty_risk": -0.32, "physical_play": -0.20},
                state={"morale": -4, "gm_trust": -2}, win={"personality.volatility": -6}, lose={"morale": -4, "gm_trust": -4}))),
    "plan_mental": Topic(
        "development", "Set him up with a mental skills coach",
        "Your hands are fine. I think this is about what's going on between your ears.",
        "I lie awake replaying shifts. So yeah, probably.",
        lambda c: (c["on_nhl"] or c["on_ahl"]) and _mind(c, "confidence", 55) <= 48,
        (Choice("coach", "Weekly sessions", "15 games. If it works: more composure and his confidence comes back.",
                "She's worked with a lot of players. One hour a week, just you two.", "Does the coach get told what I say in there?", "support",
                games=15, difficulty=-0.05, ovr=0.8, keys=("iqm_composure", "iqm_consistency"), state={"personal_stress": -3}, win={"confidence": 12}, lose={"confidence": -3}),
         Choice("push", "Tell him to snap out of it", "Settled now. Works on tough, proud players. It can crush the others.",
                "Everybody goes through it. The good ones decide it's over.", "Just like that, huh?", "firm", difficulty=0.10,
                win={"confidence": 9, "focus": 3}, lose={"confidence": -9, "gm_trust": -5}))),
    "plan_new_position": Topic(
        "development", "Teach him a new position",
        "I want to talk about moving you. Same game, different spot on the ice.",
        "I've played there my whole life. Why move me?",
        lambda c: _healthy_nhl(c) and _regular(c) and c["pos"] in ("C", "LW", "RW") and _f(c["age"]) <= 30,
        (Choice("learn", "Learn it in games", "20 games at -1 overall while he learns. If it takes, he switches for good: centres to the wing, wingers to centre.",
                "We'll live with the mistakes. Twenty games and it'll feel normal.", "And if it doesn't feel normal?", "honest",
                games=20, difficulty=0.08, cost=-1, state={"focus": 2}, win={"_new_position": 1, "confidence": 4}, lose={"confidence": -6, "gm_trust": -3}),
         Choice("slow", "Learn it in practice first", "32 games, no drop in his play. Slower and less likely to stick.",
                "Practice only until you tell me you're ready.", "Good. I don't want to learn it on national TV.", "support",
                games=32, difficulty=0.18, drain=0.5, win={"_new_position": 1, "confidence": 3}, lose={"confidence": -2}))),
    "plan_offseason": Topic(
        "development", "Plan his summer training",
        "Before you head home, let's agree on your summer.",
        "I usually take a month off, then get going. What did you have in mind?",
        lambda c: c["phase"] not in ("regular", "preseason", "playoffs", "playoff_ready", ""),
        (Choice("skate", "Skating and skills camp", "Shows five games into next season. If it works: about +0.8 overall in skating and puck skills.",
                "Six weeks with the skating coach. We'll cover it.", "Six weeks. Can my family come?", "honest",
                games=5, ovr=0.8, keys=("skg_", "pc_"), state={"focus": 2}, lose={"confidence": -3}),
         Choice("gym", "Get stronger", "Shows five games into next season. If it works: a clear jump in strength. If not: he starts the year heavy (-1).",
                "I want ten pounds on you by camp. Good ones.", "Ten pounds and I still have to skate with it?", "firm",
                games=5, difficulty=0.05, ovr=0.7, keys=("phy_",), lose={"_heavy": 1}),
         Choice("rest", "Rest and heal", "No rating gain. He comes back fresh and happier.",
                "Put the skates away. Come back missing it.", "You're serious? Nobody's ever told me that.", "support",
                state={"energy": 18, "personal_stress": -10, "morale": 4, "gm_trust": 2}))),
    "plan_camp_battle": Topic(
        "role", "Talk about winning a job in camp",
        "There are fewer spots than players. I want to talk about yours.",
        "I came here to take somebody's job.",
        lambda c: c["phase"] == "preseason" and _f(c["age"]) <= 27 and not c["injury_games"],
        (Choice("open", "The job is open", "Settled now. If he rises to it: +1 overall for his first 8 games. If he presses: -1.",
                "It's open. Best camp wins it, and I don't care who has the contract.", "Then don't put me on the bus after two games.", "honest",
                win={"_form": 1, "confidence": 5}, lose={"_form": -1, "confidence": -6}),
         Choice("calm", "Take the pressure off", "Safe. He settles in, nothing more.",
                "Nobody makes this team in one night. Play your game.", "Okay. That helps, honestly.", "support",
                state={"personal_stress": -5, "confidence": 2}))),
    # --- workload and health ---
    "plan_rest": Topic(
        "performance", "Ease his workload",
        "You look tired. I'd rather deal with it now than in March.",
        "I'm fine. Everybody's tired.",
        lambda c: _healthy_nhl(c) and c["phase"] != "preseason" and (c["energy"] <= 46 or c["fatigue"] >= 12 or _f(c["age"]) >= 33),
        (Choice("practice", "Skip practices for a while", "8 games. He recovers fast, but his timing can slip (-1 for 3 games).",
                "No practice until I say so. Treatment, bike, home.", "The guys will think I'm hurt. What do I tell them?", "support",
                games=8, difficulty=-0.15, drain=-3.5, state={"energy": 6, "gm_trust": 2}, win={"energy": 10}, lose={"_rusty": 1}),
         Choice("simple", "Shorter, simpler shifts", "8 games. Recovers a little. He's involved in less offence.",
                "Thirty-five seconds and off. Keep it simple for a couple of weeks.", "Short shifts. So somebody else gets my chances?", "honest",
                games=8, difficulty=-0.2, drain=-2.0, mods={"shot_involvement": -0.08, "assist_involvement": -0.06}, state={"energy": 4, "morale": -2}, win={"energy": 7}),
         Choice("push", "Tell him to push through", "He keeps his role. The strain can cost him (-1 for 6 games).",
                "Everyone's sore. We need you out there.", "Yeah. I figured you'd say that.", "firm",
                difficulty=0.12, state={"energy": -4}, win={"focus": 5}, lose={"_worn": 1, "gm_trust": -4}))),
    "plan_play_hurt": Topic(
        "performance", "Talk about his return from injury",
        "Tell me straight. How far away are you?",
        "I could go tomorrow if you needed me. It wouldn't be pretty.",
        lambda c: bool(c["on_nhl"] or c["injury_games"]) and 1 <= c["injury_games"] <= 8 and c["phase"] in ("regular", "playoffs"),
        (Choice("now", "Play through it", "Back right away at -3 overall. A real chance he aggravates it and misses longer.",
                "Then I need you. We'll manage it game by game.", "Tape me up. Who do I tell if it gets worse?", "firm",
                games=4, difficulty=0.12, cost=-3, state={"gm_trust": -1, "personal_stress": 4}, win={"morale": 3}, lose={"_reinjured": 1, "gm_trust": -6}),
         Choice("wait", "Wait until he's right", "Two more games out. He returns healthy and trusts you more.",
                "No. You come back when it's healed, not before.", "You'd be the first GM to say that to me.", "support",
                state={"gm_trust": 6, "personal_stress": -4}, win={"_longer_out": 1}, lose={"_longer_out": 1}))),
    # --- fitting in ---
    "plan_settle_in": Topic(
        "personal", "Help him settle in after the move",
        "New city, new room. How are you really doing?",
        "I've got two suitcases and a hotel room. It's a lot.",
        lambda c: bool(c["new_here"]) and bool(c["on_nhl"] or c["on_ahl"]),
        (Choice("home", "Sort out his home life first", "Moving stress drops a lot and he feels at home sooner.",
                "Take two days. We'll find you a place and get your family here.", "Two days off, right after the trade? You're sure?", "support",
                state={"life.relocation_strain": -28, "life.home_stability": 10, "belonging": 8, "personal_stress": -8, "focus": -2}),
         Choice("hockey", "Throw him straight in", "Builds chemistry with his linemate fast. Home stays unsettled.",
                "Best way to feel like you belong is to play. You're in tonight.", "Good. I'd rather be at the rink than the hotel.", "honest",
                state={"confidence": 3, "personal_stress": 4}, win={"_chem": 12, "belonging": 4}, lose={"_chem": 5, "personal_stress": 4}))),
    "plan_rookie": Topic(
        "development", "Guide him through his first seasons",
        "First years in this league are hard. I want to talk about how we handle yours.",
        "Everything's faster. I think I'm getting it.",
        lambda c: _healthy_nhl(c) and _f(c["age"]) <= 21 and _regular(c),
        (Choice("shelter", "Protect him", "25 games. Small, likely gain (about +0.3 overall). He may feel held back.",
                "Easier matchups for now. No one's asking you to carry us.", "I didn't get here by playing easy minutes.", "support",
                games=25, difficulty=-0.15, ovr=0.35, keys=("iqm_", "def_"), state={"personal_stress": -4, "morale": -1}),
         Choice("mistakes", "Let him learn from mistakes", "25 games. Bigger gain (about +0.8) if he handles it. A bad stretch can shake him.",
                "You're going to get beat some nights. You're going right back out there.", "Even in the third, when it's close?", "honest",
                games=25, difficulty=0.10, ovr=0.8, keys=("iqm_", "off_", "def_"), state={"confidence": 2}, lose={"confidence": -10, "_form": -1}))),
    "plan_mentor": Topic(
        "team", "Pair him with a veteran",
        "I want you to spend your time with {mentor}. Watch how a pro does it.",
        "He's been great to me already. What do you want me to learn?",
        lambda c: c.get("mentor") is not None and _regular(c),
        (Choice("roommates", "Everything together", "30 games. If they click: about +0.5 overall, better habits, real chemistry. If they clash, both are unhappy.",
                "Road roommates, gym partners, same table at breakfast.", "Does he know you volunteered him?", "honest",
                games=30, ovr=0.5, keys=("iqm_", "def_"), win={"personality.professionalism": 6, "_mentor": 1, "belonging": 6}, lose={"_mentor": -1, "belonging": -5}),
         Choice("light", "A weekly coffee", "30 games. Small lift to his habits, almost no risk.",
                "Once a week. He talks, you listen.", "I'll buy. What should I ask him?", "support",
                games=30, difficulty=-0.2, win={"personality.professionalism": 3, "belonging": 3}))),
    "plan_linemates": Topic(
        "team", "Build chemistry with his linemate",
        "You and {linemate} are close to something. I want to help it along.",
        "We're almost reading each other. Almost.",
        lambda c: _healthy_nhl(c) and _regular(c) and c.get("linemate") is not None,
        (Choice("extra", "Extra work together", "10 games. If it works: a real chemistry jump with {linemate}. Tiring for him.",
                "Fifteen minutes after practice, the two of you, every day.", "Fifteen minutes turns into forty with that guy.", "honest",
                games=10, difficulty=-0.08, drain=1.0, win={"_chem": 14, "confidence": 2}, lose={"_chem": -4}),
         Choice("talk", "Have them talk it out", "Settled now. Smaller jump, but it can start an argument.",
                "Sit down with him. Tell him where you want the puck, and ask him the same.", "He's going to say I hold it too long.", "honest",
                win={"_chem": 7, "belonging": 2}, lose={"_chem": -7, "morale": -3}))),
    "plan_protector": Topic(
        "role", "Ask him to stand up for teammates",
        "Teams are taking liberties with our skill guys. I want that to stop.",
        "You want me to do something about it?",
        lambda c: _healthy_nhl(c) and _regular(c) and not c["is_goalie"] and _avg(c.get("player"), "phy_") >= 60,
        (Choice("answer", "Answer every time", "15 games. More hits and the room loves it. More penalties, and it wears him down.",
                "Somebody touches our guys, they hear from you.", "And you'll have my back when I'm in the box?", "firm",
                games=15, mods={"physical_play": 0.24, "penalty_risk": 0.22}, drain=1.4, state={"belonging": 4}, win={"_room": 2, "belonging": 5}, lose={"_banged_up": 1}),
         Choice("presence", "Just be a presence", "15 games. A bit more physical, few extra penalties.",
                "Finish your checks and let them know you're there. No fighting.", "Loud and legal. Got it. How far is too far?", "honest",
                games=15, difficulty=-0.1, mods={"physical_play": 0.12, "penalty_risk": 0.05}, drain=0.5, win={"_room": 1}))),
    "plan_team_talk": Topic(
        "team", "Have him run a players-only meeting",
        "The room needs to hear from someone who isn't me. I want it to be you.",
        "I've been thinking the same thing. It's not going to be pretty.",
        lambda c: _regular(c) and _healthy_nhl(c) and c["talk_ready"] and _trait(c, "leadership") >= 62 and c["pts_pct"] is not None and c["pts_pct"] < 0.5,
        (Choice("hard", "Tell them to be hard on each other", "Whole team. If they respect him, morale and confidence rise. If not, the room splits.",
                "No coaches, no phones. Say what everybody's thinking.", "And if I have to call out one of your favourites?", "firm",
                difficulty=0.08, win={"_room": 4, "belonging": 3}, lose={"_room": -4, "personal_stress": 6}),
         Choice("lift", "Tell him to lift them up", "Whole team. Smaller lift, little risk.",
                "They know they've been bad. Remind them they're not.", "That I can do. Half of them need to hear it.", "support",
                difficulty=-0.15, win={"_room": 2}, lose={"_room": -1}))),
    # --- outside noise ---
    "plan_media": Topic(
        "personal", "Handle the media attention",
        "You've been answering for this team every night. How's that wearing on you?",
        "It's the same six questions. Every single night.",
        lambda c: bool(c["on_nhl"]) and _mind(c, "media_stress", 30) >= 56,
        (Choice("off", "Take him off media duty", "His media stress drops a lot now. The room carries it instead.",
                "You're done talking for two weeks. We'll send someone else.", "The reporters won't like it. You'll handle that?", "support",
                state={"media_stress": -18, "focus": 3, "gm_trust": 2}, win={"_room_media": 1}, lose={"_room_media": 1}),
         Choice("train", "Teach him to handle it", "12 games. If it works: he copes better for good. More stress first.",
                "Work with our media staff. Learn to say nothing nicely.", "So I'll sound like everyone else. Is that the goal?", "honest",
                games=12, ovr=0.8, keys=("per_media_handling",), state={"media_stress": 3}, win={"media_stress": -14, "personality.media_savvy": 8}, lose={"media_stress": 5}))),
    "plan_deadline": Topic(
        "trade", "Tell him the deadline plan",
        "The deadline's coming. I'd rather you hear the plan from me.",
        "Everyone's refreshing their phones. So what is it?",
        lambda c: _regular(c) and bool(c["on_nhl"]) and c["deadline_in"] is not None and 0 <= c["deadline_in"] <= 35,
        (Choice("buy", "We're adding, and you're staying", "Trade worry eases. If the club is losing, he won't believe you.",
                "We're adding. And you're not going anywhere.", "You've seen the standings, right?", "support",
                win={"_heat": -18, "morale": 4, "confidence": 2}, lose={"gm_trust": -6}),
         Choice("sell", "We might sell", "Honest. He trusts you more, but he worries and his name gets out.",
                "If the right offer comes, I have to listen. That includes you.", "Okay. At least you said it to my face.", "honest",
                state={"gm_trust": 5, "morale": -5, "personal_stress": 6}, win={"_heat": 8}, lose={"_heat": 14}),
         Choice("unsure", "I don't know yet", "Costs little, helps nothing.",
                "Ask me in two weeks. That's the truth.", "Two weeks is a long time to live like this.", "deflect",
                state={"personal_stress": 3, "gm_trust": -1}))),
    "plan_big_moment": Topic(
        "role", "Prepare him for big moments",
        "These are the games people remember. Let's talk about your part in them.",
        "This is why you play.",
        lambda c: bool(c["on_nhl"]) and not c["injury_games"] and c["phase"] in ("playoffs", "playoff_ready"),
        (Choice("trust", "The big minutes are yours", "Settled now. +1 overall for 6 games if he thrives on it, -1 if it gets to him.",
                "Last minute, one-goal game, you're on the ice.", "You won't have to ask me twice. Win or lose?", "support",
                win={"_form": 1, "confidence": 4}, lose={"_form": -1, "personal_stress": 6}),
         Choice("simple", "Keep it simple", "Safe. A little more focus.",
                "Same game you played in November. Nothing extra.", "Nothing extra. I can do that.", "honest",
                state={"focus": 4, "personal_stress": -2}))),
}

TOPIC_IDS: Tuple[str, ...] = tuple(TOPICS)


def _names(session: Any, c: Dict[str, Any]) -> Dict[str, str]:
    def nm(q: Any) -> str:
        return str(getattr(q, "name", "") or "a teammate") if q is not None else "a teammate"

    return {"mentor": nm(c.get("mentor")), "linemate": nm(c.get("linemate"))}


def available(session: Any, ctx: Dict[str, Any], topic_id: str) -> Optional[Dict[str, Any]]:
    """The situation if this topic can be raised with him today, else None."""
    topic = TOPICS.get(topic_id)
    p, ent = ctx.get("player"), ctx.get("entity") or {}
    if topic is None or p is None or not ent:
        return None
    c = ctx.get("_plan_situation")
    if not isinstance(c, dict):
        c = situation(session, ctx)
        ctx["_plan_situation"] = c
    if topic_id in _season_row(ent, _season(session))["used"]:
        return None
    if "plan" in _book(p) and any(ch.games for ch in topic.choices):
        return None  # one plan at a time
    try:
        return c if topic.when(c) else None
    except Exception:
        return None


def build_template(session: Any, ctx: Dict[str, Any], topic_id: str) -> Optional[Dict[str, Any]]:
    c = available(session, ctx, topic_id)
    if c is None:
        return None
    topic, names = TOPICS[topic_id], _names(session, c)
    choices = []
    for ch in topic.choices:
        actor = {k if "." in k else f"state.{k}": v for k, v in ch.state.items()
                 if not k.startswith("life.")}
        choices.append({
            "id": ch.id, "label": ch.label, "detail": ch.detail.format(**names), "approach": ch.approach,
            "say": ch.say.format(**names), "scenario_reply": ch.reply.format(**names),
            "outcome": {"profile_changes": {"actor": actor}, "relationship": {"communication": 1},
                        "meeting_plan": topic_id, "meeting_plan_choice": ch.id},
        })
    return {"id": topic_id, "category": topic.category, "title": topic.title,
            "gm_line": topic.gm.format(**names), "player_line": topic.player.format(**names),
            "choices": choices, "available": True}


# ----------------------------------------------------------------- outcome
def _choice(topic_id: str, choice_id: str) -> Optional[Choice]:
    topic = TOPICS.get(str(topic_id))
    return next((c for c in topic.choices if c.id == str(choice_id)), None) if topic else None


BUY_IN = {"opens_up": 1.0, "receptive": 0.9, "guarded": 0.7, "bristles": 0.45, "boils_over": 0.0, "walked_out": 0.0}


def success_chance(ctx: Dict[str, Any], ch: Choice, buy_in: float) -> float:
    p, s = dict(ctx.get("personality") or {}), dict(ctx.get("state") or {})
    age = _f(ctx.get("age"), 26)
    v = 0.50
    v += (_f(p.get("coachability"), 55) - 55) * 0.004 + (_f(p.get("professionalism"), 55) - 55) * 0.003
    v += (_f(p.get("resilience"), 50) - 50) * 0.002 + (_f(s.get("gm_trust"), 55) - 55) * 0.002
    if ch.ovr:
        v += 0.08 if age <= 22 else 0.0 if age <= 27 else -0.10 if age <= 30 else -0.18
    if ch.approach == "firm":
        v += (_f(p.get("competitiveness"), 55) - 55) * 0.003 - max(0.0, _f(p.get("ego"), 50) - 60) * 0.004
    v += (buy_in - 0.8) * 0.45 - ch.difficulty
    return round(_clamp(v, 0.12, 0.88), 3)


def apply_from_meeting(session: Any, ctx: Dict[str, Any], outcome: Dict[str, Any], scene: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Start (or settle) the plan agreed in a meeting. Same path for you and CPU clubs."""
    topic_id = str(outcome.get("meeting_plan") or "")
    ch = _choice(topic_id, str(outcome.get("meeting_plan_choice") or ""))
    p, pid = ctx.get("player"), str(ctx.get("player_id") or "")
    if ch is None or p is None:
        return {}
    ent = _entity(session, pid) or ctx.get("entity") or {}
    name = str(ent.get("player_name") or "He")
    last = name.split()[-1]
    reaction = str((scene or {}).get("reaction") or "receptive")
    buy_in = BUY_IN.get("walked_out" if (scene or {}).get("walked_out") else reaction, 0.8)
    season = _season_row(ent, _season(session))
    if topic_id not in season["used"]:
        season["used"].append(topic_id)
    if buy_in <= 0:
        return {"ok": True, "plan": topic_id, "verdict": "refused", "message": f"{last} said no. Nothing starts, and he won't discuss it again this season."}
    _feel(session, pid, {k: v for k, v in ch.state.items() if k.startswith("life.")}, buy_in)
    chance = success_chance(ctx, ch, buy_in)
    if topic_id == "plan_deadline" and ch.id == "buy":
        pct = _points_pct(session, str(ent.get("team_id") or ""))
        chance = 0.8 if pct is None or pct >= 0.52 else 0.45 if pct >= 0.46 else 0.12
    c = ctx.get("_plan_situation") if isinstance(ctx.get("_plan_situation"), dict) else situation(session, ctx)
    row = {
        "id": topic_id, "choice": ch.id, "label": TOPICS[topic_id].title, "strength": round(buy_in, 2),
        "accepted": "accepted" if buy_in >= 0.8 else "partial", "chance": chance, "set_day": _day(session),
        "season": _season(session), "games": 0, "games_needed": ch.games,
        "keys": list(_groups_for(p, ch.keys, bool(ctx.get("is_goalie")))),
        "mate_id": str(getattr(c.get("mentor") if topic_id == "plan_mentor" else c.get("linemate"), "id", "") or ""),
    }
    if not ch.games:
        if not ch.win and not ch.lose:
            return {"ok": True, "plan": topic_id, "verdict": "done", "message": _settled_text(topic_id, ch, last, None)}
        good, text = _finish(session, p, ent, row, ch)
        return {"ok": True, "plan": topic_id, "verdict": "worked" if good else "backfired", "message": _settled_text(topic_id, ch, last, good, text)}
    book = _book(p)
    book["plan"] = row
    _save_book(p, book)
    if ch.cost:
        _short_term(p, ch.cost, ch.games, _COST_REASON.get(topic_id, "Working through a plan from your meeting"), f"plan:{pid}:{row['season']}:{topic_id}")
    if topic_id == "plan_play_hurt" and ch.id == "now":
        _return_early(p)
    odds = "good" if chance >= 0.62 else "even" if chance >= 0.42 else "long"
    what = " and ".join(GROUP_LABEL.get(k, "his game") for k in row["keys"][:2]) if ch.ovr and len(row["keys"]) < 4 else ""
    return {"ok": True, "plan": topic_id, "verdict": "started", "chance": chance,
            "message": f"{last} starts the plan{f' ({what})' if what else ''}. It runs {ch.games} games. Odds: {odds}."}


_COST_REASON = {
    "plan_raise_overall": "Heavy training plan",
    "plan_new_position": "Learning a new position",
    "plan_play_hurt": "Playing through an injury",
}


def _settled_text(topic_id: str, ch: Choice, last: str, good: Optional[bool], extra: str = "") -> str:
    if good is None:
        return f"{last} is on board: {ch.label.lower()}."
    if topic_id == "plan_play_hurt":
        return f"{last} will wait until he's healthy."
    if topic_id == "plan_media":
        return f"{last} is off media duty. His teammates pick up the extra questions."
    head = f"It worked on {last}." if good else f"It didn't work on {last}."
    return f"{head} {extra}".strip()


def _return_early(p: Any) -> None:
    p._world_injury_games_remaining = 0
    for flag in ("injured", "on_ir", "is_ir"):
        if hasattr(p, flag):
            setattr(p, flag, False)
    if hasattr(p, "injury"):
        p.injury = None


def _teammate(session: Any, ent: Dict[str, Any], mate_id: str) -> Any:
    team = (getattr(session, "team_by_id", None) or {}).get(str(ent.get("team_id") or ""))
    return next((q for q in list(getattr(team, "roster", None) or []) if str(getattr(q, "id", "")) == mate_id), None) if mate_id else None


def _switch_position(p: Any) -> str:
    ident = getattr(p, "identity", None)
    cur = getattr(ident, "position", None)
    old = str(getattr(cur, "value", cur) or "").upper()
    shoots = str(getattr(getattr(ident, "shoots", None), "value", getattr(ident, "shoots", "")) or "L").upper()
    new = ("RW" if shoots.startswith("R") else "LW") if old == "C" else "C"
    try:
        ident.position = type(cur)(new)
    except Exception:
        return ""
    for cache in ("_slot_memo", "_ovr_memo", "_gm_runtime_cache"):
        if isinstance(getattr(p, cache, None), dict):
            getattr(p, cache).clear()
        elif hasattr(p, cache):
            setattr(p, cache, None)
    inv = getattr(p, "_invalidate_ovr_memo", None)
    if callable(inv):
        inv()
    return new


def _special(session: Any, p: Any, ent: Dict[str, Any], row: Dict[str, Any], key: str, value: float) -> str:
    """Effects that aren't a plain number on his state. Returns a sentence for the result."""
    from app.sim_engine.franchise import storyline_engine as se  # noqa: WPS433

    pid, tid = str(getattr(p, "id", "")), str(ent.get("team_id") or "")
    sid = f"planend:{pid}:{row.get('season')}:{row.get('id')}"
    team = (getattr(session, "team_by_id", None) or {}).get(tid)
    if key == "_form":
        _short_term(p, int(value), 8 if row.get("id") == "plan_camp_battle" else 6, "Rose to the challenge" if value > 0 else "Pressing too hard", sid)
        return "+1 overall for a few games." if value > 0 else "-1 overall for a few games."
    temp = {"_banged_up": (-2, 4, "Banged up"), "_rusty": (-1, 3, "Rusty after missing practice"),
            "_worn": (-1, 6, "Worn down"), "_heavy": (-1, 8, "Came back heavy")}.get(key)
    if temp:
        _short_term(p, temp[0], temp[1], temp[2], sid)
        return f"{temp[2]}: {temp[0]} overall for {temp[1]} games."
    if key == "_reinjured":
        out = _rng(pid, row.get("season"), row.get("set_day"), "again").randint(6, 14)
        p._world_injury_games_remaining = max(out, int(getattr(p, "_world_injury_games_remaining", 0) or 0))
        for flag in ("injured",):
            if hasattr(p, flag):
                setattr(p, flag, True)
        return f"He aggravated the injury and is out about {out} games."
    if key == "_longer_out":
        cur = int(getattr(p, "_world_injury_games_remaining", 0) or 0)
        p._world_injury_games_remaining = cur + 2 if cur else 0
        return ""
    if key == "_heat":
        pst = se._ensure_player_storyline_state(p)
        pst["trade_rumor_heat"] = int(_clamp(_f(pst.get("trade_rumor_heat"), 0) + value, 0, 100))
        return "Trade talk around him cools." if value < 0 else "His name is in trade talk now."
    if key == "_new_position":
        new = _switch_position(p)
        if new:
            ent["position"] = new
        return f"He's now a {'centre' if new == 'C' else 'winger'} ({new})." if new else ""
    if key in ("_chem", "_mentor"):
        mate = _teammate(session, ent, str(row.get("mate_id") or ""))
        if mate is None:
            return ""
        from app.sim_engine.systems import chemistry as chem  # noqa: WPS433

        delta = value if key == "_chem" else 12.0 * value
        chem._bump_pair_familiarity(p, mate, float(delta))
        if team is not None:
            chem.invalidate_team_chemistry_cache(team)
        if key == "_mentor":
            _feel(session, str(getattr(mate, "id", "")), {"morale": 3, "belonging": 3} if value > 0 else {"morale": -4})
        return f"Chemistry with {getattr(mate, 'name', 'his teammate')} went {'up' if delta > 0 else 'down'}."
    if key == "_room":
        for q in list(getattr(team, "roster", None) or []):
            qid = str(getattr(q, "id", ""))
            if qid != pid:
                _feel(session, qid, {"morale": value, "confidence": value * 0.8, "belonging": value * 0.5})
        if abs(value) >= 2:
            talks = dict(getattr(session, "meeting_team_talks", None) or {})
            talks[tid] = [_season(session), _day(session)]
            session.meeting_team_talks = talks
        return "The whole room got a lift." if value > 0 else "It split the room."
    if key == "_room_media":
        mates = sorted((q for q in list(getattr(team, "roster", None) or []) if str(getattr(q, "id", "")) != pid), key=_ovr, reverse=True)[:3]
        for q in mates:
            _feel(session, str(getattr(q, "id", "")), {"media_stress": 5})
        return ""
    return ""


def _finish(session: Any, p: Any, ent: Dict[str, Any], row: Dict[str, Any], ch: Choice) -> Tuple[bool, str]:
    """Roll the result once and make it real. Returns (worked, sentence)."""
    pid = str(getattr(p, "id", "") or "")
    roll = _rng(pid, row.get("season"), row.get("set_day"), row.get("id"), row.get("choice"), "result").random()
    chance = _f(row.get("chance"), 0.5)
    worked = roll < chance
    strength = _f(row.get("strength"), 0.8)
    bits: List[str] = []
    if worked and ch.ovr:
        budget = _season_row(ent, _season(session))
        potential = _f(getattr(p, "potential", None), 0.0)
        potential = potential * 99.0 if 0 < potential <= 1.5 else potential
        target = ch.ovr * (1.25 if roll < chance * 0.25 else 1.0) * (0.75 + 0.25 * strength)
        if potential and _ovr(p) >= potential - 0.5:
            target *= 0.4  # already at his ceiling
        single = all(not str(k).endswith("_") for k in (row.get("keys") or ()))
        if not single:
            target = min(target, max(0.0, SEASON_OVR_BUDGET - _f(budget.get("gained"), 0)))
        before = {k: _avg(p, k) for k in row.get("keys") or ()}
        got = raise_ratings(p, tuple(row.get("keys") or ()), target)
        if not single:
            budget["gained"] = round(_f(budget.get("gained"), 0) + max(0.0, got), 2)
        row["ovr_gained"] = got
        ups = [f"{GROUP_LABEL.get(k, k)} +{_avg(p, k) - before[k]:.0f}" for k in before if _avg(p, k) - before[k] >= 0.5]
        bits.append((", ".join(ups[:3]) + "." if ups else "") + (f" Overall +{got:.1f}." if got >= 0.05 else ""))
    # Not working is not always a disaster: about half the misses simply fizzle out.
    backfired = not worked and roll > chance + (1.0 - chance) * 0.45
    changes = ch.win if worked else ch.lose if backfired or not ch.games else {}
    _feel(session, pid, {k: v for k, v in changes.items() if not k.startswith("_")})
    for key, value in changes.items():
        if key.startswith("_"):
            bits.append(_special(session, p, ent, row, key, value))
    row["result"] = "worked" if worked else "backfired" if backfired else "no_change"
    return worked, " ".join(b.strip() for b in bits if b and b.strip())


# ----------------------------------------------------------------- running plans
def game_mods(p: Any) -> Dict[str, float]:
    row = _book(p).get("plan")
    ch = _choice(row.get("id"), row.get("choice")) if isinstance(row, dict) else None
    if ch is None or not ch.mods:
        return {}
    s = _f(row.get("strength"), 1.0)
    return {k: v * s for k, v in ch.mods.items()}


def tick(session: Any, p: Any, book: Dict[str, Any]) -> bool:
    """One team game of the running plan. True when the plan changed (caller saves the book)."""
    row = book.get("plan")
    if not isinstance(row, dict):
        return False
    ch = _choice(row.get("id"), row.get("choice"))
    if ch is None:
        book.pop("plan", None)
        return True
    if int(getattr(p, "_world_injury_games_remaining", 0) or 0) > 0:
        return False  # on hold while he's hurt
    row["games"] = int(row.get("games") or 0) + 1
    pid = str(getattr(p, "id", "") or "")
    ent = _entity(session, pid)
    if ch.drain:
        _tire(p, ch.drain)
        state = ent.get("state")
        if isinstance(state, dict):
            state["energy"] = _clamp(_f(state.get("energy"), 70) - ch.drain * 0.35, 0, 100)
    if row["games"] < int(row.get("games_needed") or 1):
        return True
    worked, text = _finish(session, p, ent, row, ch)
    book.pop("plan", None)
    name = str(ent.get("player_name") or getattr(p, "name", "") or "He")
    done = list(ent.get("meeting_plan_results") or [])
    done.append({"id": row["id"], "label": row["label"], "result": row["result"], "text": text, "season": row.get("season"),
                 "day": _day(session), "ovr_gained": row.get("ovr_gained", 0)})
    if ent:
        ent["meeting_plan_results"] = done[-8:]
    if str(ent.get("team_id") or "") == str(getattr(session, "user_team_id", "") or ""):
        from app.sim_engine.franchise.player_directives import _notify  # noqa: WPS433

        head = {"worked": f"{name}: the plan worked", "backfired": f"{name}: the plan backfired",
                "no_change": f"{name}: the plan ended with no change"}[row["result"]]
        _save_book(p, book)
        _notify(session, p, head, f"{row['label']}. {text or 'His ratings are where they were.'}",
                tone="positive" if worked else "negative")
    return True


def tick_farm(session: Any, elapsed_days: int) -> None:
    """AHL players: their club plays about every other day, outside the NHL game loop."""
    from app.sim_engine.franchise.player_directives import tick_programs  # noqa: WPS433

    carry = float(getattr(session, "_farm_plan_carry", 0.0) or 0.0) + max(0, int(elapsed_days)) * 0.45
    steps = int(carry)
    session._farm_plan_carry = round(carry - steps, 3)
    if not steps or str(getattr(session, "phase", "") or "") != "regular":
        return
    for team in (getattr(session, "team_by_id", None) or {}).values():
        for p in list(getattr(team, "ahl_roster", None) or []):
            if getattr(p, "gm_programs", None):
                for _ in range(min(steps, 10)):
                    tick_programs(session, p)
