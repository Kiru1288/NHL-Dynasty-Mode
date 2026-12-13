"""
Published-universe coverage for franchise storylines.

Turns Player.traits / Player.psych, box scores, org desks, and locker
interactions into visible Newsroom / Insiders / Social beats.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

from app.sim_engine.franchise.storyline_engine import PLAYER_AGENTS, _AGENT_BY_ID, _can_fire, _league_points_rank, _mark_fired, _player_age, _player_from_roster, _player_ovr99, _pos_bucket, _stat_int, _team_display, _team_games_played, _team_record, _u_add_social_post, _u_all_players, _u_clip, _u_current_meta, _u_name, _u_personality, _u_position, _u_psych_value, _enqueue_storyline_followup, _u_record_storyline, _u_sync_player_entities, apply_universe_matchup_context, build_universe_matchup_context, _u_push_morale_to_player, _u_push_confidence_to_player, _u_mark_psych_seen, _u_contract_satisfaction, _expected_points_per_game, _points_z, POINTS_Z_BREAKOUT, POINTS_Z_MINOR

BEAT_WRITERS: List[Dict[str, Any]] = [
    {"id": "morin", "name": "Rachel Morin", "outlet": "Team Ledger", "role": "beat_reporter", "specialty": "local", "markets": "user"},
    {"id": "ellison", "name": "Mark Ellison", "outlet": "NorthStar Hockey", "role": "national_insider", "specialty": "trades"},
    {"id": "knox", "name": "Derek Knox", "outlet": "NBN", "role": "analyst", "specialty": "performance"},
    {"id": "reid", "name": "Mason Reid", "outlet": "PuckFinance", "role": "cap_specialist", "specialty": "contracts"},
    {"id": "petrov", "name": "Alex Petrov", "outlet": "Future Ice", "role": "prospect_analyst", "specialty": "draft"},
    {"id": "lee", "name": "Jenna Lee", "outlet": "National Sports Desk", "role": "investigative", "specialty": "conduct"},
    {"id": "okada", "name": "Kenji Okada", "outlet": "Pacific Desk", "role": "beat_reporter", "specialty": "west"},
    {"id": "beaumont", "name": "Claire Beaumont", "outlet": "Atlantic Wire", "role": "beat_reporter", "specialty": "east"},
    {"id": "howe", "name": "Sam Howe", "outlet": "Crease Report", "role": "analyst", "specialty": "goalies"},
    {"id": "dops", "name": "League Desk", "outlet": "Department of Player Safety", "role": "officials", "specialty": "discipline"},
]


def personality_from_player(player: Any) -> Dict[str, float]:
    """Map real PersonalityTraits + PsychologyState onto the V2 personality dict."""
    return _u_personality(player, str(getattr(player, "id", "") or ""))


def identity_from_player(player: Any) -> Dict[str, Any]:
    ident = getattr(player, "identity", None)
    return {
        "name": _u_name(player),
        "age": _player_age(player),
        "birth_city": str(getattr(ident, "birth_city", "") or ""),
        "birth_country": str(getattr(ident, "birth_country", "") or ""),
        "draft_year": int(getattr(ident, "draft_year", 0) or 0),
        "draft_round": int(getattr(ident, "draft_round", 0) or 0),
        "draft_pick": int(getattr(ident, "draft_pick", 0) or 0),
        "position": _u_position(player),
        "overall": round(_player_ovr99(player), 1),
    }


def trusts_from_player(player: Any) -> Dict[str, float]:
    return {
        "coach": round(_u_psych_value(player, ("coach_trust", "coach_relationship"), 55.0), 1),
        "gm": round(_u_psych_value(player, ("trust_in_management",), 55.0), 1),
        "teammates": round(_u_psych_value(player, ("trust_in_teammates",), 55.0), 1),
        "room": round(_u_psych_value(player, ("locker_room_fit",), 55.0), 1),
    }


def refresh_entity_from_player(session: Any, team_id: str, player: Any, entity: Dict[str, Any]) -> Dict[str, Any]:
    entity["personality"] = personality_from_player(player)
    entity["identity"] = identity_from_player(player)
    entity["trusts"] = trusts_from_player(player)
    entity["player_name"] = _u_name(player)
    entity["team_id"] = str(team_id)
    entity["position"] = _u_position(player)
    entity["age"] = _player_age(player)
    entity["overall"] = round(_player_ovr99(player), 1)
    state = dict(entity.get("state") or {})
    # Fold in psych movement since we last agreed with it, rather than overwriting:
    # profile-only deltas (life events, meetings, coverage form) were erased here
    # the same day they were applied.
    for field, keys, fallback in (
        ("morale", ("morale",), 55.0),
        ("confidence", ("confidence_level", "confidence"), 55.0),
        ("coach_trust", ("coach_trust",), 55.0),
        ("role_satisfaction", ("role_satisfaction", "ice_time_satisfaction"), 55.0),
        ("media_stress", ("media_stress",), 28.0),
    ):
        now = _u_psych_value(player, keys, math.nan)
        if math.isnan(now):
            continue
        seen = (getattr(player, "_u_psych_seen", None) or {}).get(field)
        if seen is None or field not in state:
            state[field] = _u_clip(now)
        else:
            state[field] = _u_clip(float(state.get(field, fallback)) + (now - float(seen)))
        _u_mark_psych_seen(player, field, now)
    entity["state"] = state
    # The game sim reads psych: hand it the profile's morale and confidence.
    if abs(float(state.get("morale", 55)) - _u_psych_value(player, ("morale",), float(state.get("morale", 55)))) >= 0.05:
        _u_push_morale_to_player(session, str(getattr(player, "id", "") or ""), float(state["morale"]))
    conf_now = _u_psych_value(player, ("confidence_level", "confidence"), float(state.get("confidence", 55)))
    if abs(float(state.get("confidence", 55)) - conf_now) >= 0.05:
        _u_push_confidence_to_player(session, str(getattr(player, "id", "") or ""), float(state["confidence"]))
    return entity


def _emit_public(
    session: Any,
    *,
    headline: str,
    summary: str,
    cause_type: str,
    category: str,
    heat: int,
    team_id: str = "",
    player_id: str = "",
    player_name: str = "",
    evidence: Optional[Dict[str, Any]] = None,
    knowledge_type: str = "report",
    public_level: str = "reported",
    source_label: str = "",
    reporter: Optional[Dict[str, Any]] = None,
    stable_key: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    writer = reporter or {}
    event = {
        "id": stable_key or f"cov_{cause_type}_{player_id}_{headline[:24]}",
        "kind": cause_type.lower(),
        "team_id": team_id,
        "player_id": player_id,
        "player_name": player_name,
        "participants": [pid for pid in (player_id,) if pid],
        "effects": {},
        "stable_key": stable_key,
        "knowledge_type": knowledge_type,
        "public_knowledge_level": public_level,
        "source_label": source_label or writer.get("name") or "League desk",
        "reporter_name": writer.get("name") or "",
        "outlet_name": writer.get("outlet") or "",
        "evidence": dict(evidence or {}),
    }
    if extra:
        event.update(extra)
    return _u_record_storyline(
        session,
        event=event,
        headline=headline,
        summary=summary,
        cause_type=cause_type,
        category=category,
        heat=heat,
        public=True,
    )


_CONCERN_FOLLOW_UPS = {
    "role": (
        "{name}'s frustration over his role hasn't gone away",
        "Weeks later, {name} still does not have the role he wants, and people around the team say it is starting to show.",
    ),
    "contract": (
        "Still no contract peace for {name}'s camp",
        "{name}'s side keeps watching the market. Nothing has changed since the first rumblings.",
    ),
    "team_belonging": (
        "{name} still looks like an outsider in the {team} room",
        "The distance between {name} and the group has not closed. Teammates say he keeps to himself.",
    ),
    "winning": (
        "The losing is still eating at {name}",
        "{team}'s results have not turned, and {name} is not hiding how much it bothers him.",
    ),
}


CONCERN_STORIES_PER_DAY = 3


def emit_concern_threshold_storylines(session: Any, rng: random.Random) -> int:
    """Publish when role / contract / belonging / winning pressure crosses a line."""
    entities = getattr(session, "universe_players", None) or {}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    day, _iso, season = _u_current_meta(session)
    emitted = 0
    for team_id, player in _u_all_players(session):
        player_id = str(getattr(player, "id", "") or "")
        entity = entities.get(player_id)
        if not entity:
            continue
        refresh_entity_from_player(session, str(team_id), player, entity)
        concerns = dict(entity.get("concerns") or {})
        psych = getattr(player, "psych", None)
        if psych is not None:
            role_sat = float(getattr(psych, "role_satisfaction", 0.5) or 0.5)
            ice_sat = float(getattr(psych, "ice_time_satisfaction", 0.5) or 0.5)
            belonging = float(getattr(psych, "locker_room_fit", 0.5) or 0.5)
            role_sat = role_sat * 100.0 if role_sat <= 1.5 else role_sat
            ice_sat = ice_sat * 100.0 if ice_sat <= 1.5 else ice_sat
            belonging = belonging * 100.0 if belonging <= 1.5 else belonging
            role = concerns.setdefault("role", {"label": "Role and ice time", "importance": 50, "satisfaction": 58, "trend": 0})
            # The meeting desk's role number is deployment-based (real TOI vs earned
            # slot); use it so a role story and a role meeting never disagree.
            state_role = (entity.get("state") or {}).get("role_satisfaction")
            role["satisfaction"] = round(float(state_role), 1) if state_role is not None else round((role_sat + ice_sat) / 2.0, 1)
            belong = concerns.setdefault(
                "team_belonging", {"label": "Belonging in the room", "importance": 50, "satisfaction": 60, "trend": 0}
            )
            belong["satisfaction"] = round(belonging, 1)
        # Same contract model as the life tick (it used to be 100 − contract_pressure here).
        contract = concerns.setdefault(
            "contract", {"label": "Contract security", "importance": 50, "satisfaction": 55, "trend": 0}
        )
        contract_model = _u_contract_satisfaction(session, player, entity, season)
        contract["satisfaction"] = contract_model["satisfaction"]
        contract["model"] = contract_model
        w, l, o, _ = _team_record(session, str(team_id))
        gp = w + l + o
        pts_pct = (w * 2 + o) / max(2, gp * 2)
        winning = concerns.setdefault(
            "winning", {"label": "Competing for a winner", "importance": 50, "satisfaction": 55, "trend": 0}
        )
        winning["satisfaction"] = round(_u_clip(25 + pts_pct * 70), 1)
        entity["concerns"] = concerns
        personality = entity.get("personality") or {}
        name = entity.get("player_name") or "Player"
        tname = _team_display(session, str(team_id))
        checks = [
            (
                "role",
                "PLAYER_ROLE_FRUSTRATION",
                "locker_room",
                f"{name} wants a clearer read on his role",
                f"{name}'s ice-time and role satisfaction have dropped. Teammates notice the body language.",
                58,
            ),
            (
                "contract",
                "CONTRACT_YEAR_HEAT",
                "business",
                f"{name}'s camp is restless about the next contract",
                f"With security slipping, {name}'s agent is expected to test the market temperature.",
                62,
            ),
            (
                "team_belonging",
                "ROOM_BELONGING",
                "locker_room",
                f"{name} is drifting from the room",
                f"Belonging inside the {tname} locker room has thinned. Quiet players feel it first.",
                52,
            ),
            (
                "winning",
                "WINNING_CONCERN",
                "team",
                f"{name} is done pretending the record is fine",
                f"{tname}'s results are wearing on a competitor who measures himself against the standings.",
                55,
            ),
        ]
        # Only stories people care about: your club or a real star, one beat per player a
        # day, and a few a day league-wide. It used to publish up to 16 a day ("the
        # losing is still eating at <third-pair D>") and buried everything else.
        newsworthy = str(team_id) == user_tid or float(entity.get("overall") or _player_ovr99(player) or 0) >= 84
        if not newsworthy or emitted >= CONCERN_STORIES_PER_DAY:
            continue
        for key, cause, category, headline, summary, heat in checks:
            row = concerns.get(key) or {}
            importance = float(row.get("importance", 50) or 50)
            satisfaction = float(row.get("satisfaction", 60) or 60)
            pressure = importance * (100.0 - satisfaction) / 100.0
            ambition_boost = float(personality.get("ambition", 50)) >= 68 and key in ("role", "winning")
            if pressure < (22 if ambition_boost else 28):
                continue
            stable = f"concern|{key}|{player_id}|{season}|{day // 21}"
            # The 21-day bucket alone let the same beat re-fire the day the bucket rolled
            # over (Sep 27 and Oct 6 both ran "X wants a clearer read on his role").
            last_by = getattr(session, "_concern_story_last_day", None)
            if not isinstance(last_by, dict):
                last_by = {}
                try:
                    session._concern_story_last_day = last_by
                except Exception:
                    pass
            last_key = f"{key}|{player_id}"
            last_day = last_by.get(last_key)
            if last_day is not None and day - int(last_day) < 21:
                continue
            ok, _rep = _can_fire(session, stable, day, "minor")
            if not ok:
                continue
            if last_day is not None:
                # A follow-up reads as a follow-up, not a reprint of the first story.
                headline, summary = _CONCERN_FOLLOW_UPS.get(key, (headline, summary))
                headline = headline.format(name=name, team=tname)
                summary = summary.format(name=name, team=tname)
            last_by[last_key] = day
            writers = [w for w in BEAT_WRITERS if w.get("specialty") in ("local", "performance", "contracts")]
            writer = rng.choice(writers or BEAT_WRITERS)
            _emit_public(
                session,
                headline=headline,
                summary=summary,
                cause_type=cause,
                category=category,
                heat=int(heat + min(18, pressure / 4)),
                team_id=str(team_id),
                player_id=player_id,
                player_name=name,
                evidence={
                    "concern": key,
                    "satisfaction": round(satisfaction, 1),
                    "importance": round(importance, 1),
                    "pressure": round(pressure, 1),
                },
                knowledge_type="claim" if key == "contract" else "report",
                public_level="rumour" if key == "contract" else "reported",
                reporter=writer,
                stable_key=stable,
            )
            _mark_fired(session, stable, day, "minor", 0)
            emitted += 1
            break  # one concern beat per player per day
    return emitted


def _skater_rows(box: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    rows: List[Tuple[str, Dict[str, Any]]] = []
    hid = str(box.get("home_id") or "")
    aid = str(box.get("away_id") or "")
    for side, tid in (("home_skaters", hid), ("away_skaters", aid)):
        for row in list(box.get(side) or []):
            if isinstance(row, dict):
                rows.append((tid, row))
    return rows


def ingest_game_box_storylines(session: Any, box: Dict[str, Any]) -> int:
    """Hat tricks, shutouts, OT winners, first goals, fights from a finished box."""
    if not isinstance(box, dict):
        return 0
    day, _iso, season = _u_current_meta(session)
    hid = str(box.get("home_id") or "")
    aid = str(box.get("away_id") or "")
    hg = int(box.get("home_goals") or box.get("home_score") or 0)
    ag = int(box.get("away_goals") or box.get("away_score") or 0)
    ot = bool(box.get("overtime") or box.get("ot"))
    events = [ev for ev in list(box.get("scoring_events") or []) if isinstance(ev, dict)]
    emitted = 0
    log = dict(getattr(session, "player_recent_games", None) or {})
    bumped: set = set()

    def _bump_log(pid: str, goals: int, assists: int, points: int) -> None:
        if not pid:
            return
        hist = list(log.get(pid) or [])
        hist.append({"g": int(goals), "a": int(assists), "pts": int(points), "day": day})
        log[pid] = hist[-12:]
        bumped.add(pid)

    for tid, row in _skater_rows(box):
        pid = str(row.get("player_id") or row.get("id") or "")
        if not pid:
            continue
        g = int(row.get("g") or 0)
        a = int(row.get("a") or 0)
        pim = int(row.get("pim") or 0)
        _bump_log(pid, g, a, g + a)
        name = str(row.get("name") or "Player")
        tname = _team_display(session, tid)
        if g >= 3:
            stable = f"hattrick|{pid}|{day}"
            if _can_fire(session, stable, day, "minor")[0]:
                _emit_public(
                    session,
                    headline=f"{name} records a hat trick",
                    summary=f"{name} scored {g} as {tname} finished {hg}-{ag}.",
                    cause_type="HAT_TRICK",
                    category="performance",
                    heat=78,
                    team_id=tid,
                    player_id=pid,
                    player_name=name,
                    evidence={"goals": g, "assists": a, "final": f"{hg}-{ag}"},
                    reporter={"name": "Derek Knox", "outlet": "NBN", "specialty": "performance"},
                    stable_key=stable,
                )
                _mark_fired(session, stable, day, "minor", 0)
                emitted += 1
        if pim >= 15:
            stable = f"fight|{pid}|{day}"
            if _can_fire(session, stable, day, "minor")[0]:
                _emit_public(
                    session,
                    headline=f"{name} piles up penalty minutes as tempers flare",
                    summary=f"{name} finished with {pim} PIM. The Department of Player Safety will have the tape.",
                    cause_type="ON_ICE_ALTERCATION",
                    category="league",
                    heat=64,
                    team_id=tid,
                    player_id=pid,
                    player_name=name,
                    evidence={"pim": pim},
                    knowledge_type="report",
                    reporter={"name": "League Desk", "outlet": "Department of Player Safety", "specialty": "discipline"},
                    stable_key=stable,
                )
                _mark_fired(session, stable, day, "minor", 0)
                emitted += 1
        stats = (getattr(session, "player_season_stats", None) or {}).get(pid) or {}
        career_g = _stat_int(stats, "g", "goals")
        gp_now = _stat_int(stats, "gp", "games_played")
        # "First of the season" only matters when it ends a real drought on your team;
        # every depth player's first goal league-wide was flooding the story desk.
        if g >= 1 and career_g == g and gp_now >= 15 and str(tid) == str(getattr(session, "user_team_id", "") or ""):
            player = _player_from_roster(session, pid)
            ovr = _player_ovr99(player) if player is not None else 99
            if ovr <= 90:
                stable = f"firstgoal|{pid}|{season}"
                if _can_fire(session, stable, day, "minor")[0]:
                    _emit_public(
                        session,
                        headline=f"{name} finally breaks through: first goal in {gp_now} games",
                        summary=f"The monkey is off his back. {name} had gone {gp_now} games without one this season before scoring in a {hg}-{ag} result.",
                        cause_type="FIRST_GOAL",
                        category="performance",
                        heat=48,
                        team_id=tid,
                        player_id=pid,
                        player_name=name,
                        evidence={"goals": g},
                        stable_key=stable,
                    )
                    _mark_fired(session, stable, day, "minor", 0)
                    emitted += 1

    if not bumped and events:
        goals_by: Dict[str, Dict[str, Any]] = {}
        for ev in events:
            pid = str(ev.get("scorer_id") or "")
            if not pid:
                continue
            row = goals_by.setdefault(pid, {"g": 0, "name": str(ev.get("scorer") or "Player"), "tid": str(ev.get("for_team_id") or "")})
            row["g"] += 1
        for pid, row in goals_by.items():
            _bump_log(pid, int(row["g"]), 0, int(row["g"]))
            if int(row["g"]) >= 3:
                stable = f"hattrick|{pid}|{day}"
                if _can_fire(session, stable, day, "minor")[0]:
                    _emit_public(
                        session,
                        headline=f"{row['name']} records a hat trick",
                        summary=f"{row['name']} scored {row['g']} in a {hg}-{ag} result.",
                        cause_type="HAT_TRICK",
                        category="performance",
                        heat=78,
                        team_id=str(row["tid"]),
                        player_id=pid,
                        player_name=str(row["name"]),
                        evidence={"goals": row["g"], "final": f"{hg}-{ag}"},
                        reporter={"name": "Derek Knox", "outlet": "NBN", "specialty": "performance"},
                        stable_key=stable,
                    )
                    _mark_fired(session, stable, day, "minor", 0)
                    emitted += 1

    if hg == 0 or ag == 0:
        from app.sim_engine.franchise.storyline_copy import note_goalie_shutout  # noqa: WPS433
        from app.sim_engine.franchise.storyline_procedural import compose_shutout_copy  # noqa: WPS433

        shut_tid = hid if ag == 0 else aid
        other = aid if shut_tid == hid else hid
        goalie_blob = box.get("home_goalie") if shut_tid == hid else box.get("away_goalie")
        gname = ""
        gid = ""
        if isinstance(goalie_blob, dict):
            gname = str(goalie_blob.get("name") or "").strip()
            gid = str(goalie_blob.get("player_id") or goalie_blob.get("id") or "")
        named = bool(gname) and "netminder" not in gname.lower()
        if not named:
            gname = ""
        uid = str(getattr(session, "user_team_id") or "")
        is_user = str(shut_tid) == uid
        if not named and not is_user:
            pass
        else:
            display_name = gname or "The starter"
            prior = max(0, note_goalie_shutout(session, gid or f"team:{shut_tid}", day) - 1)
            rank = _league_points_rank(session, str(shut_tid))
            _w, _l, _o, record = _team_record(session, str(shut_tid))
            notable = prior >= 1 or 1 <= rank <= 3 or 7 <= rank <= 10
            if is_user or notable:
                hl, sm = compose_shutout_copy(
                    goalie_name=display_name,
                    team=_team_display(session, shut_tid),
                    opponent=_team_display(session, other),
                    record=record,
                    league_rank=rank,
                    prior_shutouts=prior,
                    snapped_skid=_l >= 3 and _w <= _l,
                )
                heat = 68 if prior >= 1 else (58 if is_user else 46)
                stable = f"shutout|{shut_tid}|{day}"
                if _can_fire(session, stable, day, "minor")[0]:
                    _emit_public(
                        session,
                        headline=hl,
                        summary=sm,
                        cause_type="SHUTOUT",
                        category="goalie",
                        heat=heat,
                        team_id=shut_tid,
                        player_id=gid,
                        player_name=display_name,
                        evidence={"final": f"{hg}-{ag}", "overtime": ot, "prior_shutouts": prior, "league_rank": rank},
                        reporter={"name": "Sam Howe", "outlet": "Crease Report", "specialty": "goalies"},
                        stable_key=stable,
                    )
                    _mark_fired(session, stable, day, "minor", 0)
                    emitted += 1
                    if is_user and prior >= 1:
                        _enqueue_storyline_followup(
                            session,
                            due_day=day + 2,
                            kind="shutout_coach",
                            team_id=str(shut_tid),
                            player_id=gid,
                            player_name=display_name,
                        )

    if ot and events:
        last = events[-1]
        scorer = str(last.get("scorer") or "")
        scorer_id = str(last.get("scorer_id") or "")
        win_tid = str(last.get("for_team_id") or (hid if hg > ag else aid))
        if scorer:
            stable = f"otwinner|{scorer_id or scorer}|{day}"
            if _can_fire(session, stable, day, "minor")[0]:
                _emit_public(
                    session,
                    headline=f"{scorer} wins it in overtime",
                    summary=f"{scorer} ended it. {_team_display(session, win_tid)} leaves with two points in extra time.",
                    cause_type="OT_WINNER",
                    category="performance",
                    heat=70,
                    team_id=win_tid,
                    player_id=scorer_id,
                    player_name=scorer,
                    evidence={"overtime": True, "final": f"{hg}-{ag}"},
                    stable_key=stable,
                )
                _mark_fired(session, stable, day, "minor", 0)
                emitted += 1

    session.player_recent_games = log
    return emitted


def emit_rolling_form_storylines(session: Any) -> int:
    """Hot/cold off last-10 game log, not season PPG."""
    log = dict(getattr(session, "player_recent_games", None) or {})
    if not log:
        return 0
    day, _iso, season = _u_current_meta(session)
    emitted = 0
    team_of: Dict[str, str] = {}
    for tid, player in _u_all_players(session):
        team_of[str(getattr(player, "id", "") or "")] = str(tid)
    for pid, hist in log.items():
        recent = list(hist)[-10:]
        if len(recent) < 5:
            continue
        pts = sum(int(g.get("pts") or 0) for g in recent)
        gp = len(recent)
        ppg = pts / max(1, gp)
        player = _player_from_roster(session, pid)
        if player is None:
            continue
        ovr = _player_ovr99(player)
        name = _u_name(player)
        team_id = team_of.get(pid, "")
        pos = _u_position(player)
        if _pos_bucket(pos) == "G":
            continue
        # Same expected pace as the season-long data stories, so "rolling cold" and
        # "star underperforming" never judge one player against two baselines.
        age = _player_age(player)
        expected = _expected_points_per_game(ovr, pos, age, age <= 23)
        form_z = _points_z(pts, expected * gp)
        if ppg >= expected * 1.55 and pts >= 5 and form_z >= POINTS_Z_BREAKOUT:
            stable = f"formhot|{pid}|{season}|{day // 6}"
            if _can_fire(session, stable, day, "minor")[0]:
                _emit_public(
                    session,
                    headline=f"{name} is rolling over his last {gp}",
                    summary=f"{pts} points in {gp} games ({ppg:.2f} P/GP), well above a {round(ovr)} OVR baseline.",
                    cause_type="ROLLING_HOT",
                    category="performance",
                    heat=56,
                    team_id=team_id,
                    player_id=pid,
                    player_name=name,
                    evidence={"last_n": gp, "points": pts, "ppg": round(ppg, 3)},
                    stable_key=stable,
                )
                _mark_fired(session, stable, day, "minor", 0)
                entity = (getattr(session, "universe_players", None) or {}).get(pid)
                if isinstance(entity, dict):
                    state = entity.setdefault("state", {})
                    state["morale"] = _u_clip(float(state.get("morale", 55)) + 3.5)
                    state["confidence"] = _u_clip(float(state.get("confidence", 55)) + 2.8)
                    _u_push_morale_to_player(session, pid, float(state["morale"]))
                emitted += 1
        elif ppg <= expected * 0.42 and ovr >= 78 and gp >= 6 and form_z <= POINTS_Z_MINOR:
            stable = f"formcold|{pid}|{season}|{day // 6}"
            if _can_fire(session, stable, day, "minor")[0]:
                _emit_public(
                    session,
                    headline=f"{name}'s last {gp} have gone cold",
                    summary=f"{pts} points in {gp} games. This is a form slump, not a season-long indictment.",
                    cause_type="ROLLING_COLD",
                    category="performance",
                    heat=50,
                    team_id=team_id,
                    player_id=pid,
                    player_name=name,
                    evidence={"last_n": gp, "points": pts, "ppg": round(ppg, 3)},
                    stable_key=stable,
                )
                _mark_fired(session, stable, day, "minor", 0)
                entity = (getattr(session, "universe_players", None) or {}).get(pid)
                if isinstance(entity, dict):
                    state = entity.setdefault("state", {})
                    state["morale"] = _u_clip(float(state.get("morale", 55)) - 3.8)
                    state["confidence"] = _u_clip(float(state.get("confidence", 55)) - 3.0)
                    _u_push_morale_to_player(session, pid, float(state["morale"]))
                emitted += 1
        if emitted >= 6:
            break
    return emitted


_CPU_DRAMA_KINDS = {"teammate_fight", "blame_game", "role_frustration", "contract_clarity", "winning_concern_meeting"}


def publish_cpu_interaction_rumors(session: Any, rng: random.Random) -> int:
    """Turn auto-resolved locker scenes on other clubs into public rumors."""
    user_tid = str(getattr(session, "user_team_id", "") or "")
    emitted = 0
    entities = getattr(session, "universe_players", None) or {}
    for row in list(getattr(session, "universe_interactions", None) or [])[-24:]:
        if str(row.get("status") or "") != "resolved":
            continue
        if str(row.get("team_id") or "") == user_tid:
            continue
        if row.get("_published_rumor"):
            continue
        kind = str(row.get("kind") or "")
        if kind in ("mentor_session", "glue_intervention") and rng.random() > 0.22:
            row["_published_rumor"] = True
            continue
        actor = entities.get(str(row.get("actor_id") or "")) or {}
        # Other clubs' locker-room housekeeping ("the value behind X's stat line",
        # routine check-ins) isn't news. Only drama, or stars, leaks.
        drama = kind in _CPU_DRAMA_KINDS or float(row.get("score") or 0) >= 60
        if not drama and float(actor.get("overall") or 0) < 84:
            row["_published_rumor"] = True
            continue
        writer = rng.choice(BEAT_WRITERS)
        headline = str(row.get("title") or "Locker-room chatter")
        _emit_public(
                    session,
                    headline=headline,
                    summary=str(row.get("summary") or "Sources inside the room describe a notable interaction."),
                    cause_type="LOCKER_ROOM_PULSE",
                    category="locker_room",
            heat=int(row.get("score") or 40),
            team_id=str(row.get("team_id") or ""),
            player_id=str(row.get("actor_id") or ""),
            player_name=str(actor.get("player_name") or ""),
            knowledge_type="speculation" if kind in ("mentor_session", "glue_intervention") else "claim",
            public_level="chatter" if kind in ("mentor_session", "glue_intervention") else "rumour",
            reporter=writer,
            stable_key=f"cpurumor|{row.get('id') or headline}",
        )
        row["_published_rumor"] = True
        emitted += 1
        if emitted >= 2:
            break
    return emitted


def emit_league_social(session: Any, rng: random.Random) -> int:
    """Agents leak on a schedule; beat writers file ambient notes."""
    entities = getattr(session, "universe_players", None) or {}
    created = 0
    rel = dict(getattr(session, "agent_relationships", None) or {})
    if rel and rng.random() < 0.42:
        pid = rng.choice(list(rel.keys()))
        agent_id = str((rel.get(pid) or {}).get("agent_id") or "")
        agent = _AGENT_BY_ID.get(agent_id) or rng.choice(PLAYER_AGENTS)
        if float(agent.get("leak_tendency") or 0) >= 0.35:
            entity = entities.get(pid) or {}
            _u_add_social_post(
                session,
                {
                    "author_type": "agent",
                    "author_id": agent.get("id"),
                    "author_name": agent.get("name"),
                    "agency": agent.get("agency"),
                    "handle": f"@{(agent.get('name') or 'Agent').replace(' ', '')}HQ",
                    "verified": True,
                    "text": f"Just know {entity.get('player_name') or 'my client'} is focused on winning. The rest will take care of itself.",
                    "sentiment": "leak",
                    "likes": rng.randint(400, 9000),
                    "knowledge_type": "claim",
                },
            )
            created += 1
    if rng.random() < 0.55:
        writer = rng.choice(BEAT_WRITERS)
        pool = [row for row in entities.values() if bool(row.get("active_roster", True))]
        entity = rng.choice(pool) if pool else {}
        _u_add_social_post(
            session,
            {
                "author_type": "reporter",
                "author_id": writer.get("id"),
                "author_name": writer.get("name"),
                "handle": f"@{(writer.get('name') or 'Desk').replace(' ', '')}",
                "verified": True,
                "outlet": writer.get("outlet"),
                "text": f"Checking in on {entity.get('player_name') or 'the room'} — {writer.get('specialty') or 'league'} desk is watching this one.",
                "sentiment": "desk",
                "likes": rng.randint(80, 4000),
                "knowledge_type": "report",
            },
        )
        created += 1
    return created


CAPTAINCY_PULSE_DAILY_CHANCE = 0.025
CAPTAINCY_PULSE_WINDOW_DAYS = 30


def emit_org_desk_storylines(session: Any, rng: random.Random) -> int:
    """Coaches, GMs, captains, AHL shuttle, DOPS-flavored league notes."""
    day, _iso, season = _u_current_meta(session)
    emitted = 0
    user_tid = str(getattr(session, "user_team_id", "") or "")
    for tid, tm in (getattr(session, "team_by_id", None) or {}).items():
        tid = str(tid)
        gp = _team_games_played(session, tid)
        rank = _league_points_rank(session, tid)
        tname = _team_display(session, tid)
        _c = getattr(tm, "coach_name", None) or getattr(tm, "coach", None) or ""
        # team.coach is a Coach object — str() of it dumped the whole dataclass into the headline.
        coach = str(getattr(_c, "name", _c) or "") if not isinstance(_c, str) else _c
        if len(coach) > 40 or "(" in coach:
            coach = ""
        if tid == user_tid:
            coach = coach or str(getattr(session, "head_coach_name", "") or "Head Coach")
        # AI teams have no coach record: `coach` stays empty and the headline stays generic.
        if gp >= 18 and rank >= 24:
            stable = f"coachhot|{tid}|{season}|{day // 21}"
            if _can_fire(session, stable, day, "minor")[0]:
                _emit_public(
                    session,
                    headline=f"Heat rising on {coach}" if coach else f"Pressure building on {tname}'s coaching staff",
                    summary=f"{tname} sits near the bottom (rank {rank}, {gp} GP) and the bench is the first place the noise lands.",
                    cause_type="COACH_HOT_SEAT",
                    category="league",
                    heat=68 if tid == user_tid else 54,
                    team_id=tid,
                    evidence={"rank": rank, "games_played": gp},
                    knowledge_type="claim",
                    public_level="rumour",
                    reporter={"name": "Mark Ellison", "outlet": "NorthStar Hockey", "specialty": "trades"},
                    stable_key=stable,
                )
                _mark_fired(session, stable, day, "minor", 0)
                emitted += 1
        if gp >= 22 and rank >= 26:
            gm_name = str(getattr(tm, "gm_name", None) or (getattr(session, "gm_name", None) if tid == user_tid else None) or "the front office")
            stable = f"gmseat|{tid}|{season}|{day // 21}"
            if _can_fire(session, stable, day, "minor")[0]:
                _emit_public(
                    session,
                    headline=f"Ownership patience with {tname}'s front office is a live question",
                    summary=f"League sources say {gm_name} is absorbing the same standings pressure as the bench.",
                    cause_type="GM_JOB_SECURITY",
                    category="league",
                    heat=60,
                    team_id=tid,
                    evidence={"rank": rank},
                    knowledge_type="speculation",
                    public_level="chatter",
                    stable_key=stable,
                )
                _mark_fired(session, stable, day, "minor", 0)
                emitted += 1

        captains = []
        for p in getattr(tm, "roster", None) or []:
            if getattr(p, "is_captain", False) or getattr(p, "captain", False):
                captains.append(p)
            elif str(getattr(tm, "captain_id", "") or "") == str(getattr(p, "id", "") or ""):
                captains.append(p)
        # Target ≈ 3 captaincy pulses per team per season: 2.5%/day inside a 30-day
        # window fires ~53% of windows (was 8%/day in 12-day windows ≈ 10 a season).
        if captains and rng.random() < CAPTAINCY_PULSE_DAILY_CHANCE:
            cap = captains[0]
            cname = _u_name(cap)
            stable = f"captain|{getattr(cap, 'id', '')}|{season}|{day // CAPTAINCY_PULSE_WINDOW_DAYS}"
            if _can_fire(session, stable, day, "minor")[0]:
                _emit_public(
                    session,
                    headline=f"{cname} is still the room's clearest voice",
                    summary=f"The {tname} captaincy remains the public face of a group that needs one.",
                    cause_type="CAPTAINCY_PULSE",
                    category="locker_room",
                    heat=36,
                    team_id=tid,
                    player_id=str(getattr(cap, "id", "") or ""),
                    player_name=cname,
                    stable_key=stable,
                )
                _mark_fired(session, stable, day, "minor", 0)
                emitted += 1

        ahl = [str(getattr(p, "id", "") or "") for p in (getattr(tm, "ahl_roster", None) or []) if getattr(p, "id", None)]
        snap = dict(getattr(session, "_ahl_roster_snapshot", None) or {})
        prev = list(snap.get(tid) or [])
        if prev:
            nhl_ids = {str(getattr(p, "id", "") or "") for p in (getattr(tm, "roster", None) or [])}
            called = [pid for pid in prev if pid in nhl_ids]
            sent = [pid for pid in ahl if pid not in prev]
            if called:
                pl = _player_from_roster(session, called[0])
                pname = _u_name(pl) if pl is not None else "A prospect"
                stable = f"callup|{called[0]}|{day}"
                if _can_fire(session, stable, day, "minor")[0]:
                    _emit_public(
                        session,
                        headline=f"{pname} recalled from the AHL",
                        summary=f"{tname} pulled {pname} onto the NHL roster. The shuttle is moving.",
                        cause_type="AHL_CALLUP",
                        category="league",
                        heat=44,
                        team_id=tid,
                        player_id=called[0],
                        player_name=pname,
                        stable_key=stable,
                    )
                    _mark_fired(session, stable, day, "minor", 0)
                    emitted += 1
            if sent:
                stable = f"senddown|{sent[0]}|{day}"
                if _can_fire(session, stable, day, "minor")[0]:
                    _emit_public(
                        session,
                        headline=f"{tname} assigns a body to the AHL",
                        summary="A roster crunch turned into a send-down. Waivers may still be in play.",
                        cause_type="AHL_SENDDOWN",
                        category="league",
                        heat=40,
                        team_id=tid,
                        stable_key=stable,
                    )
                    _mark_fired(session, stable, day, "minor", 0)
                    emitted += 1
        snap[tid] = ahl
        session._ahl_roster_snapshot = snap
        if emitted >= 5:
            break
    return emitted


def apply_matchup_to_scales(
    session: Any,
    hid: str,
    aid: str,
    h_scale: float,
    a_scale: float,
    game_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float, Dict[str, Any]]:
    """Fold locker-room matchup context into the live strength scales."""
    matchup = build_universe_matchup_context(session, str(hid), str(aid), game_meta)
    applied = apply_universe_matchup_context(
        {"home_win_probability": 0.5, "away_win_probability": 0.5},
        matchup,
    )
    delta = float(matchup.get("home_win_probability_delta") or 0.0)
    return (
        max(0.90, min(1.10, float(h_scale) * (1.0 + delta))),
        max(0.90, min(1.10, float(a_scale) * (1.0 - delta))),
        applied,
    )


def ensure_player_agents(session: Any, rng: random.Random) -> int:
    """Mirror each player's real agent (player_agent_engine) into the storyline ledger."""
    from app.sim_engine.franchise.player_agent_engine import ensure_player_agent  # noqa: WPS433

    rel = dict(getattr(session, "agent_relationships", None) or {})
    assigned = 0
    for _tid, player in _u_all_players(session):
        pid = str(getattr(player, "id", "") or "")
        if not pid:
            continue
        try:
            aid = str((ensure_player_agent(player, session) or {}).get("id") or "")
        except Exception:
            aid = ""
        if aid not in _AGENT_BY_ID:
            if pid in rel:
                continue
            aid = rng.choice(PLAYER_AGENTS)["id"]
        row = dict(rel.get(pid) or {"trust": 0.55, "gm_trust": 0.5})
        if row.get("agent_id") == aid:
            continue
        row["agent_id"] = aid  # also repairs saves where the two ledgers disagreed
        rel[pid] = row
        assigned += 1
    session.agent_relationships = rel
    return assigned


# ---------------------------------------------------------------------------
# Gossip desk: the stuff people actually talk about. Every item is built from
# real state (contract years, trust in the coach / GM, room tension, family
# life, personality), carries a source and a credibility, and reads as a rumour,
# not a box-score recap.
# ---------------------------------------------------------------------------

GOSSIP_DAILY_MAX = 2
GOSSIP_PLAYER_GAP_DAYS = 12
GOSSIP_KIND_PLAYER_GAP_DAYS = 60

_GOSSIP_WRITER = {
    "local": "morin", "trade": "ellison", "money": "reid", "conduct": "lee", "room": "beaumont",
}


def _gossip_writer(kind_group: str, user_team: bool) -> Dict[str, Any]:
    wid = "morin" if user_team and kind_group in ("local", "room") else _GOSSIP_WRITER.get(kind_group, "ellison")
    return next((w for w in BEAT_WRITERS if w["id"] == wid), BEAT_WRITERS[1])


def _gossip_recent_results(session: Any, team_id: str, n: int = 5) -> List[bool]:
    out: List[bool] = []
    for box in reversed(list(getattr(session, "game_results", None) or [])[-400:]):
        if not isinstance(box, dict):
            continue
        hid, aid = str(box.get("home_id") or ""), str(box.get("away_id") or "")
        if team_id not in (hid, aid):
            continue
        hg, ag = int(box.get("home_goals") or 0), int(box.get("away_goals") or 0)
        out.append((hg > ag) if team_id == hid else (ag > hg))
        if len(out) >= n:
            break
    return out


def _gossip_candidates(session: Any, rng: random.Random) -> List[Dict[str, Any]]:
    entities = getattr(session, "universe_players", None) or {}
    team_by_id = getattr(session, "team_by_id", None) or {}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    cands: List[Dict[str, Any]] = []
    team_ids = [str(t) for t in team_by_id.keys()]

    def city_of(tid: str) -> str:
        t = team_by_id.get(str(tid))
        return str(getattr(t, "city", "") or _team_display(session, tid))

    def v(*opts: str) -> str:
        return rng.choice(opts)

    def add(kind: str, group: str, e: Dict[str, Any], weight: float, headline: str, summary: str, cred: int,
            tone: str = "neutral", others: Optional[List[str]] = None, evidence: Optional[Dict[str, Any]] = None) -> None:
        tid = str(e.get("team_id") or "")
        star = float(e.get("overall") or 0)
        w = weight * (1.0 + max(0.0, star - 78.0) / 8.0) * (2.6 if tid == user_tid else 1.0)
        cands.append({
            "kind": kind, "group": group, "entity": e, "weight": w, "headline": headline, "summary": summary,
            "credibility": cred, "tone": tone, "others": list(others or []), "evidence": dict(evidence or {}),
        })

    for e in entities.values():
        if not isinstance(e, dict) or not e.get("active_roster", True):
            continue
        tid = str(e.get("team_id") or "")
        if tid not in team_by_id:
            continue
        name = str(e.get("player_name") or "")
        if not name:
            continue
        first = name.split()[0]
        last = name.split()[-1]
        ovr = float(e.get("overall") or 0)
        age = float(e.get("age") or (e.get("identity") or {}).get("age") or 27)
        st = e.get("state") or {}
        pers = e.get("personality") or {}
        life = e.get("life") or {}
        social = e.get("social") or {}
        model = ((e.get("concerns") or {}).get("contract") or {}).get("model") or {}
        years_left = float(model.get("years_left", 3) or 3)
        market_gap = float(model.get("market_gap", 0) or 0)
        city = city_of(tid)
        team = _team_display(session, tid)
        partner = life.get("partner") or {}
        pos = str(e.get("position") or "")
        pos_word = "goalie" if pos == "G" else "defenceman" if pos == "D" else "forward"
        notable = ovr >= 76 or tid == user_tid

        if not notable:
            continue
        # Contract-year star who isn't rooted in the city: the classic listing rumour.
        if years_left <= 1 and ovr >= 80 and float(life.get("city_attachment", 60) or 60) < 58:
            what = "his place in " + city + " quietly hit the market" if life.get("home_owned") else "he hasn't renewed the lease on his " + city + " condo"
            add("house_listing", "trade", e, 1.4,
                v(f"Is {name} packing? Word is {what}",
                  f"{name} isn't putting down roots in {city}, and people are noticing",
                  f"Real-estate chatter follows {name}: {what}"),
                f"With {int(max(0, years_left))} year{'s' if years_left != 1 else ''} left on his deal, {name} isn't putting down roots. "
                f"People close to him say {city} never fully felt like home. It proves nothing, but agents notice this stuff.",
                45, evidence={"years_left": years_left, "city_attachment": life.get("city_attachment")})
        # Underpaid star near the end of his deal: agent seen with another club.
        if years_left <= 1 and ovr >= 82 and market_gap >= 0.12:
            rival_tid = rng.choice([t for t in team_ids if t != tid] or [tid])
            rival = _team_display(session, rival_tid)
            add("agent_dinner", "trade", e, 1.3,
                f"{name}'s agent spotted at dinner with {rival} brass",
                f"It could be about another client. It probably isn't only that. {name} is outplaying his contract by a wide margin "
                f"and his camp knows exactly what the open market would pay a {pos_word} like him.",
                40, evidence={"market_gap": round(market_gap, 2), "rival": rival})
        # Doesn't rate the coach.
        if float(st.get("coach_trust", 60) or 60) < 30 and ovr >= 78:
            add("coach_tuned_out", "room", e, 1.2,
                v(f"Has {name} tuned out the {team} coaching staff?",
                  f"Frosty: {name} and the {team} bench aren't on the same page",
                  f"{name} skipped the optional skate again, and the coaches noticed"),
                v(f"Two people around the team describe the relationship as 'polite at best'. {first} has stopped staying after practice "
                  f"for the extra video sessions he used to ask for.",
                  f"Nobody is saying it on the record, but {first} and the staff disagree about how he's being used, and the body language "
                  f"at practice says the rest."),
                55, tone="negative", evidence={"coach_trust": st.get("coach_trust")})
        # Unhappy with management.
        if float(st.get("gm_trust", 60) or 60) < 33 and ovr >= 80:
            add("front_office_rift", "room", e, 1.1,
                f"{name} privately frustrated with the front office",
                f"Nothing public yet, but {first} has told people he feels out of the loop on where this is going. "
                f"His camp has started asking pointed questions about the plan.",
                50, tone="negative", evidence={"gm_trust": st.get("gm_trust")})
        # Family not settled.
        if partner and float(partner.get("city_satisfaction", 60) or 60) < 45:
            add("family_city", "local", e, 0.9,
                f"Family not sold on {city}? Questions about {name}'s long-term fit",
                f"Friends of the family say the move has been hard at home. It's the kind of thing that never shows up "
                f"in a box score and decides where a player signs next.",
                50, evidence={"partner_city_satisfaction": partner.get("city_satisfaction")})
        # Out late after a loss.
        last5 = _gossip_recent_results(session, tid, 3)
        if (last5 and not last5[0] and float(pers.get("professionalism", 50) or 50) < 35
                and float(pers.get("sociability", 50) or 50) >= 65 and age <= 29):
            add("late_night", "conduct", e, 0.9,
                f"{name} spotted out late after the loss",
                f"Photos from a downtown spot are making the rounds. Nothing illegal, nothing crazy, just a bad look for a team "
                f"that is supposed to be grinding. Expect the coach to be asked about it.",
                35, tone="negative", evidence={"professionalism": pers.get("professionalism")})
        # Hit "like" on the wrong post.
        if (str(social.get("style") or "") in ("online", "playful") and float(st.get("morale", 60) or 60) < 45
                and float(pers.get("ego", 50) or 50) >= 60):
            add("social_like", "local", e, 1.0,
                f"{name} 'liked' a fan post ripping the team, then unliked it",
                f"Screenshots live forever. The post went after the coaching and the lineup choices, and {first}'s like sat there "
                f"for about twenty minutes. His account says it was an accident.",
                70, evidence={"morale": st.get("morale"), "handle": social.get("handle")})
        # Freezing out the media.
        if float(st.get("media_stress", 40) or 40) >= 76 and float(pers.get("media_savvy", 50) or 50) < 35:
            add("media_freeze", "local", e, 0.8,
                v(f"{name} is freezing out the local media",
                  f"Six words in four days: {name}'s cold war with the press",
                  f"{name} walked out of another scrum after one question"),
                v(f"Three straight days of 'no comment' and one very short scrum. Reporters who cover the team say the relationship "
                  f"has gone cold since a story he didn't like.",
                  f"The team's media staff have started steering reporters elsewhere. {first} feels the coverage has been unfair, "
                  f"and he's done pretending otherwise."),
                65, tone="negative", evidence={"media_stress": st.get("media_stress")})
        # Contract-year money talk.
        if years_left <= 1 and float(pers.get("money_focus", 50) or 50) >= 70 and ovr >= 80:
            add("big_number", "money", e, 1.1,
                v(f"{name}'s camp is floating a big number",
                  f"Sticker shock: what {name}'s side wants on his next deal",
                  f"{name} isn't giving anyone a discount, his camp signals"),
                f"League sources say the ask would put {first} among the highest-paid {pos_word}s in the league. "
                f"Opening asks are always high, but this one is meant to send a message.",
                45, evidence={"money_focus": pers.get("money_focus"), "years_left": years_left})
        # Young star everyone is talking about (positive gossip).
        if age <= 22 and ovr >= 76 and float(pers.get("sociability", 50) or 50) >= 55:
            add("it_kid", "local", e, 0.7,
                v(f"{city}'s newest celebrity: {name} can't buy his own coffee anymore",
                  f"{name} is the hottest ticket in {city}, on and off the ice",
                  f"Billboards, endorsements and a fan club: {name}'s life just changed"),
                v(f"Billboards, a local commercial and a line of fans at every morning skate. Teammates have started calling him "
                  f"'the mayor'. So far it hasn't gone to his head.",
                  f"A local restaurant named a burger after him and his jersey is the top seller in the team shop. The veterans are "
                  f"making sure he still carries the pucks."),
                70, tone="positive", evidence={"age": age})
        # Life news (positive).
        rs = str(life.get("relationship_status") or "")
        if rs == "partnered" and age >= 24 and rng.random() < 0.04:
            add("engaged", "local", e, 0.5,
                f"{name} is engaged, according to people close to him",
                f"He hasn't said anything publicly, but a ring was spotted at the team's family skate. Congratulations are "
                f"apparently in order.",
                60, tone="positive")
        elif rs == "family_household" and int(life.get("dependents") or 0) <= 1 and 25 <= age <= 34 and rng.random() < 0.03:
            add("baby_news", "local", e, 0.5,
                f"{name} and his partner are expecting, per friends of the family",
                f"Teammates have already started the baby-gift group chat. {first} may miss a game or two around the due date.",
                60, tone="positive")

    # Room relationships: feuds and odd couples.
    rooms = getattr(session, "universe_locker_rooms", None) or {}
    for rtid, room in rooms.items():
        rels = (room or {}).get("relationships") or {}
        if not isinstance(rels, dict) or str(rtid) not in team_by_id:
            continue
        team = _team_display(session, str(rtid))
        worst = max((r for r in rels.values() if isinstance(r, dict)), key=lambda r: float(r.get("tension", 0) or 0), default=None)
        best = max((r for r in rels.values() if isinstance(r, dict)), key=lambda r: float(r.get("chemistry", 0) or 0), default=None)
        for rel in [r for r in (worst, best) if r is not None]:
            if not isinstance(rel, dict):
                continue
            ids = list(rel.get("player_ids") or [])
            if len(ids) != 2:
                continue
            a, b = entities.get(str(ids[0])), entities.get(str(ids[1]))
            if not (isinstance(a, dict) and isinstance(b, dict)):
                continue
            if not (a.get("active_roster", True) and b.get("active_roster", True)):
                continue
            an, bn = str(a.get("player_name") or ""), str(b.get("player_name") or "")
            if not an or not bn:
                continue
            tension = float(rel.get("tension", 0) or 0)
            chem = float(rel.get("chemistry", 0) or 0)
            if rel is worst and tension >= 57:
                lead = a if float(a.get("overall") or 0) >= float(b.get("overall") or 0) else b
                add("not_speaking", "room", lead, 1.5,
                    v(f"{an} and {bn} aren't on speaking terms, sources say",
                      f"Cold war in the {team} room: {an} vs. {bn}",
                      f"{an} and {bn} had words at practice, and it hasn't blown over"),
                    f"Something happened between the two {team} teammates, and nobody in the room wants to say what. "
                    f"They've stopped sitting together on the plane and the coaches have quietly split them up in drills.",
                    50, tone="negative", others=[str(b.get("player_id") if lead is a else a.get("player_id"))],
                    evidence={"tension": round(tension, 1)})
            elif rel is best and chem >= 74:
                lead = a if float(a.get("overall") or 0) >= float(b.get("overall") or 0) else b
                add("odd_couple", "room", lead, 0.6,
                    v(f"Inseparable: {an} and {bn} are the {team}' odd couple",
                      f"The {team}' best friendship: {an} and {bn}",
                      f"{an} and {bn} are running the {team} room's group chat"),
                    f"Same car to the rink, same pre-game meal, same terrible playlist. Teammates say the friendship is a big "
                    f"part of why the room feels loose this year.",
                    75, tone="positive", others=[str(b.get("player_id") if lead is a else a.get("player_id"))],
                    evidence={"chemistry": round(chem, 1)})

    # A skid triggers a players-only meeting.
    for tid in team_ids:
        res = _gossip_recent_results(session, tid, 5)
        if len(res) >= 5 and sum(1 for r in res if not r) >= 4:
            room = rooms.get(tid) or {}
            leaders = [entities.get(str(x)) for x in (room.get("leadership_group") or [])]
            leaders = [x for x in leaders if isinstance(x, dict)]
            if not leaders:
                continue
            lead = max(leaders, key=lambda x: float((x.get("personality") or {}).get("leadership", 0) or 0))
            team = _team_display(session, tid)
            add("players_only", "room", lead, 1.3,
                f"Players-only meeting called after the {team} skid",
                f"The coaches were asked to leave the room. {lead.get('player_name')} did most of the talking, and the door "
                f"stayed shut for a while. One player called it 'overdue'.",
                65, evidence={"last5": "".join("W" if r else "L" for r in res)})
    return cands


def emit_gossip_storylines(session: Any, rng: random.Random) -> int:
    """At most a couple of real gossip items a day, weighted toward your team and stars."""
    day, _iso, season = _u_current_meta(session)
    book = getattr(session, "_gossip_book", None)
    if not isinstance(book, dict) or book.get("season") != season:
        book = {"season": season, "player": {}, "kind": {}, "day": -1, "today": 0}
    if book.get("day") != day:
        book["day"], book["today"] = day, 0
    if book["today"] >= GOSSIP_DAILY_MAX:
        return 0
    # Roughly 1.3 items a day; quiet days happen.
    want = 0 if rng.random() < 0.25 else (1 if rng.random() < 0.6 else 2)
    want = min(want, GOSSIP_DAILY_MAX - book["today"])
    if want <= 0:
        try:
            session._gossip_book = book
        except Exception:
            pass
        return 0
    pool = []
    for c in _gossip_candidates(session, rng):
        pid = str(c["entity"].get("player_id") or "")
        if day - int(book["player"].get(pid, -999)) < GOSSIP_PLAYER_GAP_DAYS:
            continue
        if day - int(book["kind"].get(f"{c['kind']}|{pid}", -999)) < GOSSIP_KIND_PLAYER_GAP_DAYS:
            continue
        pool.append(c)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    recent = list(book.get("recent_kinds") or [])
    emitted = 0
    while pool and emitted < want:
        # Variety: a kind that ran recently is much less likely to run again.
        weights = [max(0.01, c["weight"]) * (0.3 ** recent.count(c["kind"])) for c in pool]
        pick = rng.choices(pool, weights=weights, k=1)[0]
        recent = (recent + [pick["kind"]])[-10:]
        e = pick["entity"]
        pid = str(e.get("player_id") or "")
        tid = str(e.get("team_id") or "")
        writer = _gossip_writer(pick["group"], tid == user_tid)
        cred = int(pick["credibility"])
        stable = f"gossip|{pick['kind']}|{pid}|{season}|{day}"
        row = _emit_public(
            session,
            headline=pick["headline"],
            summary=pick["summary"],
            cause_type="GOSSIP",
            category="gossip",
            heat=48 + (10 if tid == user_tid else 0) + (8 if pick["tone"] == "negative" else 0),
            team_id=tid,
            player_id=pid,
            player_name=str(e.get("player_name") or ""),
            evidence={**pick["evidence"], "gossip_kind": pick["kind"], "credibility": cred},
            knowledge_type="claim",
            public_level="rumour",
            reporter=writer,
            stable_key=stable,
            extra={
                "tone": pick["tone"],
                "credibility": cred,
                "gossip_kind": pick["kind"],
                "participants": [pid] + [str(o) for o in pick["others"]],
                "event_tier": "minor",
            },
        )
        book["player"][pid] = day
        for o in pick["others"]:
            book["player"][str(o)] = day
        book["kind"][f"{pick['kind']}|{pid}"] = day
        emitted += 1
        pool = [c for c in pool if str(c["entity"].get("player_id") or "") != pid and pid not in c["others"]]
    book["today"] += emitted
    book["recent_kinds"] = recent
    try:
        session._gossip_book = book
    except Exception:
        pass
    return emitted


def _daily_issue_pass(session: Any, r: random.Random) -> int:
    try:
        from app.sim_engine.franchise.player_directives import daily_issue_pass  # noqa: WPS433

        return int(daily_issue_pass(session, r) or 0)
    except Exception:
        return 0


def run_coverage_daily_pass(session: Any, rng: Optional[random.Random] = None) -> Dict[str, int]:
    r = rng or random.Random()
    entities = _u_sync_player_entities(session)
    for tid, player in _u_all_players(session):
        pid = str(getattr(player, "id", "") or "")
        entity = entities.get(pid)
        if entity:
            refresh_entity_from_player(session, str(tid), player, entity)
    ensure_player_agents(session, r)
    return {
        "concerns": emit_concern_threshold_storylines(session, r),
        "form": emit_rolling_form_storylines(session),
        "cpu_rumors": publish_cpu_interaction_rumors(session, r),
        "social": emit_league_social(session, r),
        "org_desk": emit_org_desk_storylines(session, r),
        "gossip": emit_gossip_storylines(session, r),
        "issues": _daily_issue_pass(session, r),
        "agents": len(getattr(session, "agent_relationships", None) or {}),
    }


def coverage_payload_fields(session: Any) -> Dict[str, Any]:
    entities = getattr(session, "universe_players", None) or {}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    dossiers = []
    for entity in entities.values():
        if str(entity.get("team_id") or "") != user_tid:
            continue
        if not bool(entity.get("active_roster", True)):
            continue
        dossiers.append(
            {
                "player_id": entity.get("player_id"),
                "player_name": entity.get("player_name"),
                "identity": entity.get("identity") or {},
                "wants": entity.get("top_concerns") or [],
                "trusts": entity.get("trusts") or {},
                "remembers": list(entity.get("memories") or [])[-6:],
                "reputation": list(entity.get("reputation_tags") or entity.get("personality_tags") or []),
                "personality_tags": entity.get("personality_tags") or [],
                "niches": [n.get("label") for n in (entity.get("niche_abilities") or []) if n.get("label")],
                "overall": entity.get("overall"),
                "position": entity.get("position"),
            }
        )
    dossiers.sort(key=lambda row: (-float(row.get("overall") or 0), str(row.get("player_name") or "")))
    graph = list(getattr(session, "knowledge_graph", None) or [])
    return {
        "beat_writers": list(BEAT_WRITERS),
        "player_dossiers": dossiers[:28],
        "insider_items": graph[-80:],
        "knowledge_graph": graph[-80:],
    }
