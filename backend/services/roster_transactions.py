"""One set of rules for every automatic call-up and send-down.

Injury recalls, emergency goalies, injury-popup call-ups and overflow cuts each had
their own copy of "take the best AHL player, drop the worst NHL player". The copies
disagreed: injured players were recalled, no-move players were demoted, waivers were
skipped and recalled skaters never went back. They all go through here now.

* Up: healthy, on an NHL contract, fits under the cap.
* Room: long injuries go on IR first; then a spare who does not need waivers.
* Down: never a no-move, injured, protected or needed player. The user's club never
  exposes anyone to waivers by itself, unless the GM handed depth moves to the staff.
* The lineup the club already runs is kept: its regulars are the last to go down.
* Emergency recalls go back once the regulars are healthy; healed players leave IR.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

_log = logging.getLogger(__name__)

DRESS_MIN = {"F": 12, "D": 6, "G": 2}
IR_MIN_GAMES = 3          # shorter injuries stay on the active roster when possible
WAIVER_PENALTY = 3.0      # rating points a club gives up to keep a man off the wire
PROSPECT_KEEP = 4.0       # and to keep a developing kid with the club
DEPTH_MAX_OVR = 80.0      # staff may move players below this without asking the GM
DEPTH_MAX_CAP_M = 1.5


def _league(session: Any) -> Any:
    return getattr(getattr(session, "sim", None), "league", None)


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")


def is_user_club(session: Any, team: Any) -> bool:
    return bool(_tid(team)) and _tid(team) == str(getattr(session, "user_team_id", "") or "")


def active_roster(team: Any) -> List[Any]:
    from services.roster_compliance import iter_active_nhl_roster

    return iter_active_nhl_roster(team)


def roster_full(team: Any) -> bool:
    from services.roster_compliance import ACTIVE_ROSTER_MAX

    return len(active_roster(team)) >= ACTIVE_ROSTER_MAX


def healthy_active(team: Any, bucket: Optional[str] = None) -> List[Any]:
    from services.lineup_integrity import is_available, position_bucket

    return [p for p in active_roster(team) if is_available(p) and (bucket is None or position_bucket(p) == bucket)]


def _sync_cap(team: Any, league: Any) -> None:
    try:
        from services.contract_economy import sync_team_cap_fields

        sync_team_cap_fields(team, league)
    except Exception:
        _log.debug("cap sync failed", exc_info=True)


def _cap_fits(session: Any, team: Any, player: Any) -> bool:
    from services.roster_moves import _call_up_cap_block

    return _call_up_cap_block(session, team, _league(session), player) is None


# ── Injured reserve ────────────────────────────────────────────────────────

def _games_out(player: Any) -> int:
    try:
        return int(getattr(player, "_world_injury_games_remaining", 0) or 0)
    except (TypeError, ValueError):
        return 0


def place_on_ir(team: Any, player: Any, league: Any = None, *, auto: bool = True) -> None:
    player.on_ir = True
    player._auto_ir = bool(auto)
    listed = list(getattr(team, "injured_reserve", None) or [])
    if not any(p is player for p in listed):
        listed.append(player)
    team.injured_reserve = listed
    _sync_cap(team, league)


def activate_healthy_from_ir(team: Any, league: Any = None) -> List[Any]:
    """Healed players come off IR. The flag used to stay on for good, so a healthy
    player dressed every night without counting toward the 23."""
    from services.lineup_integrity import is_injured

    listed = list(getattr(team, "injured_reserve", None) or [])
    club = list(getattr(team, "roster", None) or [])
    back = [
        p for p in club
        if (getattr(p, "on_ir", False) or any(x is p for x in listed)) and not is_injured(p)
    ]
    for p in back:
        p.on_ir = False
        p._auto_ir = False
    # Drop healed players and anyone who has left the NHL list (traded, sent down).
    keep = [p for p in listed if not any(x is p for x in back) and any(x is p for x in club)]
    if back or len(keep) != len(listed):
        team.injured_reserve = keep
        _sync_cap(team, league)
    return back


def _hurt(team: Any, bucket: str) -> List[Any]:
    from services.lineup_integrity import is_dressable, is_injured, position_bucket

    return [
        p for p in list(getattr(team, "roster", None) or [])
        if is_dressable(p) and is_injured(p) and position_bucket(p) == bucket
    ]


def _ir_candidate(team: Any, min_games: int) -> Optional[Any]:
    from services.lineup_integrity import is_injured

    hurt = [p for p in active_roster(team) if is_injured(p) and _games_out(p) >= min_games]
    return max(hurt, key=_games_out) if hurt else None


# ── Down ───────────────────────────────────────────────────────────────────

def pick_send_down(
    session: Any,
    team: Any,
    *,
    protect: Iterable[str] = (),
    exempt_only: bool = True,
    exclude_buckets: Iterable[str] = (),
    depth_only: bool = False,
) -> Optional[Any]:
    """The spare the club would assign, leaving 12F / 6D / 2G healthy.

    ``depth_only`` limits it to cheap depth players (the staff's own calls on the GM's club).
    """
    from services.contract_economy import has_nmc, is_core_player_protected, is_waiver_exempt
    from services.lineup_integrity import canonical_id, player_key, player_ovr, position_bucket

    league = _league(session)
    keep = {canonical_id(x) for x in protect if x} | {str(x) for x in protect if x}
    healthy = healthy_active(team)
    count = {b: sum(1 for p in healthy if position_bucket(p) == b) for b in DRESS_MIN}
    best: Optional[Tuple[float, Any]] = None
    for p in healthy:
        b = position_bucket(p)
        if b not in DRESS_MIN or b in set(exclude_buckets) or count[b] <= DRESS_MIN[b]:
            continue
        if player_key(p) in keep or str(getattr(p, "id", "") or "") in keep:
            continue
        if has_nmc(p) or is_core_player_protected(p, team, league):
            continue
        exempt = bool(is_waiver_exempt(p, team, league))
        if exempt_only and not exempt:
            continue
        if depth_only and not is_depth_player(p):
            continue
        score = player_ovr(p) + (0.0 if exempt else WAIVER_PENALTY)
        if is_prospect(p):
            score += PROSPECT_KEEP  # a kid being brought along isn't the first one out
        if best is None or score < best[0]:
            best = (score, p)
    return best[1] if best else None


def lineup_regulars(session: Any, team: Any) -> set:
    """Everyone the club's own lineup dresses: the GM's saved sheet, or a CPU club's last game."""
    if is_user_club(session, team):
        from services.lineup_integrity import _saved_sheet_ids

        return set(_saved_sheet_ids(session))
    return set(getattr(team, "_last_dressed_ids", None) or ())


def assign_down(session: Any, team: Any, player: Any, *, level: str = "ahl") -> bool:
    """Send a player down. Anyone who needs waivers goes on the wire (staff calls only)."""
    from services.contract_economy import is_waiver_exempt
    from services.lineup_integrity import _assign_affiliate

    league = _league(session)
    emergency = bool(getattr(player, "_emergency_recall", None) or getattr(player, "_emergency_goalie_recall", None))
    if not emergency and not is_waiver_exempt(player, team, league):
        if is_user_club(session, team) and not (staff_handles_moves(session) and is_depth_player(player)):
            return False
        from services.waivers import _in_season, place_on_waivers

        if _in_season(session):
            return bool(place_on_waivers(session, team, player, reason="cpu_roster_move", manual=False).get("ok"))
    if not any(p is player for p in list(getattr(team, "roster", None) or [])):
        return False
    team.roster = [p for p in team.roster if p is not player]
    attr = f"{level}_roster"
    team_list = [p for p in list(getattr(team, attr, None) or []) if p is not player]
    team_list.append(player)
    setattr(team, attr, team_list)
    player.is_buried = False
    player.buried = False
    _assign_affiliate(player, team, level)
    clear_emergency(player)
    _sync_cap(team, league)
    _log_move(player, "senddown", f"Sent to the {level.upper()}", team)
    return True


def _log_move(player: Any, kind: str, text: str, team: Any) -> None:
    from services.contract_economy import append_player_transaction

    append_player_transaction(player, kind=kind, summary=text, team_id=_tid(team))


def clear_emergency(player: Any) -> None:
    """A GM move (or the end of the emergency) settles where he belongs."""
    for attr in ("_emergency_recall", "_emergency_goalie_recall"):
        if getattr(player, attr, None):
            setattr(player, attr, None)


# ── Up ─────────────────────────────────────────────────────────────────────

def recall_candidates(team: Any, bucket: Optional[str] = None) -> List[Tuple[str, Any]]:
    """Healthy affiliate players on NHL contracts, best first."""
    from services.contract_economy import uses_nhl_contract_slot
    from services.lineup_integrity import is_injured, is_suspended, player_ovr, position_bucket

    rows = []
    for attr in ("ahl_roster", "echl_roster"):
        for p in list(getattr(team, attr, None) or []):
            if getattr(p, "retired", False) or is_injured(p) or is_suspended(p):
                continue
            if position_bucket(p) != bucket and (bucket is not None or position_bucket(p) == "G"):
                continue  # an open call-up means a skater, never a third goalie
            rows.append((attr, p))
    signed = [r for r in rows if uses_nhl_contract_slot(r[1])]
    # A minor-league goalie may fill in: the club can't play with fewer than two.
    pool = signed or (rows if bucket == "G" else [])
    return sorted(pool, key=lambda r: -player_ovr(r[1]))


def waiver_spare(session: Any, team: Any, *, protect: Iterable[str] = (), exclude_buckets: Iterable[str] = ()) -> Optional[Any]:
    """Who must go on waivers to open a spot, or None when a spot opens without that."""
    if not roster_full(team) or _ir_candidate(team, 1) is not None:
        return None
    if pick_send_down(session, team, protect=protect, exclude_buckets=exclude_buckets) is not None:
        return None
    # Spares first; a player in the lineup only when there is no spare at all.
    return pick_send_down(session, team, protect=protect, exempt_only=False, exclude_buckets=exclude_buckets) or pick_send_down(
        session, team, exempt_only=False, exclude_buckets=exclude_buckets
    )


def make_room(
    session: Any, team: Any, *, protect: Iterable[str] = (), exclude_buckets: Iterable[str] = (), use_waivers: bool = False
) -> Tuple[bool, List[Dict[str, Any]]]:
    """Open one spot on a full roster: IR, then a waiver-exempt spare, then short IR."""
    from services.lineup_integrity import player_key, player_name, position_bucket

    if not roster_full(team):
        return True, []
    league = _league(session)

    def row(p: Any, to: str) -> Dict[str, Any]:
        return {"player_id": player_key(p), "player_name": player_name(p), "bucket": position_bucket(p), "to": to}

    hurt = _ir_candidate(team, IR_MIN_GAMES)
    if hurt is None:
        spare = pick_send_down(session, team, protect=protect, exclude_buckets=exclude_buckets)
        if spare is not None and assign_down(session, team, spare):
            return not roster_full(team), [row(spare, "ahl")]
        hurt = _ir_candidate(team, 1)
    if hurt is not None:
        place_on_ir(team, hurt, league)
        return not roster_full(team), [row(hurt, "ir")]
    staff_call = is_user_club(session, team) and staff_handles_moves(session)
    if staff_call or not is_user_club(session, team):
        spare = pick_send_down(
            session, team, protect=protect, exempt_only=False, exclude_buckets=exclude_buckets, depth_only=staff_call
        )
        if spare is not None and assign_down(session, team, spare):
            return not roster_full(team), [row(spare, "waivers")]
    if is_user_club(session, team) and use_waivers:
        # A club can't dress one goalie. The card told the GM who goes, so he said yes to this.
        spare = waiver_spare(session, team, protect=protect, exclude_buckets=exclude_buckets)
        if spare is not None:
            from services.waivers import place_on_waivers

            if place_on_waivers(session, team, spare, reason="room_for_goalie").get("ok"):
                return not roster_full(team), [row(spare, "waivers")]
    return False, []


def recall(
    session: Any, team: Any, bucket: Optional[str] = None, *, protect: Iterable[str] = (), reason: str = "injury",
    player_id: str = "",
) -> Dict[str, Any]:
    """Emergency recall: best healthy affiliate player who fits, making room if needed."""
    from services.contract_economy import _recall_affiliate_player
    from services.lineup_integrity import player_key, player_name, player_ovr, position_bucket

    pool = recall_candidates(team, bucket)
    if player_id:
        # The GM named him. Never bring up someone else in his place.
        pool = [r for r in pool if str(getattr(r[1], "id", "") or "") == str(player_id)]
        if not pool:
            return {"ok": False, "reason": "he is no longer available"}
    protect = {*protect, *lineup_regulars(session, team)}
    if not pool:
        return {"ok": False, "reason": f"no_affiliate_{bucket.lower()}" if bucket else "no_healthy_affiliate"}
    # Check the player exists before anyone is moved out for him.
    room, moved = make_room(session, team, protect=protect, exclude_buckets=(bucket,) if bucket else (), use_waivers=bucket == "G")
    if not room and not is_user_club(session, team):
        room, more = make_room(session, team, exclude_buckets=(bucket,) if bucket else ())
        moved = moved + more
    if not room:
        return {"ok": False, "reason": "nhl_roster_full_no_demotion", "corresponding": moved}
    fits = [r for r in pool if _cap_fits(session, team, r[1])]
    if not fits and bucket == "G":
        # The league grants a cap exception for a goalie emergency: take the cheapest.
        from app.sim_engine.economy.cap_engine import player_cap_hit_millions

        fits = [min(pool, key=lambda r: float(player_cap_hit_millions(r[1]) or 0.0))]
    if not fits:
        # Nobody affordable: put the spare back rather than play a man short for nothing.
        for m in [m for m in moved if m["to"] == "ahl"]:
            back = next((p for p in list(getattr(team, "ahl_roster", None) or []) if player_key(p) == m["player_id"]), None)
            if back is not None and _recall_affiliate_player(team, back, _league(session), "ahl_roster"):
                moved.remove(m)
        return {"ok": False, "reason": "no_cap_space", "corresponding": moved}
    attr, pick = fits[0]
    if not _recall_affiliate_player(team, pick, _league(session), attr):
        return {"ok": False, "reason": "recall_failed", "corresponding": moved}
    flag = {
        "from": attr,
        "day": int(getattr(session, "calendar_cursor", 0) or 0),
        "hurt": len(_hurt(team, position_bucket(pick))),
    }
    pick._emergency_recall = flag
    if bucket == "G":
        pick._emergency_goalie_recall = flag
    down = next((m for m in moved if m["to"] != "ir"), None)
    result = {
        "ok": True,
        "player_id": str(getattr(pick, "id", "") or ""),
        "player_key": player_key(pick),
        "name": player_name(pick),
        "ovr": round(player_ovr(pick)),
        "from": attr,
        "headline": f"Called up {player_name(pick)} from {'ECHL' if attr == 'echl_roster' else 'AHL'}",
        "demoted_player_id": down["player_id"] if down else "",
        "corresponding": moved,
    }
    _log_move(pick, "callup", f"Called up from the {'ECHL' if attr == 'echl_roster' else 'AHL'}", team)
    if is_user_club(session, team):
        _note_recall(session, result, reason)
    return result


def _note_recall(session: Any, res: Dict[str, Any], reason: str) -> None:
    from services.lineup_integrity import note_user_roster_move

    level = "ECHL" if res["from"] == "echl_roster" else "AHL"
    text = f"STAFF: {res['name']} ({res['ovr']}) recalled from the {level} to cover an {reason}."
    for m in res.get("corresponding") or []:
        text += f" {m['player_name']} " + (
            "goes on injured reserve." if m["to"] == "ir" else "goes on waivers." if m["to"] == "waivers" else "is assigned to the AHL."
        )
    note_user_roster_move(session, text + " He goes back when the regulars are healthy.", headline="Emergency recall")
    session._roster_revision = int(getattr(session, "_roster_revision", 0) or 0) + 1


def return_emergency_recalls(session: Any, team: Any, *, protect: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """Emergency recalls go back once their position is covered without them."""
    from services.lineup_integrity import canonical_id, note_user_roster_move, player_key, player_name, player_ovr, position_bucket

    from services.roster_compliance import ACTIVE_ROSTER_MAX

    keep = {canonical_id(x) for x in protect if x} | {str(x) for x in protect if x}
    out: List[Dict[str, Any]] = []
    if not any(
        getattr(p, "_emergency_recall", None) or getattr(p, "_emergency_goalie_recall", None)
        for p in list(getattr(team, "roster", None) or [])
    ):
        return out
    flagged = [
        p for p in healthy_active(team)
        if getattr(p, "_emergency_recall", None) or getattr(p, "_emergency_goalie_recall", None)
    ]
    for p in sorted(flagged, key=player_ovr):
        b = position_bucket(p)
        if player_key(p) in keep or len(healthy_active(team, b)) <= DRESS_MIN.get(b, 0):
            continue
        flag = getattr(p, "_emergency_recall", None) or getattr(p, "_emergency_goalie_recall", None) or {}
        # Someone at his position has to be back since the recall (unless we're over 23).
        hurt = len(_hurt(team, b))
        if hurt and hurt >= int(flag.get("hurt") or 0) and "hurt" in flag and len(active_roster(team)) <= ACTIVE_ROSTER_MAX:
            continue
        level = "echl" if str(flag.get("from") or "") == "echl_roster" else "ahl"
        if not assign_down(session, team, p, level=level):
            continue
        out.append({"player_id": player_key(p), "player_name": player_name(p), "bucket": b, "to": level})
        if is_user_club(session, team):
            note_user_roster_move(
                session,
                f"STAFF: {player_name(p)} returned to the {level.upper()}. The regulars are healthy again.",
                headline="Emergency recall over",
            )
            session._roster_revision = int(getattr(session, "_roster_revision", 0) or 0) + 1
    return out


def balance_club(session: Any, team: Any, *, protect: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """Daily pass for one club: IR returns, injury cover, then over-the-limit cuts."""
    from services.lineup_integrity import is_injured, note_user_roster_move, player_name, position_bucket

    if team is None:
        return []
    tid = _tid(team)
    user = is_user_club(session, team)
    asked = tuple(protect)
    protect = {*protect, *lineup_regulars(session, team)}
    moves: List[Dict[str, Any]] = []
    for p in activate_healthy_from_ir(team, _league(session)):
        moves.append({"team_id": tid, "action": "activate_ir", "player_id": str(p.id), "name": player_name(p)})
        if user:
            note_user_roster_move(session, f"STAFF: {player_name(p)} is healthy and back from injured reserve.", headline="Back from IR")
            session._roster_revision = int(getattr(session, "_roster_revision", 0) or 0) + 1
    for row in return_emergency_recalls(session, team, protect=asked):
        moves.append({"team_id": tid, "action": "send_down", "reason": "emergency_over",
                      "player_id": row["player_id"], "name": row["player_name"], "position": row["bucket"]})

    have: Dict[str, int] = {}
    for p in healthy_active(team):
        have[position_bucket(p)] = have.get(position_bucket(p), 0) + 1
    for bucket in ("G", "D", "F"):
        for _ in range(4):
            if (have.get(bucket, 0) if not moves else len(healthy_active(team, bucket))) >= DRESS_MIN[bucket]:
                break
            # The GM's own holes are his to fill. Staff cover injuries only when he turned
            # alerts off; otherwise the injury card / call-up card asks him first.
            if user and (_asks_gm(session) or not any(
                position_bucket(p) == bucket and is_injured(p) for p in list(getattr(team, "roster", None) or [])
            )):
                break
            res = recall(session, team, bucket, protect=protect)
            for m in res.get("corresponding") or []:
                moves.append({"team_id": tid, "action": "place_ir" if m["to"] == "ir" else "send_down",
                              "reason": "injury_hole", "player_id": m["player_id"], "name": m["player_name"]})
            if not res.get("ok"):
                break
            moves.append({"team_id": tid, "action": "call_up", "reason": "injury", **res})

    if not user or staff_handles_moves(session):  # else the GM picks his own cuts; the compliance gate asks
        from services.roster_compliance import ACTIVE_ROSTER_MAX

        for _ in range(4):
            if len(active_roster(team)) <= ACTIVE_ROSTER_MAX:
                break
            spare = pick_send_down(session, team, protect=protect, exempt_only=False, depth_only=user)
            if spare is None and not user:
                spare = pick_send_down(session, team, protect=asked, exempt_only=False)
            if spare is None or not assign_down(session, team, spare):
                break
            moves.append({"team_id": tid, "action": "send_down", "reason": "over_limit",
                          "player_id": str(spare.id), "name": player_name(spare), "position": position_bucket(spare)})
            if user:
                note_user_roster_move(session, f"STAFF: {player_name(spare)} sent down. The club was over {ACTIVE_ROSTER_MAX}.",
                                      headline="Sent down")
                session._roster_revision = int(getattr(session, "_roster_revision", 0) or 0) + 1
    return moves


# ── The GM decides ─────────────────────────────────────────────────────────

CALLUP_ASK_AGAIN_DAYS = 7


def staff_handles_moves(session: Any) -> bool:
    """The GM told the staff to run call-ups and send-downs of depth players themselves."""
    return str(getattr(session, "call_up_policy", "") or "") == "auto"


def is_depth_player(player: Any) -> bool:
    """Someone the staff may move without asking: low overall, cheap, not a prospect."""
    from app.sim_engine.economy.cap_engine import player_cap_hit_millions
    from services.lineup_integrity import player_ovr

    return (
        player_ovr(player) < DEPTH_MAX_OVR
        and float(player_cap_hit_millions(player) or 0.0) <= DEPTH_MAX_CAP_M
        and not is_prospect(player)
    )


def _potential(player: Any) -> float:
    from app.sim_engine.progression.potential import read_player_potential99

    try:
        return float(read_player_potential99(player) or 0.0)
    except Exception:
        return 0.0


def _age(player: Any) -> int:
    ident = getattr(player, "identity", None)
    try:
        return int(getattr(ident, "age", None) or getattr(player, "age", 0) or 0)
    except (TypeError, ValueError):
        return 0


def is_prospect(player: Any) -> bool:
    from services.lineup_integrity import player_ovr

    return 0 < _age(player) <= 23 and _potential(player) >= player_ovr(player) + 5


def _asks_gm(session: Any) -> bool:
    """True when roster moves on the GM's club need his answer."""
    if staff_handles_moves(session):
        return False
    try:
        from services.notification_prefs import prefs

        return str(prefs(session).get("mode") or "") != "off"
    except Exception:
        return True


def call_up_declined(session: Any, bucket: str) -> bool:
    """He said "play short" for this position in the last week: don't ask every morning."""
    day = (getattr(session, "_callup_declined", None) or {}).get(bucket)
    now = int(getattr(session, "calendar_cursor", 0) or 0)
    return day is not None and 0 <= now - int(day) < CALLUP_ASK_AGAIN_DAYS


def call_up_options(session: Any, team: Any, bucket: Optional[str], limit: int = 3) -> List[Dict[str, Any]]:
    """The best healthy affiliate players who could come up today, best first."""
    from app.sim_engine.economy.cap_engine import player_cap_hit_millions
    from services.lineup_integrity import player_name, player_ovr

    rows: List[Dict[str, Any]] = []
    for attr, p in recall_candidates(team, bucket):
        if bucket != "G" and not _cap_fits(session, team, p):
            continue
        rows.append({
            "player_id": str(getattr(p, "id", "") or ""),
            "name": player_name(p),
            "ovr": round(player_ovr(p)),
            "cap_m": round(float(player_cap_hit_millions(p) or 0.0), 2),
            "from": "ECHL" if attr == "echl_roster" else "AHL",
            "age": _age(p),
            "prospect": is_prospect(p),
        })
    top = rows[:limit]
    # Always show a kid if there is one: some GMs would rather give him the games.
    if limit >= 3 and not any(r["prospect"] for r in top):
        kid = next((r for r in rows[limit:] if r["prospect"]), None)
        if kid is not None:
            top[-1] = kid
    return top


def _call_up_choices(options: List[Dict[str, Any]], bucket: str) -> List[Dict[str, Any]]:
    choices = [
        {
            "id": f"up:{o['player_id']}",
            "label": f"Call up {o['name']}",
            "description": (
                f"{o['ovr']} overall, age {o['age']}, {o['from']}." + (f" ${o['cap_m']:.2f}M cap hit." if o["cap_m"] else "")
                + (" Best ready now." if i == 0 else " Prospect: gives him NHL games." if o["prospect"] else "")
            ),
            "player_id": o["player_id"],
            "recommended": i == 0,
        }
        for i, o in enumerate(options)
    ]
    if bucket != "G":
        choices.append({"id": "play_short", "label": "Play short", "description": "No call-up. The spot stays empty for a week."})
    choices.append({
        "id": "staff_auto", "label": "Let staff handle these",
        "description": "Staff call up and send down depth players from now on. Change it in Franchise Command, Alerts.",
    })
    return choices


def _open_call_up_cards(session: Any) -> List[Dict[str, Any]]:
    return [
        d for d in list(getattr(session, "pending_decisions", None) or [])
        if isinstance(d, dict) and str(d.get("kind") or "") in ("callup_decision", "injury_decision")
        and (d.get("meta") or {}).get("bucket")
    ]


def spare_for(session: Any, team: Any, bucket: str) -> Optional[Any]:
    """The healthy extra who would step in for an injured regular."""
    from services.lineup_integrity import canonical_id, player_key, player_ovr

    regulars = {canonical_id(x) for x in lineup_regulars(session, team)}
    extras = [p for p in healthy_active(team, bucket) if canonical_id(player_key(p)) not in regulars]
    return max(extras, key=player_ovr) if extras and regulars else None


def cover_injury(session: Any, player: Any) -> Dict[str, Any]:
    """What happens to the GM's lineup when ``player`` goes down.

    mode: "spare" (an extra already on the roster steps in), "called_up" (the staff did it),
    "ask" (a hole only the GM can fill; ``choices`` holds the answers) or "short".
    """
    from services.lineup_integrity import player_name, position_bucket, user_team

    team = user_team(session)
    bucket = position_bucket(player)
    if team is None or bucket not in DRESS_MIN:
        return {"mode": "short"}
    if len(healthy_active(team, bucket)) >= DRESS_MIN[bucket]:
        spare = spare_for(session, team, bucket)
        return {"mode": "spare", "name": player_name(spare) if spare is not None else ""}
    if not _asks_gm(session):
        res = recall(session, team, bucket)
        return {"mode": "called_up", "name": res["name"], "moved": res.get("corresponding") or []} if res.get("ok") else {"mode": "short"}
    if call_up_declined(session, bucket) or _open_card_covers(session, team, bucket):
        return {"mode": "short"}
    from services.gm_desks_more import next_up

    res = next_up(session, team, bucket)         # the GM's own call-up order answers before he is asked
    if res.get("ok"):
        return {"mode": "called_up", "name": res["name"], "moved": res.get("corresponding") or []}
    options = call_up_options(session, team, bucket)
    if not options:
        return {"mode": "short"}
    return {"mode": "ask", "bucket": bucket, "choices": _call_up_choices(options, bucket)}


def _open_card_covers(session: Any, team: Any, bucket: str) -> bool:
    """Every open spot at this position already has its own card on the desk."""
    holes = DRESS_MIN.get(bucket, 0) - len(healthy_active(team, bucket))
    asked = sum(1 for d in _open_call_up_cards(session) if d["meta"]["bucket"] == bucket)
    return asked >= max(1, holes)


def drop_finished_call_ups(session: Any) -> None:
    """"He is hurt. Who comes up?" stops mattering when your club has no more games: the card must not wait until next season."""
    phase, live = str(getattr(session, "phase", "") or ""), getattr(session, "playoff_live", None)
    pend = [d for d in getattr(session, "pending_decisions", None) or [] if isinstance(d, dict) and str(d.get("kind") or "") in ("callup_decision", "injury_decision")]
    if not pend:
        return
    today = int(getattr(session, "calendar_cursor", 0) or 0)
    over = phase == "offseason"
    if phase == "playoffs" and isinstance(live, dict) and live.get("series"):
        from services.international_tournaments import _season_alive_playoff_teams

        over = str(getattr(session, "user_team_id", "")) not in _season_alive_playoff_teams(session)
    old = [d for d in pend if over or int(d.get("calendar_day") or 0) > today + 1]
    if old:
        session.pending_decisions = [d for d in session.pending_decisions if not any(d is x for x in old)]


def refresh_call_up_cards(session: Any) -> None:
    """After a move, drop cards whose hole is filled and re-list who can still come up."""
    from services.lineup_integrity import user_team

    team = user_team(session)
    seen: Dict[str, int] = {}
    for d in _open_call_up_cards(session):
        bucket = d["meta"]["bucket"]
        seen[bucket] = seen.get(bucket, 0) + 1
        holes = DRESS_MIN.get(bucket, 0) - len(healthy_active(team, bucket))
        options = call_up_options(session, team, bucket) if seen[bucket] <= holes else []
        if options and not call_up_declined(session, bucket):
            d["choices"] = _call_up_choices(options, bucket)
        else:
            session.pending_decisions = [x for x in session.pending_decisions if x is not d]


def answer_call_up(session: Any, bucket: str, choice_id: str) -> Dict[str, Any]:
    """The GM's answer on an injury card or a "who comes up?" card."""
    from services.lineup_integrity import reconcile_user_lineup, user_team

    team = user_team(session)
    now = int(getattr(session, "calendar_cursor", 0) or 0)
    if choice_id == "play_short":
        session._callup_declined = {**(getattr(session, "_callup_declined", None) or {}), bucket: now}
        refresh_call_up_cards(session)
        return {"effect_summary": "No call-up. The spot stays empty."}
    if choice_id == "staff_auto":
        session.call_up_policy = "auto"
    res = recall(session, team, bucket or None, player_id=choice_id.partition(":")[2])
    if not res.get("ok"):
        why = {
            "nhl_roster_full_no_demotion": "your roster is full and nobody can go down without waivers",
            "no_cap_space": "there is no cap space for him",
        }.get(str(res.get("reason") or ""), str(res.get("reason") or "").replace("_", " "))
        session._callup_declined = {**(getattr(session, "_callup_declined", None) or {}), bucket: now}
        refresh_call_up_cards(session)
        return {"headline": "The call-up fell through", "effect_summary": f"No call-up: {why}."}
    reconcile_user_lineup(session, prefer_ids=[res["player_key"], res["player_id"]], reason="gm_call_up")
    refresh_call_up_cards(session)
    return {"callup": res, "headline": res["headline"], "effect_summary": res["headline"] + "."}


def roster_spot_plan(session: Any, team: Any, player: Any = None) -> Dict[str, Any]:
    """The 23-man count if ``player`` joins the club, and who makes room."""
    from services.lineup_integrity import player_name
    from services.roster_compliance import ACTIVE_ROSTER_MAX

    now = len(active_roster(team))
    here = player is not None and any(p is player for p in list(getattr(team, "roster", None) or []))
    after = now if here or player is None else now + 1
    out = {"now": now, "after": after, "max": ACTIVE_ROSTER_MAX, "goes_down": "", "must_clear": False}
    if after > ACTIVE_ROSTER_MAX:
        protect = {*lineup_regulars(session, team), str(getattr(player, "id", "") or "")}
        spare = pick_send_down(session, team, protect=protect)
        if spare is None and staff_handles_moves(session):
            spare = pick_send_down(session, team, protect=protect, exempt_only=False, depth_only=True)
        out["goes_down"] = player_name(spare) if spare is not None else ""
        out["must_clear"] = spare is None
    return out


def ask_for_call_up(session: Any, bucket: str) -> bool:
    """Put a "who comes up?" card on the desk. False when nobody could be recalled."""
    from services.lineup_integrity import BUCKET_LABEL, player_name, user_team

    team = user_team(session)
    if team is None:
        return False
    if _open_call_up_cards(session):
        return True
    options = call_up_options(session, team, bucket)
    if not options:
        return False
    day = int(getattr(session, "calendar_cursor", 0) or 0)
    hurt = [f"{player_name(p)} ({_games_out(p)} more game{'s' if _games_out(p) != 1 else ''})" for p in _hurt(team, bucket)]
    who = str(BUCKET_LABEL.get(bucket, "player"))
    healthy = len(healthy_active(team, bucket))
    out = None
    if bucket == "G":
        from services.lineup_integrity import _saved_sheet_ids

        out = waiver_spare(session, team, protect=_saved_sheet_ids(session), exclude_buckets=(bucket,))
    choices = _call_up_choices(options, bucket)
    session._callup_card_no = int(getattr(session, "_callup_card_no", 0) or 0) + 1
    session.pending_decisions.append({
        "id": f"callup:{day}:{bucket}:{session._callup_card_no}",
        "kind": "callup_decision",
        "type": "callup_decision",
        "requires_action": True,
        "calendar_day": day,
        "team_id": str(getattr(session, "user_team_id", "") or ""),
        "title": f"You are short a {who}: who comes up?",
        "message": (
            f"Only {healthy} healthy {who}{'s' if healthy != 1 else ''}; you need {DRESS_MIN.get(bucket, 0)} to dress a full lineup."
            + (f" Out: {', '.join(hurt[:4])}." if hurt else "")
            + (f" Your roster is full, so {player_name(out)} goes on waivers to make room." if out is not None else "")
            + " Your lines stay as you set them."
        ),
        "choices": choices,
        "meta": {"bucket": bucket},
    })
    return True


def resolve_callup_decision(session: Any, decision: Dict[str, Any], choice_id: str) -> Dict[str, Any]:
    return answer_call_up(session, str((decision.get("meta") or {}).get("bucket") or ""), choice_id)
