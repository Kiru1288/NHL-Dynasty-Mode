"""In-season NHL waivers: placement, 24-hour claim window, claims by priority, clearance.

Flow (mirrors the real NHL):
- Sending a non-exempt player to the AHL puts him on waivers for one day. He sits on
  the wire (off both rosters) until the window closes.
- When the window closes, clubs get first crack in reverse standings order (worst
  record first). The user can put in a claim from the waiver popup / wire.
- Claimed → he joins the claiming club's NHL roster (overflow is assigned to the AHL).
  Cleared → he reports to his original club's AHL affiliate.
- CPU clubs also run players through waivers to make roster moves, so the wire is live.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)

WAIVER_WINDOW_DAYS = 1
POPUP_MIN_OVR = 73  # league-wide waiver notices for players worth a look
# ~0.13 placement attempts per day league-wide before the roster-gap filters.
# Real NHL wires are a handful of names a week, not a daily dump.
CPU_WAIVE_DAILY_CHANCE = 0.004


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")


def _league(session: Any) -> Any:
    return getattr(getattr(session, "sim", None), "league", None)


def _cursor(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or 0)


def _in_season(session: Any) -> bool:
    phase = str(getattr(session, "phase", "") or "").lower()
    return phase not in ("offseason", "post_cup")


def _team_name(team: Any) -> str:
    return str(getattr(team, "name", None) or getattr(team, "abbreviation", None) or _tid(team))


def _popup(session: Any, key: str, payload: Dict[str, Any]) -> None:
    try:
        from services.franchise_sim import _append_showcase_popup

        _append_showcase_popup(session, key, payload)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _standings_points(session: Any, team: Any) -> float:
    """Points percentage. Lower is worse, and worse clubs claim first."""
    key = _waiver_priority_key(session, team)
    return float(key[0])


def _waiver_priority_key(session: Any, team: Any):
    """NHL waiver order: worst points percentage, then fewer points, then fewer wins.

    A team that has not played sorts with the other winless clubs. Team id breaks
    the remaining ties so the order does not depend on dict iteration.
    """
    points = wins = gp = 0
    st = getattr(session, "standings", None)
    recs = getattr(st, "records", None) or {}
    rec = recs.get(_tid(team)) if isinstance(recs, dict) else None
    if rec is not None:
        try:
            wins = int(getattr(rec, "wins", 0) or 0)
            losses = int(getattr(rec, "losses", 0) or 0)
            otl = int(getattr(rec, "otl", 0) or 0)
            gp = wins + losses + otl
            points = int(getattr(rec, "points", 0) or 0)
        except Exception:
            points = wins = gp = 0
    pct = (float(points) / float(gp)) if gp > 0 else 0.0
    return (pct, points, wins, _tid(team))


def _portrait_fields(player: Any, entry: Dict[str, Any]) -> Dict[str, Any]:
    """Headshot, overall, and potential for waiver alerts and the story wire."""
    overall = entry.get("overall")
    fields: Dict[str, Any] = {
        "player_name": entry.get("name"),
        "player_id": entry.get("player_id"),
        "player_position": entry.get("position"),
        "position": entry.get("position"),
        "player_overall": overall,
        "overall": overall,
        "team_name": entry.get("original_team_name"),
        "team_id": entry.get("original_team_id"),
    }
    pot = entry.get("potential")
    if player is not None:
        try:
            from app.sim_engine.progression.potential import read_player_potential99

            pot = int(round(float(read_player_potential99(player) or 0)))
        except Exception:
            pot = pot or 0
        try:
            from app.sim_engine.generation.player_headshots import merge_headshot_into_row

            fields = merge_headshot_into_row(fields, player)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        abbr = str(getattr(player, "team_abbrev", None) or getattr(player, "team_abbreviation", None) or "")
        if abbr:
            fields["team_abbrev"] = abbr
    if pot:
        fields["player_potential"] = int(pot)
        fields["potential"] = int(pot)
    return fields


def place_on_waivers(session: Any, team: Any, player: Any, *, reason: str = "manual", manual: bool = True) -> Dict[str, Any]:
    """Put a player on the wire for the 24-hour claim window."""
    from services.contract_economy import (
        _ensure_waiver_wire,
        _player_id,
        _player_name,
        _player_ovr,
        _position_bucket,
        _contract_years_remaining,
        _append_waiver_history,
        has_nmc,
        player_cap_hit_millions,
        sync_team_cap_fields,
    )

    league = _league(session)
    if league is None:
        return {"ok": False, "reason": "League not ready"}
    if has_nmc(player):
        return {"ok": False, "reason": "No-movement clause — he can't be placed on waivers without consent"}
    pid = _player_id(player)
    wire = _ensure_waiver_wire(league)
    for e in wire:
        if str(e.get("player_id")) == pid and not e.get("cleared") and not e.get("claimed_by"):
            return {"ok": False, "reason": "Already on waivers"}
    if not manual and reason in ("cpu_roster_move", "trade_roster_room") and str(getattr(session, "phase", "") or "") in ("regular", "preseason"):
        try:
            from services.contract_economy import sell_before_waiving

            verdict = sell_before_waiving(session, team, player)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
            verdict = ""
        if verdict == "sold":
            return {"ok": True, "traded": True}
        # (after a trade he has already left the roster: no quiet stay in the minors)
        if verdict == "keep" and reason == "cpu_roster_move":
            return {"ok": False, "reason": "Too valuable to put on the wire"}
    now = _cursor(session)
    entry = {
        "player_id": pid,
        "name": _player_name(player),
        "position": _position_bucket(player),
        "overall": round(_player_ovr(player)),
        "cap_hit_m": round(player_cap_hit_millions(player), 3),
        "years_remaining": _contract_years_remaining(player),
        "original_team_id": _tid(team),
        "original_team_name": _team_name(team),
        "reason": reason,
        "waiver_status": "on_waivers",
        "placed_cursor": now,
        "expires_cursor": now + WAIVER_WINDOW_DAYS,
        "claimed_by": None,
        "cleared": False,
        "user_claim": False,
        "player_ref": player,
        "seq": len(wire),
    }
    try:
        from app.sim_engine.progression.potential import read_player_potential99

        entry["potential"] = int(round(float(read_player_potential99(player) or 0)))
    except Exception:
        entry["potential"] = int(entry["overall"] or 0)
    abbr = str(getattr(team, "abbreviation", None) or getattr(team, "abbr", None) or "")
    if abbr:
        entry["team_abbrev"] = abbr
    wire.append(entry)
    _append_waiver_history(league, {k: v for k, v in entry.items() if k != "player_ref"})
    team.roster = [p for p in list(getattr(team, "roster", None) or []) if p is not player]
    team.ahl_roster = [p for p in list(getattr(team, "ahl_roster", None) or []) if p is not player]
    try:
        player.waiver_status = "on_waivers"
        player.on_waiver_wire = True
        player.active_roster = False
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    sync_team_cap_fields(team, league)

    user_tid = str(getattr(session, "user_team_id", "") or "")
    portrait = _portrait_fields(player, entry)
    # A user send-down resolves on the spot: claimed or cleared. CPU placements
    # stay on the 24-hour wire so the user can still put in a claim.
    if _tid(team) == user_tid and manual:
        # Two alerts for the GM's own move: "he's on waivers", then the outcome.
        # Both always pop up (a muted Waivers category hid the result of his own move).
        _popup(session, f"waiver_placed:{pid}:{now}:{entry['seq']}", {
            "kind": "waiver", "source_label": "Waiver Wire", "theme": "info",
            "user_action_result": True, "is_user_team": True,
            "headline": f"{entry['name']} placed on waivers",
            "summary": (
                f"You sent {entry['name']} down. He needs waivers: {entry['position']} · {entry['overall']} OVR · "
                f"${entry['cap_hit_m']:.2f}M × {entry['years_remaining']} yr. Any club can claim him in the 24-hour "
                "window; if nobody does he reports to your AHL affiliate."
            ),
            "waiver_result": {"success": None, "status_label": "On waivers · 24-hour claim window",
                              "facts": [{"label": "If unclaimed", "value": "Reports to your AHL club"}]},
            **portrait,
        })
        _resolve_entry(session, entry)
    elif entry["overall"] >= POPUP_MIN_OVR and _tid(team) != user_tid:
        # Clubs ahead of the user on the waiver list get first claim. If any of
        # them want him, the user cannot land the player, so don't offer a claim.
        if _club_ahead_would_claim(session, league, entry, player):
            return {"ok": True, "waiver_entry": {k: v for k, v in entry.items() if k != "player_ref"}}
        # No alert for a player you can't legally claim (no cap room or contract slot).
        try:
            _ut = next((t for t in list(getattr(league, "teams", None) or []) if _tid(t) == user_tid), None)
            if _ut is None or not _claim_room(_ut, league, entry):
                return {"ok": True, "waiver_entry": {k: v for k, v in entry.items() if k != "player_ref"}}
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        # Only a real upgrade for the user's club pauses a week/month sim; the rest
        # are informational notices that wait on the desk.
        upgrade = False
        try:
            league_teams = list(getattr(league, "teams", None) or [])
            ut = next((t for t in league_teams if _tid(t) == user_tid), None)
            if ut is not None:
                same = sorted(
                    _player_ovr(q) for q in list(getattr(ut, "roster", None) or [])
                    if _position_bucket(q) == entry["position"]
                )
                keep = {"C": 4, "LW": 4, "RW": 4, "F": 12, "D": 6, "G": 2}.get(str(entry["position"]), 4)
                bar = same[-keep] if len(same) >= keep else 0
                upgrade = float(entry["overall"]) >= float(bar) + 3.0
        except Exception:
            upgrade = False
        if upgrade:
            # The same man on the wire again is not news: he pauses a sim once a season.
            season = int(getattr(session, "season_calendar_year", 0) or 0)
            seen = getattr(session, "_waiver_paused_for", None)
            if not isinstance(seen, dict) or seen.get("season") != season:
                seen = {"season": season, "ids": []}
            if pid in seen["ids"]:
                upgrade = False
            else:
                seen["ids"].append(pid)
            session._waiver_paused_for = seen
        _popup(session, f"waiver_avail:{pid}:{now}", {
            "upgrade_for_user": bool(upgrade),
            "kind": "waiver",
            "source_label": "Waiver Wire",
            "headline": f"{_team_name(team)} placed {entry['name']} on waivers",
            "summary": (
                f"{entry['position']} · {entry['overall']} OVR"
                + (f" · {entry['potential']} POT" if entry.get("potential") else "")
                + f" · ${entry['cap_hit_m']:.2f}M × {entry['years_remaining']} yr. "
                "Claims close in 24 hours — the club lowest in the standings has first dibs."
            ),
            "theme": "info",
            "actions": [{"id": "waiver_claim", "label": "Put in a claim", "primary": True, "player_id": pid}],
            **portrait,
        })
    return {"ok": True, "waiver_entry": {k: v for k, v in entry.items() if k != "player_ref"}}


def set_user_claim(session: Any, player_id: str, claim: bool = True) -> Dict[str, Any]:
    from services.contract_economy import _ensure_waiver_wire

    league = _league(session)
    if league is None:
        return {"ok": False, "reason": "League not ready"}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    for e in _ensure_waiver_wire(league):
        if claim and str(e.get("player_id")) == str(player_id) and e.get("player_ref") is not None:
            from services.challenges import block_signing

            house = block_signing(league, (getattr(session, "team_by_id", None) or {}).get(user_tid), e["player_ref"],
                                  float((getattr(e["player_ref"], "contract", None) or {}).get("cap_hit_m") or 0) if isinstance(getattr(e["player_ref"], "contract", None), dict) else 0.0)
            if house:
                return {"ok": False, "reason": house}
        if str(e.get("player_id")) == str(player_id) and not e.get("cleared") and not e.get("claimed_by"):
            if str(e.get("original_team_id")) == user_tid:
                return {"ok": False, "reason": "You can't claim your own player"}
            e["user_claim"] = bool(claim)
            out = {"ok": True, "claimed": bool(claim), "entry": {k: v for k, v in e.items() if k != "player_ref"}}
            if claim:
                try:
                    from services import waiver_outcomes as _wo

                    clubs = {_tid(t): t for t in list(getattr(league, "teams", None) or [])}
                    order = sorted([t for t in clubs.values() if _tid(t) != str(e.get("original_team_id"))],
                                   key=lambda t: _waiver_priority_key(session, t))
                    me = clubs.get(user_tid)
                    out["receipt"] = _wo.claim_receipt(session, me, e, _wo.priority_of(order, me), len(order))
                    why = _wo.claim_invalid_reason(me, league, e)
                    if why:
                        out["receipt"]["warning"] = f"As it stands your claim won't count: {why}."
                except Exception:
                    _swallowed_log.exception("claim receipt failed")
            return out
    # Say what actually happened instead of a bare "no longer on waivers".
    last = None
    for e in _ensure_waiver_wire(league):
        if str(e.get("player_id")) == str(player_id):
            last = e
    name = str((last or {}).get("name") or "That player")
    if last is not None and str(last.get("claimed_by") or "") == user_tid:
        return {"ok": True, "claimed": True, "already_yours": True,
                "reason": f"{name} is already yours — your claim went through."}
    if last is not None and last.get("claimed_by"):
        teams = {_tid(t): t for t in list(getattr(league, "teams", None) or [])}
        who = teams.get(str(last.get("claimed_by")))
        return {"ok": False, "status": "claimed_elsewhere",
                "reason": f"Too late — {name} was already claimed by {_team_name(who) if who is not None else 'another club'}."}
    if last is not None and last.get("cleared"):
        return {"ok": False, "status": "cleared",
                "reason": f"Too late — {name} cleared waivers and reported to {last.get('original_team_name') or 'his club'}'s AHL affiliate."}
    return {"ok": False, "reason": f"{name} is no longer on waivers"}


def _drop_stale_claim_popups(session: Any, player_id: str) -> None:
    """Once the window closes, an unread 'Put in a claim' popup for him is a dead
    button — remove it so the user isn't sent to a claim that can't happen."""
    try:
        rows = list(getattr(session, "pending_ui_popups", None) or [])
        keep = []
        for pop in rows:
            acts = pop.get("actions") if isinstance(pop, dict) else None
            if acts and any(
                isinstance(a, dict) and a.get("id") == "waiver_claim" and str(a.get("player_id")) == str(player_id)
                for a in acts
            ):
                continue
            keep.append(pop)
        if len(keep) != len(rows):
            session.pending_ui_popups = keep
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def waiver_wire_payload(session: Any) -> Dict[str, Any]:
    from services.contract_economy import _ensure_waiver_wire

    league = _league(session)
    rows = []
    if league is not None:
        for e in _ensure_waiver_wire(league):
            if e.get("cleared") or e.get("claimed_by"):
                continue
            if e.get("expires_cursor") is None:
                continue
            rows.append({k: v for k, v in e.items() if k != "player_ref"})
    rows.sort(key=lambda r: -int(r.get("overall") or 0))
    results = list(getattr(session, "waiver_claim_results", None) or [])[:10]
    return {"ok": True, "wire": rows, "today": _cursor(session), "claim_results": results}


def _club_ahead_would_claim(session: Any, league: Any, entry: Dict[str, Any], player: Any) -> bool:
    """True when a team with a better waiver priority than the user would claim him."""
    from services.contract_economy import CPU_WAIVER_CLAIM_MIN_FIT, evaluate_team_position_needs, score_waiver_claim_fit

    teams = {_tid(t): t for t in list(getattr(league, "teams", None) or [])}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    order = sorted(
        [t for tid, t in teams.items() if tid != str(entry.get("original_team_id"))],
        key=lambda t: _waiver_priority_key(session, t),
    )
    # One read per club per day: CPU clubs put many players on waivers in one roster pass
    # and each placement re-scored every club ahead of the user (needs + cap snapshot).
    day = _cursor(session)
    memo = getattr(session, "_waiver_ahead_memo", None)
    if not isinstance(memo, dict) or memo.get("day") != day:
        memo = {"day": day, "ctx": {}, "room": {}}
        try:
            session._waiver_ahead_memo = memo
        except Exception:
            pass
    for team in order:
        tid = _tid(team)
        if tid == user_tid:
            return False
        try:
            ctx = memo["ctx"].get(tid)
            if ctx is None:
                ctx = evaluate_team_position_needs(team, league, getattr(session, "sim", None))
                memo["ctx"][tid] = ctx
            if int(ctx.get("slots_remaining") or 0) <= 0 or not _claim_room(team, league, entry, memo["room"]):
                continue
            if score_waiver_claim_fit(team, player, ctx, league) >= CPU_WAIVER_CLAIM_MIN_FIT:
                return True
        except Exception:
            continue
    return False


def _claim_room(team: Any, league: Any, entry: Dict[str, Any], cache: Optional[Dict[str, Any]] = None) -> bool:
    from services.contract_economy import get_team_cap_snapshot_full, validate_contract_slots

    row = (cache or {}).get(_tid(team)) if cache is not None else None
    try:
        if row is None or "space" not in row:
            snap = get_team_cap_snapshot_full(team, league)
            space = float(snap.get("usable_cap_space_m") or 0.0)
            try:
                slots_ok = bool(validate_contract_slots(team, league, additional=1).get("ok"))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
                slots_ok = True
            if cache is not None:
                cache.setdefault(_tid(team), {}).update({"space": space, "slots_ok": slots_ok})
        else:
            space, slots_ok = row["space"], row["slots_ok"]
    except Exception:
        return False
    if space < float(entry.get("cap_hit_m") or 0.0) - 0.001:
        return False
    return bool(slots_ok)


def _resolve_entry(session: Any, entry: Dict[str, Any], cache: Optional[Dict[str, Any]] = None) -> None:
    """``cache``: per-team needs / cap room for one wire pass. Nothing about a club
    changes until it claims someone, so 13 entries x 31 clubs no longer rebuild
    every club's full cap snapshot (28s of a 34s sim day)."""
    from services.contract_economy import (
        _transfer_waiver_player,
        evaluate_team_position_needs,
        CPU_WAIVER_CLAIM_MIN_FIT,
        score_waiver_claim_fit,
        sync_team_cap_fields,
    )

    league = _league(session)
    player = entry.get("player_ref")
    teams = {_tid(t): t for t in list(getattr(league, "teams", None) or [])}
    orig = teams.get(str(entry.get("original_team_id")))
    user_tid = str(getattr(session, "user_team_id", "") or "")
    if player is None:
        entry["cleared"] = True
        return

    order = sorted(
        [t for tid, t in teams.items() if tid != str(entry.get("original_team_id"))],
        key=lambda t: _waiver_priority_key(session, t),
    )
    winner = None
    user_invalid = ""
    user_team_obj = teams.get(user_tid)
    for team in order:
        tid = _tid(team)
        if tid == user_tid:
            if entry.get("user_claim"):
                if _claim_room(team, league, entry, cache):
                    winner = team
                    break
                try:
                    from services.waiver_outcomes import claim_invalid_reason

                    user_invalid = claim_invalid_reason(team, league, entry) or "no cap space or contract slot"
                except Exception:
                    user_invalid = "no cap space or contract slot"
            continue
        try:
            row = cache.get(tid) if cache is not None else None
            ctx = row.get("needs") if row else None
            if ctx is None:
                ctx = evaluate_team_position_needs(team, league, getattr(session, "sim", None))
                if cache is not None:
                    cache.setdefault(tid, {})["needs"] = ctx
            if int(ctx.get("slots_remaining") or 0) <= 0 or not _claim_room(team, league, entry, cache):
                continue
            if score_waiver_claim_fit(team, player, ctx, league) >= CPU_WAIVER_CLAIM_MIN_FIT:
                winner = team
                break
        except Exception:
            continue

    name = entry.get("name") or "Player"
    portrait = _portrait_fields(player, entry)
    _drop_stale_claim_popups(session, str(entry.get("player_id") or ""))
    if winner is not None:
        _transfer_waiver_player(player, None, winner, league)
        if cache is not None:
            cache.pop(_tid(winner), None)
            cache.pop(str(entry.get("original_team_id") or ""), None)
        entry["claimed_by"] = _tid(winner)
        entry["waiver_status"] = "claimed"
        from services.contract_economy import append_player_transaction as _log_tx

        _log_tx(player, kind="waivers", summary=f"Claimed off waivers by {_team_name(winner)}", team_id=_tid(winner),
                detail=f"From {entry.get('original_team_name') or 'his old club'}")
        from services import waiver_outcomes as _wo

        user_prio = _wo.priority_of(order, user_team_obj) if user_team_obj is not None else None
        win_prio = _wo.priority_of(order, winner)
        assignment = None
        if _tid(winner) == user_tid:
            # D6: follow roster rules instead of silently overloading the NHL roster.
            try:
                assignment = _wo.place_user_claim(session, winner, player, league)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        else:
            try:
                from app.sim_engine.trades.roster_balance import auto_send_down_overflow, queue_waivers_for

                queue_waivers_for(league, auto_send_down_overflow(winner, protect_ids=[str(entry.get("player_id"))]))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        sync_team_cap_fields(winner, league)
        entry["claim_priority"] = win_prio
        if _tid(winner) == user_tid:
            res = _wo.build_result(session, entry, success=True, user_priority=user_prio, winner=winner,
                                   winner_priority=win_prio, assignment=assignment)
            _wo.record_result(session, res)
            _popup(session, f"waiver_won:{entry['player_id']}:{_cursor(session)}", _wo.popup_payload(res, portrait))
        elif str(entry.get("original_team_id")) == user_tid:
            _popup(session, f"waiver_lost:{entry['player_id']}:{_cursor(session)}:{entry.get('seq', '')}", {
                "kind": "waiver", "source_label": "Waiver Wire", "theme": "warning",
                "user_action_result": True, "is_user_team": True,
                "waiver_result": {"success": False, "status_label": f"Claimed by {_team_name(winner)}",
                                  "facts": [{"label": "Now plays for", "value": _team_name(winner)}]},
                "headline": f"{_team_name(winner)} claimed {name} off waivers",
                "summary": f"You sent {name} down and {_team_name(winner)} put in a claim. He now plays for {_team_name(winner)}, and his contract leaves your books.",
                **portrait,
            })
        elif entry.get("user_claim"):
            res = _wo.build_result(session, entry, success=False, user_priority=user_prio, winner=winner,
                                   winner_priority=win_prio, invalid_reason=user_invalid)
            _wo.record_result(session, res)
            _popup(session, f"waiver_beat:{entry['player_id']}:{_cursor(session)}", _wo.popup_payload(res, portrait))
        return

    # Cleared: report to the original club's AHL affiliate.
    entry["cleared"] = True
    entry["waiver_status"] = "cleared"
    if player is not None:
        from services.contract_economy import append_player_transaction as _log_tx

        _log_tx(player, kind="waivers", summary="Cleared waivers", team_id=entry.get("original_team_id"))
    if orig is not None:
        ahl = [p for p in list(getattr(orig, "ahl_roster", None) or []) if p is not player]
        ahl.append(player)
        orig.ahl_roster = ahl
        try:
            player.on_waiver_wire = False
            player.waiver_status = "cleared"
            player.in_minors = True
            player.is_buried = True
            player.buried = True
            player.roster_location = "ahl"
            from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _team_label

            _set_assignment(player, org_nhl_team_id=_tid(orig), level="ahl", club=_team_label(orig))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        sync_team_cap_fields(orig, league)
    if str(entry.get("original_team_id")) == user_tid:
        _popup(session, f"waiver_clear:{entry['player_id']}:{_cursor(session)}:{entry.get('seq', '')}", {
            "kind": "waiver", "source_label": "Waiver Wire", "theme": "info",
            "user_action_result": True, "is_user_team": True,
            "waiver_result": {"success": True, "status_label": "Cleared · reported to your AHL club", "facts": [{"label": "Now plays for", "value": "Your AHL affiliate"}]},
            "headline": f"{name} cleared waivers",
            "summary": f"No club claimed {name}. He has reported to your AHL affiliate.",
            **portrait,
        })
    elif entry.get("user_claim"):
        from services import waiver_outcomes as _wo

        user_prio = _wo.priority_of(order, user_team_obj) if user_team_obj is not None else None
        res = _wo.build_result(session, entry, success=False, user_priority=user_prio,
                               invalid_reason=user_invalid or "no cap space or contract slot")
        _wo.record_result(session, res)
        _popup(session, f"waiver_noroom:{entry['player_id']}:{_cursor(session)}", _wo.popup_payload(res, portrait))


def _cpu_waiver_moves(session: Any, rng: random.Random) -> int:
    """CPU clubs occasionally waive a depth vet to promote a waiver-exempt kid."""
    from services.contract_economy import (
        _player_ovr,
        _position_bucket,
        is_core_player_protected,
        is_waiver_exempt,
        uses_nhl_contract_slot,
    )
    from services.lineup_integrity import is_injured

    league = _league(session)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    moves = 0
    for team in list(getattr(league, "teams", None) or []):
        if _tid(team) == user_tid or rng.random() >= CPU_WAIVE_DAILY_CHANCE:
            continue
        roster = list(getattr(team, "roster", None) or [])
        if len(roster) < 22:
            continue
        cands = [
            p for p in roster
            if _position_bucket(p) != "G"
            and not is_waiver_exempt(p, team, league)
            and not is_core_player_protected(p, team, league)
            and _player_ovr(p) < 78
        ]
        if not cands:
            continue
        floor = min(_player_ovr(p) for p in cands)
        tier = [p for p in cands if _player_ovr(p) <= floor + 1.5]
        victim = max(tier, key=lambda p: (int(getattr(p, "age", 0) or 0), -_player_ovr(p)))
        bucket = _position_bucket(victim)
        ahl = list(getattr(team, "ahl_roster", None) or [])
        # Call-ups never need waivers, but he has to be healthy and on an NHL contract.
        callups = [
            p for p in ahl
            if _position_bucket(p) == bucket and uses_nhl_contract_slot(p) and not is_injured(p)
        ]
        if not callups:
            continue
        up = max(callups, key=_player_ovr)
        gap = _player_ovr(victim) - _player_ovr(up)
        # Waiving a better player for a worse call-up needs a real reason (it used to
        # happen for anything within 3 OVR).
        if gap > 0:
            # A high-ceiling kid can still bump a fading depth vet.
            try:
                from app.sim_engine.progression.potential import read_player_potential99

                pot = float(read_player_potential99(up) or 0)
            except Exception:
                pot = 0.0
            young_bump = gap <= 14 and pot >= _player_ovr(victim) + 4
            try:
                vet_age = int(getattr(victim, "age", 0) or 0)
            except Exception:
                vet_age = 0
            # Or the club simply moves on from an ageing depth vet.
            vet_cut = gap <= 15 and vet_age >= 31 and rng.random() < 0.35
            if not (young_bump or vet_cut):
                continue
        res = place_on_waivers(session, team, victim, reason="cpu_roster_move", manual=False)
        if not res.get("ok"):
            continue
        team.ahl_roster = [p for p in ahl if p is not up]
        team.roster = list(getattr(team, "roster", None) or []) + [up]
        try:
            up.in_minors = False
            up.is_buried = False
            up.buried = False
            up.roster_location = "nhl"
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        moves += 1
    return moves


def _already_reassigned(team: Any, player: Any) -> bool:
    if team is None or player is None:
        return False
    for attr in ("roster", "ahl_roster", "echl_roster"):
        if any(p is player for p in list(getattr(team, attr, None) or [])):
            return True
    return False


def process_waiver_wire(session: Any) -> Dict[str, Any]:
    """Daily: close expired claim windows; let CPU clubs make waiver moves."""
    from services.contract_economy import _ensure_waiver_wire

    league = _league(session)
    if league is None or not _in_season(session):
        return {"resolved": 0}
    now = _cursor(session)
    resolved = 0
    claim_cache: Dict[str, Any] = {}
    teams_by_id = {_tid(t): t for t in list(getattr(league, "teams", None) or [])}
    for e in list(_ensure_waiver_wire(league)):
        if e.get("cleared") or e.get("claimed_by"):
            continue
        exp = e.get("expires_cursor")
        if exp is None and _already_reassigned(teams_by_id.get(str(e.get("original_team_id") or "")), e.get("player_ref")):
            # A summer entry (no claim window) whose player was already assigned to his
            # club's farm team: closing it now used to hand him to a claimer from the
            # GM's AHL roster months later. Close it as cleared and leave him there.
            e["cleared"] = True
            e["waiver_status"] = "cleared"
            try:
                e["player_ref"].on_waiver_wire = False
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            continue
        if exp is None or int(exp) <= now:
            try:
                _resolve_entry(session, e, claim_cache)
                resolved += 1
            except Exception:
                _swallowed_log.warning("waiver resolve failed for %s", e.get("player_id"), exc_info=True)
                e["cleared"] = True
                if e.get("user_claim"):
                    # Never leave a user claim hanging silently.
                    _popup(session, f"waiver_err:{e.get('player_id')}:{now}", {
                        "kind": "waiver", "source_label": "Waiver Wire", "theme": "warning",
                        "headline": f"Claim on {e.get('name') or 'player'} not processed",
                        "summary": "The league office could not process your claim. He was returned to his club.",
                        "waiver_result": {"success": False},
                        **_portrait_fields(e.get("player_ref"), e),
                    })
    rng = random.Random(f"waivers|{now}|{getattr(session, 'session_id', '')}")
    try:
        moves = _cpu_waiver_moves(session, rng)
    except Exception:
        moves = 0
    # Keep the wire list small.
    wire = _ensure_waiver_wire(league)
    if len(wire) > 400:
        league.waiver_wire = [e for e in wire if not (e.get("cleared") or e.get("claimed_by"))] + [
            e for e in wire if (e.get("cleared") or e.get("claimed_by"))
        ][-150:]
    return {"resolved": resolved, "cpu_moves": moves}
