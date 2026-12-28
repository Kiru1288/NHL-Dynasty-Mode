"""
Franchise session trade service — bridges API to SimEngine trade module.
"""

from __future__ import annotations
import os

from typing import Any, Dict, List, Optional

from services.franchise_paths import ensure_simengine_path

ensure_simengine_path()

from app.sim_engine.trades.trade_evaluator import evaluate_trade_package  # noqa: E402
from app.sim_engine.trades.trade_executor import execute_validated_trade  # noqa: E402
from app.sim_engine.trades.trade_history import get_trade_history  # noqa: E402
from app.sim_engine.trades.trade_pick_registry import (  # noqa: E402
    audit_pick_registry_integrity,
    ensure_franchise_pick_registry,
    serialize_team_picks,
    tradeable_draft_year,
    upcoming_draft_year,
)
from app.sim_engine.trades.trade_value import TRADE_VALUE_FORMULA_VERSION, pick_value_hint
from app.sim_engine.economy.cap_engine import calculate_team_cap_snapshot  # noqa: E402
from app.sim_engine.economy.team_needs import TeamNeeds  # noqa: E402
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)

# Kept in backend (uvicorn-watched) so formula bumps reload the API process.
# Keep in sync with SimEngine TRADE_VALUE_FORMULA_VERSION.
TRADE_ASSETS_CACHE_VERSION = int(TRADE_VALUE_FORMULA_VERSION) + 5  # bump: clause kick-in year


def _summarize_team_needs(needs: Dict[str, float], direction: str) -> Dict[str, Any]:
    labels: List[str] = []
    if float(needs.get("top_line_forward", 0.0)) >= 0.55:
        labels.append("Top-line F")
    if float(needs.get("top_4_defense", 0.0)) >= 0.55:
        labels.append("Top-4 D")
    if float(needs.get("goalie", 0.0)) >= 0.55:
        labels.append("G")
    if float(needs.get("depth_forward", 0.0)) >= 0.55:
        labels.append("Depth F")
    window = str(direction or "unknown").lower()
    shopping: List[str] = []
    values: List[str] = []
    if window == "rebuild":
        values.extend(["Picks", "Prospects", "Cap space"])
        shopping.append("Veteran salary")
    elif window == "contender":
        values.extend(["NHL-ready talent", "Playoff experience"])
        shopping.append("Rental upgrades")
    else:
        values.append("Balanced assets")
    return {
        "needs_short": labels,
        "shopping": shopping,
        "values": values,
    }


def _organizational_depth_summary(team: Any) -> Dict[str, Any]:
    try:
        from services.roster_compliance import summarize_team_roster_capacity

        capacity = summarize_team_roster_capacity(team)
    except Exception:
        capacity = {}

    roster = list(getattr(team, "roster", None) or [])
    ahl = list(getattr(team, "ahl_roster", None) or [])

    def _ovr(p: Any) -> float:
        fn = getattr(p, "ovr", None)
        try:
            v = float(fn() if callable(fn) else fn or 0)
        except Exception:
            v = 0.0
        return v * 99.0 if v <= 1.5 else v

    def _pos(p: Any) -> str:
        try:
            from services.roster_compliance import position_bucket

            return position_bucket(p)
        except Exception:
            ident = getattr(p, "identity", None)
            pos = getattr(ident, "position", None) if ident else getattr(p, "position", "")
            s = str(getattr(pos, "value", pos) or "").upper()
            if s in ("LW", "RW", "W", "F"):
                return "F"
            return s

    fwds = sorted([p for p in roster if _pos(p) in ("C", "F")], key=_ovr, reverse=True)
    defs = sorted([p for p in roster if _pos(p) == "D"], key=_ovr, reverse=True)
    gs = sorted([p for p in roster if _pos(p) == "G"], key=_ovr, reverse=True)
    prospects = sorted(ahl, key=_ovr, reverse=True)[:6]

    return {
        "nhl_count": int(capacity.get("nhl_count") if capacity else len(roster)),
        "ahl_count": int(capacity.get("ahl_count") if capacity else len(ahl)),
        "top_six_forwards": len(fwds[:6]),
        "top_four_defense": len(defs[:4]),
        "goalies": int(capacity.get("goalies") if capacity else len(gs)),
        "forwards": int(capacity.get("forwards") or 0),
        "defense": int(capacity.get("defense") or 0),
        "prospect_count": len(prospects),
        "pipeline_strength": round(
            sum(_ovr(p) for p in prospects[:3]) / max(1, min(3, len(prospects))),
            1,
        ) if prospects else 0.0,
    }


def _team_roster_capacity_payload(team: Any) -> Dict[str, Any]:
    from services.roster_compliance import summarize_team_roster_capacity

    return summarize_team_roster_capacity(team)


def _team_contract_slots_payload(team: Any, league: Any = None) -> Dict[str, Any]:
    from services.roster_compliance import summarize_team_contract_slots

    return summarize_team_contract_slots(team, league=league)


def _espionage_mults(session: Any) -> Dict[str, Any]:
    try:
        from services.espionage import trade_multipliers

        return trade_multipliers(session)
    except Exception:
        return {}


def _user_habit_bump(ctx: Dict[str, Any], package: Any, team_id: str) -> tuple:
    try:
        from services.the_book import bump

        return bump(ctx, package, team_id)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return 0.0, ""


def _gm_rule_check(package: Any, league: Any, team_by_id: Dict[str, Any], ctx: Dict[str, Any]):
    """GM Office CBA rules (holiday freeze, offer-sheet ban, retention re-acquire, owner budget)."""
    from services.gm_powers import extra_rule_check

    return extra_rule_check(package, league, team_by_id, ctx)


def _apply_gm_office(session: Any, ctx: Dict[str, Any], assets_by_team: Dict[str, Any]) -> Dict[str, Any]:
    """Strip non-engine assets and fold GM Office multipliers into the value context."""
    try:
        from services.gm_powers import package_mults, strip_package

        assets_by_team = strip_package(assets_by_team)
        ctx["espionage_mults"] = package_mults(session, ctx, assets_by_team)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return assets_by_team


def _trade_context(session: Any) -> Dict[str, Any]:
    sim = session.sim
    league = getattr(sim, "league", None)
    if league is not None:
        # Trade value reads current-season production from the live ledger.
        try:
            setattr(league, "player_season_stats", getattr(session, "player_season_stats", None))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        # Pick / finish projections read each club's live record.
        try:
            from app.sim_engine.trades.trade_value import sync_trade_standings

            sync_trade_standings(league, getattr(session, "standings", None))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    cal = getattr(session, "nhl_calendar", None) or []
    cursor = int(getattr(session, "calendar_cursor", 0) or 0)
    max_d = max(40, int(getattr(session, "nhl_regular_season_last_index", 192) or 192))
    from services.franchise_sim import publish_trade_deadline_state

    deadline = publish_trade_deadline_state(session)
    deadline_phase = float(deadline["deadline_phase"])
    calendar_iso = ""
    if 0 <= cursor < len(cal):
        calendar_iso = str(cal[cursor].get("iso") or "")

    season_y = int(getattr(session, "season_calendar_year", 2025) or 2025)
    draft_y = upcoming_draft_year(season_y)
    draft_done = bool(getattr(session, "draft_completed", False))
    trade_y = tradeable_draft_year(season_y, draft_completed=draft_done)
    try:
        from services.franchise_entry_draft import build_known_pick_slots

        known_slots = build_known_pick_slots(session)
    except Exception:
        known_slots = {}
    draft_state = getattr(session, "draft_state", None) or {}
    draft_day_live = bool(draft_state.get("draft_started")) and not bool(
        draft_state.get("draft_completed") or draft_done
    )
    # Clause consents (NMC / NTC waivers) are windowed: drop expired ones first.
    from app.sim_engine.trades.clause_consent import prune_expired_consents, waiver_window

    try:
        prune_expired_consents(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    clause_window = waiver_window(session)
    return {
        "sim": sim,
        "league": league,
        "team_by_id": dict(session.team_by_id or {}),
        "user_team_id": str(session.user_team_id),
        "season_year": season_y,
        "draft_year": draft_y,
        "tradeable_draft_year": trade_y,
        "draft_completed": draft_done,
        "draft_day_trade": draft_day_live,
        "known_pick_slots": known_slots,
        "season_is_calendar": True,
        "use_upcoming_draft_year": True,
        "calendar_cursor": cursor,
        "calendar_iso": calendar_iso,
        "regular_season_last_index": max_d,
        "deadline_phase": deadline_phase,
        "days_to_deadline": deadline["days_to_deadline"],
        "trade_deadline_passed": deadline["freeze_active"],
        "tank_pressure_by_team": dict(getattr(session, "transcendent_tank_pressure", None) or {}),
        "transcendent_active": bool(getattr(session, "transcendent_draft_prospect_id", None)),
        "standings": getattr(session, "standings", None),
        "ntc_waivers": dict(getattr(session, "ntc_waivers", None) or {}),
        "clause_consent_authoritative": True,
        "clause_window_key": clause_window.get("key"),
        "player_season_stats": getattr(session, "player_season_stats", None),
        # Rare "offer you can't refuse" packages the Trade Finder surfaced: still legal,
        # but the desperate club has already agreed to the price.
        "espionage_mults": _espionage_mults(session),
        "session": session,
        "user_habit_bump": _user_habit_bump,
        "extra_rule_check": _gm_rule_check,
        "desperate_offer_keys": {
            k for k, exp in (getattr(session, "_desperate_offers", None) or {}).items()
            if int(exp or 0) >= int(cursor or 0)
        },
    }


def request_ntc_waiver(
    session: Any,
    *,
    player_id: str,
    source_team_id: str,
    destination_team_id: str,
    preview: bool = False,
) -> Dict[str, Any]:
    """Check or request consent for this exact move. Previews never spend an ask."""
    ctx = _trade_context(session)
    team_by_id = ctx["team_by_id"] or {}
    src = team_by_id.get(str(source_team_id))
    dest = team_by_id.get(str(destination_team_id))
    if src is None:
        raise ValueError(f"Unknown source team: {source_team_id}")
    if dest is None:
        raise ValueError(f"Unknown destination team: {destination_team_id}")

    from app.sim_engine.trades.trade_asset import find_player_in_organization

    player, _loc, _ = find_player_in_organization(src, str(player_id))
    if player is None:
        # He moved while the desk was open. Ask at the club that holds him now.
        for tid, team in team_by_id.items():
            player, _loc, _ = find_player_in_organization(team, str(player_id))
            if player is not None:
                src, source_team_id = team, str(tid)
                break
    if player is None:
        raise ValueError("He is no longer with a club, so there is no clause to waive. Refresh the trade.")

    from app.sim_engine.trades.clause_consent import ask_status, clause_trade_permission, request_clause_waiver

    if str(source_team_id) == str(destination_team_id) or str(session.user_team_id) not in (str(source_team_id), str(destination_team_id)):
        raise ValueError("Choose a trade between your team and another club.")
    if preview:
        permission = clause_trade_permission(
            player, source_team_id=source_team_id, destination_team_id=destination_team_id,
            waivers=ctx["ntc_waivers"], window_key=ctx["clause_window_key"],
        )
        status = ask_status(session, str(player_id), destination_team_id, source_team_id=source_team_id)
        return {
            "accepted": permission["allowed"], "clause_label": permission["clause_label"],
            "can_request": bool(not permission["allowed"] and status["can_ask"]),
            "reason": status.get("reason") or permission["reason"],
            "reask_after_label": status.get("reask_after_label"),
            "expires_label": (permission.get("entry") or {}).get("expires_label"),
            "waived": permission["waived"],
        }

    decision = request_clause_waiver(
        session, player, source_team=src, destination_team=dest, origin="trade_meeting",
        team_by_id=team_by_id, context=ctx,
    )
    return decision


def clause_desk(session: Any, player_id: str = "") -> Dict[str, Any]:
    """Your protected players, and for one of them every club's waiver status and odds."""
    from app.sim_engine.trades.clause_consent import (
        ask_status, clause_profile, consent_allows, consent_status_for_player, preview_waiver_chance, waiver_window,
    )
    from services.gm_powers import _prow, ntc_detail

    uid = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(uid)
    if team is None:
        raise ValueError("No user team.")
    win = waiver_window(session)
    players = []
    for p in list(getattr(team, "roster", None) or []):
        if str(clause_profile(p).get("label") or "None") == "None":
            continue
        row = _prow(session, p, team, "NHL")
        row["consent"] = consent_status_for_player(session, p, source_team_id=uid)
        players.append(row)
    players.sort(key=lambda r: -float(r.get("cap") or 0))
    pick = str(player_id or "") if any(r["id"] == str(player_id or "") for r in players) else (players[0]["id"] if players else "")
    detail = None
    if pick:
        player = next(p for p in team.roster if str(getattr(p, "id", "")) == pick)
        detail = ntc_detail(session, pick) or {}
        status = consent_status_for_player(session, player, source_team_id=uid)
        entry = None
        try:
            from app.sim_engine.trades.clause_consent import active_consent

            entry = active_consent(session, pick, source_team_id=uid)
        except Exception:
            entry = None
        general = ask_status(session, pick, None, source_team_id=uid)
        preview = preview_waiver_chance(session, player, team, _trade_context(session))
        for row in detail.get("grid") or []:
            tid = str(row.get("team_id") or "")
            if row.get("status") == "approved":
                row["state"] = "approved"
                continue
            if entry is not None and consent_allows(entry, tid, window_key=win["key"], source_team_id=uid):
                row["state"] = "waived"
                continue
            st = ask_status(session, pick, tid, source_team_id=uid)
            row["state"] = "declined" if st["status"] == "declined" else "ask"
            if st["status"] == "declined":
                row["reask_after_label"] = st.get("reask_after_label")
        detail.update({
            "consent": status,
            "general": {
                "can_ask": bool(general["can_ask"]),
                "status": general["status"],
                "reason": general.get("reason") or "",
                "chance": preview.get("chance"),
                "notes": preview.get("notes") or [],
                "factors": [{"text": f["text"], "good": f["delta"] > 0, "points": round(abs(f["delta"]) * 100)} for f in (preview.get("factors") or [])][:7],
            },
        })
    return {
        "ok": True,
        "team_id": uid,
        "players": players,
        "player_id": pick,
        "detail": detail,
        "window": {"label": win["label"], "ends_label": win["ends_label"], "key": win["key"]},
    }


def ask_clause_waiver(session: Any, player_id: str, *, scope: str = "any", team_ids: Optional[List[str]] = None) -> Dict[str, Any]:
    """Trade Hub ask: waive for any club, or for the clubs the GM picked."""
    from app.sim_engine.trades.clause_consent import request_clause_waiver, request_clause_waiver_list

    uid = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(uid)
    player = next((p for p in list(getattr(team, "roster", None) or []) if str(getattr(p, "id", "")) == str(player_id)), None)
    if player is None:
        raise ValueError("Player is not on your NHL roster.")
    ctx = _trade_context(session)
    team_by_id = ctx["team_by_id"] or {}
    if scope == "teams":
        decision = request_clause_waiver_list(
            session, player, source_team=team, destination_team_ids=list(team_ids or []),
            team_by_id=team_by_id, context=ctx,
        )
    else:
        decision = request_clause_waiver(
            session, player, source_team=team, destination_team=None, origin="trade_hub_general",
            team_by_id=team_by_id, context=ctx,
        )
        name = decision.get("player_name") or "He"
        label = decision.get("clause_label") or "clause"
        if decision.get("cached") or decision.get("blocked"):
            decision["message"] = str(decision.get("reason") or "")
        elif decision.get("named_team_ids"):
            pass  # he named his clubs; the message already says which
        elif decision.get("accepted"):
            allowed = list((decision.get("consent") or {}).get("allowed_team_ids") or [])
            decision["message"] = (
                f"{name} agreed to waive his {label}"
                + (f" for {len(allowed)} clubs on his list" if allowed else " for any trade")
                + f" until {decision.get('expires_label')}. {decision.get('reason')}."
            )
        else:
            decision["message"] = (
                f"{name} won't waive his {label}. {decision.get('reason')}."
                + (f" Ask again after {decision.get('reask_after_label')}." if decision.get("reask_after_label") else "")
            )
    if decision.get("asked", True) and not decision.get("cached"):
        session._cached_trade_assets_payload = None
        session._cached_trade_assets_json = None
    return {"decision": decision, **clause_desk(session, str(player_id))}


def _ensure_trade_infrastructure(session: Any) -> Dict[str, Any]:
    """Prepare the league for a trade call and return the trade context (built once)."""
    ctx = _trade_context(session)
    league = ctx["league"]
    if league is None:
        return ctx
    try:
        setattr(league, "season_year", int(ctx["season_year"]))
        setattr(league, "current_season", int(ctx["season_year"]))
        setattr(league, "draft_year", int(ctx.get("tradeable_draft_year") or ctx["draft_year"]))
        setattr(league, "draft_completed", bool(ctx.get("draft_completed")))
        setattr(league, "season_is_calendar", True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    ensure_franchise_pick_registry(
        league,
        season_calendar_year=int(ctx["season_year"]),
        years_ahead=4,
        draft_completed=bool(ctx.get("draft_completed")),
    )
    try:
        from services.franchise_entry_draft import build_known_pick_slots

        ctx["known_pick_slots"] = build_known_pick_slots(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return ctx


def _trade_state_signature(session: Any, assets_by_team: Dict[str, Any]) -> str:
    import hashlib

    league = getattr(getattr(session, "sim", None), "league", None)
    parts = [
        str(int(getattr(session, "calendar_cursor", 0) or 0)),
        str(getattr(session, "phase", "") or ""),
        str(len(getattr(league, "trade_history", None) or [])),
        str(len(getattr(session, "ntc_waivers", None) or {})),
        str(int(getattr(session, "_clause_consent_revision", 0) or 0)),
        str((getattr(session, "espionage", None) or {}).get("rev", 0) if isinstance(getattr(session, "espionage", None), dict) else 0),
    ]
    team_by_id = getattr(session, "team_by_id", None) or {}
    for tid in sorted(str(t) for t in (assets_by_team or {}).keys()):
        tm = team_by_id.get(tid)
        if tm is None:
            continue
        for attr in ("roster", "ahl_roster", "prospect_pool"):
            parts.append(",".join(sorted(str(getattr(p, "id", "")) for p in (getattr(tm, attr, None) or []))))
        # Injury status changes a player's value; don't reuse an evaluation from before he got hurt.
        try:
            from app.sim_engine.economy.team_needs import is_player_injured  # noqa: WPS433

            parts.append(",".join(sorted(str(getattr(p, "id", "")) for p in (getattr(tm, "roster", None) or []) if is_player_injured(p))))
        except Exception:
            pass
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


GM_PATIENCE_WARN = 3  # rejected proposals to one GM in a day before he warns you
GM_PATIENCE_LIMIT = 5  # ...and before he stops taking calls until tomorrow
PING_PONG_DAYS = 30
GM_PREVIEW_PROBES_PER_STRIKE = 6  # distinct rejected previews to one GM in a day per patience strike


def _partners_of(session: Any, assets_by_team: Dict[str, Any]) -> List[str]:
    utid = str(getattr(session, "user_team_id", "") or "")
    out: List[str] = []
    seen = set()
    for tid in (assets_by_team or {}).keys():
        sid = str(tid)
        if sid and sid != utid and sid not in seen:
            seen.add(sid)
            out.append(sid)
    for assets in (assets_by_team or {}).values():
        for a in assets or []:
            if not isinstance(a, dict):
                continue
            sid = str(a.get("team") or a.get("source_team_id") or "")
            if sid and sid != utid and sid not in seen:
                seen.add(sid)
                out.append(sid)
    return out


def _partner_of(session: Any, assets_by_team: Dict[str, Any]) -> str:
    partners = _partners_of(session, assets_by_team)
    return partners[0] if partners else ""


def _user_participation_block(session: Any, assets_by_team: Dict[str, Any]) -> Optional[str]:
    """A GM can only make his own trades. The hub took any two clubs: the user could
    push a CPU-to-CPU deal through (e.g. ship a rival's player away) without being in it."""
    utid = str(getattr(session, "user_team_id", "") or "")
    keys = {str(k) for k in (assets_by_team or {}).keys()}
    sources = {
        str((a or {}).get("team") or (a or {}).get("source_team_id") or "")
        for assets in (assets_by_team or {}).values() for a in (assets or []) if isinstance(a, dict)
    }
    if utid and utid not in keys and utid not in sources:
        return "Your club has to be part of the trade."
    from services.challenges import block_trade

    return block_trade(session, assets_by_team) or None


def _ping_pong_block(session: Any, assets_by_team: Dict[str, Any]) -> Optional[str]:
    """U21: a GM won't hand back a player he just traded you (or take back one he just sent)."""
    utid = str(getattr(session, "user_team_id", "") or "")
    partners = set(_partners_of(session, assets_by_team))
    if not partners:
        return None
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    league = getattr(getattr(session, "sim", None), "league", None)
    hist = list(getattr(league, "trade_history", None) or []) if league is not None else []
    moving = {}
    for tid, assets in (assets_by_team or {}).items():
        for a in assets or []:
            if str((a or {}).get("type") or "") in ("player", "prospect"):
                moving[str(a.get("id") or "")] = str(tid)
    for row in reversed(hist[-200:]):
        if not isinstance(row, dict):
            continue
        day = row.get("calendar_day")
        if day is None or cur - int(day or 0) > PING_PONG_DAYS:
            continue
        teams = {str(t) for t in (row.get("participating_teams") or [])}
        if utid not in teams or not (teams & partners):
            continue
        for m in list(row.get("moved_players") or []):
            pid = str((m or {}).get("asset_id") or "")
            # He'd be going straight back to the club that just traded him away.
            if pid in moving and str(m.get("source_team_id")) == moving[pid]:
                name = str(m.get("player_name") or "that player")
                return f"They just made the trade for {name} — they aren't reversing it this soon."
    return None


def _room_note(session: Any, assets_by_team: Any) -> str:
    """Which of your players would lose a close friend."""
    try:
        from services.the_room import trade_note

        me = str(getattr(session, "user_team_id", ""))
        return trade_note(session, [str(a.get("id") or a.get("asset_id") or a.get("player_id") or "") for tid, rows in (assets_by_team or {}).items() if str(tid) != me for a in rows or []])
    except Exception:
        _swallowed_log.debug("room note failed", exc_info=True)
        return ""


def evaluate_franchise_trade(
    session: Any,
    *,
    assets_by_team: Dict[str, List[Dict[str, Any]]],
    record_rumor_fallout: bool = False,
) -> Dict[str, Any]:
    """Evaluate a package. ``record_rumor_fallout`` marks a real proposal (Propose button):
    it counts against the GM's patience and leaks rumours when rejected (U9, U24)."""
    try:
        from app.sim_engine.trades.trade_asset import register_lookup_league

        register_lookup_league(getattr(getattr(session, "sim", None), "league", None))
    except Exception:
        pass
    _not_mine = _user_participation_block(session, assets_by_team)
    if _not_mine:
        return {"accepted": False, "can_execute": False, "verdict": "rejected",
                "rejection_reasons": [_not_mine], "cap_impact": {}}
    partners = _partners_of(session, assets_by_team)
    partner = partners[0] if partners else ""
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    patience = dict(getattr(session, "_gm_patience", None) or {})
    if record_rumor_fallout and partners:
        for pid in partners:
            pkey = f"{cur}|{pid}"
            if int(patience.get(pkey, 0) or 0) >= GM_PATIENCE_LIMIT:
                return {
                    "accepted": False,
                    "can_execute": False,
                    "verdict": "rejected",
                    "rejection_reasons": ["Their GM has stopped taking your calls today. Try again tomorrow."],
                    "gm_patience": {"rejections_today": int(patience.get(pkey, 0)), "limit": GM_PATIENCE_LIMIT},
                    "cap_impact": {},
                }
    public = dict(_evaluate_franchise_trade_core(session, assets_by_team=assets_by_team))
    public["room_note"] = _room_note(session, assets_by_team)
    block = _ping_pong_block(session, assets_by_team)
    if block:
        public["accepted"] = False
        public["verdict"] = "rejected"
        public["rejection_reasons"] = [block] + [r for r in list(public.get("rejection_reasons") or []) if r != block]
    if not record_rumor_fallout and partners and not public.get("accepted"):
        # Tyre-kicking: every few distinct rejected previews to the same GM in a day
        # costs one patience strike, so a package can't be tuned against him forever.
        import hashlib

        sig = hashlib.sha256(repr(sorted((assets_by_team or {}).items())).encode()).hexdigest()[:12]
        probes = {k: v for k, v in dict(getattr(session, "_gm_probe_seen", None) or {}).items() if str(k).startswith(f"{cur}|")}
        for pid in partners:
            pkey = f"{cur}|{pid}"
            seen = set(probes.get(pkey) or ())
            if sig not in seen:
                seen.add(sig)
                probes[pkey] = sorted(seen)
                session._gm_probe_seen = probes
                if len(seen) % GM_PREVIEW_PROBES_PER_STRIKE == 0:
                    patience = {k: v for k, v in patience.items() if str(k).startswith(f"{cur}|")}
                    patience[pkey] = int(patience.get(pkey, 0) or 0) + 1
                    session._gm_patience = patience
            if int(patience.get(pkey, 0) or 0) >= GM_PATIENCE_WARN:
                public["rejection_reasons"] = list(public.get("rejection_reasons") or []) + [
                    "Their GM is getting tired of the back-and-forth today."
                ]
    if record_rumor_fallout and partners:
        if not public.get("accepted"):
            patience = {k: v for k, v in patience.items() if str(k).startswith(f"{cur}|")}
            for pid in partners:
                pkey = f"{cur}|{pid}"
                n = int(patience.get(pkey, 0) or 0) + 1
                patience[pkey] = n
                public["gm_patience"] = {"rejections_today": n, "limit": GM_PATIENCE_LIMIT}
                if n >= GM_PATIENCE_WARN:
                    left = GM_PATIENCE_LIMIT - n
                    msg = (
                        "Their GM is losing patience with these offers."
                        + (f" {left} more and he stops taking your calls today." if left > 0 else " He's done for today.")
                    )
                    public["rejection_reasons"] = list(public.get("rejection_reasons") or []) + [msg]
            session._gm_patience = patience
        try:
            from app.sim_engine.franchise.storyline_engine import record_trade_hub_evaluation  # noqa: WPS433

            record_trade_hub_evaluation(session, public, dict(assets_by_team or {}), proposal_submitted=True)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return public


def quote_franchise_trade(session: Any, *, assets_by_team: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """What each asset in the package is worth to the club that would receive it.

    The Trade Hub pool prices every player from the user's own perspective (cached,
    acquirer = user club), but the real evaluation prices the user's outgoing players
    as the PARTNER sees them (needs, window, identity fit, size taste...). So a package
    showed one number and then "dropped" the moment it was proposed. This runs the same
    evaluator, read-only, and returns only the values: no verdict, no counter, and no
    GM-patience / rumour bookkeeping, so it's safe to call on every change.
    """
    try:
        from app.sim_engine.trades.trade_asset import register_lookup_league

        register_lookup_league(getattr(getattr(session, "sim", None), "league", None))
    except Exception:
        pass
    if _user_participation_block(session, assets_by_team):
        return {"quote": True, "value_breakdown": {}}
    try:
        full = dict(_evaluate_franchise_trade_core(session, assets_by_team=assets_by_team) or {})
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return {"quote": True, "value_breakdown": {}}
    keep = ("asset_id", "player_id", "id", "type", "name", "trade_value", "total", "value_tier")
    vb_out: Dict[str, Any] = {}
    for tid, side in dict(full.get("value_breakdown") or {}).items():
        if not isinstance(side, dict):
            continue
        rows = []
        for row in list(side.get("incoming") or []):
            if isinstance(row, dict):
                rows.append({k: row.get(k) for k in keep if row.get(k) is not None})
        vb_out[str(tid)] = {"incoming": rows}
    bal = dict((full.get("trade_review") or {}).get("trade_balance") or {})
    return {
        "quote": True,
        "room_note": _room_note(session, assets_by_team),
        "value_breakdown": vb_out,
        "trade_review": {"trade_balance": {k: bal.get(k) for k in ("user_out", "user_in") if k in bal}},
    }


def user_cap_overage_reason(evaluation: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    """Hard guard: never let a trade finish with the user's club over the salary cap.

    Uses the full-season cap hit after the trade (no in-season proration), against the
    upper limit — or the LTIR effective limit when the rules engine said LTIR relief
    backs the deal. The game has no offseason 10% overage allowance, so the cap is strict.
    A deal that sheds salary (net cap change <= 0) is always allowed: that is how an
    over-cap club gets compliant.
    """
    try:
        utid = str(ctx.get("user_team_id") or "")
        imp = dict((evaluation.get("cap_impact") or {}).get(utid) or {})
        delta_full = float(imp.get("delta_full", imp.get("delta", 0.0)) or 0.0)
        if delta_full <= 0.001:
            return None
        team = (ctx.get("team_by_id") or {}).get(utid)
        if team is None:
            return None
        from app.sim_engine.economy.cap_engine import calculate_team_cap_snapshot
        from app.sim_engine.trades.trade_rules import _season_label

        snap = calculate_team_cap_snapshot(
            team,
            league=ctx.get("league"),
            season_label=_season_label(ctx),
            calendar_cursor=int(ctx.get("calendar_cursor", 0) or 0),
            regular_season_last_index=int(ctx.get("regular_season_last_index", 192) or 192),
        )
        upper = float(snap.get("upperLimit", 0.0) or 0.0)
        if upper <= 0:
            return None
        limit = upper
        if imp.get("ltir_relief_used"):
            limit = max(upper, float(snap.get("effectiveCapLimit", upper) or upper))
        after = float(snap.get("totalCapHit", 0.0) or 0.0) + delta_full
        if after <= limit + 0.01:
            return None
        over = after - limit
        return (
            f"Your team would be ${over:.2f}M over the salary cap after this trade. "
            f"Send back at least ${over:.2f}M in cap hit, ask them to retain salary, or remove an incoming contract."
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return None


def apply_user_cap_guard(public: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    """Mark an evaluation illegal when it leaves the user over the cap; returns the reason."""
    reason = user_cap_overage_reason(public, ctx)
    if not reason:
        return None
    public["accepted"] = False
    public["can_execute"] = False
    public["verdict"] = "cap_illegal"
    reasons = [str(r) for r in list(public.get("rejection_reasons") or []) if r]
    try:
        from app.sim_engine.trades.trade_rules import _team_label

        utid = str(ctx.get("user_team_id") or "")
        label = _team_label((ctx.get("team_by_id") or {}).get(utid), utid)
        # The engine's terse "TOR: Trade would exceed usable cap space" says the same thing.
        reasons = [r for r in reasons if not (r.startswith(f"{label}:") and "cap" in r.lower())]
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    public["rejection_reasons"] = [reason] + [r for r in reasons if r != reason]
    return reason


def _evaluate_franchise_trade_core(
    session: Any,
    *,
    assets_by_team: Dict[str, List[Dict[str, Any]]],
    record_rumor_fallout: bool = False,
) -> Dict[str, Any]:
    import hashlib

    stats_rev = int(getattr(session, "_stats_revision", 0) or 0)
    assets_key = hashlib.sha256(repr(sorted((assets_by_team or {}).items())).encode()).hexdigest()[:24]
    # The verdict depends on rosters, the calendar and the trade log, not just stats:
    # key on all of them so an executed trade or a roster move never serves a stale verdict.
    gm_rev = int((getattr(session, "gm_powers", None) or {}).get("rev") or 0)
    cache_key = f"{stats_rev}|{assets_key}|{_trade_state_signature(session, assets_by_team)}|gm{gm_rev}"
    cached = getattr(session, "_trade_eval_cache", None)
    try:
        from services.cpu_inbound_offers import package_matches_open_inbound

        honored_inbound = package_matches_open_inbound(session, assets_by_team)
    except Exception:
        honored_inbound = False
    if isinstance(cached, dict) and not honored_inbound and str(cached.get("key") or "") == cache_key:
        payload = cached.get("payload")
        if isinstance(payload, dict):
            out = dict(payload)
            if not out.get("trade_id"):
                cur = int(getattr(session, "calendar_cursor", 0) or 0)
                out["trade_id"] = f"trade_{cur}_{assets_key[:8]}"
            return out
    ctx = _ensure_trade_infrastructure(session)
    if honored_inbound:
        ctx["user_accepted_inbound_offer"] = True
    assets_by_team = _apply_gm_office(session, ctx, assets_by_team)
    try:
        from services.franchise_sim import ensure_player_financials

        league = ctx["league"]
        season_y = int(ctx["season_year"])
        touched: set[str] = set()
        for assets in (assets_by_team or {}).values():
            for asset in assets or []:
                if str(asset.get("type") or "").lower() != "player":
                    continue
                pid = str(asset.get("id") or "")
                tid = str(asset.get("team") or "")
                if not pid or pid in touched:
                    continue
                touched.add(pid)
                team = (ctx["team_by_id"] or {}).get(tid)
                if team is None:
                    continue
                for p in getattr(team, "roster", None) or []:
                    if str(getattr(p, "id", "") or "") == pid:
                        ensure_player_financials(p, league, season_y, team=team)
                        break
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    result = evaluate_trade_package(
        dict(assets_by_team or {}),
        league=ctx["league"],
        team_by_id=ctx["team_by_id"],
        context=ctx,
        user_team_id=ctx["user_team_id"],
    )
    public = {k: v for k, v in result.items() if not str(k).startswith("_")}
    if ctx.get("gm_power_notes"):
        public["gm_power_notes"] = list(ctx.get("gm_power_notes") or [])
    cur = int(getattr(session, "calendar_cursor", 0) or 0)
    public["trade_id"] = f"trade_{cur}_{assets_key[:8]}"
    # Always expose human-readable rejection reasons + dual-team cap impact for Trade Hub.
    reasons = public.get("rejection_reasons")
    if not isinstance(reasons, list):
        public["rejection_reasons"] = [str(reasons)] if reasons else []
    else:
        public["rejection_reasons"] = [str(r) for r in reasons if r]
    cap_impact = dict(public.get("cap_impact") or {})
    public["cap_impact"] = {str(tid): dict(payload or {}) for tid, payload in cap_impact.items()}
    apply_user_cap_guard(public, ctx)
    try:
        from services.franchise_sim import preview_trade_fan_reaction  # noqa: WPS433

        partner_id = ""
        utid = str(ctx.get("user_team_id") or "")
        for tid in (assets_by_team or {}).keys():
            if str(tid) != utid:
                partner_id = str(tid)
                break
        public["fan_reaction"] = preview_trade_fan_reaction(
            session,
            dict(assets_by_team or {}),
            public,
            partner_team_id=partner_id or None,
        )
        from services.franchise_sim import build_trade_review_payload  # noqa: WPS433

        public["trade_review"] = build_trade_review_payload(
            session,
            public,
            dict(assets_by_team or {}),
            partner_team_id=partner_id or None,
            user_team_id=utid,
            fan_reaction=public.get("fan_reaction"),
        )
        review = public.get("trade_review") or {}
        if isinstance(review, dict) and review.get("block_detail"):
            public["block_detail"] = review.get("block_detail")
    except Exception:
        public.setdefault("rejection_reasons", public.get("rejection_reasons") or [])
        public.setdefault("cap_impact", public.get("cap_impact") or {})
    # Evaluation previews must never damage player OVR.
    if record_rumor_fallout:
        try:
            from app.sim_engine.franchise.storyline_engine import record_trade_hub_evaluation  # noqa: WPS433

            record_trade_hub_evaluation(
                session,
                public,
                dict(assets_by_team or {}),
                proposal_submitted=True,
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    session._trade_eval_cache = {"key": cache_key, "payload": public}
    return public


def process_pending_trade_waivers(session: Any) -> List[Dict[str, Any]]:
    """Put non-exempt players a CPU club sent down after a trade on waivers (U10)."""
    league = getattr(getattr(session, "sim", None), "league", None)
    queue = list(getattr(league, "_pending_trade_waivers", None) or []) if league is not None else []
    if not queue:
        return []
    try:
        league._pending_trade_waivers = []
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    try:
        from services.waivers import place_on_waivers
    except Exception:
        return out
    user_tid = str(getattr(session, "user_team_id", "") or "")
    teams = {str(getattr(t, "team_id", "")): t for t in list(getattr(league, "teams", None) or [])}
    for item in queue:
        tid = str((item or {}).get("team_id") or "")
        pid = str((item or {}).get("player_id") or "")
        team = teams.get(tid)
        if team is None or not pid or tid == user_tid:
            continue
        player = next((p for p in list(getattr(team, "ahl_roster", None) or []) if str(getattr(p, "id", "")) == pid), None)
        if player is None:
            continue
        try:
            res = place_on_waivers(session, team, player, reason="trade_roster_room", manual=False)
            if res and res.get("ok", True):
                out.append({"team_id": tid, "player_id": pid})
            else:
                # NMC or similar: he stays in the AHL as before.
                continue
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return out


OFFSEASON_TRADE_WINDOWS = {
    # stage → (label, max deals)
    "salary_cap": ("after the Cup", 3),
    "draft": ("on the draft floor", 4),
    "free_agency": ("on July 1", 3),
}


def run_offseason_cpu_trade_window(session: Any, stage: str) -> List[Dict[str, Any]]:
    """C6: CPU clubs trade in the summer too — after the Cup, at the draft and on July 1."""
    window = OFFSEASON_TRADE_WINDOWS.get(str(stage or ""))
    if window is None:
        return []
    done = set(getattr(session, "_offseason_trade_windows_done", None) or set())
    key = f"{int(getattr(session, 'season_calendar_year', 0) or 0)}:{stage}"
    if key in done:
        return []
    done.add(key)
    session._offseason_trade_windows_done = done
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None:
        return []
    label, cap = window
    try:
        from app.sim_engine.trades.cpu_trade_proposer import propose_and_execute_cpu_trades

        try:
            setattr(league, "_franchise_user_team_id", str(getattr(session, "user_team_id", "") or ""))
            setattr(league, "_franchise_phase", str(getattr(session, "phase", "") or "offseason"))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        rows = propose_and_execute_cpu_trades(
            league,
            max_executions=int(cap),
            calendar_cursor=int(getattr(session, "calendar_cursor", 0) or 0),
            regular_season_last_index=int(getattr(session, "nhl_regular_season_last_index", 0) or 192),
            offseason=True,
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return []
    session._trade_eval_cache = None
    try:
        from services.franchise_sim import _merge_trade_storyline_enrichment, _record_storyline

        cal_idx = int(getattr(session, "calendar_cursor", 0) or 0)
        iso = ""
        cal = getattr(session, "nhl_calendar", None) or []
        if 0 <= cal_idx < len(cal) and isinstance(cal[cal_idx], dict):
            iso = str(cal[cal_idx].get("iso") or "")
        for t in rows or []:
            if not isinstance(t, dict):
                continue
            # Same wire payload as in-season deals: both sides, the assets, and the values.
            # A headline-only row shows up on the storylines trade desk with an empty ticket.
            ev = {
                "type": "trade",
                "priority": "MEDIUM",
                "date": cal_idx,
                "calendar_iso": iso,
                "headline": str(t.get("headline") or "Trade completed"),
                "summary": str(t.get("reason_text") or f"A deal {label}."),
                "team": str(t.get("to_team_id") or ""),
                "to_team_id": str(t.get("to_team_id") or ""),
                "from_team_id": str(t.get("from_team_id") or ""),
                "trade_id": str(t.get("trade_id") or ""),
                "trade_category": str(t.get("trade_category") or ""),
                "importance": str(t.get("importance") or "standard"),
                "reason_codes": list(t.get("reason_codes") or []),
                "reason_text": str(t.get("reason_text") or ""),
                "execution": dict(t.get("execution") or {}),
                "outgoing": list(t.get("outgoing") or []),
                "incoming": list(t.get("incoming") or []),
                "offseason_window": label,
            }
            ev = _merge_trade_storyline_enrichment(
                session, ev, calendar_idx=cal_idx, iso=iso,
            )
            _record_storyline(session, ev)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        process_pending_trade_waivers(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return list(rows or [])


def _user_roster_overflow(session: Any, ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    tid = str(ctx.get("user_team_id") or "")
    team = (ctx.get("team_by_id") or {}).get(tid)
    if team is None:
        return None
    from services.roster_compliance import iter_active_nhl_roster

    n = len(iter_active_nhl_roster(team))  # IR and buried players don't count
    if n <= 23:
        return None
    return {
        "roster_size": n,
        "limit": 23,
        "over_by": n - 23,
        "message": f"Your NHL roster is at {n}. Send down or waive {n - 23} player{'s' if n - 23 != 1 else ''} before the next game.",
    }


def execute_franchise_trade(
    session: Any,
    *,
    assets_by_team: Dict[str, List[Dict[str, Any]]],
    record_notifications_fn: Optional[Any] = None,
    gm_extras: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate and execute trade; raises ValueError on failure."""
    try:
        from app.sim_engine.trades.trade_asset import register_lookup_league

        register_lookup_league(getattr(getattr(session, "sim", None), "league", None))
    except Exception:
        pass
    _not_mine = _user_participation_block(session, assets_by_team)
    if _not_mine:
        raise ValueError(_not_mine)
    ctx = _ensure_trade_infrastructure(session)
    session._trade_eval_cache = None
    raw_assets_by_team = dict(assets_by_team or {})
    assets_by_team = _apply_gm_office(session, ctx, assets_by_team)
    try:
        from services.cpu_inbound_offers import package_matches_open_inbound

        if package_matches_open_inbound(session, assets_by_team):
            ctx["user_accepted_inbound_offer"] = True
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    block = _ping_pong_block(session, assets_by_team)
    if block:
        raise ValueError(block)

    evaluation = evaluate_trade_package(
        dict(assets_by_team or {}),
        league=ctx["league"],
        team_by_id=ctx["team_by_id"],
        context=ctx,
        user_team_id=ctx["user_team_id"],
    )
    _cap_block = user_cap_overage_reason(evaluation, ctx)
    if _cap_block:
        raise ValueError(_cap_block)
    if not bool(evaluation.get("accepted")):
        # Trade rumor fallout only applies to real rejected proposals.
        try:
            from app.sim_engine.franchise.storyline_engine import record_trade_hub_evaluation  # noqa: WPS433

            public_eval = {k: v for k, v in evaluation.items() if not str(k).startswith("_")}
            record_trade_hub_evaluation(
                session,
                public_eval,
                dict(assets_by_team or {}),
                proposal_submitted=True,
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    exec_result = execute_validated_trade(
        evaluation,
        league=ctx["league"],
        team_by_id=ctx["team_by_id"],
        context=ctx,
        user_team_id=ctx["user_team_id"],
    )
    try:
        # CPU clubs re-pick their systems for the roster they now have.
        from app.sim_engine.systems.tactics import refresh_cpu_systems

        for _tid in list((assets_by_team or {}).keys()):
            _tm = (ctx.get("team_by_id") or {}).get(str(_tid))
            if _tm is not None:
                refresh_cpu_systems(_tm)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if ctx.get("user_accepted_inbound_offer"):
        try:
            from services.cpu_inbound_offers import mark_matching_inbound_accepted

            mark_matching_inbound_accepted(session, assets_by_team)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        from app.sim_engine.franchise.storyline_engine import apply_trade_universe_relocation  # noqa: WPS433

        history = exec_result.get("history_record") if isinstance(exec_result, dict) else {}
        for move in list((history or {}).get("moved_players") or []):
            if str((move or {}).get("asset_type") or "") != "player":
                continue
            pid = str((move or {}).get("asset_id") or "")
            from_tid = str((move or {}).get("source_team_id") or "")
            to_tid = str((move or {}).get("acquiring_team_id") or "")
            if pid and from_tid and to_tid and from_tid != to_tid:
                apply_trade_universe_relocation(
                    session,
                    player_id=pid,
                    from_team_id=from_tid,
                    to_team_id=to_tid,
                )
                try:
                    from services.contract_economy import append_player_transaction

                    teams = ctx.get("team_by_id") or {}
                    found = None
                    rights_entry = None
                    for _tid in (to_tid, from_tid):
                        _tm = teams.get(_tid)
                        for _p in (
                            list(getattr(_tm, "roster", None) or [])
                            + list(getattr(_tm, "ahl_roster", None) or [])
                            + list(getattr(_tm, "echl_roster", None) or [])
                            + list(getattr(_tm, "prospect_pool", None) or [])
                        ):
                            if str(getattr(_p, "id", "") or getattr(_p, "player_id", "") or "") == pid:
                                found = _p
                                break
                        if found is None:
                            # Unsigned RFA: lives on the rights list, not a roster.
                            for _e in list(getattr(_tm, "rfa_rights", None) or []):
                                if isinstance(_e, dict) and str(_e.get("player_id") or "") == pid:
                                    rights_entry = _e
                                    found = _e.get("player_ref")
                                    break
                        if found is not None:
                            break
                    if found is not None:
                        def _club(tid: str) -> str:
                            tm = teams.get(tid)
                            return str(getattr(tm, "abbr", None) or getattr(tm, "name", None) or tid)

                        _season = getattr(session, "season_calendar_year", None)
                        if rights_entry is not None:
                            hist = rights_entry.get("rights_history")
                            if isinstance(hist, list) and hist and isinstance(hist[-1], dict) and not hist[-1].get("season"):
                                hist[-1]["season"] = _season
                            summary = (
                                f"RFA rights traded from {_club(from_tid)} to {_club(to_tid)}"
                                + (" (qualified, unsigned)" if rights_entry.get("qualified") else " (unsigned)")
                            )
                        else:
                            try:
                                from app.sim_engine.trades.trade_value import player_rights_status

                                rs = player_rights_status(found, teams.get(from_tid), ctx.get("league"), {
                                    "season_year": _season,
                                    "franchise_phase": str(getattr(session, "phase", "") or ""),
                                })
                            except Exception:
                                rs = ""
                            if rs == "pending_ufa":
                                summary = f"Negotiating rights traded from {_club(from_tid)} to {_club(to_tid)} (pending UFA)"
                            elif rs == "pending_rfa":
                                summary = f"Traded from {_club(from_tid)} to {_club(to_tid)} (pending RFA)"
                            else:
                                summary = f"Traded from {_club(from_tid)} to {_club(to_tid)}"
                        append_player_transaction(
                            found,
                            kind="trade",
                            summary=summary,
                            season=_season,
                        )
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        from services.trade_demand_engine import clear_demands_on_trade

        moved: List[str] = []
        for side_assets in (assets_by_team or {}).values():
            for a in side_assets or []:
                if str((a or {}).get("type") or "") in ("player", "prospect"):
                    moved.append(str((a or {}).get("id") or ""))
        clear_demands_on_trade(session, moved)
        try:
            from services.trade_demand_engine import invalidate_trade_demand_player_index  # noqa: WPS433

            invalidate_trade_demand_player_index(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            from app.sim_engine.systems.chemistry import (  # noqa: WPS433
                handle_trade_chemistry_separation,
                invalidate_team_chemistry_cache,
            )

            teams = ctx.get("team_by_id") or {}
            for move in list((history or {}).get("moved_players") or []):
                if str((move or {}).get("asset_type") or "") != "player":
                    continue
                pid = str((move or {}).get("asset_id") or "")
                from_tid = str((move or {}).get("source_team_id") or "")
                to_tid = str((move or {}).get("acquiring_team_id") or "")
                if not pid or not from_tid or not to_tid or from_tid == to_tid:
                    continue
                former_team = teams.get(from_tid)
                player_obj = None
                for _tm in (teams.get(to_tid), former_team):
                    if _tm is None:
                        continue
                    for _p in list(getattr(_tm, "roster", None) or []):
                        if str(getattr(_p, "id", "") or getattr(_p, "player_id", "") or "") == pid:
                            player_obj = _p
                            break
                    if player_obj is not None:
                        break
                if player_obj is not None and former_team is not None:
                    handle_trade_chemistry_separation(player_obj, former_team)
                if former_team is not None:
                    invalidate_team_chemistry_cache(former_team)
                if teams.get(to_tid) is not None:
                    invalidate_team_chemistry_cache(teams.get(to_tid))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if exec_result and (not isinstance(exec_result, dict) or exec_result.get("ok", True)):
            from app.sim_engine.trades.clause_consent import consume_consents

            consume_consents(session, moved)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        if exec_result and (not isinstance(exec_result, dict) or exec_result.get("ok", True)):
            from app.sim_engine.trades.trade_market_adaptive import record_user_trade_outcome

            vb = evaluation.get("value_breakdown") or {}
            utid = str(ctx["user_team_id"])
            u_br = vb.get(utid) or {}
            partners = [t for t in vb.keys() if str(t) != utid]
            if u_br and partners:
                gap = float(u_br.get("net", 0.0)) - min(float((vb.get(t) or {}).get("net", 0.0)) for t in partners)
                size = max(float(u_br.get("incoming_total") or 0.0), float(u_br.get("outgoing_total") or 0.0))
                record_user_trade_outcome(
                    ctx["league"], partners, gap, day=int(ctx.get("calendar_cursor") or 0), scale=max(1.0, size / 90.0)
                )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        placed = process_pending_trade_waivers(session)
        warn = _user_roster_overflow(session, ctx)
        if isinstance(exec_result, dict):
            if placed:
                exec_result["waiver_placements"] = placed
            if warn:
                exec_result["roster_warning"] = warn
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    if record_notifications_fn is not None:
        record_notifications_fn(session, exec_result, ctx)
    if isinstance(exec_result, dict) and (
        exec_result.get("moved_players") or exec_result.get("moved_assets") or exec_result.get("history_record")
    ):
        session._roster_revision = int(getattr(session, "_roster_revision", 0) or 0) + 1
        try:
            from services.franchise_offseason import scrub_traded_players_from_resign

            scrub_traded_players_from_resign(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    # Live draft: refresh on-clock owner immediately after any pick trade.
    try:
        state = getattr(session, "draft_state", None) or {}
        if state.get("draft_started") and not state.get("draft_completed"):
            from services.draft_pick_ownership import sync_draft_clock_after_trade

            sync = sync_draft_clock_after_trade(session)
            if isinstance(exec_result, dict):
                exec_result["draft_clock"] = sync
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        from services.espionage import on_user_trade

        on_user_trade(session, assets_by_team)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.gm_powers import after_trade

        _gm_report = after_trade(session, raw_assets_by_team, exec_result, evaluation, gm_extras)
        if isinstance(exec_result, dict):
            exec_result["gm_office"] = _gm_report
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # Offseason desks (re-sign, prospect rights, roster check) cache their player lists;
    # a traded player kept showing on the re-sign desk until something forced a rebuild.
    try:
        if str(getattr(session, "phase", "") or "").lower() in ("offseason", "post_cup"):
            from services.franchise_offseason import invalidate_offseason_decision_payloads

            invalidate_offseason_decision_payloads(session, reason="trade")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return exec_result


def build_trade_assets_payload(session: Any) -> Dict[str, Any]:
    ctx = _ensure_trade_infrastructure(session)
    league = ctx["league"]
    if os.environ.get("NHL_FRANCHISE_DEBUG", "0") == "1":
        audit = audit_pick_registry_integrity(
            league,
            start_year=int(ctx.get("tradeable_draft_year") or ctx["draft_year"]),
            years_ahead=4,
            rounds=7,
        )
        if not audit.get("ok"):
            first = (audit.get("errors") or ["unknown registry mismatch"])[0]
            print(f"[trade debug] pick registry drift before trade assets build: {first}")
    sim = ctx["sim"]
    needs_model = TeamNeeds()
    teams_out: Dict[str, Any] = {}
    from services.franchise_entry_draft import live_draft_summary

    live = live_draft_summary(session)
    known_slots = (ctx.get("known_pick_slots") or {}) if live else {}

    def _repair_mislabeled_affiliate_spcs(tm: Any) -> None:
        """Fix affiliates that received NHL money/two-way flags but kept AHL/ECHL type labels."""
        for attr in ("ahl_roster", "echl_roster"):
            for p in list(getattr(tm, attr, None) or []):
                c = getattr(p, "contract", None)
                if c is None:
                    continue
                if isinstance(c, dict):
                    ctype = str(c.get("contract_type") or c.get("type") or "").upper()
                    two_way = bool(c.get("two_way") or c.get("is_two_way"))
                    src = str(c.get("source") or "")
                    yrs = int(c.get("years_remaining") or c.get("years") or 0)
                    if src == "ahl_minimum_fill":
                        # A farm-only deal. The pay test that used to be here ($0.7M or more) made these NHL
                        # contracts whenever the trade screen opened, and clubs went over 50.
                        if ctype == "STANDARD":
                            c.update(type="AHL", contract_type="AHL", is_nhl_spc=False, nhl_spc=False, standard_player_contract=False, two_way=False)
                        continue
                    if c.get("is_nhl_spc") is False:
                        continue
                    if ctype in ("AHL", "ECHL", "AHL_ECHL") and yrs > 0 and (two_way or src == "affiliate_nhl_spc"):
                        c["type"] = "STANDARD"
                        c["contract_type"] = "STANDARD"
                        c["is_nhl_spc"] = True
                        c["nhl_spc"] = True
                        c["standard_player_contract"] = True
                        c["two_way"] = True
                        p.contract = c
                        p.signed_status = "signed"
                else:
                    ctype = str(getattr(c, "contract_type", None) or getattr(c, "type", "") or "").upper()
                    two_way = bool(getattr(c, "two_way", False) or getattr(c, "is_two_way", False))
                    src = str(getattr(c, "source", "") or "")
                    try:
                        yrs = int(getattr(c, "years_remaining", None) or getattr(c, "years", 0) or 0)
                    except (TypeError, ValueError):
                        continue
                    if ctype in ("AHL", "ECHL", "AHL_ECHL") and yrs > 0 and getattr(c, "is_nhl_spc", None) is not False and (two_way or src == "affiliate_nhl_spc"):
                        try:
                            c.type = "STANDARD"
                            c.contract_type = "STANDARD"
                            c.two_way = True
                            c.is_nhl_spc = True
                            c.nhl_spc = True
                            c.standard_player_contract = True
                            p.signed_status = "signed"
                        except Exception:
                            _swallowed_log.debug("suppressed exception", exc_info=True)

    cap_kw = {
        "season_year": int(ctx["season_year"]),
        "calendar_cursor": int(ctx["calendar_cursor"]),
        "regular_season_last_index": int(ctx["regular_season_last_index"]),
    }

    from services.foreground import checkpoint

    for tid, team in (ctx["team_by_id"] or {}).items():
        checkpoint()
        _repair_mislabeled_affiliate_spcs(team)
        cap_full: Dict[str, Any] = {}
        try:
            from services.contract_economy import sync_team_cap_fields

            cap_full = sync_team_cap_fields(team, league, sim, **cap_kw)
            snap = dict(cap_full.get("_raw") or {})
            if not snap:
                snap = calculate_team_cap_snapshot(
                    team,
                    league=league,
                    sim=sim,
                    season_label=f"{ctx['season_year']}-{(ctx['season_year'] + 1) % 100:02d}",
                    calendar_cursor=ctx["calendar_cursor"],
                    regular_season_last_index=ctx["regular_season_last_index"],
                )
        except Exception:
            snap = calculate_team_cap_snapshot(
                team,
                league=league,
                sim=sim,
                season_label=f"{ctx['season_year']}-{(ctx['season_year'] + 1) % 100:02d}",
                calendar_cursor=ctx["calendar_cursor"],
                regular_season_last_index=ctx["regular_season_last_index"],
            )
        needs = getattr(team, "needs", None) or needs_model.evaluate(team)
        picks = serialize_team_picks(
            league,
            tid,
            value_hint_fn=lambda row, _team=team: pick_value_hint(row, league, _team, context=ctx),
            min_year=int(ctx.get("tradeable_draft_year") or ctx.get("draft_year") or ctx["season_year"]),
        )
        # NHL rule: only picks in the next three drafts can be traded.
        _first_draft = int(ctx.get("tradeable_draft_year") or ctx.get("draft_year") or ctx["season_year"])
        picks = [it for it in picks if int(it.get("year") or 0) <= _first_draft + 2]
        if known_slots:
            # Draft day: every pick still on the board has a number, and a used one is not an asset.
            draft_y = int(live["draft_year"]) if live else 0
            picks = [it for it in picks if int(it.get("year") or 0) != draft_y or str(it.get("pick_id")) in known_slots]
            for it in picks:
                n = known_slots.get(str(it.get("pick_id")))
                if n:
                    it["overall_pick"] = n
                    it["display"] = it["label"] = f"{it.get('year')} #{n} overall (round {it.get('round')})"
        for item in picks:
            orig_tid = str(item.get("original_team_id") or tid)
            orig_team = (ctx["team_by_id"] or {}).get(orig_tid) or team
            try:
                # Local import so importlib.reload(trade_value) is picked up without
                # requiring a full server restart / new franchise save.
                from app.sim_engine.trades.trade_value import (  # noqa: WPS433
                    evaluate_pick_asset_value as _eval_pick,
                )

                detail = _eval_pick(item, orig_team, orig_team, league, context=ctx)
                item["trade_value"] = detail.get("trade_value") or detail.get("total")
                item["value_tier"] = detail.get("value_tier")
                item["projected_slot"] = detail.get("projected_slot")
                item["projected_range"] = detail.get("projected_range")
                item["pick_value_context"] = detail.get("pick_value_context")
                item["value_hint"] = item["trade_value"]
                item["value_debug"] = detail.get("value_debug") or {}
            except Exception:
                item["value_debug"] = {}
        direction = str(getattr(team, "gm_window", getattr(team, "window", "unknown")) or "unknown")
        needs_summary = _summarize_team_needs(needs, direction)

        outlook: Dict[str, Any] = {}
        try:
            from services.franchise_sim import compute_team_playoff_outlook

            outlook = compute_team_playoff_outlook(session, team)
        except Exception:
            outlook = {}

        player_values: Dict[str, Any] = {}
        try:
            from services.franchise_sim import _serialize_player_trade_block

            user_tid = str(ctx.get("user_team_id") or "")
            acq_team = ctx["team_by_id"].get(user_tid) if user_tid else team
            fa_open = bool(getattr(session, "free_agency_open", False))
            sy_trade = int(getattr(session, "season_calendar_year", 2025) or 2025)
            outcomes = getattr(session, "resign_phase_outcomes", None) or {}
            for p in getattr(team, "roster", None) or []:
                if getattr(p, "retired", False):
                    continue
                pid = str(getattr(p, "id", "") or "")
                if not pid:
                    continue
                phase_row = outcomes.get(pid) if isinstance(outcomes, dict) else None
                if isinstance(phase_row, dict) and str(phase_row.get("phase_status") or "") == "released":
                    continue
                if fa_open:
                    try:
                        from services.contract_economy import _walks_without_new_deal

                        if _walks_without_new_deal(p, sy_trade):
                            continue
                    except Exception:
                        pass
                player_values[pid] = _serialize_player_trade_block(
                    p,
                    source_team=team,
                    acquiring_team=acq_team or team,
                    league=league,
                    session=session,
                    trade_context=ctx,
                )
            from app.sim_engine.trades.trade_asset import player_holds_nhl_spc

            for attr in ("ahl_roster", "echl_roster"):
                for p in getattr(team, attr, None) or []:
                    if getattr(p, "retired", False):
                        continue
                    pid = str(getattr(p, "id", "") or "")
                    if not pid or pid in player_values:
                        continue
                    # Include every affiliate so the UI can show SPC tradeables
                    # and explain why pure AHL/ECHL deals are blocked.
                    player_values[pid] = _serialize_player_trade_block(
                        p,
                        source_team=team,
                        acquiring_team=acq_team or team,
                        league=league,
                        session=session,
                        trade_context=ctx,
                    )
                    if not player_holds_nhl_spc(p):
                        player_values[pid]["tradeable"] = False
                        if not player_values[pid].get("trade_block_reason"):
                            player_values[pid]["trade_block_reason"] = (
                                "Affiliate-only contract — NHL SPC required to trade"
                            )

            # Unsigned drafted prospects are held as rights, not roster spots,
            # but the rights themselves are tradeable and must be listed.
            for p in getattr(team, "prospect_pool", None) or []:
                if getattr(p, "retired", False):
                    continue
                pid = str(getattr(p, "id", "") or "")
                if not pid or pid in player_values:
                    continue
                row = _serialize_player_trade_block(
                    p,
                    source_team=team,
                    acquiring_team=acq_team or team,
                    league=league,
                    session=session,
                    trade_context=ctx,
                )
                row["roster_level"] = "prospect"
                row["is_draft_rights"] = True
                player_values[pid] = row

            # Owned RFA rights are also off-roster tradeable control.
            try:
                from services.contract_economy import resolve_rfa_player
            except Exception:
                resolve_rfa_player = None  # type: ignore
            for entry in getattr(team, "rfa_rights", None) or []:
                if not isinstance(entry, dict):
                    continue
                pid = str(entry.get("player_id") or "")
                if not pid or pid in player_values:
                    continue
                p = resolve_rfa_player(entry, league) if resolve_rfa_player else entry.get("player_ref")
                if p is None or getattr(p, "retired", False):
                    continue
                row = _serialize_player_trade_block(
                    p,
                    source_team=team,
                    acquiring_team=acq_team or team,
                    league=league,
                    session=session,
                    trade_context=ctx,
                )
                row["roster_level"] = "rfa_rights"
                row["assignment_level"] = "rfa_rights"
                row["is_rfa_rights"] = True
                row["is_draft_rights"] = False
                row["tradeable"] = True
                row["trade_block_reason"] = None
                row["status"] = "RFA_RIGHTS"
                player_values[pid] = row
        except Exception:
            player_values = {}

        teams_out[str(tid)] = {
            "picks": picks,
            "players": player_values,
            "cap": {
                "usable_cap_space": snap.get("usableCapSpace")
                if snap.get("usableCapSpace") is not None
                else cap_full.get("usable_cap_space_m"),
                "total_cap_hit": snap.get("totalCapHit")
                if snap.get("totalCapHit") is not None
                else cap_full.get("total_cap_hit_m"),
                "upper_limit": snap.get("upperLimit")
                if snap.get("upperLimit") is not None
                else cap_full.get("upper_limit_m"),
                "effective_cap_limit": snap.get("effectiveCapLimit")
                if snap.get("effectiveCapLimit") is not None
                else cap_full.get("upper_limit_m"),
                "ltir_pool": snap.get("ltirPool") if snap.get("ltirPool") is not None else cap_full.get("ltir_pool_m"),
                "is_using_ltir": snap.get("isUsingLTIR"),
                "projected_deadline_space": snap.get("projectedDeadlineSpace"),
                "retained_salary": snap.get("retainedSalary")
                if snap.get("retainedSalary") is not None
                else cap_full.get("retained_salary_m"),
                "retained_slots_used": snap.get("retainedSlotsUsed"),
                "retained_slots_max": snap.get("retainedSlotsMax"),
                "retention_max_pct": snap.get("retentionMaxPct"),
                "projected_cap_space": snap.get("usableCapSpace")
                if snap.get("usableCapSpace") is not None
                else cap_full.get("usable_cap_space_m"),
                "buried_cap_hit": snap.get("buriedCapHit") if snap.get("buriedCapHit") is not None else cap_full.get("buried_cap_hit_m"),
                "buyout_cap_hit": snap.get("buyoutCapHit") if snap.get("buyoutCapHit") is not None else cap_full.get("buyout_cap_hit_m"),
                "incoming_cap_supported": True,
            },
            "team_direction": direction,
            "needs": needs,
            "needs_summary": needs_summary,
            "depth": _organizational_depth_summary(team),
            "roster_capacity": _team_roster_capacity_payload(team),
            "contract_slots": _team_contract_slots_payload(team, league),
            **outlook,
        }

    return {
        "teams": teams_out,
        "formula_version": int(TRADE_ASSETS_CACHE_VERSION),
        "season_year": int(ctx.get("season_year") or 0),
        "draft_year": int(ctx.get("draft_year") or 0),
        "tradeable_draft_year": int(ctx.get("tradeable_draft_year") or ctx.get("draft_year") or 0),
        "live_draft": live,
        "draft_completed": bool(ctx.get("draft_completed")),
    }


def build_trade_market_payload(session: Any) -> Dict[str, Any]:
    ctx = _ensure_trade_infrastructure(session)
    league = ctx["league"]
    if league is None:
        return {"recent_trades": [], "market_temperature": "Cool", "teams": {}}

    deadline_phase = float(ctx.get("deadline_phase", 0.0) or 0.0)
    if deadline_phase > 0.55:
        temperature = "Hot"
    elif deadline_phase > 0.25:
        temperature = "Warm"
    else:
        temperature = "Cool"

    hist = get_trade_history(league, limit=12)
    team_labels: Dict[str, Any] = {}
    for tid, team in (ctx["team_by_id"] or {}).items():
        direction = str(getattr(team, "gm_window", getattr(team, "window", "unknown")) or "unknown")
        needs = getattr(team, "needs", None) or TeamNeeds().evaluate(team)
        team_labels[str(tid)] = {
            "direction": direction,
            "needs_short": _summarize_team_needs(needs, direction).get("needs_short") or [],
        }

    runtime = getattr(league, "cpu_market_runtime", None) or {}
    adaptive = runtime.get("adaptive_knobs") if isinstance(runtime, dict) else None
    telemetry = runtime.get("telemetry") if isinstance(runtime, dict) else None

    return {
        "market_temperature": temperature,
        "deadline_phase": round(deadline_phase, 3),
        "recent_trades": hist,
        "team_labels": team_labels,
        "adaptive_market": adaptive if isinstance(adaptive, dict) else None,
        "market_telemetry": telemetry if isinstance(telemetry, dict) else None,
    }


def get_franchise_trade_history(
    session: Any,
    *,
    team_id: Optional[str] = None,
    limit: int = 50,
) -> Dict[str, Any]:
    ctx = _trade_context(session)
    league = ctx["league"]
    if league is None:
        return {"history": []}
    hist = get_trade_history(league, team_id=team_id, limit=limit)
    # Trades made before ratings were stored on the record show today's numbers.
    from app.sim_engine.trades.trade_executor import _rating_stamp

    book = getattr(league, "players_by_id", None) or {}
    for t in hist:
        for m in (t.get("moved_players") if isinstance(t, dict) else None) or []:
            if m.get("ovr") is None and book.get(str(m.get("asset_id"))) is not None:
                m.update(_rating_stamp(book[str(m["asset_id"])]))
    return {"history": hist}


# =====================================================================================
# DEADLINE DAY (Dec 2026)
#
# The sim stops on trade deadline day and invites the GM into a live war room: a clock
# runs from 9:00 AM to the 3:00 PM buzzer in half-hour ticks. Every tick CPU clubs make
# real trades (the same proposer the season uses), GMs phone in real offers (built by
# the Trade Finder, so an accepted call really goes through), insiders post rumours,
# and some GMs fake interest in your players to use you as leverage elsewhere. Coffee
# is the action budget: shopping a player, calling about a target, leaking to an
# insider or calling a GM's bluff each costs a cup.
# State lives on ``session.deadline_day`` (plain values only: sessions are pickled).
# =====================================================================================
import random as _dd_random
import zlib as _dd_zlib

DD_OPEN = 9 * 60
DD_CLOSE = 15 * 60
DD_STEP = 30
DD_FRENZY = 14 * 60
DD_COFFEE = 6
DD_MAX_OPEN_CALLS = 6
DD_INSIDERS = (
    {"key": "gp", "name": "Gord Puckworth", "role": "Senior insider", "tag": "GP", "hue": 352},
    {"key": "dl", "name": "Dani 'Scoop' Lavoie", "role": "Panel host", "tag": "DL", "hue": 205},
    {"key": "rr", "name": "Big Ron Rinkman", "role": "Rumour radio", "tag": "RR", "hue": 32},
    {"key": "ps", "name": "Priya Shotwell", "role": "Cap guru", "tag": "PS", "hue": 140},
)
_DD_BLUFF_LINES = (
    "Whoa, whoa. I was just taking the temperature. Love the enthusiasm though!",
    "Funny story: my owner says I'm not allowed to do that. Gotta run, other line's ringing.",
    "Ha! You actually said yes? Thanks pal, that's all I needed to hear.",
    "Let me circle back on that... in about four to six business years.",
)
_DD_BUSTED_LINES = (
    "...Okay, you got me. I was using your number to squeeze somebody else.",
    "Fine. FINE. There was no deal. Don't tell the panel.",
    "How'd you know? Was it the sweating? It's always the sweating.",
)
_DD_INSULTED_LINES = (
    "Bluffing? Me? The offer's real, and it's on the table for thirty more minutes.",
    "I don't bluff, I negotiate aggressively. Clock's ticking.",
)
_DD_CALL_OPENERS = (
    "Got a minute? Probably not, it's deadline day.",
    "I'll keep this short, my phone's melting.",
    "Before you hang up, hear me out.",
    "My scouts won't stop talking about your guy.",
    "We're making a push and you've got what we need.",
)
_DD_CRICKETS = (
    "Crickets. Nobody's biting on {name} right now.",
    "You shopped {name} around the league. Three GMs sent the thumbs-up emoji and nothing else.",
    "{name} is on the block. The block is very quiet.",
)
_DD_NOT_FOR_SALE = (
    "{team} on {name}: \"Not for sale. Not today, not ever. Okay, maybe in the summer.\"",
    "{team} hung up before you finished saying {name}.",
    "{team}: \"We like {name} where he is. Try us again at the draft.\"",
)
_DD_FAKE_NEWS = (
    "{a} GM tells reporters he's \"close on something big\" with {b}. {b}'s GM: \"Never spoke to the man.\"",
    "{a} has booked a conference room for 2:59 PM. Nobody knows why.",
    "Hearing {a} sent a fax to {b}. The fax was a picture of a thumbs-up.",
    "{a} GM spotted pacing the parking lot on two phones at once.",
    "{a} and {b} have \"exchanged names\". The names were their own. It's that kind of day.",
)


def _dd_season(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 0) or 0)


def _dd_cursor(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or 0)


def deadline_day_index(session: Any) -> Optional[int]:
    try:
        from services.franchise_sim import _calendar_trade_deadline_index

        return _calendar_trade_deadline_index(session)
    except Exception:
        return None


def _dd_raw(session: Any) -> Optional[Dict[str, Any]]:
    st = getattr(session, "deadline_day", None)
    if isinstance(st, dict) and int(st.get("season") or -1) == _dd_season(session):
        return st
    return None


def deadline_day_pending(session: Any) -> bool:
    """Today is deadline day and the GM hasn't run (or handed off) the war room yet."""
    phase = str(getattr(session, "phase", "") or "").lower()
    if phase not in ("regular", "regular_season", "in_season"):
        return False
    idx = deadline_day_index(session)
    if idx is None or _dd_cursor(session) != int(idx):
        return False
    st = _dd_raw(session)
    return not (st and st.get("status") in ("final", "skipped"))


def _dd_rng(session: Any, st: Dict[str, Any], salt: str) -> _dd_random.Random:
    n = int(st.get("_rolls") or 0) + 1
    st["_rolls"] = n
    seed = _dd_zlib.crc32(f"dd|{getattr(session, 'session_id', '')}|{_dd_season(session)}|{st.get('clock')}|{salt}|{n}".encode("utf-8"))
    return _dd_random.Random(seed)


def _dd_clock_label(m: int) -> str:
    h, mm = divmod(int(m), 60)
    suffix = "AM" if h < 12 else "PM"
    h12 = h % 12 or 12
    return f"{h12}:{mm:02d} {suffix}"


def _dd_pname(p: Any) -> str:
    ident = getattr(p, "identity", None)
    return str(getattr(p, "name", None) or getattr(ident, "name", None) or "a player")


def _dd_ovr(p: Any) -> float:
    try:
        from services.lineup_integrity import player_ovr

        return float(player_ovr(p) or 0.0)
    except Exception:
        return 0.0


def _dd_pos(p: Any) -> str:
    raw = getattr(p, "position", None)
    if raw is None:
        raw = getattr(getattr(p, "identity", None), "position", "")
    return str(getattr(raw, "value", raw) or "")


def _dd_years(p: Any) -> Optional[int]:
    c = getattr(p, "contract", None)
    if c is None:
        return None
    y = c.get("years_remaining") if isinstance(c, dict) else getattr(c, "years_remaining", None)
    try:
        return int(y) if y is not None else None
    except (TypeError, ValueError):
        return None


def _dd_cap(p: Any) -> float:
    c = getattr(p, "contract", None)
    for k in ("cap_hit", "aav", "cap_hit_m", "salary"):
        v = c.get(k) if isinstance(c, dict) else getattr(c, k, None) if c is not None else None
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        return f / 1e6 if f > 1000 else f
    return 0.0


def _dd_team(ctx: Dict[str, Any], tid: str) -> Dict[str, Any]:
    t = (ctx.get("team_by_id") or {}).get(str(tid))
    if t is None:
        return {"id": str(tid), "abbr": str(tid)[:3].upper(), "name": str(tid), "gm": "Their GM"}
    abbr = str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or str(tid)[:3]).upper()
    name = str(getattr(t, "full_name", None) or f"{getattr(t, 'city', '')} {getattr(t, 'name', '')}".strip() or abbr)
    gm = str(getattr(t, "gm_name", None) or f"{abbr} GM")
    return {"id": str(tid), "abbr": abbr, "name": name, "gm": gm}


def _dd_feed(st: Dict[str, Any], kind: str, text: str, *, insider: Optional[str] = None, big: bool = False, teams: Optional[List[str]] = None) -> None:
    feed = list(st.get("feed") or [])
    feed.append({
        "n": len(feed) + 1,
        "clock": int(st.get("clock") or DD_OPEN),
        "time": _dd_clock_label(int(st.get("clock") or DD_OPEN)),
        "kind": kind,
        "text": text,
        "insider": insider,
        "big": bool(big),
        "teams": list(teams or []),
    })
    st["feed"] = feed[-80:]


def _dd_register_offer(session: Any, offer: Dict[str, Any], call_id: str) -> None:
    """Put the call on the real inbound sheet so the trade engine honours acceptance."""
    rows = list(getattr(session, "cpu_inbound_trade_offers", None) or [])
    o = dict(offer)
    o.update({
        "offer_id": call_id,
        "season_year": _dd_season(session),
        "inbound": True,
        "created_day": _dd_cursor(session),
        "expires_day": _dd_cursor(session),
        "status": "open",
        "deadline_day": True,
    })
    rows.append(o)
    session.cpu_inbound_trade_offers = rows


def _dd_add_call(session: Any, st: Dict[str, Any], ctx: Dict[str, Any], offer: Dict[str, Any], kind: str, rng: _dd_random.Random, *, bluff: bool = False, quote: Optional[str] = None) -> Optional[Dict[str, Any]]:
    offer = dict(offer)
    subject = offer.pop("_subject", None)
    if isinstance(subject, (tuple, list)) and len(subject) >= 3 and not offer.get("headline"):
        offer["headline"] = str(subject[2])
    partner = str(offer.get("partner_team_id") or "")
    if not partner or not list(offer.get("user_gets") or []) and kind != "shop":
        return None
    sig = (partner, tuple(sorted(str(a.get("id")) for a in offer.get("user_gives") or [])),
           tuple(sorted(str(a.get("id")) for a in offer.get("user_gets") or [])))
    for c in st.get("calls") or []:
        if c.get("status") == "open" and tuple(c.get("_sig") or ()) == (sig[0], list(sig[1]), list(sig[2])):
            return None
    n = len(st.get("calls") or []) + 1
    call_id = f"dd_{_dd_season(session)}_{n}_{partner}"
    clock = int(st.get("clock") or DD_OPEN)
    life = rng.choice((60, 90, 90, 120)) if kind != "leverage" else rng.choice((30, 60))
    team = _dd_team(ctx, partner)
    meter = None
    if kind == "leverage":
        # The bluff-o-meter is a noisy read, not the truth.
        truth = 70 if bluff else 30
        meter = max(5, min(95, truth + rng.randint(-25, 25)))
    call = {
        "id": call_id,
        "kind": kind,
        "team": team,
        "quote": quote or rng.choice(_DD_CALL_OPENERS),
        "headline": str(offer.get("headline") or f"{team['abbr']} on line {n}"),
        "label": {"leverage": "Too good to be true?", "shop": "You shopped him", "target": "You called them", "desperate": "Desperate call"}.get(
            kind, str(offer.get("call_label") or "Trade call")),
        "opened": clock,
        "opened_label": _dd_clock_label(clock),
        "expires": min(DD_CLOSE, clock + life),
        "expires_label": _dd_clock_label(min(DD_CLOSE, clock + life)),
        "status": "open",
        "bluff_meter": meter,
        "_bluff": bool(bluff),
        "_sig": [sig[0], list(sig[1]), list(sig[2])],
        "offer": {
            "partner_team_id": partner,
            "partner_name": offer.get("partner_name") or team["name"],
            "user_gives": list(offer.get("user_gives") or []),
            "user_gets": list(offer.get("user_gets") or []),
            "user_gives_value": offer.get("user_gives_value"),
            "user_gets_value": offer.get("user_gets_value"),
            "desperate": bool(offer.get("desperate")),
            "lowball": bool(offer.get("lowball")),
            "send_downs": list(offer.get("send_downs") or []),
        },
    }
    calls = list(st.get("calls") or [])
    calls.append(call)
    st["calls"] = calls
    _dd_register_offer(session, offer, call_id)
    return call


def _dd_open_calls(st: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [c for c in st.get("calls") or [] if c.get("status") == "open"]


def _dd_inbound_call(session: Any, st: Dict[str, Any], ctx: Dict[str, Any], rng: _dd_random.Random) -> Optional[Dict[str, Any]]:
    """A GM phones in, using the season's inbound-call builders (real, accepted offers)."""
    from services import cpu_inbound_offers as cio

    league = ctx["league"]
    teams = {str(getattr(t, "team_id", "")): t for t in list(getattr(league, "teams", None) or [])}
    user_tid = str(ctx["user_team_id"])
    user_team = teams.get(user_tid)
    if user_team is None:
        return None
    active = cio.active_inbound_offers(session)
    builders = [cio._call_wants_player, cio._call_wants_youth, cio._call_shopping]
    rng.shuffle(builders)
    desperate = rng.random() < 0.12
    if desperate:
        try:
            offer = cio._call_from_need(session, league, teams, user_tid, user_team, active, rng, 1.0)
        except Exception:
            offer = None
        if offer:
            return _dd_add_call(session, st, ctx, offer, "desperate", rng)
    for fn in builders:
        try:
            offer = fn(session, league, teams, user_tid, user_team, active, rng, 1.0, desperate=False, lowball=rng.random() < 0.35)
        except Exception:
            _swallowed_log.debug("deadline call build failed", exc_info=True)
            offer = None
        if offer:
            return _dd_add_call(session, st, ctx, offer, "call", rng)
    return None


def _dd_user_team(ctx: Dict[str, Any]) -> Any:
    return (ctx.get("team_by_id") or {}).get(str(ctx.get("user_team_id")))


def _dd_leverage_call(session: Any, st: Dict[str, Any], ctx: Dict[str, Any], rng: _dd_random.Random) -> Optional[Dict[str, Any]]:
    """A GM calls with a rich offer for one of your best players. Maybe real, maybe bait."""
    from services.trade_finder import find_trade_offers

    team = _dd_user_team(ctx)
    if team is None:
        return None
    roster = sorted(list(getattr(team, "roster", None) or []), key=_dd_ovr, reverse=True)[:9]
    if not roster:
        return None
    target = rng.choice(roster)
    others = [tid for tid in (ctx.get("team_by_id") or {}) if tid != str(ctx["user_team_id"])]
    rng.shuffle(others)
    for tid in others[:3]:
        try:
            res = find_trade_offers(session, asset_type="player", asset_id=str(getattr(target, "id", "")), mode="sell",
                                    target_team_id=tid, limit=1, eager=True, lead=rng.randrange(10))
        except Exception:
            continue
        found = list((res or {}).get("offers") or [])
        if not found or not list(found[0].get("user_gets") or []):
            continue
        bluff = rng.random() < 0.6
        t = _dd_team(ctx, tid)
        quote = rng.choice((
            f"I'll be honest, I'd move mountains for {_dd_pname(target)}. Mountains!",
            f"Name your price on {_dd_pname(target)}. Actually, here's mine. It's huge.",
            f"My owner told me to come home with {_dd_pname(target)} or don't come home.",
        ))
        call = _dd_add_call(session, st, ctx, found[0], "leverage", rng, bluff=bluff, quote=quote)
        if call:
            call["headline"] = f"{t['abbr']} is offering the moon for {_dd_pname(target)}"
            st["heat"] = dict(st.get("heat") or {})
            pid = str(getattr(target, "id", ""))
            st["heat"][pid] = min(100, int(st["heat"].get(pid, 20)) + 20)
        return call
    return None


def _dd_shop_calls(session: Any, st: Dict[str, Any], ctx: Dict[str, Any], pid: str, rng: _dd_random.Random, limit: int = 2) -> List[Dict[str, Any]]:
    from services.trade_finder import find_trade_offers

    try:
        res = find_trade_offers(session, asset_type="player", asset_id=str(pid), mode="sell", limit=limit, eager=True, lead=rng.randrange(10))
    except Exception:
        return []
    out = []
    for o in list((res or {}).get("offers") or [])[:limit]:
        c = _dd_add_call(session, st, ctx, o, "shop", rng)
        if c:
            out.append(c)
    return out


def _dd_cpu_trades(session: Any, st: Dict[str, Any], ctx: Dict[str, Any], n: int) -> int:
    if n <= 0:
        return 0
    league = ctx["league"]
    try:
        from app.sim_engine.trades.cpu_trade_proposer import propose_and_execute_cpu_trades

        setattr(league, "_franchise_user_team_id", str(getattr(session, "user_team_id", "") or ""))
        rows = propose_and_execute_cpu_trades(
            league,
            max_executions=int(n),
            calendar_cursor=_dd_cursor(session),
            regular_season_last_index=int(getattr(session, "nhl_regular_season_last_index", 0) or 192),
            offseason=False,
        )
    except Exception:
        _swallowed_log.debug("deadline cpu trades failed", exc_info=True)
        return 0
    session._trade_eval_cache = None
    done = 0
    cal_idx = _dd_cursor(session)
    cal = getattr(session, "nhl_calendar", None) or []
    iso = str(cal[cal_idx].get("iso") or "") if 0 <= cal_idx < len(cal) and isinstance(cal[cal_idx], dict) else ""
    for t in rows or []:
        if not isinstance(t, dict):
            continue
        done += 1
        a, b = _dd_team(ctx, str(t.get("from_team_id") or "")), _dd_team(ctx, str(t.get("to_team_id") or ""))
        ins = DD_INSIDERS[(len(st.get("feed") or []) + done) % len(DD_INSIDERS)]
        head = str(t.get("headline") or f"{a['abbr']} and {b['abbr']} make a deal")
        _dd_feed(st, "trade", head, insider=ins["key"], big=True, teams=[a["id"], b["id"]])
        try:
            from services.franchise_sim import _merge_trade_storyline_enrichment, _record_storyline

            ev = {
                "type": "trade", "priority": "HIGH", "date": cal_idx, "calendar_iso": iso,
                "headline": head, "summary": str(t.get("reason_text") or "A deadline-day deal."),
                "team": str(t.get("to_team_id") or ""), "to_team_id": str(t.get("to_team_id") or ""),
                "from_team_id": str(t.get("from_team_id") or ""), "trade_id": str(t.get("trade_id") or ""),
                "trade_category": str(t.get("trade_category") or ""), "importance": str(t.get("importance") or "standard"),
                "reason_codes": list(t.get("reason_codes") or []), "reason_text": str(t.get("reason_text") or ""),
                "execution": dict(t.get("execution") or {}), "outgoing": list(t.get("outgoing") or []),
                "incoming": list(t.get("incoming") or []), "deadline_day": True,
            }
            _record_storyline(session, _merge_trade_storyline_enrichment(session, ev, calendar_idx=cal_idx, iso=iso))
        except Exception:
            _swallowed_log.debug("deadline storyline failed", exc_info=True)
    if done:
        try:
            process_pending_trade_waivers(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    st["league_trades"] = int(st.get("league_trades") or 0) + done
    return done


def _dd_flavor(session: Any, st: Dict[str, Any], ctx: Dict[str, Any], rng: _dd_random.Random) -> None:
    tids = [tid for tid in (ctx.get("team_by_id") or {}) if tid != str(ctx["user_team_id"])]
    if len(tids) < 2:
        return
    a, b = (_dd_team(ctx, x) for x in rng.sample(tids, 2))
    roll = rng.random()
    team = _dd_user_team(ctx)
    if roll < 0.45 and team is not None:
        # A rival GM leaks fake interest in one of your players to move his own price.
        roster = sorted(list(getattr(team, "roster", None) or []), key=_dd_ovr, reverse=True)[:14]
        if roster:
            p = rng.choice(roster)
            pid = str(getattr(p, "id", ""))
            heat = dict(st.get("heat") or {})
            heat[pid] = min(100, int(heat.get(pid, 15)) + rng.randint(8, 22))
            st["heat"] = heat
            ins = rng.choice(DD_INSIDERS)
            line = rng.choice((
                f"Hearing {a['abbr']} has \"real interest\" in {_dd_pname(p)}. Or they want {b['abbr']} to think so.",
                f"{a['abbr']} is kicking tires on {_dd_pname(p)}. Tire-kicking intensity: moderate.",
                f"Sources say {_dd_pname(p)}'s name came up between {a['abbr']} and {b['abbr']}. He was not consulted.",
            ))
            _dd_feed(st, "rumour", line, insider=ins["key"], teams=[a["id"]])
            return
    ins = rng.choice(DD_INSIDERS)
    _dd_feed(st, "fake", rng.choice(_DD_FAKE_NEWS).format(a=a["abbr"], b=b["abbr"]), insider=ins["key"], teams=[a["id"], b["id"]])


def _dd_expire(session: Any, st: Dict[str, Any], *, all_open: bool = False) -> None:
    clock = int(st.get("clock") or DD_OPEN)
    for c in st.get("calls") or []:
        if c.get("status") != "open":
            continue
        if all_open or int(c.get("expires") or 0) <= clock:
            c["status"] = "expired"
            try:
                from services.cpu_inbound_offers import decline_inbound_offer

                decline_inbound_offer(session, str(c.get("id")))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)


def deadline_day_start(session: Any) -> Dict[str, Any]:
    st = _dd_raw(session)
    if st and st.get("status") in ("live", "final", "skipped"):
        return deadline_day_payload(session)
    ctx = _ensure_trade_infrastructure(session)
    st = {
        "season": _dd_season(session), "status": "live", "clock": DD_OPEN, "coffee": DD_COFFEE, "poker": 0,
        "calls": [], "feed": [], "heat": {}, "league_trades": 0, "your_trades": [], "_rolls": 0, "leaks": [],
    }
    session.deadline_day = st
    team = _dd_user_team(ctx)
    abbr = _dd_team(ctx, str(ctx["user_team_id"]))["abbr"]
    _dd_feed(st, "insider", "Good morning and welcome to DEADLINE DAY! Six hours, thirty-two GMs, zero sleep.", insider="dl", big=True)
    _dd_feed(st, "insider", f"All eyes on {abbr} this morning. Buyer? Seller? Coffee drinker? All three?", insider="gp")
    rng = _dd_rng(session, st, "open")
    for _ in range(2):
        _dd_inbound_call(session, st, ctx, rng)
    if team is not None and rng.random() < 0.7:
        _dd_leverage_call(session, st, ctx, rng)
    return deadline_day_payload(session)


def deadline_day_tick(session: Any, ticks: int = 1) -> Dict[str, Any]:
    st = _dd_raw(session)
    if not st or st.get("status") != "live":
        return deadline_day_payload(session)
    ctx = _ensure_trade_infrastructure(session)
    for _ in range(max(1, int(ticks))):
        if st.get("status") != "live":
            break
        st["clock"] = min(DD_CLOSE, int(st.get("clock") or DD_OPEN) + DD_STEP)
        clock = int(st["clock"])
        rng = _dd_rng(session, st, "tick")
        _dd_expire(session, st)
        frenzy = clock >= DD_FRENZY
        n_cpu = rng.choices((0, 1, 2), weights=(3, 5, 2))[0] + (1 if frenzy else 0)
        _dd_cpu_trades(session, st, ctx, n_cpu)
        if clock == DD_FRENZY:
            _dd_feed(st, "insider", "ONE HOUR TO GO. Fax machines are warming up. Somebody get the panel more donuts.", insider="dl", big=True)
        # Leaks queued last tick bring real calls about that player now.
        for pid in list(st.get("leaks") or []):
            _dd_shop_calls(session, st, ctx, pid, rng, limit=1)
        st["leaks"] = []
        room = DD_MAX_OPEN_CALLS - len(_dd_open_calls(st))
        new_calls = min(room, rng.choice((1, 1, 2)) + (1 if frenzy else 0))
        for i in range(max(0, new_calls)):
            if i == 0 and rng.random() < 0.22:
                _dd_leverage_call(session, st, ctx, rng)
            else:
                _dd_inbound_call(session, st, ctx, rng)
        _dd_flavor(session, st, ctx, rng)
        if clock >= DD_CLOSE:
            _dd_finalize(session, st, ctx)
    return deadline_day_payload(session)


def _dd_finalize(session: Any, st: Dict[str, Any], ctx: Dict[str, Any]) -> None:
    _dd_expire(session, st, all_open=True)
    st["status"] = "final"
    mine = list(st.get("your_trades") or [])
    gain = sum(float(t.get("net") or 0.0) for t in mine)
    poker = int(st.get("poker") or 0)
    score = 2.0 + min(3, len(mine)) * 0.6 + max(-2.0, min(2.0, gain / 6.0)) + min(1.0, poker * 0.5)
    grade = "A+" if score >= 5 else "A" if score >= 4.2 else "B" if score >= 3.3 else "C" if score >= 2.4 else "D"
    if not mine:
        verdict = "Stood pat. The panel calls it \"disciplined\". The fans call it \"boring\"."
    elif gain > 4:
        verdict = "Fleeced somebody. The other GM is still on hold with his owner."
    elif gain < -4:
        verdict = "Paid the deadline tax. Bold. Very bold. Possibly too bold."
    else:
        verdict = "Smart, measured moves. Nobody's writing a song about it, but it works."
    st["summary"] = {
        "grade": grade, "verdict": verdict, "your_trades": len(mine), "league_trades": int(st.get("league_trades") or 0),
        "bluffs_busted": poker, "coffee_left": int(st.get("coffee") or 0),
        "headline": "THAT'S THE BUZZER!",
    }
    _dd_feed(st, "insider", f"3:00 PM. Phones down, pens down. {int(st.get('league_trades') or 0)} trades around the league today.", insider="gp", big=True)


def deadline_day_skip(session: Any) -> Dict[str, Any]:
    """Let the staff handle it: CPU clubs still trade, no calls get answered."""
    st = _dd_raw(session)
    ctx = _ensure_trade_infrastructure(session)
    if not st:
        st = {"season": _dd_season(session), "status": "live", "clock": DD_OPEN, "coffee": DD_COFFEE, "poker": 0,
              "calls": [], "feed": [], "heat": {}, "league_trades": 0, "your_trades": [], "_rolls": 0, "leaks": []}
        session.deadline_day = st
    if st.get("status") == "live":
        rng = _dd_rng(session, st, "skip")
        _dd_cpu_trades(session, st, ctx, rng.choice((2, 3, 4)))
        st["clock"] = DD_CLOSE
        _dd_expire(session, st, all_open=True)
        st["status"] = "skipped"
    return deadline_day_payload(session)


def _dd_find_call(st: Dict[str, Any], call_id: str) -> Optional[Dict[str, Any]]:
    for c in st.get("calls") or []:
        if str(c.get("id")) == str(call_id):
            return c
    return None


def _dd_spend(st: Dict[str, Any]) -> bool:
    if int(st.get("coffee") or 0) <= 0:
        return False
    st["coffee"] = int(st.get("coffee") or 0) - 1
    return True


def deadline_day_action(session: Any, action: str, *, call_id: str = "", player_id: str = "", team_id: str = "") -> Dict[str, Any]:
    """Returns {payload, message, traded}. Raises ValueError on a bad request."""
    st = _dd_raw(session)
    if not st or st.get("status") != "live":
        raise ValueError("Deadline Day isn't live.")
    ctx = _ensure_trade_infrastructure(session)
    rng = _dd_rng(session, st, f"act:{action}:{call_id}:{player_id}")
    action = str(action or "").lower()
    msg = ""
    traded = False
    user_tid = str(ctx["user_team_id"])
    if action in ("accept", "decline", "call_bluff"):
        call = _dd_find_call(st, call_id)
        if not call or call.get("status") != "open":
            raise ValueError("That call isn't on the line anymore.")
        gm = call["team"]["gm"]
        if action == "decline":
            call["status"] = "declined"
            try:
                from services.cpu_inbound_offers import decline_inbound_offer

                decline_inbound_offer(session, str(call["id"]))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            msg = f"You hung up on {gm}."
        elif action == "call_bluff":
            if not _dd_spend(st):
                raise ValueError("Out of coffee. You can't call a bluff on an empty tank.")
            if call.get("_bluff"):
                call["status"] = "busted"
                call["reply"] = rng.choice(_DD_BUSTED_LINES)
                st["poker"] = int(st.get("poker") or 0) + 1
                _dd_feed(st, "leverage", f"{call['team']['abbr']} was fishing: they used {_dd_team(ctx, user_tid)['abbr']}'s number as leverage. Busted.", insider="rr", teams=[call["team"]["id"]])
                msg = f"Busted! {gm} was bluffing."
                try:
                    from services.cpu_inbound_offers import decline_inbound_offer

                    decline_inbound_offer(session, str(call["id"]))
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            else:
                call["reply"] = rng.choice(_DD_INSULTED_LINES)
                call["expires"] = min(int(call.get("expires") or DD_CLOSE), int(st.get("clock") or DD_OPEN) + DD_STEP)
                call["expires_label"] = _dd_clock_label(call["expires"])
                call["bluff_meter"] = 5
                call["verified"] = True
                msg = f"{gm} wasn't bluffing. The offer's real, but he's insulted: 30 minutes left."
        else:  # accept
            if call.get("_bluff"):
                call["status"] = "vanished"
                call["reply"] = rng.choice(_DD_BLUFF_LINES)
                _dd_feed(st, "leverage", f"{call['team']['abbr']} got a YES from {_dd_team(ctx, user_tid)['abbr']} and immediately took it to another club. Classic leverage play.", insider="gp", teams=[call["team"]["id"]])
                msg = f"{gm} backed out. He only wanted your yes to squeeze someone else."
            else:
                offer = call["offer"]
                partner = str(offer["partner_team_id"])
                assets = {partner: list(offer.get("user_gives") or []), user_tid: list(offer.get("user_gets") or [])}
                try:
                    result = execute_franchise_trade(session, assets_by_team=assets)
                except ValueError as e:
                    call["status"] = "failed"
                    call["reply"] = f"League office says no: {e}"
                    return {"payload": deadline_day_payload(session), "message": f"Deal fell apart: {e}", "traded": False}
                try:
                    from services.cpu_inbound_offers import mark_matching_inbound_accepted

                    mark_matching_inbound_accepted(session, assets)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                call["status"] = "accepted"
                traded = True
                gets = ", ".join(str(a.get("name") or (f"{a.get('year')} R{a.get('round')} pick" if a.get("type") == "pick" else "asset")) for a in offer.get("user_gets") or [])
                gives = ", ".join(str(a.get("name") or (f"{a.get('year')} R{a.get('round')} pick" if a.get("type") == "pick" else "asset")) for a in offer.get("user_gives") or [])
                net = float(offer.get("user_gets_value") or 0) - float(offer.get("user_gives_value") or 0)
                mine = list(st.get("your_trades") or [])
                mine.append({"time": _dd_clock_label(int(st.get("clock") or DD_OPEN)), "team": call["team"], "gets": gets, "gives": gives, "net": round(net, 2),
                             "trade_id": str((result or {}).get("trade_id") or "")})
                st["your_trades"] = mine
                me = _dd_team(ctx, user_tid)
                fax = int(st.get("clock") or 0) >= DD_CLOSE - DD_STEP
                _dd_feed(st, "you", f"TRADE! {me['abbr']} gets {gets or 'futures'} from {call['team']['abbr']} for {gives or 'cap space'}."
                         + (" The fax went through at 2:59:58. The panel is losing its mind." if fax else ""), insider="gp", big=True, teams=[me["id"], partner])
                msg = f"Done deal with {call['team']['abbr']}!"
    elif action == "shop":
        if not player_id:
            raise ValueError("Pick a player to shop.")
        if not _dd_spend(st):
            raise ValueError("Out of coffee.")
        p = _dd_find_player(ctx, user_tid, player_id)
        calls = _dd_shop_calls(session, st, ctx, player_id, rng, limit=2)
        heat = dict(st.get("heat") or {})
        heat[str(player_id)] = min(100, int(heat.get(str(player_id), 20)) + 15)
        st["heat"] = heat
        name = _dd_pname(p) if p is not None else "him"
        if calls:
            msg = f"{len(calls)} club{'s' if len(calls) != 1 else ''} called back about {name}."
        else:
            msg = rng.choice(_DD_CRICKETS).format(name=name)
            _dd_feed(st, "you", msg, insider="rr")
    elif action == "leak":
        if not player_id:
            raise ValueError("Pick a player to leak.")
        if not _dd_spend(st):
            raise ValueError("Out of coffee.")
        p = _dd_find_player(ctx, user_tid, player_id)
        name = _dd_pname(p) if p is not None else "your player"
        heat = dict(st.get("heat") or {})
        heat[str(player_id)] = min(100, int(heat.get(str(player_id), 20)) + 35)
        st["heat"] = heat
        st["leaks"] = list(st.get("leaks") or []) + [str(player_id)]
        ins = rng.choice(DD_INSIDERS)
        _dd_feed(st, "rumour", f"EXCLUSIVE: {_dd_team(ctx, user_tid)['abbr']} is \"listening\" on {name}. Multiple teams \"very interested\". (Source: a guy.)", insider=ins["key"], big=True)
        msg = f"You leaked it to {ins['name']}. Expect the phone to ring about {name}."
    elif action == "call_target":
        if not player_id or not team_id:
            raise ValueError("Pick a target.")
        if not _dd_spend(st):
            raise ValueError("Out of coffee.")
        from services.trade_finder import find_trade_offers

        p = _dd_find_player(ctx, team_id, player_id)
        name = _dd_pname(p) if p is not None else "him"
        tm = _dd_team(ctx, team_id)
        try:
            res = find_trade_offers(session, asset_type="player", asset_id=str(player_id), mode="buy", target_team_id=str(team_id), limit=1, lead=rng.randrange(10))
        except Exception:
            res = {}
        found = list((res or {}).get("offers") or [])
        call = _dd_add_call(session, st, ctx, found[0], "target", rng, quote=f"You want {name}? Okay. Here's what it costs.") if found else None
        if call:
            msg = f"{tm['abbr']} picked up. Their price for {name} is on line {len(st['calls'])}."
        else:
            msg = rng.choice(_DD_NOT_FOR_SALE).format(team=tm["abbr"], name=name)
            _dd_feed(st, "you", msg, insider="ps", teams=[tm["id"]])
    else:
        raise ValueError(f"Unknown action: {action}")
    return {"payload": deadline_day_payload(session), "message": msg, "traded": traded}


def _dd_find_player(ctx: Dict[str, Any], tid: str, pid: str) -> Any:
    t = (ctx.get("team_by_id") or {}).get(str(tid))
    for attr in ("roster", "ahl_roster"):
        for p in list(getattr(t, attr, None) or []):
            if str(getattr(p, "id", "")) == str(pid):
                return p
    return None


def _dd_needs(ctx: Dict[str, Any], team: Any) -> List[str]:
    from app.sim_engine.trades.trade_value import _pos_group  # noqa: WPS433

    slots = {"C": 3, "W": 6, "D": 4, "G": 1}
    labels = {"C": "Top-9 centre", "W": "Scoring winger", "D": "Top-4 D", "G": "Starting goalie"}

    def top_avg(t: Any, grp: str) -> float:
        vals = sorted((_dd_ovr(p) for p in list(getattr(t, "roster", None) or []) if _pos_group(_dd_pos(p)) == grp), reverse=True)[: slots[grp]]
        return sum(vals) / len(vals) if vals else 0.0

    teams = list((ctx.get("team_by_id") or {}).values())
    out = []
    for grp in ("C", "W", "D", "G"):
        league_avg = sum(top_avg(t, grp) for t in teams) / max(1, len(teams))
        if top_avg(team, grp) < league_avg - 1.0:
            out.append(labels[grp])
    return out or ["Depth piece"]


def deadline_day_payload(session: Any) -> Dict[str, Any]:
    st = _dd_raw(session)
    idx = deadline_day_index(session)
    base = {"pending": deadline_day_pending(session), "deadline_index": idx, "today_index": _dd_cursor(session)}
    if not st:
        return {**base, "status": "invite" if base["pending"] else "none"}
    ctx = _ensure_trade_infrastructure(session)
    user_tid = str(ctx["user_team_id"])
    team = _dd_user_team(ctx)
    clock = int(st.get("clock") or DD_OPEN)
    league = ctx["league"]
    me = _dd_team(ctx, user_tid)
    try:
        from services.trade_finder import _direction_bucket

        direction = _direction_bucket(league, team, user_tid) if team is not None else "middle"
    except Exception:
        direction = "middle"
    cap = {}
    try:
        from app.sim_engine.trades.trade_rules import _season_label

        cap = calculate_team_cap_snapshot(team, league=league, season_label=_season_label(ctx),
                                          calendar_cursor=_dd_cursor(session),
                                          regular_season_last_index=int(getattr(session, "nhl_regular_season_last_index", 192) or 192)) if team is not None else {}
    except Exception:
        cap = {}
    heat = dict(st.get("heat") or {})
    roster = list(getattr(team, "roster", None) or []) if team is not None else []
    block = []
    for p in sorted(roster, key=lambda x: (-int(heat.get(str(getattr(x, "id", "")), 0)), -_dd_ovr(x)))[:6]:
        pid = str(getattr(p, "id", ""))
        block.append({"id": pid, "name": _dd_pname(p), "pos": _dd_pos(p), "age": _dd_age(p), "ovr": int(round(_dd_ovr(p))), "years": _dd_years(p),
                      "cap_m": round(_dd_cap(p), 2), "heat": int(heat.get(pid, 0))})
    # Shopping list: the best players on sellers' rosters, rentals first.
    targets = []
    try:
        from services.trade_finder import _direction_bucket as _db

        cands = []
        for tid, t in (ctx.get("team_by_id") or {}).items():
            if tid == user_tid:
                continue
            if _db(league, t, tid) != "rebuild":
                continue
            for p in list(getattr(t, "roster", None) or []):
                yrs = _dd_years(p)
                score = _dd_ovr(p) + (4 if yrs is not None and yrs <= 1 else 0)
                cands.append((score, tid, p))
        cands.sort(key=lambda x: -x[0])
        seen = set()
        for _s, tid, p in cands:
            if len(targets) >= 6:
                break
            if tid in seen and len(cands) > 12:
                continue
            seen.add(tid)
            yrs = _dd_years(p)
            targets.append({"id": str(getattr(p, "id", "")), "name": _dd_pname(p), "pos": _dd_pos(p), "age": _dd_age(p), "ovr": int(round(_dd_ovr(p))),
                            "years": yrs, "rental": yrs is not None and yrs <= 1, "cap_m": round(_dd_cap(p), 2), "team": _dd_team(ctx, tid)})
    except Exception:
        _swallowed_log.debug("deadline targets failed", exc_info=True)

    def public_call(c: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in c.items() if not str(k).startswith("_")}

    calls = list(st.get("calls") or [])
    open_calls = [public_call(c) for c in calls if c.get("status") == "open"]
    recent = [public_call(c) for c in calls if c.get("status") != "open"][-4:][::-1]
    feed = []
    for f in list(st.get("feed") or [])[::-1][:40]:
        f = dict(f)
        f["teams"] = [_dd_team(ctx, str(t)) for t in list(f.get("teams") or [])[:2]]
        feed.append(f)
    try:
        from services.trade_finder import enrich_offer_stats

        enrich_offer_stats(session, [c["offer"] for c in open_calls])
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {
        **base,
        "season": int(st.get("season") or 0),
        "status": st.get("status"),
        "clock": clock,
        "clock_label": _dd_clock_label(clock),
        "open_label": _dd_clock_label(DD_OPEN),
        "close_label": _dd_clock_label(DD_CLOSE),
        "minutes_left": max(0, DD_CLOSE - clock),
        "progress": round((clock - DD_OPEN) / float(DD_CLOSE - DD_OPEN), 3),
        "frenzy": clock >= DD_FRENZY,
        "coffee": int(st.get("coffee") or 0),
        "coffee_max": DD_COFFEE,
        "poker": int(st.get("poker") or 0),
        "calls": open_calls,
        "recent_calls": recent,
        "feed": feed[:40],
        "league_trades": int(st.get("league_trades") or 0),
        "your_trades": list(st.get("your_trades") or []),
        "insiders": list(DD_INSIDERS),
        "team": {
            **me,
            "direction": direction,
            "cap_space_m": round(float(cap.get("capSpace", 0.0) or 0.0), 2) if cap else None,
            "roster_n": len(roster),
            "needs": _dd_needs(ctx, team) if team is not None else [],
        },
        "block": block,
        "targets": targets,
        "summary": st.get("summary"),
    }


# ----------------------------------------------------------------- Deadline Day: build your own deal
# The war room's phone lines only showed what CPU clubs pitched. The trade desk lets you open
# any club's roster, see every player's value, rating, age, contract and season line, pick what
# you give and get, and put it to their GM (same evaluation and execution as the Trade Hub).
def _dd_age(p: Any) -> Optional[int]:
    try:
        from services.contract_economy import _player_age

        return int(_player_age(p))
    except Exception:
        return None


def _dd_player_row(session: Any, p: Any, source: Any, acquiring: Any, league: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
    pid = str(getattr(p, "id", "") or "")
    row = {"type": "player", "id": pid, "name": _dd_pname(p), "pos": _dd_pos(p), "age": _dd_age(p),
           "ovr": int(round(_dd_ovr(p))), "cap_m": round(_dd_cap(p), 2), "years": _dd_years(p)}
    row["rental"] = row["years"] is not None and row["years"] <= 1
    try:
        from app.sim_engine.trades.trade_value import evaluate_player_asset_value

        v = evaluate_player_asset_value(p, source, acquiring, league, context={**ctx, "read_only": True}) or {}
        row["value"] = round(float(v.get("total") or 0.0), 1)
        if v.get("value_tier"):
            row["tier"] = str(v.get("value_tier"))
    except Exception:
        row["value"] = None
    try:
        from services.franchise_sim import _compact_season_stats_for_player

        line = dict(_compact_season_stats_for_player(session, pid) or {})
        for k in ("gp", "g", "a", "pts", "plusMinus", "sv_pct", "gaa", "war"):
            if line.get(k) is not None:
                row[k] = line[k]
    except Exception:
        pass
    try:
        from services.lineup_integrity import is_injured

        row["injured"] = bool(is_injured(p))
    except Exception:
        row["injured"] = False
    return row


def _dd_pick_rows(league: Any, tid: str, source: Any, acquiring: Any, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    try:
        from services.trade_finder import _team_picks, _value_pick

        out = []
        for r in _team_picks(league, tid, ctx):
            pick_id = str(r.get("id") or r.get("pick_id") or "")
            if not pick_id:
                continue
            out.append({"type": "pick", "id": pick_id, "year": r.get("year"), "round": r.get("round"),
                        "original": r.get("original_team_abbrev") or r.get("original_abbrev") or "",
                        "label": r.get("label") or f"{r.get('year')} round {r.get('round')}",
                        "value": round(_value_pick(r, source, acquiring, league, ctx), 1)})
        return out[:12]
    except Exception:
        return []


def deadline_day_desk(session: Any, team_id: str = "") -> Dict[str, Any]:
    ctx = _ensure_trade_infrastructure(session)
    league = ctx["league"]
    tb = ctx.get("team_by_id") or {}
    uid = str(ctx["user_team_id"])
    me = tb.get(uid)
    try:
        from services.trade_finder import _direction_bucket
    except Exception:
        _direction_bucket = None
    partners = []
    for tid, t in tb.items():
        if tid == uid:
            continue
        info = _dd_team(ctx, tid)
        try:
            info["direction"] = _direction_bucket(league, t, tid) if _direction_bucket else "middle"
        except Exception:
            info["direction"] = "middle"
        partners.append(info)
    partners.sort(key=lambda x: (0 if x.get("direction") == "rebuild" else 1 if x.get("direction") == "middle" else 2, x.get("abbr") or ""))
    partner = tb.get(str(team_id)) if team_id else None
    out = {"partners": partners, "partner_id": str(team_id) if partner is not None else ""}
    if me is not None:
        out["mine"] = sorted((_dd_player_row(session, p, me, partner or me, league, ctx) for p in list(getattr(me, "roster", None) or [])),
                             key=lambda r: -(r.get("value") or 0))
        out["my_picks"] = _dd_pick_rows(league, uid, me, partner or me, ctx)
    if partner is not None:
        out["theirs"] = sorted((_dd_player_row(session, p, partner, me, league, ctx) for p in list(getattr(partner, "roster", None) or [])),
                               key=lambda r: -(r.get("value") or 0))
        out["their_picks"] = _dd_pick_rows(league, str(team_id), partner, me, ctx)
        out["partner"] = _dd_team(ctx, str(team_id))
    return out


def deadline_day_propose(session: Any, partner_id: str, give: List[Dict[str, Any]], get: List[Dict[str, Any]], *, execute: bool) -> Dict[str, Any]:
    """Price (execute=False) or propose (execute=True) a user-built deal on Deadline Day."""
    st = _dd_raw(session)
    ctx = _ensure_trade_infrastructure(session)
    uid = str(ctx["user_team_id"])
    partner_id = str(partner_id or "")
    if not partner_id or partner_id == uid:
        raise ValueError("Pick a trade partner.")
    if not give and not get:
        raise ValueError("Add at least one asset.")
    clean = lambda xs, src: [{"type": str(a.get("type") or "player"), "id": str(a.get("id")), "team": src} for a in xs if a.get("id")]  # noqa: E731
    assets = {partner_id: clean(give, uid), uid: clean(get, partner_id)}
    ev = evaluate_franchise_trade(session, assets_by_team=assets, record_rumor_fallout=bool(execute))
    out: Dict[str, Any] = {"evaluation": ev, "traded": False}
    if not execute:
        return out
    if st is not None and st.get("status") == "open":
        st["clock"] = min(DD_CLOSE - 1, int(st.get("clock") or DD_OPEN) + 10)
    if not ev.get("accepted"):
        reasons = list(ev.get("rejection_reasons") or [])
        out["message"] = reasons[0] if reasons else "They passed."
        if st is not None:
            _dd_feed(st, "you", f"{_dd_team(ctx, partner_id)['abbr']} turned down a {_dd_team(ctx, uid)['abbr']} offer.", insider="rr", teams=[partner_id])
        out["payload"] = deadline_day_payload(session)
        return out
    try:
        result = execute_franchise_trade(session, assets_by_team=assets)
    except ValueError as e:
        out["message"] = f"League office says no: {e}"
        out["payload"] = deadline_day_payload(session)
        return out
    out["traded"] = True
    if st is not None:
        names = lambda xs: ", ".join(str(a.get("name") or a.get("label") or a.get("id")) for a in xs) or "futures"  # noqa: E731
        mine = list(st.get("your_trades") or [])
        mine.append({"time": _dd_clock_label(int(st.get("clock") or DD_OPEN)), "team": _dd_team(ctx, partner_id), "gets": names(get), "gives": names(give),
                     "net": round(float(ev.get("user_gets_value") or 0) - float(ev.get("user_gives_value") or 0), 2) if ev.get("user_gets_value") is not None else None,
                     "trade_id": str((result or {}).get("trade_id") or "")})
        st["your_trades"] = mine
        me = _dd_team(ctx, uid)
        _dd_feed(st, "you", f"TRADE! {me['abbr']} gets {names(get)} from {_dd_team(ctx, partner_id)['abbr']} for {names(give)}.", insider="gp", big=True, teams=[uid, partner_id])
    out["message"] = f"Done deal with {_dd_team(ctx, partner_id)['abbr']}!"
    out["payload"] = deadline_day_payload(session)
    return out
