"""
Franchise offseason phase controller — year-over-year continuation after Stanley Cup.
"""

from __future__ import annotations

import zlib

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from services.franchise_session import FranchiseSession
from services.nhl_season_calendar import (
    build_season_calendar,
    calendar_day_to_dict,
    last_regular_season_index,
    map_abstract_schedule_to_calendar,
    season_anchor_event_markers,
)
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)

OFFSEASON_STAGES: Tuple[str, ...] = (
    "awards",
    "retirements",
    "board_of_governors",
    "salary_cap",
    "development_report",
    "draft_lottery",
    "draft_combine",
    "draft",
    "draft_review",
    "prospect_rights",
    "re_sign",
    "free_agency",
    "next_season_reveal",
)

STAGE_NEXT_EVENT: Dict[str, str] = {
    "awards": "retirements",
    "retirements": "board_of_governors",
    "board_of_governors": "salary_cap",
    "salary_cap": "development_report",
    "development_report": "draft_lottery",
    "draft_lottery": "draft_combine",
    "draft_combine": "draft",
    # Draft Haul Review was a repeat of the post-draft recap: the draft goes
    # straight to Prospect Rights. Saves already parked on draft_review still
    # advance through the entry below.
    "draft": "prospect_rights",
    "draft_review": "prospect_rights",
    "prospect_rights": "re_sign",
    "re_sign": "free_agency",
    "free_agency": "generate_next_season",
    "next_season_reveal": "preseason_start",
}

# Schema version each stage handler stamps on its payload. `_offseason_stage_ready`
# reads the same table: when a handler's shape changes, bump it here only. A handler
# writing a version the readiness check does not accept makes the stage look
# un-hydrated forever, so every state fetch re-runs its side effects.
STAGE_PAYLOAD_VERSION: Dict[str, int] = {
    "draft_review": 4,
    "prospect_rights": 7,  # 7: every rights-held prospect, not only the newest class (6: real POT)
    "re_sign": 8,
    "free_agency": 4,
}

# Post-draft slice used by Hub timeline / resume labels (keeps pre-draft stages intact).
POST_DRAFT_STAGES: Tuple[str, ...] = (
    "draft",
    "draft_review",
    "prospect_rights",
    "re_sign",
    "free_agency",
    "next_season_reveal",
)

# Signing bonuses unlock once club revenue clears this floor (stars / wins / global draw help).
SIGNING_BONUS_REVENUE_FLOOR_M = 155.0
OWN_FA_MORATORIUM_DAYS = 7
INSTANT_ACCEPT_INTEREST = 88.0


def _release_expired_prospect_rights(session: Any) -> None:
    """Rights that already lapsed stay off prospect lists.

    They used to remain on the board until a re-sign attempt reported the
    player missing. Unsigned players with a passed expiry join free agency.
    """
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None:
        return
    season_year = int(getattr(session, "season_calendar_year", 0) or 0)
    if season_year < 2000:
        return
    fa_pool = list(getattr(league, "free_agents", None) or [])
    fa_ids = {str(getattr(p, "id", "") or getattr(p, "player_id", "") or "") for p in fa_pool}

    def _expired(player: Any) -> bool:
        try:
            expiry = int(getattr(player, "rights_expiry_year", 0) or 0)
        except (TypeError, ValueError):
            return False
        return expiry > 0 and expiry < season_year and not _under_contract(player)

    def _under_contract(player: Any) -> bool:
        """Draft rights end when he signs. A signed man used to lose his club here and land nowhere."""
        c = getattr(player, "contract", None)
        try:
            years = c.get("years_remaining") if isinstance(c, dict) else getattr(c, "years_remaining", 0)
            return int(years or 0) > 0
        except (TypeError, ValueError):
            return False

    def _release(player: Any) -> None:
        try:
            player.nhl_rights_team_id = None
            player.rights_team_id = None
            player.drafted_by = None
        except Exception:
            return
        if bool(getattr(player, "retired", False)):
            return
        pid = str(getattr(player, "id", "") or getattr(player, "player_id", "") or "")
        if pid and pid not in fa_ids:
            fa_pool.append(player)
            fa_ids.add(pid)

    for team in list(getattr(league, "teams", None) or []):
        kept = []
        for player in list(getattr(team, "prospect_pool", None) or []):
            if _expired(player):
                _release(player)
            else:
                kept.append(player)
        try:
            team.prospect_pool = kept
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    for block in list(getattr(league, "development_leagues", None) or []):
        if not isinstance(block, dict):
            continue
        for club in list(block.get("teams") or []):
            if not isinstance(club, dict):
                continue
            for player in list(club.get("players") or []):
                if _expired(player):
                    _release(player)
    try:
        league.free_agents = fa_pool
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _bank_nhl_career_games(session: Any) -> None:
    """Fold this season's NHL games into a career total before the ledger resets.

    Prospect boards use the total. Without the bank, a player who played 20
    games last year looks like a prospect again every October.
    """
    stats = getattr(session, "player_season_stats", None) or {}
    if not isinstance(stats, dict) or not stats:
        return
    league = getattr(getattr(session, "sim", None), "league", None)
    index: Dict[str, Any] = {}

    def _remember(player: Any) -> None:
        pid = str(getattr(player, "id", "") or getattr(player, "player_id", "") or "")
        if pid:
            index[pid] = player

    for team in list(getattr(league, "teams", None) or []):
        for attr in ("roster", "ahl_roster", "echl_roster", "prospects"):
            for player in list(getattr(team, attr, None) or []):
                _remember(player)
    for player in list(getattr(league, "free_agents", None) or []):
        _remember(player)
    for row in stats.values():
        if not isinstance(row, dict):
            continue
        scope = str(row.get("stat_scope") or "regular_season")
        if scope not in ("regular_season", ""):
            continue
        try:
            gp = int(row.get("gp") or 0)
        except (TypeError, ValueError):
            gp = 0
        if gp <= 0:
            continue
        pid = str(row.get("player_id") or row.get("id") or "")
        player = index.get(pid)
        if player is None:
            continue
        try:
            prev = int(getattr(player, "nhl_career_gp", 0) or 0)
        except (TypeError, ValueError):
            prev = 0
        try:
            player.nhl_career_gp = prev + gp
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


def _stable_hash(value):
    """Process-stable replacement for built-in hash() (salted per process via PYTHONHASHSEED)."""
    import hashlib as _hl

    return int.from_bytes(_hl.sha256(str(value).encode("utf-8")).digest()[:8], "big", signed=True)


def _bonus_gov(league: Any, key: str) -> float:
    mods = getattr(league, "governance_modifiers", None) if league is not None else None
    if isinstance(mods, dict):
        try:
            return float(mods.get(key, 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def signing_bonus_revenue_floor(league: Any = None) -> float:
    """Annual revenue a club needs before it may offer signing bonuses (Board rules move it)."""
    return max(80.0, SIGNING_BONUS_REVENUE_FLOOR_M + _bonus_gov(league, "bonus_floor_m"))


def signing_bonus_max_pct_for_revenue(revenue_m: float, league: Any = None) -> float:
    """Higher revenue → larger signing-bonus room (massive cash-upfront deals)."""
    rev = float(revenue_m or 0)
    if rev < signing_bonus_revenue_floor(league):
        return 0.0
    if rev >= 230:
        pct = 0.32
    elif rev >= 210:
        pct = 0.26
    elif rev >= 190:
        pct = 0.20
    elif rev >= 170:
        pct = 0.14
    else:
        pct = 0.08
    return round(max(0.0, min(0.9, pct + _bonus_gov(league, "bonus_pct"))), 3)



def _safe_attr_float(obj: Any, *keys: str, default: float = 0.0) -> float:
    for key in keys:
        raw = getattr(obj, key, None)
        if raw is None:
            continue
        if callable(raw) and not isinstance(raw, (int, float)):
            try:
                raw = raw()
            except TypeError:
                continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return default


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mark_stage_entered(session: FranchiseSession, stage: str) -> None:
    entered = getattr(session, "offseason_stage_entered_at", None)
    if not isinstance(entered, dict):
        session.offseason_stage_entered_at = {}
        entered = session.offseason_stage_entered_at
    if stage and stage not in entered:
        entered[stage] = _now_iso()


def _mark_stage_completed(session: FranchiseSession, stage: str) -> None:
    done = list(getattr(session, "offseason_completed_stages", None) or [])
    if stage and stage not in done:
        done.append(stage)
        session.offseason_completed_stages = done
    completed = getattr(session, "offseason_stage_completed_at", None)
    if not isinstance(completed, dict):
        session.offseason_stage_completed_at = {}
        completed = session.offseason_stage_completed_at
    if stage:
        completed[stage] = _now_iso()


def _evaluate_user_team_compliance(session: FranchiseSession) -> Dict[str, Any]:
    """Live roster + cap compliance for the user's NHL club."""
    from services.contract_economy import get_team_cap_snapshot_full
    from services.roster_compliance import evaluate_roster_compliance

    user_team = session.team_by_id.get(session.user_team_id)
    league = getattr(session.sim, "league", None)
    season_year = int(session.season_calendar_year)
    cap_snap: Dict[str, Any] = {}
    cap_error: Optional[str] = None
    if user_team is not None:
        try:
            from services.contract_economy import cap_books_for_session as _cap_books

            _books = _cap_books(session)
            cap_snap = get_team_cap_snapshot_full(
                user_team,
                league,
                session.sim,
                season_year=_books["season_year"],
                calendar_cursor=_books["calendar_cursor"],
                regular_season_last_index=_books["regular_season_last_index"],
                count_expiring=_books["count_expiring"],
                opening_day=_books["opening_day"],
            ) or {}
        except Exception as exc:
            cap_error = str(exc) or "unknown error"
    return evaluate_roster_compliance(
        user_team,
        league=league,
        sim=session.sim,
        season_year=season_year,
        cap_snap=cap_snap,
        cap_error=cap_error,
    )


def push_hub_warning(
    session: FranchiseSession,
    *,
    team_id: str,
    warning_type: str,
    severity: str,
    message: str,
    issues: Optional[List[Any]] = None,
    routes: Optional[List[str]] = None,
) -> None:
    """Append or refresh a persistent Hub warning (never blocks season progression)."""
    if not hasattr(session, "hub_warnings") or session.hub_warnings is None:
        session.hub_warnings = []
    wid = f"{warning_type}:{team_id}"
    row = {
        "id": wid,
        "type": str(warning_type),
        "severity": str(severity),
        "team_id": str(team_id),
        "message": str(message),
        "issues": list(issues or []),
        "routes": list(routes or ["cap_ledger", "roster"]),
        "persistent": True,
    }
    existing = list(getattr(session, "hub_warnings", None) or [])
    session.hub_warnings = [w for w in existing if str(w.get("id")) != wid] + [row]


def sync_hub_compliance_warnings(session: FranchiseSession) -> None:
    """Refresh compliance warnings from live roster/cap state."""
    phase = str(getattr(session, "phase", "") or "")
    if phase in ("preseason", "regular", "playoffs"):
        sy = int(getattr(session, "season_calendar_year", 0) or 0)
        if sy and getattr(session, "_prior_july_roster_swept_for", None) != sy:
            try:
                from services.contract_economy import release_leftover_unsigned_agents

                release_leftover_unsigned_agents(session)
                session._prior_july_roster_swept_for = sy
                _scrub_lines_of_departed_players(session)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        if sy and getattr(session, "_stories_cleared_for", None) != sy:
            try:
                games = len(getattr(session, "game_results", None) or [])
                days = int(getattr(session, "calendar_days_finished", 0) or 0)
                rolled = bool(getattr(session, "season_history", None))
                if rolled and games == 0 and days == 0:
                    _clear_prior_season_stories(session, ended_season=sy - 1)
                elif rolled:
                    _drop_stories_before_season(session, sy)
                session._stories_cleared_for = sy
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    evaluation = _evaluate_user_team_compliance(session)
    existing = [w for w in list(getattr(session, "hub_warnings", None) or []) if w.get("type") != "compliance"]
    session.hub_warnings = existing
    if not bool(evaluation.get("valid")):
        reasons = list(evaluation.get("blocking_reasons") or evaluation.get("issues") or [])
        message = reasons[0] if reasons else "Roster or salary-cap compliance issue"
        push_hub_warning(
            session,
            team_id=str(session.user_team_id),
            warning_type="compliance",
            severity="persistent",
            message=str(message),
            issues=reasons,
            routes=["cap_ledger", "roster"],
        )


def invalidate_offseason_decision_payloads(session: FranchiseSession, *, reason: str = "") -> None:
    """Force rebuild of decision-sensitive stage payloads after Cap Ledger / rights actions."""
    session.prospect_rights_payload = {}
    session.resign_payload = {}
    existing_cleanup = getattr(session, "roster_cleanup_payload", None)
    # Soft-refresh Roster Check counts in place. Wiping to {} would re-run the
    # full compliance pipeline (buyouts / cap casualties) on the next hydrate.
    if isinstance(existing_cleanup, dict) and existing_cleanup.get("version"):
        try:
            _revalidate_roster_cleanup(session, existing_cleanup)
        except Exception:
            session.roster_cleanup_payload = {}
    else:
        session.roster_cleanup_payload = {}
    if reason:
        try:
            from services.franchise_sim import invalidate_session_payload_caches
            invalidate_session_payload_caches(session, f"offseason_decision_{reason}")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


def team_signing_bonus_eligibility(session: FranchiseSession, team_id: Optional[str] = None) -> Dict[str, Any]:
    """Signing bonuses require NHL revenue eligibility (stars / wins / global draw lift revenue)."""
    tid = str(team_id or session.user_team_id)
    team = session.team_by_id.get(tid)
    revenue_m = None
    league_revenue_m = None
    profit_m = None
    _lg = getattr(getattr(session, "sim", None), "league", None)
    try:
        from services.contract_economy import cba_max_term

        from services.contract_economy import (
            _league_salary_cap_upper_limit,
            league_minimum_aav,
            max_salary_share_of_cap,
        )

        _terms = {
            "max_term_own": int(cba_max_term(_lg, own_team=True)),
            "max_term_ufa": int(cba_max_term(_lg, own_team=False)),
        }
        try:
            _terms["max_salary_m"] = round(
                max_salary_share_of_cap(_lg) * float(_league_salary_cap_upper_limit(_lg) or 104.0), 3
            )
            _terms["min_salary_m"] = round(float(league_minimum_aav(_lg)), 3)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    except Exception:
        _terms = {"max_term_own": 7, "max_term_ufa": 6}
    try:
        from services.league_operations import calculate_team_revenue, calculate_league_revenue

        # Annual model: in the offseason the screen shows a partial "summer book",
        # which made every club fail the bonus floor during free agency.
        row = calculate_team_revenue(session, team, tid, is_user=(tid == str(session.user_team_id)), annual=True)
        revenue_m = float(row.get("revenue") or row.get("revenue_m") or 0) or None
        try:
            profit_m = float(row.get("profit")) if row.get("profit") is not None else None
        except (TypeError, ValueError):
            profit_m = None
        try:
            team_rows = []
            for oid, ot in (session.team_by_id or {}).items():
                try:
                    team_rows.append(
                        calculate_team_revenue(
                            session, ot, str(oid), is_user=(str(oid) == str(session.user_team_id)), annual=True
                        )
                    )
                except Exception:
                    continue
            if team_rows:
                league_revenue_m = float(calculate_league_revenue(team_rows) or 0) or None
        except Exception:
            league_revenue_m = None
    except Exception:
        revenue_m = None
        try:
            revenue_m = float(getattr(team, "revenue_m", None) or getattr(team, "annual_revenue_m", None) or 0) or None
        except Exception:
            revenue_m = None
    if revenue_m is None:
        return {
            "eligible": False,
            "revenue_m": None,
            "league_revenue_m": league_revenue_m,
            "floor_m": SIGNING_BONUS_REVENUE_FLOOR_M,
            "max_bonus_pct": 0.0,
            "reason": "revenue_unavailable",
            "label": "Signing bonuses locked — revenue unavailable",
            **_terms,
        }
    league_obj = getattr(getattr(session, "sim", None), "league", None)
    floor_m = signing_bonus_revenue_floor(league_obj)
    eligible = revenue_m >= floor_m
    max_pct = signing_bonus_max_pct_for_revenue(revenue_m, league_obj) if eligible else 0.0
    cash_label = None
    # Bonuses are cash up front: a club bleeding money can't front big cheques.
    if eligible and profit_m is not None:
        if profit_m <= -15.0:
            eligible = False
            max_pct = 0.0
            cash_label = f"Signing bonuses locked — club is losing ${abs(profit_m):.1f}M a year"
        elif profit_m < 0:
            max_pct = round(max_pct * 0.5, 3)
            cash_label = f"Club losing ${abs(profit_m):.1f}M a year — bonus room halved"
    return {
        **_terms,
        "profit_m": round(profit_m, 1) if profit_m is not None else None,
        "cash_note": cash_label if eligible else None,
        "eligible": eligible,
        "revenue_m": round(revenue_m, 1),
        "league_revenue_m": round(league_revenue_m, 1) if league_revenue_m is not None else None,
        "floor_m": floor_m,
        "max_bonus_pct": max_pct,
        "reason": None if eligible else ("losing_money" if cash_label else "below_revenue_floor"),
        "label": (
            None
            if eligible
            else (cash_label or f"Signing bonuses require NHL revenue ≥ ${floor_m:.0f}M (club at ${revenue_m:.1f}M)")
        ),
    }


def ensure_own_fa_window(session: FranchiseSession) -> Dict[str, Any]:
    """Start the 7-day exclusive window to sign your own free agents."""
    cur_season = int(getattr(session, "season_calendar_year", 0) or 0)
    if (
        getattr(session, "own_fa_window_active", False)
        and not session.free_agency_open
        and getattr(session, "own_fa_window_season", None) != cur_season
    ):
        # Saves made before the per-season reset: the window is live but still counting last year.
        session.own_fa_window_day = 0
        session.own_fa_window_signings = []
        session.own_fa_window_season = cur_season
    if not getattr(session, "own_fa_window_active", False) and not session.free_agency_open:
        session.own_fa_window_active = True
        # A fresh window every offseason: the day counter used to carry last summer's 7/7
        # forward, which unlocked "Open Free Agency" on day 0 from season two on.
        session.own_fa_window_day = 0
        session.own_fa_window_signings = []
        session.own_fa_window_season = int(getattr(session, "season_calendar_year", 0) or 0)
    day = int(getattr(session, "own_fa_window_day", 0) or 0)
    remaining = max(0, OWN_FA_MORATORIUM_DAYS - day)
    return {
        "active": bool(getattr(session, "own_fa_window_active", False)) and not session.free_agency_open,
        "day": day,
        "days_total": OWN_FA_MORATORIUM_DAYS,
        "days_remaining": remaining,
        "complete": day >= OWN_FA_MORATORIUM_DAYS,
        "recent_signings": list(getattr(session, "own_fa_window_signings", None) or [])[-8:],
    }


def own_fa_window_status(session: FranchiseSession) -> Dict[str, Any]:
    day = int(getattr(session, "own_fa_window_day", 0) or 0)
    active = bool(getattr(session, "own_fa_window_active", False)) and not bool(session.free_agency_open)
    remaining = max(0, OWN_FA_MORATORIUM_DAYS - day)
    return {
        "active": active,
        "day": day,
        "days_total": OWN_FA_MORATORIUM_DAYS,
        "days_remaining": remaining,
        "complete": day >= OWN_FA_MORATORIUM_DAYS or bool(session.free_agency_open),
        "recent_signings": list(getattr(session, "own_fa_window_signings", None) or [])[-8:],
        "instant_accept_interest": INSTANT_ACCEPT_INTEREST,
    }


RESIGN_PHASE_TERMINAL = frozenset({"accepted", "released", "lapsed"})
RESIGN_PHASE_STATUSES = frozenset({
    "open", "pending", "countered", "accepted", "rejected", "released", "lapsed",
})


def ensure_resign_phase_outcomes(session: FranchiseSession) -> Dict[str, Any]:
    outcomes = getattr(session, "resign_phase_outcomes", None)
    if not isinstance(outcomes, dict):
        session.resign_phase_outcomes = {}
        outcomes = session.resign_phase_outcomes
    return outcomes


def upsert_resign_phase_outcome(
    session: FranchiseSession,
    *,
    player_id: str,
    phase_status: str,
    snapshot_row: Optional[Dict[str, Any]] = None,
    terms: Optional[Dict[str, Any]] = None,
    last_offer: Optional[Dict[str, Any]] = None,
    reason: Optional[str] = None,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Record/update a re-sign desk outcome for the duration of the re_sign phase."""
    pid = str(player_id or "").strip()
    if not pid or session is None:
        return {}
    status = str(phase_status or "open").strip().lower()
    if status not in RESIGN_PHASE_STATUSES:
        status = "open"
    outcomes = ensure_resign_phase_outcomes(session)
    existing = outcomes.get(pid) if isinstance(outcomes.get(pid), dict) else {}
    # Terminal statuses stick unless an explicit later terminal overwrite (accepted/released/lapsed).
    prior = str(existing.get("phase_status") or "")
    if prior in RESIGN_PHASE_TERMINAL and status not in RESIGN_PHASE_TERMINAL:
        return existing

    row_snap = dict(snapshot_row) if isinstance(snapshot_row, dict) else dict(existing.get("snapshot_row") or {})
    if name and not row_snap.get("name"):
        row_snap["name"] = name
    if not row_snap.get("player_id"):
        row_snap["player_id"] = pid
    row_snap["phase_status"] = status
    if status == "accepted":
        row_snap["can_negotiate"] = False
        row_snap["available_actions"] = []
        row_snap["pending_offer"] = None
        if terms:
            if terms.get("aav_m") is not None:
                row_snap["aav_m"] = terms.get("aav_m")
                row_snap["cap_hit_m"] = terms.get("aav_m")
                row_snap["current_cap_hit"] = terms.get("aav_m")
            if terms.get("years") is not None:
                row_snap["years_remaining"] = terms.get("years")
                row_snap["years"] = terms.get("years")
            if terms.get("expiry_year") is not None:
                row_snap["expiry_year"] = terms.get("expiry_year")
        row_snap["contract_status"] = "signed"
        row_snap["negotiation_state"] = "accepted"
    elif status == "released":
        row_snap["can_negotiate"] = False
        row_snap["can_qualify"] = False
        row_snap["can_release_rights"] = False
        row_snap["available_actions"] = []
        row_snap["contract_status"] = "released"
        row_snap["negotiation_state"] = "released"
    elif status == "lapsed":
        row_snap["negotiation_state"] = "lapsed"
        row_snap["pending_offer"] = None
    elif status == "rejected":
        row_snap["negotiation_state"] = "rejected"
        # Rejected offers remain retryable while the player is still eligible.
        if row_snap.get("can_negotiate") is None:
            row_snap["can_negotiate"] = True
    elif status == "countered":
        row_snap["negotiation_state"] = "countered"
        row_snap["can_negotiate"] = True
    elif status == "pending":
        row_snap["negotiation_state"] = "pending"

    entry = {
        "player_id": pid,
        "name": row_snap.get("name") or name or existing.get("name") or pid,
        "phase_status": status,
        "snapshot_row": row_snap,
        "terms": dict(terms) if isinstance(terms, dict) else (existing.get("terms") or None),
        "last_offer": dict(last_offer) if isinstance(last_offer, dict) else (existing.get("last_offer") or None),
        "reason": reason if reason is not None else existing.get("reason"),
        "updated_at": _now_iso(),
        "window_day": int(getattr(session, "own_fa_window_day", 0) or 0),
        "terminal": status in RESIGN_PHASE_TERMINAL,
    }
    outcomes[pid] = entry
    return entry


def clear_resign_phase_state(session: FranchiseSession) -> None:
    """Archive/clear re-sign negotiation state when leaving the re_sign stage."""
    session.resign_phase_outcomes = {}
    session.resign_negotiations = {}
    session.resign_payload = {}
    session.own_fa_window_signings = list(getattr(session, "own_fa_window_signings", None) or [])


def _sync_phase_fields(session: FranchiseSession) -> None:
    ph = str(getattr(session, "phase", "regular") or "regular")
    if ph == "complete":
        if session.playoffs_simulated and not getattr(session, "offseason_stage", None):
            session.phase = "post_cup"
            ph = "post_cup"
        elif getattr(session, "next_season_generated", False):
            session.phase = "preseason"
            ph = "preseason"
        else:
            session.phase = "offseason"
            session.offseason_stage = session.offseason_stage or "awards"
            ph = "offseason"
    session.season_phase = ph
    if session.champion_id and not session.stanley_cup_winner:
        session.stanley_cup_winner = session.champion_id
    if session.stanley_cup_winner and not session.champion_id:
        session.champion_id = session.stanley_cup_winner


def _serialize_award(award: Any) -> Dict[str, Any]:
    if isinstance(award, dict):
        return dict(award)
    try:
        from app.sim_engine.league.awards import serialize_award as _canon_serialize

        return _canon_serialize(award)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {
        "name": str(getattr(award, "name", "") or ""),
        "award_id": str(getattr(award, "award_id", "") or ""),
        "winner_name": str(getattr(award, "winner_name", "") or ""),
        "winner_team_id": str(getattr(award, "winner_team_id", "") or ""),
        "winner_player_id": str(getattr(award, "winner_player_id", "") or ""),
        "winner_team_name": str(getattr(award, "winner_team_name", "") or ""),
        "finalists": list(getattr(award, "finalists", None) or []),
        "candidates": list(getattr(award, "candidates", None) or []),
        "winners": list(getattr(award, "winners", None) or []),
        "full_results": list(getattr(award, "full_results", None) or []),
        "shared": bool(getattr(award, "shared", False)),
        "status": str(getattr(award, "status", "complete") or "complete"),
        "official": bool(getattr(award, "official", True)),
        "display_metric": str(getattr(award, "display_metric", "") or ""),
        "calculation_quality": str(getattr(award, "calculation_quality", "full") or "full"),
        "fallback_reason": getattr(award, "fallback_reason", None),
        "unavailable_reason": getattr(award, "unavailable_reason", None),
        "winner_stats": dict(getattr(award, "winner_stats", None) or {}),
        "rationale": str(getattr(award, "rationale", "") or ""),
        "public_rationale": str(getattr(award, "public_rationale", "") or getattr(award, "rationale", "") or ""),
        "voting": getattr(award, "voting", None),
        "result": dict(getattr(award, "result", None) or {}),
    }


def _drop_lineup_decisions(session: Any) -> None:
    """"Give him a bigger role within 6 games": after the Cup there are no more games to do it in."""
    lineup = {str(e.get("id")) for e in list(getattr(session, "storyline_events", None) or []) if isinstance(e, dict) and e.get("category") == "lineup"}
    session.pending_decisions = [d for d in list(getattr(session, "pending_decisions", None) or [])
                                 if not (isinstance(d, dict) and (str(d.get("storyline_id") or "") in lineup or str(d.get("kind") or "") in ("injury_decision", "callup_decision")))]


def _enqueue_offseason_popup(session: FranchiseSession, kind: str, title: str, headline: str) -> None:
    if kind == "awards":
        _drop_lineup_decisions(session)
    from services.franchise_sim import _append_unique_dict_event

    popup = {
        "id": f"{kind}_{int(session.season_calendar_year)}",
        "kind": kind,
        "title": title,
        "headline": headline,
        "priority": "CRITICAL",
    }
    _append_unique_dict_event(session.pending_ui_popups, popup)


def _playoff_lifecycle_log(session: FranchiseSession, event: str, **kwargs: Any) -> None:
    bits = [str(event or "event")]
    for key, value in kwargs.items():
        if value is not None and str(value).strip():
            bits.append(f"{key}={value}")
    session.timeline.append("PLAYOFFS: " + " ".join(bits))


def _serialize_playoff_series(series: Any) -> Dict[str, Any]:
    high_id = str(getattr(series, "team_high_id", "") or "")
    low_id = str(getattr(series, "team_low_id", "") or "")
    return {
        "round_index": int(getattr(series, "round_index", 1) or 1),
        "conference": getattr(series, "conference", None),
        "seed_high": int(getattr(series, "seed_high", 0) or 0),
        "seed_low": int(getattr(series, "seed_low", 0) or 0),
        "team_high_id": high_id,
        "team_low_id": low_id,
        "team_high": high_id,
        "team_low": low_id,
        "home_id": high_id,
        "away_id": low_id,
        "wins_high": int(getattr(series, "wins_high", 0) or 0),
        "wins_low": int(getattr(series, "wins_low", 0) or 0),
        "bracket_slot": int(getattr(series, "bracket_slot", -1) if getattr(series, "bracket_slot", None) is not None else -1),
        "division": getattr(series, "division", None),
    }


def _build_playoff_payload(session: FranchiseSession) -> Dict[str, Any]:
    from app.sim_engine.league.playoffs import build_playoff_first_round
    from services.franchise_sim import _display_team, _franchise_team_abbrev

    standings = getattr(session, "standings", None)
    if standings is None:
        return {}

    first_round, playoff_teams = build_playoff_first_round(standings)
    team_rows: List[Dict[str, Any]] = []
    for rec in playoff_teams:
        tid = str(getattr(rec, "team_id", "") or "")
        tm = (getattr(session, "team_by_id", None) or {}).get(tid)
        team_rows.append(
            {
                "team_id": tid,
                "name": _display_team(tm) if tm else str(getattr(rec, "name", tid) or tid),
                "abbrev": _franchise_team_abbrev(tm) if tm else tid[:3].upper(),
                "seed": int(getattr(rec, "playoff_seed", 0) or 0),
                "w": int(getattr(rec, "wins", 0) or 0),
                "l": int(getattr(rec, "losses", 0) or 0),
                "otl": int(getattr(rec, "otl", 0) or 0),
                "pts": int(getattr(rec, "points", 0) or 0),
            }
        )

    matchups = [_serialize_playoff_series(s) for s in first_round]
    try:
        from services.franchise_playoffs import sanitize_first_round_matchups

        matchups = sanitize_first_round_matchups(matchups)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {
        "season_year": int(getattr(session, "season_calendar_year", 0) or 0),
        "first_round": matchups,
        "first_round_matchups": matchups,
        "matchups": matchups,
        "series": matchups,
        "playoff_teams": team_rows,
        "teams": team_rows,
    }


def run_year_end_progression_once(session: FranchiseSession) -> Dict[str, Any]:
    """Season-end aging + development, once per season, after the playoffs."""
    if getattr(session, "_year_end_progression_done", False):
        # Old saves: a latch from a stray pre-season pass, still set at this spring's
        # Cup. Year-end for this season has not run (no stamp), so it is stale.
        _stale = str(getattr(session, "phase", "") or "") in ("post_cup", "playoffs", "playoff_ready") and int(
            getattr(session, "_year_end_progression_season", 0) or 0
        ) != int(getattr(session, "season_calendar_year", 0) or 0)
        if not _stale:
            return {"skipped": True}
        session._year_end_progression_done = False
    # continue_offseason calls this on every offseason step. Once generate_next_season
    # has rolled the year (and cleared the flag) a step such as next_season_reveal ran
    # a second, stat-less year-end for the NEW season: everyone aged a year early, the
    # new season's ledger was spent before a game, and the real year-end that spring
    # was skipped (flag already set). Year 1 got two passes, every later year none.
    if bool(getattr(session, "next_season_generated", False)):
        return {"skipped": True, "reason": "next season already generated"}
    try:
        _sy = int(getattr(session, "season_calendar_year", 0) or 0)
    except (TypeError, ValueError):
        _sy = 0
    if _sy and int(getattr(session, "_year_end_progression_season", 0) or 0) == _sy:
        return {"skipped": True, "reason": "year-end already ran for this season"}
    from services.franchise_sim import _run_franchise_season_end_progression

    prog = _run_franchise_season_end_progression(session)
    sp = (prog.get("lifecycle") or {}).get("special_events", 0) if isinstance(prog.get("lifecycle"), dict) else 0
    session.timeline.append(
        f"YEAR-END: Roster aging + progression ({int(sp)} major career events league-wide)."
    )
    if int(prog.get("retired_removed", 0) or 0) > 0:
        session.notifications.append(
            f"{prog['retired_removed']} player(s) left active NHL rosters (retirement)."
        )
    setattr(session, "_year_end_progression_done", True)
    if _sy:
        setattr(session, "_year_end_progression_season", _sy)
    try:
        from services.franchise_sim import _snapshot_rating_history_mark

        _snapshot_rating_history_mark(session, "season_end")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return prog


def _legacy_stage(session: FranchiseSession, stage: str) -> None:
    """Write one Legacy Hall slice. A failure here must not stop the season."""
    try:
        from services.legacy_hall import archive_legacy_stage
        archive_legacy_stage(session, stage)
    except Exception:
        _swallowed_log.debug("legacy stage %s failed", stage, exc_info=True)


def _transition_to_playoff_ready(session: FranchiseSession) -> Dict[str, Any]:
    """Regular season finished — show playoff bracket UI before simulating the postseason."""
    from services.franchise_sim import invalidate_session_payload_caches

    if session.playoffs_simulated:
        _sync_phase_fields(session)
        return {
            "status": str(session.phase),
            "season_phase": str(session.season_phase),
            "champion_id": session.champion_id,
        }

    # Year-end aging/development now runs after the Cup (run_year_end_progression_once),
    # not here: ratings used to jump right before the playoffs, and the offseason
    # Development Report then had nothing left to show. The three in-season
    # checkpoints still have to land before the bracket, or an 82-game year
    # shows no overall change.
    try:
        from services.franchise_sim import _nhl_in_season_development_tick

        _nhl_in_season_development_tick(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.cpu_roster_moves import end_emergency_recalls

        end_emergency_recalls(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session.regular_season_complete = True
    _legacy_stage(session, "regular")
    session.phase = "playoff_ready"
    session.season_phase = "playoff_ready"
    session.next_important_event = "enter_playoffs"
    session.playoff_payload = _build_playoff_payload(session)
    session.playoffs_generated = True
    _enqueue_offseason_popup(
        session,
        "playoff_start",
        "Stanley Cup Playoffs",
        "The bracket is set — postseason begins",
    )
    invalidate_session_payload_caches(session, "playoff_ready")

    return {
        "status": "playoff_ready",
        "season_phase": "playoff_ready",
        "next_important_event": "enter_playoffs",
    }


def _award_history_inputs(session: FranchiseSession, calder_history: Any) -> Dict[str, Any]:
    """Per-player facts the award engine can't see on a stat row: NHL rookie facts for the
    Calder, and games lost to injury this season for the Masterton."""
    hist = calder_history(
        session,
        int(getattr(session, "season_calendar_year", 0) or 0),
        dict(getattr(session, "player_award_history", None) or {}),
    )
    lost: Dict[str, int] = {}
    seen: set = set()
    award_season = int(getattr(session, "season_calendar_year", 0) or 0)
    for entry in list(getattr(session, "injury_log_all", None) or []) + list(getattr(session, "injury_log_major", None) or []):
        if not isinstance(entry, dict):
            continue
        # The logs are append-only across the whole franchise. Masterton is a
        # this-season comeback, not a career injury total.
        if award_season and _injury_row_season_year(entry) != award_season:
            continue
        pid = str(entry.get("player_id") or "")
        # the major log repeats injuries already in the full log; count each injury once
        dedupe = f"{pid}:{entry.get('calendar_day')}"
        if not pid or dedupe in seen:
            continue
        seen.add(dedupe)
        try:
            lost[pid] = lost.get(pid, 0) + int(entry.get("games_initial") or entry.get("games") or 0)
        except (TypeError, ValueError):
            continue
    for pid, games in lost.items():
        row = dict(hist.get(pid) or {})
        row["games_lost_to_injury"] = games
        hist[pid] = row
    return hist


def _stamp_transcendent_award_rows(session: FranchiseSession, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The ballot cannot see him unless the row says what he is."""
    try:
        from app.sim_engine.progression.transcendent_gravity import is_transcendent
    except Exception:
        return rows
    ids = set()
    league = getattr(getattr(session, "sim", None), "league", None)
    for team in list(getattr(league, "teams", None) or []):
        pools: List[Any] = []
        for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool", "prospects"):
            pools.extend(list(getattr(team, attr, None) or []))
        for player in pools:
            if not is_transcendent(player):
                continue
            for raw in (getattr(player, "id", None), getattr(player, "player_id", None)):
                pid = str(raw or "").strip()
                if not pid:
                    continue
                ids.add(pid)
                ids.add(pid[4:] if pid.startswith("NHL_") else f"NHL_{pid}")
    if not ids:
        return rows
    for row in rows:
        pid = str(row.get("player_id") or row.get("id") or "")
        if pid in ids:
            row["is_transcendent"] = True
            row["transcendent_talent"] = True
    return rows


def _regular_season_award_rows(session: FranchiseSession) -> List[Dict[str, Any]]:
    """The season ledger is the regular season by construction: playoff games write to
    ``session.playoff_player_stats``. Rows stamped "playoffs" by the old phase test
    (the whole ledger, in bulk-simmed seasons) are put back to regular season here, so
    saves made before that fix still get their player awards."""
    rows = [dict(v) for v in (getattr(session, "player_season_stats", None) or {}).values() if isinstance(v, dict)]
    for row in rows:
        if str(row.get("stat_scope") or "") in ("", "playoffs", "playoff"):
            row["stat_scope"] = "regular_season"
    return _stamp_transcendent_award_rows(session, rows)


def _current_playoff_award_rows(session: FranchiseSession) -> List[Dict[str, Any]]:
    """Playoff ledger for this season only.

    The dict survives generate_next_season unless cleared. Awards that read it
    raw were handing last year's playoff lines to this year's Conn Smythe.
    """
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    try:
        stamped = int(getattr(session, "_playoff_stats_season", 0) or 0)
    except (TypeError, ValueError):
        stamped = 0
    if stamped and season and stamped != season:
        return []
    playoff_rows: List[Dict[str, Any]] = []
    for key in ("playoff_player_stats", "player_playoff_stats", "playoff_stats"):
        raw = getattr(session, key, None)
        if isinstance(raw, dict):
            playoff_rows = [dict(v) for v in raw.values() if isinstance(v, dict)]
            break
        if isinstance(raw, list):
            playoff_rows = [dict(v) for v in raw if isinstance(v, dict)]
            break
    for row in playoff_rows:
        row["stat_scope"] = "playoffs"
    return _stamp_transcendent_award_rows(session, playoff_rows)


def _injury_row_season_year(entry: Dict[str, Any]) -> int:
    """NHL season the injury belongs to. July starts the new season."""
    try:
        stamped = int(entry.get("season_year") or 0)
    except (TypeError, ValueError):
        stamped = 0
    if stamped > 1900:
        return stamped
    iso = str(entry.get("calendar_iso") or "")
    if len(iso) >= 7 and iso[4] == "-" and iso[:4].isdigit() and iso[5:7].isdigit():
        year = int(iso[:4])
        month = int(iso[5:7])
        return year if month >= 7 else year - 1
    return 0


def complete_playoffs_from_live_result(session: FranchiseSession, live: Dict[str, Any]) -> Dict[str, Any]:
    """
    Finish postseason using an already-simulated live bracket (interactive mode).
    Reuses awards / post_cup plumbing from complete_playoffs without re-simulating.
    """
    from app.sim_engine.league import compute_awards
    from app.sim_engine.league.awards import apply_career_award_history, build_awards_payload
    from app.sim_engine.league.playoffs import PlayoffResult, PlayoffSeries
    from services.franchise_sim import _display_team, invalidate_session_payload_caches

    if session.playoffs_simulated and str(getattr(session, "phase", "")) in (
        "post_cup",
        "offseason",
        "preseason",
        "complete",
    ):
        return {
            "status": "post_cup",
            "season_phase": str(getattr(session, "phase", "post_cup")),
            "champion_id": session.champion_id,
            "already_done": True,
        }

    champion = str(live.get("champion_id") or "")
    finalists = [str(x) for x in (live.get("finalist_ids") or []) if x]
    series_objs: List[PlayoffSeries] = []
    for s in live.get("series") or []:
        if not s.get("team_high_id") or not s.get("team_low_id"):
            continue
        if str(s.get("status")) not in ("complete", "active") and int(s.get("wins_high") or 0) + int(s.get("wins_low") or 0) == 0:
            # Skip untouched pending slots
            if str(s.get("status")) == "pending":
                continue
        series_objs.append(
            PlayoffSeries(
                round_index=int(s.get("round_index") or 1),
                conference=s.get("conference"),
                seed_high=int(s.get("seed_high") or 0),
                seed_low=int(s.get("seed_low") or 0),
                team_high_id=str(s.get("team_high_id")),
                team_low_id=str(s.get("team_low_id")),
                wins_high=int(s.get("wins_high") or 0),
                wins_low=int(s.get("wins_low") or 0),
            )
        )
    playoff_result = PlayoffResult(
        champion_id=champion,
        finalist_ids=finalists or [champion],
        series_list=series_objs,
    )

    sim = session.sim
    teams = list(sim.league.teams)
    season_year = int(getattr(session, "season_calendar_year", 0) or 0)
    award_rows = _regular_season_award_rows(session)
    playoff_rows = _current_playoff_award_rows(session)

    season_seed = getattr(session, "franchise_seed", None)
    if season_seed is None:
        rng = getattr(sim, "rng", None)
        raw_seed = getattr(rng, "_seed", None) if rng is not None else None
        # Never use rng.seed — that is Random.seed (a method), not an int.
        if isinstance(raw_seed, (int, float)) and not isinstance(raw_seed, bool):
            season_seed = int(raw_seed) & 0xFFFFFFFF
        else:
            season_seed = int(season_year) & 0xFFFFFFFF
    elif not isinstance(season_seed, (int, float)) or isinstance(season_seed, bool):
        season_seed = int(season_year) & 0xFFFFFFFF
    else:
        season_seed = int(season_seed) & 0xFFFFFFFF

    from services.season_carryover import calder_history

    history_by_player = _award_history_inputs(session, calder_history)
    awards = compute_awards(
        session.standings,
        playoff_result,
        teams,
        player_season_stats=award_rows,
        playoff_player_stats=playoff_rows,
        season_seed=season_seed,
        season_year=season_year,
        season_length=int(getattr(session, "games_per_team_schedule", 84) or 84),
        history_by_player=history_by_player,
    )

    session.playoffs_simulated = True
    session.playoffs_done = True
    session.phase = "post_cup"
    session.season_phase = "post_cup"
    session.champion_id = champion
    session.stanley_cup_winner = champion
    session.next_important_event = "awards"

    result_id = f"awards:{season_year}:{season_seed}"
    payload = build_awards_payload(
        awards,
        season=season_year,
        season_seed=season_seed,
        season_length=int(getattr(session, "games_per_team_schedule", 84) or 84),
    )
    payload["metadata"] = dict(payload.get("metadata") or {})
    payload["metadata"]["season_year"] = season_year
    payload["metadata"]["result_id"] = result_id
    # Ceremony-sized client payload — full ballots caused ~15MB Network Errors on Cup night.
    session.awards_payload = slim_awards_payload_for_client(payload)
    _enrich_awards_headshots(session, session.awards_payload)
    session.awards_generated = True
    try:
        apply_career_award_history(teams, awards, season_year, result_id=result_id)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    ch_name = session.team_by_id.get(champion)
    ch_disp = _display_team(ch_name) if ch_name else champion
    session.notifications.append(f"Playoffs complete. Stanley Cup: {ch_disp}")
    session.timeline.append(f"POSTSEASON: Champion {ch_disp}")

    payload_po = dict(getattr(session, "playoff_payload", None) or {})
    payload_po["champion_id"] = champion
    payload_po["finalist_ids"] = finalists
    payload_po["series_list"] = list(live.get("series") or [])
    payload_po["completed"] = True
    payload_po["live"] = False
    session.playoff_payload = payload_po
    if isinstance(getattr(session, "playoff_live", None), dict):
        session.playoff_live["completed"] = True
        session.playoff_live["champion_id"] = champion
    _legacy_stage(session, "cup")

    _enqueue_offseason_popup(session, "awards", "Awards Night", "Season hardware awaits")
    invalidate_session_payload_caches(session, "post_cup")
    return {
        "status": "post_cup",
        "season_phase": "post_cup",
        "champion_id": champion,
        "awards_keys": list((session.awards_payload.get("awards") or {}).keys()),
    }


def complete_playoffs(session: FranchiseSession) -> Dict[str, Any]:
    """Simulate playoffs only — transition to post_cup, do not end franchise."""
    # Prefer finishing interactive live playoffs if already started.
    live = getattr(session, "playoff_live", None)
    if isinstance(live, dict) and live.get("started") and not session.playoffs_simulated:
        try:
            from services.franchise_playoffs import handle_playoff_action

            res = handle_playoff_action(session, "sim_rest")
            if isinstance(res.get("finish"), dict):
                return res["finish"]
            if session.playoffs_simulated:
                return {
                    "status": "post_cup",
                    "season_phase": "post_cup",
                    "champion_id": session.champion_id,
                }
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    from app.sim_engine.league import compute_awards, simulate_playoffs
    from app.sim_engine.league.awards import apply_career_award_history, build_awards_payload
    from services.franchise_sim import _display_team
    from services.franchise_sim import invalidate_session_payload_caches

    if session.playoffs_simulated and str(getattr(session, "phase", "")) in ("post_cup", "offseason", "preseason", "complete"):
        return {
            "status": "post_cup",
            "season_phase": str(getattr(session, "phase", "post_cup")),
            "champion_id": session.champion_id,
            "already_done": True,
        }

    # Idempotent: if awards already frozen for this season, do not recompute/duplicate history.
    existing = dict(getattr(session, "awards_payload", None) or {})
    existing_meta = dict(existing.get("metadata") or {})
    season_year = int(getattr(session, "season_calendar_year", 0) or 0)
    if existing.get("awards") and str(existing_meta.get("season_year") or "") == str(season_year) and existing_meta.get("computed_at_stage"):
        session.playoffs_simulated = True
        session.playoffs_done = True
        session.phase = "post_cup"
        session.season_phase = "post_cup"
        return {
            "status": "post_cup",
            "season_phase": "post_cup",
            "champion_id": session.champion_id,
            "already_done": True,
            "awards_keys": list((existing.get("awards") or {}).keys()),
        }

    session.phase = "playoffs"
    session.season_phase = "playoffs"
    _playoff_lifecycle_log(session, "season_phase_updated", season_phase="playoffs")

    sim = session.sim
    teams = list(sim.league.teams)
    playoff_result = simulate_playoffs(sim.rng, session.standings, teams, session.strength_map)

    # Freeze input snapshots before any offseason mutation.
    award_rows = _regular_season_award_rows(session)
    playoff_rows = _current_playoff_award_rows(session)

    season_seed = getattr(session, "franchise_seed", None)
    if season_seed is None:
        rng = getattr(sim, "rng", None)
        raw_seed = getattr(rng, "_seed", None) if rng is not None else None
        # Never use rng.seed — that is Random.seed (a method), not an int.
        if isinstance(raw_seed, (int, float)) and not isinstance(raw_seed, bool):
            season_seed = int(raw_seed) & 0xFFFFFFFF
        else:
            season_seed = int(season_year) & 0xFFFFFFFF
    elif not isinstance(season_seed, (int, float)) or isinstance(season_seed, bool):
        season_seed = int(season_year) & 0xFFFFFFFF
    else:
        season_seed = int(season_seed) & 0xFFFFFFFF

    from services.season_carryover import calder_history

    history_by_player = _award_history_inputs(session, calder_history)
    awards = compute_awards(
        session.standings,
        playoff_result,
        teams,
        player_season_stats=award_rows,
        playoff_player_stats=playoff_rows,
        season_seed=season_seed,
        season_year=season_year,
        season_length=int(getattr(session, "games_per_team_schedule", 84) or 84),
        history_by_player=history_by_player,
    )

    session.playoffs_simulated = True
    session.playoffs_done = True
    session.phase = "post_cup"
    session.season_phase = "post_cup"
    session.champion_id = str(getattr(playoff_result, "champion_id", "") or "") if playoff_result else ""
    session.stanley_cup_winner = session.champion_id

    result_id = f"awards:{season_year}:{season_seed}"
    payload = build_awards_payload(awards, season=season_year, season_seed=season_seed, season_length=int(getattr(session, "games_per_team_schedule", 84) or 84))
    payload["metadata"] = dict(payload.get("metadata") or {})
    payload["metadata"]["season_year"] = season_year
    payload["metadata"]["result_id"] = result_id
    payload["frozen_inputs"] = {
        "regular_season_player_stats": award_rows,
        "playoff_player_stats": playoff_rows,
        "standings_snapshot": [
            {
                "team_id": str(getattr(r, "team_id", "")),
                "points": int(getattr(r, "points", 0) or 0),
                "wins": int(getattr(r, "wins", 0) or 0),
                "losses": int(getattr(r, "losses", 0) or 0),
                "otl": int(getattr(r, "otl", 0) or 0),
                "gf": int(getattr(r, "gf", 0) or 0),
                "ga": int(getattr(r, "ga", 0) or 0),
            }
            for r in list(session.standings.league_table() or [])
        ],
    }
    # Drop frozen_inputs + ballot bloat before storing — state responses were ~15MB.
    session.awards_payload = slim_awards_payload_for_client(payload)
    _enrich_awards_headshots(session, session.awards_payload)
    session.awards_generated = True

    try:
        apply_career_award_history(teams, awards, season_year, result_id=result_id)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    ch_name = session.team_by_id.get(session.champion_id)
    ch_disp = _display_team(ch_name) if ch_name else session.champion_id
    session.notifications.append(f"Playoffs complete. Stanley Cup: {ch_disp}")
    session.timeline.append(f"POSTSEASON: Champion {ch_disp}")
    _playoff_lifecycle_log(session, "stanley_cup_winner", champion=session.champion_id)

    payload_po = dict(getattr(session, "playoff_payload", None) or {})
    if playoff_result is not None:
        payload_po["champion_id"] = session.champion_id
        payload_po["finalist_ids"] = list(getattr(playoff_result, "finalist_ids", None) or [])
        payload_po["series_list"] = [
            {
                "round_index": int(getattr(s, "round_index", 0) or 0),
                "conference": getattr(s, "conference", None),
                "seed_high": int(getattr(s, "seed_high", 0) or 0),
                "seed_low": int(getattr(s, "seed_low", 0) or 0),
                "team_high_id": str(getattr(s, "team_high_id", "")),
                "team_low_id": str(getattr(s, "team_low_id", "")),
                "wins_high": int(getattr(s, "wins_high", 0) or 0),
                "wins_low": int(getattr(s, "wins_low", 0) or 0),
                "series_score": getattr(s, "series_score", lambda: "")(),
            }
            for s in (getattr(playoff_result, "series_list", None) or [])
        ]
        # Conference champions from awards payload (team achievements).
        conf = next((a for a in (payload.get("team_achievements") or []) if str(a.get("award_id")) == "conference_champions"), None)
        if conf:
            payload_po["conference_champions"] = list(conf.get("winners") or conf.get("full_results") or [])
    session.playoff_payload = payload_po
    # After the finished bracket is in the payload; earlier it still held round one.
    _legacy_stage(session, "cup")
    session.next_important_event = "awards"
    _enqueue_offseason_popup(session, "awards", "Awards Night", "Season hardware awaits")
    invalidate_session_payload_caches(session, "post_cup")

    return {
        "status": "post_cup",
        "season_phase": "post_cup",
        "champion_id": session.champion_id,
        "awards_keys": list((session.awards_payload.get("awards") or {}).keys()),
    }


def advance_season_phase(
    session: FranchiseSession,
    target: Optional[str] = None,
    *,
    instant_playoffs: bool = False,
) -> Dict[str, Any]:
    """Single source-of-truth season phase controller.

    ``instant_playoffs`` (headless soak scripts only) simulates the postseason in
    one call. The game UI never passes it: the bracket is played out live.
    """
    from services.franchise_sim import _regular_season_is_truly_complete

    _sync_phase_fields(session)
    phase = str(getattr(session, "phase", "regular") or "regular")
    tgt = str(target or "").strip().lower()

    if phase == "complete":
        _sync_phase_fields(session)
        phase = str(session.phase)

    if phase == "regular":
        if tgt in ("playoff_ready", "playoffs"):
            if _regular_season_is_truly_complete(session):
                return _transition_to_playoff_ready(session)
            raise RuntimeError("Regular season not complete.")
        if _regular_season_is_truly_complete(session):
            return _transition_to_playoff_ready(session)
        return {"status": "regular", "season_phase": "regular", "message": "Regular season in progress."}

    if phase == "playoff_ready":
        if tgt == "playoffs" and instant_playoffs:
            return complete_playoffs(session)
        if tgt == "playoffs":
            # Enter the interactive bracket (seeding + sim-speed menu); the Cup is
            # played out there, not simulated in one call.
            from services.franchise_playoffs import start_live_playoffs

            start_live_playoffs(session)
            return {"status": "playoffs", "season_phase": "playoffs", "next_important_event": "playoffs"}
        return {
            "status": "playoff_ready",
            "season_phase": "playoff_ready",
            "next_important_event": "enter_playoffs",
        }

    if phase == "playoffs" and instant_playoffs:
        return complete_playoffs(session)
    if phase == "playoffs":
        from services.franchise_playoffs import current_season_playoff_live, finish_live_playoffs

        live = current_season_playoff_live(session)
        if isinstance(live, dict) and (live.get("completed") or live.get("champion_id")):
            return finish_live_playoffs(session)
        return {
            "status": "playoffs",
            "season_phase": "playoffs",
            "blocked": True,
            "reason": "Playoffs in progress. Play or sim them from the playoff bracket.",
        }

    if phase == "post_cup":
        run_year_end_progression_once(session)
        session.phase = "offseason"
        session.season_phase = "offseason"
        session.offseason_stage = "awards"
        session.next_important_event = "awards"
        _enqueue_offseason_popup(session, "awards", "Awards Night", "Season hardware awaits")
        try:
            from services.gm_career import on_offseason_stage as _job_stage

            _job_stage(session, "awards")
        except Exception:
            _swallowed_log.exception("GM job review failed")
        try:
            from services.exit_meetings import on_stage as _exit_stage

            _exit_stage(session, "awards")
        except Exception:
            _swallowed_log.exception("exit meetings failed")
        return {"status": "offseason", "season_phase": "offseason", "offseason_stage": "awards"}

    if phase == "offseason":
        return continue_offseason(session)

    if phase == "preseason":
        if tgt == "regular":
            session.phase = "regular"
            session.season_phase = "regular"
            session.next_important_event = ""
            session.next_season_generated = False
            session.next_season_payload = {}
            return {"status": "regular", "season_phase": "regular"}
        return {"status": "preseason", "season_phase": "preseason", "next_important_event": "preseason_start"}

    return {"status": phase, "season_phase": phase}


def _franchise_awards_are_complete(session: FranchiseSession) -> bool:
    if not bool(getattr(session, "awards_generated", False)):
        return False
    payload = dict(getattr(session, "awards_payload", None) or {})
    if not payload.get("awards"):
        return False
    return not _awards_payload_broken(session, payload)


def _awards_payload_broken(session: FranchiseSession, payload: Dict[str, Any]) -> bool:
    """Saves from before the stat-scope fix hold awards where every player trophy came back
    "no eligible candidates" while the season ledger was full. Those get recomputed once."""
    src = payload.get("official_results") or payload.get("awards") or []
    items = [a for a in (src.values() if isinstance(src, dict) else src) if isinstance(a, dict)]
    player_awards = [a for a in items if str(a.get("award_id") or "") in ("hart", "art_ross", "norris", "vezina", "calder")]
    ledger_has_players = any(
        isinstance(r, dict) and int(r.get("gp") or 0) > 0 for r in (getattr(session, "player_season_stats", None) or {}).values()
    )
    return bool(player_awards) and ledger_has_players and all(str(a.get("status")) == "unavailable" for a in player_awards)


def _playoff_result_from_session(session: FranchiseSession):
    """Build a PlayoffResult for award compute when playoffs already finished."""
    from app.sim_engine.league.playoffs import PlayoffResult, PlayoffSeries

    champion = str(getattr(session, "champion_id", "") or "")
    payload_po = dict(getattr(session, "playoff_payload", None) or {})
    if not champion:
        champion = str(payload_po.get("champion_id") or "")
    live = getattr(session, "playoff_live", None)
    if not champion and isinstance(live, dict):
        champion = str(live.get("champion_id") or "")
    finalists = [str(x) for x in (payload_po.get("finalist_ids") or []) if x]
    if not finalists and isinstance(live, dict):
        finalists = [str(x) for x in (live.get("finalist_ids") or []) if x]
    series_objs: List[PlayoffSeries] = []
    series_source = list(payload_po.get("series_list") or [])
    if not series_source and isinstance(live, dict):
        series_source = list(live.get("series") or [])
    for s in series_source:
        if not isinstance(s, dict):
            continue
        if not s.get("team_high_id") or not s.get("team_low_id"):
            continue
        series_objs.append(
            PlayoffSeries(
                round_index=int(s.get("round_index") or 1),
                conference=s.get("conference"),
                seed_high=int(s.get("seed_high") or 0),
                seed_low=int(s.get("seed_low") or 0),
                team_high_id=str(s.get("team_high_id")),
                team_low_id=str(s.get("team_low_id")),
                wins_high=int(s.get("wins_high") or 0),
                wins_low=int(s.get("wins_low") or 0),
            )
        )
    if not champion and not series_objs and not getattr(session, "playoffs_simulated", False):
        return None
    if not champion and finalists:
        champion = finalists[0]
    return PlayoffResult(
        champion_id=champion,
        finalist_ids=finalists or ([champion] if champion else []),
        series_list=series_objs,
    )


def _ensure_franchise_awards_computed(session: FranchiseSession) -> bool:
    """Compute and persist season awards if missing. Returns True when payload is usable."""
    if _franchise_awards_are_complete(session):
        return True

    season_year = int(getattr(session, "season_calendar_year", 0) or 0)
    existing = dict(getattr(session, "awards_payload", None) or {})
    existing_meta = dict(existing.get("metadata") or {})
    if existing.get("awards") and str(existing_meta.get("season_year") or "") == str(season_year) and not _awards_payload_broken(session, existing):
        session.awards_generated = True
        return True

    from app.sim_engine.league import compute_awards
    from app.sim_engine.league.awards import apply_career_award_history, build_awards_payload
    from services.franchise_sim import invalidate_session_payload_caches

    sim = session.sim
    teams = list(sim.league.teams)
    award_rows = _regular_season_award_rows(session)
    playoff_rows = _current_playoff_award_rows(session)
    for row in playoff_rows:
        row["stat_scope"] = "playoffs"

    season_seed = getattr(session, "franchise_seed", None)
    if season_seed is None:
        rng = getattr(sim, "rng", None)
        raw_seed = getattr(rng, "_seed", None) if rng is not None else None
        if isinstance(raw_seed, (int, float)) and not isinstance(raw_seed, bool):
            season_seed = int(raw_seed) & 0xFFFFFFFF
        else:
            season_seed = int(season_year) & 0xFFFFFFFF
    elif not isinstance(season_seed, (int, float)) or isinstance(season_seed, bool):
        season_seed = int(season_year) & 0xFFFFFFFF
    else:
        season_seed = int(season_seed) & 0xFFFFFFFF

    from services.season_carryover import calder_history

    history_by_player = _award_history_inputs(session, calder_history)
    playoff_result = _playoff_result_from_session(session)
    awards = compute_awards(
        session.standings,
        playoff_result,
        teams,
        player_season_stats=award_rows,
        playoff_player_stats=playoff_rows,
        season_seed=season_seed,
        season_year=season_year,
        season_length=int(getattr(session, "games_per_team_schedule", 84) or 84),
        history_by_player=history_by_player,
    )

    result_id = f"awards:{season_year}:{season_seed}"
    payload = build_awards_payload(
        awards,
        season=season_year,
        season_seed=season_seed,
        season_length=int(getattr(session, "games_per_team_schedule", 84) or 84),
    )
    payload["metadata"] = dict(payload.get("metadata") or {})
    payload["metadata"]["season_year"] = season_year
    payload["metadata"]["result_id"] = result_id
    payload["metadata"]["computed_at_stage"] = "offseason_awards"
    session.awards_payload = slim_awards_payload_for_client(payload)
    _enrich_awards_headshots(session, session.awards_payload)
    session.awards_generated = True
    try:
        apply_career_award_history(teams, awards, season_year, result_id=result_id)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    invalidate_session_payload_caches(session, "offseason_awards_compute")
    return _franchise_awards_are_complete(session)


def _offseason_stage_ready(session: FranchiseSession, stage: str) -> bool:
    stage = str(stage or "")
    if stage == "awards":
        return _franchise_awards_are_complete(session)
    if stage == "retirements":
        return bool(session.retirements_processed)
    if stage == "salary_cap":
        return bool((session.salary_cap_payload or {}).get("new_season_cap"))
    if stage == "development_report":
        return bool(getattr(session, "development_report_done", False))
    if stage == "draft_lottery":
        return bool(session.draft_lottery_done)
    if stage == "draft_combine":
        return bool(getattr(session, "draft_combine_done", False))
    if stage == "draft":
        state = getattr(session, "draft_state", None) or {}
        return bool(session.draft_payload) or bool(state.get("draft_started"))
    def _versioned(payload: Any, key: str) -> bool:
        return isinstance(payload, dict) and int(payload.get("version") or 0) >= STAGE_PAYLOAD_VERSION[key]

    if stage == "draft_review":
        p = getattr(session, "draft_review_payload", None)
        return _versioned(p, "draft_review") and p.get("user_picks") is not None
    if stage == "prospect_rights":
        return _versioned(getattr(session, "prospect_rights_payload", None), "prospect_rights")
    if stage == "re_sign":
        return _versioned(session.resign_payload, "re_sign")
    if stage == "free_agency":
        payload = getattr(session, "free_agency_market_payload", None)
        if not _versioned(payload, "free_agency"):
            return False
        # Stale empty boards (version stamped, 0 agents) must rehydrate so
        # overseas / July 1 pools are never locked out of the Wire.
        fa_rows = payload.get("free_agents") if isinstance(payload, dict) else None
        count = int(payload.get("available_count") or 0) if isinstance(payload, dict) else 0
        if count <= 0 and not (isinstance(fa_rows, list) and len(fa_rows) > 0):
            return False
        return True
    if stage == "next_season_reveal":
        return bool(session.next_season_payload)
    if stage == "board_of_governors":
        gov = getattr(session, "league_governance", None) or {}
        meeting = (gov.get("meetings") or {}).get(str(int(session.season_calendar_year)))
        return bool(isinstance(meeting, dict) and meeting.get("proposals"))
    return False


def _ensure_offseason_stage_hydrated(session: FranchiseSession) -> None:
    """Populate the current offseason screen payload when the user lands on it."""
    _sync_phase_fields(session)
    phase = str(session.phase)
    if phase == "post_cup":
        if not _offseason_stage_ready(session, "awards"):
            _enter_awards_stage(session)
        return
    if phase != "offseason":
        return
    stage = str(getattr(session, "offseason_stage", "") or "awards")
    if stage == "draft_review":
        # Saves parked on the removed Draft Haul Review move on to Prospect Rights.
        _mark_stage_completed(session, "draft_review")
        session.offseason_stage = stage = "prospect_rights"
        _mark_stage_entered(session, stage)
        session.next_important_event = STAGE_NEXT_EVENT.get(stage, stage)
        from services.franchise_sim import invalidate_session_payload_caches

        invalidate_session_payload_caches(session, "offseason_prospect_rights")
    if stage == "next_season_reveal":
        return
    if _offseason_stage_ready(session, stage):
        return
    _stage_handler(session, stage)


def _stage_handler(session: FranchiseSession, stage: str) -> Dict[str, Any]:
    handlers = {
        "awards": _enter_awards_stage,
        "retirements": _process_retirements,
        "board_of_governors": _open_board_of_governors,
        "salary_cap": _advance_salary_cap,
        "development_report": _run_offseason_development,
        "draft_lottery": _run_draft_lottery,
        "draft_combine": _run_draft_combine,
        "draft": _prepare_draft_payload,
        "draft_review": _run_draft_review,
        "prospect_rights": _run_prospect_rights_stage,
        "re_sign": _prepare_resign_payload,
        "free_agency": _open_free_agency,
        "next_season_reveal": _finalize_next_season_reveal,
    }
    fn = handlers.get(stage)
    if fn is None:
        raise ValueError(f"Unknown offseason stage: {stage!r}")
    # Draft-floor deals go in before the draft board is built (pick ownership changes);
    # the other windows open once the stage itself has run.
    deals: List[Dict[str, Any]] = []
    if stage == "draft":
        try:
            from services.trade_service import run_offseason_cpu_trade_window

            deals = run_offseason_cpu_trade_window(session, stage)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    out = fn(session)
    if stage == "re_sign":
        # Last pre-July-1 stage: some CPU clubs buy out a bad contract even when
        # they are cap compliant (runs once per summer).
        try:
            from services.contract_economy import run_cpu_discretionary_buyouts

            disc = run_cpu_discretionary_buyouts(session)
            if disc.get("buyouts") and isinstance(out, dict):
                out.setdefault("cpu_buyouts", [
                    {k: v for k, v in b.items() if k != "buyout"} for b in disc["buyouts"]
                ])
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.trade_service import run_offseason_cpu_trade_window

        if stage != "draft":
            deals = run_offseason_cpu_trade_window(session, stage)
        if deals and isinstance(out, dict):
            out.setdefault("cpu_trades", [
                {k: v for k, v in d.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))}
                for d in deals
            ])
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return out


def _refresh_cap_books(session: FranchiseSession) -> None:
    """Stamp the current cap books on the league so CPU cap reads match the screens."""
    try:
        from services.contract_economy import cap_books_for_session

        cap_books_for_session(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def continue_offseason(
    session: FranchiseSession,
    *,
    from_stage: Optional[str] = None,
) -> Dict[str, Any]:
    """Advance one offseason UI stage.

    ``from_stage`` is the stage the client currently shows. When a prior continue
    advanced the server (e.g. to retirements) but the response failed to serialize,
    the client may still be on awards — we re-deliver retirements instead of
    skipping ahead to salary_cap.
    """
    _drop_lineup_decisions(session)
    try:
        from services.front_office import tick as people_tick

        people_tick(session)
    except Exception:
        _swallowed_log.exception("front office tick failed")
    try:
        from services.college_race import tick as race_tick

        race_tick(session)
    except Exception:
        _swallowed_log.exception("college race tick failed")
    try:
        from services.hindsight import tick as hindsight_tick

        hindsight_tick(session)
    except Exception:
        _swallowed_log.exception("hindsight tick failed")
    try:
        from services.medical_room import tick as medical_tick

        medical_tick(session)
    except Exception:
        _swallowed_log.exception("medical tick failed")
    try:
        from services.families import tick as family_tick

        family_tick(session)
    except Exception:
        _swallowed_log.exception("family tick failed")
    try:
        from services.the_room import tick as room_tick

        room_tick(session)
    except Exception:
        _swallowed_log.exception("room tick failed")
    try:
        from services.emergency_goalie import tick as ebug_tick

        ebug_tick(session)
    except Exception:
        _swallowed_log.exception("emergency goalie tick failed")
    try:
        from services.sweater_numbers import tick as number_tick

        number_tick(session)
    except Exception:
        _swallowed_log.exception("sweater number tick failed")
    try:
        from services.the_book import tick as book_tick

        book_tick(session)
    except Exception:
        _swallowed_log.exception("book on you tick failed")
    try:
        from services.rookie_tournament import tick as rookie_tick

        rookie_tick(session)
    except Exception:
        _swallowed_log.exception("rookie tournament tick failed")
    try:
        from services.club_sale import tick as sale_tick

        sale_tick(session)
    except Exception:
        _swallowed_log.exception("club sale tick failed")
    try:
        from services.naming_rights import tick as naming_tick

        naming_tick(session)
    except Exception:
        _swallowed_log.exception("naming tick failed")
    try:
        from services.allstar import tick as star_tick

        star_tick(session)
    except Exception:
        _swallowed_log.exception("all-star tick failed")
    try:
        from services.tv_panel import tick as panel_tick

        panel_tick(session)
    except Exception:
        _swallowed_log.exception("tv panel tick failed")
    try:
        from services.war_room import tick as war_tick

        war_tick(session)
        from services.draft_night import tick as night_tick

        night_tick(session)
    except Exception:
        _swallowed_log.exception("war room tick failed")
    try:
        from services.draft_rumours import tick as rumour_tick

        rumour_tick(session)
    except Exception:
        _swallowed_log.exception("rumour tick failed")
    try:
        from services.rival_gm import tick as rival_tick

        rival_tick(session)
    except Exception:
        _swallowed_log.exception("rival tick failed")
    try:
        from services.roster_compliance import watch_user_org

        watch_user_org(session, "offseason")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.team_identity_service import refresh_team_identities as _rti

        _rti(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    from services.franchise_sim import invalidate_session_payload_caches
    if str(getattr(session, "phase", "") or "") not in ("regular", "preseason", "playoff_ready", "playoffs"):
        # Year-end aging belongs after the Cup; a continue fired during the
        # playoffs used to age every roster before round one.
        try:
            run_year_end_progression_once(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    _sync_phase_fields(session)
    _refresh_cap_books(session)
    client_stage = str(from_stage or "").strip().lower()

    # Playoff hub "Continue to Awards" used to call this while phase was still
    # "playoffs" (Cup decided in live state, finish/awards not yet committed).
    # Awards only come after the Cup is decided in the live bracket. Continue used
    # to instant-sim the whole postseason (no seeding, no sim-speed menu) whenever
    # it fired before the Final (e.g. a stale "Cup complete" screen in year two).
    if str(session.phase) in ("playoffs", "playoff_ready"):
        from services.franchise_playoffs import current_season_playoff_live, finish_live_playoffs

        live = current_season_playoff_live(session)
        cup_decided = isinstance(live, dict) and live.get("started") and (
            live.get("completed") or live.get("champion_id")
        )
        if not cup_decided:
            return {
                "status": str(session.phase),
                "season_phase": str(getattr(session, "season_phase", session.phase) or session.phase),
                "blocked": True,
                "reason": "The Stanley Cup playoffs aren't finished. Play them out from the playoff bracket first.",
                "next_important_event": str(getattr(session, "next_important_event", "") or ""),
            }
        finish_live_playoffs(session)
        _sync_phase_fields(session)
        try:
            run_year_end_progression_once(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    # First continue after the Cup must always land on Awards Night — even when
    # awards were computed at Cup finish. A separate continue (from_stage awards)
    # advances to retirements; never skip the ceremony in one API call.
    if str(session.phase) == "post_cup":
        session.phase = "offseason"
        session.season_phase = "offseason"
        session.offseason_stage = "awards"
        session.next_important_event = "awards"
        result = _enter_awards_stage(session)
        invalidate_session_payload_caches(session, "offseason_awards")
        return {
            **result,
            "status": "offseason",
            "season_phase": "offseason",
            "offseason_stage": "awards",
            "next_important_event": "awards",
        }

    if str(session.phase) != "offseason":
        raise ValueError(f"Cannot continue offseason from phase {session.phase!r}")

    current = str(getattr(session, "offseason_stage", "") or "awards")
    if current not in OFFSEASON_STAGES:
        current = "awards"
        session.offseason_stage = current

    # Client still on Awards / post_cup, but server already processed Final Skate.
    # Do not treat a missing from_stage as awards — that deadlocks automated continue.
    if (
        client_stage in ("awards", "post_cup")
        and current == "retirements"
        and bool(getattr(session, "retirements_processed", False))
        and isinstance(getattr(session, "retirements_payload", None), dict)
    ):
        session.next_important_event = STAGE_NEXT_EVENT.get("retirements", "retirements")
        invalidate_session_payload_caches(session, "offseason_retirements")
        return {
            "retirements": session.retirements_payload,
            "status": "offseason",
            "season_phase": "offseason",
            "offseason_stage": "retirements",
            "next_important_event": session.next_important_event,
            "replayed": True,
        }

    # A second Continue (double-click, or a retry while the client still shows
    # the previous desk) must not skip the stage the player has not seen yet.
    # Prospect Rights → Re-Sign was landing on the Free Agency wire that way.
    client_idx = OFFSEASON_STAGES.index(client_stage) if client_stage in OFFSEASON_STAGES else -1
    current_idx = OFFSEASON_STAGES.index(current) if current in OFFSEASON_STAGES else -1
    if client_idx >= 0 and current_idx >= 0 and client_idx < current_idx:
        _ensure_offseason_stage_hydrated(session)
        session.next_important_event = STAGE_NEXT_EVENT.get(current, current)
        invalidate_session_payload_caches(session, f"offseason_replay_{current}")
        return {
            "status": "offseason",
            "season_phase": "offseason",
            "offseason_stage": current,
            "next_important_event": session.next_important_event,
            "replayed": True,
        }

    idx = OFFSEASON_STAGES.index(current)
    result: Dict[str, Any] = {}

    if current == "free_agency" and not session.next_season_generated:
        _ensure_offseason_stage_hydrated(session)
        session.offseason_stage = "free_agency"
        session.next_important_event = "generate_next_season"
        invalidate_session_payload_caches(session, "free_agency_generate")
        return {
            **result,
            "status": "offseason",
            "season_phase": "offseason",
            "offseason_stage": "free_agency",
            "next_important_event": "generate_next_season",
            "needs_generate_next_season": True,
        }

    if current == "next_season_reveal":
        result = _finalize_next_season_reveal(session)
        session.phase = "preseason"
        session.season_phase = "preseason"
        session.offseason_stage = None
        session.next_important_event = "preseason_start"
        invalidate_session_payload_caches(session, "preseason")
        return {
            **result,
            "status": "preseason",
            "season_phase": "preseason",
            "offseason_stage": None,
            "next_important_event": "preseason_start",
        }

    if current == "board_of_governors":
        # Undecided proposals are put to the Board with the user abstaining.
        from services.league_governance import finalize_board_meeting

        finalize_board_meeting(session)

    if current == "draft_combine" and not getattr(session, "draft_combine_done", False):
        raise ValueError("Complete the Draft Combine before continuing offseason")

    if current == "awards":
        from services.gm_career import must_choose

        if must_choose(session):
            raise ValueError(must_choose(session))
        _legacy_stage(session, "awards")
        try:
            session.awards_published_through = int(
                getattr(session, "season_calendar_year", 0) or 0
            )
            from services.sim_history import append_sim_history

            append_sim_history(
                session,
                "awards",
                f"Awards published for {session.awards_published_through}",
                season_year=session.awards_published_through,
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    if current == "retirements":
        waiting = [
            d for d in list(getattr(session, "pending_decisions", None) or [])
            if isinstance(d, dict) and str(d.get("kind") or d.get("type") or "") == "retirement_decision"
        ]
        if waiting:
            name = str(waiting[0].get("player_name") or (waiting[0].get("meta") or {}).get("player_name") or "your veteran")
            raise ValueError(f"Talk to {name} about his future before leaving the retirements screen.")
        _legacy_stage(session, "retirements")

    if current == "draft" and not session.draft_completed:
        raise ValueError("Complete the Entry Draft before continuing offseason")

    if current == "draft" and session.draft_completed:
        _legacy_stage(session, "draft")

    if current == "re_sign":
        # Exclusive window is optional negotiating time — opening FA ends it.
        resign = session.resign_payload if isinstance(session.resign_payload, dict) else {}
        if resign.get("can_continue") is False and list(resign.get("blocking_decisions") or []):
            raise ValueError(
                list(resign.get("blocking_reasons") or ["Resolve required RFA decisions before Free Agency"])[0]
            )
        # Leaving the re-sign desk — archive outcomes so Free Agency starts clean.
        clear_resign_phase_state(session)

    if idx + 1 < len(OFFSEASON_STAGES):
        next_stage = OFFSEASON_STAGES[idx + 1]
        if next_stage == "draft_review":
            # Draft Haul Review was removed: the draft goes straight to Prospect Rights.
            _mark_stage_completed(session, current)
            _mark_stage_entered(session, "draft_review")
            current = "draft_review"
            next_stage = "prospect_rights"
        _mark_stage_completed(session, current)
        session.offseason_stage = next_stage
        from services.contract_economy import set_transaction_clock

        set_transaction_clock(session)
        _mark_stage_entered(session, next_stage)
        result = _stage_handler(session, next_stage)
        try:
            from services.coaching_staff import on_offseason_stage as _coach_stage

            _coach_stage(session, next_stage)
        except Exception:
            _swallowed_log.exception("coaching offseason step failed")
        try:
            from services.gm_career import on_offseason_stage as _job_stage

            _job_stage(session, next_stage)
        except Exception:
            _swallowed_log.exception("GM job review failed")
        try:
            from services.exit_meetings import on_stage as _exit_stage

            _exit_stage(session, next_stage)
        except Exception:
            _swallowed_log.exception("exit meetings failed")
        try:
            from services.season_film import on_offseason_stage as _film_stage

            _film_stage(session, next_stage)
        except Exception:
            _swallowed_log.exception("season film step failed")
        try:
            from services.agent_desk import _popup as _agent_popup
            from services.contract_economy import set_market_heat

            _heat = set_market_heat(session)
            if _heat > 1.0:
                _agent_popup(session, f"heat:{getattr(session, 'season_calendar_year', 0)}", f"Players ask {round((_heat - 1) * 100)}% more this summer",
                             "Clubs have far more cap room than usual, and every agent knows it. Good players cost more until next summer.")
        except Exception:
            _swallowed_log.exception("market heat failed")
        if next_stage == "free_agency":
            try:
                from services.agent_desk import on_free_agency

                on_free_agency(session)
            except Exception:
                _swallowed_log.exception("agent pairs failed")
    else:
        _mark_stage_completed(session, current)
        session.phase = "preseason"
        session.season_phase = "preseason"
        session.offseason_stage = None
        session.next_important_event = "preseason_start"
        invalidate_session_payload_caches(session, "preseason")
        return {
            **result,
            "status": "preseason",
            "season_phase": "preseason",
            "offseason_stage": None,
            "next_important_event": "preseason_start",
        }

    session.next_important_event = STAGE_NEXT_EVENT.get(next_stage, next_stage)
    invalidate_session_payload_caches(session, f"offseason_{next_stage}")
    return {
        **result,
        "status": "offseason",
        "season_phase": "offseason",
        "offseason_stage": next_stage,
        "next_important_event": session.next_important_event,
    }


def _fa_desk_cache_key(session: FranchiseSession) -> tuple:
    return (
        int(getattr(session, "fa_market_day", 0) or 0),
        bool(getattr(session, "free_agency_open", False)),
        int(getattr(session, "_stats_revision", 0) or 0),
        str(getattr(session, "offseason_stage", "") or ""),
        str(getattr(session, "phase", "") or ""),
        int(getattr(session, "calendar_cursor", 0) or 0),
    )


def _get_fa_desk_cache(session: FranchiseSession) -> Optional[Dict[str, Any]]:
    cached = getattr(session, "_cached_fa_desk", None)
    if not isinstance(cached, dict):
        return None
    if cached.get("key") != _fa_desk_cache_key(session):
        return None
    payload = cached.get("payload")
    return dict(payload) if isinstance(payload, dict) else None


def _set_fa_desk_cache(session: FranchiseSession, payload: Dict[str, Any]) -> None:
    try:
        session._cached_fa_desk = {
            "key": _fa_desk_cache_key(session),
            "payload": dict(payload) if isinstance(payload, dict) else payload,
        }
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


from services.foreground import one_at_a_time as _one_at_a_time


# The page asks for the desk several times at once on opening day: only the first may open the market.
@_one_at_a_time
def build_free_agency_desk(session: FranchiseSession, *, open_market: bool = False) -> Dict[str, Any]:
    """Free Agency Wire payload (see ``_build_free_agency_desk_impl``). Rosters and team books
    don't change while the desk is assembled, so both are computed once per club."""
    from services.contract_economy import active_roster_scope

    # Refresh thin in-season pools before serving a cached desk.
    try:
        phase = str(getattr(session, "phase", "") or "").lower()
        stage = str(getattr(session, "offseason_stage", "") or "")
        awaiting_july1 = (
            not bool(getattr(session, "free_agency_open", False))
            and phase == "offseason"
            and stage in ("re_sign", "salary_cap", "draft", "draft_combine", "awards", "retirements", "board_of_governors")
        )
        if not awaiting_july1:
            league = getattr(getattr(session, "sim", None), "league", None)
            rng = getattr(getattr(session, "sim", None), "rng", None)
            if league is not None and rng is not None:
                from app.sim_engine.league_hierarchy_bootstrap import ensure_domestic_fa_pool

                if int(ensure_domestic_fa_pool(league, rng) or 0) > 0:
                    session._cached_fa_desk = None
                    session._cached_contract_office_payload = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    if not open_market:
        hit = _get_fa_desk_cache(session)
        if hit is not None:
            return hit

    with active_roster_scope():
        result = _build_free_agency_desk_impl(session, open_market=open_market)
    if isinstance(result, dict) and result.get("ok") is not False:
        _set_fa_desk_cache(session, result)
    return result


def _assemble_fa_wire_payload(
    session: FranchiseSession,
    *,
    light: bool = True,
    refresh_pricing: bool = False,
    sync_caps: bool = False,
) -> Dict[str, Any]:
    """Build Wire rows from the contract office + market book without re-opening FA."""
    from services.contract_economy import get_cached_contract_office, sync_all_team_cap_fields
    from services.fa_market_engine import (
        annotate_fa_rows_with_decisions,
        ensure_fa_market_book,
    )

    if sync_caps:
        try:
            league = getattr(getattr(session, "sim", None), "league", None)
            sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
            if league is not None:
                sync_all_team_cap_fields(league, getattr(session, "sim", None), season_year=sy)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    # Top up domestic depth (juniors / AHL / ECHL) before the Wire reads the office cache.
    try:
        phase = str(getattr(session, "phase", "") or "").lower()
        stage = str(getattr(session, "offseason_stage", "") or "")
        awaiting_july1 = (
            not bool(getattr(session, "free_agency_open", False))
            and phase == "offseason"
            and stage in ("re_sign", "salary_cap", "draft", "draft_combine", "awards", "retirements", "board_of_governors")
        )
        if not awaiting_july1:
            league = getattr(getattr(session, "sim", None), "league", None)
            rng = getattr(getattr(session, "sim", None), "rng", None)
            if league is not None and rng is not None:
                from app.sim_engine.league_hierarchy_bootstrap import ensure_domestic_fa_pool

                added = int(ensure_domestic_fa_pool(league, rng) or 0)
                if added > 0:
                    try:
                        session._cached_contract_office_payload = None
                    except Exception:
                        pass
                    try:
                        session._cached_fa_desk = None
                    except Exception:
                        pass
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    ensure_fa_market_book(session, refresh_pricing=bool(refresh_pricing))
    office = get_cached_contract_office(session)
    fa_list = annotate_fa_rows_with_decisions(
        session,
        list(office.get("free_agents") or office.get("freeAgents") or []),
        light=light,
    )
    overseas_list = annotate_fa_rows_with_decisions(
        session,
        list(office.get("overseas_free_agents") or []),
        light=light,
    )
    session.free_agents_payload = fa_list
    bonus = team_signing_bonus_eligibility(session)
    cap = office.get("cap_snapshot") or {}
    needs = (office.get("team") or {}).get("needs") or {}
    summary = office.get("summary") or {}
    top = sorted(fa_list, key=lambda r: -float(r.get("ovr") or r.get("overall") or 0))[:24]
    cpu = getattr(session, "cpu_fa_signings", None) or {}
    recent = list(cpu.get("signings") or [])[-12:]
    book = getattr(session, "fa_market_book", None) or {}
    book_log = list(book.get("log") or [])[-20:]
    news = []
    for s in recent[-8:]:
        club = s.get("team_name") or s.get("team_abbrev") or "A club"
        news.append({
            "kind": "signing",
            "text": (
                f"{club} signs "
                f"{s.get('name') or s.get('player_id') or 'a free agent'} · "
                f"{s.get('aav_m')}M × {s.get('years')}y"
            ),
        })
    for entry in book_log[-8:]:
        if isinstance(entry, dict) and entry.get("text"):
            news.append({"kind": entry.get("kind") or "market", "text": entry.get("text")})
        elif isinstance(entry, str):
            news.append({"kind": "market", "text": entry})

    day = int(getattr(session, "fa_market_day", 0) or book.get("day") or 0)
    phase = str(getattr(session, "phase", "") or "").lower()
    stage = str(getattr(session, "offseason_stage", "") or "")
    awaiting_july1 = (
        not bool(session.free_agency_open)
        and phase == "offseason"
        and stage in ("re_sign", "salary_cap", "draft", "draft_combine", "awards", "retirements", "board_of_governors")
    )
    if session.free_agency_open:
        if day <= 1:
            mphase = "opening_day"
        elif day <= 3:
            mphase = "initial_rush"
        elif day <= 7:
            mphase = "first_week"
        elif day <= 14:
            mphase = "secondary_market"
        elif day <= 30:
            mphase = "late_summer"
        else:
            mphase = "camp_tryout_market"
        phase_label = {
            "opening_day": "Opening Day",
            "initial_rush": "Initial Rush",
            "first_week": "First Week",
            "secondary_market": "Secondary Market",
            "late_summer": "Late Summer",
            "camp_tryout_market": "Camp / Tryout Market",
        }.get(mphase, mphase)
        market_status = "open"
    elif awaiting_july1:
        mphase = "awaiting_open"
        phase_label = "Open Free Agency from Re-Sign to populate the July 1 board"
        market_status = "awaiting_open"
    else:
        mphase = "in_season"
        phase_label = "Free Agency Board"
        market_status = "in_season"

    decisions = (getattr(session, "_last_fa_market_tick", None) or {}).get("decision_snapshot")
    if not decisions and session.free_agency_open:
        try:
            from services.fa_market_engine import _decision_snapshot

            decisions = _decision_snapshot(book)
        except Exception:
            decisions = None

    market = {
        "version": STAGE_PAYLOAD_VERSION["free_agency"],
        "market_status": market_status,
        "wave": int(getattr(session, "cpu_fa_wave", 0) or 0),
        "fa_market_day": day,
        "market_phase": mphase,
        "market_phase_label": phase_label,
        "empty_reason": (
            "July 1 free agents are still under exclusive negotiating / pending expiry. "
            "Use Open Free Agency on the Re-Sign desk to open the market."
            if awaiting_july1 and not fa_list
            else None
        ),
        "available_count": len(fa_list),
        "major_available": top,
        "free_agents": fa_list,
        "overseas_free_agents": overseas_list,
        "market_news": _dedupe_news(news)[-16:],
        "cap_space_m": float(cap.get("usable_cap_space_m") or cap.get("cap_space_m") or 0),
        "cap_snapshot": cap,
        "contract_slots": office.get("contract_slots") or {},
        "needs": needs,
        "pending_rfa_count": summary.get("rfaCount") or 0,
        "signing_bonus": bonus,
        "recent_league_signings": recent,
        "cpu_signings_count": len(list(cpu.get("signings") or [])),
        "decision_snapshot": decisions,
        "offer_sheets": _offer_sheet_payload(session) if session.free_agency_open else {},
        "own_rfas": _own_rfa_rows(session) if session.free_agency_open else [],
        "stage_status": "ready",
        "can_continue": True,
        "standalone": True,
        "available_actions": [
            "advance_fa_day",
            "open_cap_ledger_fa",
            "back_to_hub",
        ],
    }
    session.free_agency_market_payload = market
    return {
        "ok": True,
        "free_agents": fa_list,
        "free_agency_market": market,
        "office": office,
    }


def _build_free_agency_desk_impl(session: FranchiseSession, *, open_market: bool = False) -> Dict[str, Any]:
    """Build the Free Agency Wire payload for any season phase.

    Does not change ``offseason_stage``. Used by the Hub / standalone Free Agency
    screen so regular-season and playoff access share the offseason Wire UI.
    """
    phase = str(getattr(session, "phase", "") or "").lower()
    stage = str(getattr(session, "offseason_stage", "") or "")
    already_open = bool(getattr(session, "free_agency_open", False))
    should_open = (
        bool(open_market)
        or already_open
        or (phase == "offseason" and stage == "free_agency")
    )
    if should_open and phase == "offseason":
        # First open / forced open runs the full July 1 path. Repeat Wire GETs use the
        # light assembler (cached office + light annotate) so the screen is not a
        # multi-second rebuild every click.
        if already_open and not open_market:
            return _assemble_fa_wire_payload(session, light=True, refresh_pricing=False, sync_caps=False)
        return _open_free_agency(session, force=bool(open_market) or stage == "free_agency")

    return _assemble_fa_wire_payload(
        session,
        light=True,
        refresh_pricing=False,
        sync_caps=False,
    )


def _restore_user_resign_exclusivity(session: FranchiseSession) -> int:
    """Put the user's still-unsigned former players back on the exclusive re-sign desk.

    Opening Free Agency clears exclusivity. Stepping back from the wire has to
    restore it, or those NHL players stay on the open market with no home desk.
    """
    user_tid = str(getattr(session, "user_team_id", "") or "")
    league = getattr(getattr(session, "sim", None), "league", None)
    session.free_agency_open = False
    session.own_fa_window_active = True
    if int(getattr(session, "own_fa_window_day", 0) or 0) >= OWN_FA_MORATORIUM_DAYS:
        session.own_fa_window_day = 0
    if not user_tid or league is None:
        return 0
    restored = 0
    for pool_attr in ("free_agents", "overseas_free_agents"):
        for player in list(getattr(league, pool_attr, None) or []):
            if getattr(player, "retired", False):
                continue
            from_tid = str(
                getattr(player, "ufa_from_team_id", None)
                or getattr(player, "previous_nhl_team_id", None)
                or ""
            )
            if from_tid != user_tid:
                continue
            try:
                setattr(player, "ufa_exclusive", True)
                restored += 1
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    return restored


def reopen_offseason_stage(session: FranchiseSession, stage: str) -> Dict[str, Any]:
    """Step back to an earlier offseason desk (e.g. return to Free Agency)."""
    from services.franchise_sim import invalidate_session_payload_caches

    _sync_phase_fields(session)
    if str(session.phase) != "offseason":
        raise ValueError("That step is only open in the offseason.")

    target = str(stage or "").strip().lower()
    current = str(getattr(session, "offseason_stage", "") or "")
    if target not in OFFSEASON_STAGES:
        raise ValueError(f"Unknown offseason stage {target!r}")

    allowed = {
        ("next_season_reveal", "free_agency"),
        ("next_season_reveal", "re_sign"),
        ("free_agency", "re_sign"),
    }
    # Reopening the desk you're already at (a double click) is just a refresh.
    if (current, target) not in allowed and not (current == target and target in ("free_agency", "re_sign")):
        raise ValueError("You can't go back to that step from here.")

    completed = [
        s
        for s in list(getattr(session, "offseason_completed_stages", None) or [])
        if s not in OFFSEASON_STAGES[OFFSEASON_STAGES.index(target) :]
    ]
    session.offseason_completed_stages = completed
    session.offseason_stage = target
    session.next_important_event = STAGE_NEXT_EVENT.get(target, target)
    _mark_stage_entered(session, target)

    if target == "free_agency":
        session.free_agency_open = True
        # Force rebuild so stale empty boards (version stamped, 0 agents) refill.
        existing = getattr(session, "free_agency_market_payload", None)
        empty = (
            not isinstance(existing, dict)
            or int(existing.get("available_count") or 0) <= 0
            or not list(existing.get("free_agents") or [])
        )
        result = _open_free_agency(session, force=bool(empty))
        market = result.get("free_agency_market") or getattr(session, "free_agency_market_payload", None) or {}
        invalidate_session_payload_caches(session, "offseason_reopen_free_agency")
        return {
            "ok": True,
            "status": "offseason",
            "season_phase": "offseason",
            "offseason_stage": "free_agency",
            "next_important_event": session.next_important_event,
            "free_agency_market": market,
            "reopened_from": current,
        }

    if target == "re_sign":
        if current == "free_agency":
            _restore_user_resign_exclusivity(session)
        result = _prepare_resign_payload(session, force=True)
        invalidate_session_payload_caches(session, "offseason_reopen_re_sign")
        return {
            "ok": True,
            "status": "offseason",
            "season_phase": "offseason",
            "offseason_stage": "re_sign",
            "next_important_event": session.next_important_event,
            "re_sign": result.get("re_sign") or result.get("contracts"),
            "reopened_from": current,
        }

    invalidate_session_payload_caches(session, f"offseason_reopen_{target}")
    return {
        "ok": True,
        "status": "offseason",
        "season_phase": "offseason",
        "offseason_stage": target,
        "next_important_event": session.next_important_event,
        "reopened_from": current,
    }


def _enrich_awards_headshots(session: FranchiseSession, payload: Any) -> None:
    """Attach headshot identity (NHL id / NHL headshot URL / generated portrait seed)
    plus team abbreviation to every award winner/finalist/evidence row, in place."""
    if not isinstance(payload, dict) or not payload:
        return
    try:
        from app.sim_engine.generation.player_headshots import merge_headshot_into_row
        from services.season_carryover import _players_by_id
    except Exception:
        return
    players = _players_by_id(session)
    team_by_id = getattr(session, "team_by_id", None) or {}

    def _abbr(tid: Any) -> str:
        t = team_by_id.get(str(tid)) if tid not in (None, "") else None
        return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or "") if t is not None else ""

    def walk(node: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(node, dict):
            pid = node.get("player_id") or node.get("winner_player_id") or (
                node.get("entity_id") if str(node.get("entity_id") or "").startswith("PLAYER") else None
            )
            if node.get("player_id") is None and node.get("winner_player_id"):
                pid = None  # award-level row: winner fields are flattened, enrich nested rows only
            p = players.get(str(pid)) if pid else None
            if p is not None and not node.get("headshot_id"):
                try:
                    merged = merge_headshot_into_row(node, p)
                    # merge_headshot_into_row returns a copy; write the fields back.
                    for k, v in merged.items():
                        if v not in (None, "") and node.get(k) in (None, ""):
                            node[k] = v
                    nhl_id = merged.get("nhl_player_id")
                    if nhl_id and not node.get("nhl_id"):
                        node["nhl_id"] = nhl_id
                    if getattr(p, "real_nhl_import", False):
                        node["real_nhl_import"] = True
                    sweater = getattr(p, "sweater_number", None) or getattr(p, "jersey_number", None)
                    if sweater and not node.get("jersey_number"):
                        node["jersey_number"] = sweater
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            if node.get("team_id") and not node.get("team_abbr"):
                ab = _abbr(node.get("team_id"))
                if ab:
                    node["team_abbr"] = ab
            for v in node.values():
                if isinstance(v, (dict, list)):
                    walk(v, depth + 1)
        elif isinstance(node, list):
            for v in node:
                walk(v, depth + 1)

    walk(payload)


def _enter_awards_stage(session: FranchiseSession) -> Dict[str, Any]:
    _ensure_franchise_awards_computed(session)
    _enrich_awards_headshots(session, session.awards_payload or {})
    _legacy_stage(session, "awards")
    return {"awards": slim_awards_payload_for_client(session.awards_payload or {})}


def _process_retirements(session: FranchiseSession) -> Dict[str, Any]:
    from services.franchise_retirement import run_franchise_retirement_pass
    from services.json_safe import json_safe

    payload = run_franchise_retirement_pass(session)
    session.retirements_payload = json_safe(payload)
    return {"retirements": session.retirements_payload}


def _board_payload_for_state(session: FranchiseSession, stage: Any) -> Optional[Dict[str, Any]]:
    """Only ship the Board payload while that stage is on screen (it is not tiny)."""
    if str(stage or "") != "board_of_governors":
        return None
    try:
        from services.json_safe import json_safe
        from services.league_governance import build_governance_payload

        return json_safe(build_governance_payload(session))
    except Exception:
        return None


def _open_board_of_governors(session: FranchiseSession) -> Dict[str, Any]:
    """Annual Board of Governors meeting (league_governance)."""
    from services.json_safe import json_safe
    from services.league_governance import open_board_meeting

    payload = open_board_meeting(session)
    return {"board_of_governors": json_safe(payload)}


def _tick_league_contracts(session: FranchiseSession) -> Dict[str, Any]:
    from services.contract_economy import handle_player_contract_expiry
    from services.franchise_sim import _serialize_player_row

    # One tick per offseason salary-cap stage. Re-entry must not decrement twice.
    if bool(getattr(session, "contracts_ticked", False)):
        return {
            "expired_ufas": [],
            "expired_rfas": [],
            "skipped": True,
            "reason": "contracts_already_ticked",
        }

    sim = session.sim
    league = getattr(sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)

    # Evaluate ELC slides before year burn / expiry.
    slide_result = {}
    try:
        from services.elc_offer_engine import process_elc_slides

        slide_result = process_elc_slides(session, season_year)
    except Exception:
        slide_result = {}

    teams = list(getattr(league, "teams", None) or [])
    expired_ufas: List[Dict[str, Any]] = []
    expired_rfas: List[Dict[str, Any]] = []

    # Affiliate SPCs count against the 50-contract limit, so their years must burn
    # on the same tick as the NHL list or they never expire.
    for team in teams:
        for attr in ("roster", "ahl_roster", "echl_roster"):
            roster = list(getattr(team, attr, None) or [])
            if not roster:
                continue
            kept = []
            for p in roster:
                if getattr(p, "retired", False):
                    continue
                outcome = handle_player_contract_expiry(
                    p, team, league, season_year, defer_july1_ufa=True
                )
                if outcome != "kept":
                    c = getattr(p, "contract", None)
                    rights = str(getattr(c, "rights_status", getattr(p, "rights_status", "UFA")) or "UFA").upper()
                    row = _serialize_player_row(p, include_ratings=True, session=session, _team=team)
                    # Cap report filters the user's own expiring players by club.
                    row.setdefault("team_id", str(getattr(team, "id", "") or getattr(team, "team_id", "") or ""))
                    if outcome == "rfa_rights" or "RFA" in rights:
                        expired_rfas.append(row)
                    else:
                        expired_ufas.append(row)
                    continue
                kept.append(p)
            setattr(team, attr, kept)
        team._contract_year_burned = True

    # Refresh every club's cached cap mirrors (team.cap_space / total_cap_hit /
    # cap_snapshot) now that rosters changed — not just the user's team — so
    # any downstream read of those mirrored fields reflects freed-up space
    # immediately instead of a stale pre-expiry snapshot.
    try:
        from services.contract_economy import sync_team_cap_fields

        for team in teams:
            try:
                sync_team_cap_fields(team, league, sim, season_year=season_year)
            except Exception:
                continue
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    session.contracts_ticked = True
    return {
        "expired_ufas": expired_ufas,
        "expired_rfas": expired_rfas,
        "elc_slides": slide_result,
    }


_CAP_REPORT_HEADSHOT_KEYS = ("headshot", "avatar", "portrait", "photo", "nhl_player_id", "skin", "hair", "face")


def _cap_pos_group(pos: str) -> str:
    p = str(pos or "").upper()
    if p.startswith("G"):
        return "G"
    if p in ("D", "LD", "RD") or p.startswith("D"):
        return "D"
    return "F"


def _cap_record_items(records: Any) -> List[Dict[str, Any]]:
    """Best-effort list of named dead-money records (retained / buyout / other)."""
    out: List[Dict[str, Any]] = []
    items: List[Any] = []
    if isinstance(records, dict):
        items = [v for v in records.values() if isinstance(v, dict)]
    elif isinstance(records, (list, tuple)):
        items = [v for v in records if isinstance(v, dict)]
    for it in items:
        try:
            rem = it.get("seasons_remaining", it.get("remaining_seasons"))
            if rem is not None and int(rem) <= 0:
                continue
        except (TypeError, ValueError):
            pass
        amt = it.get("amount_m", it.get("cap_hit_m", it.get("annual_penalty_m", it.get("amount", it.get("value")))))
        try:
            amt_f = float(amt or 0)
        except (TypeError, ValueError):
            continue
        if amt_f > 250:
            amt_f = amt_f / 1_000_000.0
        if amt_f <= 0:
            continue
        name = str(it.get("player_name") or it.get("name") or it.get("player") or "").strip()
        other = str(it.get("to_team") or it.get("team_abbrev") or it.get("acquiring_team") or it.get("team") or "").strip()
        rem_out = it.get("seasons_remaining", it.get("remaining_seasons", it.get("years_remaining")))
        out.append({
            "name": name or "Unnamed obligation",
            "amount": round(amt_f, 3),
            "seasons_remaining": rem_out,
            "season": str(it.get("season") or ""),
            "detail": other,
        })
    out.sort(key=lambda r: -float(r.get("amount") or 0))
    return out[:12]


def _build_cap_report_details(
    session: FranchiseSession,
    *,
    user_team: Any,
    league: Any,
    user_snap: Dict[str, Any],
    cap_row: Dict[str, Any],
    tick: Dict[str, Any],
    cap_kw: Dict[str, Any],
    season_year: int,
) -> Dict[str, Any]:
    """Front-office detail for the offseason cap report: full contract table, positional
    split, future commitments, expiring classes, league cap-space table, cap history."""
    from app.sim_engine.economy.cap_engine import (
        calculate_team_cap_snapshot,
        nhl_lower_limit_millions,
        nhl_minimum_salary_millions,
        nhl_upper_limit_millions,
    )
    from services.contract_economy import _org_contract_players, build_contract_row
    from services.franchise_sim import _display_team, _franchise_team_abbrev

    sy = int(season_year)
    next_y = sy + 1  # the season this cap applies to
    cap_now = float(cap_row.get("upperLimit", cap_row.get("current_cap", 0)) or 0) or float(
        user_snap.get("upperLimit", 0) or 0
    )
    out: Dict[str, Any] = {}

    # --- Contract table ---------------------------------------------------------
    contracts: List[Dict[str, Any]] = []
    if user_team is not None:
        for level, p in _org_contract_players(user_team):
            try:
                r = build_contract_row(p, user_team, sy, league)
            except Exception:
                continue
            ctype = str(r.get("contractType") or "").upper()
            cap_hit = float(r.get("cap_hit_m") or 0)
            ext = r.get("extension_estimate") or {}
            row = {
                "player_id": r.get("player_id"),
                "id": r.get("player_id"),
                "name": r.get("name"),
                "position": r.get("position"),
                "pos_group": _cap_pos_group(r.get("position")),
                "age": r.get("age"),
                "ovr": r.get("overall"),
                "potential": r.get("potential"),
                "level": level,
                "cap_hit": round(cap_hit, 3),
                "cap_pct": round(cap_hit / cap_now * 100.0, 2) if cap_now > 0 else None,
                "years_remaining": int(r.get("years_remaining") or 0),
                "expiry_year": r.get("expiry_year"),
                "rights": str(r.get("rights_status") or "").upper(),
                "clause": r.get("clause_label") if r.get("clause_label") not in (None, "None") else "",
                "contract_type": ctype,
                "two_way": bool(r.get("two_way")),
                "entry_level": bool(r.get("entry_level")),
                "pending_july1": bool(r.get("pending_july1_expiry")),
                "contract_status": r.get("contract_status"),
                "extension_signed": bool(r.get("extension_signed")),
                "extension_aav": r.get("extension_aav_m"),
                "extension_years": r.get("extension_years"),
                "est_aav": ext.get("likelyAav"),
                "est_term": ext.get("likelyTerm"),
                "value_label": r.get("contract_value_score"),
            }
            for k, v in r.items():
                if any(tok in k for tok in _CAP_REPORT_HEADSHOT_KEYS) and k not in row:
                    row[k] = v
            contracts.append(row)
    contracts.sort(key=lambda r: (-float(r.get("cap_hit") or 0), -float(r.get("ovr") or 0)))
    out["contracts"] = contracts

    # --- Positional split (NHL cap hits that stay on next season's books) ---------
    on_books = [
        r for r in contracts
        if r.get("level") == "NHL" and float(r.get("cap_hit") or 0) > 0
        and not r.get("pending_july1") and int(r.get("years_remaining") or 0) > 0
    ]
    by_pos: Dict[str, Dict[str, Any]] = {}
    for g in ("F", "D", "G"):
        rows_g = [r for r in on_books if r["pos_group"] == g]
        total_g = sum(float(r["cap_hit"]) for r in rows_g)
        by_pos[g] = {
            "group": g,
            "total": round(total_g, 3),
            "count": len(rows_g),
            "avg": round(total_g / len(rows_g), 3) if rows_g else 0.0,
            "cap_pct": round(total_g / cap_now * 100.0, 1) if cap_now > 0 else None,
            "top": rows_g[0]["name"] if rows_g else "",
        }
    out["by_position"] = [by_pos["F"], by_pos["D"], by_pos["G"]]

    # --- Future commitments (contracts only) ------------------------------------
    commitments: List[Dict[str, Any]] = []
    for k in range(0, 5):
        yr = next_y + k
        rows_k = [r for r in on_books if int(r.get("years_remaining") or 0) >= k + 1]
        # A signed extension replaces the expiring deal from the season after it ends.
        ext_rows = [
            r for r in contracts
            if r.get("extension_signed") and r.get("extension_aav")
            and int(r.get("years_remaining") or 0) < k + 1
            and int(r.get("years_remaining") or 0) + int(r.get("extension_years") or 0) >= k + 1
        ]
        total_k = sum(float(r["cap_hit"]) for r in rows_k) + sum(float(r["extension_aav"] or 0) for r in ext_rows)
        try:
            cap_k = float(nhl_upper_limit_millions(yr, league))
        except Exception:
            cap_k = cap_now
        commitments.append({
            "season": f"{yr}-{(yr + 1) % 100:02d}",
            "start_year": yr,
            "committed": round(total_k, 3),
            "players": len(rows_k) + len(ext_rows),
            "cap": round(cap_k, 3),
            "space": round(cap_k - total_k, 3),
            "projected_cap": yr > next_y,
        })
    out["commitments"] = commitments

    # --- Expiring classes ---------------------------------------------------------
    user_ids = {str(session.user_team_id or "")}
    if user_team is not None:
        user_ids.add(str(getattr(user_team, "id", "") or ""))
        user_ids.add(str(getattr(user_team, "team_id", "") or ""))
    user_ids.discard("")
    expiring_now: List[Dict[str, Any]] = [
        dict(r, source="pending_ufa") for r in contracts if r.get("pending_july1") or int(r.get("years_remaining") or 0) <= 0
    ]
    try:
        from services.contract_economy import compute_market_value_from_row
    except Exception:
        compute_market_value_from_row = None  # type: ignore[assignment]
    for bucket, rights in (("expired_rfas", "RFA"), ("expired_ufas", "UFA")):
        for t in list(tick.get(bucket) or []):
            if str(t.get("team_id") or "") not in user_ids:
                continue
            est = None
            if compute_market_value_from_row is not None:
                try:
                    est = round(float(compute_market_value_from_row(t, league)), 3)
                except Exception:
                    est = None
            prev = (t.get("contract") or {}).get("cap_hit") if isinstance(t.get("contract"), dict) else None
            row = {
                "player_id": t.get("player_id"),
                "id": t.get("player_id"),
                "name": t.get("name"),
                "position": t.get("position"),
                "pos_group": _cap_pos_group(t.get("position")),
                "age": t.get("age"),
                "ovr": t.get("ovr"),
                "potential": t.get("potential"),
                "cap_hit": prev,
                "rights": rights,
                "est_aav": est,
                "source": bucket,
            }
            for k, v in t.items():
                if any(tok in k for tok in _CAP_REPORT_HEADSHOT_KEYS) and k not in row:
                    row[k] = v
            expiring_now.append(row)
    expiring_now.sort(key=lambda r: (-float(r.get("ovr") or 0), -float(r.get("est_aav") or 0)))
    out["expiring_now"] = expiring_now
    expiring_next = [
        r for r in contracts
        if int(r.get("years_remaining") or 0) == 1 and not r.get("pending_july1") and not r.get("extension_signed")
    ]
    expiring_next.sort(key=lambda r: (-float(r.get("ovr") or 0), -float(r.get("cap_hit") or 0)))
    out["expiring_next"] = expiring_next

    # --- Dead money / obligations detail ------------------------------------------
    dead: Dict[str, Any] = {}
    for key, snap_key in (
        ("buried", "buriedCapHit"),
        ("buyouts", "buyoutCapHit"),
        ("retained", "retainedSalary"),
        ("bonus_overage", "bonusOverage"),
        ("bonus_reserve", "performanceBonusReserve"),
        ("other_dead", "otherDeadCap"),
        ("league_penalty", "sanctionCapPenalty"),
        ("ltir_pool", "ltirPool"),
        ("ltir_cap_hit", "ltirCapHit"),
    ):
        try:
            dead[key] = round(float(user_snap.get(snap_key, 0) or 0), 3)
        except (TypeError, ValueError):
            dead[key] = 0.0
    items: List[Dict[str, Any]] = []
    if user_team is not None:
        for kind, attrs in (
            ("Retained salary", ("retained_salary", "retained_salaries", "retained_salary_records")),
            ("Buyout", ("buyout_cap_hits", "buyout_cap_hit", "buyouts")),
        ):
            for a in attrs:
                recs = getattr(user_team, a, None)
                if recs is not None:
                    for it in _cap_record_items(recs):
                        items.append(dict(it, kind=kind))
                    break
    dead["items"] = items
    dead["retained_slots_used"] = user_snap.get("retainedSlotsUsed")
    dead["retained_slots_max"] = user_snap.get("retainedSlotsMax")
    out["obligations"] = dead

    # --- League cap-space table -----------------------------------------------------
    league_rows: List[Dict[str, Any]] = []
    for tid, tm in (session.team_by_id or {}).items():
        if tm is None or league is None:
            continue
        try:
            snap = calculate_team_cap_snapshot(tm, league, **cap_kw)
        except Exception:
            continue
        league_rows.append({
            "team_id": str(tid),
            "team_name": _display_team(tm),
            "abbrev": _franchise_team_abbrev(tm),
            "payroll": round(float(snap.get("totalCapHit", 0) or 0), 3),
            "cap_space": round(float(snap.get("capSpace", 0) or 0), 3),
            "floor_space": round(float(snap.get("floorSpace", 0) or 0), 3),
            "dead_cap": round(
                float(snap.get("buriedCapHit", 0) or 0) + float(snap.get("buyoutCapHit", 0) or 0)
                + float(snap.get("retainedSalary", 0) or 0) + float(snap.get("otherDeadCap", 0) or 0), 3),
            "roster_count": int(snap.get("activeRosterCount", 0) or 0),
            "is_user": str(tid) == str(session.user_team_id or ""),
        })
    league_rows.sort(key=lambda r: -float(r["cap_space"]))
    for i, r in enumerate(league_rows):
        r["rank"] = i + 1
    out["league_table"] = league_rows

    # --- Positional spending vs the league (NHL roster cap hits) -------------------
    try:
        from app.sim_engine.economy.cap_engine import player_cap_hit_millions as _pos_cap_hit

        spend: Dict[str, Dict[str, float]] = {}
        for tid, tm in (session.team_by_id or {}).items():
            if tm is None:
                continue
            row = {"F": 0.0, "D": 0.0, "G": 0.0}
            for pl in list(getattr(tm, "roster", None) or []):
                try:
                    hit = float(_pos_cap_hit(pl) or 0.0)
                except Exception:
                    hit = 0.0
                # position is an enum: str() gives "Position.D", which filed everyone under F.
                pos = getattr(pl, "position", "")
                row[_cap_pos_group(getattr(pos, "value", pos))] += hit
            spend[str(tid)] = row
        uid = str(session.user_team_id or "")
        pos_league = []
        if uid in spend and len(spend) >= 8:
            for g in ("F", "D", "G"):
                vals = sorted((v[g] for v in spend.values()), reverse=True)
                mine = spend[uid][g]
                pos_league.append({
                    "group": g,
                    "total": round(mine, 3),
                    "rank": 1 + sum(1 for v in vals if v > mine + 1e-6),
                    "league_avg": round(sum(vals) / len(vals), 3),
                    "league_max": round(vals[0], 3),
                    "league_min": round(vals[-1], 3),
                })
        out["position_league"] = pos_league
    except Exception:
        out["position_league"] = []
    user_row = next((r for r in league_rows if r["is_user"]), None)
    out["cap_space_rank"] = user_row["rank"] if user_row else None
    out["league_team_count"] = len(league_rows)
    if league_rows:
        out["league_avg_payroll"] = round(sum(r["payroll"] for r in league_rows) / len(league_rows), 3)
        out["league_avg_cap_space"] = round(sum(r["cap_space"] for r in league_rows) / len(league_rows), 3)
        out["teams_over_cap"] = sum(1 for r in league_rows if r["cap_space"] < 0)
        out["teams_below_floor"] = sum(1 for r in league_rows if r["floor_space"] < 0)

    # --- Cap history + floor -----------------------------------------------------------
    history: List[Dict[str, Any]] = []
    for yr in range(next_y - 4, next_y + 2):
        try:
            up = float(nhl_upper_limit_millions(yr, league))
            lo = float(nhl_lower_limit_millions(yr, league))
        except Exception:
            continue
        history.append({
            "season": f"{yr}-{(yr + 1) % 100:02d}",
            "start_year": yr,
            "upper": round(up, 3),
            "lower": round(lo, 3),
            "is_current": yr == next_y,
            "projected": yr > next_y,
        })
    for i in range(1, len(history)):
        prev_up = history[i - 1]["upper"]
        history[i]["change"] = round(history[i]["upper"] - prev_up, 3)
        history[i]["change_pct"] = round((history[i]["upper"] - prev_up) / prev_up * 100.0, 1) if prev_up > 0 else None
    out["cap_history"] = history
    try:
        out["floor"] = round(float(cap_row.get("lowerLimit") or user_snap.get("lowerLimit") or nhl_lower_limit_millions(next_y, league)), 3)
    except Exception:
        out["floor"] = None
    try:
        out["league_min_salary"] = float(nhl_minimum_salary_millions(next_y))
    except Exception:
        out["league_min_salary"] = None

    # --- Roster counts --------------------------------------------------------------
    out["roster_count"] = user_snap.get("activeRosterCount")
    out["roster_max"] = user_snap.get("activeRosterMax", 23)
    # The 50-contract count comes from the same counter the signing rules use, so the
    # report can never disagree with what the game actually blocks (it used to count
    # expired and non-SPC deals and could show 53/50 while signings were allowed).
    try:
        from services.roster_compliance import summarize_team_contract_slots

        _slots = summarize_team_contract_slots(user_team, league=league) if user_team is not None else {}
        out["contract_count"] = int(_slots.get("used") or 0)
        out["contract_max"] = int(_slots.get("limit") or 50)
    except Exception:
        out["contract_count"] = sum(
            1 for r in contracts
            if r.get("contract_type") not in ("AHL", "ECHL", "AHL_ONLY", "ECHL_ONLY", "PTO", "ATO")
            and not r.get("pending_july1") and int(r.get("years_remaining") or 0) > 0
        )
        out["contract_max"] = 50
    # NHL players already signed for next season (the roster count also includes
    # this summer's pending RFAs/UFAs, which is why the two numbers differ).
    out["signed_next_count"] = len(on_books)
    out["pending_count"] = sum(1 for r in contracts if r.get("level") == "NHL" and (r.get("pending_july1") or int(r.get("years_remaining") or 0) <= 0))
    out["warnings"] = list(user_snap.get("warnings") or [])
    return out


def _cap_status_label(cap_space_m: float) -> str:
    space = float(cap_space_m or 0)
    if space < 0:
        return "Over cap"
    if space <= 1.0:
        return "Tight"
    if space <= 4.0:
        return "Deadline limited"
    if space >= 10.0:
        return "Offseason flexible"
    return "Healthy"


def _build_cap_report(
    session: FranchiseSession,
    *,
    cap_row: Dict[str, Any],
    user_team: Any,
    user_snap: Dict[str, Any],
    tick: Dict[str, Any],
    over_cap_teams: List[Dict[str, Any]],
    season_year: int,
) -> Dict[str, Any]:
    from services.franchise_sim import _display_team

    prev_cap = float(cap_row.get("previous_cap", 0) or 0)
    new_cap = float(cap_row.get("upperLimit", cap_row.get("current_cap", 0)) or 0)
    if prev_cap <= 0:
        prev_cap = max(0.0, new_cap - float(cap_row.get("change", 0) or 0))
    change = float(cap_row.get("cap_change", cap_row.get("change", new_cap - prev_cap)) or 0)
    pct = float(cap_row.get("cap_change_percent", 0) or 0)
    if prev_cap > 0 and pct == 0 and abs(change) > 1e-6:
        pct = round((change / prev_cap) * 100.0, 1)

    payroll = float(user_snap.get("totalCapHit", user_snap.get("activeRosterCapHit", 0)) or 0)
    cap_space = float(user_snap.get("capSpace", user_snap.get("usableCapSpace", 0)) or 0)
    dead_cap = round(
        float(user_snap.get("buriedCapHit", 0) or 0)
        + float(user_snap.get("buyoutCapHit", 0) or 0)
        + float(user_snap.get("otherDeadCap", 0) or 0),
        3,
    )
    retained = float(user_snap.get("retainedSalary", 0) or 0)
    bonus = float(user_snap.get("bonusOverage", 0) or 0)
    projected = float(user_snap.get("projectedDeadlineSpace", cap_space) or cap_space)

    notes: List[str] = []
    movement_label = str(cap_row.get("movement_label") or "").strip()
    if movement_label:
        notes.append(movement_label)
    if over_cap_teams:
        notes.append(f"{len(over_cap_teams)} teams over cap")
    expired_ufas = list(tick.get("expired_ufas") or [])
    if expired_ufas:
        notes.append(f"{len(expired_ufas)} UFAs available")

    sy = int(season_year)
    season_label = cap_row.get("season") or f"{sy + 1}-{(sy + 2) % 100:02d}"

    return {
        "season": season_label,
        "previous_cap": round(prev_cap, 3),
        "current_cap": round(new_cap, 3),
        "cap_change": round(change, 3),
        "cap_change_percent": pct,
        "movement_type": cap_row.get("movement_type", ""),
        "movement_label": movement_label,
        "movement_reason": str(cap_row.get("movement_reason") or "").strip(),
        "notes": notes[:4],
        "user_team": {
            "team_id": str(session.user_team_id or ""),
            "team_name": _display_team(user_team) if user_team is not None else "",
            "payroll": round(payroll, 3),
            "cap_space": round(cap_space, 3),
            "dead_cap": dead_cap,
            "retained_salary": round(retained, 3),
            "bonus_overages": round(bonus, 3),
            "projected_space": round(projected, 3),
            "cap_status": _cap_status_label(cap_space),
        },
    }


def _advance_salary_cap(session: FranchiseSession) -> Dict[str, Any]:
    from app.sim_engine.economy.cap_engine import (
        advance_league_salary_cap,
        calculate_team_cap_snapshot,
        cleanup_league_buyout_cap_hits,
        cleanup_league_retained_salary_records,
    )
    from services.franchise_sim import _team_cap_snapshot

    tick = _tick_league_contracts(session)
    sim = session.sim
    league = getattr(sim, "league", None)
    sy = int(session.season_calendar_year)
    if league is not None:
        try:
            cleanup_league_retained_salary_records(league)
            cleanup_league_buyout_cap_hits(league, sy + 1)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    cap_row: Dict[str, Any] = {}
    # Next season's cap comes from the same projection League Operations shows
    # (announced range when one exists, else the revenue model), and is persisted
    # on the league so the table stamp can't overwrite it later.
    target_cap = None
    target_reason = None
    try:
        from services.league_operations import build_league_operations_payload, invalidate_league_ops_cache

        invalidate_league_ops_cache(session)
        _ops = build_league_operations_payload(session)
        target_cap = float(_ops.get("projected_salary_cap") or 0) or None
        _board_adj = 0.0
        try:
            from services.league_governance import consume_pending_cap_adjust

            _board_adj = consume_pending_cap_adjust(session)  # already inside the projection
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        _growth = (_ops.get("cap") or {}).get("model_growth_pct")
        target_reason = (
            f"League revenue model: {_ops.get('cap_change_type', '')} "
            f"({_growth:+.1f}% trend, {_ops.get('losing_teams_count', 0)} clubs losing money)."
            if _growth is not None else None
        )
        _gm_model = (_ops.get("cap") or {}).get("cap_growth_model") or {}
        if _gm_model.get("headline") and str(_ops.get("cap_projection_source") or (_ops.get("cap") or {}).get("cap_projection_source") or "") == "model":
            target_reason = str(_gm_model["headline"])
        if _board_adj:
            # This note used to be overwritten by the revenue-model line right after it.
            target_reason = (
                (target_reason + " " if target_reason else "")
                + f"Board of Governors adjustment {_board_adj:+.2f}M on top of the league projection."
            )
    except Exception:
        target_cap = None
    try:
        cap_row = advance_league_salary_cap(
            league, sim.rng, season_year=sy + 1, target_cap_m=target_cap, target_reason=target_reason,
        )
        try:
            from services.cap_growth_model import record_cap_explanation

            _gm = ((locals().get("_ops") or {}).get("cap") or {}).get("cap_growth_model") or {}
            if _gm:
                record_cap_explanation(session, _gm, cap_row)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            from services.contract_economy import refresh_offer_sheet_compensation_tiers

            refresh_offer_sheet_compensation_tiers(league)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    except Exception:
        fallback_cap = float(getattr(league, "salary_cap_m", 88.0) or 88.0)
        cap_row = {
            "previous_cap": fallback_cap,
            "upperLimit": fallback_cap,
            "current_cap": fallback_cap,
            "change": 0.0,
            "cap_change": 0.0,
            "cap_change_percent": 0.0,
            "movement_type": "flat_cap",
            "movement_label": "Flat cap year",
            "movement_reason": "League held the cap steady.",
        }

    from services.contract_economy import cap_books_for_session as _cap_books

    _books = _cap_books(session)
    _cap_label = f"{int(_books['season_year'])}-{(int(_books['season_year']) + 1) % 100:02d}"
    _cap_kw = dict(
        season_label=_cap_label,
        calendar_cursor=_books["calendar_cursor"],
        regular_season_last_index=_books["regular_season_last_index"],
        include_expiring=_books["count_expiring"],
        opening_day=_books["opening_day"],
    )
    user_team = session.team_by_id.get(session.user_team_id)
    user_snap = calculate_team_cap_snapshot(user_team, league, **_cap_kw) if user_team and league else {}
    user_cap = _team_cap_snapshot(user_team, sim) if user_team else {}
    over_cap_teams: List[Dict[str, Any]] = []
    for tid, tm in (session.team_by_id or {}).items():
        snap = calculate_team_cap_snapshot(tm, league, **_cap_kw) if tm and league else {}
        space = float(snap.get("cap_space", snap.get("capSpace", 0)) or 0)
        if space < 0:
            over_cap_teams.append({"team_id": tid, "cap_space": space, "cap_hit": snap.get("cap_hit", snap.get("totalCapHit", 0))})

    prev_cap = float(cap_row.get("previous_cap", 0) or 0)
    new_cap = float(cap_row.get("upperLimit", cap_row.get("current_cap", getattr(league, "salary_cap_m", 0))) or 0)
    if prev_cap <= 0:
        prev_cap = max(0.0, new_cap - float(cap_row.get("change", 0) or 0))
    change = float(cap_row.get("cap_change", cap_row.get("change", new_cap - prev_cap)) or 0)

    cap_report = _build_cap_report(
        session,
        cap_row=cap_row,
        user_team=user_team,
        user_snap=user_snap,
        tick=tick,
        over_cap_teams=over_cap_teams,
        season_year=sy,
    )
    try:
        cap_report["details"] = _build_cap_report_details(
            session,
            user_team=user_team,
            league=league,
            user_snap=user_snap,
            cap_row=cap_row,
            tick=tick,
            cap_kw=_cap_kw,
            season_year=sy,
        )
        if user_team is not None:
            from services.franchise_sim import _franchise_team_abbrev

            cap_report["user_team"]["abbrev"] = _franchise_team_abbrev(user_team)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    payload = {
        "last_season_cap": prev_cap,
        "previous_cap": prev_cap,
        "new_season_cap": new_cap,
        "current_cap": new_cap,
        "change": change,
        "cap_change": change,
        "cap_change_percent": cap_report.get("cap_change_percent", 0),
        "movement_type": cap_report.get("movement_type", ""),
        "movement_label": cap_report.get("movement_label", ""),
        "movement_reason": cap_report.get("movement_reason", ""),
        "cap_report": cap_report,
        "user_team_cap": user_cap,
        "over_cap_teams": over_cap_teams,
        "expired_ufas": tick.get("expired_ufas", []),
        "expired_rfas": tick.get("expired_rfas", []),
        "notes": cap_report.get("notes", []),
    }
    session.salary_cap_payload = payload
    session.timeline.append(f"OFFSEASON: Salary cap set to ${new_cap:.1f}M.")
    return {"salary_cap": payload}


# ---------------------------------------------------------------------------
# Organizational Development Review — normalized report builders
# ---------------------------------------------------------------------------

_DEV_TREND_BREAKOUT = "Breakout"
_DEV_TREND_IMPROVED = "Improved"
_DEV_TREND_STABLE = "Stable"
_DEV_TREND_STALLED = "Stalled"
_DEV_TREND_REGRESSED = "Regressed"

_DEV_READINESS_NHL_READY = "NHL Ready"
_DEV_READINESS_CLOSE = "Close"
_DEV_READINESS_DEVELOPING = "Developing"
_DEV_READINESS_LONG_TERM = "Long-Term"
_DEV_READINESS_AT_RISK = "At Risk"

_DEV_ATTR_LABELS = {
    "skating": "Skating",
    "speed": "Speed",
    "acceleration": "Acceleration",
    "agility": "Agility",
    "balance": "Balance",
    "strength": "Strength",
    "endurance": "Endurance",
    "durability": "Durability",
    "offensive_awareness": "Offensive awareness",
    "defensive_awareness": "Defensive awareness",
    "passing": "Passing",
    "puck_control": "Puck control",
    "deking": "Deking",
    "shot_power": "Shot power",
    "shot_accuracy": "Shot accuracy",
    "wrist_shot": "Wrist shot",
    "slap_shot": "Slap shot",
    "faceoffs": "Faceoffs",
    "positioning": "Positioning",
    "rebounds": "Rebound control",
    "glove_high": "Glove high",
    "glove_low": "Glove low",
    "five_hole": "Five hole",
    "stick_handling": "Stick handling",
    "poke_check": "Poke check",
}

_DEV_ATTR_PREFIXES = (
    "off_",
    "pm_",
    "def_",
    "phy_",
    "skg_",
    "iqm_",
    "pc_",
    "dev_",
    "per_",
    "st_",
    "g_",
)

_DEV_META_ATTR_KEYS = frozenset(
    {
        "dev_potential",
        "dev_ceiling",
        "dev_growth_rate",
        "dev_work_ethic",
        "dev_coachability",
        "dev_learning_ability",
        "potential",
        "overall",
        "ovr",
        "true_potential",
        "true_ceiling",
        "_generated_profile",
        "generated_profile",
    }
)


def _dev_player_id(player: Any) -> str:
    return str(getattr(player, "player_id", getattr(player, "id", "")) or "").strip()


def _dev_player_name(player: Any) -> str:
    ident = getattr(player, "identity", None)
    return str(getattr(ident, "name", None) or getattr(player, "name", "") or "Unknown")


def _dev_player_position(player: Any) -> str:
    ident = getattr(player, "identity", None)
    pos = getattr(ident, "position", None) if ident else None
    if pos is not None and hasattr(pos, "value"):
        return str(pos.value).upper()
    raw = str(pos or getattr(player, "position", "") or "F").upper()
    return raw or "F"


def _dev_player_age(player: Any) -> int:
    ident = getattr(player, "identity", None)
    try:
        return int(getattr(ident, "age", None) or getattr(player, "age", 0) or 0)
    except Exception:
        return 0


def _dev_is_goalie(player: Any) -> bool:
    return _dev_player_position(player) == "G"


def _dev_is_defense(player: Any) -> bool:
    pos = _dev_player_position(player)
    return pos in ("D", "LD", "RD", "DEF", "DEFENSE")


def _dev_is_signed(player: Any) -> bool:
    return str(getattr(player, "signed_status", "unsigned") or "unsigned").lower() == "signed"


def _dev_contract_status(player: Any) -> str:
    signed = _dev_is_signed(player)
    if signed:
        return str(getattr(player, "contract_type", "") or getattr(getattr(player, "contract", None), "contract_type", "") or "signed")
    if bool(getattr(player, "drafted", False)) or getattr(player, "nhl_rights_team_id", None):
        return "unsigned_rights"
    return "unsigned"


def _dev_extract_attributes(player: Any) -> Dict[str, float]:
    ratings = getattr(player, "ratings", None)
    if not isinstance(ratings, dict):
        return {}
    out: Dict[str, float] = {}
    for key, val in ratings.items():
        try:
            fv = float(val)
        except Exception:
            continue
        if fv <= 1.5:
            fv = round(fv * 99.0, 2)
        out[str(key)] = round(fv, 2)
    return out


def _dev_is_skill_attr(key: str) -> bool:
    return str(key or "").lower() not in _DEV_META_ATTR_KEYS and not str(key or "").startswith("_")


def _dev_attr_deltas(before: Dict[str, float], after: Dict[str, float]) -> Dict[str, float]:
    deltas: Dict[str, float] = {}
    for key in set(before) | set(after):
        if not _dev_is_skill_attr(key):
            continue
        diff = round(float(after.get(key, before.get(key, 0))) - float(before.get(key, 0)), 2)
        if abs(diff) >= 0.01:
            deltas[key] = diff
    return deltas


def _dev_attr_label(key: str) -> str:
    k = str(key or "").lower()
    if k in _DEV_ATTR_LABELS:
        return _DEV_ATTR_LABELS[k]
    for prefix in _DEV_ATTR_PREFIXES:
        if k.startswith(prefix):
            k = k[len(prefix) :]
            break
    return k.replace("_", " ").strip().title().replace(" Iq", " IQ")


def _dev_ledger_attr_deltas(ledger: Dict[str, Any]) -> Dict[str, float]:
    """Return display-scale attribute deltas from the seasonal ledger (never rescale)."""
    out: Dict[str, float] = {}
    raw = ledger.get("attribute_deltas") if isinstance(ledger, dict) else None
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        if not _dev_is_skill_attr(k):
            continue
        try:
            fv = round(float(v), 2)
        except Exception:
            continue
        if abs(fv) < 0.01:
            continue
        out[str(k)] = fv
    return out


def _dev_ovr_from_ledger(ledger: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
    """Read ovr_before/ovr_after from ledger (stored 0–1) as display-scale OVR."""
    if not isinstance(ledger, dict) or not ledger.get("development_applied"):
        return None, None
    try:
        before = ledger.get("ovr_before")
        after = ledger.get("ovr_after")
        if before is None or after is None:
            return None, None
        prev = int(round(float(before) * 99.0))
        cur = int(round(float(after) * 99.0))
        if prev <= 0 and cur <= 0:
            return None, None
        return float(prev), float(cur)
    except Exception:
        return None, None


def _dev_snapshot_player(
    player: Any,
    *,
    team_id: str = "",
    league_id: str = "",
) -> Dict[str, Any]:
    from services.franchise_sim import shown_ovr_and_potential

    ovr_i, pot_i = shown_ovr_and_potential(player)
    return {
        "overall": int(ovr_i),
        "attributes": _dev_extract_attributes(player),
        "team_id": str(team_id or getattr(player, "team_id", "") or ""),
        "league_id": str(
            league_id
            or getattr(player, "current_league_id", "")
            or getattr(player, "development_path", "")
            or ""
        ),
        "age": _dev_player_age(player),
        "position": _dev_player_position(player),
        "potential": int(pot_i),
        "contract_status": _dev_contract_status(player),
        "signed": _dev_is_signed(player),
        "readiness_score": _dev_readiness_score_raw(player),
        "readiness_tier": "",
    }


def _dev_player_potential_display(player: Any) -> float:
    try:
        from services.franchise_sim import shown_ovr_and_potential

        return float(shown_ovr_and_potential(player)[1])
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return 0.0


def _dev_readiness_score_raw(player: Any) -> float:
    try:
        from app.sim_engine.progression.development import calculate_nhl_readiness_score

        return round(float(calculate_nhl_readiness_score(player)), 1)
    except Exception:
        raw = float(getattr(player, "nhl_readiness", 0) or 0)
        return raw if raw > 1.5 else round(raw * 99.0, 1)


def _dev_readiness_tier(player: Any, score: float) -> str:
    s = float(score or 0)
    goalie = _dev_is_goalie(player)
    defense = _dev_is_defense(player)
    if goalie:
        if s >= 72:
            return _DEV_READINESS_NHL_READY
        if s >= 62:
            return _DEV_READINESS_CLOSE
        if s >= 50:
            return _DEV_READINESS_DEVELOPING
        if s >= 38:
            return _DEV_READINESS_LONG_TERM
        return _DEV_READINESS_AT_RISK
    if defense:
        if s >= 70:
            return _DEV_READINESS_NHL_READY
        if s >= 60:
            return _DEV_READINESS_CLOSE
        if s >= 48:
            return _DEV_READINESS_DEVELOPING
        if s >= 36:
            return _DEV_READINESS_LONG_TERM
        return _DEV_READINESS_AT_RISK
    if s >= 68:
        return _DEV_READINESS_NHL_READY
    if s >= 58:
        return _DEV_READINESS_CLOSE
    if s >= 46:
        return _DEV_READINESS_DEVELOPING
    if s >= 34:
        return _DEV_READINESS_LONG_TERM
    return _DEV_READINESS_AT_RISK


def _dev_development_phase(player: Any) -> str:
    try:
        from app.sim_engine.progression.development import (
            PHASE_DECLINING,
            PHASE_EMERGING,
            PHASE_PRIME,
            PHASE_PROSPECT,
            PHASE_VETERAN,
            career_phase_for_age,
            determine_development_career_stage,
        )

        if _dev_is_goalie(player) and _dev_player_age(player) < 24:
            return "Goalie Development"
        phase = str(getattr(player, "career_phase", "") or career_phase_for_age(_dev_player_age(player)))
        stage = str(getattr(player, "development_career_stage", "") or determine_development_career_stage(player))
        if phase == PHASE_PROSPECT or stage == "prospect":
            return "Early Development"
        if phase == PHASE_EMERGING:
            return "Growth"
        if phase == PHASE_PRIME:
            return "Prime"
        if phase in (PHASE_VETERAN, PHASE_DECLINING) or stage in ("veteran", "declining", "late_career"):
            return "Decline"
        return "Refinement"
    except Exception:
        age = _dev_player_age(player)
        if _dev_is_goalie(player) and age < 24:
            return "Goalie Development"
        if age <= 22:
            return "Early Development"
        if age <= 26:
            return "Growth"
        if age <= 30:
            return "Refinement"
        if age <= 34:
            return "Prime"
        return "Decline"


def _dev_normalize_trend(
    player: Any,
    ovr_delta: float,
    attr_deltas: Dict[str, float],
    *,
    session: Optional[FranchiseSession] = None,
    season_stats: Optional[Dict[str, Any]] = None,
) -> str:
    """Classify trend from recomputed OVR delta; stale player metadata cannot override."""
    attr_sum = sum(v for v in attr_deltas.values() if v > 0)
    attr_neg = sum(v for v in attr_deltas.values() if v < 0)

    if ovr_delta >= 1.2:
        return _DEV_TREND_BREAKOUT
    if ovr_delta >= 0.35:
        return _DEV_TREND_IMPROVED
    if ovr_delta <= -0.8:
        return _DEV_TREND_REGRESSED
    if ovr_delta <= -0.35:
        return _DEV_TREND_REGRESSED

    if abs(ovr_delta) < 0.15:
        if attr_sum >= 0.75 and attr_neg > -0.4:
            return _DEV_TREND_IMPROVED
        if attr_neg <= -0.75 and attr_sum < 0.4:
            return _DEV_TREND_REGRESSED
        gp = 0
        if isinstance(season_stats, dict):
            gp = int(season_stats.get("gp", 0) or 0)
        if gp <= 0 and player is not None:
            gp = _dev_games_played(player, session)
        # Only call it a stall when they barely played — not for 80-point seasons.
        if player is not None and gp < 20 and _dev_player_age(player) <= 26 and attr_sum < 0.35:
            return _DEV_TREND_STALLED
        return _DEV_TREND_STABLE

    if ovr_delta > 0:
        return _DEV_TREND_IMPROVED
    return _DEV_TREND_REGRESSED


def _dev_games_played(player: Any, session: Optional[FranchiseSession]) -> int:
    try:
        from app.sim_engine.progression.development import _get_games_played

        gp = int(_get_games_played(player) or 0)
        if gp > 0:
            return gp
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if session is not None:
        pid = _dev_player_id(player)
        row = dict((getattr(session, "player_season_stats", None) or {}).get(pid) or {})
        return int(row.get("gp", 0) or 0)
    return int(getattr(player, "gp", 0) or getattr(player, "games_played", 0) or 0)


def _dev_franchise_team_name(session: FranchiseSession) -> str:
    uid = str(getattr(session, "user_team_id", "") or "")
    user_team = session.team_by_id.get(uid) if uid else None
    if user_team is None:
        return ""
    try:
        from services.franchise_sim import _display_team

        return str(_display_team(user_team) or "")
    except Exception:
        return str(getattr(user_team, "name", "") or getattr(user_team, "city", "") or "")


def _dev_org_group(pool: str, league_id: str, signed: bool) -> str:
    p = str(pool or "").lower()
    lid = str(league_id or "").upper()
    if p in ("nhl", "ahl"):
        return "NHL / AHL"
    if p == "echl":
        return "ECHL"
    if not signed or p == "unsigned":
        return "Unsigned"
    if "NCAA" in lid or lid in ("OHL", "WHL", "QMJHL", "USHL") or "CHL" in lid:
        return "Junior / NCAA"
    if lid.startswith("EU_") or any(x in lid for x in ("SHL", "LIIGA", "DEL", "KHL", "NL")):
        return "Europe"
    if p == "development":
        if "NCAA" in lid or "CHL" in lid or lid in ("OHL", "WHL", "QMJHL", "USHL"):
            return "Junior / NCAA"
        return "Europe"
    return "Junior / NCAA"


def _dev_collect_org_entries(session: FranchiseSession) -> List[Dict[str, Any]]:
    uid = str(getattr(session, "user_team_id", "") or "")
    user_team = session.team_by_id.get(uid)
    entries: List[Dict[str, Any]] = []
    seen: set = set()

    def add(player: Any, pool: str, team_id: str, league_id: str, team_name: str = "") -> None:
        if player is None or getattr(player, "retired", False):
            return
        pid = _dev_player_id(player)
        if not pid:
            return
        norm = pid.lower()
        if norm in seen:
            return
        seen.add(norm)
        signed = _dev_is_signed(player)
        entries.append(
            {
                "player": player,
                "player_id": pid,
                "pool": pool,
                "organization_id": uid,
                "team_id": str(team_id or uid),
                "league_id": str(league_id or ""),
                "team_name": str(team_name or ""),
                "signed": signed,
                "org_group": _dev_org_group(pool, league_id, signed),
            }
        )

    if user_team is not None:
        from services.franchise_sim import _display_team

        tname = _display_team(user_team)
        for p in getattr(user_team, "roster", None) or []:
            add(p, "nhl", uid, "NHL", tname)
        for p in getattr(user_team, "ahl_roster", None) or []:
            add(p, "ahl", uid, "AHL", tname)
        for p in getattr(user_team, "echl_roster", None) or []:
            add(p, "echl", uid, "ECHL", tname)
        for p in getattr(user_team, "prospect_pool", None) or getattr(user_team, "prospects", None) or []:
            if str(getattr(p, "status", "") or "").lower() in ("nhl", "active"):
                continue
            lid = str(getattr(p, "current_league_id", "") or getattr(p, "development_path", "") or "Unsigned")
            pool = "prospects" if _dev_is_signed(p) else "unsigned"
            add(p, pool, uid, lid, tname)

    league = getattr(getattr(session, "sim", None), "league", None)
    for block in getattr(league, "development_leagues", None) or []:
        code = str(block.get("league_code") or "")
        for tm in block.get("teams") or []:
            tname = str(tm.get("name") or "")
            for p in tm.get("players") or []:
                rights = str(
                    getattr(p, "nhl_rights_team_id", None)
                    or getattr(p, "rights_team_id", None)
                    or ""
                )
                if rights != uid:
                    continue
                add(p, "development", uid, code, tname)
    return entries


def _dev_is_nhl_league(league: str) -> bool:
    code = str(league or "").upper()
    return (not code) or ("NHL" in code and "AHL" not in code)


def _dev_age_ppg_factor(age: int) -> float:
    """Junior conversion age weight. 17 → 1.25, 20 → 0.85, then a little less for overagers."""
    try:
        age_i = int(age)
    except (TypeError, ValueError):
        age_i = 20
    if age_i <= 17:
        return 1.25
    if age_i >= 20:
        return max(0.70, 0.85 - 0.05 * (age_i - 20))
    return 1.25 + (age_i - 17) * (0.85 - 1.25) / 3.0


def _dev_nhl_eq_save_pct(save_pct: float, league: str) -> float:
    """Map a league save percentage onto the NHL scale. AHL .915 is not NHL .915."""
    try:
        sv = float(save_pct)
    except (TypeError, ValueError):
        return 0.900
    if sv > 1.5:
        sv = sv / 100.0
    if _dev_is_nhl_league(league):
        return max(0.850, min(0.960, sv))
    code = str(league or "").upper()
    baselines = (
        ("AHL", 0.910),
        ("ECHL", 0.908),
        ("NCAA", 0.915),
        ("USHL", 0.915),
        ("OHL", 0.912),
        ("WHL", 0.912),
        ("QMJHL", 0.912),
        ("CHL", 0.912),
        ("KHL", 0.910),
        ("SHL", 0.910),
        ("LIIGA", 0.910),
    )
    base = 0.912
    for key, val in baselines:
        if key in code:
            base = val
            break
    return max(0.850, min(0.960, 0.900 + (sv - base)))


def _dev_nhl_eq_factor(league: str) -> float:
    """Points in this league, as a fraction of an NHL point, before any growth score."""
    code = str(league or "").upper().replace(" ", "")
    if not code or code in ("NHL", "NATIONAL"):
        return 1.0
    table = (
        ("AHL", 0.47),
        ("ECHL", 0.35),
        ("NCAA", 0.40),
        ("USHL", 0.28),
        ("OHL", 0.30),
        ("WHL", 0.30),
        ("QMJHL", 0.30),
        ("CHL", 0.30),
        ("KHL", 0.60),
        ("SHL", 0.55),
        ("LIIGA", 0.50),
        ("HOCKEYALLSVENSKAN", 0.42),
        ("EXTRALIGA", 0.45),
        ("MESTIS", 0.38),
        ("DEL", 0.48),
        ("NL", 0.48),
    )
    for key, fac in table:
        if key in code:
            return fac
    if "COLLEGE" in code:
        return 0.40
    return 0.40


def _dev_slot_avg_toi(league: str, defense: bool) -> float:
    """Typical even-strength minutes in this league. Usage is toi / this, so a fourth line sits under 1."""
    code = str(league or "").upper()
    if "AHL" in code:
        return 19.0 if defense else 17.0
    if not code or "NHL" in code:
        return 19.5 if defense else 15.5
    return 18.0 if defense else 16.0


def _dev_toi_quality_for_league(avg_min: float, league: str, *, goalie: bool, defense: bool) -> float:
    """NHL keeps the old minute scale. An 18-minute AHL or junior night rates as a top role."""
    if goalie:
        return max(0.2, min(1.0, (avg_min - 48.0) / 18.0))
    code = str(league or "").upper()
    nhl = (not code) or ("NHL" in code and "AHL" not in code)
    if nhl:
        if defense:
            return max(0.18, min(1.0, (avg_min - 11.0) / 14.0))
        return max(0.18, min(1.0, (avg_min - 9.0) / 12.0))
    if defense:
        return max(0.20, min(1.0, (avg_min - 12.0) / 10.0))
    return max(0.20, min(1.0, (avg_min - 8.0) / 10.0))


def _dev_parse_counting_line(row: Dict[str, Any], league: str, source: str) -> Optional[Dict[str, Any]]:
    try:
        gp = int(row.get("gp") or row.get("games_played") or 0)
    except (TypeError, ValueError):
        gp = 0
    if gp <= 0:
        return None
    try:
        goals = int(row.get("g", row.get("goals", 0)) or 0)
    except (TypeError, ValueError):
        goals = 0
    try:
        assists = int(row.get("a", row.get("assists", 0)) or 0)
    except (TypeError, ValueError):
        assists = 0
    try:
        points = int(row.get("pts", row.get("points", goals + assists)) or (goals + assists))
    except (TypeError, ValueError):
        points = goals + assists
    try:
        toi = int(row.get("toi_sec") or 0)
    except (TypeError, ValueError):
        toi = 0
    try:
        pp_toi = int(row.get("pp_toi_sec") or row.get("pp_toi") or 0)
    except (TypeError, ValueError):
        pp_toi = 0
    def _num(key: str, *alts: str) -> float:
        raw = row.get(key)
        for alt in alts:
            if raw is None:
                raw = row.get(alt)
        try:
            return float(raw or 0.0)
        except (TypeError, ValueError):
            return 0.0

    xgf = _num("xgf")
    xga = _num("xga")
    save_pct = row.get("sv_pct", row.get("save_pct"))
    if save_pct is None:
        # The NHL stat line keeps saves and shots only, so goalies had no save percentage.
        shots = _num("shots_against", "goalie_shots_against")
        if shots > 0:
            save_pct = round(_num("saves") / shots, 4)
    return {
        "league": str(league or "NHL"),
        "source": source,
        "gp": gp,
        "goals": goals,
        "assists": assists,
        "points": points,
        "toi_sec": toi,
        "pp_toi_sec": pp_toi,
        "save_pct": save_pct,
        "gaa": row.get("gaa", row.get("goals_against_avg")),
        "starts": int(row.get("starts", row.get("gs", 0)) or 0),
        "plus_minus": _num("plus_minus"),
        "blocks": _num("blk", "blocks"),
        "gf_on": _num("gf_on"),
        "ga_on": _num("ga_on"),
        "cf": _num("cf"),
        "ca": _num("ca"),
        "xgf": xgf,
        "xga": xga,
        "pp_points": _num("pp_points", "ppp"),
        "pk_toi_sec": _num("pk_toi_sec", "sh_toi_sec"),
    }


def _dev_collect_season_lines(session: FranchiseSession, player: Any) -> List[Dict[str, Any]]:
    """NHL ledger, AHL ledger, and junior/NCAA/Europe line. Each keeps its own league tag."""
    lines: List[Dict[str, Any]] = []
    pid = _dev_player_id(player)
    nhl_row = dict((getattr(session, "player_season_stats", None) or {}).get(pid) or {})
    nhl_league = str(nhl_row.get("league") or "NHL")
    parsed = _dev_parse_counting_line(nhl_row, nhl_league, "nhl")
    if parsed is not None:
        lines.append(parsed)

    ahl_line = None
    try:
        from services.ahl_league import get_player_ahl_season_line

        ahl_line = get_player_ahl_season_line(session, pid)
    except Exception:
        ahl_line = None
    if isinstance(ahl_line, dict):
        parsed = _dev_parse_counting_line(ahl_line, "AHL", "ahl")
        if parsed is not None:
            lines.append(parsed)

    prospect = getattr(player, "_prospect_season_stats", None)
    if isinstance(prospect, dict):
        # The AHL/ECHL sim copies its line onto the prospect stat object with no
        # "league" key (only stat_source / league_scoring_profile). It used to be
        # tagged JUNIOR and counted again next to the AHL ledger: 73 AHL + 73 "junior"
        # = 146 GP on the development screen.
        _src = str(prospect.get("stat_source") or "").lower()
        _prof = str(prospect.get("league_scoring_profile") or "").upper()
        _minor = "ECHL" if ("echl" in _src or _prof == "ECHL") else ("AHL" if ("ahl" in _src or _prof == "AHL") else "")
        pleague = str(
            prospect.get("league")
            or _minor
            or getattr(player, "current_league_id", "")
            or getattr(player, "development_path", "")
            or ""
        )
        parsed = _dev_parse_counting_line(prospect, pleague or "JUNIOR", "prospect")
        if parsed is not None:
            # The AHL sim copies its line onto the prospect stat object. Count it once.
            duplicate = False
            up = str(parsed["league"]).upper()
            if "AHL" in up or "ECHL" in up:
                # Same games as the AHL ledger line; with no ledger line but an NHL
                # line it is a copy left from before his call-up (last season).
                duplicate = any(
                    "AHL" in str(existing["league"]).upper() or existing.get("source") == "nhl"
                    for existing in lines
                )
            if not duplicate:
                lines.append(parsed)
    # One season cannot hold more games than a full NHL year plus a junior tryout.
    # Keep the NHL line first, then the pro line, then the junior line.
    total = 0
    kept: List[Dict[str, Any]] = []
    for line in lines:
        g = int(line.get("gp") or 0)
        if kept and total + g > 92:
            continue
        kept.append(line)
        total += g
    return kept


def _dev_season_stats(session: FranchiseSession, player: Any) -> Dict[str, Any]:
    """One season line for growth: every league he played, points already on an NHL scale."""
    lines = _dev_collect_season_lines(session, player)
    defense = _dev_is_defense(player)
    if not lines:
        return {
            "gp": 0,
            "goals": 0,
            "assists": 0,
            "points": 0,
            "league": str(getattr(player, "current_league_id", "") or ""),
            "lines": [],
            "nhl_eq_points": 0.0,
            "nhl_eq_ppg": 0.0,
            "usage_factor": 1.0,
            "pp_share": 0.0,
        }
    gp = sum(int(line["gp"]) for line in lines)
    goals = sum(int(line["goals"]) for line in lines)
    assists = sum(int(line["assists"]) for line in lines)
    points = sum(int(line["points"]) for line in lines)
    toi = sum(int(line["toi_sec"]) for line in lines)
    pp_toi = sum(int(line["pp_toi_sec"]) for line in lines)
    primary = max(lines, key=lambda line: int(line["gp"]))
    league = str(primary["league"] or "")
    goalie = _dev_is_goalie(player)
    age_factor = 1.0 if goalie else _dev_age_ppg_factor(_dev_player_age(player))
    nhl_eq_points = 0.0
    for line in lines:
        fac = _dev_nhl_eq_factor(str(line["league"]))
        # A 17-year-old point is worth more than the same point from a 20-year-old overager.
        if not goalie and not _dev_is_nhl_league(str(line["league"])):
            fac *= age_factor
        nhl_eq_points += float(line["points"]) * fac
    nhl_eq_ppg = nhl_eq_points / float(gp) if gp else 0.0
    avg_min = (toi / float(gp) / 60.0) if toi > 0 and gp else 0.0
    if avg_min > 0:
        usage = avg_min / _dev_slot_avg_toi(league, defense)
        usage = max(0.42, min(1.15, usage))
    else:
        usage = 1.0
    pp_share = (pp_toi / float(toi)) if toi > 0 and pp_toi > 0 else 0.0
    pp_share = max(0.0, min(1.0, pp_share))
    if pp_share > 0:
        usage = max(0.42, min(1.25, usage * (1.0 + 0.18 * pp_share)))
    plus_minus = sum(float(line.get("plus_minus") or 0.0) for line in lines)
    blocks = sum(float(line.get("blocks") or 0.0) for line in lines)
    gf_on = sum(float(line.get("gf_on") or 0.0) for line in lines)
    ga_on = sum(float(line.get("ga_on") or 0.0) for line in lines)
    xgf = sum(float(line.get("xgf") or 0.0) for line in lines)
    xga = sum(float(line.get("xga") or 0.0) for line in lines)
    cf = sum(float(line.get("cf") or 0.0) for line in lines)
    ca = sum(float(line.get("ca") or 0.0) for line in lines)
    pp_points = sum(float(line.get("pp_points") or 0.0) for line in lines)
    pk_toi = sum(float(line.get("pk_toi_sec") or 0.0) for line in lines)
    out: Dict[str, Any] = {
        "gp": gp,
        "goals": goals,
        "assists": assists,
        "points": points,
        "league": league,
        "lines": [
            {
                "league": line["league"],
                "gp": line["gp"],
                "goals": line["goals"],
                "assists": line["assists"],
                "points": line["points"],
                "source": line["source"],
            }
            for line in lines
        ],
        "ppg": round(points / float(gp), 2) if gp else 0.0,
        "nhl_eq_points": round(nhl_eq_points, 2),
        "nhl_eq_ppg": round(nhl_eq_ppg, 3),
        "usage_factor": round(usage, 3),
        "pp_share": round(pp_share, 3),
        # NHL games are already on the NHL scale. The age weight is for the junior conversion.
        "age_ppg_factor": 1.0 if goalie or _dev_is_nhl_league(league) else round(age_factor, 3),
        "plus_minus": round(plus_minus, 2),
        "blocks": round(blocks, 2),
        "gf_on": round(gf_on, 2),
        "ga_on": round(ga_on, 2),
        "xgf": round(xgf, 3),
        "xga": round(xga, 3),
        "xgf_pct": round(xgf / (xgf + xga), 4) if (xgf + xga) > 0 else None,
        "cf": round(cf, 2),
        "ca": round(ca, 2),
        "pp_points": round(pp_points, 2),
        "pk_share": round(pk_toi / float(toi), 4) if toi and pk_toi > 0 else None,
    }
    if toi:
        out["toi_sec"] = int(toi)
        out["avg_toi_min"] = round(avg_min, 2)
    if _dev_is_goalie(player):
        starts = sum(int(line.get("starts") or 0) for line in lines)
        sv = primary.get("save_pct")
        gaa = primary.get("gaa")
        if starts:
            out["starts"] = starts
        if sv is not None:
            try:
                raw_sv = float(sv)
                if raw_sv > 1.5:
                    raw_sv = raw_sv / 100.0
                eq_sv = _dev_nhl_eq_save_pct(raw_sv, league)
                out["raw_save_pct"] = round(raw_sv, 3)
                out["save_pct"] = round(eq_sv, 3)
                # .915 in the AHL or the CHL is an ordinary season, not an NHL .915.
                out["goalie_modest"] = (not _dev_is_nhl_league(league)) and eq_sv < 0.912
            except (TypeError, ValueError):
                pass
        if gaa is not None:
            try:
                out["gaa"] = round(float(gaa), 2)
            except (TypeError, ValueError):
                pass
        if gp:
            out["workload"] = starts or gp
    return out


def _dev_league_adjusted_context(player: Any, season_stats: Dict[str, Any]) -> Dict[str, Any]:
    try:
        from services.unsigned_prospect_development import _league_quality

        lid = str(
            season_stats.get("league")
            or getattr(player, "current_league_id", "")
            or getattr(player, "development_path", "")
            or ""
        )
        lq = float(_league_quality(lid))
        gp = int(season_stats.get("gp", 0) or 0)
        ppg = float(season_stats.get("ppg", 0) or 0)
        out: Dict[str, Any] = {"league_quality": round(lq, 2)}
        if gp >= 10 and ppg > 0:
            out["production_rate"] = round(ppg * lq, 2)
        prod = float(getattr(player, "production_score", 0) or getattr(player, "ppg", 0) or 0)
        if prod > 0 and gp >= 10:
            out["production_score"] = round(prod, 2)
        return out
    except Exception:
        return {}


def _dev_build_reasons(
    player: Any,
    session: FranchiseSession,
    *,
    trend: str,
    ovr_delta: float,
    attr_deltas: Dict[str, float],
    season_stats: Dict[str, Any],
    league_ctx: Dict[str, Any],
) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    # Equal gains are common; break ties per player so the same two attributes
    # are not named for every row in dict order.
    _pid = str(getattr(player, "id", "") or getattr(player, "name", ""))
    pos_deltas = sorted(
        ((k, v) for k, v in attr_deltas.items() if v > 0 and _dev_is_skill_attr(k)),
        key=lambda x: (-round(x[1], 2), zlib.crc32(f"{_pid}:{x[0]}".encode())),
    )
    neg_deltas = sorted(
        ((k, v) for k, v in attr_deltas.items() if v < 0 and _dev_is_skill_attr(k)),
        key=lambda x: x[1],
    )
    injured = bool(getattr(player, "injured", False) or getattr(player, "injury_flag", False))
    gp = int(season_stats.get("gp", 0) or 0)

    if trend not in (_DEV_TREND_REGRESSED,) and ovr_delta >= -0.1:
        if len(pos_deltas) >= 2:
            reasons.append(f"{_dev_attr_label(pos_deltas[0][0])} and {_dev_attr_label(pos_deltas[1][0])} improved")
        elif len(pos_deltas) == 1:
            reasons.append(f"{_dev_attr_label(pos_deltas[0][0])} improved")

    if league_ctx.get("production_rate") and float(league_ctx["production_rate"]) >= 0.55 and trend in (
        _DEV_TREND_IMPROVED,
        _DEV_TREND_BREAKOUT,
    ):
        lid = str(season_stats.get("league", "") or "").upper()
        if "AHL" in lid:
            reasons.append("Strong AHL production accelerated readiness")
        elif gp >= 20:
            reasons.append("League production supported development")

    if gp > 0 and gp < 15 and _dev_player_age(player) <= 24 and trend == _DEV_TREND_STALLED:
        reasons.append("Limited games slowed development")

    if injured and neg_deltas:
        skate_keys = [k for k, _ in neg_deltas if "skat" in k.lower() or "speed" in k.lower()]
        if skate_keys:
            reasons.append("Injury reduced skating growth")
        elif trend == _DEV_TREND_REGRESSED:
            reasons.append("Injury limited offseason gains")

    if _dev_player_age(player) >= 27 and trend == _DEV_TREND_REGRESSED and ovr_delta < 0:
        reasons.append("Regression driven by age decline")

    if _dev_is_goalie(player) and _dev_player_age(player) < 23 and _dev_readiness_tier(player, _dev_readiness_score_raw(player)) in (
        _DEV_READINESS_LONG_TERM,
        _DEV_READINESS_DEVELOPING,
    ):
        reasons.append("Goalie development remains long-term")

    dev_type = str(getattr(player, "dev_type", "") or getattr(player, "_dev_archetype", "") or "").lower()
    if "late_bloomer" in dev_type and ovr_delta >= 0.5 and _dev_player_age(player) >= 22:
        reasons.append("Late-bloomer growth exceeded expectations")

    if trend == _DEV_TREND_STALLED and not reasons:
        reasons.append("Development plateaued this cycle")

    if trend == _DEV_TREND_REGRESSED and ovr_delta < -0.3 and not reasons:
        if len(neg_deltas) >= 2:
            reasons.append(f"{_dev_attr_label(neg_deltas[0][0])} and {_dev_attr_label(neg_deltas[1][0])} declined")
        elif len(neg_deltas) == 1:
            reasons.append(f"{_dev_attr_label(neg_deltas[0][0])} declined")
        else:
            reasons.append("Overall skills declined this cycle")

    if trend == _DEV_TREND_STABLE and not reasons and abs(ovr_delta) < 0.2:
        reasons.append("Maintained current development level")

    trimmed = [r for r in reasons if r and len(r.split()) <= 15]
    if not trimmed:
        return "", []
    return trimmed[0], trimmed[1:3]


def _dev_notable_category(
    player: Any,
    *,
    trend: str,
    ovr_delta: float,
    readiness_tier: str,
    prev_tier: str,
    attr_deltas: Dict[str, float],
) -> Tuple[bool, str]:
    attr_gain = sum(v for v in attr_deltas.values() if v > 0)
    dev_type = str(getattr(player, "dev_type", "") or "").lower()
    if trend == _DEV_TREND_BREAKOUT and ovr_delta >= 1.0:
        return True, "Top Riser"
    if ovr_delta >= 1.5:
        return True, "Top Riser"
    if trend == _DEV_TREND_REGRESSED and ovr_delta <= -0.5:
        return True, "Regressed"
    if ovr_delta <= -1.0:
        return True, "Regressed"
    if readiness_tier == _DEV_READINESS_NHL_READY and prev_tier != _DEV_READINESS_NHL_READY:
        return True, "Newly NHL Ready"
    if trend == _DEV_TREND_STALLED:
        return True, "Stalled"
    if "late_bloomer" in dev_type and _dev_player_age(player) >= 22 and ovr_delta >= 0.5:
        return True, "Late Bloomer"
    if readiness_tier == _DEV_READINESS_AT_RISK and (trend == _DEV_TREND_REGRESSED or ovr_delta < -0.5):
        return True, "High Risk"
    if attr_gain >= 2.5 and ovr_delta >= 0.4:
        return True, "Top Riser"
    return False, ""


def _dev_append_history(player: Any, record: Dict[str, Any], season: int) -> None:
    hist = getattr(player, "development_history", None)
    if not isinstance(hist, list):
        hist = []
        try:
            setattr(player, "development_history", hist)
        except Exception:
            return
    key_deltas = {
        k: v
        for k, v in sorted(
            (record.get("attribute_deltas") or {}).items(),
            key=lambda x: -abs(x[1]),
        )[:6]
    }
    entry = {
        "season": int(season),
        "previous_ovr": record.get("previous_overall"),
        "new_ovr": record.get("current_overall"),
        "ovr_delta": record.get("overall_delta"),
        "attribute_deltas": key_deltas,
        "development_trend": record.get("development_trend"),
        "league": record.get("current_league_id"),
        "readiness_tier": record.get("readiness_tier"),
        "kind": "offseason_report",
    }
    if hist and isinstance(hist[-1], dict) and int(hist[-1].get("season", -1)) == int(season) and hist[-1].get("kind") == "offseason_report":
        hist[-1] = entry
    else:
        hist.append(entry)


def _dev_validate_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Reject impossible combinations of labels, attribute deltas, and OVR movement."""
    ovr_delta = float(record.get("overall_delta", 0) or 0)
    attr_deltas = dict(record.get("attribute_deltas") or {})
    trend = str(record.get("development_trend") or _DEV_TREND_STABLE)

    # Detect legacy corrupt scaling (uniform ±24–25 on many keys).
    if len(attr_deltas) >= 5:
        rounded = [round(float(v), 1) for v in attr_deltas.values()]
        if len(set(rounded)) == 1 and abs(rounded[0]) >= 20:
            record["attribute_deltas"] = {}
            record["previous_attributes"] = {}
            record["current_attributes"] = {}
            attr_deltas = {}

    # Reconcile trend with authoritative OVR delta.
    attr_sum = sum(v for v in attr_deltas.values() if v > 0)
    attr_neg = sum(v for v in attr_deltas.values() if v < 0)
    expected = _dev_normalize_trend(None, ovr_delta, attr_deltas)
    if trend in (_DEV_TREND_BREAKOUT, _DEV_TREND_REGRESSED) and abs(ovr_delta) < 0.15:
        trend = expected
    elif trend == _DEV_TREND_BREAKOUT and ovr_delta < 0.8:
        trend = expected
    elif trend == _DEV_TREND_REGRESSED and ovr_delta > -0.25:
        trend = expected
    record["development_trend"] = trend

    primary = str(record.get("primary_reason") or "")
    if primary and "improved" in primary.lower() and trend == _DEV_TREND_REGRESSED:
        record["primary_reason"] = ""
        record["secondary_reasons"] = []
    if primary and "declined" in primary.lower() and trend in (_DEV_TREND_IMPROVED, _DEV_TREND_BREAKOUT):
        record["primary_reason"] = ""
        record["secondary_reasons"] = []

    notable_cat = str(record.get("notable_category") or "")
    if notable_cat == "Regressed" and ovr_delta > -0.4:
        record["notable"] = False
        record["notable_category"] = ""
    if notable_cat == "Top Riser" and ovr_delta < 0.35 and attr_sum < 1.0:
        record["notable"] = False
        record["notable_category"] = ""
    if trend == _DEV_TREND_STALLED and abs(ovr_delta) >= 0.5:
        record["notable"] = bool(record.get("notable")) and notable_cat not in ("Stalled", "")

    # Drop readiness headline when regression dominates.
    if (
        record.get("readiness_tier") == _DEV_READINESS_NHL_READY
        and trend == _DEV_TREND_REGRESSED
        and ovr_delta < -0.25
        and attr_neg <= -0.5
    ):
        record["readiness_tier"] = _DEV_READINESS_CLOSE

    return record


def _dev_build_record(
    session: FranchiseSession,
    entry: Dict[str, Any],
    before: Dict[str, Any],
    after: Dict[str, Any],
    *,
    season: int,
) -> Dict[str, Any]:
    player = entry["player"]
    ledger = getattr(player, "development_ledger", None) or {}
    if not isinstance(ledger, dict):
        ledger = {}

    snap_deltas = _dev_attr_deltas(before.get("attributes") or {}, after.get("attributes") or {})
    ledger_deltas = _dev_ledger_attr_deltas(ledger)

    # Integer OVRs everywhere in the Organizational Development Review.
    # Prefer season-start snapshot for cumulative season growth, then ledger, then snap.
    ledger_prev, ledger_cur = _dev_ovr_from_ledger(ledger)
    snap_prev = int(round(float(before.get("overall", 0) or 0)))
    snap_cur = int(round(float(after.get("overall", 0) or 0)))
    season_start = None
    try:
        raw_start = getattr(player, "season_start_ovr", None)
        if raw_start is None:
            raw_start = getattr(player, "_season_start_ovr", None)
        if raw_start is not None:
            season_start = int(round(float(raw_start)))
    except Exception:
        season_start = None
    if season_start is not None and season_start > 0:
        prev_ovr = season_start
        cur_ovr = snap_cur if snap_cur > 0 else int(round(ledger_cur or snap_cur))
        # The start mark can be re-stamped mid-offseason (draft, signing, call-up);
        # then fall back to the earliest reading we hold so the year's growth still shows.
        earliest = [v for v in (ledger_prev, snap_prev) if v]
        if earliest and _dev_player_age(player) <= 23:
            prev_ovr = min(prev_ovr, int(round(min(earliest))))
        ovr_delta = int(cur_ovr - prev_ovr)
    elif ledger_prev is not None:
        prev_ovr = int(round(ledger_prev))
        # Live OVR after any soft-regression / follow-on passes.
        cur_ovr = snap_cur if snap_cur > 0 else int(round(ledger_cur or snap_cur))
        ovr_delta = int(cur_ovr - prev_ovr)
    else:
        prev_ovr = snap_prev
        cur_ovr = snap_cur
        ovr_delta = int(cur_ovr - prev_ovr)

    if snap_deltas:
        attr_deltas = dict(snap_deltas)
        if ledger_deltas:
            for k, v in ledger_deltas.items():
                if k not in attr_deltas or abs(float(attr_deltas.get(k, 0) or 0)) < abs(float(v)):
                    attr_deltas[k] = v
    elif ledger_deltas:
        attr_deltas = dict(ledger_deltas)
    else:
        attr_deltas = {}

    # Round attribute deltas to whole points for the report UI.
    attr_deltas = {
        k: int(round(float(v)))
        for k, v in attr_deltas.items()
        if abs(float(v)) >= 0.5
    }
    attr_deltas = {k: v for k, v in attr_deltas.items() if v != 0}
    readiness_score = _dev_readiness_score_raw(player)
    readiness_tier = _dev_readiness_tier(player, readiness_score)
    prev_tier = _dev_readiness_tier(player, float(before.get("readiness_score", 0) or 0))
    season_stats = _dev_season_stats(session, player)
    trend = _dev_normalize_trend(
        player,
        ovr_delta,
        attr_deltas,
        session=session,
        season_stats=season_stats,
    )
    league_ctx = _dev_league_adjusted_context(player, season_stats)
    primary, secondary = _dev_build_reasons(
        player,
        session,
        trend=trend,
        ovr_delta=ovr_delta,
        attr_deltas=attr_deltas,
        season_stats=season_stats,
        league_ctx=league_ctx,
    )
    notable, notable_category = _dev_notable_category(
        player,
        trend=trend,
        ovr_delta=ovr_delta,
        readiness_tier=readiness_tier,
        prev_tier=prev_tier,
        attr_deltas=attr_deltas,
    )
    # Keep only attributes that moved (plus a tiny floor set) — avoids huge/unsafe dumps.
    changed_keys = set(attr_deltas.keys())
    prev_attrs = {
        k: v for k, v in (before.get("attributes") or {}).items() if k in changed_keys
    }
    cur_attrs = {
        k: v for k, v in (after.get("attributes") or {}).items() if k in changed_keys
    }
    record = {
        "player_id": entry["player_id"],
        "organization_id": entry["organization_id"],
        "player_name": _dev_player_name(player),
        "position": _dev_player_position(player),
        "age": _dev_player_age(player),
        "contract_status": after.get("contract_status") or before.get("contract_status") or "",
        "signed": bool(entry.get("signed")),
        "previous_team_id": str(before.get("team_id", "") or ""),
        "current_team_id": str(after.get("team_id", "") or entry.get("team_id", "")),
        "previous_league_id": str(before.get("league_id", "") or ""),
        "current_league_id": str(after.get("league_id", "") or entry.get("league_id", "")),
        "previous_overall": prev_ovr,
        "current_overall": cur_ovr,
        "overall_delta": ovr_delta,
        "previous_attributes": prev_attrs,
        "current_attributes": cur_attrs,
        "attribute_deltas": attr_deltas,
        "potential": after.get("potential") or before.get("potential") or 0,
        "development_phase": _dev_development_phase(player),
        "development_trend": trend,
        "readiness_tier": readiness_tier,
        "readiness_score": readiness_score,
        "primary_reason": primary,
        "secondary_reasons": secondary,
        "season_stats": season_stats,
        "league_adjusted_context": league_ctx,
        "goalie": _dev_is_goalie(player),
        "notable": notable,
        "notable_category": notable_category,
        "org_group": entry.get("org_group", ""),
        "pool": entry.get("pool", ""),
        "team_name": (
            _dev_franchise_team_name(session)
            if (
                str(entry.get("league_id") or "").upper() in ("NHL", "AHL", "ECHL")
                or str(entry.get("org_group") or "").startswith("NHL")
                or str(entry.get("pool") or "").lower() in ("nhl", "ahl", "echl")
            )
            else str(entry.get("team_name", "") or "")
        ),
        "report_season": int(season),
        "development_history": _dev_compact_history(player),
    }
    _dev_append_history(player, record, season)
    return _dev_validate_record(record)


def _dev_compact_history(player: Any) -> List[Dict[str, Any]]:
    hist = getattr(player, "development_history", None)
    if not isinstance(hist, list):
        return []
    rows: List[Dict[str, Any]] = []
    for item in hist:
        if not isinstance(item, dict):
            continue
        if item.get("kind") not in ("offseason_report", None) and "ovr_delta" not in item:
            continue
        prev = item.get("previous_ovr", item.get("ovr_before"))
        new = item.get("new_ovr", item.get("ovr_after"))
        if prev is None and new is None:
            continue
        # History / ledger may store 0–1; promote to display if clearly fractional.
        try:
            prev_raw = float(prev) if prev is not None else None
            new_raw = float(new) if new is not None else None
        except Exception:
            continue
        if prev_raw is not None and abs(prev_raw) <= 1.5:
            prev_f = int(round(prev_raw * 99.0))
        else:
            prev_f = int(round(prev_raw)) if prev_raw is not None else None
        if new_raw is not None and abs(new_raw) <= 1.5:
            new_f = int(round(new_raw * 99.0))
        else:
            new_f = int(round(new_raw)) if new_raw is not None else None
        delta = item.get("ovr_delta")
        if delta is None and prev_f is not None and new_f is not None:
            delta = int(new_f - prev_f)
        else:
            try:
                d_raw = float(delta) if delta is not None else None
                if d_raw is not None and abs(d_raw) <= 1.5 and prev_f is not None and new_f is not None:
                    delta = int(new_f - prev_f)
                elif d_raw is not None:
                    delta = int(round(d_raw))
                else:
                    delta = None
            except Exception:
                delta = None
        rows.append(
            {
                "season": item.get("season"),
                "previous_ovr": prev_f,
                "new_ovr": new_f,
                "ovr_delta": delta,
                "development_trend": item.get("development_trend"),
                "readiness_tier": item.get("readiness_tier"),
                "league": item.get("league"),
            }
        )
    return rows[-5:]


def _run_user_org_depth_progression(session: FranchiseSession, season_id: int) -> None:
    from app.sim_engine.progression import run_player_progression

    entries = _dev_collect_org_entries(session)
    rng = session.sim.rng
    for entry in entries:
        pool = str(entry.get("pool") or "")
        # Unsigned rights still grow. NHL roster players are on the roster pass.
        if pool == "nhl":
            continue
        player = entry["player"]
        try:
            _dev_stamp_season_production(session, player)
            setattr(player, "_active_dev_season", season_id)
            setattr(player, "_dev_source_path", f"org_{pool}")
            run_player_progression(
                player,
                rng,
                season_id=season_id,
                source_path=f"org_{pool}",
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


def _run_league_minor_progression(session: FranchiseSession, season_id: int) -> int:
    """CPU clubs get the same year-end development as the user's organization.

    AHL, ECHL, the prospect pool, and rights-held juniors on CHL / NCAA / Europe
    clubs all run. The user's org is handled in ``_run_user_org_depth_progression``.
    The season grade (boom / good / alright / meh) is the same function for both,
    so a CPU prospect cannot outgrow the year his stats earned, and he is not
    left at his draft-day overall when the user prospect climbs.
    """
    from app.sim_engine.progression import run_player_progression

    rng = session.sim.rng
    uid = str(getattr(session, "user_team_id", "") or "")
    league = getattr(getattr(session, "sim", None), "league", None)
    n = 0
    seen: set = set()

    def _one(player: Any, pool: str) -> None:
        nonlocal n
        if player is None or getattr(player, "retired", False):
            return
        key = id(player)
        if key in seen:
            return
        seen.add(key)
        led = getattr(player, "development_ledger", None)
        if isinstance(led, dict) and led.get("development_applied") and str(led.get("season")) == str(season_id):
            return
        try:
            _dev_stamp_season_production(session, player)
            setattr(player, "_active_dev_season", season_id)
            setattr(player, "_dev_source_path", f"cpu_{pool}")
            run_player_progression(player, rng, season_id=season_id, source_path=f"cpu_{pool}")
            n += 1
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    for team in list(getattr(league, "teams", None) or []):
        if str(getattr(team, "team_id", "") or getattr(team, "id", "") or "") == uid:
            continue  # user org runs in _run_user_org_depth_progression
        for attr, pool in (
            ("ahl_roster", "ahl"),
            ("echl_roster", "echl"),
            ("prospect_pool", "prospects"),
            ("prospects", "prospects"),
        ):
            for player in list(getattr(team, attr, None) or []):
                _one(player, pool)
    for block in getattr(league, "development_leagues", None) or []:
        if not isinstance(block, dict):
            continue
        for tm in block.get("teams") or []:
            for player in tm.get("players") or []:
                rights = str(
                    getattr(player, "nhl_rights_team_id", None)
                    or getattr(player, "rights_team_id", None)
                    or ""
                )
                if not rights or rights == uid:
                    continue
                _one(player, "development")
    return n


def _dev_reset_season_production(player: Any) -> None:
    """No games anywhere this year: neutral, not last year's NHL call-up."""
    for key, value in (
        ("games_played", 0),
        ("gp", 0),
        ("production_score", 0.5),
        ("recent_performance_score", 0.5),
        ("points_signal", 0.5),
        ("production", 0.5),
        ("toi_quality", 0.5),
        ("_toi_quality", 0.5),
        ("_dev_season_points", 0),
        ("_dev_expected_season_points", 0.0),
        ("_dev_season_points_surplus", 0.0),
        ("_dev_usage_factor", 1.0),
        ("_dev_pp_share", 0.0),
        ("_dev_nhl_eq_ppg", 0.0),
        ("_dev_growth_league", ""),
        ("_dev_age_ppg_factor", 1.0),
        ("_dev_goalie_modest", False),
        ("_dev_scales_from_stamp", False),
        ("_dev_breakout_momentum", 0.0),
    ):
        try:
            setattr(player, key, value)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


def _dev_stamp_season_production(session: FranchiseSession, player: Any) -> None:
    """Feed this year's merged season line into growth. Always writes, including a reset."""
    line = getattr(player, "_prospect_season_stats", None)
    stamp = (
        getattr(session, "season_calendar_year", 0), getattr(session, "calendar_cursor", 0),
        getattr(session, "_stats_revision", 0), getattr(session, "phase", ""),
        getattr(session, "_prospect_stats_synced_iso", ""), line.get("gp") if isinstance(line, dict) else None,
        getattr(player, "gp", None),
    )
    # The growth passes run back to back on the same day: nothing to stamp the second time.
    if stamp == getattr(player, "_dev_stamped", None):
        return
    stats = _dev_season_stats(session, player)
    # Two passes a day (the tick, then the farm catch-up) stamp the same 5,000 players. If
    # his season line, his ratings and what the first pass wrote are all as it left them,
    # the second pass writes the same values again.
    day = stamp[:4]
    held = _STAMPED_TODAY.get(id(player))
    if held is not None and held[0] is player and held[1] == day and held[2] == stats and held[3] == _dev_stamp_state(player):
        player._dev_stamped = stamp[:-1] + (getattr(player, "gp", None),)
        return
    try:
        _dev_stamp_season_line(session, player, stats)
    finally:
        player._dev_stamped = stamp[:-1] + (getattr(player, "gp", None),)
        if len(_STAMPED_TODAY) > 12000:
            _STAMPED_TODAY.clear()
        _STAMPED_TODAY[id(player)] = (player, day, stats, _dev_stamp_state(player))


#: id(player) -> (player, day, season line, state after the stamp). Process memory only.
_STAMPED_TODAY: Dict[int, Any] = {}


def _dev_stamp_state(player: Any) -> tuple:
    """Everything ``_dev_stamp_season_line`` reads from or writes to the player, bar the season line."""
    d = player.__dict__
    ratings = d.get("ratings")
    ident = d.get("identity")
    return (
        tuple(ratings.values()) if isinstance(ratings, dict) else None,
        [d.get(k) for k in _STAMP_FIELDS],
        [getattr(ident, k, None) for k in ("position", "height_cm", "weight_kg", "age")],
    )


_STAMP_FIELDS = (
    "gp", "games_played", "production_score", "recent_performance_score", "points_signal", "production",
    "toi_quality", "_toi_quality", "playstyle", "player_type", "archetype", "_identity_committed",
    "_body_maturation_changed", "_dev_growth_league", "_dev_usage_factor", "_dev_pp_share", "_dev_nhl_eq_ppg",
    "_dev_age_ppg_factor", "_dev_goalie_modest", "_dev_toi_sec", "_dev_save_pct", "_dev_gsax",
    "_dev_season_points", "_dev_expected_season_points", "_dev_season_points_surplus", "_dev_breakout_momentum",
    "_dev_plus_minus", "_dev_blocks", "_dev_xgf_pct", "_dev_cf", "_dev_pk_share",
)


def _dev_stamp_season_line(session: FranchiseSession, player: Any, stats: Dict[str, Any]) -> None:
    gp = int(stats.get("gp", 0) or 0)
    if gp <= 0:
        _dev_reset_season_production(player)
        return
    try:
        # Season production stamp — replace, never accumulate across years.
        setattr(player, "games_played", int(gp))
        setattr(player, "gp", int(gp))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    league = str(stats.get("league") or "")
    # AHL and junior growth read the raw counting line. The NHL-equivalent
    # point total is for the NHL scale only, and it left minor-league seasons
    # looking empty.
    if league and "NHL" not in league.upper() and int(gp) > 0:
        # Copy only the minor-league line itself (e.g. the AHL ledger) onto the prospect
        # line. Writing the merged NHL+AHL+junior total here fed it back into the next
        # merge, so every development pass added the other leagues' games again
        # (a USHL defenceman reached 1,329 GP).
        try:
            src_line = None
            for row in list(stats.get("lines") or []):
                if str(row.get("league") or "") == league and str(row.get("source") or "") != "prospect":
                    if src_line is None or int(row.get("gp") or 0) > int(src_line.get("gp") or 0):
                        src_line = row
            existing = getattr(player, "_prospect_season_stats", None)
            have = int(existing.get("gp") or 0) if isinstance(existing, dict) else 0
            if src_line is not None and have < int(src_line.get("gp") or 0):
                setattr(
                    player,
                    "_prospect_season_stats",
                    {
                        "gp": int(src_line.get("gp") or 0),
                        "goals": int(src_line.get("goals") or 0),
                        "assists": int(src_line.get("assists") or 0),
                        "points": int(src_line.get("points") or 0),
                        "league": league,
                        "save_pct": stats.get("raw_save_pct") or stats.get("save_pct"),
                    },
                )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        setattr(player, "_dev_growth_league", league)
        setattr(player, "_dev_usage_factor", float(stats.get("usage_factor") or 1.0))
        setattr(player, "_dev_pp_share", float(stats.get("pp_share") or 0.0))
        setattr(player, "_dev_nhl_eq_ppg", float(stats.get("nhl_eq_ppg") or 0.0))
        setattr(player, "_dev_age_ppg_factor", float(stats.get("age_ppg_factor") or 1.0))
        setattr(player, "_dev_goalie_modest", bool(stats.get("goalie_modest")))
        setattr(player, "_dev_scales_from_stamp", True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    toi_sec = int(stats.get("toi_sec") or stats.get("toi_total_sec") or 0)
    try:
        setattr(player, "_dev_toi_sec", int(toi_sec))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if toi_sec > 0:
        avg_min = toi_sec / float(gp) / 60.0
        toi_q = _dev_toi_quality_for_league(
            avg_min,
            league,
            goalie=_dev_is_goalie(player),
            defense=_dev_is_defense(player),
        )
        try:
            setattr(player, "toi_quality", round(toi_q, 3))
            setattr(player, "_toi_quality", round(toi_q, 3))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    else:
        try:
            setattr(player, "toi_quality", 0.5)
            setattr(player, "_toi_quality", 0.5)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if _dev_is_goalie(player):
        sv = float(stats.get("save_pct") or stats.get("sv_pct") or 0.0)
        if sv > 1.5:
            sv = sv / 100.0
        # .900 → ~0.55, .920 → ~0.78, .930 → ~0.90
        score = 0.35 + max(0.0, (sv - 0.880) * 8.5) if sv > 0 else 0.5
        try:
            if sv > 0:
                setattr(player, "_dev_save_pct", round(float(sv), 4))
            gsax = stats.get("gsax", stats.get("gsaa"))
            if gsax is not None:
                setattr(player, "_dev_gsax", float(gsax))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    else:
        # Score the NHL-equivalent rate, not raw junior points. Checkpoints use the same points.
        for src, dest in (
            ("plus_minus", "_dev_plus_minus"),
            ("blocks", "_dev_blocks"),
            ("gf_on", "_dev_gf_on"),
            ("ga_on", "_dev_ga_on"),
            ("xga", "_dev_xga"),
            ("xgf_pct", "_dev_xgf_pct"),
            ("cf", "_dev_cf"),
            ("ca", "_dev_ca"),
            ("pp_points", "_dev_pp_points"),
            ("pk_share", "_dev_pk_share"),
        ):
            if stats.get(src) is not None:
                setattr(player, dest, stats.get(src))
        ppg = float(stats.get("nhl_eq_ppg") or 0.0)
        eq_pts = float(stats.get("nhl_eq_points") or 0.0)
        score = 0.32 + ppg * 0.55
        if ppg >= 0.85:
            score = max(score, 0.82)
        if ppg >= 0.95:
            score = max(score, 0.90)
        if ppg >= 1.10:
            score = max(score, 0.95)
        if ppg >= 1.15:
            score = max(score, 0.98)
        try:
            from app.sim_engine.progression.development import (
                expected_season_points_for_player,
                season_points_surplus_vs_expectation,
                _SEASON_SURPLUS_POINTS_BUFFER,
            )

            exp_pts = expected_season_points_for_player(player, gp)
            surplus = season_points_surplus_vs_expectation(player, int(round(eq_pts)), gp, expected=exp_pts)
            if surplus > 0:
                # Shots that happened to go in do not make him a better player.
                from app.sim_engine.progression.career_year import lasting_share

                surplus *= lasting_share(player)
            setattr(player, "_dev_season_points", int(round(eq_pts)))
            setattr(player, "_dev_expected_season_points", round(exp_pts, 2))
            setattr(player, "_dev_season_points_surplus", round(surplus, 2))
            gp_scale = max(0.45, min(1.0, float(gp) / 82.0))
            if surplus >= 8.0 * gp_scale:
                score = max(score, min(0.98, 0.68 + surplus * 0.0035))
            if surplus >= _SEASON_SURPLUS_POINTS_BUFFER * gp_scale:
                prev_mom = float(getattr(player, "_dev_breakout_momentum", 0.0) or 0.0)
                bump = min(
                    0.92,
                    0.28 + (surplus - _SEASON_SURPLUS_POINTS_BUFFER * gp_scale) * 0.012,
                )
                setattr(player, "_dev_breakout_momentum", max(prev_mom, bump))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    score = max(0.22, min(0.98, float(score)))
    for key in ("production_score", "recent_performance_score", "points_signal", "production"):
        try:
            setattr(player, key, score)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from app.sim_engine.generation.prospect_identity import refresh_player_identity

        refresh_player_identity(player, stats=stats, min_gp=8)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _dev_season_gap_ovr(player: Any) -> float:
    """Runway to potential in display OVR points."""
    try:
        from services.franchise_sim import _player_ovr99

        ovr = float(_player_ovr99(player))
    except Exception:
        ovr = 0.0
    pot = float(_dev_player_potential_display(player) or 0)
    return max(0.0, pot - ovr)


def _dev_expected_display_growth(player: Any) -> float:
    """Individualized expected displayed OVR growth for catch-up comparisons."""
    try:
        from app.sim_engine.progression.development import (
            calculate_season_growth_budget,
            resolve_development_profile,
            _SEASON_END_POOL_SHARE,
        )

        profile = resolve_development_profile(player)
        # Deterministic mid-noise estimate (no RNG) via phase NORMAL budget.
        class _FixedRng:
            def uniform(self, a, b):
                return (float(a) + float(b)) * 0.5

            def random(self):
                return 0.5

            def choice(self, seq):
                return seq[0] if seq else None

        budget = calculate_season_growth_budget(
            player, None, profile, rng=_FixedRng(), dev_phase="NORMAL"
        )
        # Season-end pool only — mid-season is separate.
        return max(0.0, float(budget) * 99.0 * float(_SEASON_END_POOL_SHARE))
    except Exception:
        gap = _dev_season_gap_ovr(player)
        age = int(_dev_player_age(player) or 99)
        if age <= 20 and gap >= 10:
            return 4.5
        if age <= 23 and gap >= 7:
            return 3.5
        if gap >= 4:
            return 2.5
        return 1.5


def _dev_needs_growth_catchup(player: Any) -> bool:
    """True when actual growth falls materially below individualized expected growth."""
    age = int(_dev_player_age(player) or 99)
    if age > 28:
        return False
    if _dev_season_gap_ovr(player) < 3.0:
        return False
    ledger = getattr(player, "development_ledger", None) or {}
    if not isinstance(ledger, dict) or not ledger.get("development_applied"):
        return True
    lp, lc = _dev_ovr_from_ledger(ledger)
    if lp is None or lc is None:
        return True
    actual = float(lc) - float(lp)
    # Prefer season-start cumulative if present.
    try:
        start = getattr(player, "season_start_ovr", None)
        if start is None:
            start = getattr(player, "_season_start_ovr", None)
        if start is not None:
            from services.franchise_sim import _player_ovr99

            actual = float(_player_ovr99(player)) - float(start)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    expected = _dev_expected_display_growth(player)
    # Catch up when shortfall is large (design §12) — not a universal +1.5 gate.
    if expected <= 1.0:
        return actual < 0.75
    return actual < (expected * 0.55)


def _run_development_growth_catchup(session: FranchiseSession, season_id: int) -> int:
    """
    Re-open development for players who already ran under the old tiny budgets
    (or stalled to ~0) despite real potential runway. Preserves season-start OVR.
    """
    from app.sim_engine.entities.player import player_current_ovr_01
    from app.sim_engine.progression.development import apply_player_development
    from app.sim_engine.progression.potential import ensure_development_ledger

    rng = session.sim.rng
    touched = 0
    seen: set = set()

    def _one(player: Any) -> None:
        nonlocal touched
        if player is None or getattr(player, "retired", False):
            return
        pid = _dev_player_id(player)
        if not pid or pid.lower() in seen:
            return
        seen.add(pid.lower())
        _dev_stamp_season_production(session, player)
        if not _dev_needs_growth_catchup(player):
            return
        try:
            setattr(player, "_active_dev_season", season_id)
            ledger = ensure_development_ledger(player, season_id)
            # Catchup is a single corrective pass — never reopen every stage entry.
            if ledger.get("catchup_applied"):
                return
            orig_before = ledger.get("ovr_before")
            if orig_before is None:
                orig_before = float(player_current_ovr_01(player))
            prev_attrs = dict(ledger.get("attribute_deltas") or {})
            ledger["development_applied"] = False
            apply_player_development(player, rng)
            ledger = getattr(player, "development_ledger", None) or ledger
            if not isinstance(ledger, dict):
                return
            ledger["ovr_before"] = float(orig_before)
            merged = {str(k): float(v) for k, v in prev_attrs.items()}
            for k, v in (ledger.get("attribute_deltas") or {}).items():
                merged[str(k)] = float(merged.get(str(k), 0.0)) + float(v)
            ledger["attribute_deltas"] = merged
            try:
                ledger["ovr_after"] = float(player_current_ovr_01(player))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            ledger["source_path"] = "apply_player_development:catchup_v5"
            ledger["catchup_applied"] = True
            ledger["development_applied"] = True
            try:
                setattr(player, "development_ledger", ledger)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            touched += 1
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    league = getattr(getattr(session, "sim", None), "league", None)
    for team in list(getattr(league, "teams", None) or []):
        for p in getattr(team, "roster", None) or []:
            _one(p)
    for entry in _dev_collect_org_entries(session):
        if str(entry.get("pool") or "") == "nhl":
            continue
        _one(entry.get("player"))
    return touched


def _dev_summary_line(summary: Dict[str, Any]) -> str:
    parts = []
    if summary.get("improved"):
        parts.append(f"{summary['improved']} improved")
    if summary.get("nhl_ready"):
        parts.append(f"{summary['nhl_ready']} NHL ready")
    if summary.get("stalled"):
        parts.append(f"{summary['stalled']} stalled")
    if summary.get("regressed"):
        parts.append(f"{summary['regressed']} regressed")
    return " · ".join(parts) if parts else "No notable movement"


_DEV_ENRICH_VERSION = 1


def _dev_fix_attr_values(rec: Dict[str, Any], player: Any) -> None:
    """Attribute before/after that agree with the logged delta.

    Year-end progression often runs before the report snapshots, so the "before"
    snapshot already holds the grown (often 99-capped) value while the ledger keeps
    the real applied delta. That printed "99 -> 99 (+5)". Rebuild before = after - delta
    and drop ledger pseudo-keys (e.g. season_display_settle) that are not ratings.
    """
    deltas = rec.get("attribute_deltas") or {}
    if not isinstance(deltas, dict) or not deltas:
        return
    ratings = getattr(player, "ratings", None) if player is not None else None
    ratings = ratings if isinstance(ratings, dict) else {}
    cur_src = dict(rec.get("current_attributes") or {})
    clean: Dict[str, int] = {}
    prev_out: Dict[str, float] = {}
    cur_out: Dict[str, float] = {}
    for key, raw_d in deltas.items():
        try:
            d = int(round(float(raw_d)))
        except Exception:
            continue
        if d == 0 or not _dev_is_skill_attr(key):
            continue
        after = None
        if key in ratings:
            try:
                after = float(ratings[key])
                if after <= 1.5:
                    after *= 99.0
            except Exception:
                after = None
        if after is None and key in cur_src:
            try:
                after = float(cur_src[key])
            except Exception:
                after = None
        if after is None:
            if ratings:
                # Not a rating on this player (ledger bookkeeping key) - drop it.
                continue
            clean[key] = d
            continue
        after_i = int(round(max(20.0, min(99.0, after))))
        before_i = int(max(1, min(99, after_i - d)))
        clean[key] = after_i - before_i
        if clean[key] == 0:
            clean.pop(key, None)
            continue
        prev_out[key] = before_i
        cur_out[key] = after_i
    rec["attribute_deltas"] = clean
    rec["previous_attributes"] = prev_out
    rec["current_attributes"] = cur_out


def _dev_growth_drivers(rec: Dict[str, Any], player: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Real inputs behind the year's growth, read from the player and his season line."""
    drivers: List[Dict[str, Any]] = []

    def add(key: str, label: str, value: str, effect: str, tone: str = "neutral") -> None:
        drivers.append({"key": key, "label": label, "value": value, "effect": effect, "tone": tone})

    age = int(rec.get("age") or _dev_player_age(player) or 0)
    phase = str(rec.get("development_phase") or "")
    if age:
        if age <= 23:
            eff, tone = "Peak growth years (18-23): the age curve adds the most here.", "good"
        elif age <= 26:
            eff, tone = "Steady growth window; gains slow after 26.", "good"
        elif age <= 29:
            eff, tone = "Prime: ratings mostly hold, small gains need production.", "neutral"
        else:
            eff, tone = "Past 30 the age curve pulls ratings down a little each year.", "bad"
        add("age", "Age curve", f"{age}{' · ' + phase if phase else ''}", eff, tone)

    try:
        pot = int(round(float(rec.get("potential") or 0)))
        prev = int(round(float(rec.get("previous_overall") or 0)))
    except Exception:
        pot, prev = 0, 0
    if pot and prev:
        gap = pot - prev
        if gap >= 6:
            eff, tone = "Lots of room under his ceiling, so the growth budget was large.", "good"
        elif gap >= 2:
            eff, tone = "Some room left; growth slows as he nears the ceiling.", "neutral"
        else:
            eff, tone = "At or near his ceiling; only production can push him past it.", "neutral"
        add("runway", "Room to potential", f"{max(0, gap)} (started {prev}, POT {pot})", eff, tone)

    ss = rec.get("season_stats") if isinstance(rec.get("season_stats"), dict) else {}
    gp = int(ss.get("gp") or 0)
    avg_toi = ss.get("avg_toi_min")
    pp_share = float(ss.get("pp_share") or 0.0)
    usage = ss.get("usage_factor")
    role = str(getattr(player, "role", "") or "").replace("_", " ").strip()
    if gp or avg_toi or role:
        bits = []
        if avg_toi:
            mins = float(avg_toi)
            bits.append(f"{int(mins)}:{int(round((mins % 1) * 60)):02d} TOI/GP")
        if pp_share > 0:
            bits.append(f"{round(pp_share * 100)}% of TOI on PP")
        if role:
            bits.append(role.title())
        if gp:
            bits.append(f"{gp} GP")
        try:
            u = float(usage) if usage is not None else None
        except Exception:
            u = None
        if u is not None and u >= 1.0:
            eff, tone = "Big minutes for his slot sped up development.", "good"
        elif u is not None and u < 0.8:
            eff, tone = "Sheltered minutes slowed growth.", "bad"
        elif gp and gp < 20:
            eff, tone = "Too few games to earn much in-season growth.", "bad"
        else:
            eff, tone = "Normal minutes for his slot.", "neutral"
        add("ice_time", "Ice time & role", " · ".join(bits) or "-", eff, tone)

    surplus = getattr(player, "_dev_season_points_surplus", None)
    if gp and not rec.get("goalie"):
        pts = int(ss.get("points") or 0)
        val = f"{pts} P in {gp} GP ({float(ss.get('ppg') or 0):.2f} P/GP)"
        eq = float(ss.get("nhl_eq_ppg") or 0)
        lg = str(ss.get("league") or "").upper()
        if lg and lg != "NHL" and eq:
            val += f" · {eq:.2f} NHL-eq"
        try:
            s = float(surplus) if surplus is not None else None
        except Exception:
            s = None
        if s is not None:
            val += f" · {s:+.0f} pts vs. expected"
            if s >= 8:
                eff, tone = "Out-scored what his rating predicts - that earns extra growth.", "good"
            elif s <= -8:
                eff, tone = "Scored below what his rating predicts; growth was held back.", "bad"
            else:
                eff, tone = "Production in line with his rating.", "neutral"
        else:
            eff, tone = "Season production feeds the growth budget.", "neutral"
        add("production", "Production", val, eff, tone)
    elif gp and rec.get("goalie"):
        sv = ss.get("save_pct")
        val = f"{gp} GP"
        if sv is not None:
            val += f" · {float(sv):.3f} SV% (NHL-eq)"
        if ss.get("gaa") is not None:
            val += f" · {float(ss['gaa']):.2f} GAA"
        tone = "good" if sv is not None and float(sv) >= 0.912 else ("bad" if sv is not None and float(sv) < 0.900 else "neutral")
        add("production", "Goaltending", val, "Save percentage above .905 (league) earns growth.", tone)

    try:
        from app.sim_engine.progression.development import _get_player_morale  # noqa: WPS433

        morale = float(_get_player_morale(player))
        add(
            "morale", "Morale", f"{round(morale * 100)}/100",
            "Low morale slows growth and can speed decline.",
            "good" if morale >= 0.65 else ("bad" if morale < 0.4 else "neutral"),
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    env = getattr(player, "_dev_env_growth_mult", None)
    coach_q = getattr(player, "coaching_quality", None)
    if env is not None or coach_q is not None:
        bits = []
        tone = "neutral"
        try:
            if env is not None:
                bits.append(f"{float(env):.2f}x growth environment")
                tone = "good" if float(env) >= 1.03 else ("bad" if float(env) < 0.97 else "neutral")
            if coach_q is not None:
                bits.append(f"coaching {round(float(coach_q) * 100)}/100")
        except Exception:
            bits = []
        if bits:
            add("coaching", "Coaching & development staff", " · ".join(bits),
                "Team development plan and coaching quality scale prospect growth.", tone)

    focus: List[str] = []
    try:
        from app.sim_engine.franchise.player_directives import active_directives  # noqa: WPS433

        focus = [
            str((r or {}).get("label") or (r or {}).get("id") or "")
            for r in (active_directives(player) or {}).values()
            if isinstance(r, dict) and str(r.get("id") or "").startswith("habit_develop")
        ]
    except Exception:
        focus = []
    focus = [f for f in focus if f]
    add("focus", "Training focus", ", ".join(focus) if focus else "None set",
        "A focus steers which attributes the year's growth lands in." if focus
        else "No focus set, so growth spread across his archetype's attributes.",
        "good" if focus else "neutral")

    games_left = int(getattr(player, "_world_injury_games_remaining", 0) or 0)
    label = str(getattr(player, "_world_injury_label", "") or "")
    last = getattr(player, "_world_injury_last_log", None)
    if games_left > 0:
        add("injury", "Injury", f"{label or 'Injured'} · {games_left} game{'' if str(games_left) == '1' else 's'} remaining",
            "Time out of the lineup costs games and growth.", "bad")
    elif isinstance(last, dict) and last.get("games"):
        add("injury", "Injury", f"Last: {last.get('tier_label') or last.get('tier') or 'injury'} ({int(last.get('games') or 0)} game{'' if int(last.get('games') or 0) == 1 else 's'}) · healthy now",
            "Recovered; missed games reduce the production that feeds growth.", "neutral")
    else:
        add("injury", "Injury", "Healthy", "No injury on record holding him back.", "good")

    outlook: Dict[str, Any] = {}
    try:
        from app.sim_engine.progression.development import development_outlook  # noqa: WPS433

        o = development_outlook(player) or {}
        if o.get("ok"):
            outlook = {
                "expected": o.get("expected"),
                "range_low": o.get("range_low"),
                "range_high": o.get("range_high"),
                "summary": o.get("summary"),
            }
    except Exception:
        outlook = {}
    return drivers, outlook


def _dev_enrich_report_payload(session: FranchiseSession, payload: Any) -> Any:
    """Idempotent in-place enrichment for the Player Development screen (also fixes cached reports)."""
    if not isinstance(payload, dict) or not payload:
        return payload
    if int(payload.get("_enrich_v", 0) or 0) >= _DEV_ENRICH_VERSION:
        return payload
    try:
        from app.sim_engine.generation.player_headshots import nhl_headshot_fields_from_player  # noqa: WPS433
    except Exception:
        nhl_headshot_fields_from_player = None  # type: ignore
    try:
        from services.franchise_sim import _team_abbr, _display_team
    except Exception:
        _team_abbr = None  # type: ignore
        _display_team = None  # type: ignore

    players: Dict[str, Any] = {}
    team_of: Dict[str, Any] = {}
    league = getattr(getattr(session, "sim", None), "league", None)
    for tm in list(getattr(league, "teams", None) or []):
        for pool_name in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
            for pl in list(getattr(tm, pool_name, None) or []):
                pid = _dev_player_id(pl)
                if pid and pid not in players:
                    players[pid] = pl
                    team_of[pid] = tm
    try:
        for entry in _dev_collect_org_entries(session):
            players.setdefault(str(entry["player_id"]), entry["player"])
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    def abbr_for(tm: Any) -> str:
        if tm is None:
            return ""
        tid = str(getattr(tm, "team_id", "") or getattr(tm, "id", "") or "")
        try:
            if _team_abbr is not None:
                return str(_team_abbr(tm, tid) or "")
        except Exception:
            pass
        return str(getattr(tm, "abbr", "") or getattr(tm, "abbreviation", "") or "")

    uid = str(getattr(session, "user_team_id", "") or "")
    user_team = session.team_by_id.get(uid) if uid else None
    user_abbr = abbr_for(user_team)

    def enrich(rec: Dict[str, Any], *, org: bool) -> None:
        pid = str(rec.get("player_id") or rec.get("id") or "")
        pl = players.get(pid)
        if pl is None:
            return
        try:
            _dev_fix_attr_values(rec, pl)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if nhl_headshot_fields_from_player is not None and not rec.get("nhl_headshot_url"):
            try:
                rec.update(nhl_headshot_fields_from_player(pl) or {})
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        for k in ("headshot_id", "face_variant", "nationality", "nationality_code", "jersey_number"):
            v = getattr(pl, k, None)
            if v is None:
                v = getattr(getattr(pl, "identity", None), k, None)
            if v is not None and k not in rec:
                rec[k] = v if isinstance(v, (int, float, str)) else str(getattr(v, "value", v))
        if not rec.get("team_abbrev"):
            tm = team_of.get(pid)
            in_user_org = org and str(rec.get("org_group") or "").startswith("NHL")
            if in_user_org and user_abbr:
                rec["team_abbrev"] = user_abbr
            elif tm is not None and (not org or in_user_org):
                rec["team_abbrev"] = abbr_for(tm)
        if not org and not rec.get("season_stats"):
            try:
                rec["season_stats"] = _dev_season_stats(session, pl)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        if not rec.get("age"):
            rec["age"] = _dev_player_age(pl)
        if "goalie" not in rec:
            rec["goalie"] = _dev_is_goalie(pl)
        if not rec.get("development_phase"):
            try:
                rec["development_phase"] = _dev_development_phase(pl)
            except Exception:
                pass
        if not rec.get("growth_drivers"):
            try:
                drivers, outlook = _dev_growth_drivers(rec, pl)
                rec["growth_drivers"] = drivers
                if outlook:
                    rec["next_season_outlook"] = outlook
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

    for rec in payload.get("organization_players") or []:
        if isinstance(rec, dict):
            enrich(rec, org=True)
    seen_ids: set = set()
    for key in ("league_risers", "league_fallers", "risers", "fallers"):
        for rec in payload.get(key) or []:
            if isinstance(rec, dict):
                # risers/league_risers share row objects after json_safe? enrich each once by id.
                rid = (key.replace("league_", ""), str(rec.get("player_id") or ""))
                if rid in seen_ids and rec.get("growth_drivers"):
                    continue
                seen_ids.add(rid)
                enrich(rec, org=False)
    if user_abbr:
        payload["user_team_abbrev"] = user_abbr
    if user_team is not None and _display_team is not None:
        try:
            payload["user_team_name"] = str(_display_team(user_team) or "")
        except Exception:
            pass
    payload["_enrich_v"] = _DEV_ENRICH_VERSION
    return payload


def _dev_enrich_report_payload_safe(session: FranchiseSession, payload: Any) -> Any:
    try:
        return _dev_enrich_report_payload(session, payload)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return payload


def _run_offseason_development(session: FranchiseSession) -> Dict[str, Any]:
    from datetime import datetime, timezone

    season_id = int(getattr(session, "season_calendar_year", 2025) or 2025)
    completed = int(getattr(session, "development_report_completed_season", 0) or 0)

    def _safe_payload(raw: Any) -> Dict[str, Any]:
        try:
            from services.json_safe import json_safe

            cleaned = json_safe(raw)
            return cleaned if isinstance(cleaned, dict) else {}
        except Exception:
            return raw if isinstance(raw, dict) else {}

    if completed == season_id and session.development_report_payload:
        session.development_report_payload = _safe_payload(session.development_report_payload)
        cached = session.development_report_payload
        if int(cached.get("schema_version", 1) or 1) >= 5:
            return {"development_report": _dev_enrich_report_payload_safe(session, cached)}
    if getattr(session, "development_report_done", False) and session.development_report_payload:
        payload = _safe_payload(session.development_report_payload)
        session.development_report_payload = payload
        if (
            int(payload.get("report_season", 0) or 0) == season_id
            and int(payload.get("schema_version", 1) or 1) >= 5
        ):
            return {"development_report": _dev_enrich_report_payload_safe(session, payload)}

    import run_sim as rs
    from services.franchise_sim import _player_ovr99

    sim = session.sim
    league = getattr(sim, "league", None)
    teams = list(getattr(league, "teams", None) or [])
    rng = sim.rng

    try:
        # The season's analytics read becomes "last year's numbers" before anyone develops.
        from services.fa_player_analytics import roll_analytics_season

        roll_analytics_season(session)
    except Exception:
        _swallowed_log.debug("analytics roll failed", exc_info=True)

    org_entries = _dev_collect_org_entries(session)
    # Stamp production so growth budgets see real PPG / workload.
    for entry in org_entries:
        try:
            _dev_stamp_season_production(session, entry["player"])
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    before_snapshots: Dict[str, Dict[str, Any]] = {}
    for entry in org_entries:
        player = entry["player"]
        pid = entry["player_id"]
        snap = _dev_snapshot_player(
            player,
            team_id=entry.get("team_id", ""),
            league_id=entry.get("league_id", ""),
        )
        snap["readiness_tier"] = _dev_readiness_tier(player, snap["readiness_score"])
        before_snapshots[pid] = snap

    league_before: Dict[str, float] = {}
    for team in teams:
        for p in getattr(team, "roster", None) or []:
            pid = _dev_player_id(p)
            if not pid:
                continue
            try:
                _dev_stamp_season_production(session, p)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            league_before[pid] = _player_ovr99(p)
            try:
                setattr(p, "_active_dev_season", season_id)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

    if getattr(rs, "_run_player_progression_pass", None) and not getattr(
        session, "_year_end_progression_done", False
    ):
        try:
            rs._run_player_progression_pass(teams, rng, None)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        _run_user_org_depth_progression(session, season_id)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        _run_league_minor_progression(session, season_id)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # Year-end often already applied weak/zero growth under the old formula.
    # Catch up high-runway players (e.g. 84 OVR / 94 POT) so the review isn't flat.
    try:
        _run_development_growth_catchup(session, season_id)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        from app.sim_engine.progression.season_swing import run_season_swing

        run_season_swing(league, season_id, session.sim.rng)
    except Exception:
        _swallowed_log.debug("season swing failed", exc_info=True)

    try:
        # Growth is done: bring the league's talent curve back to where it opened.
        from app.sim_engine.progression.league_level import settle_league_level

        settle_league_level(league, season_id, extra=list(getattr(league, "free_agents", None) or []))
    except Exception:
        _swallowed_log.debug("league level settle failed", exc_info=True)

    unsigned_dev: Dict[str, Any] = {}
    try:
        from services.unsigned_prospect_development import run_unsigned_prospect_development_pass

        unsigned_dev = run_unsigned_prospect_development_pass(session, season_year=season_id)
    except Exception:
        unsigned_dev = {"developed": 0, "results": []}
    try:
        from services.unsigned_prospect_development import enforce_card_potentials

        enforce_card_potentials(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # The year beside him has been paid. Next season starts the count over.
    for team in teams:
        for player in list(getattr(team, "roster", None) or []):
            try:
                if getattr(player, "_transcendent_linemate", False):
                    setattr(player, "_transcendent_linemate", False)
                if getattr(player, "_games_beside_transcendent", 0):
                    setattr(player, "_games_beside_transcendent", 0)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

    risers: List[Dict[str, Any]] = []
    fallers: List[Dict[str, Any]] = []
    for team in teams:
        tname = ""
        try:
            from services.franchise_sim import _display_team

            tname = _display_team(team)
        except Exception:
            tname = str(getattr(team, "name", "") or getattr(team, "city", "") or "")
        for p in getattr(team, "roster", None) or []:
            pid = _dev_player_id(p)
            if not pid:
                continue
            after = _player_ovr99(p)
            before_v = float(league_before.get(pid, after))
            # Prefer true season-start OVR for cumulative year growth display.
            try:
                start = getattr(p, "season_start_ovr", None)
                if start is None:
                    start = getattr(p, "_season_start_ovr", None)
                if start is not None:
                    before_v = float(start)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            # Year-end progression often already applied — recover true delta from ledger.
            ledger = getattr(p, "development_ledger", None) or {}
            lp, lc = _dev_ovr_from_ledger(ledger if isinstance(ledger, dict) else {})
            if before_v == float(league_before.get(pid, after)) and lp is not None and lc is not None:
                before_v = float(lp)
                after = float(lc)
            elif lc is not None:
                after = float(lc)
            diff = after - before_v
            if abs(diff) >= 0.5:
                row = {
                    "player_id": pid,
                    "name": _dev_player_name(p),
                    "player_name": _dev_player_name(p),
                    "position": _dev_player_position(p),
                    "age": _dev_player_age(p),
                    "delta": int(round(diff)),
                    "overall_delta": int(round(diff)),
                    "overall": int(round(after)),
                    "current_overall": int(round(after)),
                    "previous_overall": int(round(before_v)),
                    "team_name": tname,
                    "current_league_id": "NHL",
                    "org_group": "NHL / AHL",
                    "league_id": "NHL",
                    "potential": max(int(round(after)), int(round(_dev_player_potential_display(p) or 0))),
                }
                if isinstance(ledger, dict):
                    row["attribute_deltas"] = {
                        k: int(round(float(v)))
                        for k, v in (_dev_ledger_attr_deltas(ledger) or {}).items()
                        if abs(float(v)) >= 0.5
                    }
                if diff > 0:
                    risers.append(row)
                else:
                    fallers.append(row)

    risers.sort(key=lambda r: -int(r.get("delta", 0) or 0))
    fallers.sort(key=lambda r: int(r.get("delta", 0) or 0))

    organization_players: List[Dict[str, Any]] = []
    for entry in org_entries:
        player = entry["player"]
        pid = entry["player_id"]
        before = before_snapshots.get(pid) or _dev_snapshot_player(
            player,
            team_id=entry.get("team_id", ""),
            league_id=entry.get("league_id", ""),
        )
        after = _dev_snapshot_player(
            player,
            team_id=entry.get("team_id", ""),
            league_id=entry.get("league_id", ""),
        )
        after["readiness_tier"] = _dev_readiness_tier(player, after["readiness_score"])
        record = _dev_build_record(session, entry, before, after, season=season_id)
        organization_players.append(record)

    organization_players.sort(
        key=lambda r: (
            -float(r.get("current_overall", 0) or 0),
            -abs(float(r.get("overall_delta", 0) or 0)),
        )
    )

    prospects_ready = [
        {
            "player_id": r["player_id"],
            "name": r["player_name"],
            "position": r["position"],
            "overall": r["current_overall"],
            "readiness_tier": r["readiness_tier"],
            "readiness_score": r["readiness_score"],
        }
        for r in organization_players
        if r.get("readiness_tier") == _DEV_READINESS_NHL_READY
    ]

    summary = {
        "improved": sum(1 for r in organization_players if r.get("development_trend") in (_DEV_TREND_IMPROVED, _DEV_TREND_BREAKOUT)),
        "nhl_ready": len(prospects_ready),
        "stalled": sum(1 for r in organization_players if r.get("development_trend") == _DEV_TREND_STALLED),
        "regressed": sum(1 for r in organization_players if r.get("development_trend") == _DEV_TREND_REGRESSED),
        "total": len(organization_players),
    }
    summary["line"] = _dev_summary_line(summary)

    payload = {
        "schema_version": 5,
        "report_season": season_id,
        "organization_players": organization_players,
        "league_risers": risers[:48],
        "league_fallers": fallers[:24],
        "prospects_ready": prospects_ready,
        "summary": summary,
        "risers": risers[:48],
        "fallers": fallers[:24],
        "unsigned_prospect_development": unsigned_dev,
        "org_prospect_deltas": list(unsigned_dev.get("results") or [])[:12],
    }
    try:
        from services.json_safe import json_safe

        payload = json_safe(payload)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session.development_report_payload = payload if isinstance(payload, dict) else {}
    session.development_report_done = True
    session.development_report_completed_season = season_id
    session.development_report_generated_at = datetime.now(timezone.utc).isoformat()
    _dev_enrich_report_payload_safe(session, session.development_report_payload)
    return {"development_report": session.development_report_payload}


def _draft_lottery_payload_for_client(session: FranchiseSession) -> Any:
    """Lottery payload with the Lottery Night presentation snapshot (field, prospects)."""
    payload = session.draft_lottery_payload
    try:
        from services.draft_lottery_presentation import ensure_lottery_presentation

        return ensure_lottery_presentation(session, payload)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return payload


def _run_draft_lottery(session: FranchiseSession) -> Dict[str, Any]:
    from services.franchise_sim import (
        _build_standings_rows,
        _display_team,
        invalidate_session_payload_caches,
    )
    from datetime import datetime, timezone

    if session.draft_lottery_done and session.draft_lottery_payload:
        payload = dict(session.draft_lottery_payload)
        if not payload.get("ownership_annotated"):
            try:
                from services.draft_pick_ownership import annotate_lottery_picks_with_ownership

                picks = annotate_lottery_picks_with_ownership(
                    session,
                    list(payload.get("picks") or payload.get("final_order") or payload.get("order") or []),
                )
                payload["picks"] = picks
                payload["final_order"] = picks
                payload["order"] = picks
                payload["ownership_annotated"] = True
                session.draft_lottery_payload = payload
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            from services.draft_lottery_presentation import ensure_lottery_presentation

            payload = ensure_lottery_presentation(session, payload)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return {"draft_lottery": payload}

    sim = session.sim
    standings_rows = _build_standings_rows(session)
    by_points = sorted(standings_rows, key=lambda r: (int(r.get("pts", 0)), -int(r.get("w", 0))))
    playoff_ids: set = set()
    table = getattr(session, "standings", None)
    if table is not None and hasattr(table, "playoff_status_map"):
        try:
            status_map = table.playoff_status_map() or {}
            playoff_ids = {
                str(tid)
                for tid, info in status_map.items()
                if isinstance(info, dict) and info.get("is_playoff_team")
            }
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
            playoff_ids = set()
    # Lottery is the clubs that missed the playoffs. A 13th-place team can miss
    # and a 19th-place team can sneak in as a wild card. Points rank is only a
    # fallback when the standings table has no playoff classification.
    if playoff_ids:
        missed = [row for row in by_points if str(row.get("team_id") or "") not in playoff_ids]
    else:
        missed = list(by_points)
    ordered = missed[:16]
    pre_lottery_order: List[Dict[str, Any]] = []
    for i, row in enumerate(ordered, start=1):
        tid = str(row.get("team_id", ""))
        tm = session.team_by_id.get(tid)
        pre_lottery_order.append({
            "lottery_rank": i,
            "team_id": tid,
            "team_name": _display_team(tm) if tm else tid,
            "points": int(row.get("pts", 0)),
            "wins": int(row.get("w", 0)),
            "record": {
                "gp": int(row.get("gp", 0) or 0),
                "w": int(row.get("w", 0) or 0),
                "l": int(row.get("l", 0) or 0),
                "otl": int(row.get("otl", 0) or 0),
                "pts": int(row.get("pts", 0) or 0),
                **({"gf": int(row.get("gf") or 0)} if row.get("gf") is not None else {}),
                **({"ga": int(row.get("ga") or 0)} if row.get("ga") is not None else {}),
            },
        })

    picks: List[Dict[str, Any]] = []
    draw_results: List[Dict[str, Any]] = []
    seed = _stable_hash(
        (
            int(session.season_calendar_year),
            int(getattr(sim.rng, "getstate", lambda: (0,))()[1][0] if hasattr(sim.rng, "getstate") else 0),
        )
    ) % (2**31)
    try:
        from app.sim_engine.draft.draft_lottery import LotteryTeam, run_draft_lottery

        lot_teams = [
            LotteryTeam(team_id=str(row.get("team_id", "")), points=int(row.get("pts", 0)))
            for row in ordered
        ]
        from app.sim_engine.draft.draft_lottery import ODDS_PCT, adjust_odds_for_tank_pressure

        tank_map = getattr(session, "transcendent_tank_pressure", None) or {}
        pressures = []
        for row in ordered:
            tid = str(row.get("team_id") or "")
            payload = tank_map.get(tid) if isinstance(tank_map, dict) else {}
            pressures.append(int((payload or {}).get("tank_pressure") or 0))
        base_pct = list(ODDS_PCT[: len(ordered)])
        weighted_pct = adjust_odds_for_tank_pressure(base_pct, pressures) if any(pressures) else base_pct
        result = run_draft_lottery(teams=lot_teams, seed=seed, odds_pct=weighted_pct)
        order = list(getattr(result, "pick_order", None) or [])
        winners = list(getattr(result, "lottery_winners", None) or [])
        for i, tid in enumerate(winners[:2], start=1):
            draw_results.append({"draw": i, "team_id": str(tid), "won_pick": i})
        try:
            from app.sim_engine.draft.draft_lottery import ODDS_PCT
        except Exception:
            ODDS_PCT = [
                18.5, 13.5, 11.5, 9.5, 8.5, 7.5, 6.5, 6.0,
                5.0, 3.5, 3.0, 2.5, 2.0, 1.5, 0.5, 0.5,
            ]
        for pick_num, tid in enumerate(order[:16], start=1):
            orig_rank = next((i + 1 for i, r in enumerate(ordered) if str(r.get("team_id")) == str(tid)), pick_num)
            tm = session.team_by_id.get(str(tid))
            picks.append({
                "pick": pick_num,
                "team_id": str(tid),
                "team_name": _display_team(tm) if tm else str(tid),
                "lottery_team_id": str(tid),
                "lottery_team_name": _display_team(tm) if tm else str(tid),
                "original_rank": orig_rank,
                "movement": orig_rank - pick_num,
                "odds": round(weighted_pct[orig_rank - 1], 2) if 1 <= orig_rank <= len(weighted_pct) else None,
                "base_odds": ODDS_PCT[orig_rank - 1] if 1 <= orig_rank <= len(ODDS_PCT) else None,
                "won_pick": pick_num if pick_num <= 2 and str(tid) in {str(w) for w in winners[:2]} else None,
            })
    except Exception:
        for i, row in enumerate(ordered[:16], start=1):
            tid = str(row.get("team_id", ""))
            tm = session.team_by_id.get(tid)
            picks.append({
                "pick": i,
                "team_id": tid,
                "team_name": _display_team(tm) if tm else tid,
                "original_rank": i,
                "movement": 0,
                "won_pick": None,
            })

    # Finalize protections against lottery outcome before draft order creation later.
    # Use lottery *earners* (standings teams), not current pick owners.
    try:
        from services.draft_pick_conditions import resolve_pick_protections

        league = getattr(sim, "league", None)
        if league is not None:
            resolve_pick_protections(
                league,
                draft_year=int(session.season_calendar_year) + 1,
                lottery_order=[str(p.get("lottery_team_id") or p["team_id"]) for p in picks],
            )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # Resolve traded ownership so lottery UI shows selecting team via original owner.
    try:
        from services.draft_pick_ownership import annotate_lottery_picks_with_ownership

        picks = annotate_lottery_picks_with_ownership(session, picks)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    payload = {
        "lottery_seed": seed,
        "pre_lottery_order": pre_lottery_order,
        "draw_results": draw_results,
        "final_order": picks,
        "picks": picks,
        "order": picks,
        "movement": [
            {
                "team_id": p.get("lottery_team_id") or p["team_id"],
                "movement": p.get("movement", 0),
            }
            for p in picks
        ],
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ownership_annotated": True,
    }
    session.draft_lottery_payload = payload
    try:
        from services.draft_lottery_presentation import ensure_lottery_presentation

        payload = ensure_lottery_presentation(session, payload)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session.draft_lottery_done = True
    invalidate_session_payload_caches(session, reason="draft_lottery")
    return {"draft_lottery": payload}


# ── Draft Review (post-draft evaluation) ─────────────────────────────────────

_DR_LEAGUE_LABELS = {
    "CHL_QMJHL": "QMJHL",
    "CHL_OHL": "OHL",
    "CHL_WHL": "WHL",
    "QMJHL": "QMJHL",
    "OHL": "OHL",
    "WHL": "WHL",
    "USHL": "USHL",
    "NCAA": "NCAA",
    "NCAA_D1": "NCAA",
    "EU_SHL": "SHL",
    "SHL": "SHL",
    "EU_LIIGA": "Liiga",
    "LIIGA": "Liiga",
    "EU_DEL": "DEL",
    "DEL": "DEL",
    "EU_KHL": "KHL",
    "KHL": "KHL",
    "EU_CZE": "Czech Extraliga",
    "CZE": "Czech Extraliga",
    "EU_SUI": "NL",
    "SUI": "NL",
    "ALLSV": "Allsvenskan",
    "AHL": "AHL",
    "NHL": "NHL",
    "JUNIOR": "Junior",
    "EUROPE": "Europe",
}


def _dr_league_label(raw: Any) -> Optional[str]:
    s = str(raw or "").strip()
    if not s:
        return None
    key = s.upper().replace(" ", "_").replace("-", "_")
    if key in _DR_LEAGUE_LABELS:
        return _DR_LEAGUE_LABELS[key]
    if key.startswith("CHL_"):
        return key.split("_", 1)[1]
    if key.startswith("EU_"):
        return _DR_LEAGUE_LABELS.get(key, key[3:].replace("_", " ").title())
    if "_" in key and key.split("_")[-1] in _DR_LEAGUE_LABELS:
        return _DR_LEAGUE_LABELS[key.split("_")[-1]]
    return s.replace("_", " ")


def _dr_to_float(raw: Any, default: Optional[float] = None) -> Optional[float]:
    if raw is None or raw == "":
        return default
    if callable(raw) and not isinstance(raw, (int, float)):
        try:
            raw = raw()
        except TypeError:
            return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _dr_to_int(raw: Any, default: Optional[int] = None) -> Optional[int]:
    v = _dr_to_float(raw, None)
    if v is None:
        return default
    return int(round(v))


def _dr_merge_stat_blob(*blobs: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for blob in blobs:
        if not isinstance(blob, dict):
            continue
        for src_key, dest_key in (
            ("gp", "gp"),
            ("games", "gp"),
            ("games_played", "gp"),
            ("g", "goals"),
            ("goals", "goals"),
            ("a", "assists"),
            ("assists", "assists"),
            ("pts", "points"),
            ("points", "points"),
            ("ppg", "ppg"),
            ("points_per_game", "ppg"),
            ("shots", "shots"),
            ("sog", "shots"),
            ("toi_sec", "toi_sec"),
            ("toi", "toi_sec"),
            ("primary_points", "primary_points"),
            ("p1", "primary_points"),
            ("starts", "starts"),
            ("gs", "starts"),
            ("sv_pct", "save_pct"),
            ("save_pct", "save_pct"),
            ("save_percentage", "save_pct"),
            ("gaa", "gaa"),
            ("goals_against_avg", "gaa"),
            ("so", "shutouts"),
            ("shutouts", "shutouts"),
            ("league", "league"),
            ("league_name", "league"),
            ("league_code", "league"),
        ):
            if dest_key in out and out[dest_key] not in (None, "", 0, 0.0):
                continue
            if blob.get(src_key) is not None and blob.get(src_key) != "":
                out[dest_key] = blob.get(src_key)
    return out


def _dr_player_stat_blob(player: Any) -> Dict[str, Any]:
    if player is None:
        return {}
    blobs = [
        getattr(player, "season_stats", None),
        getattr(player, "stats", None),
        getattr(player, "last_season_stats", None),
        getattr(player, "prospect_stats", None),
    ]
    flat = {
        "gp": getattr(player, "gp", None) or getattr(player, "games_played", None),
        "goals": getattr(player, "goals", None) or getattr(player, "g", None),
        "assists": getattr(player, "assists", None) or getattr(player, "a", None),
        "points": getattr(player, "points", None) or getattr(player, "pts", None),
        "ppg": getattr(player, "ppg", None) or getattr(player, "points_per_game", None),
        "league": getattr(player, "current_league_id", None) or getattr(player, "league", None),
        "save_pct": getattr(player, "save_pct", None) or getattr(player, "sv_pct", None),
        "gaa": getattr(player, "gaa", None),
        "starts": getattr(player, "starts", None),
    }
    return _dr_merge_stat_blob(flat, *[b for b in blobs if isinstance(b, dict)])


def _dr_public_ability(pick: Dict[str, Any], board: Dict[str, Any], player: Any = None) -> float:
    for raw in (
        pick.get("nhl_readiness"),
        pick.get("floor_grade"),
        pick.get("current_ovr_estimate"),
        pick.get("scouted_overall_estimate"),
        board.get("nhl_readiness"),
        board.get("current_ovr_estimate"),
        board.get("scouted_overall_estimate"),
        board.get("floor_score"),
        getattr(player, "nhl_readiness", None) if player is not None else None,
    ):
        v = _dr_to_float(raw)
        if v is None:
            continue
        if v <= 1.5:
            v *= 99.0
        if v > 0:
            return v
    return 0.0


def _dr_public_ceiling(pick: Dict[str, Any], board: Dict[str, Any]) -> Optional[str]:
    for raw in (
        pick.get("potential_grade"),
        pick.get("ceiling_grade"),
        pick.get("talent_grade"),
        pick.get("scout_tier"),
        board.get("talent_grade"),
        board.get("potential_grade"),
        board.get("scout_tier"),
        board.get("ceiling_label"),
    ):
        if raw is None or raw == "":
            continue
        # Avoid leaking raw numeric hidden potential; allow letter grades / tiers.
        if isinstance(raw, (int, float)):
            v = float(raw)
            if v <= 1.5:
                continue
            if v >= 90:
                return "Elite ceiling"
            if v >= 84:
                return "High ceiling"
            if v >= 78:
                return "Upside starter"
            if v >= 72:
                return "Solid NHL tools"
            return "Developmental ceiling"
        s = str(raw).strip()
        if s.lower() in ("true", "false") or s.replace(".", "", 1).isdigit():
            continue
        return s
    return None


def _dr_public_floor(pick: Dict[str, Any], board: Dict[str, Any]) -> Optional[str]:
    for raw in (
        pick.get("floor_grade"),
        board.get("floor_label"),
        board.get("floor_score"),
        pick.get("current_ovr_estimate"),
    ):
        if raw is None or raw == "":
            continue
        if isinstance(raw, (int, float)):
            v = float(raw)
            if v <= 1.5:
                v *= 99.0
            if v >= 70:
                return "NHL-ready floor"
            if v >= 64:
                return "AHL / depth floor"
            if v >= 58:
                return "Org depth floor"
            return "Project floor"
        s = str(raw).strip()
        if s.replace(".", "", 1).isdigit():
            continue
        return s
    return None


def _dr_resolve_eta_years(pick: Dict[str, Any], board: Dict[str, Any], player: Any = None) -> Tuple[int, str]:
    """ETA years from public signals — never requires hidden true OVR."""
    overall = _dr_to_int(pick.get("overall_pick"), 99) or 99
    rank = _dr_to_int(pick.get("final_rank") or board.get("rank"), overall) or overall
    ability = _dr_public_ability(pick, board, player)
    age = _dr_to_int(pick.get("age") or board.get("age"), 18) or 18
    conf = _dr_confidence_label(pick.get("scouting_confidence") or board.get("scouting_confidence"))
    # Prefer stored draft ETA when present, then refine by ability/rank.
    stored = _dr_to_int(pick.get("nhl_eta") or board.get("nhl_eta") or board.get("eta_years"), None)
    years = stored if stored is not None else 4
    if ability >= 72 and rank <= 15:
        years = min(years, 1)
    elif ability >= 68 and rank <= 32:
        years = min(years, 2)
    elif ability >= 64 and overall <= 32:
        years = min(years, 3)
    elif ability > 0 and ability < 55 and overall > 64:
        years = max(years, 5)
    elif ability > 0 and ability < 58 and overall <= 32:
        years = max(years, 3)
    if age <= 17:
        years = max(years, 3)
    elif age >= 20 and ability >= 64:
        years = min(years, max(1, years - 1))
    # Top pick should not default to mid-range project without signals.
    if overall <= 10 and ability >= 60:
        years = min(years, 2)
    elif overall <= 10 and ability <= 0:
        years = min(years if stored is not None else 3, 3)
    years = max(0, min(int(years), 8))
    return years, conf


def _dr_scouting_summary(pick: Dict[str, Any], board: Dict[str, Any], selection: Dict[str, Any]) -> Dict[str, Any]:
    ceiling = _dr_public_ceiling(pick, board)
    floor = _dr_public_floor(pick, board)
    conf = selection.get("scouting_confidence_label") or _dr_confidence_label(
        pick.get("scouting_confidence") or board.get("scouting_confidence")
    )
    risk = str(selection.get("risk_level") or pick.get("risk_score") or board.get("risk") or "Medium")
    board_bits = []
    if selection.get("board_range"):
        board_bits.append(str(selection["board_range"]))
    if selection.get("selection_delta_label"):
        board_bits.append(str(selection["selection_delta_label"]))
    notes = []
    if pick.get("pick_reason"):
        notes.append(str(pick["pick_reason"]))
    snap = pick.get("board_snapshot") if isinstance(pick.get("board_snapshot"), dict) else {}
    if snap.get("pick_reasoning") and snap["pick_reasoning"] not in notes:
        notes.append(str(snap["pick_reasoning"]))
    if snap.get("stock_movement"):
        notes.append(f"Stock: {snap['stock_movement']}")
    if selection.get("selection_reason"):
        notes.append(str(selection["selection_reason"]))
    headline_parts = [p for p in (floor, ceiling) if p]
    if not headline_parts:
        headline = f"{selection.get('selection_verdict') or 'Scouting'} profile · {conf} confidence"
    else:
        headline = " · ".join(headline_parts[:2])
    return {
        "mode": "scouting",
        "headline": headline,
        "floor_label": floor,
        "ceiling_label": ceiling,
        "potential_label": ceiling,
        "scouting_confidence_label": conf,
        "risk_level": risk,
        "board_context": " · ".join(board_bits) if board_bits else None,
        "notes": notes[:3],
        "league_context": "Production sample unavailable — scouting profile shown",
        "data_confidence": conf,
    }


_DR_RIGHTS_STATUS_LABELS = {
    "exclusive_rights": "Exclusive rights",
    "college_rights": "College rights",
    "indefinite_european_rights": "Indefinite European rights",
    "drafted_unsigned": "Drafted, unsigned",
    "signed": "Signed",
    "rights_relinquished": "Rights relinquished",
    "unrestricted_free_agent": "Unrestricted free agent",
    "draft_reentry": "Draft re-entry",
}

_DR_ENV_GRADE_LABELS = {
    "ideal": "Ideal environment",
    "good": "Strong environment",
    "acceptable": "Acceptable environment",
    "risky": "Risky environment",
    "poor": "Poor environment",
}

_DR_CONFIDENCE_LABELS = (
    (75, "High"),
    (50, "Medium"),
    (0, "Low"),
)


def _dr_confidence_label(raw: Any) -> str:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return "Medium"
    if v <= 1.5:
        v *= 100.0
    for threshold, label in _DR_CONFIDENCE_LABELS:
        if v >= threshold:
            return label
    return "Low"


def _dr_pos_keys(pos: str) -> Tuple[str, ...]:
    bucket = str(pos or "").upper()
    if bucket in ("LW", "RW", "W"):
        return ("LW", "RW", "W")
    if bucket in ("D", "LD", "RD", "LHD", "RHD") or bucket.endswith("D"):
        return ("D", "LD", "RD", "LHD", "RHD")
    if bucket == "G":
        return ("G",)
    if bucket == "C":
        return ("C",)
    return (bucket,) if bucket else ()


def _dr_pos_group(pos: str) -> str:
    p = str(pos or "").upper()
    if p == "G":
        return "G"
    if p in ("D", "LD", "RD", "LHD", "RHD") or p.endswith("D"):
        return "D"
    return "F"


def _dr_player_pos(player: Any, fallback: str = "") -> str:
    if player is None:
        return str(fallback or "").upper()
    try:
        return _dev_player_position(player) or str(fallback or "").upper()
    except Exception:
        return str(getattr(player, "position", None) or fallback or "").upper()


def _dr_player_matches_pos(player: Any, pos: str) -> bool:
    keys = _dr_pos_keys(pos)
    if not keys:
        return False
    ppos = _dr_player_pos(player)
    if ppos in keys:
        return True
    sec = str(getattr(player, "secondary_position", "") or "").upper()
    return sec in keys


def _dr_eta_range(eta: Any, confidence: str = "Medium") -> Tuple[str, str]:
    try:
        e = int(eta)
    except (TypeError, ValueError):
        e = 4
    e = max(0, min(e, 8))
    bands = {
        0: "0–1 years",
        1: "0–2 years",
        2: "1–3 years",
        3: "2–4 years",
        4: "3–5 years",
        5: "4–6 years",
        6: "5–7 years",
    }
    label = bands.get(e, "5–8 years")
    return label, confidence or "Medium"


def _dr_pub_delta(pick: Dict[str, Any]) -> Optional[int]:
    d = pick.get("public_rank_delta")
    if d is None:
        d = pick.get("public_board_delta")
    if d is None:
        try:
            fr = int(pick.get("final_rank") or 0)
            op = int(pick.get("overall_pick") or 0)
            if fr > 0 and op > 0:
                d = op - fr
        except (TypeError, ValueError):
            d = None
    try:
        return int(d) if d is not None else None
    except (TypeError, ValueError):
        return None


def _dr_selection_review(pick: Dict[str, Any], needs: List[Dict[str, Any]]) -> Dict[str, Any]:
    label = str(pick.get("selection_label") or pick.get("pick_classification") or "").strip()
    conf_raw = pick.get("scouting_confidence")
    if conf_raw is None:
        conf_raw = (pick.get("board_snapshot") or {}).get("scouting_confidence")
    conf_label = _dr_confidence_label(conf_raw)
    delta = _dr_pub_delta(pick)
    risk = str(pick.get("risk_score") or pick.get("risk") or "Medium")
    need_cats = {str(n.get("category") or "") for n in (needs or [])[:4]}
    pos = str(pick.get("position") or "").upper()
    fills_need = any(
        (n in ("Franchise Center", "Center Depth") and pos == "C")
        or (n in ("Top-Six Winger", "Wing Depth") and pos in ("LW", "RW", "W"))
        or (n == "Goalie Pipeline" and pos == "G")
        or (n == "Right-Shot Defense" and pos in ("D", "RD", "RHD"))
        for n in need_cats
    )

    board_range = None
    snap = pick.get("board_snapshot") if isinstance(pick.get("board_snapshot"), dict) else {}
    cr = snap.get("consensus_range") or pick.get("consensus_range")
    if isinstance(cr, (list, tuple)) and len(cr) >= 2:
        board_range = f"#{cr[0]}–#{cr[1]}"
    elif snap.get("public_rank") is not None:
        board_range = f"Board #{snap.get('public_rank')}"
    elif pick.get("final_rank") is not None:
        board_range = f"Board #{pick.get('final_rank')}"

    if conf_label == "Low" and label in ("", "Off Board", "Expected"):
        return {
            "selection_grade": "C",
            "selection_grade_label": "Incomplete read",
            "selection_verdict": "Uncertain value",
            "selection_reason": "Limited scouting confidence leaves board value unclear.",
            "board_range": board_range,
            "selection_delta_label": "Board incomplete",
            "scouting_confidence": conf_raw,
            "scouting_confidence_label": conf_label,
            "risk_level": risk,
            "risk_reason": "Uncertainty from thin scouting coverage.",
        }

    if label == "Steal":
        grade, glabel, verdict = "A+", "Outstanding value", "Best value"
        reason = "Fell well past public consensus at selection."
    elif label == "Value":
        grade, glabel, verdict = "B+", "Strong value", "Good value"
        reason = "Available later than the public board expected."
    elif label == "Expected":
        grade, glabel, verdict = "B", "On the board", "Expected range"
        reason = "Taken inside the expected public consensus window."
    elif label == "Early" and fills_need:
        grade, glabel, verdict = "B-", "Need fill", "Need-based selection"
        reason = "Slightly early relative to the board, but fills an organizational need."
    elif label == "Early":
        grade, glabel, verdict = "B-", "Slight reach", "Aggressive projection"
        reason = "Selected ahead of public consensus on upside projection."
    elif label == "Reach":
        grade, glabel, verdict = "C+", "Reach", "Aggressive projection"
        reason = "Taken well ahead of public consensus ranking."
    elif label == "Off Board":
        grade, glabel, verdict = "C", "Off-board swing", "Long-term swing"
        reason = "Selected outside the published consensus board."
    elif fills_need:
        grade, glabel, verdict = "B", "Need fill", "Need-based selection"
        reason = "Addresses a documented organizational gap."
    else:
        grade, glabel, verdict = "B-", "Standard selection", "Expected range"
        reason = pick.get("pick_reason") or "Standard selection relative to available information."

    if delta is None:
        delta_label = "Board incomplete"
    elif delta >= 15:
        delta_label = f"Fell {delta} spots"
    elif delta >= 5:
        delta_label = f"Value of +{delta}"
    elif delta <= -15:
        delta_label = f"Reached {-delta} spots"
    elif delta <= -5:
        delta_label = f"Early by {-delta}"
    else:
        delta_label = "Near board rank"

    risk_reason = {
        "High": "Projection carries meaningful bust risk.",
        "Low": "Tools and path project with lower variance.",
        "Medium": "Balanced risk relative to draft slot.",
    }.get(risk, "Standard developmental risk.")

    return {
        "selection_grade": grade,
        "selection_grade_label": glabel,
        "selection_verdict": verdict,
        "selection_reason": reason,
        "board_range": board_range,
        "selection_delta_label": delta_label,
        "scouting_confidence": conf_raw,
        "scouting_confidence_label": conf_label,
        "risk_level": risk,
        "risk_reason": risk_reason,
    }


def _dr_production_snapshot(
    session: FranchiseSession,
    player: Any,
    pick: Dict[str, Any],
    board: Optional[Dict[str, Any]] = None,
    selection: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    board = board or {}
    selection = selection or {}
    stats = _dr_merge_stat_blob(
        _dev_season_stats(session, player) if player is not None else {},
        _dr_player_stat_blob(player),
        pick.get("season_stats") if isinstance(pick.get("season_stats"), dict) else {},
        pick.get("stats") if isinstance(pick.get("stats"), dict) else {},
        board,
        {
            "gp": pick.get("gp") or pick.get("games") or pick.get("games_played"),
            "goals": pick.get("goals") or pick.get("g"),
            "assists": pick.get("assists") or pick.get("a"),
            "points": pick.get("points") or pick.get("pts"),
            "ppg": pick.get("ppg") or pick.get("points_per_game"),
            "league": pick.get("league") or pick.get("league_code"),
        },
    )
    league_raw = str(
        stats.get("league")
        or pick.get("league")
        or board.get("league")
        or board.get("league_code")
        or getattr(player, "current_league_id", "")
        or ""
    )
    league = _dr_league_label(league_raw) or league_raw or None
    year = int(getattr(session, "season_calendar_year", 0) or 0)
    season_label = f"{year}–{str(year + 1)[2:]}" if year else None
    gp = _dr_to_int(stats.get("gp"), 0) or 0
    conf = "High" if gp >= 20 else ("Medium" if gp >= 5 else "Low")
    is_g = (
        _dev_is_goalie(player)
        if player is not None
        else str(pick.get("position") or board.get("position") or "").upper() == "G"
    )

    if gp <= 0:
        scout = _dr_scouting_summary(pick, board, selection)
        scout["season"] = season_label
        scout["league"] = league
        scout["club"] = pick.get("club") or board.get("club") or board.get("team_name") or board.get("team")
        return scout

    if is_g:
        starts = _dr_to_int(stats.get("starts"), 0) or 0
        out: Dict[str, Any] = {
            "mode": "stats",
            "season": season_label,
            "league": league,
            "games": gp,
            "starts": starts or None,
            "save_percentage": stats.get("save_pct"),
            "goals_against_average": stats.get("gaa"),
            "shutouts": stats.get("shutouts"),
            "workload": starts or gp,
            "data_confidence": conf,
            "floor_label": _dr_public_floor(pick, board),
            "ceiling_label": _dr_public_ceiling(pick, board),
            "potential_label": _dr_public_ceiling(pick, board),
        }
        if stats.get("save_pct") is not None:
            sv = float(stats["save_pct"])
            sv = sv if sv > 1.5 else sv * 100.0
            if sv >= 91.5:
                out["league_context"] = "High-workload starter production"
            elif sv >= 90.0:
                out["league_context"] = "Solid starting goalie workload"
            else:
                out["league_context"] = "Developmental starter minutes"
            out["production_trend"] = "Season body of work"
        else:
            out["league_context"] = f"{league or 'League'} workload tracked"
            out["production_trend"] = "Partial goalie sample"
        return {k: v for k, v in out.items() if v is not None}

    goals = _dr_to_int(stats.get("goals"), 0) or 0
    assists = _dr_to_int(stats.get("assists"), 0) or 0
    points = _dr_to_int(stats.get("points"), goals + assists) or (goals + assists)
    ppg = _dr_to_float(stats.get("ppg"))
    if ppg is None and gp > 0:
        ppg = round(points / gp, 2)
    toi = None
    if stats.get("toi_sec"):
        try:
            toi = round(float(stats["toi_sec"]) / max(1, gp) / 60.0, 1)
        except (TypeError, ValueError):
            toi = None
    out = {
        "mode": "stats",
        "season": season_label,
        "league": league,
        "games": gp,
        "goals": goals,
        "assists": assists,
        "points": points,
        "points_per_game": ppg,
        "primary_points": stats.get("primary_points"),
        "shots": stats.get("shots"),
        "toi_per_game": toi,
        "data_confidence": conf,
        "floor_label": _dr_public_floor(pick, board),
        "ceiling_label": _dr_public_ceiling(pick, board),
        "potential_label": _dr_public_ceiling(pick, board),
    }
    if gp >= 20 and ppg is not None:
        if float(ppg) >= 1.2:
            out["league_context"] = "Top-line junior production"
        elif float(ppg) >= 0.85:
            out["league_context"] = "Top-six scoring pace"
        elif float(ppg) >= 0.55:
            out["league_context"] = "Middle-six production"
        else:
            out["league_context"] = "Bottom-six / sheltered offence"
        out["production_trend"] = "Stable season body of work"
    else:
        out["league_context"] = f"{league or 'League'} sample · {gp} GP"
        out["production_trend"] = "Limited sample"
    return {k: v for k, v in out.items() if v is not None}


def _dr_org_depth_counts(
    team: Any,
    pos: str,
    *,
    exclude_id: str = "",
) -> Dict[str, Any]:
    nhl = list(getattr(team, "roster", None) or []) if team else []
    ahl = list(getattr(team, "ahl_roster", None) or []) if team else []
    pool = list(getattr(team, "prospect_pool", None) or getattr(team, "prospects", None) or []) if team else []

    def _id(p: Any) -> str:
        return str(getattr(p, "player_id", None) or getattr(p, "id", "") or "")

    def _filt(players: List[Any]) -> List[Any]:
        out = []
        for p in players:
            if exclude_id and _id(p) == exclude_id:
                continue
            if _dr_player_matches_pos(p, pos):
                out.append(p)
        return out

    nhl_m = _filt(nhl)
    ahl_m = _filt(ahl)
    pool_m = _filt(pool)
    # Ready-ish NHL blockers: prefer higher OVR / readiness.
    blockers = []
    for p in sorted(nhl_m, key=lambda x: -_safe_attr_float(x, "overall", "ovr", "nhl_readiness"))[:3]:
        blockers.append({
            "name": getattr(getattr(p, "identity", None), "name", None) or getattr(p, "name", None),
            "ovr": _safe_attr_float(p, "overall", "ovr") or None,
        })
    return {
        "nhl_ahead": len(nhl_m),
        "ahl_ahead": len(ahl_m),
        "prospects_ahead": len(pool_m),
        "blockers": blockers,
        "nhl_players": nhl_m,
        "ahl_players": ahl_m,
        "prospect_players": pool_m,
    }


def _dr_organizational_fit(
    team: Any,
    pick: Dict[str, Any],
    player: Any,
    needs: List[Dict[str, Any]],
    env: Dict[str, Any],
) -> Dict[str, Any]:
    pos = str(pick.get("position") or _dr_player_pos(player) or "")
    pid = str(pick.get("prospect_id") or "")
    depth = _dr_org_depth_counts(team, pos, exclude_id=pid)
    nhl_n = depth["nhl_ahead"]
    ahl_n = depth["ahl_ahead"]
    pool_n = depth["prospects_ahead"]
    total_ahead = nhl_n + ahl_n + max(0, pool_n)

    if total_ahead <= 1:
        congestion = "Low"
        depth_status = f"Thin at {pos or 'position'}"
        fit_grade, fit_label = "A-", "Clear organizational need"
    elif total_ahead <= 3:
        congestion = "Moderate"
        depth_status = f"Developing depth at {pos or 'position'}"
        fit_grade, fit_label = "B", "Useful pipeline addition"
    elif total_ahead <= 5:
        congestion = "Elevated"
        depth_status = f"Crowded path at {pos or 'position'}"
        fit_grade, fit_label = "C+", "Competitive depth battle"
    else:
        congestion = "High"
        depth_status = f"Heavy congestion at {pos or 'position'}"
        fit_grade, fit_label = "C", "Longer wait for opportunity"

    need_cats = [str(n.get("category") or "") for n in (needs or [])[:4]]
    need_filled = None
    if pos == "C" and any("Center" in n for n in need_cats):
        need_filled = "Center depth"
    elif pos in ("LW", "RW", "W") and any("Wing" in n for n in need_cats):
        need_filled = f"{'Right wing' if pos == 'RW' else 'Left wing' if pos == 'LW' else 'Wing'} scoring depth"
    elif pos == "G" and any("Goalie" in n for n in need_cats):
        need_filled = "Goalie pipeline"
    elif _dr_pos_group(pos) == "D" and any("Defense" in n or "Right-Shot" in n for n in need_cats):
        need_filled = "Puck-moving defence" if "Right-Shot" in "".join(need_cats) else "Defence depth"
    elif total_ahead <= 2:
        group = _dr_pos_group(pos)
        need_filled = {
            "F": "Forward pipeline depth",
            "D": "Defence pipeline depth",
            "G": "Goalie pipeline depth",
        }.get(group, "Organizational depth")
    else:
        need_filled = "General organizational depth"

    if any("Center" in n or "Wing" in n or "Goalie" in n or "Defense" in n or "Right-Shot" in n for n in need_cats):
        if congestion == "Low":
            fit_grade, fit_label = "A-", "Clear organizational need"

    env_grade = str((env or {}).get("grade") or "acceptable")
    env_reason = ((env or {}).get("reasons") or ["Standard developmental placement"])[0]
    opportunities = []
    if pool_n == 0:
        opportunities.append(f"No established {pos or 'position'} prospect ahead")
    if nhl_n <= 2:
        opportunities.append("NHL depth remains thin")
    if not opportunities:
        opportunities.append("Earn role through production")

    blockers_txt = []
    if nhl_n >= 3:
        blockers_txt.append("Multiple NHL players ahead")
    if ahl_n >= 2:
        blockers_txt.append("AHL depth already set")
    age = pick.get("age")
    if age is not None and int(age or 99) <= 18:
        blockers_txt.append("Needs another junior or amateur season")
    if not blockers_txt:
        blockers_txt.append("Development timeline")

    pipeline_rank = max(1, pool_n + 1)
    if pipeline_rank == 1:
        pipeline_label = "Top prospect at position"
    elif pipeline_rank == 2:
        pipeline_label = "Second in positional pipeline"
    elif congestion == "High":
        pipeline_label = f"#{pipeline_rank} — long wait likely"
    else:
        pipeline_label = f"#{pipeline_rank} in positional pipeline"

    env_conflict = None
    if congestion in ("Elevated", "High") and env_grade in ("ideal", "good"):
        env_conflict = (
            f"{_DR_ENV_GRADE_LABELS.get(env_grade, 'Strong environment')} reflects role/ice time fit; "
            f"{congestion.lower()} congestion means NHL opportunity still waits behind depth."
        )
    elif congestion == "Low" and env_grade in ("risky", "poor"):
        env_conflict = (
            "Path is open organizationally, but the current development setting is a concern."
        )

    return {
        "fit_grade": fit_grade,
        "fit_label": fit_label,
        "depth_status": depth_status,
        "nhl_players_ahead": nhl_n,
        "ahl_players_ahead": ahl_n,
        "prospects_ahead": pool_n,
        "path_congestion": congestion,
        "need_filled": need_filled,
        "expected_pipeline_rank": pipeline_rank,
        "pipeline_label": pipeline_label,
        "blockers": blockers_txt[:3],
        "opportunities": opportunities[:3],
        "environment_grade": _DR_ENV_GRADE_LABELS.get(env_grade, env_grade.title()),
        "environment_reason": env_reason,
        "fit_tension_note": env_conflict,
        "depth_at_position": {
            "count": nhl_n,
            "blockers": depth["blockers"],
        },
    }


def _dr_development_plan(
    pick: Dict[str, Any],
    player: Any,
    card: Dict[str, Any],
    production: Dict[str, Any],
    fit: Dict[str, Any],
    board: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    board = board or {}
    path = str(
        card.get("returning_to")
        or pick.get("development_path")
        or getattr(player, "development_path", "")
        or ""
    ).upper()
    league_raw = str(
        production.get("league")
        or pick.get("league")
        or board.get("league")
        or board.get("league_code")
        or card.get("current_league_id")
        or ""
    )
    league = _dr_league_label(league_raw) or _dr_league_label(path) or league_raw
    club = (
        pick.get("club")
        or board.get("club")
        or board.get("team_name")
        or board.get("team")
        or getattr(player, "current_team_name", None)
        or getattr(player, "junior_team", None)
    )
    age = int(pick.get("age") or board.get("age") or (_dev_player_age(player) if player is not None else 18) or 18)
    pos = str(pick.get("position") or board.get("position") or _dr_player_pos(player) or "F").upper()
    is_g = pos == "G"
    overall = _dr_to_int(pick.get("overall_pick"), 99) or 99
    readiness = _dr_public_ability(pick, board, player)
    ahl_eligible = any(
        a.get("id") == "assign_ahl" and a.get("enabled")
        for a in (card.get("available_actions") or [])
    )
    if age >= 20 and ("EUROPE" in path or "NCAA" not in path):
        ahl_eligible = ahl_eligible or age >= 20
    elc_slide = bool(
        card.get("elc_slide_eligible")
        if card.get("elc_slide_eligible") is not None
        else pick.get("can_slide")
    )
    ppg = float(production.get("points_per_game") or 0)
    gp = int(production.get("games") or 0)
    eta_years, eta_conf = _dr_resolve_eta_years(pick, board, player)
    eta_range, _ = _dr_eta_range(eta_years, eta_conf)

    # Draft-slot aware role bands (scouted ability can still override downward).
    if overall <= 10:
        jr_role = f"First-line {pos}" if pos in ("C", "LW", "RW") else ("Top-pair defence" if not is_g else "Franchise junior starter")
        jr_minutes = "19–22 minutes" if not is_g else "Workhorse starter"
        jr_st = "PP1 / primary unit" if not is_g else "None"
        nhl_proj = (
            "Top-six scoring winger" if pos in ("LW", "RW")
            else ("1C / 2C driver" if pos == "C" else ("Top-four defence" if not is_g else "NHL starter trajectory"))
        )
        nhl_conf = "Medium" if readiness >= 60 else "Low-Medium"
        nhl_reason = f"Pick #{overall} carries featured-role expectation; timeline depends on physical maturity and production."
        obj = "Dominate age-group minutes and drive offence as a primary option"
    elif overall <= 32:
        jr_role = f"Top-six {pos}" if pos in ("C", "LW", "RW") else ("Top-four defence" if not is_g else "Junior starter")
        jr_minutes = "17–20 minutes" if not is_g else "Primary starter"
        jr_st = "PP1 / PP2" if not is_g else "None"
        nhl_proj = (
            "Middle-six / top-nine winger" if pos in ("LW", "RW")
            else ("Middle-six centre" if pos == "C" else ("NHL defence depth / 2nd pair upside" if not is_g else "NHL depth / tandem upside"))
        )
        nhl_conf = "Medium"
        nhl_reason = "First-round capital supports a regular NHL role if development holds."
        obj = "Produce in a top-six junior role without sheltered usage"
    elif overall <= 96:
        jr_role = f"Top-six {pos}" if pos != "D" and not is_g else ("Second-pair defence" if not is_g else "Split starter")
        if gp >= 20 and ppg >= 1.0 and not is_g:
            jr_role = f"First-line {pos}" if pos != "D" else "Top-pair defence"
        jr_minutes = "16–19 minutes" if not is_g else "Shared starter"
        jr_st = "Power-play contributor" if not is_g else "None"
        nhl_proj = "NHL depth / call-up contributor" if not is_g else "Organizational goalie depth"
        nhl_conf = "Low-Medium"
        nhl_reason = "Mid-round projection; role clarity comes from sustained production."
        obj = "Earn harder minutes through production and two-way reliability"
    else:
        jr_role = f"Middle-six {pos}" if not is_g and pos != "D" else ("Second-pair defence" if not is_g else "Developmental starter")
        jr_minutes = "14–17 minutes" if not is_g else "Backup / developmental starts"
        jr_st = "Secondary special teams" if not is_g else "None"
        nhl_proj = "Long-term org depth" if not is_g else "Long-term goalie depth"
        nhl_conf = "Low"
        nhl_reason = "Later-round variance stays high until the tools translate."
        obj = "Raise tools and earn trust in tougher minutes"

    # Production can upgrade mid/late roles.
    if not is_g and gp >= 20 and ppg >= 1.15 and overall > 10:
        jr_role = f"First-line {pos}" if pos != "D" else "Top-pair defence"
        jr_minutes = "18–21 minutes"
        jr_st = "First power-play unit"
        obj = "Drive offence as a primary option"
    elif not is_g and gp >= 20 and ppg >= 0.85 and overall > 32:
        jr_role = f"Top-six {pos}" if pos != "D" else "Top-four defence"
        obj = "Sustain top-six production against better competition"

    if readiness >= 72 and age >= 19 and ahl_eligible:
        next_dest, next_label = "NHL", "Compete for NHL roster"
        club_line = None
        role = "Bottom-six audition" if not is_g else "Camp / third-goalie look"
        minutes = "Limited NHL minutes" if not is_g else "Practice / emergency look"
        st = "Situational" if not is_g else "None"
        obj = "Earn a roster foothold without forced ice time"
        alt = "AHL featured role if NHL minutes are unavailable"
        steps = [
            {"stage": "NHL camp", "status": "next", "detail": role},
            {"stage": "AHL", "status": "future", "detail": "Featured fallback"},
            {"stage": "NHL", "status": "projection", "detail": nhl_proj},
        ]
    elif "NCAA" in path or "NCAA" in str(league_raw).upper() or league == "NCAA":
        next_dest = "NCAA"
        next_label = f"Remain at {club}" if club else "Remain in NCAA"
        club_line = club
        role = "Top-six college forward" if not is_g else "College starter"
        if _dr_pos_group(pos) == "D":
            role = "Top-pair college defence"
        if overall <= 32:
            role = "Featured college role"
        minutes = "18–22 minutes" if not is_g else "Starting workload"
        st = "First power-play unit" if not is_g else "None"
        obj = "Lead at the college level and refine pro tools"
        alt = "Sign and join AHL after the eligibility window"
        steps = [
            {"stage": "NCAA", "status": "next", "detail": role},
            {"stage": "AHL", "status": "future", "detail": "Pro introduction"},
            {"stage": "NHL", "status": "projection", "detail": nhl_proj},
        ]
    elif "EUROPE" in path or any(
        x in str(league_raw).upper() for x in ("SHL", "LIIGA", "DEL", "KHL", "CZE", "SUI", "SVK", "ALLSV")
    ) or league in ("SHL", "Liiga", "DEL", "KHL", "Czech Extraliga", "NL", "Allsvenskan"):
        if ahl_eligible and age >= 20 and readiness >= 64:
            next_dest, next_label = "AHL", "Sign and join AHL"
            club_line = None
            role = "AHL top nine" if not is_g else ("AHL starter" if readiness >= 66 else "AHL backup")
            minutes = "16–19 minutes" if not is_g else "Shared starter workload"
            st = "Second power-play look" if not is_g else "None"
            obj = "Transition the North American game"
            alt = f"Remain with {club}" if club else "Remain in Europe another season"
            steps = [
                {"stage": "AHL", "status": "next", "detail": role},
                {"stage": "NHL", "status": "future", "detail": "Depth introduction"},
                {"stage": "NHL", "status": "projection", "detail": nhl_proj},
            ]
        else:
            next_dest = league or "Europe"
            next_label = f"Remain with {club}" if club else f"Remain in {league or 'Europe'}"
            club_line = club
            role = "European pro role" if not is_g else "European starting goalie"
            if overall <= 32:
                role = "Featured European minutes"
            minutes = "Featured pro minutes" if not is_g else "Starter / 1B"
            st = "Power-play usage" if not is_g else "None"
            obj = "Produce against men and add strength"
            alt = "Sign and join AHL when ready"
            steps = [
                {"stage": league or "Europe", "status": "next", "detail": role},
                {"stage": "AHL", "status": "future", "detail": "NA transition"},
                {"stage": "NHL", "status": "projection", "detail": nhl_proj},
            ]
    elif ahl_eligible and age >= 20 and readiness >= 60:
        next_dest, next_label = "AHL", "AHL featured role" if not is_g else ("AHL starter" if readiness >= 64 else "AHL backup")
        club_line = None
        role = "AHL top nine" if not is_g else next_label
        minutes = "16–19 minutes" if not is_g else "Shared starter workload"
        st = "Second power-play look" if not is_g else "None"
        obj = "Dominate AHL minutes before the NHL push"
        alt = "Challenge for NHL depth if production spikes"
        steps = [
            {"stage": "AHL", "status": "next", "detail": role},
            {"stage": "NHL", "status": "future", "detail": "Depth introduction"},
            {"stage": "NHL", "status": "projection", "detail": nhl_proj},
        ]
    else:
        # Junior / CHL / USHL — use specific league/club, never raw enum.
        next_dest = league or "Junior"
        if club and league:
            next_label = f"Return to {club}"
        elif league:
            next_label = f"Return to {league}"
        elif club:
            next_label = f"Return to {club}"
        else:
            next_label = "Return to junior club"
        club_line = club
        if is_g:
            role = "Junior starting goalie" if overall <= 64 else "Developmental starter"
            minutes = "Primary starter workload"
            st = "None"
            obj = "Own the crease and raise save percentage"
            alt = "AHL backup look after junior season if eligible"
            steps = [
                {"stage": league or "Junior", "status": "next", "detail": role},
                {"stage": "AHL", "status": "future", "detail": "Pro crease introduction"},
                {"stage": "NHL", "status": "projection", "detail": nhl_proj},
            ]
        else:
            role, minutes, st = jr_role, jr_minutes, jr_st
            alt = (
                f"AHL challenge after {league} season"
                if age >= 19 and league
                else (f"Another {league} season if still eligible" if league else "Reassess after next season")
            )
            steps = [
                {"stage": league or "Junior", "status": "next", "detail": role},
                {"stage": "AHL", "status": "future", "detail": "Pro introduction"},
                {"stage": "NHL", "status": "projection", "detail": nhl_proj},
            ]

    secondary = "Improve defensive-zone exits" if _dr_pos_group(pos) != "G" else "Improve rebound control and composure"
    if fit.get("path_congestion") in ("Elevated", "High"):
        secondary = "Outproduce depth competitors for the next role"
    if overall <= 10:
        secondary = "Add strength and pace for an NHL top-six translation"

    return {
        "next_destination": next_dest,
        "next_destination_label": next_label,
        "next_club": club_line,
        "recommended_role": role,
        "minutes_target": minutes,
        "special_teams_role": st,
        "season_objective": obj,
        "secondary_objective": secondary,
        "alternate_path": alt,
        "path_steps": steps,
        "eta_range": eta_range,
        "eta_years": eta_years,
        "eta_confidence": eta_conf,
        "nhl_projection": nhl_proj,
        "nhl_projection_confidence": nhl_conf,
        "nhl_projection_reason": nhl_reason,
        "ahl_eligible": bool(ahl_eligible),
        "elc_can_slide": bool(elc_slide),
    }


def _dr_rights_preview(card: Dict[str, Any], plan: Dict[str, Any], pick: Dict[str, Any]) -> Dict[str, Any]:
    status = str(card.get("rights_status") or "exclusive_rights")
    expiry = card.get("rights_through") or card.get("rights_expiry_year")
    years_rem = None
    try:
        if expiry is not None and pick.get("draft_year") is not None:
            years_rem = max(0, int(expiry) - int(pick.get("draft_year")))
        elif expiry is not None:
            years_rem = None
    except (TypeError, ValueError):
        years_rem = None
    elc_slide = bool(plan.get("elc_can_slide") if plan.get("elc_can_slide") is not None else card.get("elc_slide_eligible"))
    next_label = str(plan.get("next_destination_label") or "")
    readiness = float(pick.get("nhl_readiness") or 0)
    if readiness and readiness <= 1.5:
        readiness *= 99.0

    if readiness >= 70 and plan.get("next_destination") == "NHL":
        rec, reason = "Sign", "Near-ready; ELC opens a pro path immediately."
        contract_now = True
    elif plan.get("next_destination") in ("AHL",) or "AHL" in next_label:
        rec, reason = "Sign", "AHL assignment requires an ELC."
        contract_now = True
    elif "NCAA" in str(plan.get("next_destination") or "").upper() or "college" in next_label.lower():
        rec, reason = "Wait", "Keep him in college; signing is not required now."
        contract_now = False
    elif any(x in next_label for x in ("Europe", "SHL", "Liiga", "DEL", "KHL")) or "EUROPE" in str(plan.get("next_destination") or "").upper():
        rec, reason = "Wait", "Leave him in Europe until a North American push is clear."
        contract_now = False
    elif plan.get("elc_can_slide"):
        dest = plan.get("next_club") or plan.get("next_destination") or "his development league"
        rec, reason = "Wait", f"Send him back to {dest} and preserve the ELC slide."
        contract_now = False
    else:
        rec, reason = "Wait", "No immediate contract pressure; review at Prospect Rights."
        contract_now = False

    deadline = f"Rights expire in {expiry}" if expiry is not None else "Rights window open"
    return {
        "rights_status": status,
        "rights_status_label": _DR_RIGHTS_STATUS_LABELS.get(status, status.replace("_", " ").title()),
        "rights_years_remaining": years_rem,
        "rights_deadline_label": deadline,
        "rights_through": expiry,
        "signing_recommendation": rec,
        "signing_reason": reason,
        "elc_can_slide": elc_slide,
        "contract_required_now": contract_now,
        "entry_level_contract_eligible": card.get("entry_level_contract_eligible", True),
        "recommended_action": card.get("recommended_action"),
        "recommended_label": card.get("recommended_label"),
        "available_actions": card.get("available_actions") or [],
        "elc_slide_eligible": card.get("elc_slide_eligible"),
        "development_environment": card.get("development_environment"),
        "eta": card.get("eta"),
        "path_visual": [s.get("stage") for s in (plan.get("path_steps") or [])],
        "returning_to": card.get("returning_to"),
    }


def _dr_review_line(
    pick: Dict[str, Any],
    selection: Dict[str, Any],
    plan: Dict[str, Any],
    fit: Dict[str, Any],
) -> str:
    name_pos = str(pick.get("position") or "prospect")
    archetype = str(pick.get("archetype") or pick.get("player_type") or "").strip()
    who = f"A {archetype.lower()} {name_pos}" if archetype else f"A {name_pos}"
    verdict = str(selection.get("selection_verdict") or "Expected range").lower()
    dest = str(plan.get("next_destination_label") or "development path")
    line = f"{who} drafted with {verdict} and a clear path to {dest.lower()}."
    words = line.split()
    if len(words) > 22:
        line = " ".join(words[:22])
    if fit.get("fit_label") and "need" in str(fit.get("fit_label")).lower():
        alt = f"{who} fills a real need with {verdict} at the pick."
        if len(alt.split()) <= 22:
            line = alt
    return line[0].upper() + line[1:] if line else "Selection under organizational review."


def _dr_identity_fields(
    pick: Dict[str, Any],
    player: Any,
    board_entry: Dict[str, Any],
) -> Dict[str, Any]:
    ident = getattr(player, "identity", None) if player is not None else None
    age = pick.get("age")
    if age is None:
        age = board_entry.get("age")
    if age is None and player is not None:
        age = _dev_player_age(player) or None
    shoots = (
        pick.get("shoots")
        or board_entry.get("shoots")
        or board_entry.get("handedness")
        or (getattr(ident, "shoots", None) if ident else None)
        or getattr(player, "shoots", None)
    )
    height = (
        pick.get("height")
        or board_entry.get("height")
        or board_entry.get("height_display")
        or getattr(player, "height", None)
        or (getattr(ident, "height", None) if ident else None)
    )
    weight = (
        pick.get("weight")
        or board_entry.get("weight")
        or getattr(player, "weight", None)
        or (getattr(ident, "weight", None) if ident else None)
    )
    club = (
        pick.get("club")
        or pick.get("team_name_junior")
        or board_entry.get("club")
        or board_entry.get("team")
        or getattr(player, "current_team_name", None)
        or getattr(player, "junior_team", None)
    )
    league = pick.get("league") or board_entry.get("league") or board_entry.get("league_name")
    nationality = pick.get("nationality") or board_entry.get("nationality") or getattr(player, "nationality", None)
    if nationality is None and ident is not None:
        nationality = getattr(ident, "nationality", None) or getattr(ident, "nation", None)
    secondary = (
        pick.get("secondary_position")
        or board_entry.get("secondary_position")
        or getattr(player, "secondary_position", None)
    )
    archetype = (
        pick.get("archetype")
        or pick.get("player_type")
        or board_entry.get("archetype")
        or board_entry.get("player_type")
        or getattr(player, "archetype", None)
        or getattr(player, "player_type", None)
    )
    return {
        "age": age,
        "shoots": shoots,
        "height": height,
        "weight": weight,
        "club": club,
        "league": league,
        "nationality": nationality,
        "secondary_position": secondary,
        "archetype": archetype,
    }


def _dr_pick_score(selection: Dict[str, Any], fit: Dict[str, Any], pick: Dict[str, Any]) -> float:
    grade_map = {"A+": 96, "A": 92, "A-": 88, "B+": 84, "B": 78, "B-": 72, "C+": 66, "C": 60, "C-": 54, "D": 45}
    score = float(grade_map.get(str(selection.get("selection_grade") or "B"), 75))
    fit_map = {"A-": 8, "A": 10, "B": 4, "C+": 0, "C": -4}
    score += float(fit_map.get(str(fit.get("fit_grade") or "B"), 2))
    conf = str(selection.get("scouting_confidence_label") or "")
    if conf == "High":
        score += 3
    elif conf == "Low":
        score -= 2
    # Do not punish late rounds for uncertainty alone.
    try:
        rnd = int(pick.get("round") or 1)
        if rnd >= 5 and str(selection.get("selection_verdict")) == "Uncertain value":
            score += 4
    except (TypeError, ValueError):
        pass
    return score


def _dr_letter_from_score(score: float) -> Tuple[str, str]:
    if score >= 90:
        return "A", "Excellent haul"
    if score >= 85:
        return "A-", "Very strong haul"
    if score >= 80:
        return "B+", "Strong value"
    if score >= 75:
        return "B", "Solid haul"
    if score >= 70:
        return "B-", "Mixed value"
    if score >= 64:
        return "C+", "Uneven haul"
    return "C", "Developmental haul"


def _dr_haul_summary(
    enriched: List[Dict[str, Any]],
    needs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    n = len(enriched)
    mix = {"F": 0, "D": 0, "G": 0}
    for p in enriched:
        g = _dr_pos_group(str(p.get("position") or ""))
        mix[g] = mix.get(g, 0) + 1

    scores = []
    for p in enriched:
        scores.append(_dr_pick_score(
            {
                "selection_grade": p.get("selection_grade"),
                "scouting_confidence_label": p.get("scouting_confidence_label"),
                "selection_verdict": p.get("selection_verdict"),
            },
            p.get("organizational_fit") or {},
            p,
        ))
    avg = sum(scores) / max(1, len(scores)) if scores else 70.0
    grade, grade_label = _dr_letter_from_score(avg)

    steals = sum(1 for p in enriched if p.get("was_steal") or p.get("selection_verdict") == "Best value")
    values = sum(1 for p in enriched if p.get("was_value") or p.get("selection_verdict") == "Good value")
    reaches = sum(1 for p in enriched if p.get("was_reach") or p.get("selection_verdict") == "Aggressive projection")
    expected = sum(1 for p in enriched if p.get("selection_verdict") == "Expected range")
    high_risk = sum(1 for p in enriched if str(p.get("risk_level") or p.get("risk_score")) == "High")
    low_risk = sum(1 for p in enriched if str(p.get("risk_level") or p.get("risk_score")) == "Low")
    near_ready = sum(
        1 for p in enriched
        if int((p.get("development_plan") or {}).get("eta_years") if (p.get("development_plan") or {}).get("eta_years") is not None else p.get("nhl_eta") or 99) <= 2
    )
    long_term = sum(
        1 for p in enriched
        if int((p.get("development_plan") or {}).get("eta_years") if (p.get("development_plan") or {}).get("eta_years") is not None else p.get("nhl_eta") or 0) >= 4
    )

    needs_addressed: List[str] = []
    for p in enriched:
        nf = (p.get("organizational_fit") or {}).get("need_filled")
        if nf and nf not in needs_addressed and "General" not in str(nf):
            needs_addressed.append(str(nf))
    for n_item in needs[:3]:
        cat = str(n_item.get("category") or "")
        if cat and cat not in needs_addressed and any(
            (cat == "Wing Depth" and str(p.get("position")) in ("LW", "RW", "W"))
            or (cat == "Center Depth" and str(p.get("position")) == "C")
            or (cat == "Goalie Pipeline" and str(p.get("position")) == "G")
            or ("Defense" in cat and _dr_pos_group(str(p.get("position") or "")) == "D")
            for p in enriched
        ):
            needs_addressed.append(cat)
    needs_addressed = needs_addressed[:4]

    reason_bits = []
    if reaches >= 2:
        reason_bits.append(f"{reaches} aggressive early picks")
    if steals + values == 0 and n:
        reason_bits.append("few clear value wins vs the public board")
    if high_risk >= max(2, n // 2):
        reason_bits.append(f"{high_risk} high-risk projections")
    if long_term >= max(3, n - 1) and n:
        reason_bits.append("most picks are long-term projects")
    if not needs_addressed and n:
        reason_bits.append("limited direct need fills")
    if steals >= 1:
        reason_bits.append(f"{steals} steal-level value hit{'s' if steals != 1 else ''}")
    if not reason_bits:
        reason_bits.append("balanced mix of board-range selections")
    grade_reason = f"{grade_label} because of " + ", ".join(reason_bits[:3]) + "."

    def _value_score(p: Dict[str, Any]) -> float:
        verdict = {
            "Best value": 50, "Good value": 35, "Need-based selection": 22,
            "Expected range": 12, "Aggressive projection": 4, "Long-term swing": 8, "Uncertain value": 0,
        }.get(str(p.get("selection_verdict")), 10)
        delta = _dr_pub_delta(p) or 0
        return verdict + max(-20, min(30, float(delta)))

    def _close_score(p: Dict[str, Any]) -> float:
        plan = p.get("development_plan") or {}
        years = plan.get("eta_years")
        if years is None:
            years = p.get("nhl_eta")
        years = int(years if years is not None else 99)
        ready = _dr_public_ability(p, {}, None)
        # Lower is closer; subtract readiness so near-ready high picks win.
        return float(years) * 10.0 - ready

    best_value = max(enriched, key=_value_score) if enriched else None
    closest = min(enriched, key=_close_score) if enriched else None
    # Prefer distinct highlight players when possible.
    if (
        best_value and closest
        and str(best_value.get("prospect_id")) == str(closest.get("prospect_id"))
        and len(enriched) > 1
    ):
        others = [p for p in enriched if str(p.get("prospect_id")) != str(best_value.get("prospect_id"))]
        closest = min(others, key=_close_score) if others else closest
    largest = max(
        enriched,
        key=lambda p: int((p.get("development_plan") or {}).get("eta_years") if (p.get("development_plan") or {}).get("eta_years") is not None else p.get("nhl_eta") or 0),
        default=None,
    ) if enriched else None
    highest_conf = max(
        enriched,
        key=lambda p: float(p.get("scouting_confidence") or 0),
        default=None,
    ) if enriched else None

    balance = f"{mix.get('F', 0)}F / {mix.get('D', 0)}D / {mix.get('G', 0)}G"
    bits = []
    if n:
        bits.append(f"{n} selection{'s' if n != 1 else ''}")
    if needs_addressed:
        bits.append(f"addressed {needs_addressed[0].lower()}")
    if long_term:
        bits.append(f"{long_term} four-year-plus project{'s' if long_term != 1 else ''}")
    if mix.get("G"):
        bits.append("added goaltending")
    summary_line = (", ".join(bits).capitalize() + ".") if bits else "Draft class under review."

    def _pid(p: Optional[Dict[str, Any]]) -> Optional[str]:
        return str(p.get("prospect_id")) if p and p.get("prospect_id") else None

    return {
        "total_picks": n,
        "position_mix": mix,
        "position_balance_label": balance,
        "haul_grade": grade,
        "haul_grade_label": grade_label,
        "haul_grade_reason": grade_reason,
        "needs_addressed": needs_addressed,
        "best_value_pick_id": _pid(best_value),
        "closest_to_nhl_pick_id": _pid(closest),
        "largest_project_pick_id": _pid(largest),
        "highest_confidence_pick_id": _pid(highest_conf),
        "summary_line": summary_line,
        "long_term_projects": long_term,
        "long_term_label": f"{long_term} projects (4+ years)" if long_term else "No 4+ year projects",
        "near_ready_count": near_ready,
        "steals": steals,
        "value_picks": values,
        "reaches": reaches,
        "expected_picks": expected,
        "risk_distribution": {"High": high_risk, "Low": low_risk, "Medium": max(0, n - high_risk - low_risk)},
        "analysis_chips": [
            balance,
            f"{steals} steal{'s' if steals != 1 else ''}" if steals else None,
            f"{reaches} reach{'es' if reaches != 1 else ''}" if reaches else None,
            f"{near_ready} near-ready" if near_ready else None,
            f"{high_risk} high-risk" if high_risk else None,
            f"{long_term} long projects" if long_term else None,
        ],
    }


def _enrich_draft_review_pick(
    session: FranchiseSession,
    pick: Dict[str, Any],
    *,
    team: Any,
    needs: List[Dict[str, Any]],
    board_by_id: Dict[str, Dict[str, Any]],
    league: Any,
) -> Dict[str, Any]:
    from services.draft_rights_engine import rights_card_payload, development_path_for
    from services.draft_player_registry import get_player

    pid = str(pick.get("prospect_id") or pick.get("player_id") or pick.get("selected_prospect_id") or "")
    player = None
    if league is not None and pid:
        try:
            player = get_player(league, pid)
        except Exception:
            player = None
    board_entry = board_by_id.get(pid) or {}
    for alt in (pick.get("key"), pick.get("player_id")):
        if not board_entry and alt:
            board_entry = board_by_id.get(str(alt)) or {}

    try:
        card = rights_card_payload(player) if player is not None else {}
    except Exception:
        card = {}

    identity = _dr_identity_fields(pick, player, board_entry)
    if identity.get("league"):
        identity["league"] = _dr_league_label(identity["league"]) or identity["league"]
    path_raw = card.get("returning_to") or pick.get("development_path") or development_path_for(pick)
    path = _dr_league_label(path_raw) or path_raw
    selection = _dr_selection_review({**pick, **identity}, needs)
    production = _dr_production_snapshot(
        session, player, {**pick, **identity}, board=board_entry, selection=selection
    )
    env = card.get("development_environment") or {}
    fit = _dr_organizational_fit(team, {**pick, **identity, "prospect_id": pid}, player, needs, env)
    plan = _dr_development_plan(
        {**pick, **identity, **selection, "prospect_id": pid},
        player,
        card,
        production,
        fit,
        board=board_entry,
    )
    rights = _dr_rights_preview(card, plan, {**pick, "prospect_id": pid, "draft_year": pick.get("draft_year")})
    review_line = _dr_review_line({**pick, **identity}, selection, plan, fit)
    eta_years = plan.get("eta_years")
    if eta_years is None:
        eta_years, _ = _dr_resolve_eta_years({**pick, **identity}, board_entry, player)

    base = {k: v for k, v in pick.items() if k != "player_ref"}
    return {
        **base,
        "prospect_id": pid or base.get("prospect_id"),
        "prospect_name": pick.get("prospect_name") or pick.get("name") or board_entry.get("name"),
        "overall_pick": pick.get("overall_pick"),
        "round": pick.get("round"),
        "round_pick": pick.get("pick_in_round") or pick.get("round_pick"),
        "position": pick.get("position") or identity.get("secondary_position") or _dr_player_pos(player),
        **identity,
        **selection,
        "production": production,
        "development_plan": plan,
        "organizational_fit": fit,
        "rights_card": rights,
        "review_line": review_line,
        "potential_label": production.get("potential_label") or _dr_public_ceiling({**pick, **identity}, board_entry),
        "floor_label": production.get("floor_label") or _dr_public_floor({**pick, **identity}, board_entry),
        "ceiling_label": production.get("ceiling_label") or _dr_public_ceiling({**pick, **identity}, board_entry),
        # Backward-compatible fields used by older UI / stages
        "development_path": path,
        "path_visual": [s.get("stage") for s in (plan.get("path_steps") or [])] or card.get("path_visual"),
        "nhl_eta": eta_years,
        "recommended_path": plan.get("next_destination_label") or card.get("recommended_label"),
        "elc_eligible": rights.get("entry_level_contract_eligible", True),
        "can_slide": rights.get("elc_can_slide"),
        "ahl_eligible": plan.get("ahl_eligible"),
        "uses_contract_slot_if_signed": True,
        "depth_at_position": fit.get("depth_at_position") or {"count": 0, "blockers": []},
        "development_environment": env,
        "development_risks": (env or {}).get("reasons") or [],
    }


def _run_draft_review(session: FranchiseSession) -> Dict[str, Any]:
    """Post-draft organizational review — value, paths, fit, and rights preview."""
    existing = getattr(session, "draft_review_payload", None)
    if isinstance(existing, dict) and existing.get("user_picks") is not None and existing.get("version") == 4:
        return {"draft_review": existing}

    from services.franchise_entry_draft import get_draft_recap, calculate_team_needs
    from services.franchise_sim import get_cached_draft_class_rankings

    state = getattr(session, "draft_state", None) or {}
    completed = list(state.get("completed_picks") or state.get("draft_results") or [])
    try:
        from services.franchise_entry_draft import _refresh_drafted_ability

        _refresh_drafted_ability(session, completed)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    user_id = str(session.user_team_id)
    user_picks = [p for p in completed if str(p.get("team_id")) == user_id]
    league = getattr(session.sim, "league", None)
    team = session.team_by_id.get(user_id)

    needs: List[Dict[str, Any]] = []
    try:
        needs = calculate_team_needs(session, user_id)
    except Exception:
        needs = []

    board_by_id: Dict[str, Dict[str, Any]] = {}
    try:
        board = get_cached_draft_class_rankings(session, session.sim)
        for e in (board.get("entries") or []):
            for ident in (e.get("key"), e.get("prospect_id"), e.get("player_id")):
                if ident is not None:
                    board_by_id.setdefault(str(ident), e)
    except Exception:
        board_by_id = {}

    enriched: List[Dict[str, Any]] = []
    draft_year = state.get("draft_year") or (int(session.season_calendar_year) + 1)
    for pick in user_picks:
        try:
            row = dict(pick) if isinstance(pick, dict) else {}
            row.setdefault("draft_year", draft_year)
            enriched.append(
                _enrich_draft_review_pick(
                    session,
                    row,
                    team=team,
                    needs=needs,
                    board_by_id=board_by_id,
                    league=league,
                )
            )
        except Exception:
            # Degrade gracefully — keep a minimal row so the stage still opens.
            pid = str((pick or {}).get("prospect_id") or "")
            enriched.append({
                **{k: v for k, v in (pick or {}).items() if k != "player_ref"},
                "prospect_id": pid,
                "prospect_name": (pick or {}).get("prospect_name") or (pick or {}).get("name"),
                "selection_grade": "C",
                "selection_verdict": "Uncertain value",
                "selection_reason": "Incomplete prospect data for full review.",
                "scouting_confidence_label": "Low",
                "review_line": "Selection recorded with incomplete evaluation data.",
                "production": {"league_context": "Season stats unavailable", "data_confidence": "Low"},
                "development_plan": {
                    "next_destination": (pick or {}).get("development_path") or "Junior",
                    "next_destination_label": "Development path under review",
                    "recommended_role": "Org prospect",
                    "minutes_target": "Standard development minutes",
                    "special_teams_role": "TBD",
                    "season_objective": "Establish a development baseline",
                    "secondary_objective": "Gather more evaluation data",
                    "alternate_path": "Reassess at Prospect Rights",
                    "path_steps": [
                        {"stage": "Development", "status": "next", "detail": "Evaluation"},
                        {"stage": "AHL", "status": "future", "detail": "Pro path"},
                        {"stage": "NHL", "status": "projection", "detail": "Projection"},
                    ],
                    "eta_range": "3–5 years",
                    "eta_confidence": "Low",
                    "ahl_eligible": False,
                    "elc_can_slide": True,
                },
                "organizational_fit": {
                    "fit_grade": "B",
                    "fit_label": "Pipeline addition",
                    "depth_status": "Depth under review",
                    "nhl_players_ahead": 0,
                    "ahl_players_ahead": 0,
                    "prospects_ahead": 0,
                    "path_congestion": "Low",
                    "need_filled": "Organizational depth",
                    "expected_pipeline_rank": 1,
                    "blockers": ["Incomplete data"],
                    "opportunities": ["Earn evaluation through play"],
                    "environment_grade": "Acceptable environment",
                    "environment_reason": "Insufficient signals",
                },
                "rights_card": {
                    "rights_status": "exclusive_rights",
                    "rights_status_label": "Exclusive rights",
                    "signing_recommendation": "Wait",
                    "signing_reason": "Review details at Prospect Rights.",
                    "elc_can_slide": True,
                    "contract_required_now": False,
                },
            })

    haul = _dr_haul_summary(enriched, needs)

    recap = None
    try:
        recap = get_draft_recap(session)
    except Exception:
        recap = None

    # One grade everywhere: the draft recap's.
    if (recap or {}).get("user_grade") and (recap or {}).get("user_picks"):
        haul["haul_grade"] = recap["user_grade"]

    payload = {
        "version": STAGE_PAYLOAD_VERSION["draft_review"],
        "draft_year": state.get("draft_year") or (int(session.season_calendar_year) + 1),
        "total_picks": len(enriched),
        "user_picks": enriched,
        "haul_summary": haul,
        "headline": haul.get("summary_line") or (
            f"{len(enriched)} selections for your club" if enriched else "Draft complete"
        ),
        "next_stage": "prospect_rights",
        "user_grade": haul.get("haul_grade") or (recap or {}).get("user_grade"),
        "stage_status": "ready",
        "can_continue": True,
        "blocking_reasons": [],
        "warning_reasons": [],
        "available_actions": ["continue_to_prospect_rights", "back_to_hub"],
    }
    session.draft_review_payload = payload
    return {"draft_review": payload}


def build_in_season_prospect_rights(session: FranchiseSession) -> Dict[str, Any]:
    """Rights desk outside the draft window: sign drafted prospects to ELCs any time.

    Skips the June deadline processing and the CPU rights pass — those belong to the
    offseason stage and must not fire mid-season."""
    return _run_prospect_rights_stage(session, force=True, light=True)


def _run_prospect_rights_stage(session: FranchiseSession, *, force: bool = False, light: bool = False) -> Dict[str, Any]:
    """
    Post-draft rights management: ELC offers, return-to-league, rights review, slots.
    """
    from services.draft_rights_engine import process_draft_rights_deadlines, rights_card_payload
    from services.contract_economy import (
        CONTRACT_SLOTS_LIMIT,
        validate_contract_slots,
        add_to_reserve_list,
        run_cpu_prospect_rights_pass,
    )

    existing = getattr(session, "prospect_rights_payload", None)
    if (
        not force
        and isinstance(existing, dict)
        and existing.get("version") == STAGE_PAYLOAD_VERSION["prospect_rights"]
        and existing.get("prospects") is not None
    ):
        return {"prospect_rights": existing}

    league = getattr(session.sim, "league", None)
    season_year = int(session.season_calendar_year)
    rights_result = {}
    if league is not None and not light:
        rights_result = process_draft_rights_deadlines(session, league, season_year)

    # CPU orgs make rights decisions independently (idempotent via team flags).
    cpu_rights = {}
    if not light:
        try:
            cpu_rights = run_cpu_prospect_rights_pass(session)
        except Exception:
            cpu_rights = {}

    team = session.team_by_id.get(session.user_team_id)
    if team is not None:
        # Every unsigned prospect whose rights we hold belongs on the desk, not only this
        # year's draft class. The sweep below used to run only on the light refresh, so the
        # full stage showed just the newest draftees.
        for p in list(getattr(team, "prospect_pool", None) or []):
            unsigned_kid = not getattr(p, "contract", None) and str(
                getattr(p, "signed_status", "unsigned") or "unsigned"
            ).lower() != "signed"
            if bool(getattr(p, "entry_level_contract_eligible", False)) or unsigned_kid:
                add_to_reserve_list(team, p, added_season=season_year)
        if league is not None:
            # Drafted kids playing junior / college / Europe are the Rights Held list —
            # make sure every one of them can be signed from the desk.
            utid = str(session.user_team_id)
            for block in list(getattr(league, "development_leagues", None) or []):
                for jt in (block.get("teams") or []) if isinstance(block, dict) else []:
                    for p in (jt.get("players") or []) if isinstance(jt, dict) else []:
                        if p is None or getattr(p, "retired", False):
                            continue
                        rights = str(getattr(p, "nhl_rights_team_id", None) or getattr(p, "rights_team_id", None) or "")
                        if rights != utid:
                            continue
                        if str(getattr(p, "signed_status", "unsigned") or "unsigned").lower() == "signed":
                            continue
                        try:
                            add_to_reserve_list(team, p, added_season=season_year)
                        except Exception:
                            continue

    reserve = list(getattr(team, "reserve_list", None) or []) if team is not None else []
    unsigned = [e for e in reserve if isinstance(e, dict) and str(e.get("signed_status", "unsigned")).lower() != "signed"]
    expiring = [
        e for e in unsigned
        if e.get("rights_expiry_year") is not None and int(e.get("rights_expiry_year") or 0) <= season_year + 1
    ]
    slots = validate_contract_slots(team, league, additional=0) if team is not None else {}
    used = int(slots.get("contract_slots_used") or 0)
    prospect_cards = []
    for e in unsigned:
        pid = str(e.get("player_id") or "")
        player = None
        try:
            from services.draft_player_registry import get_player
            player = get_player(league, pid) if league is not None else None
        except Exception:
            player = None
        # A reserve row with no player is the "Prospect Not Found" ghost.
        if player is None:
            continue
        try:
            expiry_year = int(
                e.get("rights_expiry_year")
                or getattr(player, "rights_expiry_year", 0)
                or 0
            )
        except (TypeError, ValueError):
            expiry_year = 0
        if expiry_year and expiry_year < season_year:
            continue
        card = (
            rights_card_payload(player, team=team, season_year=season_year)
            if player is not None
            else {
                "rights_through": e.get("rights_expiry_year"),
                "returning_to": e.get("current_league_id"),
                "elc_decision": "Unsigned",
                "available_actions": [
                    {
                        "id": "keep_unsigned",
                        "label": "Keep unsigned",
                        "enabled": True,
                        "pros": ["Preserves a contract slot for other signings"],
                        "cons": ["No roster control until signed"],
                        "summary": "Leave unsigned and revisit later",
                    }
                ],
            }
        )
        ident = getattr(player, "identity", None)
        try:
            draft_year = int(card.get("draft_year") or getattr(player, "draft_year", 0) or 0)
        except (TypeError, ValueError):
            draft_year = 0
        # Same displayed potential every other screen uses. The old path rounded a
        # 0-1 potential to an int *before* scaling it, so anything >= 0.5 became
        # 1 * 99 and every prospect on the Rights Desk showed 99 POT.
        pot = int(round(_dev_player_potential_display(player))) if player is not None else 0
        if not pot:
            try:
                raw_pot = float(
                    getattr(player, "potential", None)
                    or (getattr(player, "ratings", {}) or {}).get("dev_potential")
                    or 0
                )
            except (TypeError, ValueError, AttributeError):
                raw_pot = 0.0
            pot = int(round(raw_pot * 99)) if 0 < raw_pot <= 1 else int(round(raw_pot))
        stats = getattr(player, "season_stats", None) or {}
        if not isinstance(stats, dict):
            stats = {}
        prospect_cards.append({
            **card,
            "player_id": pid,
            "name": e.get("name") or card.get("name"),
            "position": e.get("position") or str(getattr(getattr(ident, "position", None), "value", getattr(ident, "position", "")) or ""),
            "age": e.get("age") or getattr(ident, "age", None),
            "potential": pot or card.get("potential") or None,
            "draft_round": getattr(player, "draft_round", None) or card.get("draft_round"),
            "draft_pick": getattr(player, "draft_pick_number", None) or card.get("draft_pick"),
            "years_since_drafted": max(0, season_year - draft_year) if draft_year else None,
            "rights_expiry_date": getattr(player, "rights_expiry_date", None) or card.get("rights_signing_deadline"),
            "key_stats": {
                "gp": stats.get("gp") or stats.get("games_played"),
                "goals": stats.get("goals") or stats.get("g"),
                "assists": stats.get("assists") or stats.get("a"),
                "points": stats.get("points") or stats.get("pts"),
            },
            "decision_status": card.get("decision_status") or e.get("decision_status") or "pending",
            "contract_slot_impact": 1 if card.get("entry_level_contract_eligible", True) else 0,
        })

    warnings = []
    if used >= int(slots.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)):
        warnings.append("Contract slots full — ELC signings blocked until a slot opens")
    if expiring:
        warnings.append(f"{len(expiring)} rights nearing expiry")

    payload = {
        "version": STAGE_PAYLOAD_VERSION["prospect_rights"],
        "season_year": season_year,
        "contracts": f"{used}/{slots.get('contract_slots_limit', CONTRACT_SLOTS_LIMIT)}",
        "contract_slots_used": used,
        "contract_slots_limit": slots.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT),
        "reserve_rights": len(unsigned),
        "elc_slots_available": max(0, int(slots.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)) - used),
        "expiring_this_year": expiring,
        "reentry_eligible": rights_result.get("reentry_eligible") or [],
        "notifications": rights_result.get("notifications") or [],
        "prospects": prospect_cards,
        "recommended_signing_priority": [
            c for c in prospect_cards
            if c.get("rights_through") is not None and int(c.get("rights_through") or 9999) <= season_year + 1
        ][:8],
        "rights_review": rights_result,
        "cpu_rights": cpu_rights,
        "stage_status": "ready",
        "can_continue": True,
        "blocking_reasons": [],
        "warning_reasons": warnings,
        "available_actions": ["sign_elc", "keep_unsigned", "continue_to_re_sign", "back_to_hub", "open_cap_ledger"],
    }
    if light:
        payload["in_season"] = True
        payload["available_actions"] = ["sign_elc", "keep_unsigned", "back_to_hub"]
        return {"prospect_rights": payload}
    session.prospect_rights_payload = payload
    session.draft_rights_review_payload = rights_result
    return {"prospect_rights": payload}


def _run_draft_combine(session: FranchiseSession) -> Dict[str, Any]:
    """Hydrate Draft Combine stage — prospect testing, team impressions, final board prep."""
    from services.franchise_scouting import run_franchise_draft_combine

    if getattr(session, "draft_combine_done", False) and session.draft_combine_payload:
        return {"draft_combine": session.draft_combine_payload}
    if not session.draft_lottery_done:
        _run_draft_lottery(session)
    payload = run_franchise_draft_combine(session)
    session.draft_combine_payload = payload
    session.draft_combine_done = True
    return {"draft_combine": payload}


def _prepare_draft_payload(session: FranchiseSession) -> Dict[str, Any]:
    from services.franchise_entry_draft import prepare_offseason_draft_payload

    if not getattr(session, "draft_combine_done", False):
        raise ValueError("Draft Combine must be completed before the Entry Draft")
    return prepare_offseason_draft_payload(session)


def _warn_expiring_goalies(session: FranchiseSession, user_team: Any, expiring: List[Dict[str, Any]]) -> None:
    """Heads-up on the re-sign screen when letting expiring goalies walk leaves < 2 under contract."""
    from services.contract_economy import _player_id, _position_bucket

    if user_team is None:
        return
    exp_ids = {str(r.get("player_id") or "") for r in expiring}
    nhl_g = [p for p in list(getattr(user_team, "roster", None) or []) if _position_bucket(p) == "G"]
    leaving = [p for p in nhl_g if _player_id(p) in exp_ids]
    staying = len(nhl_g) - len(leaving)
    if not leaving or staying >= 2:
        return
    from services.franchise_sim import _append_showcase_popup

    names = ", ".join(str(getattr(p, "name", "") or "") for p in leaving)
    yr = int(getattr(session, "season_calendar_year", 0) or 0)
    _append_showcase_popup(session, f"resign_goalies:{yr}", {
        "kind": "breaking_news",
        "source_label": "Re-Sign Window",
        "theme": "warning",
        "headline": f"Goalie depth at risk: {names} expiring",
        "summary": (
            f"Only {staying} NHL goalie{'s' if staying != 1 else ''} under contract for next season. "
            "Re-sign now or you'll have to find goalies in free agency or by trade."
        ),
    })


def _org_holds_player(team: Any, pid: str) -> bool:
    """True when this club still has the player on a roster or as RFA rights."""
    if team is None or not pid:
        return False
    for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool", "prospects", "injured_reserve"):
        for player in list(getattr(team, attr, None) or []):
            if isinstance(player, dict):
                found = str(player.get("player_id") or player.get("id") or "")
            else:
                found = str(getattr(player, "id", "") or getattr(player, "player_id", "") or "")
            if found == pid:
                return True
    for entry in list(getattr(team, "rfa_rights", None) or []):
        if isinstance(entry, dict):
            found = str(entry.get("player_id") or entry.get("id") or "")
        else:
            found = str(getattr(entry, "id", "") or getattr(entry, "player_id", "") or "")
        if found == pid:
            return True
    return False


def scrub_traded_players_from_resign(session: FranchiseSession) -> None:
    """Drop re-sign rows for players who now belong to another club.

    The desk is cached for the whole exclusive window. A trade moves the player
    but used to leave his countered offer sitting in that cache.
    """
    payload = getattr(session, "resign_payload", None)
    if not isinstance(payload, dict):
        return
    teams = getattr(session, "team_by_id", None) or {}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    user = teams.get(user_tid) or teams.get(getattr(session, "user_team_id", None))
    if user is None or not teams:
        return

    def _left(pid: str) -> bool:
        if not pid or _org_holds_player(user, pid):
            return False
        for tid, team in teams.items():
            if str(tid) == user_tid:
                continue
            if _org_holds_player(team, pid):
                return True
        league = getattr(getattr(session, "sim", None), "league", None)
        for pool in ("free_agents", "overseas_free_agents"):
            for player in list(getattr(league, pool, None) or []):
                found = str(getattr(player, "id", "") or getattr(player, "player_id", "") or "")
                if found != pid:
                    continue
                frm = str(
                    getattr(player, "ufa_from_team_id", "")
                    or getattr(player, "previous_nhl_team_id", "")
                    or ""
                )
                if frm == user_tid or bool(getattr(player, "ufa_exclusive", False)):
                    return False
                if frm and frm != user_tid:
                    return True
                return False
        return False

    def _keep(row: Any) -> bool:
        if not isinstance(row, dict):
            return False
        return not _left(str(row.get("player_id") or row.get("id") or ""))

    for key in ("contracts", "expiring_contracts", "rfa_rights", "pending_decisions", "open_rfa_rights"):
        rows = payload.get(key)
        if isinstance(rows, list):
            payload[key] = [row for row in rows if _keep(row)]
    grouped = payload.get("grouped")
    if isinstance(grouped, dict):
        for key, rows in list(grouped.items()):
            if isinstance(rows, list):
                grouped[key] = [row for row in rows if _keep(row)]
    for store_name in ("resign_negotiations", "resign_phase_outcomes"):
        store = getattr(session, store_name, None)
        if isinstance(store, dict):
            for pid in list(store.keys()):
                if _left(str(pid)):
                    store.pop(pid, None)
    summary = payload.get("summary")
    if isinstance(summary, dict):
        summary["pendingDecisions"] = len(payload.get("pending_decisions") or [])
        summary["tableRows"] = len(payload.get("contracts") or [])
        summary["openRfaRights"] = len(payload.get("open_rfa_rights") or [])


def _prepare_resign_payload(session: FranchiseSession, *, force: bool = False) -> Dict[str, Any]:
    from services.contract_economy import (
        compute_player_demand,
        contract_row_available_actions,
        get_cached_contract_office,
    )

    existing = getattr(session, "resign_payload", None)
    sy_now = int(getattr(session, "season_calendar_year", 2025) or 2025)
    if getattr(session, "_cpu_rfa_resign_pass", None) != sy_now:
        session._cpu_rfa_resign_pass = sy_now
        try:
            from services.contract_economy import run_cpu_rfa_decisions

            session.cpu_rfa_resign_decisions = run_cpu_rfa_decisions(
                session, schedule_only=True
            )
        except Exception:
            _swallowed_log.debug("cpu rfa re-sign pass failed", exc_info=True)
    if not force and isinstance(existing, dict) and existing.get("version") == STAGE_PAYLOAD_VERSION["re_sign"]:
        # A trade can move a player off the club while this cache still lists him.
        scrub_traded_players_from_resign(session)
        # The cached desk can predate the contract-year burn / new cap year (or a
        # reload), so its cap card showed last year's space until the first Sim
        # Day rebuilt it. Re-read the one user snapshot from the session books.
        try:
            from services.contract_economy import cap_books_for_session, get_team_cap_snapshot_full

            _ut = session.team_by_id.get(session.user_team_id)
            _lg = getattr(session.sim, "league", None)
            if _ut is not None and _lg is not None:
                _bk = cap_books_for_session(session)
                _snap = get_team_cap_snapshot_full(
                    _ut, _lg, session.sim,
                    season_year=_bk["season_year"],
                    calendar_cursor=_bk["calendar_cursor"],
                    regular_season_last_index=_bk["regular_season_last_index"],
                    count_expiring=_bk["count_expiring"],
                    opening_day=_bk["opening_day"],
                )
                if isinstance(_snap, dict) and _snap:
                    _snap["in_season_cap"] = bool(_bk.get("in_season"))
                    existing["cap_snapshot"] = _snap
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return {"contracts": existing, "re_sign": existing}

    office = get_cached_contract_office(session)
    expiring = list(office.get("expiring") or [])
    rfa_rows = list(office.get("rfa_rights") or [])
    contracts = list(office.get("contracts") or [])
    summary = dict(office.get("summary") or {})
    user_team = session.team_by_id.get(session.user_team_id)
    league = getattr(session.sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    try:
        _warn_expiring_goalies(session, user_team, expiring)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    def _enrich_demand(row: Dict[str, Any]) -> Dict[str, Any]:
        pid = str(row.get("player_id") or "")
        player = None
        try:
            from services.draft_player_registry import get_player
            player = get_player(league, pid) if league is not None else None
        except Exception:
            player = None
        if player is None and user_team is not None:
            for p in (
                list(getattr(user_team, "roster", None) or [])
                + list(getattr(user_team, "ahl_roster", None) or [])
                + list(getattr(user_team, "echl_roster", None) or [])
                + list(getattr(user_team, "prospect_pool", None) or [])
            ):
                if str(getattr(p, "id", "")) == pid:
                    player = p
                    break
        # Own expired UFAs sit in the FA pool during the exclusive window.
        if player is None and league is not None and pid:
            for p in list(getattr(league, "free_agents", None) or []):
                if str(getattr(p, "id", "")) == pid:
                    player = p
                    break
        # RFA rights holders are off-roster — resolve via rights entry / player_ref.
        if player is None and user_team is not None and (
            row.get("contract_status") == "rfa_rights" or row.get("can_qualify")
        ):
            try:
                from services.contract_economy import find_rfa_rights, resolve_rfa_player

                entry = find_rfa_rights(user_team, pid)
                player = resolve_rfa_player(entry, league)
            except Exception:
                player = None
        if player is None:
            # Still surface a usable QO-based ask so Rights rows are not blank.
            if row.get("contract_status") == "rfa_rights":
                qo = row.get("qualifying_offer_aav_m") or row.get("previous_aav_m")
                if qo is not None:
                    row.setdefault("player_ask_aav_m", qo)
                    row.setdefault("requested_cap_hit", qo)
                    row.setdefault("requested_term", 1)
                    row.setdefault("aav_m", row.get("previous_aav_m") or qo)
                    row.setdefault("current_cap_hit", row.get("previous_aav_m") or qo)
                row.setdefault("available_actions", contract_row_available_actions(row))
            else:
                row.setdefault("available_actions", contract_row_available_actions(row))
            return row
        try:
            demand = compute_player_demand(player, user_team, league, context="re_sign")
            ask = demand.get("want_aav_m")
            years = int(demand.get("want_years") or 2)
            row["player_ask_aav_m"] = ask
            row["requested_cap_hit"] = ask
            row["requested_term"] = years
            row["expected_aav_range"] = [
                demand.get("min_acceptable_aav_m"),
                round(float(ask or 0) * 1.08, 3) if ask else None,
            ]
            row["expected_term_range"] = [max(1, years - 1), min(8, years + 1)]
            morale = float(getattr(player, "morale", None) or getattr(player, "happiness", 70) or 70)
            row["morale"] = round(morale, 1)
            loyalty = float((demand.get("profile") or {}).get("loyalty") or 0.5)
            importance = float(demand.get("importance") or 0.5)
            try:
                from services.contract_economy import player_destination_factors

                fit = player_destination_factors(player, user_team, league, own_club=True)
            except Exception:
                fit = {"score": 0.0, "factors": [], "label": "Neutral", "summary": ""}
            stay_interest = max(
                0.0,
                min(
                    100.0,
                    50.0 + (loyalty - 0.5) * 40.0 + (morale - 50.0) * 0.45 + importance * 20.0
                    + float(fit.get("score") or 0.0) * 0.6,
                ),
            )
            row["interest_factors"] = list(fit.get("factors") or [])
            row["destination_fit"] = fit
            interest = "High" if stay_interest >= 70 else ("Low" if stay_interest < 45 else "Medium")
            row["interest_label"] = interest
            row["interest_level"] = interest
            row["stay_interest"] = round(stay_interest, 1)
            # Same clause rule the offer evaluator judges by (term, overall AND his
            # security preference). The desk used its own overall/term cut-offs, so it
            # could say "NTC" while the room wanted none, or the other way round.
            try:
                from services.contract_economy import _player_ovr as _ce_ovr, fa_preferred_clause

                row["clause_ask"] = fa_preferred_clause(
                    _ce_ovr(player), years,
                    float((demand.get("profile") or {}).get("security_pref") or 0.5),
                )
            except Exception:
                row["clause_ask"] = "None"
            row["negotiation_state"] = "open" if row.get("can_negotiate") or row.get("can_qualify") else "closed"
            # Persist negotiation baseline on session so reopening does not invent new demands.
            neg_map = getattr(session, "resign_negotiations", None)
            if not isinstance(neg_map, dict):
                session.resign_negotiations = {}
                neg_map = session.resign_negotiations
            if pid and pid not in neg_map:
                neg_map[pid] = {
                    "negotiation_id": f"resign-{pid}-{season_year}",
                    "player_id": pid,
                    "team_id": str(getattr(user_team, "team_id", "") or ""),
                    "negotiation_type": "re_sign",
                    "status": "open",
                    "opened_season": season_year,
                    "current_round": 0,
                    "baseline_demand": {
                        "minimum_acceptance": demand.get("min_acceptable_aav_m"),
                        "target_aav": ask,
                        "target_term": years,
                        "preferred_clause": row.get("clause_ask"),
                    },
                    "team_offers": [],
                    "player_counters": [],
                }
            elif pid and pid in neg_map:
                row["negotiation_id"] = neg_map[pid].get("negotiation_id")
                row["negotiation_round"] = neg_map[pid].get("current_round", 0)
                row["negotiation_status"] = neg_map[pid].get("status")
                pending = neg_map[pid].get("pending_offer")
                if isinstance(pending, dict):
                    row["pending_offer"] = {
                        "aav_m": pending.get("aav_m"),
                        "years": pending.get("years"),
                        "interest": pending.get("interest"),
                        "resolve_days": pending.get("resolve_days"),
                        "days_held": pending.get("days_held"),
                        "days_remaining": max(
                            0,
                            int(pending.get("resolve_days") or 0) - int(pending.get("days_held") or 0),
                        ),
                    }
                    row["negotiation_state"] = "pending"
                # The desk shows his live ask: the number the negotiation room and every
                # offer are judged against. It used to show the ask frozen the day the desk
                # opened, so after a morale swing, a signing or a cap change "They want" on
                # the desk and in the room were two different numbers.
                base = neg_map[pid].setdefault("baseline_demand", {})
                if isinstance(base, dict):
                    base["target_aav"] = ask
                    base["minimum_acceptance"] = demand.get("min_acceptable_aav_m")
                    base["target_term"] = years
                    base["preferred_clause"] = row.get("clause_ask")
                    base.pop("opening_request", None)
                counters = neg_map[pid].get("player_counters") or []
                if counters:
                    last = counters[-1]
                    row["last_counter"] = last
            row["legal_contract_types"] = _resign_legal_contract_types(row, player)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if not row.get("legal_contract_types") and player is not None:
            # ECHL players with no contract on file used to fall out of the try above
            # with no options at all, so they couldn't be offered an AHL deal.
            try:
                row["legal_contract_types"] = _resign_legal_contract_types(row, player)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        row["expiry_type"] = row.get("expiry_status") or row.get("rights_status") or row.get("expiry_type")
        row["current_cap_hit"] = row.get("aav_m") or row.get("cap_hit_m")
        row["current_salary"] = row.get("aav_m") or row.get("cap_hit_m")
        row["available_actions"] = contract_row_available_actions(row)
        return row

    def _resign_legal_contract_types(row: Dict[str, Any], player: Any) -> List[Dict[str, Any]]:
        types = []
        try:
            from services.contract_economy import _player_age as _ce_age, _player_ovr as _ce_ovr2

            ovr = float(_ce_ovr2(player))
            age = int(_ce_age(player))
        except Exception:
            ovr = _safe_attr_float(player, "overall", "ovr")
            age = int(getattr(player, "age", 25) or 25)
        types.append({"id": "nhl_one_way", "label": "NHL one-way", "enabled": True})
        types.append({
            "id": "nhl_two_way",
            "label": "NHL two-way",
            "enabled": ovr < 82 or age <= 24,
            "blocked_reason": None if (ovr < 82 or age <= 24) else "Player expects one-way security",
        })
        level = str(row.get("roster_level") or row.get("league") or "").upper()
        try:
            if user_team is not None and any(player is q for q in (getattr(user_team, "echl_roster", None) or [])):
                level = "ECHL"
            elif user_team is not None and any(player is q for q in (getattr(user_team, "ahl_roster", None) or [])):
                level = level or "AHL"
        except Exception:
            pass
        if ovr < 72 or level in ("AHL", "ECHL"):
            types.append({"id": "ahl", "label": "AHL only", "enabled": True})
            types.append({"id": "ahl_echl_two_way", "label": "AHL/ECHL two-way", "enabled": True})
        if ovr < 65 or level == "ECHL":
            types.append({"id": "echl", "label": "ECHL contract", "enabled": True})
        if age >= 30 and ovr < 74:
            types.append({"id": "pto", "label": "Professional tryout", "enabled": True})
        return types

    # Attach demand bands without exposing hidden formulas.
    expiring = [_enrich_demand(dict(r)) for r in expiring]
    rfa_rows = [_enrich_demand(dict(r)) for r in rfa_rows]
    contracts = [_enrich_demand(dict(r)) for r in contracts]

    # Deduped table universe: all org contracts + RFA rights + own UFAs not already listed.
    contract_ids = {str(r.get("player_id") or "") for r in contracts}
    table_rows = list(contracts)
    for r in rfa_rows:
        pid = str(r.get("player_id") or "")
        if pid and pid not in contract_ids:
            table_rows.append(r)
            contract_ids.add(pid)
    for r in expiring:
        pid = str(r.get("player_id") or "")
        if pid and pid not in contract_ids and (
            bool(r.get("own_ufa")) or str(r.get("contract_status") or "") == "own_ufa"
        ):
            table_rows.append(r)
            contract_ids.add(pid)

    # Phase outcomes keep Accepted / Rejected / Released rows visible until Free Agency.
    outcomes = ensure_resign_phase_outcomes(session)
    live_by_id = {str(r.get("player_id") or ""): r for r in table_rows if r.get("player_id")}

    # Seed open outcomes for anyone currently pending so filters can keep them later.
    for r in list(expiring) + list(rfa_rows):
        pid = str(r.get("player_id") or "")
        if not pid:
            continue
        if pid not in outcomes:
            upsert_resign_phase_outcome(
                session,
                player_id=pid,
                phase_status="open",
                snapshot_row=dict(r),
                name=r.get("name"),
            )

    for pid, outcome in list(outcomes.items()):
        if not isinstance(outcome, dict):
            continue
        status = str(outcome.get("phase_status") or "open")
        snap = dict(outcome.get("snapshot_row") or {})
        live = live_by_id.get(pid)
        if live is not None:
            # Annotate the live row; preserve a snapshot for terminal display if they leave later.
            live["phase_status"] = status
            live["phase_terminal"] = bool(outcome.get("terminal") or status in RESIGN_PHASE_TERMINAL)
            if outcome.get("terms"):
                live["phase_terms"] = outcome.get("terms")
            if outcome.get("last_offer"):
                live["phase_last_offer"] = outcome.get("last_offer")
            if outcome.get("reason"):
                live["phase_reason"] = outcome.get("reason")
            if status in RESIGN_PHASE_TERMINAL:
                live["can_negotiate"] = False
                if status in ("accepted", "released"):
                    live["available_actions"] = []
                    live["pending_offer"] = None
                    live["negotiation_status"] = status
                    live["negotiation_state"] = status
            # Refresh snapshot from live row while they remain on the board.
            upsert_resign_phase_outcome(
                session,
                player_id=pid,
                phase_status=status,
                snapshot_row=dict(live),
                terms=outcome.get("terms"),
                last_offer=outcome.get("last_offer"),
                reason=outcome.get("reason"),
                name=live.get("name") or outcome.get("name"),
            )
        elif status in RESIGN_PHASE_TERMINAL or status in ("rejected", "countered", "pending"):
            # Player left live eligibility (signed / walked) — keep frozen snapshot on the desk.
            row = dict(snap) if snap else {"player_id": pid, "name": outcome.get("name") or pid}
            row["player_id"] = pid
            row["phase_status"] = status
            row["phase_terminal"] = bool(outcome.get("terminal") or status in RESIGN_PHASE_TERMINAL)
            if outcome.get("terms"):
                row["phase_terms"] = outcome.get("terms")
            if outcome.get("last_offer"):
                row["phase_last_offer"] = outcome.get("last_offer")
            if outcome.get("reason"):
                row["phase_reason"] = outcome.get("reason")
            if status == "accepted":
                row["can_negotiate"] = False
                row["available_actions"] = []
                row["contract_status"] = row.get("contract_status") or "signed"
                if int(row.get("years_remaining") or 0) <= 1 and outcome.get("terms"):
                    yrs = outcome["terms"].get("years")
                    if yrs is not None:
                        row["years_remaining"] = yrs
            elif status == "released":
                row["can_negotiate"] = False
                row["can_qualify"] = False
                row["can_release_rights"] = False
                row["available_actions"] = []
                row["contract_status"] = "released"
            table_rows.append(row)
            contract_ids.add(pid)

    def _still_needs_a_decision(row: Dict[str, Any]) -> bool:
        pid = str(row.get("player_id") or "")
        outcome = outcomes.get(pid) if isinstance(outcomes.get(pid), dict) else {}
        status = str(
            outcome.get("phase_status")
            or row.get("phase_status")
            or row.get("negotiation_status")
            or ""
        ).lower()
        if status:
            row["phase_status"] = status
        if status in ("accepted", "released", "lapsed"):
            row["pending_offer"] = None
            row["negotiation_status"] = status
            row["negotiation_state"] = status
            return False
        if row.get("extension_signed") or str(row.get("contract_status") or "") == "extended":
            return False
        if isinstance(row.get("pending_extension"), dict):
            return False
        return True

    grouped = {
        "pending_ufa": [
            r for r in expiring
            if str(r.get("expiry_status") or r.get("rights") or "").upper() == "UFA"
            and _still_needs_a_decision(r)
        ],
        "pending_rfa": (
            [
                r for r in expiring
                if str(r.get("expiry_status") or r.get("rights") or "").upper() == "RFA"
                and _still_needs_a_decision(r)
            ]
            + [r for r in rfa_rows if _still_needs_a_decision(r)]
        ),
        "buyout_candidates": list(office.get("buyout_candidates") or [])[:12],
        "signed_next_season": [r for r in contracts if int(r.get("years_remaining") or 0) > 1],
        "goalies": [r for r in contracts if str(r.get("position") or "").upper() == "G"],
        "extension_eligible": [r for r in table_rows if r.get("extension_eligible")],
        "phase_accepted": [r for r in table_rows if str(r.get("phase_status") or "") == "accepted"],
        "phase_rejected": [r for r in table_rows if str(r.get("phase_status") or "") == "rejected"],
        "phase_released": [r for r in table_rows if str(r.get("phase_status") or "") == "released"],
    }

    blocking_decisions = []
    rfa_warnings = []
    for r in rfa_rows:
        if r.get("can_qualify") or r.get("can_release_rights"):
            # RFA rights can carry into Free Agency (qualify / offer sheet later).
            # Do not hard-block July 1 open — warn only.
            rfa_warnings.append({
                "player_id": r.get("player_id"),
                "name": r.get("name"),
                "code": "rfa_rights",
                "message": f"{r.get('name') or 'Player'}: qualify or release RFA rights",
            })

    pending_decisions = list(grouped["pending_ufa"]) + list(grouped["pending_rfa"])
    # Deduplicate pending by player_id
    seen_pending = set()
    pending_unique = []
    for r in pending_decisions:
        pid = str(r.get("player_id") or "")
        if not pid or pid in seen_pending:
            continue
        seen_pending.add(pid)
        pending_unique.append(r)

    warnings = []
    if summary.get("ufaCount"):
        warnings.append(f"{summary.get('ufaCount')} pending UFAs")
    if summary.get("rfaCount"):
        warnings.append(f"{summary.get('rfaCount')} RFA situations")
    if rfa_warnings:
        warnings.append(f"{len(rfa_warnings)} RFA rights still open (can resolve during Free Agency)")

    remaining_count = len(rfa_warnings)
    resolved_count = max(0, int(summary.get("rfaCount") or 0) - remaining_count)
    window = ensure_own_fa_window(session)
    bonus = team_signing_bonus_eligibility(session)
    try:
        from services.farm_desk import farm_payload

        farm = farm_payload(session)
    except Exception:
        _swallowed_log.exception("farm desk failed")
        farm = {"players": [], "counts": {}}
    can_continue = bool(window.get("complete"))
    if not can_continue:
        warnings.append(
            f"Exclusive window Day {window.get('day', 0)}/{window.get('days_total', OWN_FA_MORATORIUM_DAYS)} — "
            "Sim all 7 re-sign days before free agency opens"
        )

    payload = {
        "version": STAGE_PAYLOAD_VERSION["re_sign"],
        "season_year": season_year,
        "contracts": table_rows,
        "expiring_contracts": expiring,
        "cap_snapshot": office.get("cap_snapshot") or office.get("team_cap") or {},
        "contract_slots": office.get("contract_slots") or {},
        "summary": {
            **summary,
            "pendingDecisions": len(pending_unique),
            "blockingDecisions": 0,
            "openRfaRights": remaining_count,
            "tableRows": len(table_rows),
            "phaseAccepted": len(grouped.get("phase_accepted") or []),
            "phaseRejected": len(grouped.get("phase_rejected") or []),
            "phaseReleased": len(grouped.get("phase_released") or []),
        },
        "grouped": grouped,
        "rfa_rights": rfa_rows,
        "pending_decisions": pending_unique,
        "blocking_decisions": blocking_decisions,
        "open_rfa_rights": rfa_warnings,
        "phase_outcomes": dict(ensure_resign_phase_outcomes(session)),
        "needs": (office.get("team") or {}).get("needs") or {},
        "team": office.get("team") or {},
        "stage_status": "ready",
        "can_continue": can_continue,
        "blocking_reasons": [],
        "warning_reasons": warnings,
        "resolved_count": resolved_count,
        "remaining_count": remaining_count,
        "own_fa_window": window,
        "farm": farm,
        "signing_bonus": bonus,
        "instant_accept_interest": INSTANT_ACCEPT_INTEREST,
        "available_actions": ["sim_negotiation_day", "open_cap_ledger", "continue_to_free_agency", "back_to_hub"],
    }
    session.resign_payload = payload
    return {"contracts": payload, "re_sign": payload}


def _warn_user_fa_holes(session: FranchiseSession) -> None:
    """Opening-day alert when the user's NHL depth chart has a hole (e.g. both goalies walked)."""
    from services.contract_economy import _position_bucket

    team = (getattr(session, "team_by_id", None) or {}).get(str(getattr(session, "user_team_id", "") or ""))
    if team is None:
        return
    roster = list(getattr(team, "roster", None) or [])
    ahl = list(getattr(team, "ahl_roster", None) or [])
    counts = {"G": 0, "D": 0, "F": 0}
    for p in roster:
        b = _position_bucket(p)
        key = "G" if b == "G" else ("D" if b in ("D", "LD", "RD") else "F")
        counts[key] += 1
    ahl_g = sum(1 for p in ahl if _position_bucket(p) == "G")
    holes = []
    if counts["G"] < 2:
        holes.append(
            f"{counts['G']} NHL goalie{'s' if counts['G'] != 1 else ''}"
            + (f" ({ahl_g} in the AHL)" if ahl_g else "")
        )
    if counts["D"] < 6:
        holes.append(f"{counts['D']} NHL defensemen")
    if counts["F"] < 12:
        holes.append(f"{counts['F']} NHL forwards")
    if not holes:
        return
    from services.franchise_sim import _append_showcase_popup

    yr = int(getattr(session, "season_calendar_year", 0) or 0)
    _append_showcase_popup(session, f"fa_holes:{yr}", {
        "kind": "breaking_news",
        "source_label": "Free Agency",
        "theme": "warning",
        "headline": "Roster holes heading into free agency",
        "summary": "You're short: " + ", ".join(holes) + ". Sign free agents or trade before the season — "
        "a club needs 2 goalies, 6 D and 12 forwards dressed.",
        "actions": [
            {"id": "freeagency", "label": "Open Free Agency", "primary": True},
            {"id": "roster", "label": "Roster"},
        ],
    })


def _dedupe_news(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The wire merges the signing log and the market log, which both carry each signing."""
    seen: set = set()
    out: List[Dict[str, Any]] = []
    for row in items:
        key = str((row or {}).get("text") or "")
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _offer_sheet_payload(session: FranchiseSession) -> Dict[str, Any]:
    try:
        from services.contract_economy import list_offer_sheet_targets

        return list_offer_sheet_targets(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return {"targets": [], "tiers": [], "max_term": 0}


@_one_at_a_time
def _open_free_agency(session: FranchiseSession, *, force: bool = False) -> Dict[str, Any]:
    from services.contract_economy import (
        expire_pending_july1_contracts,
        release_unresigned_free_agents,
        run_cpu_own_ufa_resign,
        run_cpu_rfa_decisions,
        sync_all_team_cap_fields,
    )
    from services.fa_market_engine import ensure_fa_market_book, tick_free_agency_market

    _refresh_cap_books(session)
    window = own_fa_window_status(session)
    # Entering the Free Agency stage always opens the market (July 1). The
    # exclusive window is optional negotiating time on the re-sign desk — it must
    # not leave the Wire empty when the GM chooses Open Free Agency.
    if not force and not window.get("complete") and not session.free_agency_open:
        return {
            "ok": False,
            "status": "blocked",
            "reason": "exclusive_window",
            "message": (
                f"Sim all {OWN_FA_MORATORIUM_DAYS} re-sign days before opening free agency "
                f"({int(window.get('day') or 0)}/{OWN_FA_MORATORIUM_DAYS} complete)."
            ),
            "own_fa_window": window,
        }

    existing_market = getattr(session, "free_agency_market_payload", None)
    already_open = bool(session.free_agency_open)
    _sy_open = int(getattr(session, "season_calendar_year", 2025) or 2025)
    if not already_open and getattr(session, "_fa_book_summer", None) != _sy_open:
        # A new summer starts a new market. Saves from before the rollover reset
        # carried last July's book (day 39) into year 2+, so "Sim to season start"
        # (which runs the market only up to day 21) skipped free agency entirely:
        # 90+ UFAs went unsigned and clubs opened the season $25M+ under the cap.
        session.fa_market_book = {}
        session.fa_market_day = 0
        from services.contract_economy import set_transaction_clock as _new_clock

        _new_clock(session)
        session.cpu_fa_wave = 0  # last summer's counter skipped this summer's opening-day offers
        session._fa_book_summer = _sy_open
    wave = int(getattr(session, "cpu_fa_wave", 0) or 0)

    # Anyone not re-signed leaves the roster even if July 1 already ran and only
    # burned the pending flag. Their old cap hit was still on the books, and they
    # never reached the UFA wire. Runs on an already-open market too.
    sy_now = int(getattr(session, "season_calendar_year", 2025) or 2025)
    if getattr(session, "_fa_unsigned_released_for", None) != sy_now:
        session.july1_roster_release = release_unresigned_free_agents(session)
        session._fa_unsigned_released_for = sy_now
        try:
            _scrub_lines_of_departed_players(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    # Idempotent: July 1 burn → RFAs + own UFAs, then opens the living market.
    if not already_open or force:
        # Final-year UFAs deferred at salary-cap become free agents here (July 1).
        if not getattr(session, "july1_contracts_expired", False):
            session.july1_expiry_report = expire_pending_july1_contracts(session)
        # Before the market opens, clubs with room take bad deals off capped clubs
        # for picks, so those clubs can spend in free agency. Once per summer.
        if getattr(session, "_cap_broker_summer", None) != sy_now:
            session._cap_broker_summer = sy_now
            try:
                from services.contract_economy import run_cpu_cap_space_broker_pass

                session.cap_broker_summer_report = run_cpu_cap_space_broker_pass(session, max_trades=4)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        if not getattr(session, "cpu_rfa_decisions", None):
            session.cpu_rfa_decisions = run_cpu_rfa_decisions(session)
        try:
            session.user_unqualified_rfa_report = release_unqualified_user_rfas(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if not getattr(session, "cpu_own_ufa_resign", None):
            # Retain stars on CPU clubs BEFORE exclusivity clears onto Opening Day.
            session.cpu_own_ufa_resign = run_cpu_own_ufa_resign(session)
        try:
            league = getattr(session.sim, "league", None)
            sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
            if league is not None:
                from app.sim_engine.league_hierarchy_bootstrap import (
                    ensure_overseas_fa_pool,
                    maybe_spawn_overseas_star,
                )

                ensure_overseas_fa_pool(league, session.sim.rng, min_count=120)
                maybe_spawn_overseas_star(league, session.sim.rng, sy)
                try:
                    from services.league_governance import run_europe_moves

                    session.europe_moves_report = run_europe_moves(session)
                except Exception:
                    _swallowed_log.debug("europe moves failed", exc_info=True)
                sync_all_team_cap_fields(league, session.sim, season_year=sy)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            from services.euro_leagues import sync_euro_to_date

            sync_euro_to_date(session)  # closes the European season, so expired deals are on the board
        except Exception:
            _swallowed_log.exception("European season did not close for the market")
        try:
            from services.summer_kids import open_market

            open_market(session)
        except Exception:
            _swallowed_log.exception("college and undrafted players did not reach the market")
        ensure_fa_market_book(session)
        try:
            _warn_user_fa_holes(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if wave < 1:
            # Offers circulate, but nobody signs before the live event starts.
            tick = tick_free_agency_market(
                session,
                days=1,
                opening_day=True,
                max_signings_per_day=0,
                max_offers_per_day=2000,
            )
            session.cpu_fa_wave = 1
            session._last_fa_market_tick = tick
        elif force and int(getattr(session, "fa_market_day", 0) or 0) < 2:
            tick_free_agency_market(session, days=1, max_signings_per_day=3)
        session.free_agency_open = True
        session.own_fa_window_active = False
        # Release exclusive home-team UFAs onto the open market.
        try:
            league = getattr(session.sim, "league", None)
            for pool_attr in ("free_agents", "overseas_free_agents"):
                for p in list(getattr(league, pool_attr, None) or []) if league else []:
                    try:
                        setattr(p, "ufa_exclusive", False)
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    # After the one-time open work, assemble the Wire through the shared path.
    # Fresh open refreshes pricing once; repeat opens are routed to light assemble
    # by build_free_agency_desk before we get here.
    if not already_open or force:
        try:
            league = getattr(session.sim, "league", None)
            sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
            if league is not None:
                from app.sim_engine.league_hierarchy_bootstrap import ensure_overseas_fa_pool
                from services.franchise_sim import resync_league_ages_to_session

                ensure_overseas_fa_pool(league, session.sim.rng, min_count=120)
                sync_all_team_cap_fields(league, session.sim, season_year=sy)
                resync_league_ages_to_session(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            session._cached_contract_office_payload = None
            session._cached_fa_desk = None
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    assembled = _assemble_fa_wire_payload(
        session,
        light=True,
        refresh_pricing=bool(not already_open or force),
        sync_caps=False,
    )
    market = dict(assembled.get("free_agency_market") or {})
    office = assembled.get("office") if isinstance(assembled.get("office"), dict) else {}
    summary = office.get("summary") or {}
    market["offer_sheets"] = _offer_sheet_payload(session)
    market["own_rfas"] = _own_rfa_rows(session)
    market["market_status"] = "open" if session.free_agency_open else "closed"
    market["cap_release"] = dict(getattr(session, "fa_cap_release_note", None) or {})
    market["stage_status"] = "ready"
    market["can_continue"] = True
    market["blocking_reasons"] = []
    market["warning_reasons"] = (
        ["Pending RFAs still unresolved"] if (summary.get("rfaCount") or 0) > 0 else []
    )
    market["available_actions"] = [
        "advance_fa_day",
        "advance_fa_week",
        "advance_fa_month",
        "open_cap_ledger_fa",
        "continue_to_roster_check",
        "back_to_hub",
    ]
    if isinstance(existing_market, dict) and already_open and not force:
        market["wave"] = existing_market.get("wave", market.get("wave"))
        market["fa_market_day"] = existing_market.get("fa_market_day", market.get("fa_market_day"))
    session.free_agency_market_payload = market
    session.free_agents_payload = list(assembled.get("free_agents") or market.get("free_agents") or [])
    return {
        "ok": True,
        "free_agents": session.free_agents_payload,
        "free_agency_market": market,
        "office": office,
        "cpu_signings": session.cpu_fa_signings,
        "cpu_rfa_decisions": session.cpu_rfa_decisions,
    }


#: A deal he "takes home" is no sure thing: about 65% sign, 35% walk away.
TAKE_HOME_SIGN_BASE = 0.65


def take_home_decision(session: Any, pid: str, pending: Dict[str, Any], entry: Dict[str, Any]) -> Tuple[bool, float]:
    """Roll whether a player who took an offer home actually signs it.

    Centered on 65% at a typical 'considering' interest (~75, measured): a warm
    meter (87) is about 79%, a lukewarm one (61) about 48%. Re-sending the same deal he
    already turned down is half as likely to land (he wants something new), so the
    roll can't just be re-tried for free. Seeded per player/offer/day so a reload
    gives the same answer.
    """
    import random as _r

    interest = float(pending.get("interest") or 0.0) or 75.0
    p = TAKE_HOME_SIGN_BASE + (interest - 75.0) * 0.012
    prev = entry.get("take_home_declined") if isinstance(entry, dict) else None
    try:
        aav = float(pending.get("aav_m") or 0.0)
        yrs = int(pending.get("years") or 1)
    except (TypeError, ValueError):
        aav, yrs = 0.0, 1
    if isinstance(prev, dict):
        if aav <= float(prev.get("aav_m") or 0.0) * 1.03 and yrs == int(prev.get("years") or 0):
            p *= 0.5
    p = max(0.25, min(0.88, p))
    day = int(getattr(session, "own_fa_window_day", 0) or 0) + int(getattr(session, "fa_market_day", 0) or 0) * 7 \
        + int(getattr(session, "calendar_cursor", 0) or 0) * 13
    seed = f"takehome|{pid}|{aav:.3f}|{yrs}|{day}|{getattr(session, 'season_calendar_year', 0)}"
    roll = _r.Random(seed).random()
    return roll < p, round(p, 3)


def _take_home_declined(session: Any, pid: str, entry: Dict[str, Any], pending: Dict[str, Any],
                        player: Any, p: float, *, keep_talks: bool = True) -> Dict[str, Any]:
    name = str(getattr(player, "name", None) or getattr(player, "full_name", pid) or pid)
    entry["pending_offer"] = None
    entry["status"] = "open" if keep_talks else "lapsed"
    entry["take_home_declined"] = {
        "aav_m": pending.get("aav_m"),
        "years": pending.get("years"),
        "chance": p,
    }
    msg = (
        f"{name} took your offer home (${float(pending.get('aav_m') or 0):.2f}M × "
        f"{int(pending.get('years') or 1)} yrs) and decided against it."
        + (" Talks are still open, but he wants something better than that deal." if keep_talks else "")
    )
    entry["last_feedback"] = msg
    return {
        "player_id": pid,
        "name": name,
        "reason": "declined_after_thinking",
        "sign_chance": p,
        "feedback": msg,
        "your_aav_m": pending.get("aav_m"),
        "your_years": pending.get("years"),
    }


def advance_contract_negotiation_day(session: FranchiseSession, *, days: int = 1) -> Dict[str, Any]:
    """Advance the exclusive own-FA window and resolve pending offers.

    Insane offers already signed instantly. Competitive offers sit on the table and
    resolve after their resolve_days — Sim Day is how you watch players sign.
    """
    from services.contract_economy import (
        _find_player_in_league,
        sign_player_to_team,
    )

    days = max(1, min(14, int(days or 1)))
    ensure_own_fa_window(session)
    if session.free_agency_open:
        return {
            "ok": False,
            "reason": "Open free agency has already started",
            "own_fa_window": own_fa_window_status(session),
        }

    sim = session.sim
    league = getattr(sim, "league", None)
    user_team = session.team_by_id.get(str(session.user_team_id))
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    neg_map = getattr(session, "resign_negotiations", None)
    if not isinstance(neg_map, dict):
        session.resign_negotiations = {}
        neg_map = session.resign_negotiations

    signed: List[Dict[str, Any]] = []
    still_pending: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for _ in range(days):
        session.own_fa_window_day = int(getattr(session, "own_fa_window_day", 0) or 0) + 1
        try:
            from services.contract_economy import run_cpu_rfa_decisions

            day_now = int(session.own_fa_window_day)
            run_cpu_rfa_decisions(
                session,
                fa_day=day_now,
                final=day_now >= OWN_FA_MORATORIUM_DAYS,
            )
        except Exception:
            _swallowed_log.debug("cpu rfa day pass failed", exc_info=True)
        for pid, entry in list(neg_map.items()):
            if not isinstance(entry, dict):
                continue
            pending = entry.get("pending_offer")
            if not isinstance(pending, dict):
                continue
            pending["days_held"] = int(pending.get("days_held") or 0) + 1
            need = max(1, int(pending.get("resolve_days") or 2))
            interest = float(pending.get("interest") or 0)
            if pending["days_held"] < need:
                still_pending.append(
                    {
                        "player_id": pid,
                        "days_held": pending["days_held"],
                        "resolve_days": need,
                        "interest": interest,
                    }
                )
                continue
            player, _owner = _find_player_in_league(league, str(pid))
            _owner_tid = str(getattr(_owner, "team_id", getattr(_owner, "id", "")) or "") if _owner is not None else ""
            traded_away = bool(_owner_tid) and _owner_tid != str(session.user_team_id)
            if player is None or user_team is None or traded_away:
                entry["status"] = "lapsed"
                entry["pending_offer"] = None
                rejected.append({"player_id": pid, "reason": "traded" if traded_away else "player_missing"})
                try:
                    upsert_resign_phase_outcome(
                        session,
                        player_id=str(pid),
                        phase_status="lapsed",
                        reason="player_missing",
                    )
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                continue
            signs, p_sign = take_home_decision(session, str(pid), pending, entry)
            if not signs:
                row = _take_home_declined(session, str(pid), entry, pending, player, p_sign)
                rejected.append(row)
                try:
                    upsert_resign_phase_outcome(
                        session,
                        player_id=str(pid),
                        phase_status="open",
                        name=row["name"],
                        reason="declined_after_thinking",
                        last_offer=dict(pending),
                    )
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                continue
            offer = {
                "aav_m": pending.get("aav_m"),
                "years": pending.get("years"),
                "ntc": pending.get("ntc"),
                "nmc": pending.get("nmc"),
                "ntc_mode": pending.get("ntc_mode") or "",
                "m_ntc": bool(pending.get("m_ntc")),
                "modified_no_trade_teams": pending.get("modified_no_trade_teams") or 0,
                "ntc_teams": list(pending.get("ntc_teams") or []),
                "signing_bonus_m": pending.get("signing_bonus_m") or 0,
                "two_way": pending.get("two_way"),
                "contract_category": pending.get("contract_category") or "nhl_one_way",
                "context": pending.get("context") or "re_sign",
                "force": True,
                "resolve_pending": True,
                "_session": session,
            }
            result = sign_player_to_team(player, user_team, league, season_year, offer)
            if result.get("ok") and result.get("status") == "accepted":
                entry["status"] = "accepted"
                entry["pending_offer"] = None
                name = str(getattr(player, "name", None) or getattr(player, "full_name", pid) or pid)
                signing = {
                    "player_id": pid,
                    "name": name,
                    "aav_m": pending.get("aav_m"),
                    "years": pending.get("years"),
                    "window_day": int(session.own_fa_window_day),
                    "interest": interest,
                }
                signed.append(signing)
                session.own_fa_window_signings = list(getattr(session, "own_fa_window_signings", None) or [])
                session.own_fa_window_signings.append(signing)
                try:
                    upsert_resign_phase_outcome(
                        session,
                        player_id=str(pid),
                        phase_status="accepted",
                        name=name,
                        terms={"aav_m": pending.get("aav_m"), "years": pending.get("years")},
                        last_offer=dict(pending),
                    )
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            else:
                entry["status"] = "lapsed"
                entry["pending_offer"] = None
                rejected.append({"player_id": pid, "reason": result.get("reason") or "failed"})
                try:
                    upsert_resign_phase_outcome(
                        session,
                        player_id=str(pid),
                        phase_status="lapsed",
                        name=str(getattr(player, "name", None) or pid),
                        reason=str(result.get("reason") or "failed"),
                        last_offer=dict(pending),
                    )
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)

    invalidate_offseason_decision_payloads(session, reason="advance_negotiation_day")
    refreshed = _prepare_resign_payload(session, force=True)
    window = own_fa_window_status(session)
    return {
        "ok": True,
        "days_advanced": days,
        "signed": signed,
        "still_pending": still_pending,
        "rejected": rejected,
        "own_fa_window": window,
        "re_sign": refreshed.get("re_sign") or refreshed.get("contracts"),
        "contracts": refreshed.get("contracts") or refreshed.get("re_sign"),
    }


def _user_targets_lost_to_cpu(session: FranchiseSession, tick: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Players the user had an offer out to who signed with a CPU club this tick."""
    neg_map = getattr(session, "resign_negotiations", None)
    if not isinstance(neg_map, dict):
        return []
    user_tid = str(getattr(session, "user_team_id", "") or "")
    lost: List[Dict[str, Any]] = []
    for s in list(tick.get("signings") or []):
        pid = str(s.get("player_id") or "")
        if not pid or str(s.get("team_id") or "") == user_tid:
            continue
        entry = neg_map.get(pid)
        pending = entry.get("pending_offer") if isinstance(entry, dict) else None
        if not isinstance(pending, dict):
            continue
        ctx = str(pending.get("context") or "").lower()
        if ctx and ctx not in ("ufa", "free_agency", "fa"):
            continue
        entry["status"] = "lapsed"
        entry["pending_offer"] = None
        name = str(s.get("name") or pid)
        team = str(s.get("team_name") or s.get("team_abbrev") or "another club")
        lost.append({
            "player_id": pid,
            "name": name,
            "reason": "signed_elsewhere",
            "signed_team_id": str(s.get("team_id") or ""),
            "signed_team_name": team,
            "signed_team_abbrev": str(s.get("team_abbrev") or ""),
            "aav_m": s.get("aav_m"),
            "years": s.get("years"),
            "your_aav_m": pending.get("aav_m"),
            "your_years": pending.get("years"),
            "feedback": (
                f"{name} signed with {team} · {s.get('aav_m')}M × {s.get('years')}y "
                f"(your offer: {pending.get('aav_m')}M × {pending.get('years')}y)"
            ),
        })
    return lost


def resolve_user_fa_pending_offers(session: FranchiseSession, *, days: int = 1) -> Dict[str, Any]:
    """Resolve pending user FA offers when Sim Day advances the open market.

    Same mechanics as the exclusive re-sign window — competitive offers sit for
    resolve_days, then force-sign. Instant accepts already cleared the pool.
    """
    from services.contract_economy import _find_player_in_league, sign_player_to_team
    from services.fa_market_engine import mark_fa_player_signed, record_user_fa_offer

    days = max(1, min(45, int(days or 1)))
    sim = session.sim
    league = getattr(sim, "league", None)
    user_team = session.team_by_id.get(str(session.user_team_id))
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    neg_map = getattr(session, "resign_negotiations", None)
    if not isinstance(neg_map, dict):
        return {"signed": [], "still_pending": [], "rejected": []}

    signed: List[Dict[str, Any]] = []
    still_pending: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for _ in range(days):
        for pid, entry in list(neg_map.items()):
            if not isinstance(entry, dict):
                continue
            pending = entry.get("pending_offer")
            if not isinstance(pending, dict):
                continue
            ctx = str(pending.get("context") or "").lower()
            phase_now = str(getattr(session, "phase", "") or "").lower()
            in_season = phase_now in ("regular", "preseason", "playoffs", "playoff_ready")
            if ctx and ctx not in ("ufa", "free_agency", "fa", ""):
                # Offseason re-sign offers use the exclusive-window Sim Day clock.
                # In-season offers have to age on the regular calendar or nothing happens.
                if ctx in ("re_sign", "resign", "extension") and not in_season:
                    continue
            pending["days_held"] = int(pending.get("days_held") or 0) + 1
            need = max(1, int(pending.get("resolve_days") or 2))
            interest = float(pending.get("interest") or 0)
            if pending["days_held"] < need:
                still_pending.append(
                    {
                        "player_id": pid,
                        "days_held": pending["days_held"],
                        "resolve_days": need,
                        "interest": interest,
                    }
                )
                continue
            player, owner = _find_player_in_league(league, str(pid))
            if player is None or user_team is None:
                entry["status"] = "lapsed"
                entry["pending_offer"] = None
                rejected.append({"player_id": pid, "reason": "player_missing"})
                continue
            if owner is not None and owner is not user_team:
                entry["status"] = "lapsed"
                entry["pending_offer"] = None
                name = str(getattr(player, "name", None) or getattr(player, "full_name", pid) or pid)
                rejected.append({
                    "player_id": pid,
                    "name": name,
                    "reason": "signed_elsewhere",
                    "feedback": f"{name} signed elsewhere.",
                })
                continue
            if ctx in ("ufa", "free_agency", "fa", ""):
                # Decision day: he takes the best offer on the board, not just yours.
                try:
                    from services.fa_market_engine import sign_with_best_cpu_rival, user_fa_offer_standing

                    standing = user_fa_offer_standing(
                        session,
                        player,
                        float(pending.get("aav_m") or 0),
                        int(pending.get("years") or 1),
                        league=league,
                    )
                    if standing.get("rival") is not None and float(standing.get("ratio") or 0) < 0.985:
                        better = [
                            r for r in standing.get("rivals") or []
                            if float(r.get("value") or 0) > float(standing.get("user_value") or 0) * 1.015
                        ]
                        row = sign_with_best_cpu_rival(session, player, better)
                        if row is not None:
                            entry["status"] = "lapsed"
                            entry["pending_offer"] = None
                            name = str(getattr(player, "name", None) or getattr(player, "full_name", pid) or pid)
                            rejected.append({
                                "player_id": pid,
                                "name": name,
                                "reason": "signed_elsewhere",
                                "signed_team_id": row.get("team_id"),
                                "signed_team_name": row.get("team_name"),
                                "signed_team_abbrev": row.get("team_abbrev"),
                                "aav_m": row.get("aav_m"),
                                "years": row.get("years"),
                                "your_aav_m": pending.get("aav_m"),
                                "your_years": pending.get("years"),
                                "feedback": (
                                    f"{name} took a better offer from {row.get('team_name')} "
                                    f"(${float(row.get('aav_m') or 0):.2f}M × {int(row.get('years') or 1)} yrs)."
                                ),
                            })
                            continue
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            signs, p_sign = take_home_decision(session, str(pid), pending, entry)
            if not signs:
                # FA: he stays on the market; extension: talks stay open.
                rejected.append(_take_home_declined(session, str(pid), entry, pending, player, p_sign))
                if ctx in ("ufa", "free_agency", "fa", ""):
                    # Pull the user's bid off his market board; he's still a free agent.
                    try:
                        from services.fa_market_engine import ensure_fa_market_book

                        _bk = ensure_fa_market_book(session)
                        _me = (_bk.get("entries") or {}).get(str(pid))
                        if isinstance(_me, dict):
                            _uid = str(getattr(session, "user_team_id", "") or "")
                            _me["offers"] = [o for o in list(_me.get("offers") or []) if str(o.get("team_id")) != _uid]
                            _me["offer_count"] = len(_me["offers"])
                            _me["reason"] = "Turned down your offer after thinking it over"
                            _bk.setdefault("log", []).append({
                                "kind": "offer",
                                "text": f"{_me.get('name') or pid} turns down your offer after taking it home",
                            })
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
                continue
            offer = {
                "aav_m": pending.get("aav_m"),
                "years": pending.get("years"),
                "ntc": pending.get("ntc"),
                "nmc": pending.get("nmc"),
                "ntc_mode": pending.get("ntc_mode") or "",
                "m_ntc": bool(pending.get("m_ntc")),
                "modified_no_trade_teams": pending.get("modified_no_trade_teams") or 0,
                "ntc_teams": list(pending.get("ntc_teams") or []),
                "signing_bonus_m": pending.get("signing_bonus_m") or 0,
                "two_way": pending.get("two_way"),
                "contract_category": pending.get("contract_category") or "nhl_one_way",
                "context": "extension" if ctx in ("re_sign", "resign", "extension") else "ufa",
                "force": True,
                "resolve_pending": True,
                "_session": session,
            }
            result = sign_player_to_team(player, user_team, league, season_year, offer)
            if result.get("ok") and result.get("status") == "accepted":
                entry["status"] = "accepted"
                entry["pending_offer"] = None
                name = str(getattr(player, "name", None) or getattr(player, "full_name", pid) or pid)
                signing = {
                    "player_id": pid,
                    "name": name,
                    "aav_m": pending.get("aav_m"),
                    "years": pending.get("years"),
                    "interest": interest,
                    "team_id": str(session.user_team_id),
                }
                signed.append(signing)
                try:
                    mark_fa_player_signed(session, str(pid))
                    record_user_fa_offer(
                        session,
                        player_id=str(pid),
                        aav_m=float(pending.get("aav_m") or 0),
                        years=int(pending.get("years") or 1),
                        ntc=bool(pending.get("ntc")),
                        nmc=bool(pending.get("nmc")),
                        status="accepted",
                    )
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                cpu = getattr(session, "cpu_fa_signings", None)
                if not isinstance(cpu, dict):
                    cpu = {"signings": []}
                    session.cpu_fa_signings = cpu
                cpu.setdefault("signings", []).append({
                    **signing,
                    "team_name": "Your club",
                    "source": "user_pending_resolve",
                })
            else:
                entry["status"] = "lapsed"
                entry["pending_offer"] = None
                name = str(getattr(player, "name", None) or getattr(player, "full_name", pid) or pid)
                pr = result.get("player_response")
                feedback = None
                if isinstance(pr, dict):
                    feedback = pr.get("feedback")
                rejected.append({
                    "player_id": pid,
                    "name": name,
                    "reason": result.get("reason") or "failed",
                    "feedback": feedback or result.get("reason") or f"{name} declined.",
                })

    return {"signed": signed, "still_pending": still_pending, "rejected": rejected}


def advance_free_agency_day(session: FranchiseSession, *, days: int = 1, assemble: bool = True) -> Dict[str, Any]:
    """
    Advance free-agency market time by N days (default 1).
    CPU teams extend offers; players evaluate / wait / sign on staggered schedules.
    User pending FA offers also age and resolve on the same clock.
    ``assemble=False`` skips rebuilding the Wire payload (the live event has its own view).
    """
    from services.fa_market_engine import tick_free_agency_market

    days = max(1, min(45, int(days or 1)))
    try:
        from services.roster_compliance import watch_user_org

        watch_user_org(session, "free agency")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if not getattr(session, "free_agency_open", False):
        # At the free agency stage the market opens, period. Without force the unused re-sign
        # window blocked it, the block was swallowed, and "Sim to season start" skipped the
        # whole market: 90-rated players sat unsigned on opening night with clubs $30M under.
        opened = _open_free_agency(session, force=str(getattr(session, "offseason_stage", "") or "") == "free_agency")
        if not getattr(session, "free_agency_open", False):
            return {**opened, "ok": False, "day": int(getattr(session, "fa_market_day", 0) or 0)}
        # Opening already ticked day 1; for multi-day requests continue remaining days
        remaining = days - 1
        if remaining <= 0:
            market = opened.get("free_agency_market") or {}
            return {
                "ok": True,
                "free_agency_market": market,
                "free_agents": opened.get("free_agents"),
                "cpu_signings": session.cpu_fa_signings,
                "day": int(getattr(session, "fa_market_day", 0) or 0),
                "phase": market.get("market_phase"),
                "tick": getattr(session, "_last_fa_market_tick", None),
            }
        days = remaining

    user_resolve = resolve_user_fa_pending_offers(session, days=days)
    try:
        from services.contract_economy import run_cpu_offer_sheet_pass, tick_offer_sheets

        run_cpu_offer_sheet_pass(session, max_sheets=2)
        tick_offer_sheets(session)
        from services.contract_economy import run_player_arbitration_elections

        run_player_arbitration_elections(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    tick = tick_free_agency_market(session, days=days)
    try:
        from services.summer_kids import tick as tick_kids

        tick["signings"] = [*(tick.get("signings") or []), *tick_kids(session, days)]
    except Exception:
        _swallowed_log.exception("college and undrafted signings failed")
    try:
        # CPU clubs settle the RFAs they held back for the offer-sheet window.
        from services.contract_economy import run_cpu_rfa_decisions

        _day_now = int(tick.get("day") or getattr(session, "fa_market_day", 0) or 0)
        _late = run_cpu_rfa_decisions(session, fa_day=_day_now)
        _prior = dict(getattr(session, "cpu_rfa_decisions", None) or {})
        for _k in ("re_signed", "walked"):
            _prior[_k] = list(_prior.get(_k) or []) + list(_late.get(_k) or [])
            _prior[f"{_k}_count"] = len(_prior[_k])
        session.cpu_rfa_decisions = _prior
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session._last_fa_market_tick = tick
    # Tick already mutated the book — rebuild Wire lightly (no July-1 open path,
    # no full destination-fit annotate). Bust desk/office caches so the next GET
    # matches the day that just simmed.
    try:
        session._cached_fa_desk = None
        session._cached_contract_office_payload = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if not assemble:
        try:
            from services.international_tournaments import youth_tick

            youth_tick(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return {
            "ok": True,
            "day": int(tick.get("day") or getattr(session, "fa_market_day", 0) or 0),
            "tick": tick,
            "user_resolve": user_resolve,
        }
    refreshed = _assemble_fa_wire_payload(
        session, light=True, refresh_pricing=False, sync_caps=False
    )
    market = dict(refreshed.get("free_agency_market") or {})
    market["version"] = STAGE_PAYLOAD_VERSION["free_agency"]
    market["fa_market_day"] = int(tick.get("day") or getattr(session, "fa_market_day", 0) or 0)
    # Merge user signings into the wire so Sim Day always moves the feed.
    wire = list(market.get("market_news") or [])
    for s in list(user_resolve.get("signed") or []):
        wire.append({
            "kind": "signing",
            "text": (
                f"Your club signs {s.get('name') or s.get('player_id')} · "
                f"{s.get('aav_m')}M × {s.get('years')}y"
            ),
        })
    for p in list(user_resolve.get("still_pending") or [])[:4]:
        wire.append({
            "kind": "pending",
            "text": (
                f"Your offer still on the table "
                f"({p.get('days_held')}/{p.get('resolve_days')} days) · {p.get('player_id')}"
            ),
        })
    lost = _user_targets_lost_to_cpu(session, tick)
    if lost:
        user_resolve["rejected"] = list(user_resolve.get("rejected") or []) + lost
        for row in lost:
            wire.append({"kind": "lost", "text": row["feedback"]})
    market["market_news"] = wire[-24:]
    market["day_events"] = {
        "cpu_signings": len(tick.get("signings") or []),
        "new_offers": len(tick.get("offers") or []),
        "recent_signings": list(tick.get("signings") or []),
        "user_signings": list(user_resolve.get("signed") or []),
        "user_lost": lost,
        "user_pending": list(user_resolve.get("still_pending") or []),
        "decision_snapshot": tick.get("decision_snapshot"),
        "days_advanced": days,
    }
    market["decision_snapshot"] = tick.get("decision_snapshot")
    session.free_agency_market_payload = market
    try:
        # Free-agency days are July days: the summer youth tournaments run on this clock.
        from services.international_tournaments import youth_tick

        youth_tick(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {
        "ok": True,
        "free_agency_market": market,
        "free_agents": refreshed.get("free_agents") or market.get("free_agents"),
        "cpu_signings": session.cpu_fa_signings,
        "day": market["fa_market_day"],
        "phase": market.get("market_phase"),
        "tick": tick,
        "user_resolve": user_resolve,
    }


def _position_code(player: Any) -> str:
    """Position code ("C"/"LW"/"RW"/"D"/"G") — delegates to shared roster_compliance."""
    from services.roster_compliance import position_code

    return position_code(player)


# Live-draft-only keys (full prospect pool, boards, duplicate pick lists). After the
# draft they made every state response ~40 MB and stalled the later offseason screens.
_DRAFT_LIVE_ONLY_KEYS = (
    "available_prospects",
    "draft_class_rankings",
    "public_draft_board",
    "team_board",
    "completed_picks",
    "draft_recap",
)


def _draft_payload_for_state(payload: Any, stage: Any) -> Any:
    if not isinstance(payload, dict) or str(stage or "") in ("", "draft", "draft_lottery", "draft_combine"):
        return payload
    if str(stage) not in OFFSEASON_STAGES:
        return payload
    slim = {k: v for k, v in payload.items() if k not in _DRAFT_LIVE_ONLY_KEYS}
    recap = slim.get("recap")
    if isinstance(recap, dict) and "all_picks" in recap:
        # Same list as draft_results; nothing on the client reads it.
        slim["recap"] = {k: v for k, v in recap.items() if k != "all_picks"}
    return slim


def _revalidate_roster_cleanup(session: FranchiseSession, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Refresh the Roster Check gate from live rosters without replaying any moves."""
    from services.contract_economy import get_team_cap_snapshot_full
    from services.roster_compliance import evaluate_roster_compliance

    user_team = session.team_by_id.get(session.user_team_id)
    league = getattr(session.sim, "league", None)
    season_year = int(session.season_calendar_year)

    cap_snap: Dict[str, Any] = {}
    cap_error: Optional[str] = None
    if user_team is not None:
        try:
            from services.contract_economy import cap_books_for_session as _cap_books

            _books = _cap_books(session)
            cap_snap = get_team_cap_snapshot_full(
                user_team,
                league,
                session.sim,
                season_year=_books["season_year"],
                calendar_cursor=_books["calendar_cursor"],
                regular_season_last_index=_books["regular_season_last_index"],
                count_expiring=_books["count_expiring"],
                opening_day=_books["opening_day"],
            ) or {}
        except Exception as exc:
            cap_error = str(exc) or "unknown error"

    if user_team is not None:
        try:
            from services.roster_compliance import fill_team_roster_minimum

            rng = getattr(session.sim, "rng", None)
            if rng is not None:
                fill_team_roster_minimum(user_team, rng, is_user=True)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    evaluation = evaluate_roster_compliance(
        user_team,
        league=league,
        sim=session.sim,
        season_year=season_year,
        cap_snap=cap_snap,
        cap_error=cap_error,
    )
    capacity = evaluation.get("capacity") or {}
    slots = evaluation.get("contract_slots") or {}
    valid = bool(evaluation.get("valid"))

    refreshed = dict(payload)
    refreshed.update({
        "nhl_roster_count": evaluation.get("nhl_roster_count"),
        "forward_count": evaluation.get("forward_count"),
        "defense_count": evaluation.get("defense_count"),
        "goalie_count": evaluation.get("goalie_count"),
        "composition": capacity.get("composition"),
        "ir_count": evaluation.get("ir_count"),
        "ltir_count": evaluation.get("ltir_count"),
        "buried_count": capacity.get("buried_count"),
        "payroll_m": evaluation.get("payroll_m"),
        "cap_space_m": evaluation.get("cap_space_m"),
        "contract_slots_used": evaluation.get("contract_slots_used"),
        "contract_slots_limit": evaluation.get("contract_slots_limit"),
        "contract_slots_available": slots.get("available"),
        "blocking": list(evaluation.get("blocking") or []),
        "warnings": list(evaluation.get("warnings") or []),
        "issues": list(evaluation.get("issues") or []),
        "warning_messages": list(evaluation.get("warning_messages") or []),
        "valid": valid,
        "status": "ready" if valid else "blocking",
        "can_continue": valid,
        "blocking_reasons": list(evaluation.get("blocking_reasons") or []),
        "warning_reasons": list(evaluation.get("warning_reasons") or []),
        "available_actions": (
            ["generate_next_season", "back_to_hub"] if valid else ["resolve_issues", "open_cap_ledger", "back_to_hub"]
        ),
    })
    session.roster_cleanup_payload = refreshed
    session.next_important_event = "generate_next_season"
    return refreshed


def _run_roster_cleanup(session: FranchiseSession, *, force: bool = False) -> Dict[str, Any]:
    from services.contract_economy import (
        resolve_offer_sheets,
        run_cap_compliance_pipeline,
        run_prospect_promotion_pass,
        run_roster_fill_pass,
        get_team_cap_snapshot_full,
    )
    from services.roster_compliance import (
        ACTIVE_ROSTER_MAX,
        ACTIVE_ROSTER_MIN,
        MIN_DEFENSE,
        MIN_FORWARDS,
        MIN_GOALIES,
        evaluate_roster_compliance,
    )

    existing = getattr(session, "roster_cleanup_payload", None)
    if (
        not force
        and isinstance(existing, dict)
        and existing.get("version") == 4
        and existing.get("valid") is not None
    ):
        # Re-validate against live rosters so Cap Ledger fixes unlock Generate, but
        # never replay the moves: promotions, waivers, buyouts and cap-casualty
        # trades all live below and must fire once per visit to this desk.
        return {"roster_cleanup": _revalidate_roster_cleanup(session, existing)}

    offer_sheets = resolve_offer_sheets(session)
    session.offer_sheet_resolutions = offer_sheets
    try:
        # Any RFA a CPU club still holds is settled before camp.
        from services.contract_economy import run_cpu_rfa_decisions

        run_cpu_rfa_decisions(session, final=True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    promo = run_prospect_promotion_pass(session)
    compliance = run_cap_compliance_pipeline(session, include_buyouts=True)
    # Trim first, then fill: relief can free the spots the floor pass needs.
    roster_fill = run_roster_fill_pass(session)
    user_team = session.team_by_id.get(session.user_team_id)
    league = getattr(session.sim, "league", None)
    sim = session.sim
    season_year = int(session.season_calendar_year)

    cap_snap: Dict[str, Any] = {}
    cap_error: Optional[str] = None
    if user_team is not None:
        try:
            from services.contract_economy import cap_books_for_session as _cap_books

            _books = _cap_books(session)
            cap_snap = get_team_cap_snapshot_full(
                user_team,
                league,
                sim,
                season_year=_books["season_year"],
                calendar_cursor=_books["calendar_cursor"],
                regular_season_last_index=_books["regular_season_last_index"],
                count_expiring=_books["count_expiring"],
                opening_day=_books["opening_day"],
            ) or {}
        except Exception as exc:
            cap_error = str(exc) or "unknown error"

    evaluation = evaluate_roster_compliance(
        user_team,
        league=league,
        sim=sim,
        season_year=season_year,
        cap_snap=cap_snap,
        cap_error=cap_error,
    )
    capacity = evaluation.get("capacity") or {}
    slots = evaluation.get("contract_slots") or {}
    valid = bool(evaluation.get("valid"))

    payload = {
        "version": 4,
        "nhl_roster_count": evaluation.get("nhl_roster_count"),
        "nhl_roster_max": ACTIVE_ROSTER_MAX,
        "nhl_roster_min": ACTIVE_ROSTER_MIN,
        "forward_count": evaluation.get("forward_count"),
        "defense_count": evaluation.get("defense_count"),
        "goalie_count": evaluation.get("goalie_count"),
        "min_forwards": MIN_FORWARDS,
        "min_defense": MIN_DEFENSE,
        "min_goalies": MIN_GOALIES,
        "composition": capacity.get("composition"),
        "ir_count": evaluation.get("ir_count"),
        "ltir_count": evaluation.get("ltir_count"),
        "buried_count": capacity.get("buried_count"),
        "payroll_m": evaluation.get("payroll_m"),
        "cap_space_m": evaluation.get("cap_space_m"),
        "contract_slots_used": evaluation.get("contract_slots_used"),
        "contract_slots_limit": evaluation.get("contract_slots_limit"),
        "contract_slots_available": slots.get("available"),
        "prospect_promotions": promo,
        "cap_compliance": {
            "buried": len(compliance.get("buried") or []),
            "waived": len(compliance.get("waived") or []),
            "claims": len(compliance.get("claims") or []),
            "cleared": len(compliance.get("cleared") or []),
            "buyouts": len(compliance.get("buyouts") or []),
        },
        "roster_fill": {
            "recalls": int(roster_fill.get("recall_count") or 0),
            "teams_filled": int(roster_fill.get("teams_filled") or 0),
            "unresolved": len(roster_fill.get("unresolved") or []),
        },
        "offer_sheets_resolved": offer_sheets.get("count", 0),
        "blocking": list(evaluation.get("blocking") or []),
        "warnings": list(evaluation.get("warnings") or []),
        "issues": list(evaluation.get("issues") or []),
        "warning_messages": list(evaluation.get("warning_messages") or []),
        "valid": valid,
        "status": "ready" if valid else "blocking",
        "can_continue": valid,
        "blocking_reasons": list(evaluation.get("blocking_reasons") or []),
        "warning_reasons": list(evaluation.get("warning_reasons") or []),
        "available_actions": (
            ["generate_next_season", "back_to_hub"] if valid else ["resolve_issues", "open_cap_ledger", "back_to_hub"]
        ),
    }
    session.roster_cleanup_payload = payload
    session.next_important_event = "generate_next_season"
    return {"roster_cleanup": payload}


def _roll_development_league_draft_class(session: FranchiseSession, season_year: int) -> Dict[str, Any]:
    """Age junior clubs one year, inject fresh draft-age talent, reset prospect season lines.

    Drafted players stay on their clubs for rights/development but are filtered out of
    the upcoming Prospect Board. Undrafted players age; new 16–17 year olds refill depth.
    """
    import random as _random

    from app.sim_engine.entities.player import Position
    from app.sim_engine.generation.prospect_league_scoring import (
        development_league_stat_max_age,
        initialize_prospect_season,
    )
    from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _spawn_player
    from services.franchise_sim import (
        _bump_prospect_revision,
        invalidate_session_payload_caches,
    )

    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None) if sim else None
    if league is None or sim is None:
        return {"ok": False, "error": "no league"}

    rng = getattr(sim, "rng", None) or _random.Random(int(season_year) * 9973)
    try:
        from app.sim_engine.league_hierarchy_bootstrap import set_spawn_as_of_year

        set_spawn_as_of_year(int(season_year))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        # Before last season's lines are wiped: future-class prospects climb or fall a
        # tier on their year (production, summer tournaments, growth).
        from app.sim_engine.generation.youth_pipeline import reevaluate_future_tiers

        reevaluate_future_tiers(league, int(season_year))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    aged = 0
    reset_stats = 0
    injected = 0
    culled = 0
    used_names: set = set()
    league_players = list(getattr(league, "players", None) or [])
    for p in league_players:
        ident = getattr(p, "identity", None)
        nm = str(getattr(ident, "name", "") or "")
        if nm:
            used_names.add(nm)

    for block in getattr(league, "development_leagues", None) or []:
        code = str(block.get("league_code") or "")
        for tm in block.get("teams") or []:
            players = list(tm.get("players") or [])
            kept: List[Any] = []
            for p in players:
                if getattr(p, "retired", False):
                    culled += 1
                    continue
                ident = getattr(p, "identity", None)
                try:
                    from services.franchise_sim import sync_player_age_to_session

                    sync_player_age_to_session(p, session)
                    aged += 1
                except Exception:
                    # The league was already aged to this season. Adding one here
                    # aged that player twice whenever the birth-date sync threw.
                    try:
                        by = int(getattr(ident, "birth_year", 0) or 0) if ident is not None else 0
                        sy = int(season_year or 0)
                        if by > 1900 and sy > 1900:
                            age_now_fb = sy - by
                            if ident is not None and hasattr(ident, "age"):
                                ident.age = age_now_fb
                            p.age = age_now_fb
                            aged += 1
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
                age_now = 99
                try:
                    age_now = int(getattr(ident, "age", 99) or 99) if ident else int(getattr(p, "age", 99) or 99)
                except Exception:
                    age_now = 99
                try:
                    from app.sim_engine.generation.prospect_identity import progress_season_body_and_identity

                    progress_season_body_and_identity(p, rng, min_gp=6)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                # Age out undrafted overagers from junior clubs. NCAA players stay draft-eligible
                # to 24 (the draft board's own cut-off) — culling them at 21 deleted eligible players.
                drafted = bool(getattr(p, "drafted", False)) or bool(
                    getattr(p, "nhl_rights_team_id", None) or getattr(p, "rights_team_id", None)
                )
                if (not drafted) and age_now > development_league_stat_max_age(code):
                    culled += 1
                    continue
                try:
                    initialize_prospect_season(
                        p,
                        code,
                        rng=rng,
                        season_year=int(season_year),
                        calendar_iso=None,
                        force=True,
                    )
                    reset_stats += 1
                except Exception:
                    try:
                        setattr(p, "_prospect_season_stats", None)
                        setattr(p, "_prospect_season_year", int(season_year))
                        setattr(p, "_prospect_last_stat_update_iso", "")
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
                kept.append(p)

            # CHL overage rule: at most three 20-year-olds per club. Undrafted, lowest-rated
            # overagers beyond the limit are released (drafted ones belong to their NHL org).
            if code.upper().startswith("CHL_"):
                def _jr_age(pl: Any) -> int:
                    # Same Dec 31 age the daily CHL rule uses. Sept 15 age left
                    # players who turn 20 in the fall under the overager cap.
                    try:
                        from services.junior_age_rule import _age_dec31

                        return int(_age_dec31(pl, int(season_year)))
                    except Exception:
                        try:
                            idn = getattr(pl, "identity", None)
                            return int(getattr(idn, "age", None) or getattr(pl, "age", 0) or 0)
                        except (TypeError, ValueError):
                            return 0

                def _jr_ovr(pl: Any) -> float:
                    f = getattr(pl, "ovr", None)
                    try:
                        return float(f() if callable(f) else f or 0.0)
                    except Exception:
                        return 0.0

                def _jr_drafted(pl: Any) -> bool:
                    return bool(getattr(pl, "drafted", False)) or bool(
                        getattr(pl, "nhl_rights_team_id", None) or getattr(pl, "rights_team_id", None)
                    )

                twenties = [pl for pl in kept if _jr_age(pl) >= 20]
                excess = len(twenties) - 3
                if excess > 0:
                    cut = sorted((pl for pl in twenties if not _jr_drafted(pl)), key=_jr_ovr)[:excess]
                    cut_ids = {id(pl) for pl in cut}
                    kept = [pl for pl in kept if id(pl) not in cut_ids]
                    culled += len(cut)

            # Target ~18 skaters + 2 goalies per junior club; refill with new draft-age kids.
            goalies = sum(
                1
                for p in kept
                if str(getattr(getattr(p, "identity", None), "position", "") or "").upper().endswith("G")
            )
            need_g = max(0, 2 - goalies)
            need_sk = max(0, 18 - (len(kept) - goalies))
            for _ in range(need_g + need_sk):
                is_g = need_g > 0
                if is_g:
                    need_g -= 1
                    pos = Position.G
                    # Match bootstrap junior bands; pipeline shaping adds star power.
                    ovr_lo, ovr_hi = 0.30, 0.48
                else:
                    need_sk -= 1
                    pos = rng.choice([Position.C, Position.LW, Position.RW, Position.D])
                    roll = int(rng.randint(1, 100))
                    if roll <= 6:
                        ovr_lo, ovr_hi = 0.44, 0.54
                    elif roll <= 22:
                        ovr_lo, ovr_hi = 0.38, 0.50
                    elif roll <= 55:
                        ovr_lo, ovr_hi = 0.34, 0.46
                    else:
                        ovr_lo, ovr_hi = 0.30, 0.42
                try:
                    newbie = _spawn_player(
                        rng,
                        pos=pos,
                        ovr_lo=ovr_lo,
                        ovr_hi=ovr_hi,
                        # Next-year CHL intake: 17–18 first-year kids, not overagers.
                        age_lo=17,
                        age_hi=18,
                        used_names=used_names,
                        league_players=league_players,
                        pool_context="junior",
                        league_code=code,
                    )
                    _set_assignment(
                        newbie,
                        level="junior",
                        league_code=code,
                        club=str(tm.get("name") or ""),
                    )
                    try:
                        newbie.context.current_team_id = str(tm.get("team_id") or "")
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
                    try:
                        initialize_prospect_season(
                            newbie,
                            code,
                            rng=rng,
                            season_year=int(season_year),
                            calendar_iso=None,
                            force=True,
                        )
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
                    kept.append(newbie)
                    league_players.append(newbie)
                    injected += 1
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            tm["players"] = kept

    try:
        league.players = list({id(p): p for p in league_players}.values())      # the spawner files him too: once is enough
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        _spawn_exceptional_status_juniors(session, league, rng, used_names, league_players, int(season_year))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        from app.sim_engine.league_hierarchy_bootstrap import prepare_draft_class_for_season

        prepare_draft_class_for_season(league, rng, season_year=int(season_year))
        from services.franchise_sim import _bump_draft_board_revision

        _bump_draft_board_revision(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # Keep the unsigned global pool aging so future drafts aren't a stale cohort.
    try:
        if hasattr(sim, "_advance_global_prospect_season"):
            sim._advance_global_prospect_season(int(season_year), rng)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    session._prospect_stats_synced_iso = ""
    session._prospect_sync_rows = None
    session._prospect_sync_cache_key = None
    session._prospect_retune_v4_applied = False
    session.draft_rank_prev = {}
    session.draft_preseason_rank = {}
    session.draft_midseason_rank = {}
    try:
        _bump_prospect_revision(session)
        invalidate_session_payload_caches(session, reason="season_reset")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    return {
        "ok": True,
        "aged": aged,
        "stats_reset": reset_stats,
        "injected": injected,
        "culled": culled,
        "season_year": int(season_year),
    }


def _ensure_undrafted_draft_depth(session: FranchiseSession, season_year: int) -> Dict[str, Any]:
    """Inject draft-age kids when the undrafted board is thin (no re-aging)."""
    import random as _random

    from app.sim_engine.entities.player import Position
    from app.sim_engine.generation.prospect_league_scoring import initialize_prospect_season
    from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _spawn_player

    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None) if sim else None
    if league is None or sim is None:
        return {"ok": False}

    undrafted = 0
    for block in getattr(league, "development_leagues", None) or []:
        for tm in block.get("teams") or []:
            for p in tm.get("players") or []:
                if getattr(p, "retired", False):
                    continue
                if bool(getattr(p, "drafted", False)):
                    continue
                if str(
                    getattr(p, "nhl_rights_team_id", None)
                    or getattr(p, "rights_team_id", None)
                    or getattr(p, "drafted_by", None)
                    or ""
                ).strip():
                    continue
                ident = getattr(p, "identity", None)
                age = int(getattr(ident, "age", 99) or 99) if ident else 99
                if age <= 20:
                    undrafted += 1
    if undrafted >= 180:
        return {"ok": True, "undrafted": undrafted, "injected": 0}

    rng = getattr(sim, "rng", None) or _random.Random(int(season_year) * 4243)
    try:
        from app.sim_engine.league_hierarchy_bootstrap import set_spawn_as_of_year

        set_spawn_as_of_year(int(season_year))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    used_names: set = set()
    league_players = list(getattr(league, "players", None) or [])
    for p in league_players:
        ident = getattr(p, "identity", None)
        nm = str(getattr(ident, "name", "") or "")
        if nm:
            used_names.add(nm)

    injected = 0
    need = max(0, 220 - undrafted)
    targets: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for block in getattr(league, "development_leagues", None) or []:
        for tm in block.get("teams") or []:
            if isinstance(tm, dict):
                targets.append((block, tm))
    if not targets:
        return {"ok": True, "undrafted": undrafted, "injected": 0}

    for i in range(need):
        block, tm = targets[i % len(targets)]
        code = str(block.get("league_code") or "CHL_OHL")
        is_g = (i % 12) == 0
        pos = Position.G if is_g else rng.choice([Position.C, Position.LW, Position.RW, Position.D])
        try:
            newbie = _spawn_player(
                rng,
                pos=pos,
                # Junior-raw bands only — never NHL-starter OVRs on inject.
                ovr_lo=0.30 if is_g else 0.32,
                ovr_hi=0.48 if is_g else 0.52,
                age_lo=17,
                age_hi=19,
                used_names=used_names,
                league_players=league_players,
                pool_context="junior",
                league_code=code,
            )
            _set_assignment(newbie, level="junior", league_code=code, club=str(tm.get("name") or ""))
            try:
                newbie.context.current_team_id = str(tm.get("team_id") or "")
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            try:
                initialize_prospect_season(
                    newbie, code, rng=rng, season_year=int(season_year), force=True
                )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            roster = list(tm.get("players") or [])
            roster.append(newbie)
            tm["players"] = roster
            league_players.append(newbie)
            injected += 1
        except Exception:
            continue
    try:
        league.players = list({id(p): p for p in league_players}.values())      # the spawner files him too: once is enough
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from app.sim_engine.league_hierarchy_bootstrap import prepare_draft_class_for_season

        prepare_draft_class_for_season(league, rng, season_year=int(season_year))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.franchise_sim import _bump_draft_board_revision, _bump_prospect_revision, invalidate_session_payload_caches

        _bump_draft_board_revision(session)
        _bump_prospect_revision(session)
        invalidate_session_payload_caches(session, reason="season_reset")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {"ok": True, "undrafted": undrafted, "injected": injected}


def _retune_inflated_underage_prospects(session: FranchiseSession) -> Dict[str, Any]:
    """One-shot: crush NHL-starter OVRs on pre-draft-age kids left by bad year-roll injects."""
    if bool(getattr(session, "_underage_ovr_retune_v1", False)):
        return {"ok": True, "skipped": True}

    import random as _random

    from app.sim_engine.league_hierarchy_bootstrap import (
        _apply_shaped_player,
        _player_ovr_frac,
        _shape_draft_class_pipeline,
    )

    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None) if sim else None
    if league is None:
        setattr(session, "_underage_ovr_retune_v1", True)
        return {"ok": False, "error": "no league"}

    rng = getattr(sim, "rng", None) or _random.Random(7711)
    fixed = 0
    code_by_id: Dict[int, str] = {}
    for block in getattr(league, "development_leagues", None) or []:
        code = str(block.get("league_code") or "JUNIOR")
        for tm in block.get("teams") or []:
            for p in tm.get("players") or []:
                if getattr(p, "retired", False):
                    continue
                if bool(getattr(p, "drafted", False)):
                    continue
                if str(
                    getattr(p, "nhl_rights_team_id", None)
                    or getattr(p, "rights_team_id", None)
                    or getattr(p, "drafted_by", None)
                    or ""
                ).strip():
                    continue
                ident = getattr(p, "identity", None)
                try:
                    age = int(getattr(ident, "age", 99) or 99) if ident else 99
                except Exception:
                    age = 99
                if age > 16:
                    continue
                try:
                    ovr = float(_player_ovr_frac(p))
                except Exception:
                    continue
                # Age 16 should never sit near NHL starter ability.
                if ovr <= 0.50 + 1e-6:
                    continue
                code_by_id[id(p)] = code
                try:
                    _apply_shaped_player(
                        p,
                        tier="pool",
                        lo=0.34,
                        hi=0.48,
                        pot_lo=78,
                        pot_hi=92,
                        rng=rng,
                        code_by_id=code_by_id,
                        rng_inst=rng,
                    )
                    fixed += 1
                except Exception:
                    continue

    if fixed:
        try:
            from app.sim_engine.league_hierarchy_bootstrap import prepare_draft_class_for_season

            anchor = int(getattr(session, "season_calendar_year", 0) or 0)
            prepare_draft_class_for_season(league, rng, season_year=anchor)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            from services.franchise_sim import _bump_prospect_revision, invalidate_session_payload_caches

            _bump_prospect_revision(session)
            invalidate_session_payload_caches(session, reason="underage_ovr_retune")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    setattr(session, "_underage_ovr_retune_v1", True)
    return {"ok": True, "fixed": fixed}


def _clear_prior_season_stories(session: FranchiseSession, ended_season: Optional[int] = None) -> None:
    """Last year's wire, arcs, and social posts do not carry into the new season."""
    ended = int(
        ended_season
        if ended_season is not None
        else (getattr(session, "season_calendar_year", 0) or 0)
    )
    try:
        from app.sim_engine.franchise.storyline_engine import (
            _archive_storyline_beat,
            seal_narrative_season,
        )

        for ev in list(getattr(session, "storyline_events", None) or [])[-80:]:
            if isinstance(ev, dict):
                _archive_storyline_beat(session, ev)
        if ended:
            seal_narrative_season(session, ended)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    session.storyline_events = []
    session.active_cause_storylines = []
    session.story_arcs = []
    session.social_posts = []
    session.reddit_threads = []
    session.press_conference_queue = []
    session.reddit_engagement_pulse = []
    sim = getattr(session, "sim", None)
    hist = list(getattr(sim, "league_history", None) or [])
    if hist:
        last = hist[-1]
        session._merged_engine_news_sig = (int(getattr(last, "year", 0) or 0), id(last))
    try:
        session.social_feed_state = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session._storyline_dedupe = []
    session._storyline_dedupe_set = set()
    session._cached_narrative_universe_payload = None
    # Open decisions from last year's stories would reappear on day one.
    pending = [
        d
        for d in list(getattr(session, "pending_decisions", None) or [])
        if isinstance(d, dict) and str(d.get("kind") or d.get("type") or "").lower() not in (
            "storyline",
            "data_storyline_decision",
            "story",
            "press",
            "press_conference",
            "social",
        )
    ]
    session.pending_decisions = pending


def _drop_stories_before_season(session: FranchiseSession, season_year: int) -> None:
    """Remove wire items dated before this season when the new year is already underway."""
    cutoff = f"{int(season_year)}-09-01"

    def _from_last_year(row: Any) -> bool:
        if not isinstance(row, dict):
            return False
        raw_sy = row.get("season_year", row.get("season"))
        try:
            if raw_sy is not None and int(raw_sy) < int(season_year):
                return True
        except (TypeError, ValueError):
            pass
        iso = str(row.get("calendar_iso") or row.get("date") or row.get("ts") or "")[:10]
        return bool(iso) and iso < cutoff

    session.storyline_events = [
        ev for ev in list(getattr(session, "storyline_events", None) or []) if not _from_last_year(ev)
    ]
    session.social_posts = [
        ev for ev in list(getattr(session, "social_posts", None) or []) if not _from_last_year(ev)
    ]
    session.story_arcs = [
        ev for ev in list(getattr(session, "story_arcs", None) or []) if not _from_last_year(ev)
    ]
    session.active_cause_storylines = [
        ev for ev in list(getattr(session, "active_cause_storylines", None) or []) if not _from_last_year(ev)
    ]
    session.reddit_threads = [
        ev for ev in list(getattr(session, "reddit_threads", None) or []) if not _from_last_year(ev)
    ]


FA_MARKET_FULL_DAYS = 21


def _finish_free_agency_market(session: FranchiseSession) -> None:
    """Play out whatever is left of the signing window, whichever button ends the summer.

    "Generate next season" went straight to camp: an 89 and a dozen other 85+ players had
    no club on opening night, there for the user to sign once every rival was done.
    """
    if str(getattr(session, "offseason_stage", "") or "") != "free_agency":
        return
    day = int(getattr(session, "fa_market_day", 0) or 0)
    if getattr(session, "_fa_book_summer", None) != int(getattr(session, "season_calendar_year", 2025) or 2025):
        day = 0  # the counter is last summer's
    if day < FA_MARKET_FULL_DAYS:
        advance_free_agency_day(session, days=max(1, FA_MARKET_FULL_DAYS - day))
    try:
        from services.arbitration_room import close_open_cases

        close_open_cases(session)
    except Exception:
        _swallowed_log.exception("open arbitration cases failed")


def sim_free_agency_to_season_start(session: FranchiseSession, *, stop_at_camp: bool = True) -> Dict[str, Any]:
    """Finish the free-agency market and open the next regular season.

    CPU clubs get the rest of the signing window, short rosters are filled,
    the next schedule is built, and the calendar lands on opening day.
    """
    from services.franchise_sim import invalidate_session_payload_caches

    phase = str(getattr(session, "phase", "") or "")
    stage = str(getattr(session, "offseason_stage", "") or "")
    if phase != "offseason" or stage not in ("free_agency", "next_season_reveal"):
        raise ValueError("Sim to season start is available from free agency.")

    if stage == "free_agency":
        from services.fa_live_event import finish_if_running

        finish_if_running(session)
        _finish_free_agency_market(session)
        try:
            from services.roster_compliance import fill_league_roster_minimums

            sim = getattr(session, "sim", None)
            league = getattr(sim, "league", None)
            rng = getattr(sim, "rng", None)
            if league is not None and rng is not None:
                fill_league_roster_minimums(league, rng)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if not bool(getattr(session, "next_season_generated", False)):
            generate_next_season(session)
        if stop_at_camp and str(getattr(session, "offseason_stage", "") or "") == "next_season_reveal":
            # Training camp is a stop of its own: the camp report and league outlook show
            # before preseason. Blowing the whistle there opens the season.
            invalidate_session_payload_caches(session, "next_season")
            return {"ok": True, "stopped_at": "training_camp", "offseason_stage": "next_season_reveal"}

    if str(getattr(session, "offseason_stage", "") or "") == "next_season_reveal":
        continue_offseason(session, from_stage="next_season_reveal")

    if str(getattr(session, "phase", "") or "") == "preseason":
        advance_season_phase(session, "regular")

    first = 0
    for day_row in list(getattr(session, "nhl_calendar", None) or []):
        if isinstance(day_row, dict) and str(day_row.get("segment") or "") == "regular":
            first = int(day_row.get("index") or 0)
            break
    session.calendar_cursor = int(first)
    session.phase = "regular"
    session.season_phase = "regular"
    session.offseason_stage = None
    session.next_important_event = ""
    try:
        session.free_agency_open = False
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    invalidate_session_payload_caches(session, "season_start")
    return {
        "ok": True,
        "status": "regular",
        "season_phase": "regular",
        "calendar_cursor": int(first),
    }


#: April to October is most of a season's worth of recovery.
SUMMER_HEALING_GAMES = 65


def heal_over_summer(session: FranchiseSession) -> int:
    """Injuries only count down when a club plays, so nobody healed between seasons: a man two
    games from returning in April was still on injured reserve on opening night."""
    from app.sim_engine.world import injuries as world_injuries
    from services.roster_transactions import activate_healthy_from_ir

    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None:
        return 0
    teams = list(getattr(league, "teams", None) or [])
    seen: Dict[int, Any] = {id(p): p for p in list(getattr(league, "free_agents", None) or [])}
    for t in teams:
        for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool", "injured_reserve"):
            seen.update({id(p): p for p in list(getattr(t, attr, None) or [])})
    healed = 0
    for p in seen.values():
        left = int(getattr(p, world_injuries.GAMES_KEY, 0) or 0)
        if left <= 0:
            continue
        if left > SUMMER_HEALING_GAMES:
            setattr(p, world_injuries.GAMES_KEY, left - SUMMER_HEALING_GAMES)
        else:
            world_injuries.clear_injury(p)
            healed += 1
    for t in teams:
        activate_healthy_from_ir(t, league)
    return healed


def generate_next_season(session: FranchiseSession) -> Dict[str, Any]:
    """Build new schedule/calendar — only increments year when data exists."""
    from services.contract_economy import release_unresigned_free_agents, run_cap_compliance_before_season

    from app.sim_engine.league import generate_regular_season_schedule
    from app.sim_engine.league.standings import StandingsTable
    from services.franchise_sim import (
        _finalize_schedule_after_generation,
        _merge_abstract_schedule_to_by_day,
        invalidate_session_payload_caches,
    )

    if session.next_season_generated and session.next_season_payload:
        return {"next_season": session.next_season_payload, "already_generated": True}

    from services.fa_live_event import finish_if_running

    finish_if_running(session)  # a Frenzy left on pause is played out, never dropped
    try:
        _finish_free_agency_market(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.summer_kids import close_market

        close_market(session)
    except Exception:
        _swallowed_log.exception("college and undrafted players were not placed")

    try:
        # A new season behind every bench; then CPU coaches re-pick their systems.
        from services.coaching_staff import new_season as _new_bench_season

        _new_bench_season(session)
    except Exception:
        _swallowed_log.exception("coaching new season failed")

    try:
        from app.sim_engine.systems.tactics import refresh_cpu_systems

        for _tm in list((getattr(session, "team_by_id", None) or {}).values()):
            refresh_cpu_systems(_tm)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        # Everything international from the season ending (Worlds included, which used
        # to depend on the live bracket / opening the hub) is played before the year turns.
        from services.international_tournaments import finish_season_events, youth_tick

        try:
            # Qualified-but-unsigned RFAs settle at their ask before the year turns.
            from services.contract_economy import settle_tendered_rfas

            settle_tendered_rfas(session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        finish_season_events(session)
        youth_tick(session, finish_all=True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        heal_over_summer(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        release_unresigned_free_agents(session)
        _scrub_lines_of_departed_players(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        # Pending offer sheets and RFAs CPU clubs still hold are settled before
        # camp (this used to live only in the unused roster-cleanup stage, so
        # leftover sheets and rights never resolved).
        from services.contract_economy import resolve_offer_sheets, run_cpu_rfa_decisions

        session.offer_sheet_resolutions = resolve_offer_sheets(session)
        run_cpu_rfa_decisions(session, final=True)
        from services.contract_economy import clear_stale_rfa_rows

        clear_stale_rfa_rows(getattr(session.sim, "league", None))
        from services.contract_economy import run_prospect_promotion_pass

        run_prospect_promotion_pass(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    _refresh_cap_books(session)
    sync_hub_compliance_warnings(session)
    run_cap_compliance_before_season(session)

    sim = session.sim
    try:
        from services.league_governance import run_pending_expansion

        _joined = run_pending_expansion(session, int(session.season_calendar_year) + 1)
        if _joined:
            # Normally already run at the Board of Governors meeting; this is the
            # fallback for saves that passed that stage before the fix.
            from services.league_governance import announce_expansion

            announce_expansion(session, _joined, int(session.season_calendar_year) + 1)
    except Exception as _exp_err:  # expansion must never block the season
        import logging

        logging.getLogger(__name__).warning("expansion failed: %s", _exp_err)
    teams = list(getattr(sim, "league", None).teams or [])
    from services.nhl_season_calendar import NHL_SEASON_GAMES

    gp = int(getattr(session, "games_per_team_schedule", NHL_SEASON_GAMES) or NHL_SEASON_GAMES)
    if gp == 82:  # franchises started before the 84-game schedule move over at the next season
        gp = NHL_SEASON_GAMES
        session.games_per_team_schedule = gp
    next_sy = int(session.season_calendar_year) + 1
    source_sy = int(session.season_calendar_year)
    source_phase = str(getattr(session, "phase", "") or "")
    if getattr(session, "_audit_lifecycle_trace", None) is not None or getattr(session, "_audit_schedule_invariants", False):
        trace_row = {
            "transition": "generate_next_season",
            "source_phase": source_phase,
            "source_season_year": source_sy,
            "source_calendar_year": source_sy,
            "event": "season_year_increment",
            "destination_phase": "offseason_generate_next_season",
            "destination_season_year": next_sy,
            "destination_calendar_year": next_sy,
        }
        buf = list(getattr(session, "_audit_lifecycle_trace", None) or [])
        buf.append(trace_row)
        session._audit_lifecycle_trace = buf

    history_entry = {
        "season_year": int(session.season_calendar_year),
        "champion_id": session.champion_id,
        "game_results_count": len(getattr(session, "game_results", None) or []),
        "draft_results": list((getattr(session, "draft_state", None) or {}).get("draft_results") or []),
    }
    try:
        from services.season_carryover import archive_completed_season

        history_entry = archive_completed_season(session, history_entry)
    except Exception as _arch_err:
        import logging

        logging.getLogger(__name__).warning("season archive failed: %s", _arch_err)
    session.season_history.append(history_entry)
    try:
        from services.housekeeping import clean_after_season

        clean_after_season(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    schedule_raw = generate_regular_season_schedule(sim.rng, teams, gp)
    by_abs: Dict[int, List[Any]] = defaultdict(list)
    for slot in schedule_raw:
        by_abs[int(slot.day)].append(slot)
    abstract_keys = sorted(by_abs.keys())

    cal_objs = build_season_calendar(next_sy)
    nhl_cal = [calendar_day_to_dict(c) for c in cal_objs]
    last_reg_idx = last_regular_season_index(cal_objs)
    day_map = map_abstract_schedule_to_calendar(cal_objs, abstract_keys)
    by_day, schedule = _merge_abstract_schedule_to_by_day(by_abs, abstract_keys, day_map, nhl_cal)
    by_day, schedule, _ = _finalize_schedule_after_generation(by_day, nhl_cal, user_id=str(session.user_team_id))

    session.schedule = schedule
    session.by_day = dict(by_day)
    session.days_sorted = sorted(by_day.keys())
    session.nhl_calendar = nhl_cal
    session.calendar_cursor = 0
    # Per-season day trackers. Calendar indices restart at 0 every season, so last
    # year's values broke year 2+: play_days (B2B flags came from LAST season's
    # schedule, ~26 of 82 days matching), prev_calendar_day stuck at ~215 (momentum
    # never decayed until mid-March), last_game_day (no rest credit for game 1).
    try:
        from app.sim_engine.world import calendar as _world_cal

        session.play_days = _world_cal.build_team_play_days(schedule)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session.prev_calendar_day = None
    session.last_game_day = {str(getattr(t, "team_id", "")): None for t in teams}
    # Playoff eligibility is per season: last spring's post-deadline signings play again.
    for _t in teams:
        for _attr in ("roster", "ahl_roster", "echl_roster"):
            for _p in list(getattr(_t, _attr, None) or []):
                if getattr(_p, "playoff_eligible", True) is False:
                    try:
                        _p.playoff_eligible = True
                        if isinstance(getattr(_p, "contract", None), dict):
                            _p.contract["playoff_eligible"] = True
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
    if hasattr(session, "_players_gp_by_calendar_day"):
        try:
            delattr(session, "_players_gp_by_calendar_day")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        session._gp_day_guard = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        session.playoff_game_entries_by_gid = {}
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session.nhl_regular_season_last_index = last_reg_idx
    session.standings = StandingsTable(teams, season_games=gp)
    try:
        from services.franchise_sim import _franchise_refresh_strength_map
        from app.sim_engine.league.awards import assign_team_season_expectations

        _franchise_refresh_strength_map(session)
        for club in teams:
            club.expected_wins = None
            club.expected_points = None
        assign_team_season_expectations(
            teams,
            getattr(session, "strength_map", None) or {},
            games=int(getattr(session, "games_per_team_schedule", 84) or 84),
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        _bank_nhl_career_games(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        _release_expired_prospect_rights(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session.player_season_stats = {}
    # Last year's playoff ledger must not become this year's Conn Smythe input
    # when the new postseason is instant-simmed without rewriting the dict.
    session.playoff_player_stats = {}
    session._playoff_stats_season = next_sy
    session.game_results = []
    session.processed_game_ids = set()
    session.own_fa_window_active = False
    session.own_fa_window_day = 0
    session.own_fa_window_signings = []
    try:
        # Stats Central caches (server and client) key on this; without a bump the
        # year-2 ledger kept serving last season's payload until the first game.
        from services.franchise_sim import _bump_stats_revision

        _bump_stats_revision(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session._regular_stats_split_done = False
    session.regular_season_complete = False
    session.playoffs_generated = False
    session.playoffs_simulated = False
    session.playoffs_done = False
    session.playoff_payload = {}
    session.champion_id = None
    session.stanley_cup_winner = None
    session.preseason_applied = False
    # Season-scoped lifecycle flags that previously leaked across years.
    session._year_end_progression_done = False
    session.contracts_ticked = False
    for _team in list(getattr(getattr(session.sim, "league", None), "teams", None) or []):
        try:
            _team._contract_year_burned = False
            _team._tank_scratched_ids = set()
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        # New season: drop the offseason books so cap reads go back to this year.
        session.sim.league._session_cap_books = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session.july1_contracts_expired = False
    session.development_report_done = False
    session.development_report_completed_season = 0
    session.development_report_generated_at = ""
    # Final Skate is latched by retirements_processed; leaving it set meant no
    # club retired anyone from year two onward.
    session.retirements_processed = False
    session.retirements_payload = {}
    session.awards_generated = False
    session.awards_payload = {}
    session.offer_sheet_resolutions = {}
    # Reset per-team goalie workload state so Year 2+ does not inherit fatigue.
    try:
        for team in teams:
            if hasattr(team, "_gm_goalie_start_state"):
                setattr(team, "_gm_goalie_start_state", {})
            if hasattr(team, "_gm_goalie_usage_strategy"):
                try:
                    delattr(team, "_gm_goalie_usage_strategy")
                except Exception:
                    setattr(team, "_gm_goalie_usage_strategy", None)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # Clear stamped season production so year-2 GP cannot inherit year-1 totals.
    try:
        from services.franchise_sim import _iter_league_players_for_aging

        league_clear = getattr(sim, "league", None)
        for pl in _iter_league_players_for_aging(league_clear) if league_clear is not None else []:
            for attr in (
                "games_played",
                "gp",
                "nhl_games_played_this_season",
                "goals",
                "assists",
                "points",
                "healthy_scratches",
            ):
                try:
                    if hasattr(pl, attr):
                        setattr(pl, attr, 0)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # Keep next_season_generated False until payload is ready below; cleared again
    # when the new season actually starts (_finalize_next_season_reveal).
    _clear_prior_season_stories(session)
    session._stories_cleared_for = next_sy
    session.season_calendar_year = next_sy
    # League eras drift each season; an expired CBA with no deal becomes a lockout.
    try:
        from services.league_governance import advance_scoring_era, cba_at_rollover

        advance_scoring_era(session, next_sy)
        cba_at_rollover(session, next_sy)
    except Exception:
        _swallowed_log.debug("era/cba rollover failed", exc_info=True)
    # Re-sync ages to Sept 15 of the new season year (birth-date accurate).
    try:
        from services.franchise_sim import _iter_league_players_for_aging, sync_player_age_to_season

        league_obj = getattr(sim, "league", None)
        body_rng = getattr(sim, "rng", None)
        for pl in _iter_league_players_for_aging(league_obj) if league_obj is not None else []:
            sync_player_age_to_season(pl, next_sy)
            try:
                from app.sim_engine.generation.prospect_identity import progress_season_body_and_identity

                progress_season_body_and_identity(pl, body_rng, min_gp=6)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session.draft_completed = False
    session.draft_lottery_done = False
    session.draft_lottery_payload = {}
    session.draft_combine_done = False
    session.draft_combine_payload = {}
    session.draft_payload = {}
    session.draft_state = {}
    session.draft_review_payload = {}
    session.prospect_rights_payload = {}
    session.draft_rights_review_payload = {}
    session.resign_payload = {}
    session.free_agency_open = False
    session.free_agents_payload = []
    session.free_agency_market_payload = {}
    session.fa_market_book = {}
    session.fa_market_day = 0
    try:
        from app.sim_engine.trades.trade_pick_registry import ensure_franchise_pick_registry, upcoming_draft_year

        league = getattr(sim, "league", None)
        if league is not None:
            setattr(league, "season_year", next_sy)
            setattr(league, "current_season", next_sy)
            setattr(league, "draft_year", upcoming_draft_year(next_sy))
            setattr(league, "season_is_calendar", True)
            ensure_franchise_pick_registry(league, season_calendar_year=next_sy, years_ahead=4)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    session.cpu_fa_signings = {}
    session.cpu_rfa_decisions = {}
    session.cpu_fa_wave = 0
    session.roster_cleanup_payload = {}
    session.offseason_completed_stages = []
    session.offseason_stage_entered_at = {}
    session.offseason_stage_completed_at = {}
    session.draft_rank_prev = {}
    session.draft_preseason_rank = {}
    session.draft_midseason_rank = {}
    session.draft_rank_snapshot_week = ""

    # World Juniors is season-scoped. Leaving last year's completed bundle /
    # loan latch made September still look like a finished WJC and blocked
    # the next Christmas loan prompts.
    session.wjc_tournament_bundle = None
    session.wjc_loan_prompts_enqueued = False
    session.wjc_nhl_u20_loan = {}
    session.wjc_draft_score_boosts = {}
    session.wjc_prospect_tournament_results = {}
    try:
        arch = list(getattr(session, "showcase_archive", None) or [])
        session.showcase_archive = [
            a
            for a in arch
            if not (
                isinstance(a, dict)
                and (a.get("kind") == "wjc_tournament" or a.get("wjc_live") or a.get("wjc_phase"))
            )
        ]
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # Age juniors, inject a fresh undrafted draft-age class, and zero prospect
    # season lines so the Prospect Board is not last year's class with 60+ GP.
    draft_roll: Dict[str, Any] = {}
    try:
        draft_roll = _roll_development_league_draft_class(session, next_sy)
        session._draft_class_roll_year = int(next_sy)
    except Exception as exc:
        draft_roll = {"ok": False, "error": str(exc)}

    # Drop last year's lifecycle cinematics so Enter Preseason lands on the hub,
    # not a stale awards night / playoff bracket popup.
    _scrub_lifecycle_popups_for_new_season(session)
    try:
        session.playoff_live = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if hasattr(session, "playoff_live"):
        try:
            delattr(session, "playoff_live")
        except Exception:
            session.playoff_live = None
    _clear_trade_acquisition_cooldowns(session, teams)
    try:
        from services.contract_economy import file_sent_down_players

        file_sent_down_players(getattr(session.sim, "league", None))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # A "once a season" talk is allowed again, and last season's waiting days are over.
    for entity in (getattr(session, "universe_players", None) or {}).values():
        if isinstance(entity, dict) and entity.get("meeting_cooldowns"):
            entity["meeting_cooldowns"] = {}
    try:
        from services.league_operations import invalidate_league_ops_cache
        invalidate_league_ops_cache(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    first_opp = ""
    uid = str(session.user_team_id)
    for slot in schedule[:40]:
        hid = str(getattr(slot, "home_id", getattr(slot, "home_team_id", "")) or "")
        aid = str(getattr(slot, "away_id", getattr(slot, "away_team_id", "")) or "")
        if uid in (hid, aid):
            opp_id = aid if hid == uid else hid
            opp = session.team_by_id.get(opp_id)
            from services.franchise_sim import _display_team
            first_opp = _display_team(opp) if opp else opp_id
            break

    anchors = season_anchor_event_markers(next_sy)
    # Season anchors carry id/date/title (see nhl_season_calendar.season_anchor_event_markers).
    def _anchor_key(a):
        return str(a.get("key") or a.get("id") or "").lower()

    def _anchor_iso(a):
        return a.get("iso") or a.get("calendar_iso") or a.get("date")

    opening = next((a for a in anchors if "opening" in _anchor_key(a)), None)
    preseason = next((a for a in anchors if "preseason_start" in _anchor_key(a)), None)

    payload = {
        "season_year": next_sy,
        "season_label": f"{next_sy}–{next_sy + 1}",
        "opening_night": _anchor_iso(opening) if opening else None,
        "preseason_start": _anchor_iso(preseason) if preseason else (nhl_cal[0].get("iso") if nhl_cal else None),
        "first_opponent": first_opp,
        "schedule_games": len(schedule),
        "calendar_markers": [
            {
                "key": a.get("key") or a.get("id"),
                "iso": _anchor_iso(a),
                "label": a.get("label") or a.get("name") or a.get("title"),
            }
            for a in (anchors or [])[:12]
            if isinstance(a, dict) and (a.get("label") or a.get("name") or a.get("title"))
        ],
        "salary_cap_m": (getattr(session, "salary_cap_payload", None) or {}).get("new_season_cap"),
        "generation_status": "ready",
        "stage_status": "ready",
        "can_continue": True,
        "blocking_reasons": [],
        "warning_reasons": [],
        "available_actions": ["enter_preseason", "back_to_hub"],
        "draft_class_roll": draft_roll,
    }
    session.next_season_payload = payload
    try:
        from services.training_camp import attach_training_camp

        attach_training_camp(session)
    except Exception:
        pass
    session.next_season_generated = True
    _mark_stage_completed(session, "free_agency")
    session.offseason_stage = "next_season_reveal"
    _mark_stage_entered(session, "next_season_reveal")
    session.phase = "offseason"
    session.season_phase = "offseason"
    session.next_important_event = "next_season_reveal"
    session.timeline.append(f"NEW SEASON: {next_sy}–{next_sy + 1} schedule generated — reveal ready.")
    invalidate_session_payload_caches(session, "next_season")
    return {
        "next_season": payload,
        "status": "offseason",
        "season_phase": "offseason",
        "offseason_stage": "next_season_reveal",
    }


def _scrub_lifecycle_popups_for_new_season(session: FranchiseSession) -> None:
    """Remove awards / playoff / prior-year offseason stage popups after rollover."""
    drop_kinds = {
        "playoff_start",
        "awards",
        "retirements",
        "board_of_governors",
        "salary_cap",
        "development_report",
        "draft_lottery",
        "draft_combine",
        "draft",
        "draft_review",
        "prospect_rights",
        "re_sign",
        "free_agency",
        "next_season_reveal",
        "stanley_cup",
        "playoffs",
    }
    pops = list(getattr(session, "pending_ui_popups", None) or [])
    kept = []
    for p in pops:
        if not isinstance(p, dict):
            continue
        kind = str(p.get("kind") or p.get("type") or "").lower()
        eid = str(p.get("id") or "").lower()
        if kind in drop_kinds or any(k in eid for k in ("awards", "playoff", "stanley", "offseason")):
            continue
        if p.get("playoff_live") or p.get("wjc_live"):
            continue
        kept.append(p)
    session.pending_ui_popups = kept


def _clear_trade_acquisition_cooldowns(session: FranchiseSession, teams: Optional[List[Any]] = None) -> int:
    """Wipe acquisition stamps so year-N deals cannot lock year-N+1 trades.

    ``calendar_cursor`` resets to 0 on rollover; without clearing ``last_acquired_day``
    the cooldown math ``(0 - old_day) < 7`` is always true.
    """
    cleared = 0
    league = getattr(getattr(session, "sim", None), "league", None)
    team_list = list(teams if teams is not None else (getattr(league, "teams", None) or []))
    pools = []
    for team in team_list:
        for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
            pools.append(list(getattr(team, attr, None) or []))
    pools.append(list(getattr(league, "free_agents", None) or []))
    for pool in pools:
        for p in pool:
            if p is None:
                continue
            if not (
                getattr(p, "acquired_via_trade", False)
                or getattr(p, "last_acquired_day", None) is not None
                or getattr(p, "last_acquired_date", None)
            ):
                continue
            try:
                p.acquired_via_trade = False
                p.last_acquired_day = None
                p.last_acquired_date = None
                p.acquired_via_trade_season = None
                p.acquired_from_team_id = None
                cleared += 1
            except Exception:
                continue
    return cleared


def _scrub_lines_of_departed_players(session: FranchiseSession) -> int:
    """Blank saved line slots holding players who retired or left the club.

    Deploy only warns about stale ids, so a lineup saved before the offseason
    silently carries last year's roster into camp. Only ids that are provably
    players — and provably no longer ours — are cleared.
    """
    lines = getattr(session, "lines", None)
    if not isinstance(lines, dict) or not lines:
        return 0

    user_team = session.team_by_id.get(str(session.user_team_id))
    ours = {
        str(getattr(p, "id", "") or "")
        for p in (getattr(user_team, "roster", None) or [])
        if getattr(p, "id", None) and not getattr(p, "retired", False)
    }
    if not ours:
        return 0

    known: set = set()
    league = getattr(session.sim, "league", None)
    for team in list(getattr(league, "teams", None) or []):
        for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
            for p in list(getattr(team, attr, None) or []):
                pid = str(getattr(p, "id", "") or "")
                if pid:
                    known.add(pid)
    for p in list(getattr(league, "free_agents", None) or []):
        pid = str(getattr(p, "id", "") or "")
        if pid:
            known.add(pid)

    departed = {pid for pid in known if pid not in ours}
    if not departed:
        return 0

    cleared = 0

    def _walk(node: Any) -> Any:
        nonlocal cleared
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        if isinstance(node, str) and node in departed:
            cleared += 1
            return ""
        return node

    session.lines = _walk(lines)
    return cleared


def _finalize_next_season_reveal(session: FranchiseSession) -> Dict[str, Any]:
    _mark_stage_completed(session, "next_season_reveal")
    session.phase = "preseason"
    session.season_phase = "preseason"
    session.offseason_stage = None
    session.next_important_event = "preseason_start"
    # Season has begun — clear the generation latch so the next offseason can regenerate.
    session.next_season_generated = False
    session._year_end_progression_done = False
    # generate_next_season still reads last year's cap row to label the reveal, so
    # the salary-cap desk is only cleared once the reveal is behind us.
    session.salary_cap_payload = {}
    # The compliance check in generate_next_season ran on last year's books. The new year has a higher floor and
    # fewer contracts, so clubs opened $15M under it.
    try:
        from services.contract_economy import open_contract_slots, reach_cap_floor

        _refresh_cap_books(session)
        open_contract_slots(session)
        reach_cap_floor(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    _scrub_lines_of_departed_players(session)
    try:
        from services.legacy_hall import run_cpu_design_season

        run_cpu_design_season(session)
    except Exception:
        _swallowed_log.debug("cpu design pass skipped", exc_info=True)
    return {"next_season": session.next_season_payload, "season_phase": "preseason"}


def slim_awards_payload_for_client(payload: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Awards Night needs winners + a short nominee list — not triple-copied full ballots.
    Full compute payloads routinely exceed 10MB and crash the browser as a Network Error
    right when playoffs finish / offseason opens.
    """
    if not isinstance(payload, dict):
        return {}

    candidate_cap = 5
    drop_row_keys = frozenset(
        {
            "component_scores",
            "eligibility",
            "result",
            "votes_detail",
            "raw_components",
            "debug",
            "breakdown",
            "vote_share",
            "ballot_share",
        }
    )
    drop_award_keys = frozenset({"voting", "result", "frozen_inputs", "ballots", "voters"})

    def _slim_entity(row: Any) -> Any:
        if not isinstance(row, dict):
            return row
        out = {k: v for k, v in row.items() if k not in drop_row_keys}
        for rk in ("public_rationale", "rationale", "blurb", "summary"):
            if rk in out and isinstance(out[rk], str) and len(out[rk]) > 220:
                out[rk] = out[rk][:217] + "..."
        return out

    def _slim_award(ser: Any) -> Any:
        if not isinstance(ser, dict):
            return ser
        out = {k: v for k, v in ser.items() if k not in drop_award_keys}
        full = [_slim_entity(x) for x in list(out.get("full_results") or [])[:candidate_cap]]
        out["full_results"] = full
        # Avoid shipping candidates + full_results + finalists as three near-copies.
        out["candidates"] = list(full)
        finals = list(out.get("finalists") or [])
        if finals and isinstance(finals[0], dict):
            out["finalists"] = [_slim_entity(x) for x in finals[: min(3, candidate_cap)]]
        else:
            out["finalists"] = list(full[:3])
        winners = list(out.get("winners") or [])
        if winners and isinstance(winners[0], dict):
            award_key = str(out.get("award_id") or out.get("name") or "").lower().replace("-", "_").replace(" ", "_")
            winner_cap = 6 if "all_star" in award_key else 3
            out["winners"] = [_slim_entity(x) for x in winners[:winner_cap]]
        for rk in ("public_rationale", "rationale"):
            if rk in out and isinstance(out[rk], str) and len(out[rk]) > 320:
                out[rk] = out[rk][:317] + "..."
        return out

    official = [_slim_award(x) for x in list(payload.get("official_results") or [])]
    if not official:
        # Legacy shape: awards dict / items list only.
        legacy = payload.get("items")
        if isinstance(legacy, list) and legacy:
            official = [_slim_award(x) for x in legacy]
        elif isinstance(payload.get("awards"), dict):
            official = [_slim_award(v) for v in payload["awards"].values()]

    team_achievements = [_slim_award(x) for x in list(payload.get("team_achievements") or [])]
    all_star_raw = payload.get("all_star_teams") or {}
    all_star_teams = (
        {k: _slim_award(v) for k, v in all_star_raw.items()}
        if isinstance(all_star_raw, dict)
        else {}
    )

    # Thin legacy map — winner fields only (UI prefers official_results).
    thin_awards: Dict[str, Any] = {}
    for row in official:
        if not isinstance(row, dict):
            continue
        key = str(row.get("award_id") or row.get("name") or "").strip()
        if not key:
            continue
        thin_awards[key] = {
            "name": row.get("name"),
            "award_id": row.get("award_id"),
            "winner_name": row.get("winner_name"),
            "winner_player_id": row.get("winner_player_id"),
            "winner_team_id": row.get("winner_team_id"),
            "winner_team_name": row.get("winner_team_name"),
            "status": row.get("status"),
            "winners": row.get("winners") or [],
            "finalists": row.get("finalists") or [],
            "public_rationale": row.get("public_rationale") or row.get("rationale"),
            "display_metric": row.get("display_metric"),
            "recipient_type": row.get("recipient_type"),
        }

    meta = dict(payload.get("metadata") or {})
    meta.pop("frozen_inputs", None)
    seed_val = meta.get("seed")
    if seed_val is not None and (callable(seed_val) or not isinstance(seed_val, (int, float, str))):
        meta["seed"] = int(payload.get("season") or 0) & 0xFFFFFFFF
    elif isinstance(seed_val, float):
        meta["seed"] = int(seed_val) & 0xFFFFFFFF

    return {
        "season": payload.get("season"),
        "status": payload.get("status") or "complete",
        "official_results": official,
        "ceremony": payload.get("ceremony") or {},
        "metadata": meta,
        "team_achievements": team_achievements,
        "all_star_teams": all_star_teams,
        "awards": thin_awards,
        "items": official,
    }


def build_offseason_state_extras(session: FranchiseSession, *, lean: bool = False, hydrate_stages: bool = False) -> Dict[str, Any]:
    """Extra payload fields for build_state_payload."""
    _sync_phase_fields(session)
    scrub_traded_players_from_resign(session)
    if hydrate_stages or str(getattr(session, "offseason_stage", "") or "") == "draft_review":
        _ensure_offseason_stage_hydrated(session)
    phase = str(session.phase)
    stage = getattr(session, "offseason_stage", None)
    completed = list(getattr(session, "offseason_completed_stages", None) or [])

    can_advance = (
        phase in ("preseason", "regular")
        and len(getattr(session, "pending_decisions", None) or []) == 0
        and phase not in ("post_cup", "offseason")
    )
    can_continue_offseason = phase in ("post_cup", "offseason")
    can_generate = (
        phase == "offseason"
        and stage == "free_agency"
        and not session.next_season_generated
    )
    is_terminal = False

    stage_idx = None
    try:
        if stage in OFFSEASON_STAGES:
            stage_idx = OFFSEASON_STAGES.index(str(stage))
    except Exception:
        stage_idx = None
    post_idx = None
    try:
        if stage in POST_DRAFT_STAGES:
            post_idx = POST_DRAFT_STAGES.index(str(stage))
    except Exception:
        post_idx = None

    # Pull stage-local gate fields when present.
    stage_blob = None
    if stage == "draft_review":
        stage_blob = getattr(session, "draft_review_payload", None)
    elif stage == "prospect_rights":
        stage_blob = getattr(session, "prospect_rights_payload", None)
    elif stage == "re_sign":
        stage_blob = getattr(session, "resign_payload", None)
    elif stage == "free_agency":
        stage_blob = getattr(session, "free_agency_market_payload", None)
    elif stage == "next_season_reveal":
        stage_blob = session.next_season_payload
    stage_blob = stage_blob if isinstance(stage_blob, dict) else {}

    blocking = list(stage_blob.get("blocking_reasons") or [])
    warnings = list(stage_blob.get("warning_reasons") or [])
    can_continue_stage = bool(stage_blob.get("can_continue", True)) if stage_blob else True
    sync_hub_compliance_warnings(session)

    timeline = {
        "season": int(getattr(session, "season_calendar_year", 0) or 0),
        "current_stage": stage,
        "previous_stage": completed[-1] if completed else None,
        "next_stage": STAGE_NEXT_EVENT.get(str(stage or ""), None),
        "stage_index": stage_idx,
        "total_stages": len(OFFSEASON_STAGES),
        "post_draft_index": post_idx,
        "post_draft_total": len(POST_DRAFT_STAGES),
        "completed_stages": completed,
        "current_stage_status": stage_blob.get("stage_status") or stage_blob.get("status") or (
            "ready" if stage else None
        ),
        "can_continue": can_continue_stage,
        "blocking_reasons": blocking,
        "warning_reasons": warnings,
        "resume_available": can_continue_offseason and bool(stage or phase == "post_cup"),
        "primary_action": (
            "generate_next_season" if stage == "free_agency"
            else "enter_preseason" if stage == "next_season_reveal"
            else "continue_offseason" if can_continue_offseason else "advance_day"
        ),
        "secondary_actions": list(stage_blob.get("available_actions") or ["back_to_hub"]),
        "entered_at": (getattr(session, "offseason_stage_entered_at", None) or {}).get(str(stage or "")),
        "completed_at": (getattr(session, "offseason_stage_completed_at", None) or {}).get(str(stage or "")),
        "is_complete": str(stage or "") in completed,
    }

    payload = {
        "offseason_stage": stage,
        "offseason_timeline": timeline,
        "playoffs_done": bool(getattr(session, "playoffs_done", session.playoffs_simulated)),
        "stanley_cup_winner": session.stanley_cup_winner or session.champion_id,
        "awards": slim_awards_payload_for_client(session.awards_payload),
        "retirements": session.retirements_payload,
        "board_of_governors": _board_payload_for_state(session, stage),
        "retired_players_archive": list(getattr(session, "retired_players_archive", None) or []),
        "draft_lottery": _draft_lottery_payload_for_client(session),
        "draft_combine": session.draft_combine_payload,
        "draft": _draft_payload_for_state(session.draft_payload, stage),
        "draft_review": getattr(session, "draft_review_payload", None),
        "prospect_rights": getattr(session, "prospect_rights_payload", None),
        "free_agency_open": bool(getattr(session, "free_agency_open", False)),
        "fa_market_day": int(getattr(session, "fa_market_day", 0) or 0),
        "contracts": session.resign_payload,
        "salary_cap": session.salary_cap_payload,
        "development_report": _dev_enrich_report_payload_safe(session, session.development_report_payload),
        "hub_warnings": list(getattr(session, "hub_warnings", None) or []),
        "next_season": _next_season_with_camp(session),
        # Each archived season holds that year's full draft results (~4 MB) and grows
        # every year; the client only reads the year, label and champion. Ship a summary.
        "season_history": [
            {k: v for k, v in row.items() if k not in ("draft_results", "retirements")}
            if isinstance(row, dict) else row
            for row in list(getattr(session, "season_history", None) or [])
        ],
        "flags": {
            "playoffs_done": bool(getattr(session, "playoffs_done", session.playoffs_simulated)),
            "can_advance_day": can_advance,
            "can_enter_playoffs": phase == "playoff_ready",
            "can_advance_phase": phase in ("regular", "playoff_ready", "post_cup", "preseason"),
            "can_continue_offseason": can_continue_offseason,
            "can_generate_next_season": can_generate,
            "is_terminal_dead_end": is_terminal,
        },
    }
    if lean:
        fa_market = getattr(session, "free_agency_market_payload", None) or {}
        fa_agents = session.free_agents_payload or {}
        if isinstance(fa_agents, dict):
            agent_list = fa_agents.get("agents") or fa_agents.get("free_agents") or []
            payload["free_agents_count"] = len(agent_list) if isinstance(agent_list, list) else 0
        else:
            payload["free_agents_count"] = 0
        payload["free_agency_market_summary"] = {
            "day": int(getattr(session, "fa_market_day", 0) or 0),
            "open": bool(getattr(session, "free_agency_open", False)),
            "available_count": len(list((fa_market or {}).get("available") or (fa_market or {}).get("free_agents") or [])),
        }
        return payload
    payload["free_agents"] = session.free_agents_payload
    payload["free_agency_market"] = getattr(session, "free_agency_market_payload", None)
    return payload


def release_unqualified_user_rfas(session: Any) -> List[Dict[str, Any]]:
    """July 1: an RFA your club never qualified becomes an unrestricted free agent.

    His rights used to sit on the team's off-roster RFA list after the re-sign desk
    closed, so he showed up nowhere — not on the roster, the desk, or the market.
    """
    from services.contract_economy import release_rfa_rights

    league = getattr(getattr(session, "sim", None), "league", None)
    uid = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(uid)
    if league is None or team is None:
        return []
    out: List[Dict[str, Any]] = []
    for entry in list(getattr(team, "rfa_rights", None) or []):
        if not isinstance(entry, dict):
            continue
        if entry.get("qualified") or entry.get("arbitration_filed") or entry.get("offer_sheet_pending"):
            continue
        pid = str(entry.get("player_id") or "")
        if not pid:
            continue
        res = release_rfa_rights(team, pid, league, session)
        if res.get("ok", True):
            out.append({"player_id": pid, "name": entry.get("name"), "outcome": "ufa_unqualified"})
            try:
                from services.contract_economy import append_player_transaction

                pl = entry.get("player_ref")
                if pl is not None:
                    append_player_transaction(
                        pl,
                        kind="free_agency",
                        summary="Not qualified — became an unrestricted free agent",
                        season=getattr(session, "season_calendar_year", None),
                    )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    return out


def _spawn_exceptional_status_juniors(
    session: FranchiseSession, league: Any, rng: Any, used_names: set, league_players: List[Any], season_year: int
) -> int:
    """CHL exceptional status: most years one 15-year-old (rarely two) joins major junior early.

    They are real players on a club roster, so they age, play, and enter the draft
    three years later as true elite prospects. Their ceiling is stamped as already
    shaped so the draft-class pass does not re-roll it.
    """
    from app.sim_engine.entities.player import Position
    from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _spawn_player

    roll = rng.random()
    count = 0 if roll < 0.30 else (2 if roll > 0.92 else 1)
    if not count:
        return 0
    chl = [
        b for b in (getattr(league, "development_leagues", None) or [])
        if str(b.get("league_code") or "").upper() in ("OHL", "WHL", "QMJHL", "CHL_OHL", "CHL_WHL", "CHL_QMJHL")
        or "OHL" in str(b.get("league_code") or "").upper() or "WHL" in str(b.get("league_code") or "").upper()
        or "QMJHL" in str(b.get("league_code") or "").upper()
    ] or list(getattr(league, "development_leagues", None) or [])
    made = 0
    for _ in range(count):
        block = rng.choice(chl) if chl else None
        teams = list((block or {}).get("teams") or [])
        if not teams:
            break
        tm = rng.choice(teams)
        code = str(block.get("league_code") or "")
        pos = rng.choice([Position.C, Position.C, Position.LW, Position.RW, Position.D])
        p = _spawn_player(
            rng, pos=pos, ovr_lo=0.50, ovr_hi=0.58, age_lo=15, age_hi=15,
            used_names=used_names, league_players=league_players, pool_context="junior", league_code=code,
        )
        _set_assignment(p, level="junior", league_code=code, club=str(tm.get("name") or ""))
        try:
            p.context.current_team_id = str(tm.get("team_id") or "")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        pot = rng.randint(91, 97)
        if isinstance(getattr(p, "ratings", None), dict):
            p.ratings["dev_potential"] = pot
        for k, v in (
            ("potential", pot), ("exceptional_status", True), ("pipeline_tier", "generational"),
            ("dev_type", "elite"), ("_pipeline_shaped_year", int(season_year) + 4),
        ):
            try:
                setattr(p, k, v)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        tm.setdefault("players", []).append(p)
        league_players.append(p)
        try:
            from app.sim_engine.generation.prospect_league_scoring import initialize_prospect_season

            initialize_prospect_season(p, code, rng, season_year=int(season_year) + 1, force=True)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        made += 1
    if made:
        try:
            session.timeline.append(f"JUNIOR: {made} exceptional-status 15-year-old(s) granted early entry.")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return made

def _next_season_with_camp(session: Any) -> Any:
    """next_season payload with the training camp block (lazy for older saves)."""
    ns = getattr(session, "next_season_payload", None)
    if not ns:
        return ns
    try:
        from services.training_camp import attach_training_camp

        return attach_training_camp(session)
    except Exception:
        return ns


def _own_rfa_rows(session: Any) -> List[Dict[str, Any]]:
    """The user's RFA rights (qualified or not) for the free-agency board's own section."""
    try:
        from services.contract_economy import _ensure_rfa_rights_list, build_rfa_rights_row

        team = session.team_by_id.get(str(session.user_team_id))
        league = getattr(session.sim, "league", None)
        sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
        rows = []
        for entry in list(_ensure_rfa_rights_list(team) if team is not None else []):
            row = build_rfa_rights_row(entry, sy, league)
            row["qualified"] = bool(entry.get("qualified"))
            row["own_rfa"] = True
            if entry.get("player_ref") is not None:
                from services.contract_economy import _last_season_line_fields

                row.update(_last_season_line_fields(session, entry.get("player_ref")))
            rows.append(row)
        rows.sort(key=lambda r: -float(r.get("overall") or 0))
        return rows
    except Exception:
        _swallowed_log.debug("own rfa rows failed", exc_info=True)
        return []
