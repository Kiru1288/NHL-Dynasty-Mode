"""
Live draft-pick ownership resolution.

Never trust a cached draft_order team_id for the on-clock club. Always resolve through
league.draft_pick_registry before executing a selection or after a mid-draft trade.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)


def resolve_current_pick_owner(league: Any, pick_id: str) -> Optional[str]:
    pick_id = str(pick_id or "")
    if not pick_id or league is None:
        return None
    try:
        from app.sim_engine.trades.trade_pick_registry import get_pick_by_id

        row = get_pick_by_id(league, pick_id)
    except Exception:
        reg = getattr(league, "draft_pick_registry", None) or {}
        row = reg.get(pick_id) if isinstance(reg, dict) else None
    if not isinstance(row, dict):
        return None
    return str(row.get("current_owner_team_id") or row.get("original_team_id") or "") or None


def resolve_slot_owner(session: Any, slot: Dict[str, Any]) -> str:
    league = getattr(getattr(session, "sim", None), "league", None)
    pick_id = slot.get("pick_id")
    if league is not None and pick_id:
        owner = resolve_current_pick_owner(league, str(pick_id))
        if owner:
            return owner
    return str(slot.get("team_id") or slot.get("original_owner_team_id") or "")


def _display_team_name(session: Any, team_id: str) -> str:
    try:
        from services.franchise_sim import _display_team

        tm = session.team_by_id.get(str(team_id))
        return _display_team(tm) if tm else str(team_id)
    except Exception:
        return str(team_id)


def annotate_lottery_picks_with_ownership(session: Any, picks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach selecting owner + via original owner for lottery R1 slots.

    Lottery order is earned by standings/lottery teams (original owners of those
    first-round slots). Traded picks are selected by the current registry owner
    and should display as \"Toronto via Ottawa\".
    """
    if not picks:
        return []
    draft_year = int(getattr(session, "season_calendar_year", 2025) or 2025) + 1
    out: List[Dict[str, Any]] = []
    for raw in picks:
        p = dict(raw or {})
        earner = str(
            p.get("lottery_team_id")
            or p.get("original_owner_team_id")
            or p.get("team_id")
            or ""
        )
        earner_name = str(
            p.get("lottery_team_name")
            or p.get("original_owner_team_name")
            or p.get("team_name")
            or earner
        )
        slot = {
            "pick": p.get("pick"),
            "round": 1,
            "pick_in_round": p.get("pick"),
            "overall_pick": p.get("pick"),
            "original_owner_team_id": earner,
            "team_id": earner,
            "team_name": earner_name,
        }
        owned = apply_registry_owner_to_slot(session, slot, draft_year)
        selecting = str(owned.get("team_id") or earner)
        selecting_name = str(owned.get("team_name") or earner_name)
        orig = str(owned.get("original_owner_team_id") or earner)
        orig_name = str(owned.get("original_owner_team_name") or earner_name)
        traded = bool(owned.get("is_traded")) or (selecting and orig and selecting != orig)
        annotated = {
            **p,
            "pick": int(p.get("pick") or owned.get("pick") or 0),
            "lottery_team_id": earner,
            "lottery_team_name": earner_name,
            "original_owner_team_id": orig,
            "original_owner_team_name": orig_name,
            # Selecting club (who owns the pick / makes the pick).
            "team_id": selecting,
            "team_name": selecting_name,
            "pick_id": owned.get("pick_id") or p.get("pick_id"),
            "is_traded": traded,
        }
        if traded:
            annotated["via_team_id"] = orig
            annotated["via_team_name"] = orig_name
        else:
            annotated.pop("via_team_id", None)
            annotated.pop("via_team_name", None)
        out.append(annotated)
    return out


def apply_registry_owner_to_slot(
    session: Any,
    slot: Dict[str, Any],
    draft_year: int,
    *,
    ensure_registry: bool = True,
) -> Dict[str, Any]:
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None:
        return dict(slot)
    orig = str(slot.get("original_owner_team_id") or slot.get("team_id") or "")
    rnd = int(slot.get("round") or 1)
    out = dict(slot)
    out["original_owner_team_id"] = orig
    try:
        from app.sim_engine.trades.trade_pick_registry import ensure_draft_pick_registry, get_pick_by_id
        from app.sim_engine.trades.trade_asset import canonical_pick_id

        if ensure_registry:
            ensure_draft_pick_registry(league, start_year=draft_year)
        pick_id = str(slot.get("pick_id") or canonical_pick_id(draft_year, rnd, orig))
        row = get_pick_by_id(league, pick_id)
        if isinstance(row, dict) and not row.get("resolved"):
            current = str(row.get("current_owner_team_id") or orig)
            reg_orig = str(row.get("original_team_id") or orig)
            out["pick_id"] = pick_id
            out["team_id"] = current
            out["original_owner_team_id"] = reg_orig
            out["team_name"] = _display_team_name(session, current)
            out["original_owner_team_name"] = _display_team_name(session, reg_orig)
            if current != reg_orig:
                out["is_traded"] = True
                out["via_team_id"] = reg_orig
                out["via_team_name"] = out["original_owner_team_name"]
            else:
                out["is_traded"] = False
                out.pop("via_team_id", None)
                out.pop("via_team_name", None)
        elif isinstance(row, dict) and row.get("resolved"):
            out["pick_id"] = pick_id
            out["selected_prospect_id"] = row.get("selected_prospect_id")
            out["resolved"] = True
    except Exception:
        out["original_owner_team_name"] = _display_team_name(session, orig)
    if not out.get("original_owner_team_name"):
        out["original_owner_team_name"] = _display_team_name(session, orig)
    return out


def refresh_draft_order_ownership(session: Any) -> List[Dict[str, Any]]:
    """Refresh all unresolved slots from the pick registry and update clock markers."""
    state = getattr(session, "draft_state", None)
    if not isinstance(state, dict) or not state.get("draft_started"):
        return []
    draft_year = int(state.get("draft_year") or int(getattr(session, "season_calendar_year", 2025)) + 1)
    order = list(state.get("draft_order") or [])
    # Ensure/reconcile the registry ONCE up front — ownership can't change mid-loop,
    # so redoing this (a full registry scan) inside apply_registry_owner_to_slot for
    # every one of the up-to-224 remaining slots was pure O(slots) duplicate work.
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is not None:
        try:
            from app.sim_engine.trades.trade_pick_registry import ensure_draft_pick_registry

            ensure_draft_pick_registry(league, start_year=draft_year)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    def _owner_sig(slots: List[Dict[str, Any]]) -> List[Any]:
        return [
            (s.get("overall_pick"), s.get("team_id"), s.get("via_team_id"), bool(s.get("is_traded")),
             s.get("pick_id"), s.get("selected_prospect_id"), bool(s.get("resolved")))
            for s in slots if isinstance(s, dict)
        ]

    before_sig = _owner_sig(order)
    before_clock = (state.get("current_team_id"), state.get("is_user_pick"), state.get("picks_until_user"))
    refreshed: List[Dict[str, Any]] = []
    overall = int(state.get("overall_pick") or 1)
    for idx, slot in enumerate(order):
        pick_overall = int(slot.get("overall_pick") or (idx + 1))
        # Completed picks keep selecting-team history frozen.
        if pick_overall < overall or slot.get("resolved") or slot.get("selected_prospect_id"):
            frozen = dict(slot)
            refreshed.append(frozen)
            continue
        refreshed.append(apply_registry_owner_to_slot(session, dict(slot), draft_year, ensure_registry=False))

    current = refreshed[overall - 1] if 0 < overall <= len(refreshed) else None
    user_id = str(getattr(session, "user_team_id", "") or "")
    state["draft_order"] = refreshed
    state["pick_ownership"] = refreshed
    if current and not state.get("draft_completed"):
        clock_team = resolve_slot_owner(session, current)
        state["current_team_id"] = clock_team
        state["current_round"] = int(current.get("round") or state.get("current_round") or 1)
        state["current_pick"] = int(current.get("pick_in_round") or state.get("current_pick") or 1)
        state["is_user_pick"] = clock_team == user_id
        to_user = None
        for i, s in enumerate(refreshed):
            if i + 1 < overall:
                continue
            if resolve_slot_owner(session, s) == user_id:
                to_user = (i + 1) - overall
                break
        state["picks_until_user"] = to_user
    session.draft_state = state
    # Only a real ownership change invalidates anything. This runs on every draft
    # payload read; wiping the roster/stat caches and the stored draft payload each
    # time made Hub -> Draft round trips rebuild everything.
    changed = _owner_sig(refreshed) != before_sig or (
        state.get("current_team_id"), state.get("is_user_pick"), state.get("picks_until_user")
    ) != before_clock
    if not changed:
        return refreshed
    try:
        from services.franchise_sim import invalidate_session_payload_caches

        invalidate_session_payload_caches(session, "draft_pick_trade")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        if getattr(session, "draft_payload", None) is not None:
            session.draft_payload = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return refreshed


def sync_draft_clock_after_trade(session: Any) -> Dict[str, Any]:
    """Call after any draft-day (or live) pick trade."""
    order = refresh_draft_order_ownership(session)
    state = getattr(session, "draft_state", None) or {}
    overall = int(state.get("overall_pick") or 1)
    return {
        "ok": True,
        "current_team_id": state.get("current_team_id"),
        "is_user_pick": state.get("is_user_pick"),
        "picks_until_user": state.get("picks_until_user"),
        "slots_refreshed": len(order),
        "current_slot": order[overall - 1]
        if order and not state.get("draft_completed") and overall <= len(order)
        else None,
    }
