"""
Trade package evaluation — value scoring, AI interest, acceptance decision.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.sim_engine.trades.trade_asset import (
    DraftPickTradeAsset,
    PlayerTradeAsset,
    TradePackage,
    normalize_trade_package,
)
from app.sim_engine.trades.trade_pick_registry import (
    draft_year_from_context,
    ensure_draft_pick_registry,
)
from app.sim_engine.trades.trade_rules import validate_trade_rules

CPU_AMBIENT_FAIRNESS_GAP_MAX = 14.0
CPU_AMBIENT_MIN_INTEREST = 0.50
# Leeway in deals with the user's club. A GM can't price a deal to the point, so an even
# offer is good enough and one a little light can still get done. Interest slides from
# EVEN (net 0) to EDGE (out of leeway), then falls to a clear no.
# cpu_trade_veto reasons, said the way their GM would say them to you.
USER_VETO_TEXT = {
    "sells its starter with no replacement": "They'd have no starting goalie left. Send one back or ask for someone else",
    "already has two NHL goalies": "They already have two NHL goalies and no net for a third",
    "rebuilding club buys an older player with its future": "They're rebuilding and won't spend young talent or a 1st on an older player",
    "club on the bubble spends its future on a short-term veteran": "They won't spend their future on a short-term veteran",
    "spends its future on a depth player": "A 1st or a top prospect has to bring back more than a depth player",
    "sells a franchise prospect without getting a star": "He's their franchise prospect. Only a proven star or an equal prospect gets him",
    "sells the face of the franchise": "He's the face of their franchise. Only his equal, close to his age, gets him",
    "trades its young core for a player near the end": "They won't give up a young star for a player with two or three seasons left",
    "playoff club sells a key player for futures": "They're chasing the Cup and won't weaken the lineup for futures",
    "gives up more good players than it gets back": "That's more good players going out than coming back. The total has to be at least even for them",
    "it would leave the club well under the salary floor": "Moving that salary would leave them well under the salary floor",
}
USER_LEEWAY_SHARE = 0.08  # of what the CPU club gives up
USER_LEEWAY_MIN = 2.0  # value points, so depth deals aren't decided by rounding
USER_INTEREST_EVEN = 0.64
USER_INTEREST_EDGE = 0.54
USER_GAP_MAX = 20.0  # value points per 90 of deal size between the two clubs' own ledgers
CPU_DESPERATION_FAIRNESS_GAP_MAX = 28.0
CPU_DESPERATION_MIN_INTEREST = 0.28
CPU_DEMAND_FAIRNESS_GAP_BASE = 20.0
CPU_DEMAND_SELLER_INTEREST = 0.46


def _cpu_demand_ctx(context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """CPU-CPU trade resolving a formal player trade demand (set by the proposer)."""
    raw = (context or {}).get("cpu_demand_trade")
    return raw if isinstance(raw, dict) else {}


def _cpu_intent_ctx(context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Needs-matcher plan context: who is buying, the deadline premium, motivated seller."""
    raw = (context or {}).get("cpu_intent")
    return raw if isinstance(raw, dict) else {}


def _cpu_demand_stage(demand: Dict[str, Any]) -> int:
    try:
        return max(1, min(3, int(demand.get("stage") or 1)))
    except (TypeError, ValueError):
        return 1

from app.sim_engine.trades.trade_value import evaluate_asset_value, evaluate_package_value, evaluate_pick_asset_value
from app.sim_engine.trades.trade_pick_registry import get_pick_by_id
from app.sim_engine.trades.trade_asset import find_player_on_team_roster, player_display_name
from app.sim_engine.economy.team_needs import TeamNeeds


def _team_display(team: Any, team_id: str) -> str:
    for key in ("name", "team_name", "display_name"):
        val = getattr(team, key, None) if team is not None else None
        if val:
            return str(val)
    return str(team_id)


def _team_window(team: Any) -> str:
    # If season is underway, use current pace to avoid stale window labels.
    try:
        gp = float(getattr(team, "gp", getattr(team, "games_played", 0)) or 0)
        pts = float(getattr(team, "pts", getattr(team, "points", 0)) or 0)
    except Exception:
        gp = 0.0
        pts = 0.0
    if gp >= 10:
        p_pct = pts / max(1.0, gp * 2.0)
        if p_pct >= 0.55:
            return "contender"
        if p_pct <= 0.43:
            return "rebuild"

    for key in ("gm_window", "window"):
        w = str(getattr(team, key, "") or "").lower()
        if w in ("rebuild", "contender", "declining", "emerging"):
            return w
    return "unknown"


def _is_severe_overpay(net_for_team: float, incoming_vals: List[Dict[str, Any]]) -> bool:
    """True when a team receives clearly premium surplus value."""
    if float(net_for_team) >= 16.0:
        return True
    premium_count = sum(1 for v in incoming_vals if float(v.get("total", 0.0) or 0.0) >= 65.0)
    return float(net_for_team) >= 12.0 and premium_count >= 1


def _deadline_phase(context: Optional[Dict[str, Any]]) -> float:
    if not context:
        return 0.0
    return float(context.get("deadline_phase", 0.0) or 0.0)


def _asset_bucket(asset: Dict[str, Any]) -> str:
    val = float(asset.get("total", 0.0) or 0.0)
    typ = str(asset.get("type") or "").lower()
    if typ == "pick":
        dbg = asset.get("value_debug") or {}
        round_guess = 7
        try:
            round_guess = int(dbg.get("round", dbg.get("pick_round", 7)) or 7)
        except Exception:
            round_guess = 7
        if val >= 70 or round_guess == 1:
            return "premium"
        if val >= 40 or round_guess == 2:
            return "strong"
        if val >= 18:
            return "medium"
        return "low"
    if val >= 75:
        return "premium"
    if val >= 45:
        return "strong"
    if val >= 20:
        return "medium"
    return "low"


def _draft_floor_pick_swap(
    context: Optional[Dict[str, Any]],
    league: Any,
    incoming: List[Any],
    outgoing_year: int,
    outgoing_round: int,
) -> bool:
    """True when draft-day context swaps for another same-class pick (slot move)."""
    if not (context or {}).get("draft_day_trade"):
        return False
    for asset in incoming:
        if not isinstance(asset, DraftPickTradeAsset):
            continue
        row = get_pick_by_id(league, asset.pick_id) or {}
        yr = int(row.get("year", asset.year or 0) or 0)
        rnd = int(row.get("round", asset.round or 99) or 99)
        if yr == outgoing_year and abs(rnd - outgoing_round) <= 1:
            return True
    return False


def _pick_sale_guardrails(
    team_id: str,
    package: TradePackage,
    team_by_id: Dict[str, Any],
    league: Any,
    *,
    context: Optional[Dict[str, Any]] = None,
) -> List[str]:
    reasons: List[str] = []
    team = team_by_id.get(team_id)
    if team is None:
        return reasons
    int((context or {}).get("season_year", 2025) or 2025)
    draft_year = int(draft_year_from_context(context, league=league))
    window = _team_window(team)
    outgoing = package.outgoing_by_team.get(team_id, [])
    incoming = package.incoming_by_team.get(team_id, [])
    incoming_vals: List[Dict[str, Any]] = []
    for asset in incoming:
        src = team_by_id.get(getattr(asset, "source_team_id", ""))
        if src is None:
            continue
        try:
            incoming_vals.append(evaluate_asset_value(asset, src, team, league, context=context))
        except Exception:
            continue
    incoming_buckets = [_asset_bucket(v) for v in incoming_vals if isinstance(v, dict)]
    low_count = sum(1 for b in incoming_buckets if b == "low")
    med_count = sum(1 for b in incoming_buckets if b == "medium")
    has_strong_or_better = any(b in ("premium", "strong") for b in incoming_buckets)

    for asset in outgoing:
        if not isinstance(asset, DraftPickTradeAsset):
            continue
        row = get_pick_by_id(league, asset.pick_id) or {}
        rnd = int(row.get("round", asset.round or 7) or 7)
        yr = int(row.get("year", asset.year or draft_year) or draft_year)
        orig = str(row.get("original_team_id") or "")
        owner = str(row.get("current_owner_team_id") or "")
        protection = row.get("protection")
        pick_val = evaluate_pick_asset_value(row, team, team, league, context=context)
        dbg = pick_val.get("value_debug") or {}
        risk = float(dbg.get("projected_finish_risk", 0.0) or 0.0)
        points_pct = dbg.get("points_pct")
        likely_lottery = rnd == 1 and (
            risk >= 9.0 or (points_pct is not None and float(points_pct) < 0.5)
        )
        # Protect current + next Entry Draft firsts (not calendar-year phantoms).
        premium_pick = rnd == 1 and (yr <= draft_year + 1 or likely_lottery or not protection)

        if premium_pick and not has_strong_or_better:
            reasons.append(
                "AI rejected: quantity of low-value picks does not satisfy premium asset requirement."
            )

        if premium_pick and (low_count >= 3 or (low_count + med_count) >= 5):
            reasons.append(
                "AI rejected: package lacks a premium asset for a likely lottery first."
            )

        if window == "rebuild" and owner == team_id and rnd == 1 and yr <= draft_year + 1 and not protection:
            if not _draft_floor_pick_swap(context, league, incoming, yr, rnd):
                reasons.append(
                    "AI rejected: rebuilding team will not move its own unprotected first."
                )

        if window != "contender" and owner == team_id and rnd == 1 and yr <= draft_year + 1:
            if not _draft_floor_pick_swap(context, league, incoming, yr, rnd):
                reasons.append(
                    "AI rejected: non-contender heavily protects current/next-year first-round picks."
                )

        if likely_lottery and not any(b == "premium" for b in incoming_buckets):
            reasons.append(
                "AI rejected: likely lottery first requires premium market return."
            )

        if orig and orig != owner and likely_lottery and not has_strong_or_better:
            reasons.append(
                "AI rejected: weak-origin premium pick requires strong incoming asset."
            )
    return reasons


def _more_stars_out_than_in(value_breakdown: Dict[str, Dict[str, Any]], user_team_id: str) -> str:
    """One star for two is a lineup hole. A club does it only when the full total is at least even."""
    star = 70.0
    for tid, br in value_breakdown.items():
        if str(tid) == user_team_id:
            continue
        gone = [r for r in br.get("outgoing") or [] if not r.get("pick_id") and float(r.get("total") or 0.0) >= star]
        back = [r for r in br.get("incoming") or [] if not r.get("pick_id") and float(r.get("total") or 0.0) >= star]
        if len(gone) >= 2 and len(gone) > len(back) and float(br.get("incoming_raw_total") or 0.0) < float(br.get("outgoing_raw_total") or 0.0):
            return "gives up more good players than it gets back"
    return ""


FRESH_SIGNING_DAYS = 60


def _fresh_signing_discount(
    team_id: str, package: TradePackage, team_by_id: Dict[str, Any], val: Dict[str, Any], league: Any,
    context: Optional[Dict[str, Any]], user_team_id: Optional[str],
) -> tuple[float, str]:
    """No club pays full price for a free agent it passed on last week for nothing.

    Signing a free agent and trading him the same day turned cap room into draft picks.
    The discount fades to nothing over the first ``FRESH_SIGNING_DAYS`` of the season.
    """
    if not user_team_id or str(team_id) == str(user_team_id):
        return 0.0, ""
    from app.sim_engine.trades.trade_asset import find_player_in_organization

    now_season = _as_int((context or {}).get("season_year") or getattr(league, "season_year", None))
    cursor = _as_int((context or {}).get("calendar_cursor")) or 0
    src = team_by_id.get(str(user_team_id))
    rows = {str(r.get("asset_id") or ""): float(r.get("total") or 0.0) for r in (val.get("incoming") or [])}
    cut, names = 0.0, []
    for a in package.incoming_by_team.get(team_id, []):
        if not isinstance(a, PlayerTradeAsset) or str(a.source_team_id or "") != str(user_team_id):
            continue
        p = find_player_in_organization(src, str(a.player_id))[0]
        mark = getattr(p, "fa_signed_mark", None)
        if not isinstance(mark, dict) or str(mark.get("team_id")) != str(user_team_id):
            continue
        season = _as_int(mark.get("season")) or 0
        if now_season is not None and now_season > season:
            continue
        waited = max(0, cursor - (_as_int(mark.get("day")) or 0)) if now_season == season else 0
        left = max(0.0, 1.0 - waited / FRESH_SIGNING_DAYS)
        worth = max(0.0, rows.get(str(a.player_id), 0.0))
        if left > 0.0 and worth > 0.0:
            cut += 0.85 * left * worth
            names.append(player_display_name(p))
    return cut, " and ".join(names[:2])


def _as_int(x: Any) -> Optional[int]:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _hope_discount(team_id: str, package: TradePackage, team_by_id: Dict[str, Any], val: Dict[str, Any]) -> float:
    """What a careful GM knocks off picks and raw kids when he is asked for a proven young star.

    A future first and an unproven 18-year-old carry the price of what they MIGHT be.
    Trading a 20-year-old who already plays like a star for that is a coin flip, so the
    hope has to be bought with more of it. Veterans still sell for futures at full price.
    """
    from app.sim_engine.trades.cpu_trade_proposer import _player_age, _player_ovr, _player_potential_ovr

    from app.sim_engine.trades.trade_asset import find_player_in_organization

    def find(asset: Any) -> Any:  # farm teams and prospects too
        return find_player_in_organization(team_by_id.get(str(asset.source_team_id or "")), str(asset.player_id))[0]

    out_rows = {str(r.get("asset_id") or ""): float(r.get("total") or 0.0) for r in (val.get("outgoing") or [])}
    in_rows = {str(r.get("asset_id") or r.get("pick_id") or ""): float(r.get("total") or 0.0) for r in (val.get("incoming") or [])}
    proven = 0.0
    for a in package.outgoing_by_team.get(team_id, []):
        if isinstance(a, PlayerTradeAsset):
            p = find(a)
            if p is not None and _player_age(p) <= 26 and _player_ovr(p) >= 80.0 and max(_player_ovr(p), _player_potential_ovr(p)) >= 84.0:
                proven += max(0.0, out_rows.get(str(a.player_id), 0.0))
    if proven <= 0.0:
        return 0.0
    risk = 0.0
    for a in package.incoming_by_team.get(team_id, []):
        if isinstance(a, DraftPickTradeAsset):
            risk += 0.32 * max(0.0, in_rows.get(str(a.pick_id), 0.0))
        elif isinstance(a, PlayerTradeAsset):
            p = find(a)
            if p is not None and _player_age(p) <= 23 and _player_ovr(p) < 80.0:
                gap = max(0.0, _player_potential_ovr(p) - _player_ovr(p) - 3.0)
                risk += min(0.42, 0.028 * gap) * max(0.0, in_rows.get(str(a.player_id), 0.0))
    total_out = max(1.0, float(val.get("outgoing_total") or 0.0))
    return risk * min(1.0, proven / total_out)


def _ai_interest_for_team(
    team_id: str,
    package: TradePackage,
    team_by_id: Dict[str, Any],
    league: Any,
    *,
    context: Optional[Dict[str, Any]] = None,
    user_team_id: Optional[str] = None,
    rules_ok: bool = True,
) -> tuple[float, List[str]]:
    """Return (interest 0-1, rejection reasons for this team)."""
    reasons: List[str] = []
    if not rules_ok:
        return 0.0, reasons

    if user_team_id and str(team_id) == str(user_team_id):
        return 1.0, reasons

    team = team_by_id.get(team_id)
    if team is None:
        return 0.0, ["Team not found"]

    val = evaluate_package_value(package, team_id, league, team_by_id, context=context)
    hope = _hope_discount(team_id, package, team_by_id, val)
    fresh, fresh_names = _fresh_signing_discount(team_id, package, team_by_id, val, league, context, user_team_id)
    net = float(val.get("net", 0.0)) - hope - fresh
    if fresh > 0.0:
        reasons.append(f"You just signed {fresh_names} as a free agent. They could have done the same for nothing")
    window = _team_window(team)
    # Margins scale with the size of the deal: +5 is a real win on a depth swap but
    # rounding noise on a superstar trade (v15 values run 3x higher at the top).
    scale = max(1.0, max(float(val.get("outgoing_total") or 0.0), float(val.get("incoming_total") or 0.0)) / 90.0)

    # Base interest from net value received
    if net >= 12 * scale:
        interest = 0.85
    elif net >= 5 * scale:
        interest = 0.72
    elif net >= 0:
        interest = 0.55
    elif net >= -8 * scale:
        interest = 0.38
        # Ambient CPU market: near-even hockey swaps should not die on float noise.
        if (context or {}).get("cpu_ambient_trade") and net >= -1.25:
            interest = 0.55
        # U7: a GM pays a little over market for a player who fills a real hole, so a
        # seller (including you) can come out ahead when the fit is genuine.
        fit = max([float(x.get("buyer_fit_premium") or 0.0) for x in (val.get("incoming") or [])] or [0.0])
        if fit >= 0.04 and net >= -25.0 * fit * scale:
            interest = 0.56
    else:
        interest = 0.18
        reasons.append(f"Package net value ({net:.1f}) is too unfavorable")

    user_deal = bool(user_team_id) and str(user_team_id) in {str(t) for t in package.participating_team_ids}
    if user_deal:
        interest = max(interest, _user_deal_interest(net, float(val.get("outgoing_total") or 0.0), scale))
        if interest > 0.38:
            reasons = []

    if (context or {}).get("cpu_futures_trade") and window == "rebuild":
        incoming_assets = package.incoming_by_team.get(team_id, [])
        if any(isinstance(a, DraftPickTradeAsset) for a in incoming_assets):
            interest = max(interest, 0.64)

    # U17: pick-lock decisions are tracked as flags, not by scanning reason text.
    pick_lock_reasons: List[str] = []
    # Rebuilder pick protection — soften when the return is a clear premium NHL piece.
    # U16: the bars scale with deal size like every other margin here.
    if window == "rebuild":
        for asset in package.outgoing_by_team.get(team_id, []):
            if isinstance(asset, DraftPickTradeAsset):
                row = get_pick_by_id(league, asset.pick_id) or {}
                rnd = int(row.get("round", asset.round) or 7)
                if rnd == 1:
                    if net >= (6 if user_deal else 12) * scale:
                        interest = min(interest, 0.62)
                    elif net >= 5 * scale:
                        interest = min(interest, 0.42)
                        msg = "Team is rebuilding and needs a premium return for a first-round pick"
                        reasons.append(msg)
                        pick_lock_reasons.append(msg)
                    else:
                        interest = min(interest, 0.22)
                        msg = "Team is rebuilding and will not move a first-round pick without a premium return"
                        reasons.append(msg)
                        pick_lock_reasons.append(msg)
                elif rnd == 2:
                    # U15: a clear win now clears the acceptance bar (was capped at 0.48 < 0.58).
                    if net >= 8 * scale:
                        interest = min(interest, 0.66)
                    elif net >= (0 if user_deal else 3) * scale:
                        interest = min(interest, 0.62 if user_deal else 0.58)
                    else:
                        interest = min(interest, 0.42)
            if isinstance(asset, PlayerTradeAsset):
                src = team_by_id.get(team_id)
                if src:
                    p, _ = find_player_on_team_roster(src, asset.player_id)
                    if p is not None:
                        ident = getattr(p, "identity", None)
                        age = int(getattr(ident, "age", getattr(p, "age", 25)) or 25)
                        ovr_fn = getattr(p, "ovr", None)
                        ovr = float(ovr_fn() if callable(ovr_fn) else ovr_fn or 0)
                        if ovr <= 1.5:
                            ovr *= 99
                        if age <= 22 and ovr >= 78:
                            interest = min(interest, 0.30)
                            pnm = str(getattr(p, "name", None) or "him")
                            # U18: an established young NHLer isn't a "prospect".
                            what = "a young star" if ovr >= 85 else "a young core player"
                            reasons.append(f"Rebuilding team won't move {pnm} — {what} is who they're building around")

    # Anti-quantity-spam guardrails for premium draft capital.
    _guard = list(
        _pick_sale_guardrails(
            team_id,
            package,
            team_by_id,
            league,
            context=context,
        )
        or []
    )
    reasons.extend(_guard)
    pick_lock_reasons.extend(_guard)
    # Contender deadline boost — applied after the lineup check, and only in full when
    # the deal actually makes tonight's lineup better.
    deadline_boost = window == "contender" and _deadline_phase(context) > 0.35 and net >= -3

    # Star consolidation tax — trading away best asset for many small pieces
    outgoing = val.get("outgoing") or []
    incoming = val.get("incoming") or []
    severe_overpay = _is_severe_overpay(net, incoming)
    if severe_overpay:
        lock = set(pick_lock_reasons)
        reasons = [r for r in reasons if r not in lock]
        pick_lock_reasons = []

    if pick_lock_reasons:
        interest = min(interest, 0.18)
    elif severe_overpay and window != "contender":
        # Non-contenders should still engage on clear overpays.
        interest = max(interest, 0.64)

    if outgoing:
        best_out = max(float(x.get("total", 0)) for x in outgoing)
        if best_out >= 75 and len(incoming) >= 3:
            small_in = sum(1 for x in incoming if float(x.get("total", 0)) < 25)
            if small_in >= 2 and sum(float(x.get("total", 0)) for x in incoming) < best_out - 5:
                interest = min(interest, 0.25)
                reasons.append("Too many low-value assets do not equal the outgoing star")
        if user_deal and best_out >= 70 and len(incoming) >= 2:
            # Two good pieces don't make a star: someone in the return has to be close to him.
            best_in = max(float(x.get("total", 0)) for x in incoming)
            if best_in < best_out * 0.70 and not _is_severe_overpay(net, incoming):
                interest = min(interest, 0.40)
                reasons.append("Wants a centerpiece back for a player of this calibre, not a bundle")

    # Cap relief acceptance for cap-strapped teams. Your retained salary has to leave
    # them at least even, not just "close" (retention was a free lubricant).
    cap_tier = str(getattr(team, "cap_pressure_tier", getattr(team, "cap_pressure", "")) or "").lower()
    if cap_tier in ("cap_hell", "critical") and net >= (0.0 if user_deal else -5.0):
        interest = min(1.0, interest + (0.05 if user_deal else 0.08))

    if user_deal:
        # Flipping a player you just picked up raises flags: "why is he available again?"
        cursor = (context or {}).get("calendar_cursor")
        for asset in package.incoming_by_team.get(team_id, []):
            if not isinstance(asset, PlayerTradeAsset) or str(asset.source_team_id or "") != str(user_team_id):
                continue
            src = team_by_id.get(str(user_team_id))
            p, _ = find_player_on_team_roster(src, asset.player_id) if src is not None else (None, None)
            if p is None or not bool(getattr(p, "acquired_via_trade", False)):
                continue
            try:
                elapsed = int(cursor) - int(getattr(p, "last_acquired_day", None))
            except (TypeError, ValueError):
                continue
            if 0 <= elapsed < 14:
                interest = max(0.0, interest - 0.04 - 0.004 * (14 - elapsed))
                reasons.append(f"Wary of {player_display_name(p)} — you only just acquired him")
                break

    # Lineup check: does this deal make tonight's lineup better or worse? (CPU GMs used
    # to judge on asset value alone, so a contender could hand over its starting goalie
    # or gut its bottom six for "value".)
    lineup_delta = _lineup_delta_for_team(team_id, package, team_by_id)
    if lineup_delta is not None:
        rebuilding = window == "rebuild" or bool(getattr(team, "_franchise_tank_mode", "none") not in ("none", "", None))
        if rebuilding:
            lineup_delta *= 0.25  # rebuilders trade today for tomorrow on purpose
        elif window == "contender":
            lineup_delta *= 1.4
        if lineup_delta <= -0.006:
            interest = max(0.0, interest - min(0.35, -lineup_delta * 20.0))
            if lineup_delta <= -0.012:
                reasons.append("Makes their lineup worse right now")
        elif lineup_delta >= 0.004:
            interest = min(1.0, interest + min(0.12, lineup_delta * 7.0))
    if deadline_boost:
        helps = lineup_delta is not None and lineup_delta > 0.002
        interest = min(1.0, interest + (0.12 if helps or not user_deal else 0.03))

    tank_map = (context or {}).get("tank_pressure_by_team") or {}
    tank_row = tank_map.get(str(team_id)) or {}
    tank_pressure = int(tank_row.get("tank_pressure") or getattr(team, "_franchise_tank_pressure", 0) or 0)
    tank_mode = str(tank_row.get("tank_mode") or getattr(team, "_franchise_tank_mode", "none") or "none")
    strength_contender = bool((getattr(team, "_tank_strength", None) or {}).get("is_contender"))
    if tank_pressure >= 50 and tank_mode in ("seller", "hard_tank", "soft_sell") and not strength_contender:
        outgoing_assets = package.outgoing_by_team.get(team_id, [])
        incoming_assets = package.incoming_by_team.get(team_id, [])
        outgoing_players = [a for a in outgoing_assets if isinstance(a, PlayerTradeAsset)]
        incoming_picks = [a for a in incoming_assets if isinstance(a, DraftPickTradeAsset)]
        # A tank sells its veterans for futures. It doesn't sell the young players it is tanking for.
        if outgoing_players and incoming_picks and hope <= 0.0:
            bonus = 0.12 + max(0.0, (tank_pressure - 50) * 0.004)
            if tank_mode == "hard_tank" and tank_row.get("owns_own_first", True):
                bonus += 0.08
            firsts = [a for a in incoming_picks if int(getattr(a, "round", 0) or 0) == 1]
            if firsts:
                bonus += 0.12
                if str(tank_row.get("lottery_pick_intent") or "") == "buy":
                    bonus += 0.10
                    reasons.append("Bidding for a lottery pick")
            interest = min(1.0, interest + min(0.40, bonus))
            reasons.append("Transcendent lottery chase — willing to move veterans for futures")
            if net >= -12:
                interest = min(1.0, interest + 0.08)
    if tank_pressure >= 50 and tank_mode in ("seller", "hard_tank") and not strength_contender and _deadline_phase(context) > 0.25:
        incoming_players = [a for a in package.incoming_by_team.get(team_id, []) if isinstance(a, PlayerTradeAsset)]
        for asset in incoming_players:
            src = team_by_id.get(str(asset.source_team_id or "")) or team
            p, _ = find_player_on_team_roster(src, asset.player_id)
            if p is None:
                continue
            ident = getattr(p, "identity", None)
            age = int(getattr(ident, "age", getattr(p, "age", 25)) or 25)
            if age >= 30:
                interest = max(0.12, interest - 0.14)
                reasons.append("Tank mode — not buying rentals at the deadline")
                break

    if (context or {}).get("cpu_ambient_trade") and (context or {}).get("cpu_desperation_trade"):
        # Desperate GMs still care about legality, but accept worse nets.
        if net >= -14:
            interest = max(interest, 0.34)
        elif net >= -20:
            interest = max(interest, 0.28)

    demand = _cpu_demand_ctx(context)
    if demand and str(team_id) == str(demand.get("seller_team_id") or ""):
        # The player has forced the issue — the club sells at a discount rather than
        # carry the distraction. Discount widens as the crisis drags on.
        floor = -(16.0 + 4.0 * _cpu_demand_stage(demand))
        if net >= floor:
            interest = max(interest, CPU_DEMAND_SELLER_INTEREST)
            reasons = [
                r for r in reasons
                if "reluctant to move elite young" not in r.lower() and "too unfavorable" not in r.lower()
            ]

    intent = _cpu_intent_ctx(context)
    if intent:
        if str(team_id) == str(intent.get("buyer_team_id") or ""):
            premium = float(intent.get("premium_value") or 0.0)
            if intent.get("spend_first_ok"):
                # Deadline push / panic: the GM will spend the pick he'd normally protect.
                reasons = [r for r in reasons if "first" not in r.lower() and "premium" not in r.lower()]
            if premium > 0.0 and net >= -(premium + 3.0):
                interest = max(interest, 0.52)
        elif str(team_id) == str(intent.get("seller_team_id") or ""):
            # Lopsided deal: this GM misreads the market and takes a thin return.
            discount = float(intent.get("seller_discount_value") or 0.0)
            if discount > 0.0 and net >= -(discount + 4.0):
                interest = max(interest, 0.52)
            elif intent.get("motivated_seller") and net >= -8.0:
                interest = max(interest, 0.46)

    interest = max(0.0, min(1.0, interest))
    # Draft-floor same-class pick swaps: allow slot moves without premium futures tax.
    if (context or {}).get("draft_day_trade"):
        incoming_assets = package.incoming_by_team.get(team_id, [])
        outgoing_assets = package.outgoing_by_team.get(team_id, [])
        in_picks = [a for a in incoming_assets if isinstance(a, DraftPickTradeAsset)]
        out_picks = [a for a in outgoing_assets if isinstance(a, DraftPickTradeAsset)]
        if in_picks and out_picks and net >= -14:
            interest = max(interest, 0.58)
            reasons = [
                r
                for r in reasons
                if "first-round" not in r.lower()
                and "first round" not in r.lower()
                and "premium" not in r.lower()
                and "lottery" not in r.lower()
            ]
    accept_threshold = 0.52 if window == "contender" else 0.58 if window == "rebuild" else 0.55
    if interest < accept_threshold and not reasons:
        reasons.append("Package does not meet team valuation threshold")

    return interest, reasons


def _user_deal_interest(net: float, outgoing_total: float, scale: float) -> float:
    """Base interest in an offer from the user. Smooth: no cliff at a net of exactly zero."""
    if net >= 12 * scale:
        return 0.85
    if net >= 5 * scale:
        return 0.72
    if net >= 0:
        return USER_INTEREST_EVEN + (0.72 - USER_INTEREST_EVEN) * net / (5 * scale)
    leeway = max(USER_LEEWAY_MIN, USER_LEEWAY_SHARE * max(0.0, outgoing_total))
    light = -net / leeway
    if light <= 1.0:
        return USER_INTEREST_EVEN - (USER_INTEREST_EVEN - USER_INTEREST_EDGE) * light
    if light <= 1.5:
        return USER_INTEREST_EDGE - (USER_INTEREST_EDGE - 0.38) * (light - 1.0) / 0.5
    return 0.38 if net >= -8 * scale else 0.18


def _lineup_delta_for_team(team_id: str, package: TradePackage, team_by_id: Dict[str, Any]) -> Optional[float]:
    """Lineup-strength change for this club from the players in the deal (None if no players move)."""
    try:
        from app.sim_engine.trades.lineup_impact import roster_delta  # noqa: WPS433

        team = team_by_id.get(str(team_id))
        if team is None:
            return None
        out_players, in_players = [], []
        for asset in package.outgoing_by_team.get(team_id, []):
            if isinstance(asset, PlayerTradeAsset):
                p, _ = find_player_on_team_roster(team, asset.player_id)
                if p is not None:
                    out_players.append(p)
        for asset in package.incoming_by_team.get(team_id, []):
            if isinstance(asset, PlayerTradeAsset):
                src = team_by_id.get(str(asset.source_team_id or ""))
                p = None
                if src is not None:
                    p, _ = find_player_on_team_roster(src, asset.player_id)
                if p is None:
                    for tm in team_by_id.values():
                        p, _ = find_player_on_team_roster(tm, asset.player_id)
                        if p is not None:
                            break
                if p is not None:
                    in_players.append(p)
        if not out_players and not in_players:
            return None
        return float(roster_delta(team, add=in_players, remove=out_players))
    except Exception:
        import logging  # noqa: WPS433

        logging.getLogger(__name__).debug("lineup delta failed", exc_info=True)
        return None


def _accept_threshold_for_team(team: Any) -> float:
    window = _team_window(team)
    if window == "contender":
        return 0.52
    if window == "rebuild":
        return 0.58
    return 0.55


def _summarize_team_needs(team: Any) -> Dict[str, Any]:
    needs_model = TeamNeeds()
    needs = getattr(team, "needs", None) or needs_model.evaluate(team)
    labels: List[str] = []
    if float(needs.get("top_line_forward", 0.0)) >= 0.55:
        labels.append("Top-line forward")
    if float(needs.get("top_4_defense", 0.0)) >= 0.55:
        labels.append("Top-4 defense")
    if float(needs.get("goalie", 0.0)) >= 0.55:
        labels.append("Goalie")
    if float(needs.get("depth_forward", 0.0)) >= 0.55:
        labels.append("Depth forward")
    window = _team_window(team)
    shopping: List[str] = []
    values: List[str] = []
    if window == "rebuild":
        values.extend(["Draft picks", "Young prospects", "Cap flexibility"])
        shopping.append("Veteran cap hits")
    elif window == "contender":
        values.extend(["NHL-ready talent", "Playoff experience"])
        shopping.append("Rental upgrades")
    else:
        values.append("Balanced value")
    return {
        "needs": labels,
        "shopping": shopping,
        "values": values,
        "window": window,
    }


def _build_verdict(
    *,
    can_execute: bool,
    accepted: bool,
    blocking: List[str],
    warnings: List[str],
    user_net: float,
) -> str:
    blob = " ".join(blocking + warnings).lower()
    if not can_execute:
        if "cap" in blob or "salary" in blob:
            return "cap_illegal"
        if "roster" in blob and ("maximum" in blob or "exceed" in blob):
            return "roster_illegal"
        if "nmc" in blob or "ntc" in blob or "clause" in blob:
            return "ntc_nmc_conflict"
        if "not found" in blob or "does not own" in blob or "unavailable" in blob:
            return "player_unavailable"
        if "pick" in blob and "own" in blob:
            return "asset_not_owned"
        return "blocked"
    if not accepted:
        if user_net < -10:
            return "trade_value_too_low"
        return "rejected"
    if warnings:
        return "needs_adjustment"
    if abs(user_net) <= 4:
        return "accepted"
    if user_net > 8:
        return "needs_adjustment"
    return "accepted"


def _build_explanation(
    *,
    verdict: str,
    user_team_id: Optional[str],
    partner_id: Optional[str],
    team_by_id: Dict[str, Any],
    user_net: float,
    partner_net: float,
    blocking: List[str],
    ai_reasons_by_team: Dict[str, List[str]],
    value_breakdown: Dict[str, Any],
    team_needs_impact: Dict[str, Any],
) -> str:
    partner = team_by_id.get(str(partner_id or ""))
    partner_name = _team_display(partner, str(partner_id or "Partner"))

    if blocking:
        return blocking[0]
    if verdict == "rejected":
        reasons = ai_reasons_by_team.get(str(partner_id or ""), [])
        if reasons:
            return f"{partner_name} rejects: {reasons[0]}"
        if partner_net < -5:
            return f"{partner_name} would lose too much value in this deal."
        return f"{partner_name} is not interested at the current offer."
    if verdict == "trade_value_too_low":
        return "This is an overpay based on projected surplus value."
    if verdict == "cap_illegal":
        return "One or more teams cannot absorb the cap hit after this trade."
    if verdict == "ntc_nmc_conflict":
        return "A player has a no-trade or no-movement clause blocking the deal."
    if verdict == "needs_adjustment" and user_net > 8:
        return "You are giving up significantly more value than you receive."
    if verdict == "needs_adjustment" and user_net < -8:
        return "This deal improves your roster but may be hard to get approved."
    if verdict == "accepted":
        incoming = (value_breakdown.get(str(user_team_id or ""), {}) or {}).get("incoming") or []
        if incoming:
            names = [str(x.get("name", "")) for x in incoming[:2] if x.get("name")]
            if names:
                return f"Balanced deal — you add {', '.join(names)}."
        return "Both sides receive fair value for their competitive window."
    needs = team_needs_impact.get(str(partner_id or ""), {})
    if needs.get("fills_need"):
        return f"{partner_name} likes the fit but wants more compensation."
    return "Package is structurally valid — review value balance before proposing."


def _suggest_counteroffers(
    package: TradePackage,
    *,
    user_team_id: Optional[str],
    partner_id: Optional[str],
    team_by_id: Dict[str, Any],
    league: Any,
    user_net: float,
    partner_net: float,
    context: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    suggestions: List[Dict[str, Any]] = []
    if not partner_id or not user_team_id:
        return suggestions
    partner = team_by_id.get(str(partner_id))
    if partner is None:
        return suggestions
    window = _team_window(partner)
    # U19: a real counter — the one asset from your org that closes the partner's gap.
    try:
        concrete = _concrete_counter(
            package, user_team_id=str(user_team_id), partner=partner, partner_id=str(partner_id),
            team_by_id=team_by_id, league=league, gap=-partner_net, context=context,
            prefer_picks=window == "rebuild",
        ) if partner_net < -1.0 else None
    except Exception:
        concrete = None
    if concrete is not None:
        suggestions.append(concrete)
    if partner_net < -4 and concrete is None:
        if window == "rebuild":
            suggestions.append({
                "label": "Add a draft pick",
                "explanation": "Rebuilding teams usually want future assets over marginal NHL pieces.",
            })
        else:
            suggestions.append({
                "label": "Sweeten with a higher-value piece",
                "explanation": "Partner net value is negative — add a better asset or retain less salary.",
            })
    if user_net < -6:
        suggestions.append({
            "label": "Ask for an additional pick or prospect",
            "explanation": "You are overpaying relative to incoming value.",
        })
    outgoing = package.outgoing_by_team.get(str(partner_id), [])
    for asset in outgoing:
        if not isinstance(asset, PlayerTradeAsset):
            continue
        p, _ = find_player_on_team_roster(partner, asset.player_id)
        if p is None:
            continue
        ovr_fn = getattr(p, "ovr", None)
        ovr = float(ovr_fn() if callable(ovr_fn) else ovr_fn or 0)
        if ovr <= 1.5:
            ovr *= 99
        if ovr >= 84 and partner_net < 0:
            # U19: this is the player YOU receive — the partner wants a premium for him.
            suggestions.append({
                "label": f"Expect to pay a premium for {player_display_name(p)}",
                "explanation": f"{_team_name_of(partner)} won't move an elite player at market value.",
            })
            break
    return suggestions[:3]


def _team_name_of(team: Any) -> str:
    return str(getattr(team, "abbreviation", None) or getattr(team, "name", None) or "They")


def _concrete_counter(
    package: TradePackage,
    *,
    user_team_id: str,
    partner: Any,
    partner_id: str,
    team_by_id: Dict[str, Any],
    league: Any,
    gap: float,
    context: Optional[Dict[str, Any]],
    prefer_picks: bool,
) -> Optional[Dict[str, Any]]:
    from app.sim_engine.trades.trade_pick_registry import get_team_owned_picks
    from app.sim_engine.trades.trade_value import evaluate_player_asset_value, pick_value_hint

    ctx = context or {}
    user = team_by_id.get(user_team_id)
    if user is None or gap <= 0:
        return None
    in_pkg = {str(getattr(a, "player_id", "") or getattr(a, "pick_id", "")) for a in package.normalized_assets}
    need = gap * 1.3 + 3.0  # package totals have diminishing returns — leave headroom
    cands: List[tuple] = []
    min_year = int(ctx.get("tradeable_draft_year") or ctx.get("draft_year") or 0) or None
    for row in get_team_owned_picks(league, user_team_id, min_year=min_year):
        pid = str(row.get("pick_id") or "")
        if not pid or pid in in_pkg:
            continue
        if min_year and int(row.get("year") or 0) > min_year + 2:
            continue
        v = pick_value_hint(row, league, user, ctx)
        rnd = int(row.get("round") or 7)
        n = {1: "1st", 2: "2nd", 3: "3rd"}.get(rnd, f"{rnd}th")
        cands.append((v, {"type": "pick", "id": pid, "team": user_team_id}, f"your {row.get('year')} {n}-round pick"))
    for attr in ("prospect_pool", "ahl_roster"):
        for p in list(getattr(user, attr, None) or []):
            pid = str(getattr(p, "id", "") or "")
            if not pid or pid in in_pkg:
                continue
            try:
                v = float(evaluate_player_asset_value(p, user, partner, league, context=ctx).get("total", 0.0))
            except Exception:
                continue
            cands.append((v, {"type": "player", "id": pid, "team": user_team_id}, player_display_name(p)))
    fits = [c for c in cands if c[0] >= need]
    if not fits:
        return None
    # Smallest asset that clears the bar; rebuilders lean to picks on near-ties.
    fits.sort(key=lambda c: (c[0] - (2.0 if prefer_picks and c[1]["type"] == "pick" else 0.0)))
    v, asset, label = fits[0]
    return {
        "label": f"Add {label}",
        "explanation": f"{_team_name_of(partner)} is about {gap:.0f} value short. Adding {label} (~{v:.0f}) should get it done.",
        "add_asset": asset,
        "kind": "concrete",
    }


def _team_needs_impact_for_trade(
    package: TradePackage,
    team_id: str,
    team_by_id: Dict[str, Any],
    league: Any,
    *,
    context: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    team = team_by_id.get(team_id)
    if team is None:
        return {"fills_need": False, "weakens": [], "strengthens": []}
    needs = getattr(team, "needs", None) or TeamNeeds().evaluate(team)
    strengthens: List[str] = []
    weakens: List[str] = []
    fills_need = False

    for asset in package.incoming_by_team.get(team_id, []):
        if not isinstance(asset, PlayerTradeAsset):
            if isinstance(asset, DraftPickTradeAsset):
                if _team_window(team) == "rebuild":
                    strengthens.append("Draft capital")
                    fills_need = True
            continue
        src = team_by_id.get(asset.source_team_id)
        if src is None:
            continue
        p, _ = find_player_on_team_roster(src, asset.player_id)
        if p is None:
            continue
        pos = str(getattr(getattr(p, "identity", None), "position", getattr(p, "position", "")) or "")
        pos_u = str(getattr(pos, "value", pos)).upper()
        if pos_u in ("C", "LW", "RW", "W", "F") and float(needs.get("top_line_forward", 0)) >= 0.5:
            strengthens.append("Forward depth")
            fills_need = True
        if pos_u in ("D", "LD", "RD") and float(needs.get("top_4_defense", 0)) >= 0.5:
            strengthens.append("Defense")
            fills_need = True
        if pos_u == "G" and float(needs.get("goalie", 0)) >= 0.5:
            strengthens.append("Goaltending")
            fills_need = True

    for asset in package.outgoing_by_team.get(team_id, []):
        if isinstance(asset, PlayerTradeAsset):
            p, _ = find_player_on_team_roster(team, asset.player_id)
            if p is not None:
                weakens.append(player_display_name(p))

    return {
        "fills_need": fills_need,
        "strengthens": strengthens[:4],
        "weakens": weakens[:4],
        "priority_needs": _summarize_team_needs(team).get("needs") or [],
    }


def package_signature(assets_by_team: Dict[str, List[Dict[str, Any]]]) -> str:
    """Order-free fingerprint of a package (who sends what to whom)."""
    rows = []
    for acq, assets in (assets_by_team or {}).items():
        for a in assets or []:
            if isinstance(a, dict):
                rows.append(f"{acq}<{a.get('team')}:{a.get('id')}")
    return "|".join(sorted(rows))


def evaluate_trade_package(
    assets_by_team: Dict[str, List[Dict[str, Any]]],
    *,
    league: Any,
    team_by_id: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
    user_team_id: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = dict(context or {})
    start_y = draft_year_from_context(ctx, league=league) if ctx else None
    ensure_draft_pick_registry(
        league,
        start_year=start_y if start_y is not None else ctx.get("season_year"),
        years_ahead=4,
    )

    package = normalize_trade_package(assets_by_team, team_by_id=team_by_id)
    rules = validate_trade_rules(
        package,
        league,
        team_by_id,
        context=ctx,
        user_team_id=user_team_id,
    )

    score_for_teams: Dict[str, float] = {}
    value_breakdown: Dict[str, Any] = {}
    interest_level: Dict[str, float] = {}
    rejection_reasons: List[str] = list(rules.get("blocking_reasons") or [])
    warnings: List[str] = list(rules.get("warnings") or [])
    ai_reasons_by_team: Dict[str, List[str]] = {}

    for tid in package.participating_team_ids:
        pb = evaluate_package_value(package, tid, league, team_by_id, context=ctx)
        score_for_teams[tid] = round(float(pb.get("net", 0.0)) + 50.0, 2)
        value_breakdown[tid] = pb
        interest, team_reasons = _ai_interest_for_team(
            tid,
            package,
            team_by_id,
            league,
            context=ctx,
            user_team_id=user_team_id,
            rules_ok=bool(rules.get("ok")),
        )
        interest_level[tid] = round(interest, 3)
        if team_reasons:
            ai_reasons_by_team[tid] = team_reasons

    nets = [float(value_breakdown[t].get("net", 0.0)) for t in package.participating_team_ids if t in value_breakdown]
    fairness_gap = round(max(nets) - min(nets), 2) if len(nets) >= 2 else 0.0

    can_execute = bool(rules.get("ok"))

    # AI acceptance — all non-user teams must meet interest threshold.
    # cap_casualty_trade bypasses AI interest: over-cap teams may need salary relief
    # even when a partner would normally reject the package. Hard validation still applies.
    accepted = can_execute
    # Published draft-floor packages the user is accepting already cleared value
    # checks when generated — re-run must not soft-reject on AI interest.
    if accepted and (ctx or {}).get("user_accepted_draft_floor_offer"):
        accepted = True
    elif accepted and (ctx or {}).get("cap_casualty_trade"):
        accepted = True
    elif accepted and package_signature(assets_by_team) in set((ctx or {}).get("desperate_offer_keys") or ()):
        # The partner made this offer itself (desperation) — rules still applied above.
        accepted = True
    elif accepted and (ctx or {}).get("user_accepted_inbound_offer"):
        # The user is taking a package a CPU club already proposed. Re-checking
        # interest here is what made that GM say no to his own call.
        accepted = True
    elif accepted:
        for tid in package.participating_team_ids:
            if user_team_id and str(tid) == str(user_team_id):
                continue
            team_obj = team_by_id.get(tid)
            threshold = _accept_threshold_for_team(team_obj) if team_obj is not None else 0.55
            if (ctx or {}).get("cpu_ambient_trade"):
                if (ctx or {}).get("cpu_desperation_trade"):
                    # Rare controlled unfairness — lower interest floor, wider gap elsewhere.
                    threshold = min(threshold, CPU_DESPERATION_MIN_INTEREST)
                    if (
                        fairness_gap <= CPU_DESPERATION_FAIRNESS_GAP_MAX
                        and interest_level.get(tid, 0.0) >= CPU_DESPERATION_MIN_INTEREST
                    ):
                        threshold = CPU_DESPERATION_MIN_INTEREST
                else:
                    # Keep a firm floor, but do not let rebuild thresholds (0.58) block
                    # near-fair ambient depth swaps that already pass fairness_gap.
                    threshold = max(0.50, min(0.55, threshold))
                    if (ctx or {}).get("cpu_futures_trade"):
                        threshold = min(threshold, 0.46)
                    if fairness_gap <= CPU_AMBIENT_FAIRNESS_GAP_MAX and interest_level.get(tid, 0.0) >= 0.50:
                        threshold = min(threshold, 0.50)
                demand = _cpu_demand_ctx(ctx)
                if demand and str(tid) == str(demand.get("seller_team_id") or ""):
                    threshold = min(threshold, CPU_DEMAND_SELLER_INTEREST)
                intent = _cpu_intent_ctx(ctx)
                if intent:
                    if str(tid) == str(intent.get("buyer_team_id") or "") and float(intent.get("premium_value") or 0.0) > 0.0:
                        threshold = min(threshold, 0.50)
                    if str(tid) == str(intent.get("seller_team_id") or "") and intent.get("motivated_seller"):
                        threshold = min(threshold, 0.46)
                    if str(tid) == str(intent.get("seller_team_id") or "") and float(intent.get("seller_discount_value") or 0.0) > 0.0:
                        threshold = min(threshold, 0.50)
            elif user_team_id:
                # Rubber banding + league heat: a runaway or fleecing user club finds
                # every GM harder to deal with, and burned clubs hold a grudge. Each GM
                # also has a mood for the day, so re-tuning a package all day doesn't
                # find a magic number.
                try:
                    from app.sim_engine.trades.trade_market_adaptive import gm_daily_mood, rubber_band_accept_bump

                    _day = (ctx or {}).get("calendar_cursor")
                    threshold += rubber_band_accept_bump(league, team_obj, tid, day=_day)
                    threshold += 0.03 * gm_daily_mood(tid, _day)
                    # What the other GMs have learned about this user's trading habits.
                    habit = (ctx or {}).get("user_habit_bump")
                    if habit:
                        more, why = habit(ctx, package, str(tid))
                        threshold += more
                        if more >= 0.02 and why:
                            ai_reasons_by_team.setdefault(tid, []).append(f"They know your habits: {why[0].lower()}{why[1:]}")
                    # Deadline: rivals won't arm the team they're chasing.
                    from app.sim_engine.trades.team_assessment import player_ovr
                    from app.sim_engine.trades.trade_market_adaptive import is_user_rival, league_heat

                    if _deadline_phase(ctx) > 0.35 and is_user_rival(league, tid):
                        arming_user = False
                        for a in package.incoming_by_team.get(str(user_team_id), []):
                            if not isinstance(a, PlayerTradeAsset) or str(a.source_team_id or "") != str(tid):
                                continue
                            p, _ = find_player_on_team_roster(team_obj, a.player_id)
                            if p is not None and player_ovr(p) >= 75:
                                arming_user = True
                                break
                        if arming_user:
                            threshold += 0.06 + 0.06 * league_heat(league, day=_day)
                            ai_reasons_by_team.setdefault(tid, []).append(
                                "Not helping a rival load up at the deadline"
                            )
                except Exception:
                    pass
            if interest_level.get(tid, 0.0) < threshold:
                accepted = False
                tname = _team_display(team_obj, tid)
                for r in ai_reasons_by_team.get(tid, []):
                    msg = f"{tname}: {r}"
                    if msg not in rejection_reasons:
                        rejection_reasons.append(msg)
        their_own_offer = any((ctx or {}).get(k) for k in ("user_accepted_inbound_offer", "user_accepted_draft_floor_offer")) or (
            package_signature(assets_by_team) in set((ctx or {}).get("desperate_offer_keys") or ())
        )
        if accepted and user_team_id and str(user_team_id) in package.participating_team_ids and not their_own_offer:
            # The same common sense CPU clubs use with each other.
            from app.sim_engine.trades.cpu_trade_proposer import _drops_under_floor, cpu_trade_veto

            why = cpu_trade_veto(
                assets_by_team, team_by_id, offseason=bool((ctx or {}).get("offseason_trade")), skip_team_id=str(user_team_id),
            )
            if not why and _drops_under_floor(assets_by_team, team_by_id, league, skip_team_id=str(user_team_id)):
                why = "it would leave the club well under the salary floor"
            if not why:
                why = _more_stars_out_than_in(value_breakdown, str(user_team_id))
            if why:
                accepted = False
                msg = USER_VETO_TEXT.get(why, f"They won't do it: {why}")
                if msg not in rejection_reasons:
                    rejection_reasons.append(msg)
        if accepted and user_team_id and str(user_team_id) in value_breakdown and not (ctx or {}).get("cpu_ambient_trade"):
            # Each club prices the deal its own way, so both can come out a little ahead.
            # This only stops deals that are clearly lopsided in the user's favour.
            u_br = value_breakdown[str(user_team_id)]
            u_net = float(u_br.get("net", 0.0))
            others = [
                float(value_breakdown[t].get("net", 0.0))
                for t in package.participating_team_ids
                if str(t) != str(user_team_id) and t in value_breakdown
            ]
            if others:
                from app.sim_engine.trades.trade_value import fairness_size_scale

                deal_scale = fairness_size_scale(value_breakdown)
                try:
                    from app.sim_engine.trades.trade_market_adaptive import league_heat

                    heat = league_heat(league, day=(ctx or {}).get("calendar_cursor"))
                except Exception:
                    heat = 0.0
                user_gap_max = (USER_GAP_MAX - 8.0 * heat) * deal_scale
                user_gap = u_net - min(others)
                if user_gap > user_gap_max:
                    accepted = False
                    msg = "They see this as lopsided in your favour and won't be fleeced"
                    if msg not in rejection_reasons:
                        rejection_reasons.append(msg)
        if accepted and (ctx or {}).get("cpu_ambient_trade"):
            # The gap is absolute points. Scale the band with the size of the deal
            # so two similar stars can still be swapped, while a package of lesser
            # pieces stays far outside the band.
            from app.sim_engine.trades.trade_value import fairness_size_scale

            deal_scale = fairness_size_scale(value_breakdown)
            # Draft-floor swaps price known slots, so they only need a little more
            # headroom than ambient trades for the sweeteners to land inexactly.
            # Rare desperation mode allows controlled unfairness up to CPU_DESPERATION_FAIRNESS_GAP_MAX.
            if fairness_gap > CPU_AMBIENT_FAIRNESS_GAP_MAX * deal_scale:
                draft_gap_max = (10.0 if (ctx or {}).get("draft_day_trade") else CPU_AMBIENT_FAIRNESS_GAP_MAX) * deal_scale
                if (ctx or {}).get("cpu_desperation_trade"):
                    draft_gap_max = max(draft_gap_max, CPU_DESPERATION_FAIRNESS_GAP_MAX * deal_scale)
                demand = _cpu_demand_ctx(ctx)
                if demand:
                    draft_gap_max = max(
                        draft_gap_max,
                        (CPU_DEMAND_FAIRNESS_GAP_BASE + 3.0 * _cpu_demand_stage(demand)) * deal_scale,
                    )
                intent = _cpu_intent_ctx(ctx)
                if intent:
                    draft_gap_max = max(
                        draft_gap_max,
                        CPU_AMBIENT_FAIRNESS_GAP_MAX * deal_scale
                        + 2.0 * float(intent.get("premium_value") or 0.0)
                        + 2.0 * float(intent.get("seller_discount_value") or 0.0)
                        + (8.0 * deal_scale if intent.get("motivated_seller") else 0.0),
                    )
                if fairness_gap > draft_gap_max:
                    accepted = False
                    msg = f"Ambient CPU trade fairness gap too wide ({fairness_gap} > {draft_gap_max})"
                    if msg not in rejection_reasons:
                        rejection_reasons.append(msg)

    if can_execute and not accepted and not rejection_reasons:
        rejection_reasons.append("One or more teams would reject this package based on value and team direction")

    partner_id = next(
        (tid for tid in package.participating_team_ids if not user_team_id or str(tid) != str(user_team_id)),
        None,
    )
    user_breakdown = value_breakdown.get(str(user_team_id or ""), {}) if user_team_id else {}
    partner_breakdown = value_breakdown.get(str(partner_id or ""), {}) if partner_id else {}
    user_net = float(user_breakdown.get("net", 0.0))
    partner_net = float(partner_breakdown.get("net", 0.0))
    user_in = float(user_breakdown.get("incoming_total", 0.0))
    user_out = float(user_breakdown.get("outgoing_total", 0.0))
    partner_in = float(partner_breakdown.get("incoming_total", 0.0))
    partner_out = float(partner_breakdown.get("outgoing_total", 0.0))

    if partner_id:
        p_incoming = partner_breakdown.get("incoming") or []
        if _is_severe_overpay(partner_net, p_incoming):
            lock_tokens = (
                "rebuilding team will not move",
                "non-contender heavily protects",
                "likely lottery first requires",
            )
            rejection_reasons = [r for r in rejection_reasons if not any(t in r.lower() for t in lock_tokens)]

    team_needs_impact: Dict[str, Any] = {}
    for tid in package.participating_team_ids:
        team_needs_impact[tid] = _team_needs_impact_for_trade(
            package, tid, team_by_id, league, context=ctx
        )

    verdict = _build_verdict(
        can_execute=can_execute,
        accepted=accepted,
        blocking=rejection_reasons,
        warnings=warnings,
        user_net=user_net,
    )
    explanation = _build_explanation(
        verdict=verdict,
        user_team_id=user_team_id,
        partner_id=partner_id,
        team_by_id=team_by_id,
        user_net=user_net,
        partner_net=partner_net,
        blocking=rejection_reasons,
        ai_reasons_by_team=ai_reasons_by_team,
        value_breakdown=value_breakdown,
        team_needs_impact=team_needs_impact,
    )
    counteroffers = _suggest_counteroffers(
        package,
        user_team_id=user_team_id,
        partner_id=partner_id,
        team_by_id=team_by_id,
        league=league,
        user_net=user_net,
        partner_net=partner_net,
        context=ctx,
    )

    scouting_confidence = 1.0
    if user_team_id and partner_id:
        partner_incoming = package.incoming_by_team.get(str(user_team_id), [])
        unknown_count = 0
        total_players = 0
        for asset in partner_incoming:
            if not isinstance(asset, PlayerTradeAsset):
                continue
            total_players += 1
            src = team_by_id.get(asset.source_team_id)
            if src is None:
                unknown_count += 1
                continue
            p, _ = find_player_on_team_roster(src, asset.player_id)
            if p is None:
                unknown_count += 1
        if total_players > 0:
            scouting_confidence = round(max(0.35, 1.0 - (unknown_count / total_players) * 0.45), 2)

    asset_breakdown = {
        "user": {
            "incoming": user_breakdown.get("incoming") or [],
            "outgoing": user_breakdown.get("outgoing") or [],
            "incoming_total": user_in,
            "outgoing_total": user_out,
            "net": user_net,
        },
        "partner": {
            "incoming": partner_breakdown.get("incoming") or [],
            "outgoing": partner_breakdown.get("outgoing") or [],
            "incoming_total": partner_in,
            "outgoing_total": partner_out,
            "net": partner_net,
        },
    }

    immersion: Dict[str, Any] = {}
    if partner_id:
        partner_team = team_by_id.get(str(partner_id))
        if partner_team is not None:
            p_needs = _summarize_team_needs(partner_team)
            immersion["partner_needs"] = p_needs.get("needs") or []
            immersion["partner_values"] = p_needs.get("values") or []
            immersion["partner_window"] = p_needs.get("window")
            immersion["market_temperature"] = (
                "Hot" if float(ctx.get("deadline_phase", 0.0)) > 0.5 else "Warm" if float(ctx.get("deadline_phase", 0.0)) > 0.25 else "Cool"
            )

    normalized_assets = {
        tid: [
            {
                "type": a.type,
                "id": getattr(a, "player_id", None) or getattr(a, "pick_id", None),
                "team": a.source_team_id,
                "retained": getattr(a, "retained_pct", 0),
            }
            for a in package.incoming_by_team.get(tid, [])
        ]
        for tid in package.participating_team_ids
    }

    return {
        "accepted": accepted,
        "can_execute": can_execute,
        "verdict": verdict,
        "score": round((user_net + 50.0), 2),
        "user_value": round(user_in, 2),
        "opposing_value": round(partner_in, 2),
        "value_delta": round(user_net, 2),
        "participating_teams": list(package.participating_team_ids),
        "score_for_teams": score_for_teams,
        "fairness_gap": fairness_gap,
        "interest_level": interest_level,
        "rejection_reasons": rejection_reasons,
        "warnings": warnings,
        "cap_impact": rules.get("cap_impact") or {},
        "roster_impact": rules.get("roster_impact") or {},
        "contract_slot_impact": rules.get("contract_slot_impact") or {},
        "team_needs_impact": team_needs_impact,
        "clause_impact": rules.get("clause_impact") or {},
        "value_breakdown": value_breakdown,
        "asset_breakdown": asset_breakdown,
        "scouting_confidence": scouting_confidence,
        "explanation": explanation,
        "suggested_counteroffers": counteroffers,
        "counteroffer": counteroffers[0] if counteroffers else None,
        "immersion": immersion,
        "normalized_assets": normalized_assets,
        "_package": package,
        "_rules": rules,
    }
