"""
Trade finder — builds offers around one user-chosen asset and keeps only the
ones the partner GM would actually accept.

Two directions:
  * ``sell``: the user shops their own player/pick; each CPU club returns the
    best package it can afford to give back.
  * ``buy``:  the user targets a CPU player/pick; we assemble the cheapest
    packages from the user's organization that clear the partner's price.

Candidates are sized with the same trade-value function the evaluator uses, then
every surviving candidate is run through ``evaluate_trade_package`` so a result
here means "this exact offer is accepted right now", not a heuristic guess.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

from services.franchise_paths import ensure_simengine_path

ensure_simengine_path()

from app.sim_engine.trades.trade_evaluator import evaluate_trade_package  # noqa: E402
from app.sim_engine.trades.trade_pick_registry import serialize_team_picks  # noqa: E402
from app.sim_engine.trades.trade_value import (  # noqa: E402
    effective_package_total,
    evaluate_pick_asset_value,
    evaluate_player_asset_value,
)
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)


def _eff(assets) -> float:
    """Package value the evaluator uses (diminishing returns on extra pieces)."""
    return effective_package_total(
        [a["value"] for a in assets],
        kinds=["pick" if a.get("type") == "pick" else "player" for a in assets],
    )

MAX_POOL = 22  # per side, by value — keeps combo enumeration cheap
MAX_COMBO_SIZE = 4
MAX_EVALS = 60  # full evaluator runs per request
# The evaluator accepts balanced deals (it even refuses ones lopsided in your favour), so the
# finder aims at fair value instead of building a CPU win into every offer. Measured on the
# test save: the same number of offers were accepted at 104% as at 94%.
SELL_MARGIN = 1.03  # return up to ~103% of what the partner receives
SELL_VALUE_FLOOR = 0.93  # and at least 93% — lighter is a lowball no real GM would phone in
BUY_PREMIUM = 0.98  # start asking at fair price; only escalate if nobody bites
BUY_ESCALATION = (BUY_PREMIUM, 1.03, 1.09, 1.16)
NHL_ROSTER_MAX = 23


def _nhl_room(team: Any, league: Any = None) -> int:
    """Open active-roster spots, counted the way trade validation counts them (IR/LTIR
    excluded). len(roster) disagreed with the rules, so packages that 'fit' here were
    rejected with 'Trade would exceed active roster maximum'."""
    try:
        from app.sim_engine.economy.cap_engine import calculate_team_cap_snapshot

        active = int(calculate_team_cap_snapshot(team, league=league).get("activeRosterCount"))
        return NHL_ROSTER_MAX - active
    except Exception:
        return NHL_ROSTER_MAX - len(list(getattr(team, "roster", None) or []))


def _nhl_count(assets) -> int:
    return sum(1 for a in assets if a.get("type") == "player" and a.get("level") == "NHL")


#: Payroll room the user's owner allows this search, and each player's pay ($M real dollars).
_OWNER: Dict[str, Any] = {"room": float("inf"), "pay": {}}


def _owner_adds(assets) -> float:
    return sum(_OWNER["pay"].get(str(a.get("id")), 0.0) for a in assets if a.get("type") == "player" and a.get("level") == "NHL")


def _note_pay(p: Any, ctx: Dict[str, Any]) -> None:
    from services.gm_powers import _real_dollars

    if ctx.get("session") is not None:
        _OWNER["pay"][str(getattr(p, "id", "") or "")] = _real_dollars(p, ctx["session"])


def _roster_fits(user_room: int, partner_room: int, user_gives, partner_gives, user_flex: int = 0, partner_flex: int = 0) -> bool:
    """Both clubs can get back to the NHL roster maximum after the swap — counting the
    depth players each can send to the AHL as same-day corresponding moves."""
    if _owner_adds(partner_gives) - _owner_adds(user_gives) > _OWNER["room"]:
        return False  # the owner would block it
    out_n, in_n = _nhl_count(user_gives), _nhl_count(partner_gives)
    return user_room + user_flex + out_n - in_n >= 0 and partner_room + partner_flex + in_n - out_n >= 0


def _flex(team: Any) -> int:
    try:
        from app.sim_engine.trades.roster_balance import demotion_capacity

        return int(demotion_capacity(team))
    except Exception:
        return 0


def _send_down_names(team: Any, room: int, gives, gets) -> List[str]:
    """Players the club would assign to the AHL to make room for this package."""
    need = _nhl_count(gets) - _nhl_count(gives) - room
    if need <= 0:
        return []
    try:
        from app.sim_engine.trades.roster_balance import send_down_candidates

        leaving = [a["id"] for a in gives if a.get("type") == "player"]
        return [
            str(getattr(getattr(p, "identity", None), "name", None) or getattr(p, "name", "") or "?")
            for p in send_down_candidates(team, leaving_ids=leaving, count=need)
        ]
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Cap feasibility — mirrors cap_engine.can_trade_cap_fit so packages that the
# rules engine would reject for cap are never sent to the evaluator. Before
# this, every candidate was sized on value + roster spots only, and a capped-out
# partner with a good value ratio burned the whole 48-eval budget on
# "Trade would exceed usable cap space".
# ---------------------------------------------------------------------------

MAX_RETAIN_PCT = 50
_RETENTION_LEAGUE: Dict[str, Any] = {}  # league for the current request (Board retention rules)


def _season_label_from_ctx(ctx: Dict[str, Any]) -> Optional[str]:
    y = ctx.get("season_year")
    try:
        return f"{int(y)}-{(int(y) + 1) % 100:02d}" if y else None
    except Exception:
        return None


def _cap_hit(p: Any) -> float:
    try:
        from app.sim_engine.economy.cap_engine import player_cap_hit_millions

        return float(player_cap_hit_millions(p) or 0.0)
    except Exception:
        return 0.0


def _contract_aav(p: Any) -> float:
    """The salary on the deal, even when the cap charge is $0 (ELC / league-minimum deals)."""
    c = getattr(p, "contract", None)
    for key in ("aav_m", "cap_hit_m", "salary_m"):
        v = c.get(key) if isinstance(c, dict) else getattr(c, key, None)
        try:
            f = float(v or 0)
        except (TypeError, ValueError):
            f = 0.0
        if f > 0:
            return f / 1_000_000.0 if f > 250 else f
    return 0.0


def _trade_cap_hit(p: Any, ctx: Dict[str, Any]) -> float:
    """Cap charge the trade engine uses: AHL-assigned players only carry their bury residual."""
    if getattr(p, "in_minors", False) or getattr(p, "is_buried", False) or getattr(p, "buried", False):
        try:
            from app.sim_engine.economy.cap_engine import buried_cap_hit_millions

            return float(buried_cap_hit_millions(p, season_start_year=int(ctx.get("season_year") or 0) or None))
        except Exception:
            return 0.0
    return _cap_hit(p)


def _cap_budget(team: Any, ctx: Dict[str, Any]) -> float:
    """Largest *full-season* net cap increase (incoming − outgoing, $M) this team can
    absorb in a trade right now. Same three paths as can_trade_cap_fit: usable
    space (prorated in-season), in-season accrual before the late deadline, and
    LTIR effective limit."""
    try:
        from app.sim_engine.economy.cap_engine import can_trade_cap_fit

        chk = can_trade_cap_fit(
            team, [], [], league=ctx.get("league"),
            calendar_cursor=int(ctx.get("calendar_cursor", 0) or 0),
            regular_season_last_index=int(ctx.get("regular_season_last_index", 192) or 192),
            deadline_phase=float(ctx.get("deadline_phase", 0.0) or 0.0),
            season_label=_season_label_from_ctx(ctx),
        )
    except Exception:
        return float("inf")  # unknown → let the evaluator decide
    snap = chk.get("snapshot") or {}
    pf = max(0.05, float(chk.get("prorationFactor", 1.0) or 1.0))
    usable = float(snap.get("usableCapSpace", 0.0) or 0.0)
    best = usable / pf
    # Full-season cap hits must also stay under the upper limit (same as the rules engine).
    upper = float(snap.get("upperLimit", 0.0) or 0.0)
    if upper > 0:
        best = min(best, upper - float(snap.get("totalCapHit", 0.0) or 0.0))
    if float(snap.get("ltirPool", 0.0) or 0.0) > 0.001:
        eff = float(snap.get("effectiveCapLimit", snap.get("upperLimit", 0.0)) or 0.0)
        best = max(best, eff - float(snap.get("totalCapHit", 0.0) or 0.0) + 0.02)
    # An over-cap club can still make deals that shed salary (net ≤ 0).
    return max(0.0, best)


def _cap_m(assets) -> float:
    return sum(float(a.get("cap_m") or 0.0) for a in assets if a.get("type") == "player")


def _plan_cap(
    user_budget: float,
    partner_budget: float,
    user_gives: List[Dict[str, Any]],
    partner_gives: List[Dict[str, Any]],
    *,
    retain_on: Optional[Dict[str, Any]] = None,
    retain_allowed: bool = False,
) -> Optional[int]:
    """Return the retention % (0 when none needed) on ``retain_on`` (a user-sent
    player) that makes both sides cap-legal, or None if no legal structure exists."""
    out_u, in_u = _cap_m(user_gives), _cap_m(partner_gives)
    # partner: receives user_gives, sends partner_gives
    partner_net = out_u - in_u
    user_net = in_u - out_u
    if partner_net <= partner_budget + 0.005 and user_net <= user_budget + 0.005:
        return 0
    if not (retain_allowed and retain_on is not None):
        return None
    hit = float(retain_on.get("cap_m") or 0.0)
    if hit <= 0:
        return None
    need = partner_net - partner_budget
    if need <= 0:
        # Partner fits. If the buyer does not, retention has to sit on a player
        # the buyer is acquiring — this helper only prices the seller's outgoing piece.
        return None
    cap_pct = MAX_RETAIN_PCT
    try:
        from app.sim_engine.economy.cap_engine import max_retention_pct

        cap_pct = int(max_retention_pct(_RETENTION_LEAGUE.get("league")))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    pct = int(min(cap_pct, ((need / hit) * 100.0 // 5 + 1) * 5))
    if hit * pct / 100.0 + 0.005 < need:
        return None
    if user_net + hit * pct / 100.0 > user_budget + 0.005:
        return None
    return pct


def _buyer_retention_pct(
    user_budget: float,
    partner_budget: float,
    user_gives: List[Dict[str, Any]],
    partner_gives: List[Dict[str, Any]],
) -> Optional[Tuple[str, int]]:
    """Retention the selling club keeps on one outgoing player so the buyer fits."""
    user_net = _cap_m(partner_gives) - _cap_m(user_gives)
    if user_net <= user_budget + 0.005:
        return None
    players = [a for a in partner_gives if a.get("type") == "player" and float(a.get("cap_m") or 0) > 0]
    if not players:
        return None
    target = max(players, key=lambda a: float(a.get("cap_m") or 0))
    hit = float(target.get("cap_m") or 0)
    need_cut = user_net - user_budget
    if need_cut <= 0 or hit <= 0:
        return None
    cap_pct = MAX_RETAIN_PCT
    try:
        from app.sim_engine.economy.cap_engine import max_retention_pct

        cap_pct = int(max_retention_pct(_RETENTION_LEAGUE.get("league")))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    pct = int(min(cap_pct, ((need_cut / hit) * 100.0 // 5 + 1) * 5))
    if hit * pct / 100.0 + 0.005 < need_cut:
        return None
    partner_net = _cap_m(user_gives) - _cap_m(partner_gives) + hit * pct / 100.0
    if partner_net > partner_budget + 0.005:
        return None
    return str(target.get("id") or ""), pct


def _clause_timing(player: Any) -> Dict[str, Any]:
    """Active clause plus the year Spotrac says it kicks in. Empty when unprotected."""
    try:
        from services.contract_economy import clause_timing_fields

        timing = clause_timing_fields(player)
    except Exception:
        return {}
    display = str(timing.get("clause_display") or "")
    if not display or display == "None":
        return {}
    return {
        "clause": timing.get("clause") or "None",
        "clause_display": display,
        "clause_kicks_in_year": timing.get("clause_kicks_in_year"),
    }


def _clause_blocked(player: Any) -> bool:
    """Full NMC/NTC only. A modified list can still move to the teams on it."""
    c = getattr(player, "contract", None)
    if isinstance(c, dict):
        mode = str(c.get("ntc_mode") or "").upper()
        kind = str(c.get("clause_type") or "").upper()
        if mode in ("MODIFIED", "MNTC", "M-NTC") or kind in ("M-NTC", "MNTC") or int(c.get("modified_no_trade_teams") or 0) > 0:
            return bool(c.get("no_move_clause") or c.get("nmc"))
        return bool(c.get("no_move_clause") or c.get("nmc") or c.get("no_trade_clause") or c.get("ntc"))
    if c is None:
        return False
    clauses = getattr(c, "clauses", None)
    if clauses is not None:
        mntc_n = int(getattr(clauses, "modifiedNoTradeTeams", 0) or 0)
        nested = str(getattr(clauses, "clause_type", "") or "").upper()
        mode = str(getattr(c, "ntc_mode", "") or "").upper()
        if mntc_n > 0 or nested in ("M-NTC", "MNTC") or mode in ("MODIFIED", "MNTC", "M-NTC"):
            return bool(getattr(clauses, "noMoveClause", False))
        return bool(getattr(clauses, "noMoveClause", False) or getattr(clauses, "noTradeClause", False))
    mntc_n = int(getattr(c, "modified_no_trade_teams", 0) or 0)
    if mntc_n > 0 or str(getattr(c, "ntc_mode", "") or "").upper() in ("MODIFIED", "MNTC", "M-NTC"):
        return bool(getattr(c, "no_move_clause", False) or getattr(c, "nmc", False))
    return bool(getattr(c, "no_move_clause", False) or getattr(c, "no_trade_clause", False))


def _clause_consent_allows(player: Any, source_tid: str, acquiring: Any, ctx: Dict[str, Any]) -> bool:
    """The player agreed to waive for this move (``acquiring`` None = any destination)."""
    try:
        from app.sim_engine.trades.clause_consent import consent_allows, lookup_consent

        pid = str(getattr(player, "id", "") or "")
        dest = str(getattr(acquiring, "team_id", None) or getattr(acquiring, "id", "") or "") if acquiring is not None else ""
        entry = lookup_consent(ctx.get("ntc_waivers") or {}, pid, dest or None)
        if not isinstance(entry, dict) or not entry.get("accepted"):
            return False
        if not dest:
            src = str(entry.get("source_team_id") or "")
            window = ctx.get("clause_window_key")
            return (not src or src == str(source_tid)) and (
                not window or not entry.get("window_key") or str(entry["window_key"]) == str(window)
            )
        return consent_allows(entry, dest, window_key=ctx.get("clause_window_key"), source_team_id=str(source_tid))
    except Exception:
        return False


def _clause_stops(player: Any, source_tid: str, acquiring: Any, ctx: Dict[str, Any]) -> bool:
    if not (_clause_blocked(player) or (acquiring is not None and _mntc_blocks_destination(player, acquiring))):
        return False
    return not _clause_consent_allows(player, source_tid, acquiring, ctx)


def _mntc_blocks_destination(player: Any, acquiring: Any) -> bool:
    """True when a modified list does not include the club that would receive him."""
    c = getattr(player, "contract", None)
    if c is None:
        return False
    if isinstance(c, dict):
        mode = str(c.get("ntc_mode") or "").upper()
        kind = str(c.get("clause_type") or "").upper()
        modified = mode in ("MODIFIED", "MNTC", "M-NTC") or kind in ("M-NTC", "MNTC") or int(c.get("modified_no_trade_teams") or 0) > 0
        if c.get("nmc") or c.get("no_move_clause"):
            return False
        approved = list(c.get("approved_trade_teams") or c.get("ntc_teams") or c.get("approved_trade_team_ids") or [])
    else:
        mode = str(getattr(c, "ntc_mode", "") or "").upper()
        modified = mode in ("MODIFIED", "MNTC", "M-NTC") or int(getattr(c, "modified_no_trade_teams", 0) or 0) > 0
        approved = list(getattr(c, "approved_trade_teams", None) or getattr(c, "ntc_teams", None) or [])
    if not modified:
        return False
    if not approved:
        return True
    keys = {str(a).upper() for a in approved if a}
    dests = []
    for attr in ("team_id", "id", "abbreviation", "abbr", "code"):
        raw = getattr(acquiring, attr, None)
        if raw:
            dests.append(str(raw).upper())
    return not any(d in keys for d in dests)


def _player_label(p: Any) -> Dict[str, Any]:
    ident = getattr(p, "identity", None)
    name = str(getattr(ident, "name", None) or getattr(p, "name", "") or "?")
    pos = getattr(ident, "position", None) if ident else getattr(p, "position", "")
    age = getattr(ident, "age", None) if ident else getattr(p, "age", None)
    out = {"name": name, "pos": str(getattr(pos, "value", pos) or ""), "age": age}
    try:
        from services.contract_economy import _contract_years_remaining

        yrs = int(_contract_years_remaining(p) or 0)
        if yrs > 0:
            out["years"] = yrs
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from app.sim_engine.economy.player_value import player_ovr_display, player_potential_display

        ovr = player_ovr_display(p)
        out["ovr"] = int(round(ovr))
        out["pot"] = int(round(max(ovr, player_potential_display(p, ovr_display=ovr))))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from app.sim_engine.generation.player_headshots import ensure_player_headshot, headshot_fields_from_player

        ensure_player_headshot(p)
        out["headshot"] = headshot_fields_from_player(p)
        nhl_id = getattr(p, "nhl_id", None) or getattr(p, "nhl_player_id", None)
        if nhl_id:
            out["headshot"]["nhl_id"] = nhl_id
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return out


_STAT_KEYS = ("gp", "g", "a", "pts", "war", "sv_pct", "gaa", "cfPct", "xgfPct", "plusMinus")


def enrich_offer_stats(session: Any, offers: List[Dict[str, Any]]) -> None:
    """Attach each player's current-season line (GP/G/A/P/WAR, goalie SV%/GAA,
    CF%/xGF%) so offer cards can show what the player is actually doing.
    Read-only on the stats ledger."""
    try:
        from services.franchise_sim import _compact_season_stats_for_player
    except Exception:
        return
    cache: Dict[str, Dict[str, Any]] = {}
    for o in offers or []:
        for side in ("user_gives", "user_gets"):
            for a in list(o.get(side) or []):
                if a.get("type") != "player":
                    continue
                pid = str(a.get("id") or "")
                if not pid:
                    continue
                if pid not in cache:
                    try:
                        cache[pid] = dict(_compact_season_stats_for_player(session, pid) or {})
                    except Exception:
                        cache[pid] = {}
                line = cache[pid]
                for k in _STAT_KEYS:
                    if line.get(k) is not None:
                        a[k] = line[k]


def _org_players(team: Any) -> List[Tuple[Any, str]]:
    """NHL, AHL and unsigned draft rights. Rights were missing, so every package the
    finder built was roster players + picks — the 'same model' trade every time."""
    out: List[Tuple[Any, str]] = []
    seen: set = set()
    for attr, level in (("roster", "NHL"), ("ahl_roster", "AHL"), ("prospect_pool", "Prospect")):
        for p in list(getattr(team, attr, None) or []):
            if getattr(p, "retired", False):
                continue
            pid = str(getattr(p, "id", "") or "")
            if pid and pid in seen:
                continue
            seen.add(pid)
            out.append((p, level))
    return out


def _find_player(team: Any, player_id: str) -> Optional[Tuple[Any, str]]:
    for p, level in _org_players(team):
        if str(getattr(p, "id", "") or "") == str(player_id):
            return p, level
    return None


def _team_picks(league: Any, team_id: str, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    min_year = int(ctx.get("tradeable_draft_year") or ctx.get("draft_year") or ctx.get("season_year") or 0)
    try:
        rows = serialize_team_picks(league, str(team_id), min_year=min_year or None)
        if min_year:
            # NHL rule: only the next three drafts are tradeable.
            rows = [r for r in rows if int(r.get("year") or 0) <= int(min_year) + 2]
        return rows
    except Exception:
        return []


def _value_player(p: Any, source: Any, acquiring: Any, league: Any, ctx: Dict[str, Any]) -> float:
    try:
        return float(evaluate_player_asset_value(p, source, acquiring, league, context=ctx).get("total") or 0.0)
    except Exception:
        return 0.0


def _value_pick(row: Dict[str, Any], source: Any, acquiring: Any, league: Any, ctx: Dict[str, Any]) -> float:
    try:
        return float(evaluate_pick_asset_value(row, acquiring, source, league, context=ctx).get("total") or 0.0)
    except Exception:
        return 0.0


def _pool(
    team: Any,
    team_id: str,
    acquiring: Any,
    league: Any,
    ctx: Dict[str, Any],
    *,
    exclude: set,
    include_ahl: bool = True,
    max_value: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Tradeable assets of ``team`` valued as ``acquiring`` would see them.

    ``max_value`` drops assets that could never fit the deal, so the top-N cut
    keeps usable pieces instead of stars far above the budget.
    """
    return _cut_pool(
        _pool_items(team, team_id, acquiring, league, ctx, exclude=exclude, include_ahl=include_ahl),
        max_value,
    )


def _pool_items(
    team: Any,
    team_id: str,
    acquiring: Any,
    league: Any,
    ctx: Dict[str, Any],
    *,
    exclude: set,
    include_ahl: bool = True,
) -> List[Dict[str, Any]]:
    """Every tradeable asset of ``team``, valued but not yet cut to a pool."""
    items: List[Dict[str, Any]] = []
    for p, level in _org_players(team):
        pid = str(getattr(p, "id", "") or "")
        if not pid or pid in exclude or _clause_stops(p, team_id, acquiring, ctx):
            continue
        if level in ("AHL", "Prospect") and not include_ahl:
            continue
        v = _value_player(p, team, acquiring, league, ctx)
        if v <= 1.0:
            continue
        label = _player_label(p)
        _note_pay(p, ctx)
        clause = _clause_timing(p)
        items.append({
            "type": "player",
            "id": pid,
            "team": team_id,
            "value": round(v, 2),
            "level": level,
            "cap_m": round(_trade_cap_hit(p, ctx), 3),
            "cap_full_m": round(_cap_hit(p), 3),
            "aav_m": round(_contract_aav(p), 3),
            **label,
            **clause,
        })
    for row in _team_picks(league, team_id, ctx):
        pick_id = str(row.get("pick_id") or "")
        if not pick_id or pick_id in exclude:
            continue
        v = _value_pick(row, team, acquiring, league, ctx)
        if v <= 1.0:
            continue
        items.append({
            "type": "pick",
            "id": pick_id,
            "team": team_id,
            "value": round(v, 2),
            "name": str(row.get("display") or pick_id),
            "year": row.get("year"),
            "round": row.get("round"),
            "original_team_id": row.get("original_team_id"),
        })
    return items


def _revalue(
    assets: List[Dict[str, Any]], team: Any, team_id: str, acquiring: Any, league: Any, ctx: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """The same assets priced for a different club, without the ones it can't receive."""
    pick_rows = None
    out: List[Dict[str, Any]] = []
    for a in assets:
        if a.get("type") == "pick":
            if pick_rows is None:
                pick_rows = {str(r.get("pick_id")): r for r in _team_picks(league, team_id, ctx)}
            row = pick_rows.get(str(a["id"]))
            v = _value_pick(row, team, acquiring, league, ctx) if row else 0.0
        else:
            found = _find_player(team, a["id"])
            if not found or _clause_stops(found[0], team_id, acquiring, ctx):
                continue
            v = _value_player(found[0], team, acquiring, league, ctx)
        if v > 1.0:
            out.append({**a, "value": round(v, 2)})
    return out


def _cut_pool(items: List[Dict[str, Any]], max_value: Optional[float] = None) -> List[Dict[str, Any]]:
    items = list(items)
    if max_value is not None:
        items = [a for a in items if a["value"] <= max_value]
    items.sort(key=lambda a: a["value"], reverse=True)
    # Quotas per asset kind so prospects and picks survive the cut next to roster players —
    # a pure top-N by value was all NHL depth + 1st/2nd-rounders, which is why every package
    # looked the same.
    quotas = {"NHL": 8, "AHL": 5, "Prospect": 4, "pick": 6}
    taken: Dict[str, int] = {}
    out: List[Dict[str, Any]] = []
    for a in items:
        kind = a["type"] if a["type"] == "pick" else a.get("level", "NHL")
        if taken.get(kind, 0) >= quotas.get(kind, 6):
            continue
        taken[kind] = taken.get(kind, 0) + 1
        out.append(a)
    return out[:MAX_POOL]


# ---- package shape rules: real GMs send 1–2 real pieces, not a pile of throw-ins
def _package_ok(combo, ref_value: float, *, lowball: bool = False) -> bool:
    """Reject filler-stuffed packages.

    A piece worth under ~10% (2-piece) / 16% (3+) of the deal is a throw-in nobody
    phones about; 3-piece returns need a real asset, 4-piece only for big ones; and
    never more than one late-round (R4+) pick in a package.
    """
    n = len(combo)
    if n <= 1:
        return True
    late = sum(1 for a in combo if a.get("type") == "pick" and int(a.get("round") or 9) >= 4)
    if late >= 2:
        return False
    if lowball:
        return True
    vals = [float(a.get("value") or 0.0) for a in combo]
    if min(vals) < max(1.5, (0.10 if n == 2 else 0.16) * ref_value):
        return False
    if n >= 3 and ref_value < 15:
        return False
    if n >= 4 and ref_value < 60:
        return False
    return True


SIZE_PENALTY = {1: 0.0, 2: 0.035, 3: 0.10, 4: 0.19}


def _need_groups(team: Any, league: Any, ctx: Dict[str, Any]) -> set:
    """Position groups (C/W/D/G) where this club's top end is below league average."""
    try:
        from app.sim_engine.trades.trade_value import _pos_group

        slots = {"C": 3, "W": 6, "D": 4, "G": 1}

        def top_avg(t: Any, grp: str) -> float:
            vals = []
            for p in list(getattr(t, "roster", None) or []):
                lab = _player_label_lite(p)
                if _pos_group(lab[0]) == grp:
                    vals.append(lab[1])
            vals = sorted(vals, reverse=True)[: slots[grp]]
            return sum(vals) / len(vals) if vals else 0.0

        teams = list((ctx.get("team_by_id") or {}).values())
        out = set()
        for grp in slots:
            avg = sum(top_avg(t, grp) for t in teams) / max(1, len(teams))
            if top_avg(team, grp) < avg - 1.0:
                out.add(grp)
        return out
    except Exception:
        return set()


def _player_label_lite(p: Any) -> Tuple[str, float]:
    ident = getattr(p, "identity", None)
    pos = getattr(ident, "position", None) if ident else getattr(p, "position", "")
    pos = str(getattr(pos, "value", pos) or "")
    try:
        from app.sim_engine.economy.player_value import player_ovr_display

        return pos, float(player_ovr_display(p))
    except Exception:
        return pos, float(getattr(p, "overall", 0) or 0)


NEED_LABELS = {"C": "centre", "W": "winger", "D": "defence", "G": "goalie"}


def _fills_need(combo, need_groups: set) -> Optional[str]:
    if not need_groups:
        return None
    try:
        from app.sim_engine.trades.trade_value import _pos_group
    except Exception:
        return None
    for a in combo:
        if a.get("type") == "player" and a.get("level") == "NHL":
            g = _pos_group(str(a.get("pos") or ""))
            if g in need_groups:
                return NEED_LABELS.get(g, g)
    return None


def _combos(pool: List[Dict[str, Any]], max_size: int):
    cap = min(max_size, MAX_COMBO_SIZE)
    for size in range(1, cap + 1):
        for combo in combinations(pool, size):
            yield combo


def _combo_shape_score(combo: List[Dict[str, Any]], *, anchor_type: str) -> int:
    """Prefer mixed packages (players + picks) over repetitive pick-only swaps."""
    n_players = sum(1 for a in combo if a.get("type") == "player")
    n_picks = sum(1 for a in combo if a.get("type") == "pick")
    score = n_players * 12 + n_picks * 5 + len(combo) * 2
    if n_players >= 1 and n_picks >= 1:
        score += 28
    if n_players >= 2:
        score += 16
    if n_picks >= 2:
        score += 8
    if anchor_type == "pick":
        if n_players >= 1:
            score += 40
        else:
            score -= 35
    if anchor_type == "player" and n_players == 0 and n_picks >= 2:
        score -= 12
    return score


def _payload_asset(a: Dict[str, Any]) -> Dict[str, Any]:
    out = {"type": a["type"], "id": a["id"], "team": a["team"]}
    if a["type"] == "player":
        out["retained"] = int(a.get("retained") or 0)
    return out


def _public_asset(a: Dict[str, Any]) -> Dict[str, Any]:
    keep = ("type", "id", "team", "value", "name", "pos", "age", "ovr", "pot", "level", "year", "round", "original_team_id", "cap_m", "cap_full_m", "aav_m", "retained", "clause", "clause_display", "clause_kicks_in_year", "years", "headshot", "gp", "g", "a", "pts", "war", "sv_pct", "gaa", "cfPct", "xgfPct", "plusMinus")
    out = {k: a[k] for k in keep if k in a}
    if isinstance(a.get("headshot"), dict):
        out.update(a["headshot"])
    return out


_SLOT_CACHE: Dict[str, int] = {}  # contract slots used per team for the current request

_ILLEGAL_REASON_RE = None


def _is_illegal_reason(text: str) -> bool:
    """Rule failures (not GM value calls): these trades are impossible, so the finder
    must not list them as near misses."""
    global _ILLEGAL_REASON_RE
    if _ILLEGAL_REASON_RE is None:
        import re as _re

        _ILLEGAL_REASON_RE = _re.compile(
            r"contract slot|contract limit|roster maximum|maximum roster|usable cap|cap space|"
            r"salary cap|over the cap|cap limit|no nhl goalies|does not own|not found|already resolved|"
            r"no-trade|no-movement|clause",
            _re.I,
        )
    return bool(_ILLEGAL_REASON_RE.search(str(text or "")))


def _slot_block(
    user_tid: str,
    partner_tid: str,
    user_gives: List[Dict[str, Any]],
    partner_gives: List[Dict[str, Any]],
    ctx: Dict[str, Any],
) -> Optional[str]:
    """Pre-check of the 50-contract limit (same counter as the rules engine)."""
    try:
        from app.sim_engine.economy.cap_engine import (
            CONTRACT_SLOTS_LIMIT,
            _player_has_active_contract,
            count_team_contract_slots,
        )
    except Exception:
        return None
    tb = ctx.get("team_by_id") or {}

    def spc_count(assets) -> int:
        n = 0
        for a in assets:
            if a.get("type") != "player":
                continue
            team = tb.get(str(a.get("team")))
            found = _find_player(team, a.get("id")) if team is not None else None
            if found and _player_has_active_contract(found[0]):
                n += 1
        return n

    u_out, p_out = spc_count(user_gives), spc_count(partner_gives)
    for tid, gives_n, gets_n in ((user_tid, u_out, p_out), (partner_tid, p_out, u_out)):
        if gets_n <= gives_n:
            continue
        used = _SLOT_CACHE.get(str(tid))
        if used is None:
            team = tb.get(str(tid))
            if team is None:
                continue
            used = int(count_team_contract_slots(team))
            _SLOT_CACHE[str(tid)] = used
        after = used - gives_n + gets_n
        if after > CONTRACT_SLOTS_LIMIT:
            who = "Your club" if str(tid) == str(user_tid) else _team_name(tb, str(tid))
            return f"{who} would exceed the 50-contract limit ({after}/{CONTRACT_SLOTS_LIMIT})"
    return None


def _evaluate(
    user_tid: str,
    partner_tid: str,
    user_gives: List[Dict[str, Any]],
    partner_gives: List[Dict[str, Any]],
    ctx: Dict[str, Any],
) -> Dict[str, Any]:
    slot_reason = _slot_block(user_tid, partner_tid, user_gives, partner_gives, ctx)
    if slot_reason:
        # Impossible on contract count — never spend an evaluator run or list it.
        return {"accepted": False, "can_execute": False, "rejection_reasons": [slot_reason], "_illegal": True}
    assets_by_team = {
        partner_tid: [_payload_asset(a) for a in user_gives],
        user_tid: [_payload_asset(a) for a in partner_gives],
    }
    try:
        result = evaluate_trade_package(
            assets_by_team,
            league=ctx["league"],
            team_by_id=ctx["team_by_id"],
            context=ctx,
            user_team_id=user_tid,
        )
    except Exception as exc:  # malformed / stale asset — treat as rejected
        return {"accepted": False, "rejection_reasons": [str(exc)]}
    try:
        from services.trade_service import apply_user_cap_guard

        if apply_user_cap_guard(result, ctx):
            result["_illegal"] = True
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if not result.get("can_execute", True):
        result["_illegal"] = True
    return result


def _offer_row(
    partner: Any,
    partner_tid: str,
    user_gives: List[Dict[str, Any]],
    partner_gives: List[Dict[str, Any]],
    result: Dict[str, Any],
) -> Dict[str, Any]:
    interest = (result.get("interest_level") or {}).get(partner_tid)
    return {
        "partner_team_id": partner_tid,
        "partner_name": str(getattr(partner, "name", "") or partner_tid),
        "user_gives": [_public_asset(a) for a in user_gives],
        "user_gets": [_public_asset(a) for a in partner_gives],
        "user_gives_value": round(_eff(user_gives), 1),
        "user_gets_value": round(_eff(partner_gives), 1),
        "interest": round(float(interest), 3) if interest is not None else None,
        "verdict": result.get("verdict"),
        "fairness_gap": result.get("fairness_gap"),
    }


PER_PARTNER_TRIES = 3


def _user_can_retain(team: Any, player: Any, ctx: Dict[str, Any]) -> bool:
    """Cheap pre-check of the retention rules (max 3 slots, contract term left)."""
    try:
        from app.sim_engine.trades.trade_rules import _contract_years_for_retention, _retained_slots_used

        from app.sim_engine.economy.cap_engine import max_retained_slots

        if _retained_slots_used(team, _season_label_from_ctx(ctx)) >= max_retained_slots(ctx.get("league")):
            return False
        return _contract_years_for_retention(player) >= 1
    except Exception:
        return True  # rules engine will make the final call


def _team_name(team_by_id: Dict[str, Any], tid: str) -> str:
    t = team_by_id.get(str(tid))
    if t is None:
        return str(tid)
    city = str(getattr(t, "city", "") or "")
    name = str(getattr(t, "name", "") or "")
    return (f"{city} {name}".strip() if city and city not in name else name) or str(tid)


def _clean_reasons(result: Dict[str, Any], team_by_id: Dict[str, Any]) -> List[str]:
    """Rejection reasons with team ids swapped for names, de-duplicated."""
    import re as _re

    out: List[str] = []
    for r in (result.get("rejection_reasons") or []):
        txt = str(r)
        m = _re.match(r"^(\w+): (.*)$", txt)
        if m and m.group(1) in team_by_id:
            txt = f"{_team_name(team_by_id, m.group(1))}: {m.group(2)}"
        if txt not in out:
            out.append(txt)
    return out[:2]


ARCHETYPE_LABELS = {
    "hockey": "Hockey trade",
    "young_roster": "Young roster piece",
    "veteran": "Veteran help",
    "star_for_star": "Roster swap",
    "youth": "Youth movement",
    "prospects": "Prospect rights",
    "futures": "Futures package",
    "blockbuster": "Mixed package",
    "single": "One-for-one",
    "picks": "Draft capital",
    "depth_dump": "Depth + picks",
}

# What a club leads with, by where it is headed. A rebuilding club pays in
# futures; a contender pays in roster help.
DIRECTION_ORDERS = {
    "rebuild": ["futures", "prospects", "picks", "young_roster", "youth", "single", "blockbuster", "hockey", "star_for_star", "veteran"],
    "contend": ["veteran", "hockey", "star_for_star", "single", "blockbuster", "youth", "young_roster", "picks", "futures", "prospects"],
    "middle": ["hockey", "young_roster", "youth", "single", "star_for_star", "blockbuster", "futures", "prospects", "veteran", "picks"],
}


def _direction_bucket(league: Any, team: Any, tid: str) -> str:
    raw = ""
    try:
        prof = (getattr(league, "cpu_franchise_profiles", None) or {}).get(str(tid)) or {}
        raw = str(prof.get("team_direction") or prof.get("competitive_window") or "")
    except Exception:
        raw = ""
    raw = (raw or str(getattr(team, "_cpu_direction_state", "") or "")).upper()
    if any(k in raw for k in ("REBUILD", "RETOOL", "TANK", "SELL")):
        return "rebuild"
    if any(k in raw for k in ("CONTEND", "CUP", "WIN_NOW", "WIN-NOW", "PLAYOFF", "BUY")):
        return "contend"
    return "middle"


def _archetype_order(league: Any, team: Any, tid: str, rng: Any, lead: int = 0) -> List[str]:
    """Direction-led order, with the first few shuffled so two searches differ."""
    order = list(DIRECTION_ORDERS[_direction_bucket(league, team, tid)])
    if lead:
        r = int(lead) % len(order)
        order = order[r:] + order[:r]
    if rng is not None:
        head = order[:4]
        rng.shuffle(head)
        order = head + order[4:]
    return order


def _archetype(combo) -> str:
    """Name the shape of a package so finder results aren't all one template."""
    total = _eff(combo) or 1.0
    nhl = [a for a in combo if a.get("type") == "player" and a.get("level") == "NHL"]
    kids = [a for a in combo if a.get("type") == "player" and a.get("level") != "NHL"]
    picks = [a for a in combo if a.get("type") == "pick"]
    if len(combo) == 1:
        if picks:
            return "picks"
        return "single" if nhl else "prospects"
    if not nhl and not kids:
        return "picks"
    if not nhl:
        return "futures" if picks else "prospects"
    top = max(nhl, key=lambda a: a["value"])
    share = top["value"] / total
    if len(nhl) >= 2 and share < 0.7:
        return "star_for_star"
    if share >= 0.55 and top["value"] >= max(a["value"] for a in combo) - 1e-9:
        age = top.get("age") or 27
        if age <= 24:
            return "young_roster"
        if age >= 30:
            return "veteran"
        return "hockey"
    if len(nhl) == 1 and not kids and len(picks) >= 2:
        return "depth_dump"  # low-end NHLer + a pile of picks — the old default
    if kids:
        return "youth" if len(picks) <= 1 else "blockbuster"
    return "blockbuster"


def _pick_by_archetype(
    ranked: List[Tuple[float, List[Dict[str, Any]]]],
    *,
    order: List[str],
    limit: int,
    anchor_type: str,
    rng: Any = None,
) -> List[List[Dict[str, Any]]]:
    """One package per archetype first, then fill; ``depth_dump`` only as a last resort.

    Each archetype keeps its top few packages and the order inside is shuffled, so the
    same club doesn't offer the identical combo every time it is asked.
    """
    best: Dict[str, List[List[Dict[str, Any]]]] = {}
    for _key, combo in ranked:
        arch = _archetype(combo)
        if anchor_type == "pick" and not any(a.get("type") == "player" for a in combo):
            continue
        bucket = best.setdefault(arch, [])
        if len(bucket) < 4:
            bucket.append(combo)
    if rng is not None:
        for bucket in best.values():
            rng.shuffle(bucket)
    out: List[List[Dict[str, Any]]] = []
    seen: set = set()
    used_ids: Dict[str, int] = {}

    def _add(combo) -> bool:
        key = tuple(sorted((a.get("type"), a.get("id")) for a in combo))
        if key in seen:
            return False
        # Don't let one partner asset headline every offer.
        if any(used_ids.get(a["id"], 0) >= 1 for a in combo):
            return False
        seen.add(key)
        for a in combo:
            used_ids[a["id"]] = used_ids.get(a["id"], 0) + 1
        out.append(combo)
        return True

    for rnd in range(2):
        for arch in order:
            if len(out) >= limit:
                return out
            bucket = best.get(arch) or []
            if len(bucket) > rnd:
                _add(bucket[rnd])
    for combo in best.get("depth_dump") or []:
        if len(out) >= limit:
            break
        _add(combo)
    return out


def _sell_candidates(
    offered_value: float,
    pool: List[Dict[str, Any]],
    fits,
    *,
    anchor_type: str = "player",
    order: Optional[List[str]] = None,
    rng: Any = None,
    margin: float = SELL_MARGIN,
    floor_ratio: float = SELL_VALUE_FLOOR,
    need_groups: Optional[set] = None,
) -> List[List[Dict[str, Any]]]:
    """Return packages of different archetypes (hockey trade, youth, futures, swap...).

    Packages must carry real value (>= SELL_VALUE_FLOOR of the asset). Within an archetype
    the package closest to the partner's budget wins, with a little jitter so repeat searches
    don't always surface the same deal. A lowball search passes a lower floor on purpose.
    """
    budget = offered_value * margin
    lowball = floor_ratio < SELL_VALUE_FLOOR - 1e-9
    ranked: List[Tuple[float, List[Dict[str, Any]]]] = []
    for combo in _combos(pool, MAX_COMBO_SIZE):
        total = _eff(combo)
        # One clean piece may come in a touch under the band: a one-for-one at 82%
        # reads as a hockey trade, the same value in four bits reads as junk.
        floor = offered_value * (floor_ratio - (0.03 if len(combo) == 1 else 0.015 if len(combo) == 2 else 0.0))
        if total > budget or total < floor:
            continue
        if not _package_ok(combo, offered_value, lowball=lowball) or not fits(combo):
            continue
        # No "four depth pieces for a star": a good asset brings back a real piece.
        # A lowball (floor well under the normal band) is allowed to come back light.
        if (
            floor_ratio >= SELL_VALUE_FLOOR - 1e-9
            and offered_value >= 18
            and max(a["value"] for a in combo) < 0.35 * offered_value
        ):
            continue
        key = total / max(1.0, budget) + (rng.uniform(0.0, 0.06) if rng is not None else 0.0)
        # Fewer, better pieces beat piles.
        key -= SIZE_PENALTY.get(len(combo), 0.3)
        if _fills_need(combo, need_groups or set()):
            key += 0.06
        ranked.append((key, list(combo)))
    ranked.sort(key=lambda t: t[0], reverse=True)
    order = order or list(DIRECTION_ORDERS["middle"])
    return _pick_by_archetype(ranked, order=order, limit=5, anchor_type=anchor_type, rng=rng)


def _buy_candidates(
    price: float, pool: List[Dict[str, Any]], fits, rng: Any = None, premium: float = BUY_PREMIUM
) -> List[List[Dict[str, Any]]]:
    """Cheapest user package of each archetype that clears the partner's price."""
    need = price * premium
    ranked: List[Tuple[float, List[Dict[str, Any]]]] = []
    for combo in _combos(pool, MAX_COMBO_SIZE):
        total = _eff(combo)
        if total < need or total > need * 1.45:
            continue
        if not _package_ok(combo, price) or not fits(combo):
            continue
        key = -(total / max(1.0, need)) + (rng.uniform(0.0, 0.05) if rng is not None else 0.0)
        key -= SIZE_PENALTY.get(len(combo), 0.3)
        ranked.append((key, list(combo)))
    if not ranked:  # only an overpay clears it — still no junk piles
        for combo in _combos(pool, MAX_COMBO_SIZE):
            total = _eff(combo)
            if total >= need and _package_ok(combo, price, lowball=len(combo) <= 2) and fits(combo):
                ranked.append((-(total / max(1.0, need)) - SIZE_PENALTY.get(len(combo), 0.3), list(combo)))
    ranked.sort(key=lambda t: t[0], reverse=True)
    order = ["hockey", "youth", "futures", "prospects", "young_roster", "star_for_star", "single", "blockbuster", "veteran", "picks"]
    if rng is not None:
        head = order[:5]
        rng.shuffle(head)
        order = head + order[5:]
    return _pick_by_archetype(ranked, order=order, limit=5, anchor_type="player", rng=rng)


# ---- deals where both clubs move more than one thing -------------------------------
# The canvass above only ever builds "your asset for a package" (or a package for theirs),
# so every result was 1-for-N. These add a second piece to the anchor's side.
STRUCT_EXTRAS = 8  # secondary pieces considered next to the anchor
STRUCT_MAX_EVALS = 85  # the wider search needs a few more evaluator runs
STRUCT_FAR_POOL = 10  # pieces considered on the far side of the bigger shapes


def _shape(gives, gets) -> str:
    """Deal shape used to balance the list. Pick-only returns count as their own shape."""
    if len(gives) == 1 and gets and all(a.get("type") == "pick" for a in gets):
        return "picks"
    return f"{min(3, len(gives))}-{min(3, len(gets))}"


def _struct_label(gives, gets) -> str:
    n_give, n_get = len(gives), len(gets)
    if n_get == 1:
        return "Trade up" if n_give == 2 else "Quantity for quality"
    if n_give == 1:
        return "Trade down"
    if n_give == n_get:
        return f"{n_give}-for-{n_get} swap"
    return f"{n_give}-for-{n_get} deal"


def _asset_kind(a: Dict[str, Any]) -> str:
    return "pick" if a.get("type") == "pick" else ("NHL" if a.get("level") == "NHL" else "kid")


def _extra_pieces(items: List[Dict[str, Any]], anchor_value: float, protected: set) -> List[Dict[str, Any]]:
    """Secondary pieces that can ride along with the anchor: a mix of kinds, never a
    core player or top prospect, and never worth more than about half the anchor."""
    lo, hi = max(1.5, 0.10 * anchor_value), 0.55 * anchor_value
    usable = [a for a in items if lo <= a["value"] <= hi and str(a["id"]) not in protected]
    usable.sort(key=lambda a: a["value"], reverse=True)
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for a in usable:
        by_kind.setdefault(_asset_kind(a), []).append(a)
    out: List[Dict[str, Any]] = []
    while len(out) < STRUCT_EXTRAS and any(by_kind.values()):
        for rows in by_kind.values():
            if rows and len(out) < STRUCT_EXTRAS:
                # Alternate big and small so the pieces don't all cost the same.
                out.append(rows.pop(0 if len(out) % 2 == 0 else len(rows) // 2))
    return out


def _wash(extras, far) -> bool:
    """True when both sides include near-identical pieces that cancel out."""
    for x in extras:
        for y in far:
            if _asset_kind(x) != _asset_kind(y):
                continue
            if x.get("type") == "pick" and x.get("round") == y.get("round"):
                return True
            if abs(x["value"] - y["value"]) <= 0.15 * max(x["value"], y["value"]) and x.get("pos") == y.get("pos"):
                return True
    return False


def _structured_candidates(
    anchor: Dict[str, Any],
    extras: List[Dict[str, Any]],
    far_pool: List[Dict[str, Any]],
    fits,
    *,
    lo: float,
    hi: float,
    rng: Any,
    need_groups: Optional[set] = None,
    keep: int = 2,
) -> List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """(anchor side, far side) packages where the anchor travels with 1-2 extra pieces.

    ``lo``/``hi`` bound far-side value as a share of anchor-side value.
    """
    base = float(anchor.get("value") or 0.0)
    if base <= 4.0 or not extras:
        return []
    far_small = sorted(far_pool, key=lambda a: abs(a["value"] - base))[: STRUCT_FAR_POOL // 2]
    far_small += [a for a in _extra_pieces(far_pool, base, set()) if a not in far_small][: STRUCT_FAR_POOL - len(far_small)]
    found: Dict[str, List[Tuple[float, List[Dict[str, Any]], List[Dict[str, Any]]]]] = {}
    for n_extra, far_sizes in ((1, (1, 2, 3)), (2, (1, 2))):
        for extra in combinations(extras, n_extra):
            near = [anchor, *extra]
            near_total = _eff(near)
            if sum(1 for a in near if a.get("type") == "pick" and int(a.get("round") or 9) >= 4) >= 2:
                continue
            for n_far in far_sizes:
                pool = far_small if n_extra + n_far >= 4 else far_pool
                for far in combinations(pool, n_far):
                    ratio = _eff(far) / max(1.0, near_total)
                    if ratio < lo or ratio > hi:
                        continue
                    if not any(a.get("type") == "player" for a in far) and not any(a.get("type") == "player" for a in near):
                        continue
                    top = max(a["value"] for a in far)
                    # Paying extra has to land someone clearly better than the anchor.
                    if n_far == 1 and top < 1.12 * base:
                        continue
                    if top < 0.55 * base or not _package_ok(far, base) or _wash(near, far):
                        continue
                    if not fits(near, list(far)):
                        continue
                    key = -abs(1.0 - ratio) + rng.uniform(0.0, 0.08)
                    if _fills_need(far, need_groups or set()):
                        key += 0.05
                    found.setdefault(_shape(near, far), []).append((key, near, list(far)))
    out: List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    for rows in found.values():
        rows.sort(key=lambda t: t[0], reverse=True)
        used: set = set()
        taken = 0
        for _key, near, far in rows:
            ids = {a["id"] for a in near[1:]} | {a["id"] for a in far}
            if ids & used:
                continue
            used |= ids
            out.append((near, far))
            taken += 1
            if taken >= keep:
                break
    return out


DESPERATE_CHANCE = 0.035  # per asset, per 3-day window (a true "can't refuse" deal is rare)
DESPERATE_GLOBAL_GAP_DAYS = 12  # at most one new desperate deal in the finder every ~2 weeks
DESPERATE_TTL_DAYS = 3


def _draft_live(session: Any) -> bool:
    state = getattr(session, "draft_state", None) or {}
    if not isinstance(state, dict):
        return False
    return bool(state.get("draft_started")) and not bool(state.get("draft_completed") or getattr(session, "draft_completed", False))


def _untouchable_ids(team: Any) -> set:
    """The three best NHLers are not sweeteners. There is no separate untouchable flag."""
    roster = [(p, _player_label(p).get("ovr") or 0) for p in list(getattr(team, "roster", None) or []) if not getattr(p, "retired", False)]
    roster.sort(key=lambda t: -float(t[1] or 0))
    return {str(getattr(p, "id", "") or "") for p, _o in roster[:3] if getattr(p, "id", None)}


def _top_prospect_ids(team: Any) -> set:
    kids = list(getattr(team, "prospect_pool", None) or []) + list(getattr(team, "ahl_roster", None) or [])
    ranked = []
    for p in kids:
        if getattr(p, "retired", False):
            continue
        try:
            pot = float(_player_label(p).get("pot") or 0)
        except Exception:
            pot = 0.0
        ranked.append((pot, str(getattr(p, "id", "") or "")))
    ranked.sort(reverse=True)
    return {pid for _pot, pid in ranked[:3] if pid}


def _sweetener_blocked(
    asset: Dict[str, Any],
    *,
    untouchable: set,
    top_prospects: set,
    allow_first: bool,
    acquired_round: Optional[int],
    fair_best_round: Optional[int],
) -> bool:
    aid = str(asset.get("id") or "")
    if aid in untouchable or aid in top_prospects:
        return True
    if asset.get("type") != "pick":
        return False
    try:
        rnd = int(asset.get("round") or 9)
    except (TypeError, ValueError):
        rnd = 9
    if rnd <= 1 and not allow_first:
        return True
    # Adding a better round on top of the fair package is a round upgrade, not a sweetener.
    if fair_best_round is not None and rnd < int(fair_best_round):
        return True
    if acquired_round is not None and rnd <= int(acquired_round) - 1:
        return True
    return False


def _raw(assets: List[Dict[str, Any]]) -> float:
    """Sticker value. The consolidated package total hides a round upgrade inside the headline cap."""
    return sum(float(a.get("value") or 0.0) for a in assets)


def _pick_sweetener(
    fair: List[Dict[str, Any]],
    pool: List[Dict[str, Any]],
    *,
    received: float,
    severity: float,
    untouchable: set,
    top_prospects: set,
    allow_first: bool,
    acquired_round: Optional[int],
    gap: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Smallest surplus piece whose sticker value covers ``gap`` and stays inside the cap."""
    from services.desperation import overpay_ceiling, premium_pct

    fair_raw = _raw(fair)
    ceiling = overpay_ceiling(received, severity)
    if gap is None:
        gap = float(received) * premium_pct(severity)
    gap = float(gap)
    if fair_raw + gap > ceiling + 0.5:
        return None
    fair_rounds = [int(a.get("round") or 9) for a in fair if a.get("type") == "pick"]
    fair_best = min(fair_rounds) if fair_rounds else None
    fitting = []
    for asset in pool:
        if _sweetener_blocked(
            asset,
            untouchable=untouchable,
            top_prospects=top_prospects,
            allow_first=allow_first,
            acquired_round=acquired_round,
            fair_best_round=fair_best,
        ):
            continue
        val = float(asset.get("value") or 0.0)
        if val + 1e-6 < gap:
            continue
        if fair_raw + val > ceiling + 0.5:
            continue
        fitting.append((val, asset))
    if not fitting:
        return None
    fitting.sort(key=lambda t: t[0])
    return fitting[0][1]


def _commit_desperate(
    session: Any,
    ctx: Dict[str, Any],
    *,
    partner: Any,
    tid: str,
    user_tid: str,
    user_team: Any,
    user_gives: List[Dict[str, Any]],
    user_gets: List[Dict[str, Any]],
    need: Dict[str, Any],
    reason: str,
    ttl_days: int,
    cursor: int,
) -> Optional[Dict[str, Any]]:
    from services.desperation import package_sane, public_desperation
    from app.sim_engine.trades.trade_evaluator import package_signature

    kind = str(need.get("kind") or "")
    sev = float(need.get("severity") or 0.0)
    if kind == "CAP_CRISIS":
        # They receive cap relief. The payment is the sweetener, priced against the
        # fair dump cost stored on the package as _relief.
        relief = float(need.get("_relief") or 0.0)
        paid = _raw([a for a in user_gets if str(a.get("id")) != str(need.get("_dump_id") or "")])
        if not package_sane(paid, relief, sev):
            return None
    else:
        got = _raw(user_gives) or _eff(user_gives)
        if not package_sane(_raw(user_gets), got, sev):
            return None
    league = ctx["league"]
    user_room = _nhl_room(user_team, league)
    abt = {
        tid: [_payload_asset(a) for a in user_gives],
        user_tid: [_payload_asset(a) for a in user_gets],
    }
    sig = package_signature(abt)
    store = dict(getattr(session, "_desperate_offers", None) or {})
    store = {k: v for k, v in store.items() if int(v or 0) >= cursor}
    store[sig] = cursor + max(1, int(ttl_days))
    session._desperate_offers = store
    ctx2 = dict(ctx)
    ctx2["desperate_offer_keys"] = set(ctx.get("desperate_offer_keys") or ()) | {sig}
    result = _evaluate(user_tid, tid, user_gives, user_gets, ctx2)
    if not result.get("accepted"):
        store.pop(sig, None)
        session._desperate_offers = store
        return None
    row = _offer_row(partner, tid, user_gives, user_gets, result)
    row["send_downs"] = _send_down_names(user_team, user_room, user_gives, user_gets)
    row["desperate"] = True
    row["archetype"] = "Desperate offer"
    row["desperate_note"] = reason
    row["desperation"] = public_desperation(need, reason)
    try:
        session._last_desperate_finder_day = cursor
    except Exception:
        pass
    return row


def _price_sell_need(
    session: Any,
    ctx: Dict[str, Any],
    *,
    partner: Any,
    tid: str,
    user_tid: str,
    user_team: Any,
    anchor_base: Dict[str, Any],
    received: float,
    need: Dict[str, Any],
    fit: Dict[str, Any],
    exclude: set,
    ttl_days: int,
    cursor: int,
) -> Optional[Dict[str, Any]]:
    """Fair package for the asset, then one surplus sweetener that covers the premium."""
    from services.desperation import compose_reason, premium_pct

    if received <= 4.0:
        return None
    league = ctx["league"]
    sev = float(need.get("severity") or 0.0)
    user_room, user_flex = _nhl_room(user_team, league), _flex(user_team)
    user_budget = _cap_budget(user_team, ctx)
    partner_room, partner_flex = _nhl_room(partner, league), _flex(partner)
    partner_budget = _cap_budget(partner, ctx)
    give_side = [dict(anchor_base, value=round(received, 2), retained=0)]
    pool = _pool(partner, tid, user_team, league, ctx, exclude=exclude, max_value=received * SELL_MARGIN)

    def fits(combo, ur=user_room, pr=partner_room, ub=user_budget, pb=partner_budget, pf=partner_flex):
        if not _roster_fits(ur, pr, give_side, combo, user_flex, pf):
            return False
        return _plan_cap(ub, pb, give_side, list(combo)) is not None

    cands = _sell_candidates(received, pool, fits, anchor_type=str(anchor_base.get("type") or "player"))
    if not cands:
        return None
    gap = received * premium_pct(sev)
    ceiling = received * (1.0 + premium_pct(sev))
    usable = [c for c in cands if _raw(c) + gap <= ceiling + 0.5]
    if not usable:
        return None
    fair = min(usable, key=lambda c: abs(_raw(c) - received * SELL_MARGIN))
    allow_first = sev >= 0.85 and bool(fit.get("premium_piece")) and anchor_base.get("type") == "player"
    acquired_round = int(anchor_base["round"]) if anchor_base.get("type") == "pick" and anchor_base.get("round") else None
    room = max(0.0, received * (1.0 + premium_pct(sev)) - _raw(fair))
    sweet_pool = _pool(
        partner, tid, user_team, league, ctx,
        exclude=exclude | {str(a.get("id")) for a in fair},
        max_value=max(room * 1.35, received * premium_pct(sev)),
    )
    sweet = _pick_sweetener(
        fair, sweet_pool, received=received, severity=sev,
        untouchable=_untouchable_ids(partner), top_prospects=_top_prospect_ids(partner),
        allow_first=allow_first, acquired_round=acquired_round,
    )
    if sweet is None:
        return None
    user_gets = list(fair) + [sweet]
    gain = fit.get("lineup_gain")
    role = fit.get("role") or "lineup"
    extra = f"your {anchor_base.get('name') or 'player'} becomes their {role} (+{float(gain):.1f} lineup)"
    reason = compose_reason(need, extra=extra)
    return _commit_desperate(
        session, ctx, partner=partner, tid=tid, user_tid=user_tid, user_team=user_team,
        user_gives=give_side, user_gets=user_gets, need=need, reason=reason,
        ttl_days=ttl_days, cursor=cursor,
    )


def _price_cap_dump(
    session: Any,
    ctx: Dict[str, Any],
    *,
    partner: Any,
    tid: str,
    user_tid: str,
    user_team: Any,
    anchor_base: Dict[str, Any],
    dump_value: float,
    need: Dict[str, Any],
    fit: Dict[str, Any],
    exclude: set,
    ttl_days: int,
    cursor: int,
) -> Optional[Dict[str, Any]]:
    """User receives the contract plus the smallest sweetener that covers the dump."""
    from services.desperation import compose_reason, overpay_ceiling, premium_pct

    if dump_value > 6.0:
        return None
    relief = max(6.0, abs(min(0.0, float(dump_value))))
    sev = float(need.get("severity") or 0.0)
    ceiling = overpay_ceiling(relief, sev)
    hit = float(fit.get("cap_m") or 0.0)
    league = ctx["league"]
    if _cap_budget(user_team, ctx) + 0.05 < hit:
        return None
    user_room, partner_room = _nhl_room(user_team, league), _nhl_room(partner, league)
    user_flex, partner_flex = _flex(user_team), _flex(partner)
    user_budget, partner_budget = _cap_budget(user_team, ctx), _cap_budget(partner, ctx)
    player = dict(anchor_base, value=round(dump_value, 2), retained=0)
    pool = _pool(
        partner, tid, user_team, league, ctx,
        exclude=exclude | {str(anchor_base.get("id") or "")},
        max_value=ceiling + 0.5,
    )
    fitting = []
    blocked_untouch = _untouchable_ids(partner)
    blocked_kids = _top_prospect_ids(partner)
    for asset in pool:
        if _sweetener_blocked(
            asset, untouchable=blocked_untouch, top_prospects=blocked_kids,
            allow_first=False, acquired_round=None, fair_best_round=None,
        ):
            continue
        val = float(asset.get("value") or 0.0)
        if val + 1e-6 < relief or val > ceiling + 0.5:
            continue
        gets = [player, asset]
        if not _roster_fits(user_room, partner_room, [], gets, user_flex, partner_flex):
            continue
        if _plan_cap(user_budget, partner_budget, [], gets) is None:
            continue
        fitting.append((val, asset))
    if not fitting:
        return None
    fitting.sort(key=lambda t: t[0])
    sweet = fitting[0][1]
    priced = dict(need)
    priced["_relief"] = relief
    priced["_dump_id"] = str(anchor_base.get("id") or "")
    cap = float(fit.get("cap_m") or 0.0)
    extra = f"they'll attach {sweet.get('name') or 'a pick'} to move {anchor_base.get('name') or 'the contract'} (${cap:.1f}M)"
    reason = compose_reason(need, extra=extra)
    return _commit_desperate(
        session, ctx, partner=partner, tid=tid, user_tid=user_tid, user_team=user_team,
        user_gives=[], user_gets=[player, sweet], need=priced, reason=reason,
        ttl_days=ttl_days, cursor=cursor,
    )


def _price_draft_climb(
    session: Any,
    ctx: Dict[str, Any],
    *,
    partner: Any,
    tid: str,
    user_tid: str,
    user_team: Any,
    anchor_base: Dict[str, Any],
    anchor_value: Any,
    need: Dict[str, Any],
    exclude: set,
    ttl_days: int,
    cursor: int,
) -> Optional[Dict[str, Any]]:
    """Pick-for-pick only. A whole-round jump has to clear the draft value chart."""
    from services.desperation import compose_reason, package_sane, whole_round_upgrade_allowed

    cpu_pick_id = str(need.get("cpu_pick_id") or "")
    if not cpu_pick_id or cpu_pick_id in exclude:
        return None
    sev = float(need.get("severity") or 0.0)
    if not whole_round_upgrade_allowed(
        cpu_round=need.get("cpu_round"),
        user_round=anchor_base.get("round") or need.get("user_round"),
        cpu_slot=need.get("cpu_slot"),
        user_slot=need.get("user_slot"),
        severity=sev,
    ):
        return None
    league = ctx["league"]
    cpu_row = next((r for r in _team_picks(league, tid, ctx) if str(r.get("pick_id")) == cpu_pick_id), None)
    if cpu_row is None:
        return None
    received = float(anchor_value(partner) or 0.0)
    cpu_val = _value_pick(cpu_row, partner, user_team, league, ctx)
    if received <= 1.0 or cpu_val <= 1.0:
        return None
    from services.desperation import overpay_ceiling

    # Their pick is already a richer round than the need can pay for. Do not
    # paper over that by adding more — a 1st for a 2nd has to stand on the chart.
    if cpu_val > overpay_ceiling(received, sev) + 0.5:
        return None
    user_pick = dict(anchor_base, value=round(received, 2))
    cpu_asset = {
        "type": "pick",
        "id": cpu_pick_id,
        "team": tid,
        "value": round(cpu_val, 2),
        "name": str(cpu_row.get("display") or cpu_pick_id),
        "year": cpu_row.get("year"),
        "round": cpu_row.get("round"),
        "original_team_id": cpu_row.get("original_team_id"),
    }
    package = [cpu_asset]
    short = received - cpu_val
    if short > 0.5:
        pool = _pool(
            partner, tid, user_team, league, ctx,
            exclude=exclude | {cpu_pick_id},
            max_value=max(short * 1.35, 1.0),
        )
        sweet = _pick_sweetener(
            package, pool, received=received, severity=sev, gap=short,
            untouchable=_untouchable_ids(partner), top_prospects=_top_prospect_ids(partner),
            allow_first=False,
            acquired_round=int(anchor_base.get("round") or need.get("user_round") or 7),
        )
        if sweet is None:
            return None
        package = [cpu_asset, sweet]
    if not package_sane(_raw(package), received, sev):
        return None
    if _raw(package) + 0.5 < received:
        return None
    reason = compose_reason(need, extra=f"for {need.get('prospect_name') or 'their guy'}")
    return _commit_desperate(
        session, ctx, partner=partner, tid=tid, user_tid=user_tid, user_team=user_team,
        user_gives=[user_pick], user_gets=package, need=need, reason=reason,
        ttl_days=ttl_days, cursor=cursor,
    )


def _desperate_offer(
    session: Any,
    ctx: Dict[str, Any],
    *,
    mode: str,
    user_tid: str,
    user_team: Any,
    partners: List[Tuple[str, Any]],
    anchor_base: Dict[str, Any],
    anchor_value: Any,
    exclude: set,
    force: bool = False,
    ttl_days: int = DESPERATE_TTL_DAYS,
    seed_tag: str = "",
) -> Optional[Dict[str, Any]]:
    """A desperate club calls only when this asset fills a real need.

    The seeded roll decides whether anyone calls in this window. It does not
    pick a random overpay. No qualifying need means no desperate offer.
    """
    import random as _random

    from services.desperation import cached_team_needs, dump_fits_need, pick_fits_need, player_fits_need

    kind = str(anchor_base.get("type") or "")
    level = str(anchor_base.get("level") or "")
    # Picks and non-NHL prospects are never the target outside a live draft.
    if kind == "player" and level in ("AHL", "Prospect"):
        return None
    if kind == "pick" and not _draft_live(session):
        return None
    if kind not in ("player", "pick"):
        return None

    league = ctx["league"]
    cursor = int(ctx.get("calendar_cursor") or 0)
    window = cursor // DESPERATE_TTL_DAYS
    seed = f"desperate|{mode}|{anchor_base.get('id')}|{window}|{getattr(session, 'session_id', '')}|{seed_tag}"
    rng = _random.Random(seed)
    if rng.random() >= DESPERATE_CHANCE and not force:
        return None
    if not force:
        last = int(getattr(session, "_last_desperate_finder_day", -999) or -999)
        if 0 <= cursor - last < DESPERATE_GLOBAL_GAP_DAYS and last != cursor:
            return None

    qualifying: List[Tuple[float, str, Any, Dict[str, Any], Dict[str, Any]]] = []
    for tid, partner in partners:
        tid = str(tid)
        try:
            needs = cached_team_needs(session, partner)
        except Exception:
            _swallowed_log.debug("need scan failed", exc_info=True)
            continue
        for need in needs:
            fit: Optional[Dict[str, Any]] = None
            if mode == "sell" and kind == "player" and need.get("kind") in ("INJURY_HOLE", "CONTENDER_GAP"):
                found = _find_player(user_team, str(anchor_base.get("id") or ""))
                if found and found[1] == "NHL":
                    fit = player_fits_need(need, found[0], partner, user_team)
            elif mode == "sell" and kind == "pick" and need.get("kind") == "DRAFT_TARGET":
                if pick_fits_need(need, str(anchor_base.get("id") or "")):
                    fit = {"draft": True}
            elif mode == "buy" and kind == "player" and need.get("kind") == "CAP_CRISIS":
                fit = dump_fits_need(
                    need, str(anchor_base.get("id") or ""),
                    user_cap_room=_cap_budget(user_team, ctx),
                )
            if not fit:
                continue
            qualifying.append((float(need.get("severity") or 0.0), tid, partner, need, fit))
    if not qualifying:
        return None
    # The roll already fired. It now only chooses which qualifying club is on the phone.
    weights = [max(0.05, sev) for sev, _t, _p, _n, _f in qualifying]
    order_idx = list(range(len(qualifying)))
    rng.shuffle(order_idx)
    order_idx.sort(key=lambda i: -weights[i] + rng.random() * 0.15)
    for i in order_idx[:6]:
        _sev, tid, partner, need, fit = qualifying[i]
        try:
            if need.get("kind") == "DRAFT_TARGET":
                row = _price_draft_climb(
                    session, ctx, partner=partner, tid=tid, user_tid=user_tid, user_team=user_team,
                    anchor_base=anchor_base, anchor_value=anchor_value, need=need, exclude=exclude,
                    ttl_days=ttl_days, cursor=cursor,
                )
            elif need.get("kind") == "CAP_CRISIS":
                row = _price_cap_dump(
                    session, ctx, partner=partner, tid=tid, user_tid=user_tid, user_team=user_team,
                    anchor_base=anchor_base, dump_value=float(anchor_value(user_team) or 0.0),
                    need=need, fit=fit, exclude=exclude, ttl_days=ttl_days, cursor=cursor,
                )
            else:
                row = _price_sell_need(
                    session, ctx, partner=partner, tid=tid, user_tid=user_tid, user_team=user_team,
                    anchor_base=anchor_base, received=float(anchor_value(partner) or 0.0),
                    need=need, fit=fit, exclude=exclude, ttl_days=ttl_days, cursor=cursor,
                )
        except Exception:
            _swallowed_log.debug("desperate price failed", exc_info=True)
            row = None
        if row:
            return row
    return None


def _interleave_shapes(offers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Best-first, but never the same package shape twice in a row when avoidable."""
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    for o in offers:
        k = str(o.get("archetype") or "").split(" · ")[0]
        if k not in buckets:
            buckets[k] = []
            order.append(k)
        buckets[k].append(o)
    out: List[Dict[str, Any]] = []
    while any(buckets.values()):
        for k in order:
            if buckets[k]:
                out.append(buckets[k].pop(0))
    return out


def find_trade_offers(
    session: Any,
    *,
    asset_type: str,
    asset_id: str,
    mode: str = "sell",
    target_team_id: Optional[str] = None,
    exclude_ids: Optional[List[str]] = None,
    limit: int = 8,
    eager: bool = False,
    lead: int = 0,
    desperate_only: bool = False,
    desperate_ttl: int = DESPERATE_TTL_DAYS,
    lowball: bool = False,
    structures: bool = False,
) -> Dict[str, Any]:
    """Return accepted offers built around one asset. See module docstring.

    ``structures``: also build deals where the asset moves together with a second piece
    (2-for-1, 2-for-2, 3-for-1...) and balance the list by deal shape. Off by default:
    auctions and inbound calls are about one asset and must not pull others in.

    ``desperate_only``: skip the normal canvass and only try to build a desperate
    overpay (sell) / fire-sale discount (buy) — used by inbound CPU calls.
    """
    from services.trade_service import _ensure_trade_infrastructure

    ctx = _ensure_trade_infrastructure(session)
    league = ctx["league"]
    _RETENTION_LEAGUE["league"] = league
    _SLOT_CACHE.clear()
    from services.gm_powers import owner_trade_room

    _OWNER["pay"] = {}
    _OWNER["room"] = owner_trade_room(session)
    team_by_id = ctx["team_by_id"] or {}
    user_tid = str(ctx["user_team_id"])
    user_team = team_by_id.get(user_tid)
    if league is None or user_team is None:
        raise ValueError("Franchise league is not ready")
    if ctx.get("trade_deadline_passed"):
        return {
            "mode": mode,
            "offers": [],
            "note": "The trade deadline has passed. Only AHL players can be traded until your season ends; build those deals in the Trade Hub.",
        }

    asset_type = str(asset_type or "").lower()
    asset_id = str(asset_id or "")
    exclude = {str(x) for x in (exclude_ids or [])} | {asset_id}
    mode = "buy" if str(mode).lower() == "buy" else "sell"

    if mode == "sell":
        source_team, source_tid = user_team, user_tid
        partners = [
            (tid, t) for tid, t in team_by_id.items()
            if str(tid) != user_tid and (not target_team_id or str(tid) == str(target_team_id))
        ]
    else:
        source_tid = str(target_team_id or "")
        source_team = team_by_id.get(source_tid)
        if source_team is None:
            raise ValueError("Target team not found")
        partners = [(source_tid, source_team)]

    # Resolve the anchor asset.
    anchor_player = None
    anchor_pick = None
    if asset_type == "player":
        found = _find_player(source_team, asset_id)
        if not found:
            raise ValueError("Player not found in that organization")
        anchor_player = found[0]
        _note_pay(anchor_player, ctx)
        if mode == "sell" and _clause_blocked(anchor_player) and _clause_consent_allows(anchor_player, source_tid, None, ctx):
            # He waived: shop him only to the clubs his waiver covers.
            partners = [(tid, t) for tid, t in partners if _clause_consent_allows(anchor_player, source_tid, t, ctx)]
        elif mode == "sell" and _clause_blocked(anchor_player):
            return {
                "mode": mode,
                "anchor": {"type": "player", "id": asset_id, "team": source_tid, **_player_label(anchor_player)},
                "offers": [],
                "near_misses": [],
                "evaluated": 0,
                "note": "He has a no-movement or no-trade clause. Ask him to waive it before shopping him.",
            }
        anchor_label = {**_player_label(anchor_player), "level": found[1], "cap_m": round(_trade_cap_hit(anchor_player, ctx), 3)}
    elif asset_type == "pick":
        anchor_pick = next((r for r in _team_picks(league, source_tid, ctx) if str(r.get("pick_id")) == asset_id), None)
        if anchor_pick is None:
            raise ValueError("Pick not owned by that team")
        anchor_label = {
            "name": str(anchor_pick.get("display") or asset_id),
            "year": anchor_pick.get("year"),
            "round": anchor_pick.get("round"),
            "original_team_id": anchor_pick.get("original_team_id"),
        }
    else:
        raise ValueError("asset_type must be 'player' or 'pick'")

    def anchor_value(acquiring: Any) -> float:
        if anchor_player is not None:
            return _value_player(anchor_player, source_team, acquiring, league, ctx)
        return _value_pick(anchor_pick, source_team, acquiring, league, ctx)

    anchor_base = {"type": asset_type, "id": asset_id, "team": source_tid, **anchor_label}
    if desperate_only:
        try:
            dsp = _desperate_offer(
                session, ctx, mode=mode, user_tid=user_tid, user_team=user_team, partners=partners,
                anchor_base=anchor_base, anchor_value=anchor_value, exclude=exclude,
                force=True, ttl_days=desperate_ttl, seed_tag=f"call|{lead}",
            )
        except Exception:
            _swallowed_log.debug("desperate build failed", exc_info=True)
            dsp = None
        rows = [dsp] if dsp else []
        enrich_offer_stats(session, rows)
        return {"mode": mode, "anchor": anchor_base, "offers": rows, "near_misses": [], "evaluated": 0}
    offers: List[Dict[str, Any]] = []
    near: List[Dict[str, Any]] = []
    evals = 0
    sell_scored = True
    sell_can_retain = False

    import random as _random

    rng = _random.Random()
    if mode == "sell":
        user_budget = _cap_budget(user_team, ctx)
        user_room = _nhl_room(user_team, league)
        user_flex = _flex(user_team)
        base_order = ["hockey", "youth", "star_for_star", "single", "blockbuster", "futures", "picks"]
        user_needs = _need_groups(user_team, league, ctx)
        p_index = 0
        can_retain = (
            anchor_player is not None
            and anchor_label.get("level") == "NHL"
            and _user_can_retain(user_team, anchor_player, ctx)
        )
        scored: List[Tuple[float, str, Any, float, List[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]], float]] = []
        structures = bool(structures) and not lowball
        protected = (_untouchable_ids(user_team) | _top_prospect_ids(user_team)) if structures else set()
        own_items: Optional[List[Dict[str, Any]]] = None
        for tid, partner in partners:
            tid = str(tid)
            offered = anchor_value(partner)
            if offered <= 0 and anchor_player is not None:
                # Dumping a negative asset: the club that takes him also receives a sweetener.
                sweet = max(6.0, abs(offered))
                user_pool = _pool(user_team, user_tid, partner, league, ctx, exclude=exclude, max_value=sweet * SELL_MARGIN)
                partner_room = _nhl_room(partner, league)
                user_flex_now = _flex(user_team)
                partner_flex = _flex(partner)

                def dump_fits(combo, pr=partner_room, pf=partner_flex, uf=user_flex_now):
                    give = [anchor_base] + list(combo)
                    return _roster_fits(user_room, pr, give, [], uf, pf)

                cands = _sell_candidates(sweet, user_pool, dump_fits, anchor_type="player", rng=rng)
                for cand in cands[:2]:
                    if evals >= MAX_EVALS or len(offers) >= limit:
                        break
                    give = [{**anchor_base, "value": round(offered, 2)}] + list(cand)
                    evals += 1
                    result = _evaluate(user_tid, tid, give, [], ctx)
                    row = _offer_row(partner, tid, give, [], result)
                    row["archetype"] = "Cap dump"
                    if result.get("accepted"):
                        offers.append(row)
                    else:
                        near.append({**row, "reasons": _clean_reasons(result, team_by_id), "_illegal": bool(result.get("_illegal"))})
                continue
            if offered <= 2.0:
                continue
            partner_budget = _cap_budget(partner, ctx)
            partner_room = _nhl_room(partner, league)
            partner_flex = _flex(partner)
            fit = 0.0
            if anchor_player is not None:
                try:
                    from app.sim_engine.trades.trade_value import _buyer_fit_premium

                    fit = float(_buyer_fit_premium(partner, anchor_player) or 0.0)
                except Exception:
                    fit = 0.0
            margin = SELL_MARGIN + min(0.18, 1.2 * fit)
            # A club that is short at his position will pay past fair value.
            if eager:
                margin = margin + 0.16
            # Real clubs overpay a little for a fit, never by half again.
            margin = min(1.15, margin)
            # Normal shops stay inside the 94% piece cap. Only a club that wants
            # him can put a bigger player on the table. A lowball call offers
            # 50-66 cents on the dollar (the floor was 18%: calls at a fifth of his value).
            floor_ratio = SELL_VALUE_FLOOR
            if lowball and not eager:
                margin = 0.66
                floor_ratio = 0.50
            piece_cap = margin if (eager or lowball) else SELL_MARGIN
            partner_items = _pool_items(partner, tid, user_team, league, ctx, exclude=exclude)
            pool = _cut_pool(partner_items, offered * piece_cap)

            def fits(combo, ur=user_room, pr=partner_room, ub=user_budget, pb=partner_budget, pf=partner_flex):
                if not _roster_fits(ur, pr, [anchor_base], combo, user_flex, pf):
                    return False
                if _plan_cap(ub, pb, [anchor_base], list(combo),
                             retain_on=anchor_base, retain_allowed=can_retain) is not None:
                    return True
                return _buyer_retention_pct(ub, pb, [anchor_base], list(combo)) is not None

            # Each club leads with what fits its direction (rebuilders pay in futures,
            # contenders in roster help), lightly shuffled so repeat searches differ.
            # ``lead`` lets a single caller (an inbound call) start somewhere else.
            order = _archetype_order(league, partner, tid, rng, lead=int(lead))
            p_index += 1
            cands = _sell_candidates(
                offered, pool, fits, anchor_type=asset_type, order=order, rng=rng,
                margin=margin, floor_ratio=floor_ratio, need_groups=user_needs,
            )
            anchor_row = {**anchor_base, "value": round(offered, 2)}
            deals = [([anchor_row], c) for c in cands]
            if structures:
                if own_items is None:
                    own_items = _pool_items(user_team, user_tid, partner, league, ctx, exclude=exclude)
                extras = _revalue(
                    _extra_pieces(own_items, offered, protected), user_team, user_tid, partner, league, ctx,
                )

                def struct_fits(near, far, pr=partner_room, pb=partner_budget, pf=partner_flex):
                    if not _roster_fits(user_room, pr, near, far, user_flex, pf):
                        return False
                    if _plan_cap(user_budget, pb, near, far, retain_on=anchor_base, retain_allowed=can_retain) is not None:
                        return True
                    return _buyer_retention_pct(user_budget, pb, near, far) is not None

                deals += _structured_candidates(
                    anchor_row, extras, _cut_pool(partner_items, offered * 1.7), struct_fits,
                    lo=SELL_VALUE_FLOOR, hi=margin, rng=rng, need_groups=user_needs,
                )
            if not deals:
                continue
            best_total = max(_eff(far) / max(1.0, _eff(near)) for near, far in deals)
            # Jitter so the same handful of clubs don't own every search.
            scored.append((best_total + rng.uniform(0.0, 0.12), tid, partner, offered, deals, partner_budget))
        scored.sort(key=lambda s: s[0], reverse=True)
        sell_scored = bool(scored)
        sell_can_retain = can_retain
        # Round-robin: each partner gets at most PER_PARTNER_TRIES evaluator runs before
        # we move on, so one club can't consume the whole budget.
        # A single targeted club (or a thin market) may show two different shapes.
        per_partner_cap = 3 if len(scored) <= 1 else (2 if len(scored) < limit else 1)
        per_partner_tries = PER_PARTNER_TRIES + 2 * (per_partner_cap - 1)
        # With ``structures`` the first pass holds every deal shape to about a quarter of the
        # list; clubs that had nothing else to offer get a second look without the limit.
        shape_counts: Dict[str, int] = {}
        shape_cap = max(1, -(-int(limit) // 4)) if structures else None
        eval_cap = STRUCT_MAX_EVALS if structures else MAX_EVALS
        # You asked to move one asset: at most half the list may ask you to add another.
        add_cap = max(1, int(limit) // 2)
        add_count = 0
        queue = [(row, shape_cap) for row in scored]
        if structures:
            queue += [(row, None) for row in scored]
        partner_done: Dict[str, int] = {}
        tried_deals: set = set()
        for (_ratio, tid, partner, offered, deals, partner_budget), cap_now in queue:
            if evals >= eval_cap or len(offers) >= limit:
                break
            accepted_for_partner = partner_done.get(tid, 0)
            partner_archs: set = set()
            tries = 0
            if structures:
                # Least-used shape first; ties fall at random.
                deals = sorted(deals, key=lambda d: (shape_counts.get(_shape(*d), 0), rng.random()))
            for near_side, cand in deals:
                if evals >= eval_cap or len(offers) >= limit or accepted_for_partner >= per_partner_cap or tries >= per_partner_tries:
                    break
                shape = _shape(near_side, cand)
                arch = shape if structures else _archetype(cand)
                if arch in partner_archs:
                    continue
                if len(near_side) > 1 and add_count >= add_cap:
                    continue
                if cap_now is not None and shape_counts.get(shape, 0) >= cap_now:
                    continue
                deal_key = (tid, tuple(a["id"] for a in near_side), tuple(a["id"] for a in cand))
                if deal_key in tried_deals:
                    continue
                tried_deals.add(deal_key)
                pct = _plan_cap(user_budget, partner_budget, near_side, cand,
                                retain_on=anchor_base, retain_allowed=can_retain) or 0
                buyer_ret = None if pct else _buyer_retention_pct(user_budget, partner_budget, near_side, cand)
                give = [{**anchor_base, "value": round(offered, 2), "retained": pct}] + list(near_side[1:])
                if buyer_ret:
                    bid, bpct = buyer_ret
                    cand = [{**a, "retained": bpct} if str(a.get("id")) == bid else a for a in cand]
                evals += 1
                tries += 1
                result = _evaluate(user_tid, tid, give, cand, ctx)
                row = _offer_row(partner, tid, give, cand, result)
                row["send_downs"] = _send_down_names(user_team, user_room, give, cand)
                row["archetype"] = (
                    _struct_label(give, cand) if len(give) > 1 else ARCHETYPE_LABELS.get(_archetype(cand), "Package")
                )
                need_hit = _fills_need(cand, user_needs)
                if need_hit:
                    row["fills_need"] = need_hit
                fleece = (
                    lowball
                    and not result.get("_illegal")
                    and float(row.get("user_gives_value") or 0) > float(row.get("user_gets_value") or 0) * 1.45
                )
                if result.get("accepted") or fleece:
                    if fleece:
                        row["lowball"] = True
                        row["lopsided"] = True
                        row["archetype"] = str(row.get("archetype") or "Package") + " · lowball"
                    offers.append(row)
                    accepted_for_partner += 1
                    partner_archs.add(arch)
                    add_count += 1 if len(near_side) > 1 else 0
                    partner_done[tid] = accepted_for_partner
                    shape_counts[shape] = shape_counts.get(shape, 0) + 1
                else:
                    near.append({**row, "reasons": _clean_reasons(result, team_by_id), "_illegal": bool(result.get("_illegal"))})
    else:
        partner_tid, partner = partners[0]
        price = anchor_value(user_team)
        user_room, partner_room = _nhl_room(user_team, league), _nhl_room(partner, league)
        user_flex, partner_flex = _flex(user_team), _flex(partner)

        user_budget = _cap_budget(user_team, ctx)
        partner_budget = _cap_budget(partner, ctx)

        partner_can_retain = (
            anchor_player is not None
            and anchor_label.get("level") == "NHL"
            and _user_can_retain(partner, anchor_player, ctx)
        )

        def buy_retention(combo) -> Optional[int]:
            """Retention % the seller keeps on the target so the buyer fits under the cap
            (0 when none is needed); None when no legal structure exists."""
            pct = _plan_cap(user_budget, partner_budget, list(combo), [anchor_base])
            if pct is not None:
                return pct
            if not partner_can_retain:
                return None
            hit = float(anchor_base.get("cap_m") or 0.0)
            if hit <= 0:
                return None
            user_net = hit - _cap_m(combo)
            need_cut = user_net - user_budget
            if need_cut <= 0:
                return None
            try:
                from app.sim_engine.economy.cap_engine import max_retention_pct

                max_pct = int(max_retention_pct(league))
            except Exception:
                max_pct = MAX_RETAIN_PCT
            pct = int(((need_cut / hit) * 100.0 // 5 + 1) * 5)
            if pct > max_pct:
                return None
            partner_net = _cap_m(combo) - hit + hit * pct / 100.0
            if partner_net > partner_budget + 0.005:
                return None
            return pct

        def fits(combo):
            if not _roster_fits(user_room, partner_room, combo, [anchor_base], user_flex, partner_flex):
                return False
            return buy_retention(combo) is not None

        if price <= 0 and anchor_player is not None:
            # Buying a negative contract: the seller pays you to take him.
            sweet = max(6.0, abs(price))
            seller_pool = _pool(partner, partner_tid, user_team, league, ctx, exclude=exclude, max_value=sweet * 1.2)

            def seller_fits(combo):
                get = [anchor_base] + list(combo)
                return _roster_fits(user_room, partner_room, [], get, user_flex, partner_flex)

            for cand in _sell_candidates(sweet, seller_pool, seller_fits, anchor_type="player", rng=rng)[:4]:
                if evals >= MAX_EVALS or len(offers) >= 4:
                    break
                get = [{**anchor_base, "value": round(price, 2)}] + list(cand)
                evals += 1
                result = _evaluate(user_tid, partner_tid, [], get, ctx)
                row = _offer_row(partner, partner_tid, [], get, result)
                row["send_downs"] = _send_down_names(user_team, user_room, [], get)
                row["archetype"] = "Takes the contract"
                if result.get("accepted"):
                    offers.append(row)
                else:
                    near.append({**row, "reasons": _clean_reasons(result, team_by_id), "_illegal": bool(result.get("_illegal"))})

        full_pool = _pool(user_team, user_tid, partner, league, ctx, exclude=exclude)
        pool = _pool(user_team, user_tid, partner, league, ctx, exclude=exclude, max_value=max(price, 0.0) * 1.6)
        tried: set = set()
        # Escalate the offer until the GM bites: fair price first, then real overpays.
        buy_cap = max(3, min(int(limit), 7))
        arch_seen: Dict[str, int] = {}
        for premium in ((1.50, 1.70, 1.90) if lowball else BUY_ESCALATION):
            if price <= 0 or len(offers) >= buy_cap or evals >= MAX_EVALS:
                break
            # Escalate only while nobody has bitten: once a fair price lands, the finder
            # doesn't also list the same target at +10/+20/+30%.
            if not lowball and len(offers) >= 2:
                break
            cands = _buy_candidates(price, pool, fits, rng=rng, premium=premium)
            if not cands:
                cands = _buy_candidates(price, full_pool, fits, rng=rng, premium=premium)
            for cand in cands:
                if evals >= MAX_EVALS or len(offers) >= buy_cap:
                    break
                key = tuple(sorted(a["id"] for a in cand))
                if key in tried:
                    continue
                if arch_seen.get(_archetype(cand), 0) >= 2:
                    continue  # two of a shape is plenty; make room for others
                tried.add(key)
                pct = buy_retention(cand) or 0
                get = [{**anchor_base, "value": round(price, 2), "retained": pct}]
                evals += 1
                result = _evaluate(user_tid, partner_tid, cand, get, ctx)
                row = _offer_row(partner, partner_tid, cand, get, result)
                row["send_downs"] = _send_down_names(user_team, user_room, cand, get)
                row["archetype"] = ARCHETYPE_LABELS.get(_archetype(cand), "Package")
                if not lowball and float(row.get("user_gives_value") or 0) > max(float(row.get("user_gets_value") or 0) * 1.25, float(row.get("user_gets_value") or 0) + 3.0):
                    continue  # a silly overpay for a cheap piece is never worth listing
                if pct:
                    row["archetype"] += f" · {pct}% retained"
                fleece = (
                    lowball
                    and not result.get("_illegal")
                    and float(row.get("user_gives_value") or 0) > float(row.get("user_gets_value") or 0) * 1.45
                )
                if result.get("accepted") or fleece:
                    if fleece:
                        row["lowball"] = True
                        row["lopsided"] = True
                        row["archetype"] = str(row.get("archetype") or "Package") + " · lowball"
                    offers.append(row)
                    arch_seen[_archetype(cand)] = arch_seen.get(_archetype(cand), 0) + 1
                else:
                    near.append({**row, "reasons": _clean_reasons(result, team_by_id), "_illegal": bool(result.get("_illegal"))})

        if structures and not lowball and price > 0:
            # Same target, but he comes with something: you send more and get a piece back.
            partner_items = _pool_items(partner, partner_tid, user_team, league, ctx, exclude=exclude)
            extras = _extra_pieces(partner_items, price, _untouchable_ids(partner) | _top_prospect_ids(partner))

            def get_fits(near, far):
                return (
                    _roster_fits(user_room, partner_room, far, near, user_flex, partner_flex)
                    and _plan_cap(user_budget, partner_budget, far, near) is not None
                )

            deals = _structured_candidates(
                {**anchor_base, "value": round(price, 2), "retained": 0}, extras,
                _cut_pool(_pool_items(user_team, user_tid, partner, league, ctx, exclude=exclude), price * 1.7),
                get_fits, lo=BUY_PREMIUM, hi=1.12, rng=rng, keep=3,
            )
            rng.shuffle(deals)
            shape_counts: Dict[str, int] = {}
            struct_evals = 0
            while deals and struct_evals < 15 and evals < MAX_EVALS and len(offers) < max(buy_cap, 5):
                deals.sort(key=lambda d: shape_counts.get(_shape(d[1], d[0]), 0))
                get, give = deals.pop(0)
                shape = _shape(give, get)
                if shape_counts.get(shape, 0) >= 2:
                    break  # least-used shape is already full, so all of them are
                evals += 1
                struct_evals += 1
                result = _evaluate(user_tid, partner_tid, give, get, ctx)
                row = _offer_row(partner, partner_tid, give, get, result)
                row["send_downs"] = _send_down_names(user_team, user_room, give, get)
                row["archetype"] = _struct_label(give, get)
                if result.get("accepted"):
                    offers.append(row)
                    shape_counts[shape] = shape_counts.get(shape, 0) + 1
                else:
                    near.append({**row, "reasons": _clean_reasons(result, team_by_id), "_illegal": bool(result.get("_illegal"))})

    offers.sort(key=lambda o: o["user_gets_value"] - o["user_gives_value"], reverse=True)
    offers = _interleave_shapes(offers)
    try:
        dsp = _desperate_offer(
            session, ctx, mode=mode, user_tid=user_tid, user_team=user_team, partners=partners,
            anchor_base=anchor_base, anchor_value=anchor_value, exclude=exclude,
        )
    except Exception:
        dsp = None
    if dsp:
        offers.insert(0, dsp)
    # Impossible trades (contract limit, roster, cap, clauses) are not "near misses":
    # drop them so the finder only lists deals that could actually be made.
    illegal_dropped = sum(1 for o in near if o.get("_illegal") or any(_is_illegal_reason(r) for r in (o.get("reasons") or [])))
    near = [
        {k: v for k, v in o.items() if k != "_illegal"}
        for o in near
        if not (o.get("_illegal") or any(_is_illegal_reason(r) for r in (o.get("reasons") or [])))
    ]
    near.sort(key=lambda o: float(o.get("interest") or 0.0), reverse=True)
    near_one_per_team: List[Dict[str, Any]] = []
    seen_partner: set = set()
    for row in near:
        if row["partner_team_id"] in seen_partner:
            continue
        seen_partner.add(row["partner_team_id"])
        near_one_per_team.append(row)
    near = near_one_per_team
    try:
        enrich_offer_stats(session, offers[:limit])
        enrich_offer_stats(session, near[:4])
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    note = None
    if not offers and mode == "sell" and not sell_scored:
        note = (
            "No club has the cap room and roster spot to take this contract right now"
            + (" (even with 50% retained)." if sell_can_retain else ".")
        )
    try:
        # Every offer the finder shows is one the partner already said yes to. Remember
        # it, so taking it in the Trade Hub isn't re-voted (and refused) by the same GM.
        from services.cpu_inbound_offers import remember_agreed_packages

        remember_agreed_packages(session, offers[:limit], ttl_days=14)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {
        "mode": mode,
        "anchor": anchor_base,
        "offers": offers[:limit],
        "near_misses": near[:4] if not offers else [],
        "evaluated": evals,
        "filtered_illegal": illegal_dropped,
        "note": note,
    }
