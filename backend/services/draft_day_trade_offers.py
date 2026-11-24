"""
Draft-day trade offer generation for the live entry draft floor.

Partners only climb when they have a real board priority still available who
might not fall to their slot. Packages follow the shared pick-value curve
(slot_curve_value + owned-pick sweeteners), not free future firsts for a
one-slot bump. Target identity is fogged: three names are shown, one is real.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any, Dict, List, Optional, Tuple
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)


def _stable_hash(value):
    """Process-stable replacement for built-in hash() (salted per process via PYTHONHASHSEED)."""
    import hashlib as _hl

    return int.from_bytes(_hl.sha256(str(value).encode("utf-8")).digest()[:8], "big", signed=True)


def _team_name(session: Any, team_id: str) -> str:
    try:
        from services.franchise_entry_draft import _display_team

        return _display_team(session, team_id)
    except Exception:
        return str(team_id)


def _ordinal(n: int) -> str:
    return {1: "st", 2: "nd", 3: "rd"}.get(int(n), "th")


def _entry_key(entry: Optional[Dict[str, Any]]) -> str:
    if not entry:
        return ""
    return str(entry.get("key") or entry.get("prospect_id") or entry.get("id") or "")


def _pick_display(row: Dict[str, Any], overall_fallback: int = 0) -> str:
    label = str(row.get("display") or "").strip()
    if label:
        return label
    try:
        yr = int(row.get("year") or 0)
        rnd = int(row.get("round") or 0)
    except (TypeError, ValueError):
        yr, rnd = 0, 0
    if yr and rnd:
        return f"{yr} {rnd}{_ordinal(rnd)}"
    if overall_fallback:
        return f"#{overall_fallback}"
    return str(row.get("pick_id") or "pick")


def _partner_true_target(
    partner_board: List[Dict[str, Any]],
    available: List[Dict[str, Any]],
    *,
    partner_overall: int,
    clock_overall: int = 1,
) -> Optional[Dict[str, Any]]:
    """Return the climber's must-have only when waiting is risky.

    A public top-10 name in their top five is the usual case. Their own No. 1
    also counts when that player is ranked at or before the club's own slot,
    even if the public board has him a little outside the consensus cluster.
    """
    if not partner_board or not available:
        return None
    top_keys = {_entry_key(e) for e in available[:12] if _entry_key(e)}
    true_target = None
    for entry in partner_board[:8]:
        key = _entry_key(entry)
        if key and key in top_keys:
            true_target = entry
            break
    if true_target is None and partner_board:
        lead = partner_board[0]
        try:
            lead_pub = int(lead.get("rank") or lead.get("public_rank") or lead.get("final_rank") or 999)
        except (TypeError, ValueError):
            lead_pub = 999
        # Their guy is ranked before they pick, so the public board says he is
        # gone by the time they are on the clock. That is a climb, not a reach
        # for someone who will still be sitting there.
        if _entry_key(lead) and clock_overall <= lead_pub <= partner_overall + 2:
            true_target = lead
    if true_target is None:
        return None
    try:
        pub_rank = int(
            true_target.get("rank")
            or true_target.get("public_rank")
            or true_target.get("final_rank")
            or 999
        )
    except (TypeError, ValueError):
        pub_rank = 999
    try:
        board_rank = int(true_target.get("team_board_rank") or true_target.get("board_rank") or 99)
    except (TypeError, ValueError):
        board_rank = 99
    if pub_rank > partner_overall + 12:
        return None
    if pub_rank > partner_overall + 3 and board_rank > 1:
        return None
    return true_target


def _public_rank_band(rank: int) -> str:
    if rank <= 15:
        return "lottery tier"
    if rank <= 32:
        return "first-round board"
    if rank <= 64:
        return "early day two"
    return "mid-board"


def _candidate_intel_row(entry: Dict[str, Any], *, need_pos: str, rng: random.Random, emphasis: bool) -> Dict[str, Any]:
    try:
        pub = int(entry.get("rank") or entry.get("public_rank") or entry.get("final_rank") or 99)
    except (TypeError, ValueError):
        pub = 99
    pos = str(entry.get("position") or "").upper()
    need_fit = bool(need_pos and pos and (pos == need_pos or (need_pos == "F" and pos in ("C", "LW", "RW", "W"))))
    buzz_pool = [
        "Private workout buzz",
        "Combine interviews went well",
        "Scouts like the toolkit",
        "Medical cleared — clubs circling",
        "Late stock riser on the floor",
        "Strong WJC tape in the room",
    ]
    if emphasis:
        buzz_pool = [
            "Multiple teams checked him twice today",
            "War room has him pinned on the short list",
            "Would be stunned if he lasts past the next run",
            "GM told insiders this is the guy",
        ] + buzz_pool
    return {
        "prospect_id": _entry_key(entry),
        "name": str(entry.get("name") or "Prospect"),
        "position": pos or None,
        "public_rank": pub if pub < 900 else None,
        "public_rank_band": _public_rank_band(pub),
        "need_fit": need_fit,
        "scout_buzz": rng.choice(buzz_pool),
    }


def _decoy_targets(
    true_target: Dict[str, Any],
    available: List[Dict[str, Any]],
    rng: random.Random,
) -> List[Dict[str, Any]]:
    true_key = _entry_key(true_target)
    pool = [e for e in available[:14] if _entry_key(e) and _entry_key(e) != true_key]
    decoys = pool[:]
    rng.shuffle(decoys)
    decoys = decoys[:2]
    while len(decoys) < 2 and pool:
        # Extremely thin boards: pad from remaining available.
        extra = [
            e
            for e in available
            if _entry_key(e) not in {_entry_key(true_target), *(_entry_key(d) for d in decoys)}
        ]
        if not extra:
            break
        decoys.append(extra[0])
    trio = [true_target, *decoys[:2]]
    rng.shuffle(trio)
    return trio[:3]


def _offer_id(overall: int, partner: str, partner_overall: int, pick_a: str, pick_b: str) -> str:
    raw = f"{overall}:{partner}:{partner_overall}:{pick_a}:{pick_b}"
    return "dd-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _need_position(label: str) -> str:
    text = str(label or "").lower()
    if "goalie" in text:
        return "G"
    if "defense" in text or "right-shot" in text:
        return "D"
    if "center" in text:
        return "C"
    if "wing" in text:
        return "W"
    return ""


def _build_intel_lines(
    *,
    partner_name: str,
    partner_overall: int,
    overall: int,
    slots_moved: int,
    need_pos: str,
    urgency: str,
    gap: float,
    rng: random.Random,
    reason: str = "",
    need_detail: str = "",
    package_note: str = "",
) -> List[str]:
    lines = []
    if reason:
        lines.append(reason)
    lines.append(
        f"{partner_name} would jump {slots_moved} slot{'s' if slots_moved != 1 else ''} "
        f"(#{partner_overall} into #{overall})."
    )
    if need_detail:
        lines.append(need_detail)
    elif need_pos:
        lines.append(f"The climb is tied to {need_pos} depth. One of the three names is the real target.")
    if package_note:
        lines.append(package_note)
    elif gap <= 6:
        lines.append("The chart gap is small, so this is close to a straight swap.")
    elif gap >= 18:
        lines.append(f"The slot chart says this jump is worth about {gap:.0f} points. They are paying real capital.")
    if urgency == "high" and len(lines) < 4:
        lines.append("They are on the phone now. Another yes ahead of you ends it.")
    return lines[:4]


def _preview_trade_value_meter(
    *,
    user_id: str,
    partner_id: str,
    pick_a: str,
    pick_b: str,
    sweetener_ids: List[str],
    league: Any,
    team_by_id: Dict[str, Any],
    ctx: Dict[str, Any],
) -> Dict[str, Any]:
    """Chart-priced totals for the trade-down UI bar (user on clock)."""
    try:
        from app.sim_engine.trades.trade_evaluator import evaluate_trade_package
    except Exception:
        return {}
    package = {
        user_id: [{"type": "pick", "id": pick_b, "team": partner_id}],
        partner_id: [{"type": "pick", "id": pick_a, "team": user_id}],
    }
    for sid in sweetener_ids:
        pid = str(sid or "").strip()
        if pid and pid not in (pick_a, pick_b):
            package[user_id].append({"type": "pick", "id": pid, "team": partner_id})
    try:
        evaluation = evaluate_trade_package(
            package,
            league=league,
            team_by_id=team_by_id,
            context={**(ctx or {}), "draft_day_trade": True},
            user_team_id=user_id,
        )
    except Exception:
        return {}
    vb = dict(evaluation.get("value_breakdown") or {})
    user_row = vb.get(str(user_id)) or {}
    partner_row = vb.get(str(partner_id)) or {}
    send_val = float(user_row.get("outgoing_total") or 0.0)
    recv_val = float(user_row.get("incoming_total") or 0.0)
    gap = float(evaluation.get("fairness_gap") or 0.0)
    return {
        "user_send_value": round(send_val, 2),
        "user_receive_value": round(recv_val, 2),
        "fairness_gap": round(gap, 2),
        "partner_net": round(float(partner_row.get("net") or 0.0), 2),
        "can_execute": bool(evaluation.get("can_execute")),
        "value_grade": evaluation.get("value_grade") or evaluation.get("grade"),
    }


def _creative_package(
    session: Any,
    league: Any,
    partner_team: Any,
    *,
    ctx: Dict[str, Any],
    gap: float,
    exclude: set,
    draft_year: int,
    rng: random.Random,
    hunger: float = 0.0,
) -> Optional[Dict[str, Any]]:
    """Real-looking trade-down packages: this year's later picks, next year's 1st/2nd,
    or a young roster player / prospect, sized to the slot-value gap (same value scale
    as trade_value.slot_curve_value). Returns None when the partner can't pay fairly."""
    if gap <= 3.0:
        return {"picks": [], "players": [], "style": "straight"}
    try:
        from app.sim_engine.trades.trade_pick_registry import get_team_owned_picks
        from app.sim_engine.trades.trade_value import evaluate_pick_asset_value, evaluate_player_asset_value
    except Exception:
        return None
    tid = str(getattr(partner_team, "team_id", None) or getattr(partner_team, "id", "") or "")
    picks: List[Tuple[float, Dict[str, Any]]] = []
    for row in get_team_owned_picks(league, tid) or []:
        pid = str(row.get("pick_id") or "")
        if not pid or pid in exclude or bool(row.get("resolved")):
            continue
        try:
            yr = int(row.get("year") or row.get("season") or row.get("draft_year") or draft_year)
        except (TypeError, ValueError):
            yr = draft_year
        if yr > draft_year + 1:
            continue
        try:
            val = float(evaluate_pick_asset_value(row, partner_team, partner_team, league, context=ctx).get("total") or 0.0)
        except Exception:
            continue
        if val > 0.5:
            picks.append((val, row))
    players: List[Tuple[float, Any]] = []
    for attr in ("roster", "ahl_roster", "prospect_pool"):
        for p in getattr(partner_team, attr, None) or []:
            try:
                age = int(getattr(getattr(p, "identity", None), "age", 99) or 99)
            except (TypeError, ValueError):
                age = 99
            if age > 26 or getattr(p, "retired", False):
                continue
            try:
                v = float(evaluate_player_asset_value(p, partner_team, None, league, context=ctx).get("total") or 0.0)
            except Exception:
                continue
            if v > 4.0:
                players.append((v, p))
    hungry = float(hunger or 0) >= 0.35
    # A club that wants the player pays past the chart. That is the lopsided offer.
    overpay = hungry or (gap >= 8 and rng.random() < 0.55)
    if hungry:
        need_lo, need_hi = gap * 0.75, gap * 2.8 + 16.0
    else:
        need_lo, need_hi = gap * 0.9, (gap * 2.15 + 10.0 if overpay else gap * 1.35 + 4.0)
    options: List[Dict[str, Any]] = []
    # 1) one asset that covers it (a future 1st, a 2nd, or a prospect)
    for v, row in picks:
        if need_lo <= v <= need_hi:
            options.append({"picks": [row], "players": [], "style": "future_pick" if int(row.get("year") or draft_year) > draft_year else "pick", "paid": v})
    for v, p in players:
        if need_lo <= v <= need_hi:
            options.append({"picks": [], "players": [p], "style": "player", "paid": v})
    # 2) two picks
    srt = sorted(picks, key=lambda x: -x[0])
    for i in range(len(srt)):
        for j in range(i + 1, len(srt)):
            tot = srt[i][0] + srt[j][0]
            if need_lo <= tot <= need_hi:
                options.append({"picks": [srt[i][1], srt[j][1]], "players": [], "style": "picks", "paid": tot})
                break
    # 3) player + small pick
    for v, p in players:
        for pv, row in sorted(picks, key=lambda x: x[0]):
            if need_lo <= v + pv <= need_hi:
                options.append({"picks": [row], "players": [p], "style": "player_plus_pick", "paid": v + pv})
                break
    if not options:
        return None
    for o in options:
        if hungry and float(o.get("paid") or 0) >= gap * 1.4:
            o["lopsided"] = True
    # Players are the point of a trade-down that is not a straight pick swap.
    # A hungry club almost always puts a body in the package when one fits.
    weights = []
    for o in options:
        if o["style"] in ("player", "player_plus_pick"):
            w = 9.0 if hungry else 5.5
        elif o["style"] == "future_pick":
            w = 1.5
        else:
            w = 1.1
        if o.get("lopsided"):
            w *= 1.7
        weights.append(w)
    tot = sum(weights)
    r = rng.random() * tot
    for o, w in zip(options, weights):
        r -= w
        if r <= 0:
            return o
    return options[-1]


def _stretch_package(
    league: Any,
    partner_team: Any,
    *,
    ctx: Dict[str, Any],
    gap: float,
    exclude: set,
    draft_year: int,
) -> Optional[Dict[str, Any]]:
    """Best capital a club can actually send when a fair package does not exist.

    Posted only for a real target. The card is marked short so the desk shows
    a desperate climb that cannot quite cover the chart, instead of hiding it.
    """
    if league is None or partner_team is None or gap < 8:
        return None
    try:
        from app.sim_engine.trades.trade_pick_registry import get_team_owned_picks
        from app.sim_engine.trades.trade_value import evaluate_pick_asset_value, evaluate_player_asset_value
    except Exception:
        return None
    tid = str(getattr(partner_team, "team_id", None) or getattr(partner_team, "id", "") or "")
    best_pick = None
    best_val = 0.0
    for row in get_team_owned_picks(league, tid) or []:
        pid = str(row.get("pick_id") or "")
        if not pid or pid in exclude or bool(row.get("resolved")):
            continue
        try:
            yr = int(row.get("year") or row.get("season") or row.get("draft_year") or draft_year)
        except (TypeError, ValueError):
            yr = draft_year
        if yr > draft_year + 1:
            continue
        try:
            val = float(evaluate_pick_asset_value(row, partner_team, partner_team, league, context=ctx).get("total") or 0.0)
        except Exception:
            continue
        if val > best_val:
            best_val = val
            best_pick = row
    best_player = None
    player_val = 0.0
    for attr in ("prospect_pool", "ahl_roster"):
        for p in getattr(partner_team, attr, None) or []:
            try:
                age = int(getattr(getattr(p, "identity", None), "age", 99) or 99)
            except (TypeError, ValueError):
                age = 99
            if age > 21 or getattr(p, "retired", False):
                continue
            try:
                val = float(evaluate_player_asset_value(p, partner_team, None, league, context=ctx).get("total") or 0.0)
            except Exception:
                continue
            if val > player_val:
                player_val = val
                best_player = p
    paid = best_val
    picks = [best_pick] if best_pick is not None else []
    players: List[Any] = []
    if player_val >= 8 and (player_val > best_val or best_val < gap * 0.35):
        players = [best_player]
        paid = player_val
        if best_pick is not None and best_val < gap * 0.45:
            picks = [best_pick]
            paid = player_val + best_val
    if paid < max(6.0, gap * 0.28):
        return None
    return {"picks": [p for p in picks if p], "players": [p for p in players if p], "style": "stretch", "paid": paid}


# User on the clock can slide back well past the next few teams. CPU climbs stay short.
_USER_TRADE_DOWN_SPAN = 96
_CPU_TRADE_DOWN_SPAN = 24
_USER_BAND_CAPS = {"close": 4, "lower": 4, "deep": 4}
_USER_BAND_ATTEMPTS = {"close": 18, "lower": 22, "deep": 18}


def _trade_down_band(slots_moved: int) -> str:
    """close = next handful of slots; lower = later this round; deep = next round-ish."""
    if slots_moved <= 6:
        return "close"
    if slots_moved <= 22:
        return "lower"
    return "deep"


def _mix_trade_down_bands(
    staged: Dict[str, List[Dict[str, Any]]],
    max_offers: int,
) -> List[Dict[str, Any]]:
    """Interleave nearby climbers with clubs holding later picks."""
    mixed: List[Dict[str, Any]] = []
    cursors = {"close": 0, "lower": 0, "deep": 0}
    while len(mixed) < max_offers:
        added = False
        for band in ("close", "lower", "deep"):
            i = cursors[band]
            bucket = staged.get(band) or []
            if i < len(bucket):
                mixed.append(bucket[i])
                cursors[band] = i + 1
                added = True
                if len(mixed) >= max_offers:
                    break
        if not added:
            break
    return mixed


def generate_draft_day_trade_offers(
    session: Any,
    state: Optional[Dict[str, Any]] = None,
    *,
    max_offers: int = 3,
) -> List[Dict[str, Any]]:
    state = state or getattr(session, "draft_state", None) or {}
    if not state.get("draft_started") or state.get("draft_completed"):
        return []

    overall = int(state.get("overall_pick") or 1)
    order = list(state.get("draft_order") or [])
    if overall > len(order):
        return []
    slot = order[overall - 1]
    on_clock = str(slot.get("team_id") or state.get("current_team_id") or "")
    user_id = str(getattr(session, "user_team_id", "") or "")
    if not on_clock:
        return []

    early = overall <= 32
    user_on_clock = on_clock == user_id
    if not early and not user_on_clock:
        return list(state.get("trade_offers") or [])[:max_offers]

    try:
        from services.franchise_entry_draft import (
            _available_entries,
            _draft_swap_sweeteners,
            _ensure_draft_cache,
            _climb_profile,
            _stamp_climb,
            build_known_pick_slots,
            build_team_draft_board,
            calculate_team_needs,
        )
        from services.franchise_sim import get_cached_draft_class_rankings
        from app.sim_engine.trades.trade_value import slot_curve_value
        from app.sim_engine.trades.cpu_trade_proposer import build_league_trade_context
    except Exception:
        return []

    board = get_cached_draft_class_rankings(session, session.sim)
    cache = _ensure_draft_cache(session, board)
    available = _available_entries(state, board)
    if len(available) < 5:
        return []

    league = getattr(getattr(session, "sim", None), "league", None)
    team_by_id = dict(getattr(session, "team_by_id", None) or {})
    rng = getattr(getattr(session, "sim", None), "rng", None)
    if rng is None:
        rng = random.Random(int(overall) * 997 + _stable_hash(on_clock) % 10007)

    ctx: Dict[str, Any] = {}
    try:
        if league is not None:
            ctx = build_league_trade_context(
                league,
                calendar_cursor=int(getattr(session, "calendar_cursor", 0) or 0),
                regular_season_last_index=int(getattr(session, "nhl_regular_season_last_index", 192) or 192),
                season_year=int(getattr(session, "season_calendar_year", 2025) or 2025),
            )
            ctx["draft_day_trade"] = True
            ctx["known_pick_slots"] = build_known_pick_slots(session)
    except Exception:
        ctx = {"draft_day_trade": True, "known_pick_slots": {}}

    offers: List[Dict[str, Any]] = []
    seen_partners: set = set()
    staged: Dict[str, List[Dict[str, Any]]] = {"close": [], "lower": [], "deep": []}
    band_attempts = {"close": 0, "lower": 0, "deep": 0}
    on_clock_value = float(slot_curve_value(overall))
    on_clock_pick_id = str(slot.get("pick_id") or "")

    # Later slots that might pay to climb — never invent interest without a target.
    # The user desk reaches clubs holding lower picks; CPU swaps stay nearby.
    span = _USER_TRADE_DOWN_SPAN if user_on_clock else _CPU_TRADE_DOWN_SPAN
    lookahead = order[overall : min(len(order), overall + span)]
    for future in lookahead:
        partner = str(future.get("team_id") or "")
        if not partner or partner == on_clock or partner in seen_partners:
            continue
        partner_overall = int(future.get("overall_pick") or 0)
        if partner_overall <= overall:
            continue

        slots_moved = partner_overall - overall
        gap = abs(on_clock_value - float(slot_curve_value(partner_overall)))
        # Tiny slides (#53→#54 / +1–2 with tiny chart gap) are not trade packages.
        if slots_moved <= 2 and gap < 5.0:
            continue
        if gap < 3.5 and slots_moved < 4:
            continue

        if user_on_clock:
            band = _trade_down_band(slots_moved)
            if len(staged[band]) >= _USER_BAND_CAPS[band] or band_attempts[band] >= _USER_BAND_ATTEMPTS[band]:
                continue
            band_attempts[band] += 1

        partner_board = build_team_draft_board(session, partner, available[:40], cache=cache)
        true_target = _partner_true_target(
            partner_board,
            available,
            partner_overall=partner_overall,
            clock_overall=overall,
        )
        if true_target is None:
            continue

        profile = _climb_profile(
            session,
            partner,
            overall=overall,
            partner_overall=partner_overall,
            true_target=true_target,
        )
        if profile.get("blocked"):
            continue
        willing = float(rng.random()) < float(profile.get("chance") or 0)
        # Each distance gets one real bidder so a later pick still shows after
        # the clubs sitting directly below you. Hoarders stay blocked above.
        if user_on_clock and not willing and not staged[_trade_down_band(slots_moved)]:
            willing = True
        if not willing:
            continue
        _stamp_climb(true_target, profile)

        partner_pick_id = str(future.get("pick_id") or "")
        exclude = {pid for pid in (on_clock_pick_id, partner_pick_id) if pid}
        sweeteners: List[Dict[str, Any]] = []
        sweetener_players: List[Any] = []
        creative = None
        if league is not None and team_by_id.get(partner) is not None:
            creative = _creative_package(
                session, league, team_by_id.get(partner), ctx=ctx, gap=float(gap), exclude=exclude,
                draft_year=int(state.get("draft_year") or getattr(session, "season_calendar_year", 2026) or 2026), rng=rng,
                hunger=float((profile or {}).get("desperate") or 0)
                + (0.25 if (true_target or {}).get("climb_motive") in ("their_guy", "fall_now", "hole", "window") else 0.0),
            )
        if creative is not None:
            sweeteners = list(creative.get("picks") or [])
            sweetener_players = list(creative.get("players") or [])
        elif league is not None:
            # Use the real chart gap — never inflate into a free future 2nd.
            sweet = _draft_swap_sweeteners(
                league,
                team_by_id.get(partner),
                ctx=ctx,
                gap=float(gap),
                exclude=exclude,
            )
            if sweet is None:
                creative = _stretch_package(
                    league,
                    team_by_id.get(partner),
                    ctx=ctx,
                    gap=float(gap),
                    exclude=exclude,
                    draft_year=int(state.get("draft_year") or getattr(session, "season_calendar_year", 2026) or 2026),
                )
                if creative is None:
                    continue
                sweeteners = list(creative.get("picks") or [])
                sweetener_players = list(creative.get("players") or [])
            else:
                sweeteners = list(sweet or [])
                # Near-equal slots may swap with no add-on; still require a real climb motive.
                if not sweeteners and gap >= 6.0:
                    continue
        elif gap > 18.0:
            # Unit tests / no registry: refuse absurd gaps without capital.
            continue

        future_round = int(future.get("round") or 1)
        assets_out = f"#{partner_overall} ({future_round}{_ordinal(future_round)} this year)"
        sweetener_ids = [str(r.get("pick_id") or "") for r in sweeteners if r.get("pick_id")]
        sweetener_labels = [_pick_display(r) for r in sweeteners]
        player_ids = [str(getattr(p, "id", "") or "") for p in sweetener_players]
        player_labels = []
        for p in sweetener_players:
            ident = getattr(p, "identity", None)
            nm = str(getattr(ident, "name", "") or "Prospect")
            pos = str(getattr(getattr(ident, "position", None), "value", getattr(ident, "position", "")) or "").split(".")[-1]
            try:
                from services.lineup_integrity import player_ovr

                player_labels.append(f"{nm} ({pos}, {int(getattr(ident, 'age', 0) or 0)}y, {round(player_ovr(p))} OVR)")
            except Exception:
                player_labels.append(nm)
        incoming = [assets_out, *sweetener_labels, *player_labels]

        candidates = _decoy_targets(true_target, available, rng)
        candidate_rows = [
            {
                "prospect_id": _entry_key(c),
                "name": str(c.get("name") or "Prospect"),
                "position": str(c.get("position") or ""),
            }
            for c in candidates
            if _entry_key(c)
        ]
        ask_label = f"#{overall} pick"
        need_label = str((true_target or {}).get("need_label") or "")
        need_detail = str((true_target or {}).get("need_detail") or "")
        need_pos = _need_position(need_label)

        paid = float((creative or {}).get("paid") or 0.0)
        package_style = (creative or {}).get("style") or ("picks" if sweeteners else "straight")
        grade = "Fair" if gap <= 8 else ("Lean +" if gap <= 14 else "Plus")
        value_letter = "B" if gap <= 8 else "B+"
        offer_style = "standard"
        if package_style == "stretch":
            grade = "Short"
            value_letter = "C+"
            offer_style = "stretch"
        elif user_on_clock and true_target and (sweeteners or sweetener_players):
            if paid >= gap * 1.35 or (rng.random() < 0.22 and gap >= 8):
                grade = "Steal"
                value_letter = "A"
                offer_style = "cant_refuse"
        urgency = "high" if overall <= 15 or (true_target or {}).get("climb_motive") in ("their_guy", "fall_now", "window", "hole") else "medium"
        true_key = _entry_key(true_target)
        candidate_intel = [
            _candidate_intel_row(
                c,
                need_pos=need_pos,
                rng=rng,
                emphasis=_entry_key(c) == true_key,
            )
            for c in candidates
        ]
        if (creative or {}).get("lopsided"):
            package_note = (
                f"Lopsided. They want the player badly enough to send about {paid:.0f} points "
                f"for a {gap:.0f}-point jump."
            )
            if grade not in ("Steal", "Short"):
                grade = "Steal"
                value_letter = "A"
                offer_style = "pay_up"
        elif package_style == "stretch":
            package_note = (
                f"Short offer. The chart gap is about {gap:.0f} and they can only come up with about {paid:.0f}."
            )
        elif package_style == "player":
            package_note = "They are adding a young player instead of another pick."
        elif package_style == "straight":
            package_note = "No extra capital. Their pick for yours."
        elif paid and gap:
            package_note = f"They are adding about {paid:.0f} points of extra capital on a {gap:.0f}-point slot gap."
        else:
            package_note = ""
        intel_lines = _build_intel_lines(
            partner_name=_team_name(session, partner),
            partner_overall=partner_overall,
            overall=overall,
            slots_moved=slots_moved,
            need_pos=need_pos,
            urgency=urgency,
            gap=float(gap),
            rng=rng,
            reason=str((true_target or {}).get("climb_reason") or ""),
            need_detail=need_detail,
            package_note=package_note,
        )
        value_meter: Dict[str, Any] = {}
        if user_on_clock and league is not None and on_clock == user_id:
            value_meter = _preview_trade_value_meter(
                user_id=user_id,
                partner_id=partner,
                pick_a=on_clock_pick_id,
                pick_b=partner_pick_id,
                sweetener_ids=sweetener_ids,
                league=league,
                team_by_id=team_by_id,
                ctx=ctx,
            )
        if grade not in ("Steal", "Short"):
            if (true_target or {}).get("climb_motive") in ("their_guy", "fall_now", "window", "hole") and slots_moved <= 8:
                offer_style = "desperate"
            elif float(gap) >= 12 and sweeteners:
                offer_style = "pay_up"
        offers.append(
            {
                "offer_id": _offer_id(overall, partner, partner_overall, on_clock_pick_id, partner_pick_id),
                "from_team_id": partner,
                "team_name": _team_name(session, partner),
                "to_team_id": on_clock,
                "partner_overall_pick": partner_overall,
                "slots_moved": slots_moved,
                "partner_pick_id": partner_pick_id,
                "on_clock_pick_id": on_clock_pick_id,
                "on_clock_overall_pick": overall,
                "offer_text": f"Trade down to #{partner_overall}",
                "assets_in": " · ".join(incoming),
                "incoming_assets": incoming,
                "outgoing_assets": [ask_label],
                "sweetener_pick_ids": sweetener_ids,
                "sweetener_labels": sweetener_labels + player_labels,
                "sweetener_player_ids": player_ids,
                "package_style": package_style,
                "slot_value_gap": round(gap, 2),
                # Fogged: FE shows candidates only — do not surface the true name.
                "target_candidates": candidate_rows,
                "candidate_intel": candidate_intel,
                "intel_lines": intel_lines,
                "pitch_headline": str((true_target or {}).get("motive_label") or f"Move back to #{partner_overall}"),
                "true_target_prospect_id": true_key,
                "target_prospect_id": true_key,
                "target_prospect_name": None,
                "value": grade,
                "value_grade": value_letter,
                "risk": "Only one rumored name is their real target",
                "urgency": urgency,
                "urgency_label": "On the phone" if urgency == "high" else "Monitoring",
                "reason": str((true_target or {}).get("climb_motive") or "trade_down"),
                "reason_headline": str((true_target or {}).get("climb_reason") or "Board priority still on the table"),
                "motive_label": str((true_target or {}).get("motive_label") or "Board priority"),
                "philosophy_fit": True,
                "user_on_clock": user_on_clock,
                "trade_down": True,
                "offer_style": offer_style,
                "value_meter": value_meter,
                "partner_board_rank": (true_target or {}).get("team_board_rank"),
                "need_position": need_pos or None,
            }
        )
        seen_partners.add(partner)
        if user_on_clock:
            staged[_trade_down_band(slots_moved)].append(offers.pop())
            if all(len(staged[b]) >= _USER_BAND_CAPS[b] for b in _USER_BAND_CAPS):
                break
        elif len(offers) >= max_offers:
            break

    if user_on_clock:
        offers = _mix_trade_down_bands(staged, max_offers)

    state["trade_offers"] = offers
    state["draft_day_trade_offers"] = offers
    state["pick_trade_offers"] = offers
    try:
        session.draft_state = state
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return offers
