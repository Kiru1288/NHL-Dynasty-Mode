"""
Draft-day trade offer generation for the live entry draft floor.

Partners only climb when they have a real board priority still available who
might not fall to their slot. Every package is priced in one currency: what
the club trading down receives, via evaluate_pick_asset_value /
evaluate_player_asset_value. A club that cannot land inside its band does not
call. Target identity is fogged: three names are shown, one is real.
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


def _offer_id(
    overall: int,
    partner: str,
    partner_overall: int,
    pick_a: str,
    pick_b: str,
    extras: str = "",
) -> str:
    raw = f"{overall}:{partner}:{partner_overall}:{pick_a}:{pick_b}:{extras}"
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


# One currency: the ratio the club trading down receives. Hunger only raises the band.
# STANDARD is the default. PAY_UP when the partner is desperate or their guy is still
# first on the board. CANT_REFUSE is one card, and only for a short climb.
# Real floor trades land close to even: a club climbing a few spots adds a mid-round
# pick, not a basket. The old bands (up to 1.22 for "pay up", which nearly every
# climber qualified for) graded most cards Plus or Steal.
_BAND_STANDARD = (0.98, 1.09)
_BAND_PAY_UP = (1.04, 1.16)
_BAND_CANT_REFUSE = (1.18, 1.34)
_SWEETENER_MAX_ROUND = 4  # 5th-7th round picks are not draft-floor currency
_MAX_SWEETENERS = 2
_CONSOLIDATED_FLOOR = 0.93
_HARD_FLOOR = 0.98
_SWEETENER_CAP = 1.6
_COMBO_CAP = 200
_PLAYER_FLAVOUR = 0.20


def _grade_from_ratio(ratio: float) -> Tuple[str, str, str]:
    """Grade, letter, offer_style from the ratio that was actually paid."""
    if ratio >= 1.18:
        return "Steal", "A", "cant_refuse"
    if ratio >= 1.08:
        return "Plus", "A-", "pay_up"
    if ratio >= 1.03:
        return "Lean +", "B+", "standard"
    return "Fair", "B", "standard"


def _package_note(ratio: float) -> str:
    pct = int(round((float(ratio) - 1.0) * 100))
    if pct > 0:
        return f"They send about {pct}% more value than your pick is worth."
    if pct < 0:
        return f"They send about {abs(pct)}% less value than your pick is worth."
    return "They send about the same value as your pick is worth."


def _offer_band(
    desperate: float,
    board_rank: int,
    slots_moved: int,
    *,
    cant_used: bool,
) -> Tuple[str, Tuple[float, float]]:
    if (
        not cant_used
        and float(desperate) >= 0.6
        and int(board_rank) == 1
        and int(slots_moved) <= 10
    ):
        return "cant_refuse", _BAND_CANT_REFUSE
    if float(desperate) >= 0.35 or int(board_rank) == 1:
        return "pay_up", _BAND_PAY_UP
    return "standard", _BAND_STANDARD


def _user_value(
    asset: Any,
    ctx: Dict[str, Any],
    user_team: Any,
    partner_team: Any,
    league: Any,
) -> float:
    """Value of one asset to the club trading down (the side giving up the better pick).

    Picks: the user is the acquirer, the partner is the source, so a rebuilding
    partner does not mark up a pick they are giving away. Players use the same
    direction (source = partner, acquirer = user).
    """
    from app.sim_engine.trades.trade_value import evaluate_pick_asset_value, evaluate_player_asset_value

    if isinstance(asset, dict):
        row = evaluate_pick_asset_value(asset, user_team, partner_team, league, context=ctx)
    else:
        row = evaluate_player_asset_value(asset, partner_team, user_team, league, context=ctx)
    return float((row or {}).get("total") or 0.0)


def _clock_pick_row(slot: Dict[str, Any], draft_year: int) -> Dict[str, Any]:
    try:
        overall = int(slot.get("overall_pick") or slot.get("overall") or 0)
    except (TypeError, ValueError):
        overall = 0
    try:
        rnd = int(slot.get("round") or 0)
    except (TypeError, ValueError):
        rnd = 0
    if rnd < 1 and overall > 0:
        rnd = (overall - 1) // 32 + 1
    try:
        year = int(slot.get("year") or slot.get("draft_year") or draft_year)
    except (TypeError, ValueError):
        year = draft_year
    return {
        "pick_id": str(slot.get("pick_id") or ""),
        "year": year,
        "round": rnd or 1,
        "overall_pick": overall,
        "original_team_id": str(slot.get("original_team_id") or slot.get("team_id") or ""),
        "current_owner_team_id": str(slot.get("team_id") or slot.get("current_owner_team_id") or ""),
        "display": slot.get("display") or "",
    }


def _player_age(player: Any) -> int:
    try:
        return int(getattr(getattr(player, "identity", None), "age", None) or getattr(player, "age", 99) or 99)
    except (TypeError, ValueError):
        return 99


def _player_home(team: Any, player: Any) -> str:
    pid = str(getattr(player, "id", "") or "")
    if not pid:
        return ""
    for name, attr in (("prospect", "prospect_pool"), ("ahl", "ahl_roster"), ("nhl", "roster")):
        for other in getattr(team, attr, None) or []:
            if str(getattr(other, "id", "") or "") == pid:
                return name
    return ""


def _eligible_trade_down_player(team: Any, player: Any) -> bool:
    """Young prospect, AHL, or ELC only. NHL roster regulars stay off the card.

    Teams do not carry an untouchable list. The top three prospects by value
    are removed later, once they have been priced.
    """
    if player is None or getattr(player, "retired", False):
        return False
    if _player_age(player) > 23:
        return False
    home = _player_home(team, player)
    if home in ("prospect", "ahl"):
        return True
    if home != "nhl":
        return False
    try:
        from app.sim_engine.trades.trade_value import _is_elc_contract

        return bool(_is_elc_contract(player))
    except Exception:
        return False


def _user_can_absorb(user_team: Any, player: Any, league: Any, ctx: Dict[str, Any]) -> bool:
    """Cap, contract count, and roster room via the trade-rules helpers."""
    if user_team is None or player is None:
        return False
    try:
        from app.sim_engine.economy.cap_engine import can_trade_cap_fit, can_trade_contract_slots_fit
    except Exception:
        return False
    on_nhl = _player_home(
        ctx.get("_partner_team_for_home") or user_team,
        player,
    ) == "nhl"
    try:
        slots = can_trade_contract_slots_fit(user_team, [], [player])
        cap = can_trade_cap_fit(
            user_team,
            [],
            [player],
            league=league,
            roster_out_n=0,
            roster_in_n=1 if on_nhl else 0,
            calendar_cursor=int(ctx.get("calendar_cursor") or 0),
            regular_season_last_index=int(ctx.get("regular_season_last_index") or 192),
            deadline_phase=float(ctx.get("deadline_phase") or 0.0),
            season_label=ctx.get("season_label"),
        )
    except Exception:
        return False
    return bool(slots.get("ok")) and bool(cap.get("ok"))


def _choose_trade_down_combo(
    send: float,
    partner_value: float,
    picks: List[Dict[str, Any]],
    players: List[Dict[str, Any]],
    band: Tuple[float, float],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    """Smallest in-band package. Picks first, unless no pick combo fits or the flavour roll hits.

    ``picks`` and ``players`` are ``{"id", "value", "kind"}`` plus the source row/player.
    """
    if send <= 0:
        return None
    lo, hi = float(band[0]), float(band[1])
    needed = lo * send - partner_value
    one_cap = _SWEETENER_CAP * needed if needed > 0.05 else None

    def _consider(pool: List[Dict[str, Any]], *, require_player: bool) -> Optional[Tuple]:
        best = None
        base = partner_value / send
        if not require_player and lo <= base <= hi:
            best = (base - lo, 0, 0, ())
        seen = 0
        from itertools import combinations

        for size in range(1, _MAX_SWEETENERS + 1):
            for combo in combinations(pool, size):
                seen += 1
                if seen > _COMBO_CAP:
                    return best
                if require_player and not any(a.get("kind") == "player" for a in combo):
                    continue
                vals = [float(a.get("value") or 0.0) for a in combo]
                if one_cap is not None and any(v > one_cap + 1e-6 for v in vals):
                    continue
                ratio = (partner_value + sum(vals)) / send
                if ratio < lo or ratio > hi:
                    continue
                n_players = sum(1 for a in combo if a.get("kind") == "player")
                key = (ratio - lo, len(combo), n_players)
                if best is None or key < best[:3]:
                    best = (*key, combo)
        return best

    pick_best = _consider(picks, require_player=False)
    player_best = _consider(list(picks) + list(players), require_player=True) if players else None
    chosen = None
    if pick_best and player_best:
        chosen = player_best if rng.random() < _PLAYER_FLAVOUR else pick_best
    elif pick_best:
        chosen = pick_best
    elif player_best:
        chosen = player_best
    if chosen is None:
        return None
    combo = list(chosen[3])
    paid = sum(float(a.get("value") or 0.0) for a in combo)
    ratio = (partner_value + paid) / send
    return {
        "assets": combo,
        "ratio": ratio,
        "send": send,
        "recv": partner_value + paid,
        "partner_value": partner_value,
    }


def _build_trade_down_package(
    *,
    user_team: Any,
    partner_team: Any,
    league: Any,
    ctx: Dict[str, Any],
    send_pick: Dict[str, Any],
    partner_pick: Dict[str, Any],
    draft_year: int,
    exclude: set,
    band: Tuple[float, float],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    """One package whose ratio lands in ``band``, or None when the club cannot pay."""
    if partner_team is None or user_team is None:
        return None
    send_row = _clock_pick_row(send_pick, draft_year)
    partner_row = _clock_pick_row(partner_pick, draft_year)
    try:
        send = _user_value(send_row, ctx, user_team, partner_team, league)
        partner_value = _user_value(partner_row, ctx, user_team, partner_team, league)
    except Exception:
        return None
    if send <= 0:
        return None

    try:
        from app.sim_engine.trades.trade_pick_registry import get_team_owned_picks
    except Exception:
        return None
    tid = str(getattr(partner_team, "team_id", None) or getattr(partner_team, "id", "") or "")
    picks: List[Dict[str, Any]] = []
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
            if int(row.get("round") or 9) > _SWEETENER_MAX_ROUND:
                continue
        except (TypeError, ValueError):
            continue
        priced = dict(row)
        if not priced.get("year"):
            priced["year"] = yr
        try:
            val = _user_value(priced, ctx, user_team, partner_team, league)
        except Exception:
            continue
        if val > 0.5:
            picks.append({"kind": "pick", "id": pid, "value": val, "row": priced})
    picks.sort(key=lambda a: float(a["value"]))

    # Draft-floor deals are picks for picks. Prospects only ride along on a top-10
    # slot, where a club may not have the picks to cover the gap. (Pricing every prospect
    # first and then dropping them was most of the wait on each pick.)
    with_players = int(send_row.get("overall_pick") or 99) <= 10

    # No stored untouchable list on the team. Top-3 prospects by this same
    # value are the ones a club will not put in a sweetener.
    best_prospect: Dict[str, float] = {}
    for attr in () if not with_players else ("prospect_pool", "ahl_roster"):
        for p in getattr(partner_team, attr, None) or []:
            if not _eligible_trade_down_player(partner_team, p):
                continue
            pid = str(getattr(p, "id", "") or "")
            if not pid:
                continue
            try:
                val = _user_value(p, ctx, user_team, partner_team, league)
            except Exception:
                continue
            if val > 0.5:
                best_prospect[pid] = max(best_prospect.get(pid, 0.0), val)
    protected = {pid for pid, _v in sorted(best_prospect.items(), key=lambda t: -t[1])[:3]}

    absorb_ctx = dict(ctx)
    absorb_ctx["_partner_team_for_home"] = partner_team
    players: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for attr in ("prospect_pool", "ahl_roster", "roster") if with_players else ():
        for p in getattr(partner_team, attr, None) or []:
            pid = str(getattr(p, "id", "") or "")
            if not pid or pid in seen_ids or pid in protected:
                continue
            if not _eligible_trade_down_player(partner_team, p):
                continue
            try:
                val = _user_value(p, ctx, user_team, partner_team, league)
            except Exception:
                continue
            if val <= 0.5:
                continue
            seen_ids.add(pid)
            players.append({"kind": "player", "id": pid, "value": val, "player": p})
    players.sort(key=lambda a: float(a["value"]))

    # The combo only looks at the eight cheapest who fit: check the cap room on those.
    fits: List[Dict[str, Any]] = []
    for a in players:
        if len(fits) >= 8:
            break
        if _user_can_absorb(user_team, a["player"], league, absorb_ctx):
            fits.append(a)
    chosen = _choose_trade_down_combo(send, partner_value, picks[:14], fits, band, rng)
    if chosen is None:
        return None
    chosen["send_row"] = send_row
    chosen["partner_row"] = partner_row
    return chosen


def _ratio_from_breakdown(user_row: Dict[str, Any]) -> Tuple[float, float, float]:
    """Raw asset sums from the same evaluation. Consolidation is a second currency."""
    send = user_row.get("outgoing_raw_total")
    recv = user_row.get("incoming_raw_total")
    if send is None:
        send = sum(float(a.get("total") or 0.0) for a in (user_row.get("outgoing") or []) if isinstance(a, dict))
    if recv is None:
        recv = sum(float(a.get("total") or 0.0) for a in (user_row.get("incoming") or []) if isinstance(a, dict))
    send_f = float(send or 0.0)
    recv_f = float(recv or 0.0)
    ratio = (recv_f / send_f) if send_f > 0 else 0.0
    return send_f, recv_f, ratio


def _meter_from_evaluation(
    evaluation: Dict[str, Any],
    *,
    user_id: str,
    partner_id: str,
    ratio: float,
    send: float,
    recv: float,
    letter: str,
    note: str,
) -> Dict[str, Any]:
    vb = dict(evaluation.get("value_breakdown") or {})
    partner_row = vb.get(str(partner_id)) or {}
    return {
        "user_send_value": round(send, 2),
        "user_receive_value": round(recv, 2),
        "user_net": round(recv - send, 2),
        "fairness_gap": round(float(evaluation.get("fairness_gap") or 0.0), 2),
        "partner_net": round(float(partner_row.get("net") or 0.0), 2),
        "can_execute": bool(evaluation.get("can_execute")),
        "accepted": bool(evaluation.get("accepted")),
        "value_grade": letter,
        "summary": note,
        "value_ratio": round(ratio, 4),
    }


# CPU climbs stay inside a short window. The user desk reaches the end of the next round.
_CPU_TRADE_DOWN_SPAN = 24
_USER_BAND_CAPS = {"close": 4, "lower": 4, "deep": 4}
_USER_BAND_ATTEMPTS = {"close": 18, "lower": 22, "deep": 18}


def _user_trade_down_span(overall: int, order_len: int) -> int:
    """Partners may sit as far as the end of the next round, never past 96 slots."""
    rnd = (max(1, int(overall)) - 1) // 32 + 1
    next_end = min(int(order_len), 32 * (rnd + 1))
    return max(0, min(96, next_end - int(overall)))


def _ownership_sig(state: Dict[str, Any], league: Any, overall: int) -> str:
    """Hash of remaining order owners plus those clubs' registry picks."""
    order = list(state.get("draft_order") or [])
    slots = []
    owners = set()
    for slot in order[max(0, int(overall) - 1):]:
        pid = str(slot.get("pick_id") or "")
        owner = str(slot.get("team_id") or "")
        slots.append((pid, owner))
        if owner:
            owners.add(owner)
    owned: List[Tuple[str, str, int, int]] = []
    reg = getattr(league, "draft_pick_registry", None) if league is not None else None
    if isinstance(reg, dict):
        for pid, row in reg.items():
            if not isinstance(row, dict) or row.get("resolved"):
                continue
            owner = str(row.get("current_owner_team_id") or row.get("original_team_id") or "")
            if owner not in owners:
                continue
            try:
                yr = int(row.get("year") or 0)
                rnd = int(row.get("round") or 0)
            except (TypeError, ValueError):
                yr, rnd = 0, 0
            owned.append((str(row.get("pick_id") or pid), owner, yr, rnd))
        owned.sort()
    return format(_stable_hash((tuple(slots), tuple(owned))) & 0xFFFFFFFFFFFFFFFF, "x")


def trade_offers_cache_key(session: Any, state: Dict[str, Any]) -> str:
    overall = int(state.get("overall_pick") or 1)
    order = list(state.get("draft_order") or [])
    slot = order[overall - 1] if 1 <= overall <= len(order) else {}
    on_clock = str(slot.get("team_id") or state.get("current_team_id") or "")
    try:
        draft_year = int(state.get("draft_year") or getattr(session, "season_calendar_year", 0) or 0)
    except (TypeError, ValueError):
        draft_year = 0
    league = getattr(getattr(session, "sim", None), "league", None)
    sig = _ownership_sig(state, league, overall)
    return f"{draft_year}:{overall}:{on_clock}:{sig}"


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
    allow_cpu_late: bool = False,
) -> List[Dict[str, Any]]:
    from app.sim_engine.trades.trade_pick_registry import reconcile_once

    with reconcile_once(getattr(getattr(session, "sim", None), "league", None)):
        return _generate_draft_day_trade_offers(
            session, state, max_offers=max_offers, allow_cpu_late=allow_cpu_late
        )


def _generate_draft_day_trade_offers(
    session: Any,
    state: Optional[Dict[str, Any]] = None,
    *,
    max_offers: int = 3,
    allow_cpu_late: bool = False,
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

    # A CPU club on the clock can take calls through round 2 (the CPU swap path asks).
    early = overall <= (64 if allow_cpu_late else 32)
    user_on_clock = on_clock == user_id
    if not early and not user_on_clock:
        return list(state.get("trade_offers") or [])[:max_offers]

    league = getattr(getattr(session, "sim", None), "league", None)
    desk_key = trade_offers_cache_key(session, state)
    if state.get("trade_offers_key") == desk_key and "trade_offers" in state:
        return list(state.get("trade_offers") or [])[:max_offers]

    try:
        from services.franchise_entry_draft import (
            _available_entries,
            _ensure_draft_cache,
            _climb_profile,
            _stamp_climb,
            build_known_pick_slots,
            build_team_draft_board,
        )
        from services.franchise_sim import get_cached_draft_class_rankings
        from app.sim_engine.trades.cpu_trade_proposer import build_league_trade_context
        from app.sim_engine.trades.trade_evaluator import evaluate_trade_package, package_signature
    except Exception:
        return []

    board = get_cached_draft_class_rankings(session, session.sim)
    cache = _ensure_draft_cache(session, board)
    available = _available_entries(state, board)
    if len(available) < 5:
        return []

    team_by_id = dict(getattr(session, "team_by_id", None) or {})
    try:
        draft_year = int(state.get("draft_year") or getattr(session, "season_calendar_year", 2026) or 2026)
    except (TypeError, ValueError):
        draft_year = 2026
    rng = random.Random(_stable_hash((draft_year, overall, on_clock, desk_key.split(":")[-1])))

    ctx: Dict[str, Any] = {}
    try:
        if league is not None:
            ctx = build_league_trade_context(
                league,
                calendar_cursor=int(getattr(session, "calendar_cursor", 0) or 0),
                regular_season_last_index=int(getattr(session, "nhl_regular_season_last_index", 192) or 192),
                season_year=int(getattr(session, "season_calendar_year", 2025) or 2025),
            )
    except Exception:
        ctx = {}
    ctx["draft_day_trade"] = True
    ctx["draft_year"] = draft_year
    ctx["tradeable_draft_year"] = draft_year
    ctx["user_team_id"] = user_id
    try:
        ctx["known_pick_slots"] = build_known_pick_slots(session)
    except Exception:
        ctx["known_pick_slots"] = {}

    offers: List[Dict[str, Any]] = []
    seen_partners: set = set()
    staged: Dict[str, List[Dict[str, Any]]] = {"close": [], "lower": [], "deep": []}
    band_attempts = {"close": 0, "lower": 0, "deep": 0}
    cant_used = False
    on_clock_pick_id = str(slot.get("pick_id") or "")

    # Later slots that might pay to climb — never invent interest without a target.
    # The user desk reaches the end of the next round; CPU swaps stay nearby.
    span = _user_trade_down_span(overall, len(order)) if user_on_clock else _CPU_TRADE_DOWN_SPAN
    lookahead = order[overall : min(len(order), overall + span)]
    for future in lookahead:
        partner = str(future.get("team_id") or "")
        if not partner or partner == on_clock or partner in seen_partners:
            continue
        partner_overall = int(future.get("overall_pick") or 0)
        if partner_overall <= overall:
            continue

        slots_moved = partner_overall - overall

        if user_on_clock:
            band = _trade_down_band(slots_moved)
            if len(staged[band]) >= _USER_BAND_CAPS[band]:
                continue
            # Deep-band clubs that are not actually climbing do not use up a slot.
            if band != "deep" and band_attempts[band] >= _USER_BAND_ATTEMPTS[band]:
                continue
            if band != "deep":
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
        if not willing:
            continue
        try:
            board_rank = int((true_target or {}).get("team_board_rank") or 99)
        except (TypeError, ValueError):
            board_rank = 99
        desperate = float((profile or {}).get("desperate") or 0.0)
        # The deep band is only clubs that actually need to climb.
        if user_on_clock and slots_moved > 22 and desperate < 0.35 and board_rank > 2:
            continue
        if user_on_clock and _trade_down_band(slots_moved) == "deep":
            if band_attempts["deep"] >= _USER_BAND_ATTEMPTS["deep"]:
                continue
            band_attempts["deep"] += 1
        _stamp_climb(true_target, profile)

        partner_pick_id = str(future.get("pick_id") or "")
        exclude = {pid for pid in (on_clock_pick_id, partner_pick_id) if pid}
        tier_name, band = _offer_band(desperate, board_rank, slots_moved, cant_used=cant_used)
        receiver = team_by_id.get(on_clock)
        giver = team_by_id.get(partner)
        built = None
        if league is not None and receiver is not None and giver is not None:
            built = _build_trade_down_package(
                user_team=receiver,
                partner_team=giver,
                league=league,
                ctx=ctx,
                send_pick=slot,
                partner_pick=future,
                draft_year=draft_year,
                exclude=exclude,
                band=band,
                rng=rng,
            )
        if built is None:
            continue
        sweeteners = [a["row"] for a in built["assets"] if a.get("kind") == "pick"]
        sweetener_players = [a["player"] for a in built["assets"] if a.get("kind") == "player"]
        package = {
            on_clock: [{"type": "pick", "id": partner_pick_id, "team": partner}],
            partner: [{"type": "pick", "id": on_clock_pick_id, "team": on_clock}],
        }
        for row in sweeteners:
            package[on_clock].append({"type": "pick", "id": str(row.get("pick_id") or ""), "team": partner})
        for p in sweetener_players:
            package[on_clock].append({"type": "player", "id": str(getattr(p, "id", "") or ""), "team": partner})
        try:
            evaluation = evaluate_trade_package(
                package,
                league=league,
                team_by_id=team_by_id,
                context=ctx,
                user_team_id=on_clock if user_on_clock else None,
            )
        except Exception:
            continue
        if not evaluation.get("can_execute"):
            continue
        vb = dict(evaluation.get("value_breakdown") or {})
        # One currency: every asset priced from the side trading down (the builder's
        # numbers). The breakdown priced the pick going out from the climber's chair
        # (a contender's discount), so #11 for #19 + two 4ths read 1.16 instead of 1.05.
        send_v, recv_v = float(built["send"]), float(built["recv"])
        ratio = recv_v / send_v if send_v > 0 else 0.0
        lo, hi = band
        if ratio < _HARD_FLOOR or not (lo - 0.02 <= ratio <= hi + 0.02):
            continue
        # Quantity is not quality: the evaluator's consolidated view (extra pieces count
        # for less) must not have the club trading down losing much.
        mine = dict(vb.get(str(on_clock)) or {})
        try:
            cons_in = float(mine.get("incoming_total") or 0.0)
            cons_out = float(mine.get("outgoing_total") or 0.0)
        except (TypeError, ValueError):
            cons_in = cons_out = 0.0
        if cons_out > 0 and cons_in / cons_out < _CONSOLIDATED_FLOOR:
            continue
        validated_signature = package_signature(package)
        if tier_name == "cant_refuse":
            cant_used = True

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

        if sweetener_players and sweeteners:
            package_style = "player_plus_pick"
        elif sweetener_players:
            package_style = "player"
        elif sweeteners:
            package_style = "picks"
        else:
            package_style = "straight"
        grade, value_letter, offer_style = _grade_from_ratio(ratio)
        gap = float(built["send"]) - float(built["partner_value"])
        package_note = _package_note(ratio)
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
        value_meter = _meter_from_evaluation(
            evaluation,
            user_id=on_clock,
            partner_id=partner,
            ratio=ratio,
            send=send_v,
            recv=recv_v,
            letter=value_letter,
            note=package_note,
        )
        offers.append(
            {
                "offer_id": _offer_id(
                    overall,
                    partner,
                    partner_overall,
                    on_clock_pick_id,
                    partner_pick_id,
                    ",".join(sweetener_ids + player_ids),
                ),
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
                "value_ratio": round(ratio, 4),
                "user_send_value": round(send_v, 2),
                "user_receive_value": round(recv_v, 2),
                "value_letter": value_letter,
                "validated_signature": validated_signature,
                "trade_offers_key": desk_key,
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

    state["trade_offers_key"] = desk_key
    state["trade_offers"] = offers
    state["draft_day_trade_offers"] = offers
    state["pick_trade_offers"] = offers
    try:
        session.draft_state = state
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return offers
