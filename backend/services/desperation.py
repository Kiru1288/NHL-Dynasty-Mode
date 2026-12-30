"""Need-driven "offer you can't refuse" trades.

A desperate offer exists only when a CPU club has a concrete hole and the user's
asset fills it. The daily roll may choose *when* a qualifying club calls. It never
decides that a club is desperate, and it never invents the price.

Needs are computed once per team per day and cached on the session. The cache key
includes the roster, injury clock, cap space and points, so a trade, a call-up or
a player coming off IR drops the need the same day.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

_log = logging.getLogger(__name__)

# A missing body in the lineup model. Same stand-in lineup_impact uses.
_EMPTY_SLOT_OVR = 60.0
# 84 games across ~26 weeks. Injury length is stored as games remaining, not weeks.
_GAMES_PER_WEEK = 84.0 / 26.0
_THREE_WEEKS_GAMES = 10  # 3 * 84/26, rounded up
# The hole and the player who fills it both have to clear this OVR gap.
LINEUP_GAIN_MIN = 4.0
# Playoff-median gap that counts as "clearly below".
CLEAR_BELOW_OVR = 4.0
PREMIUM_CAP = 0.20
HARD_CAP = 1.20
VALUE_EPS = 0.5
# Cap crisis: qualifying offers have to miss by at least this much.
_QO_SHORTFALL_M = 1.0

KINDS = ("INJURY_HOLE", "CONTENDER_GAP", "CAP_CRISIS", "DRAFT_TARGET")
SLOTS = ("C", "W", "LD", "RD", "G")


def premium_pct(severity: float) -> float:
    """4% at no urgency, 20% at full urgency. Hard cap is 1.2× the asset."""
    sev = max(0.0, min(1.0, float(severity or 0.0)))
    return min(PREMIUM_CAP, 0.04 + 0.16 * sev)


def need_severity(
    *,
    lineup_gain: float,
    standings_pressure: float,
    days_to_deadline: Optional[float],
    injury_weeks: float,
) -> float:
    """Blend the four real inputs into 0..1.

    ``lineup_gain`` is OVR points (the hole, or how far a slot sits under the
    playoff median, or millions of cap they cannot cover). ``standings_pressure``
    is already 0..1. Deadline pressure fades in over the last 30 days. Injury
    length is in weeks. No lookup table — each term is clamped, then weighted.
    """
    gain = max(0.0, min(1.0, float(lineup_gain or 0.0) / 12.0))
    stand = max(0.0, min(1.0, float(standings_pressure or 0.0)))
    if days_to_deadline is None:
        dead = 0.0
    else:
        dead = max(0.0, min(1.0, (30.0 - float(days_to_deadline)) / 30.0))
    inj = max(0.0, min(1.0, float(injury_weeks or 0.0) / 12.0))
    return max(0.0, min(1.0, 0.42 * gain + 0.28 * stand + 0.18 * dead + 0.12 * inj))


def overpay_ceiling(received: float, severity: float) -> float:
    """Most the CPU may give, in trade value, for what they receive."""
    got = max(0.0, float(received or 0.0))
    return got * min(HARD_CAP, 1.0 + premium_pct(severity))


def package_sane(given: float, received: float, severity: float) -> bool:
    """Upper bound. Their need-weighted price for the asset is the same ceiling:
    they gain when what they give does not clear it.
    """
    got = float(received or 0.0)
    if got <= 0.0:
        return False
    return float(given or 0.0) <= overpay_ceiling(got, severity) + VALUE_EPS


def whole_round_upgrade_allowed(
    *,
    cpu_round: Optional[int],
    user_round: Optional[int],
    cpu_slot: Optional[int],
    user_slot: Optional[int],
    severity: float,
) -> bool:
    """A 2nd → 1st jump is allowed only when the draft chart says the slots are that close.

    Unknown slots (November, a future pick) never justify jumping a round.
    """
    if cpu_round is None or user_round is None:
        return False
    if int(cpu_round) >= int(user_round):
        return True
    if not cpu_slot or not user_slot:
        return False
    try:
        from services.franchise_paths import ensure_simengine_path

        ensure_simengine_path()
        from app.sim_engine.trades.trade_value import slot_curve_value
    except Exception:
        return False
    given = float(slot_curve_value(int(cpu_slot)))
    got = float(slot_curve_value(int(user_slot)))
    if got <= 0.0:
        return False
    return given <= got * (1.0 + premium_pct(severity)) + VALUE_EPS


def _cursor(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or getattr(session, "calendar_idx", 0) or 0)


def _tid(team: Any) -> str:
    return str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")


def _ensure() -> None:
    from services.franchise_paths import ensure_simengine_path

    ensure_simengine_path()


def _ovr(player: Any) -> float:
    try:
        from services.lineup_integrity import player_ovr

        return float(player_ovr(player) or 0.0)
    except Exception:
        return 0.0


def _group(player: Any) -> str:
    try:
        _ensure()
        from app.sim_engine.trades.team_assessment import position_group

        return str(position_group(player) or "")
    except Exception:
        return ""


def _name(player: Any) -> str:
    ident = getattr(player, "identity", None)
    return str(getattr(ident, "name", None) or getattr(player, "name", "") or "a player")


def _pid(player: Any) -> str:
    return str(getattr(player, "id", None) or getattr(player, "player_id", "") or "")


def _games_out(player: Any) -> int:
    try:
        _ensure()
        from app.sim_engine.trades.trade_value import _injury_games_out

        return int(_injury_games_out(player) or 0)
    except Exception:
        try:
            return max(0, int(getattr(player, "_world_injury_games_remaining", 0) or 0))
        except (TypeError, ValueError):
            return 0


def _on_ltir(player: Any) -> bool:
    try:
        from services.roster_compliance import is_on_ltir

        return bool(is_on_ltir(player))
    except Exception:
        return bool(getattr(player, "on_ltir", False) or getattr(player, "is_ltir", False))


def _weeks(games: int, ltir: bool) -> float:
    g = max(int(games or 0), 24 if ltir and games < _THREE_WEEKS_GAMES else 0)
    return g / _GAMES_PER_WEEK


def _roster(team: Any) -> List[Any]:
    out: List[Any] = []
    seen = set()
    for attr in ("roster", "injured_reserve"):
        for p in list(getattr(team, attr, None) or []):
            if p is None or getattr(p, "retired", False):
                continue
            pid = _pid(p)
            if pid and pid in seen:
                continue
            if pid:
                seen.add(pid)
            out.append(p)
    return out


def _out_long(player: Any) -> bool:
    return _on_ltir(player) or _games_out(player) >= _THREE_WEEKS_GAMES


def _healthy(player: Any) -> bool:
    if _on_ltir(player) or _games_out(player) > 0:
        return False
    try:
        from services.lineup_integrity import is_injured

        if is_injured(player):
            return False
    except Exception:
        pass
    return True


def _standings_pressure(in_spot: bool, pts_back: Optional[int]) -> float:
    """0..1 from the actual points back of a playoff spot. In the spot is pressure, not safety."""
    if in_spot:
        return 0.85
    if pts_back is None:
        return 0.15
    if pts_back <= 4:
        return 0.62 + 0.08 * (4 - int(pts_back))
    return max(0.0, 0.35 - (int(pts_back) - 4) * 0.04)


def _role(position: str, rank: int) -> str:
    r = max(1, int(rank or 1))
    if position == "G":
        return "#1 G" if r <= 1 else f"#{r} G"
    return f"#{r} {position}"


_PLAIN_POS = {"G": "goalie", "C": "centre", "W": "winger", "LD": "left defenceman", "RD": "right defenceman"}
_PLAIN_SPOT = {"G": "in goal", "C": "at centre", "W": "on the wing", "LD": "on left defence", "RD": "on right defence"}
_PLAIN_RANK = {1: "best", 2: "second best", 3: "third best", 4: "fourth best"}


def plain_role(role: str) -> str:
    """"#1 RD" as a person says it: "their best right defenceman"."""
    num, _, pos = str(role or "").partition(" ")
    rank = _PLAIN_RANK.get(int(num[1:])) if num.startswith("#") and num[1:].isdigit() else None
    who = _PLAIN_POS.get(pos, pos or "player")
    return f"their {rank} {who}" if rank else f"a depth {who} for them"


def _plain_gap(pts: int) -> str:
    if int(pts) <= 0:
        return "They are level with the last playoff team"
    return f"They are {int(pts)} point{'s' if int(pts) != 1 else ''} out of a playoff spot"


def _plain_days(days: int) -> str:
    if int(days) <= 0:
        return "The deadline is today"
    return f"The deadline is in {int(days)} day{'s' if int(days) != 1 else ''}"


def _slot_rating(players: Sequence[Any], position: str) -> float:
    """OVR of the lineup slot a playoff club is judged on.

    C is the 2nd centre, W the 4th winger, each defence side its 2nd man,
    G the starter. A missing body is the empty-slot stand-in.
    """
    grp = [p for p in players if _healthy(p) and _group(p) == position]
    grp.sort(key=_ovr, reverse=True)
    index = {"C": 1, "W": 3, "LD": 1, "RD": 1, "G": 0}.get(position, 0)
    if len(grp) > index:
        return _ovr(grp[index])
    return _EMPTY_SLOT_OVR


def _rank_among(team: Any, player: Any, position: str, *, ignore_id: str = "") -> int:
    ovr = _ovr(player)
    better = 0
    for p in _roster(team):
        if _pid(p) == ignore_id or _pid(p) == _pid(player):
            continue
        if not _healthy(p) or _group(p) != position:
            continue
        if _ovr(p) > ovr + 0.05:
            better += 1
    return better + 1


def _premium_piece(player: Any, team: Any) -> bool:
    """Top-six forward, top-four defender, or the starting goalie on ``team``."""
    grp = _group(player)
    ovr = _ovr(player)
    mates = [p for p in _roster(team) if _pid(p) != _pid(player)]
    if grp == "G":
        others = [_ovr(p) for p in mates if _group(p) == "G"]
        return ovr + 0.05 >= (max(others) if others else 0.0)
    if grp in ("LD", "RD"):
        ds = sorted((_ovr(p) for p in mates if _group(p) in ("LD", "RD")), reverse=True)
        floor = ds[3] if len(ds) >= 4 else (ds[-1] if ds else 0.0)
        return ovr + 0.05 >= floor or _rank_among(team, player, grp) <= 4
    if grp in ("C", "W"):
        fs = sorted((_ovr(p) for p in mates if _group(p) in ("C", "W")), reverse=True)
        floor = fs[5] if len(fs) >= 6 else (fs[-1] if fs else 0.0)
        return ovr + 0.05 >= floor
    return False


def _cap_space_m(team: Any, session: Any = None) -> Optional[float]:
    """Usable cap room in millions. The synced team field when it is there, otherwise one snapshot."""
    for key in ("cap_space_m", "cap_space"):
        raw = getattr(team, key, None)
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    if session is None:
        return None
    tid = _tid(team)
    bag = getattr(session, "_desperation_cache", None)
    cached = (bag.get("cap") or {}).get(tid) if isinstance(bag, dict) else None
    if cached is not None:
        return float(cached)
    league = getattr(getattr(session, "sim", None), "league", None)
    try:
        _ensure()
        from app.sim_engine.economy.cap_engine import calculate_team_cap_snapshot

        snap = calculate_team_cap_snapshot(team, league=league) or {}
        val = float(snap.get("usableCapSpace"))
    except Exception:
        _log.debug("cap snapshot unavailable", exc_info=True)
        return None
    if isinstance(bag, dict):
        bag.setdefault("cap", {})[tid] = val
    return val


def _cap_hit_m(player: Any) -> float:
    try:
        _ensure()
        from app.sim_engine.economy.cap_engine import player_cap_hit_millions

        return float(player_cap_hit_millions(player) or 0.0)
    except Exception:
        return 0.0


def _qo_shortfall(team: Any, usable: float) -> float:
    """Millions of qualifying offers they cannot currently tender.

    Pending QOs live on ``team.rfa_rights``. A roster player whose contract is
    already at 0 years and whose rights are RFA counts too. Expiring deals that
    still have a year left are this season's cap, not a QO that is due.
    """
    due = 0.0
    seen = set()
    try:
        from services.contract_economy import (
            _contract_years_remaining,
            _ensure_rfa_rights_list,
            qualifying_offer_aav,
            resolved_rights_status,
        )
    except Exception:
        return 0.0
    try:
        rights = list(_ensure_rfa_rights_list(team) or [])
    except Exception:
        rights = []
    for entry in rights:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("status") or "").upper() == "RELEASED":
            continue
        pid = str(entry.get("player_id") or "")
        if pid:
            seen.add(pid)
        try:
            qo = float(entry.get("qualifying_offer_aav_m") or 0.0)
        except (TypeError, ValueError):
            qo = 0.0
        if qo <= 0.0:
            try:
                qo = float(qualifying_offer_aav(float(entry.get("previous_aav_m") or 0.0)))
            except (TypeError, ValueError):
                qo = 0.0
        due += max(0.0, qo)
    for p in _roster(team):
        pid = _pid(p)
        if pid and pid in seen:
            continue
        try:
            yrs = int(_contract_years_remaining(p) or 0)
        except Exception:
            yrs = 1
        if yrs > 0:
            continue
        try:
            if str(resolved_rights_status(p) or "").upper() != "RFA":
                continue
        except Exception:
            continue
        due += _cap_hit_m(p)
    return max(0.0, due - max(0.0, float(usable)))


def _core_ids(team: Any) -> Dict[str, str]:
    """id -> band for top-6 F / top-4 D / starting G, injured players included."""
    fwds = sorted((p for p in _roster(team) if _group(p) in ("C", "W")), key=_ovr, reverse=True)
    defs = sorted((p for p in _roster(team) if _group(p) in ("LD", "RD")), key=_ovr, reverse=True)
    gs = sorted((p for p in _roster(team) if _group(p) == "G"), key=_ovr, reverse=True)
    out: Dict[str, str] = {}
    for i, p in enumerate(fwds[:6]):
        out[_pid(p)] = "F"
    for i, p in enumerate(defs[:4]):
        out[_pid(p)] = "D"
    if gs:
        out[_pid(gs[0])] = "G"
    return out


def _next_man(team: Any, injured: Any) -> Any:
    grp = _group(injured)
    best = None
    best_ovr = -1.0
    for p in _roster(team):
        if _pid(p) == _pid(injured) or not _healthy(p) or _group(p) != grp:
            continue
        o = _ovr(p)
        if o > best_ovr:
            best, best_ovr = p, o
    return best


def _injury_needs(team: Any, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    core = _core_ids(team)
    tid = _tid(team)
    days = ctx.get("days_left")
    pressure = _standings_pressure(bool(ctx.get("in_playoff", {}).get(tid)), ctx.get("pts_back", {}).get(tid))
    needs = []
    for p in _roster(team):
        pid = _pid(p)
        if pid not in core or not _out_long(p):
            continue
        nxt = _next_man(team, p)
        repl = _ovr(nxt) if nxt is not None else _EMPTY_SLOT_OVR
        drop = _ovr(p) - repl
        if drop < LINEUP_GAIN_MIN:
            continue
        grp = _group(p)
        if grp not in SLOTS:
            continue
        games = _games_out(p)
        ltir = _on_ltir(p)
        weeks = _weeks(games, ltir)
        band = core[pid]
        rank = 1
        peers = [
            q for q in _roster(team)
            if (band == "G" and _group(q) == "G")
            or (band == "D" and _group(q) in ("LD", "RD"))
            or (band == "F" and _group(q) in ("C", "W"))
        ]
        peers.sort(key=_ovr, reverse=True)
        for i, q in enumerate(peers):
            if _pid(q) == pid:
                rank = i + 1
                break
        lost = _role(grp if band != "G" else "G", rank)
        weeks_n = max(3, int(round(weeks)))
        if ltir:
            bits = [f"They lost {_name(p)}, {plain_role(lost)}, for {weeks_n} weeks (long-term injury list)"]
        else:
            bits = [f"They lost {_name(p)}, {plain_role(lost)}, for {weeks_n} weeks"]
        pts = ctx.get("pts_back", {}).get(tid)
        if ctx.get("in_playoff", {}).get(tid):
            bits.append("They are in a playoff spot")
        elif isinstance(pts, int) and pts <= 4:
            bits.append(_plain_gap(pts))
        if isinstance(days, int) and 0 <= days <= 30:
            bits.append(_plain_days(days))
        sev = need_severity(
            lineup_gain=drop,
            standings_pressure=pressure,
            days_to_deadline=days if isinstance(days, (int, float)) else None,
            injury_weeks=weeks,
        )
        exp = _cursor_from(ctx) + max(7, int(games or 0) * 2 or int(weeks * 7))
        needs.append({
            "kind": "INJURY_HOLE",
            "position": grp,
            "severity": round(sev, 3),
            "reason_text": ". ".join(bits) + ".",
            "expires_day": exp,
            "replacement_ovr": round(repl, 2),
            "injured_id": pid,
            "lineup_gain": round(drop, 2),
        })
    return needs


def _contender_needs(team: Any, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    days = ctx.get("days_left")
    if not isinstance(days, int) or days < 0 or days > 30:
        return []
    if not ctx.get("standings_ok"):
        return []
    tid = _tid(team)
    in_spot = bool(ctx.get("in_playoff", {}).get(tid))
    pts = ctx.get("pts_back", {}).get(tid)
    if not in_spot and not (isinstance(pts, int) and pts <= 4):
        return []
    medians = ctx.get("slot_median") or {}
    if not medians:
        return []
    players = _roster(team)
    pressure = _standings_pressure(in_spot, pts if isinstance(pts, int) else None)
    best = None
    for pos in SLOTS:
        med = medians.get(pos)
        if med is None:
            continue
        slot = _slot_rating(players, pos)
        gap = float(med) - slot
        if gap < CLEAR_BELOW_OVR:
            continue
        if best is None or gap > best[0]:
            best = (gap, pos, slot, float(med))
    if best is None:
        return []
    gap, pos, slot, med = best
    where = "They are in a playoff spot" if in_spot else _plain_gap(int(pts))
    text = f"Most playoff teams are much better {_PLAIN_SPOT.get(pos, 'there')}. {where}. {_plain_days(days)}."
    sev = need_severity(
        lineup_gain=gap,
        standings_pressure=pressure,
        days_to_deadline=days,
        injury_weeks=0.0,
    )
    return [{
        "kind": "CONTENDER_GAP",
        "position": pos,
        "severity": round(sev, 3),
        "reason_text": text,
        "expires_day": _cursor_from(ctx) + max(1, int(days)),
        "replacement_ovr": round(slot, 2),
        "median_ovr": round(med, 2),
        "lineup_gain": round(gap, 2),
    }]


def _shed_candidates(team: Any, hole_m: float) -> List[Dict[str, Any]]:
    core = set(_core_ids(team))
    rows = []
    for p in _roster(team):
        pid = _pid(p)
        if not pid or pid in core or not _healthy(p):
            continue
        if _group(p) not in SLOTS and _group(p) not in ("C", "W", "LD", "RD", "G"):
            continue
        hit = _cap_hit_m(p)
        if hit < 1.0:
            continue
        rows.append({"id": pid, "name": _name(p), "cap_m": round(hit, 3), "ovr": round(_ovr(p), 1)})
    # Prefer the contract that actually covers the hole, then the cheaper one.
    rows.sort(key=lambda r: (0 if r["cap_m"] + 0.05 >= hole_m else 1, r["cap_m"]))
    return rows[:6]


def _cap_needs(team: Any, session: Any, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    usable = _cap_space_m(team, session)
    if usable is None:
        return []
    over = max(0.0, -float(usable))
    short = _qo_shortfall(team, float(usable))
    if over < 0.05 and short < _QO_SHORTFALL_M:
        return []
    hole = max(over, short)
    shed = _shed_candidates(team, hole)
    if not shed:
        return []
    tid = _tid(team)
    days = ctx.get("days_left")
    pressure = _standings_pressure(bool(ctx.get("in_playoff", {}).get(tid)), ctx.get("pts_back", {}).get(tid))
    if over >= 0.05 and short >= _QO_SHORTFALL_M:
        text = f"Over the cap by ${over:.1f}M, and ${short:.1f}M short of what it takes to keep their own free agents"
    elif over >= 0.05:
        text = f"Over the cap by ${over:.1f}M"
    else:
        have = max(0.0, float(usable))
        text = f"They cannot keep their own free agents. That takes ${short + have:.1f}M and they have ${have:.1f}M"
    sev = need_severity(
        lineup_gain=hole,
        standings_pressure=pressure,
        days_to_deadline=days if isinstance(days, (int, float)) else None,
        injury_weeks=0.0,
    )
    return [{
        "kind": "CAP_CRISIS",
        "position": "",
        "severity": round(sev, 3),
        "reason_text": text,
        "expires_day": _cursor_from(ctx) + 45,
        "shed": shed,
        "hole_m": round(hole, 2),
        "over_m": round(over, 2),
    }]


def _draft_needs(team: Any, session: Any, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not ctx.get("draft_live"):
        return []
    state = getattr(session, "draft_state", None) or {}
    if not isinstance(state, dict) or not state.get("draft_started") or state.get("draft_completed"):
        return []
    order = [s for s in list(state.get("draft_order") or []) if isinstance(s, dict)]
    if not order:
        return []
    try:
        current = int(state.get("overall_pick") or 1)
    except (TypeError, ValueError):
        current = 1
    user_tid = str(getattr(session, "user_team_id", "") or "")
    tid = _tid(team)
    if not user_tid or tid == user_tid:
        return []

    def owner(slot: Dict[str, Any]) -> str:
        league = getattr(getattr(session, "sim", None), "league", None)
        reg = getattr(league, "draft_pick_registry", None) if league is not None else None
        row = reg.get(str(slot.get("pick_id") or "")) if isinstance(reg, dict) else None
        if isinstance(row, dict):
            return str(row.get("current_owner_team_id") or row.get("owner_team_id") or slot.get("team_id") or "")
        return str(slot.get("team_id") or "")

    def overall(slot: Dict[str, Any]) -> int:
        try:
            return int(slot.get("overall_pick") or 0)
        except (TypeError, ValueError):
            return 0

    theirs = None
    user_picks = []
    for slot in order:
        ov = overall(slot)
        if ov < current:
            continue
        who = owner(slot)
        if theirs is None and who == tid:
            theirs = slot
        if who == user_tid:
            user_picks.append(slot)
    if theirs is None or not user_picks:
        return []
    their_ov = overall(theirs)
    ahead = [s for s in user_picks if 0 < overall(s) < their_ov]
    if not ahead:
        return []
    top = _top_prospect(session, tid, state)
    if not top:
        return []
    # The pick they would actually climb to: the soonest one still ahead of them.
    ahead.sort(key=overall)
    climb = ahead[0]
    slots_back = their_ov - overall(climb)
    # Closer to their guy = more urgent. 16 slots away is the far end of the blend.
    urgency = max(0.0, min(1.0, 1.0 - max(0, slots_back - 1) / 16.0))
    sev = need_severity(
        lineup_gain=12.0 * urgency,
        standings_pressure=0.35,
        days_to_deadline=0.0,
        injury_weeks=0.0,
    )
    name = str(top.get("name") or "their top prospect")
    rank = top.get("rank")
    rank_bit = f" (their #{rank})" if rank else ""
    text = (
        f"Their board still has {name}{rank_bit} available"
        f" · your pick is #{overall(climb)} and theirs is #{their_ov}"
    )
    return [{
        "kind": "DRAFT_TARGET",
        "position": "",
        "severity": round(max(0.15, sev), 3),
        "reason_text": text,
        "expires_day": _cursor_from(ctx) + 1,
        "prospect_name": name,
        "user_pick_id": str(climb.get("pick_id") or ""),
        "user_pick_ids": [str(s.get("pick_id") or "") for s in ahead if s.get("pick_id")],
        "user_slot": overall(climb),
        "user_round": int(climb.get("round") or 0) or None,
        "cpu_pick_id": str(theirs.get("pick_id") or ""),
        "cpu_slot": their_ov,
        "cpu_round": int(theirs.get("round") or 0) or None,
    }]


def _top_prospect(session: Any, team_id: str, state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The club's own top remaining prospect. No public-board substitute."""
    bag = getattr(session, "_desperation_cache", None)
    key = f"{team_id}:{state.get('overall_pick')}:{len(state.get('drafted_prospect_ids') or [])}"
    if isinstance(bag, dict):
        hit = (bag.get("draft_top") or {}).get(key)
        if hit is not None:
            return hit or None
    drafted = {str(x) for x in (state.get("drafted_prospect_ids") or [])}
    available = []
    for e in list(state.get("public_draft_board") or []):
        if not isinstance(e, dict):
            continue
        ids = {str(e.get("key") or ""), str(e.get("prospect_id") or ""), str(e.get("player_id") or "")}
        ids.discard("")
        if ids & drafted:
            continue
        available.append(e)
    top: Optional[Dict[str, Any]] = None
    if available:
        try:
            from services.draft_team_identity import score_available_for_team

            cache = state.get("_cache") if isinstance(state.get("_cache"), dict) else {}
            try:
                ov = int(state.get("overall_pick") or 1)
            except (TypeError, ValueError):
                ov = 1
            scored = score_available_for_team(session, str(team_id), ov, available, cache)
            if scored:
                _score, entry, row = scored[0]
                top = {
                    "name": str(entry.get("name") or entry.get("player_name") or "their top prospect"),
                    "rank": row.get("private_rank") or entry.get("rank"),
                    "id": str(entry.get("key") or entry.get("prospect_id") or ""),
                }
        except Exception:
            _log.debug("draft board unavailable for desperation", exc_info=True)
            top = None
    if isinstance(bag, dict):
        bag.setdefault("draft_top", {})[key] = top or {}
    return top


def _cursor_from(ctx: Dict[str, Any]) -> int:
    try:
        return int(ctx.get("day") or 0)
    except (TypeError, ValueError):
        return 0


def _league_context(session: Any) -> Dict[str, Any]:
    """Standings, deadline and playoff-slot medians. Once per day."""
    day = _cursor(session)
    bag = getattr(session, "_desperation_cache", None)
    if isinstance(bag, dict) and bag.get("day") == day and isinstance(bag.get("league"), dict):
        return bag["league"]
    ctx: Dict[str, Any] = {
        "day": day,
        "days_left": None,
        "in_playoff": {},
        "pts_back": {},
        "playoff_label": {},
        "slot_median": {},
        "standings_ok": False,
        "draft_live": False,
    }
    league = getattr(getattr(session, "sim", None), "league", None)
    try:
        _ensure()
        from app.sim_engine.trades.trade_deadline import days_to_deadline

        max_d = max(40, int(getattr(session, "nhl_regular_season_last_index", 0) or 0))
        ctx["days_left"] = int(days_to_deadline(league, day, max_d))
    except Exception:
        _log.debug("deadline unavailable for desperation", exc_info=True)
    standings = getattr(session, "standings", None)
    teams = list(getattr(league, "teams", None) or [])
    if standings is not None and hasattr(standings, "playoff_status_map"):
        try:
            status = standings.playoff_status_map() or {}
            backs = standings.games_back_maps() if hasattr(standings, "games_back_maps") else {}
            ctx["standings_ok"] = True
            for tid, row in status.items():
                if not isinstance(row, dict):
                    continue
                key = str(tid)
                ctx["in_playoff"][key] = bool(row.get("is_playoff_team"))
                ctx["playoff_label"][key] = str(row.get("playoff_label") or "")
                back = (backs.get(tid) or backs.get(key) or {}) if isinstance(backs, dict) else {}
                pts = back.get("points_back_wildcard")
                if pts is not None:
                    ctx["pts_back"][key] = int(pts)
                elif row.get("is_playoff_team"):
                    ctx["pts_back"][key] = 0
        except Exception:
            _log.debug("standings unavailable for desperation", exc_info=True)
    if ctx["standings_ok"] and teams:
        samples: Dict[str, List[float]] = {p: [] for p in SLOTS}
        by_id = {_tid(t): t for t in teams}
        for tid, team in by_id.items():
            if not ctx["in_playoff"].get(tid):
                continue
            players = _roster(team)
            for pos in SLOTS:
                samples[pos].append(_slot_rating(players, pos))
        medians = {}
        for pos, vals in samples.items():
            if len(vals) < 4:
                continue
            ordered = sorted(vals)
            mid = len(ordered) // 2
            if len(ordered) % 2:
                medians[pos] = ordered[mid]
            else:
                medians[pos] = (ordered[mid - 1] + ordered[mid]) / 2.0
        ctx["slot_median"] = medians
    state = getattr(session, "draft_state", None) or {}
    draft_done = bool(getattr(session, "draft_completed", False))
    ctx["draft_live"] = bool(isinstance(state, dict) and state.get("draft_started") and not state.get("draft_completed") and not draft_done)
    if not isinstance(bag, dict) or bag.get("day") != day:
        bag = {"day": day, "teams": {}, "draft_top": {}}
        try:
            session._desperation_cache = bag
        except Exception:
            bag = None
    if isinstance(bag, dict):
        bag["league"] = ctx
    return ctx


def needs_for_team(team: Any, session: Any, ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The qualifying needs for one club. Empty when nothing concrete is wrong."""
    if team is None:
        return []
    needs: List[Dict[str, Any]] = []
    try:
        needs.extend(_injury_needs(team, ctx))
    except Exception:
        _log.debug("injury need failed", exc_info=True)
    try:
        needs.extend(_contender_needs(team, ctx))
    except Exception:
        _log.debug("contender need failed", exc_info=True)
    try:
        needs.extend(_cap_needs(team, session, ctx))
    except Exception:
        _log.debug("cap need failed", exc_info=True)
    try:
        needs.extend(_draft_needs(team, session, ctx))
    except Exception:
        _log.debug("draft need failed", exc_info=True)
    day = _cursor_from(ctx)
    return [n for n in needs if int(n.get("expires_day") or 0) >= day]


def _team_sig(session: Any, team: Any) -> tuple:
    standings = getattr(session, "standings", None)
    pts = None
    records = getattr(standings, "records", None) if standings is not None else None
    if isinstance(records, dict):
        rec = records.get(_tid(team))
        if rec is not None:
            try:
                pts = int(getattr(rec, "points", 0) or 0)
            except (TypeError, ValueError):
                pts = None
    cap = _cap_space_m(team, session)
    rows = []
    for p in _roster(team):
        rows.append((_pid(p), _games_out(p), _on_ltir(p)))
    rights = getattr(team, "rfa_rights", None)
    n_rights = len(rights) if isinstance(rights, list) else 0
    state = getattr(session, "draft_state", None) or {}
    draft_key = (
        bool(isinstance(state, dict) and state.get("draft_started")),
        state.get("overall_pick") if isinstance(state, dict) else None,
        len(state.get("drafted_prospect_ids") or []) if isinstance(state, dict) else 0,
    )
    return (pts, None if cap is None else round(cap, 2), n_rights, draft_key, tuple(rows))


def cached_team_needs(session: Any, team: Any) -> List[Dict[str, Any]]:
    """``detect_desperation`` memoized for this calendar day and this roster."""
    day = _cursor(session)
    bag = getattr(session, "_desperation_cache", None)
    if not isinstance(bag, dict) or bag.get("day") != day:
        bag = {"day": day, "teams": {}, "draft_top": {}}
        try:
            session._desperation_cache = bag
        except Exception:
            _log.debug("desperation cache not stored", exc_info=True)
    tid = _tid(team)
    sig = _team_sig(session, team)
    hit = (bag.get("teams") or {}).get(tid) if isinstance(bag, dict) else None
    if isinstance(hit, dict) and hit.get("sig") == sig:
        return list(hit.get("needs") or [])
    needs = detect_desperation(team, session)
    if isinstance(bag, dict):
        bag.setdefault("teams", {})[tid] = {"sig": sig, "needs": needs}
    return needs


def detect_desperation(team: Any, session: Any) -> List[Dict[str, Any]]:
    """Needs that can produce an offer you can't refuse. See module docstring."""
    ctx = _league_context(session)
    return needs_for_team(team, session, ctx)


def _on_nhl_roster(team: Any, player: Any) -> bool:
    pid = _pid(player)
    if not pid:
        return False
    for p in list(getattr(team, "roster", None) or []):
        if _pid(p) == pid:
            try:
                from services.lineup_integrity import is_dressable

                return bool(is_dressable(p))
            except Exception:
                return not bool(getattr(p, "in_minors", False) or getattr(p, "is_buried", False))
    return False


def player_fits_need(need: Dict[str, Any], player: Any, cpu_team: Any, user_team: Any) -> Optional[Dict[str, Any]]:
    """The user player fills this hole. Picks and non-NHL prospects never do."""
    kind = str(need.get("kind") or "")
    if kind not in ("INJURY_HOLE", "CONTENDER_GAP"):
        return None
    if not _on_nhl_roster(user_team, player):
        return None
    grp = _group(player)
    if grp != str(need.get("position") or ""):
        return None
    repl = float(need.get("replacement_ovr") or _EMPTY_SLOT_OVR)
    gain = _ovr(player) - repl
    if gain < LINEUP_GAIN_MIN:
        return None
    ignore = str(need.get("injured_id") or "")
    rank = _rank_among(cpu_team, player, grp, ignore_id=ignore)
    return {
        "lineup_gain": round(gain, 2),
        "role": _role(grp, rank),
        "premium_piece": _premium_piece(player, user_team),
    }


def pick_fits_need(need: Dict[str, Any], pick_id: str) -> bool:
    if str(need.get("kind") or "") != "DRAFT_TARGET":
        return False
    pid = str(pick_id or "")
    if not pid:
        return False
    ids = [str(x) for x in (need.get("user_pick_ids") or []) if x]
    if not ids and need.get("user_pick_id"):
        ids = [str(need.get("user_pick_id"))]
    return pid in ids


def dump_fits_need(need: Dict[str, Any], player_id: str, *, user_cap_room: float) -> Optional[Dict[str, Any]]:
    """CAP_CRISIS: the user can absorb this depth contract. They receive him plus a sweetener."""
    if str(need.get("kind") or "") != "CAP_CRISIS":
        return None
    for row in list(need.get("shed") or []):
        if str(row.get("id")) != str(player_id):
            continue
        hit = float(row.get("cap_m") or 0.0)
        if hit <= 0.0 or float(user_cap_room) + 0.05 < hit:
            return None
        return {"cap_m": hit, "name": row.get("name"), "hole_m": need.get("hole_m")}
    return None


def compose_reason(need: Dict[str, Any], *, extra: str = "") -> str:
    base = str(need.get("reason_text") or "").strip()
    extra = str(extra or "").strip()
    if base and extra:
        return f"{base} {extra}" if base.endswith(".") else f"{base}. {extra}"
    return base or extra


def public_desperation(need: Dict[str, Any], reason: str) -> Dict[str, Any]:
    return {
        "kind": str(need.get("kind") or ""),
        "severity": round(float(need.get("severity") or 0.0), 3),
        "reason": reason,
    }
