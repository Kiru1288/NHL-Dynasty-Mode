"""Single source of truth for NHL active-roster compliance and capacity.

Active roster excludes retired, buried/minors, IR, and LTIR. Scratches still count.
Position codes unwrap Position enums ("Position.C" must never leak into comparisons).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

ACTIVE_ROSTER_MAX = 23
ACTIVE_ROSTER_MIN = 20
MIN_FORWARDS = 12
MIN_DEFENSE = 6
MIN_GOALIES = 2
# AHL clubs dress a full pro roster. The sim used to advance with an empty
# affiliate, so call-ups and development had nobody to draw from.
MIN_AHL_SKATERS = 18
MIN_AHL_FORWARDS = 12
MIN_AHL_DEFENSE = 6
MIN_AHL_GOALIES = 2

FORWARD_CODES = frozenset({"C", "LW", "RW", "W", "F"})
DEFENSE_CODES = frozenset({"D", "LD", "RD", "LHD", "RHD"})
GOALIE_CODES = frozenset({"G"})


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def position_code(player: Any) -> str:
    """Normalize player position to "C"/"LW"/"RW"/"D"/"G" (etc.)."""
    pos = _get(player, "position", None)
    if pos is None:
        ident = _get(player, "identity", None)
        pos = _get(ident, "position", None) if ident is not None else None
    if pos is None and isinstance(player, dict):
        pos = player.get("position")
    return str(getattr(pos, "value", pos) or "").strip().upper()


def position_bucket(player: Any) -> str:
    """Coarse bucket: F, D, G, or OTHER."""
    code = position_code(player)
    if code in FORWARD_CODES:
        return "F"
    if code in DEFENSE_CODES:
        return "D"
    if code in GOALIE_CODES:
        return "G"
    return "OTHER"


def _injury_status_token(player: Any) -> str:
    health = _get(player, "health", None)
    raw = (
        _get(player, "injury_status", None)
        or _get(health, "injury_status", None)
        or _get(player, "status", None)
        or ""
    )
    return str(getattr(raw, "value", raw) or "").strip().upper()


def is_retired(player: Any) -> bool:
    return bool(_get(player, "retired", False))


def is_buried_or_minors(player: Any) -> bool:
    return bool(
        _get(player, "is_buried", False)
        or _get(player, "buried", False)
        or _get(player, "in_minors", False)
    )


def is_on_ir(player: Any) -> bool:
    if bool(_get(player, "on_ir", False) or _get(player, "is_ir", False) or _get(player, "ir", False)):
        return True
    status = _injury_status_token(player)
    if status in ("IR", "INJURED_RESERVE", "INJURED-RESERVE"):
        return True
    # Plain INJURED / OUT without IR flag still occupies an active spot unless
    # the club has formally placed the player on IR/LTIR.
    return False


def is_on_ltir(player: Any) -> bool:
    if bool(
        _get(player, "on_ltir", False)
        or _get(player, "is_ltir", False)
        or _get(player, "ltir", False)
        or _get(player, "excluded_from_cap_while_ltir", False)
    ):
        return True
    status = _injury_status_token(player)
    return status in ("LTIR", "LONG_TERM_IR", "LONG-TERM IR")


_INACTIVE_FLAGS = (
    "retired", "is_buried", "buried", "in_minors",
    "on_ir", "is_ir", "ir",
    "on_ltir", "is_ltir", "ltir", "excluded_from_cap_while_ltir",
)
_INACTIVE_STATUSES = frozenset({
    "IR", "INJURED_RESERVE", "INJURED-RESERVE", "LTIR", "LONG_TERM_IR", "LONG-TERM IR",
})


def is_active_nhl_roster_player(player: Any) -> bool:
    """True when the player occupies one of the club's 23 active NHL spots."""
    if player is None:
        return False
    if isinstance(player, dict):
        if is_retired(player) or is_buried_or_minors(player) or is_on_ir(player) or is_on_ltir(player):
            return False
    else:
        # Same checks as the helpers above, inlined: a sim asks this ~20k times a day.
        # Straight from the instance: these are all plain attributes (``buried`` reads
        # ``is_buried``), and getattr's miss path was the hottest line in the sim.
        d = getattr(player, "__dict__", None)
        if type(d) is dict:
            if any(map(d.get, _INACTIVE_FLAGS)):
                # Old saves can hold a stale ``buried`` of their own; ``is_buried`` is the truth.
                if not (d.get("buried") and "is_buried" in d and not any(d.get(f) for f in _INACTIVE_FLAGS if f != "buried")):
                    return False
        else:
            for flag in _INACTIVE_FLAGS:
                if getattr(player, flag, False):
                    return False
        if _injury_status_token(player) in _INACTIVE_STATUSES:
            return False
        # Banned or on leave for the long haul: no roster spot, no cap hit, until he's cleared.
        if getattr(player, "_unavailable_long", False) and int(getattr(player, "_world_conduct_games_remaining", 0) or 0) > 0:
            return False
    loan_mode = str(getattr(player, "wjc_loan_mode", "") or "")
    if loan_mode == "full" or (
        getattr(player, "wjc_tournament_loan", False) and getattr(player, "_wjc_cap_exempt", False)
    ):
        return False
    return True


def iter_team_nhl_roster(team: Any) -> List[Any]:
    return list(_get(team, "roster", None) or [])


def iter_active_nhl_roster(team: Any) -> List[Any]:
    return [p for p in iter_team_nhl_roster(team)
            if is_active_nhl_roster_player(p) and not _player_on_injured_reserve_list(team, p)]


def _player_on_injured_reserve_list(team: Any, player: Any) -> bool:
    ir_list = list(_get(team, "injured_reserve", None) or [])
    if not ir_list or player is None:
        return False
    pid = str(_get(player, "id", "") or _get(player, "player_id", "") or "")
    if not pid:
        return player in ir_list
    for entry in ir_list:
        if entry is player:
            return True
        eid = str(_get(entry, "id", "") or _get(entry, "player_id", "") or "")
        if eid and eid == pid:
            return True
    return False


def summarize_team_roster_capacity(team: Any) -> Dict[str, Any]:
    """Roster + composition capacity for Trade Hub / Roster Check / Cap Ledger."""
    roster = iter_team_nhl_roster(team)
    active: List[Any] = []
    ir_players: List[Any] = []
    ltir_players: List[Any] = []
    buried = 0

    for p in roster:
        if is_retired(p):
            continue
        if is_buried_or_minors(p):
            buried += 1
            continue
        on_ir = is_on_ir(p) or _player_on_injured_reserve_list(team, p)
        on_ltir = is_on_ltir(p)
        if on_ltir:
            ltir_players.append(p)
            continue
        if on_ir:
            ir_players.append(p)
            continue
        if is_active_nhl_roster_player(p):
            active.append(p)

    forwards = sum(1 for p in active if position_bucket(p) == "F")
    defense = sum(1 for p in active if position_bucket(p) == "D")
    goalies = sum(1 for p in active if position_bucket(p) == "G")
    nhl_count = len(active)
    nhl_available = max(0, ACTIVE_ROSTER_MAX - nhl_count)
    ahl_count = len([p for p in (_get(team, "ahl_roster", None) or []) if not is_retired(p)])
    echl_count = len([p for p in (_get(team, "echl_roster", None) or []) if not is_retired(p)])

    return {
        "nhl_count": nhl_count,
        "nhl_max": ACTIVE_ROSTER_MAX,
        "nhl_min": ACTIVE_ROSTER_MIN,
        "nhl_available": nhl_available,
        "forwards": forwards,
        "defense": defense,
        "goalies": goalies,
        "composition": f"{forwards}F · {defense}D · {goalies}G",
        "ahl_count": ahl_count,
        "echl_count": echl_count,
        "active_roster_count": nhl_count,
        "active_roster_max": ACTIVE_ROSTER_MAX,
        "ir_count": len(ir_players),
        "ltir_count": len(ltir_players),
        "buried_count": buried,
        "raw_roster_count": len(roster),
        "min_forwards": MIN_FORWARDS,
        "min_defense": MIN_DEFENSE,
        "min_goalies": MIN_GOALIES,
    }


def summarize_team_contract_slots(team: Any, *, league: Any = None) -> Dict[str, Any]:
    """SPC / 50-slot usage — delegates to contract_economy so rules stay unified."""
    from services.contract_economy import (
        CONTRACT_SLOTS_LIMIT,
        validate_contract_slots,
        _count_team_contract_slots,
    )

    used = int(_count_team_contract_slots(team))
    limit = int(CONTRACT_SLOTS_LIMIT)
    slots = validate_contract_slots(team, league, additional=0) if team is not None else {}
    used = int(slots.get("contract_slots_used") or used)
    limit = int(slots.get("contract_slots_limit") or limit)
    return {
        "used": used,
        "limit": limit,
        "available": max(0, limit - used),
        "nhl_spcs_used": used,
        "ok": used <= limit,
    }


def evaluate_roster_compliance(
    team: Any,
    *,
    league: Any = None,
    sim: Any = None,
    season_year: Optional[int] = None,
    cap_snap: Optional[Dict[str, Any]] = None,
    cap_error: Optional[str] = None,
) -> Dict[str, Any]:
    """Full compliance evaluation used by Roster Check / generate-next-season."""
    from services.contract_economy import get_team_cap_snapshot_full

    capacity = summarize_team_roster_capacity(team)
    slots = summarize_team_contract_slots(team, league=league)

    blocking: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    nhl_count = int(capacity["nhl_count"])
    forwards = int(capacity["forwards"])
    defense = int(capacity["defense"])
    goalies = int(capacity["goalies"])

    if nhl_count > ACTIVE_ROSTER_MAX:
        blocking.append({
            "code": "roster_max",
            "message": f"Active NHL roster over limit ({nhl_count}/{ACTIVE_ROSTER_MAX})",
            "route": "roster",
        })
    if nhl_count < ACTIVE_ROSTER_MIN:
        blocking.append({
            "code": "roster_min",
            "message": f"Active NHL roster under minimum ({nhl_count}/{ACTIVE_ROSTER_MIN})",
            "route": "free_agency",
        })
    if forwards < MIN_FORWARDS:
        blocking.append({
            "code": "forward_depth",
            "message": f"Need at least {MIN_FORWARDS} forwards ({forwards})",
            "route": "free_agency",
        })
    if defense < MIN_DEFENSE:
        blocking.append({
            "code": "defense_depth",
            "message": f"Need at least {MIN_DEFENSE} defensemen ({defense})",
            "route": "free_agency",
        })
    if goalies < MIN_GOALIES:
        blocking.append({
            "code": "goalie_depth",
            "message": f"Need at least {MIN_GOALIES} goalies ({goalies})",
            "route": "free_agency",
        })

    resolved_cap = dict(cap_snap or {})
    if cap_error:
        blocking.append({
            "code": "cap_check_failed",
            "message": f"Cap check failed: {cap_error}",
            "route": "cap_ledger",
        })
    else:
        if not resolved_cap and team is not None:
            try:
                year = int(season_year or 2025)
                resolved_cap = get_team_cap_snapshot_full(team, league, sim, season_year=year) or {}
            except Exception as exc:
                blocking.append({
                    "code": "cap_check_failed",
                    "message": f"Cap check failed: {exc}",
                    "route": "cap_ledger",
                })
                resolved_cap = {}
        if resolved_cap:
            try:
                space = float(resolved_cap.get("usable_cap_space_m") or 0)
            except (TypeError, ValueError):
                space = 0.0
            if space < -0.01:
                blocking.append({
                    "code": "cap_over",
                    "message": f"Over salary cap by ${abs(space):.2f}M",
                    "route": "cap_ledger",
                })

    if not slots.get("ok", True):
        used = int(slots.get("used") or 0)
        limit = int(slots.get("limit") or 50)
        blocking.append({
            "code": "contract_slots",
            "message": f"Contract slots exceeded ({used}/{limit})",
            "route": "cap_ledger",
        })

    # Soft warnings for near-miss depth after hard mins are met.
    if forwards >= MIN_FORWARDS and forwards < MIN_FORWARDS + 2:
        warnings.append({
            "code": "forward_thin",
            "message": f"Forward depth thin ({forwards})",
            "route": "free_agency",
        })
    if defense >= MIN_DEFENSE and defense < MIN_DEFENSE + 1:
        warnings.append({
            "code": "defense_thin",
            "message": f"Defense depth thin ({defense})",
            "route": "free_agency",
        })
    if int(capacity.get("ir_count") or 0) or int(capacity.get("ltir_count") or 0):
        warnings.append({
            "code": "injury_reserve",
            "message": (
                f"IR {capacity.get('ir_count', 0)} · LTIR {capacity.get('ltir_count', 0)} "
                f"(excluded from active roster)"
            ),
            "route": "roster",
        })

    valid = len(blocking) == 0
    return {
        "valid": valid,
        "blocking": blocking,
        "warnings": warnings,
        "capacity": capacity,
        "contract_slots": slots,
        "cap_snapshot": resolved_cap,
        "nhl_roster_count": nhl_count,
        "forward_count": forwards,
        "defense_count": defense,
        "goalie_count": goalies,
        "ir_count": int(capacity.get("ir_count") or 0),
        "ltir_count": int(capacity.get("ltir_count") or 0),
        "contract_slots_used": int(slots.get("used") or 0),
        "contract_slots_limit": int(slots.get("limit") or 50),
        "payroll_m": resolved_cap.get("total_cap_hit_m"),
        "cap_space_m": resolved_cap.get("usable_cap_space_m"),
        "blocking_reasons": [b["message"] for b in blocking],
        "warning_reasons": [w["message"] for w in warnings],
        "issues": [b["message"] for b in blocking],
        "warning_messages": [w["message"] for w in warnings],
    }


def _promote_from_affiliate(team: Any, bucket: Optional[str]) -> bool:
    """Call up the best AHL player on an NHL contract (optionally at a position bucket F/D/G)."""
    try:
        from services.contract_economy import uses_nhl_contract_slot
        from services.lineup_integrity import is_injured
    except Exception:
        return False
    ahl = list(getattr(team, "ahl_roster", None) or [])
    pool = [
        p for p in ahl
        if not is_retired(p)
        and uses_nhl_contract_slot(p)
        and (bucket is None or position_bucket(p) == bucket)
        and not is_injured(p)
    ]
    if not pool:
        return False

    def _ovr(p: Any) -> float:
        try:
            v = p.ovr() if callable(getattr(p, "ovr", None)) else float(getattr(p, "ovr", 0) or 0)
            return float(v) * (99.0 if float(v) <= 1.5 else 1.0)
        except Exception:
            return 0.0

    pick = max(pool, key=_ovr)
    team.ahl_roster = [p for p in ahl if p is not pick]
    roster = list(getattr(team, "roster", None) or [])
    roster.append(pick)
    team.roster = roster
    for attr, val in (("in_minors", False), ("is_buried", False), ("roster_location", "nhl"), ("waiver_status", None)):
        try:
            setattr(pick, attr, val)
        except Exception:
            pass
    return True


def fill_team_roster_minimum(team: Any, rng: Any, *, is_user: bool = False) -> int:
    """Bring the NHL roster up to the minimum.

    First from the club's own AHL players on NHL contracts (best at the needed position).
    The user's club never gets generated players: ECHL-level fillers on the NHL roster
    wrecked roster counts and lineups; a shortfall is left to the GM (roster warnings).
    CPU clubs get a replacement-level body only when the affiliate has nobody.
    """
    if team is None or rng is None:
        return 0
    from app.sim_engine.entities.player import Position
    from app.sim_engine.league_hierarchy_bootstrap import _spawn_player

    added = 0
    used: set = set()
    for _ in range(18):
        cap = summarize_team_roster_capacity(team)
        if int(cap["nhl_count"]) >= ACTIVE_ROSTER_MAX:
            break
        need_g = int(cap["goalies"]) < MIN_GOALIES
        need_d = int(cap["defense"]) < MIN_DEFENSE
        need_f = int(cap["forwards"]) < MIN_FORWARDS
        short = int(cap["nhl_count"]) < ACTIVE_ROSTER_MIN
        if not (need_g or need_d or need_f or short):
            break
        bucket = "G" if need_g else ("D" if need_d else ("F" if need_f else None))
        if _promote_from_affiliate(team, bucket) or (bucket is None and _promote_from_affiliate(team, None)):
            added += 1
            continue
        if is_user:
            break
        if need_g:
            pos = Position.G
        elif need_d:
            pos = Position.D
        elif need_f or short:
            pos = rng.choice([Position.C, Position.LW, Position.RW])
        else:
            break
        player = _spawn_player(
            rng,
            pos=pos,
            ovr_lo=0.66,
            ovr_hi=0.74,
            age_lo=24,
            age_hi=33,
            used_names=used,
            league_players=[],
            pool_context="ahl",
        )
        aav = 0.85
        player.contract = {
            "type": "STANDARD",
            "contract_type": "STANDARD",
            "years": 1,
            "years_remaining": 1,
            "aav_m": aav,
            "cap_hit_m": aav,
            "salary_m": aav,
            "rights_status": "UFA",
            "source": "roster_minimum_fill",
        }
        player.aav_m = aav
        player.cap_hit_m = aav
        roster = list(getattr(team, "roster", None) or [])
        roster.append(player)
        team.roster = roster
        added += 1
    return added


def summarize_ahl_roster(team: Any) -> Dict[str, int]:
    """Count non-retired players already on the AHL list."""
    forwards = defense = goalies = 0
    for player in list(_get(team, "ahl_roster", None) or []):
        if is_retired(player):
            continue
        bucket = position_bucket(player)
        if bucket == "F":
            forwards += 1
        elif bucket == "D":
            defense += 1
        elif bucket == "G":
            goalies += 1
    return {
        "forwards": forwards,
        "defense": defense,
        "goalies": goalies,
        "skaters": forwards + defense,
        "total": forwards + defense + goalies,
    }


def ahl_roster_shortfalls(team: Any) -> List[str]:
    counts = summarize_ahl_roster(team)
    gaps: List[str] = []
    if counts["forwards"] < MIN_AHL_FORWARDS:
        gaps.append(f"{counts['forwards']}/{MIN_AHL_FORWARDS} forwards")
    if counts["defense"] < MIN_AHL_DEFENSE:
        gaps.append(f"{counts['defense']}/{MIN_AHL_DEFENSE} defense")
    if counts["goalies"] < MIN_AHL_GOALIES:
        gaps.append(f"{counts['goalies']}/{MIN_AHL_GOALIES} goalies")
    return gaps


def fill_team_ahl_minimum(team: Any, rng: Any) -> int:
    """Sign league-minimum AHL bodies until the affiliate can dress a lineup.

    CPU clubs are filled automatically. The user's club is left for the GM.
    """
    if team is None or rng is None:
        return 0
    from app.sim_engine.entities.player import Position
    from app.sim_engine.league_hierarchy_bootstrap import _spawn_player

    added = 0
    used: set = set()
    for _ in range(24):
        counts = summarize_ahl_roster(team)
        need_g = counts["goalies"] < MIN_AHL_GOALIES
        need_d = counts["defense"] < MIN_AHL_DEFENSE
        need_f = counts["forwards"] < MIN_AHL_FORWARDS
        if not (need_g or need_d or need_f):
            break
        if need_g:
            pos = Position.G
        elif need_d:
            pos = Position.D
        else:
            pos = rng.choice([Position.C, Position.LW, Position.RW])
        player = _spawn_player(
            rng,
            pos=pos,
            ovr_lo=0.50,
            ovr_hi=0.62,
            age_lo=21,
            age_hi=28,
            used_names=used,
            league_players=[],
            pool_context="ahl",
        )
        try:
            from app.sim_engine.league_hierarchy_bootstrap import apply_minor_league_headroom

            apply_minor_league_headroom(player)
        except Exception:
            pass
        aav = 0.80
        player.contract = {
            "type": "AHL",
            "contract_type": "AHL",
            "years": 1,
            "years_remaining": 1,
            "aav_m": aav,
            "cap_hit_m": aav,
            "salary_m": aav,
            "rights_status": "UFA",
            "source": "ahl_minimum_fill",
        }
        player.aav_m = aav
        player.cap_hit_m = aav
        roster = list(getattr(team, "ahl_roster", None) or [])
        roster.append(player)
        team.ahl_roster = roster
        added += 1
    return added


#: A staff signing for the user's farm club has to be a real AHL player, not a filler.
STAFF_AHL_SIGN_MIN_OVR = 60.0
STAFF_AHL_SIGN_MAX_OVR = 74.0


def _ovr99(p: Any) -> float:
    try:
        v = p.ovr() if callable(getattr(p, "ovr", None)) else float(getattr(p, "ovr", 0) or 0)
        v = float(v)
        return v * 99.0 if v <= 1.5 else v
    except Exception:
        return 0.0


def _age_of(p: Any) -> int:
    ident = getattr(p, "identity", None)
    try:
        return int(getattr(ident, "age", None) if ident is not None else getattr(p, "age", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _farm_healthy(p: Any) -> bool:
    if is_retired(p):
        return False
    if int(getattr(p, "_world_injury_games_remaining", 0) or 0) > 0:
        return False
    return str(getattr(p, "injury_status", "") or "").upper() in ("", "HEALTHY")


def _to_ahl(team: Any, p: Any) -> None:
    for attr in ("echl_roster", "prospect_pool", "roster"):
        lst = list(getattr(team, attr, None) or [])
        if any(q is p for q in lst):
            setattr(team, attr, [q for q in lst if q is not p])
    ahl = list(getattr(team, "ahl_roster", None) or [])
    if not any(q is p for q in ahl):
        ahl.append(p)
    team.ahl_roster = ahl
    for attr, val in (("in_minors", True), ("roster_location", "ahl")):
        try:
            setattr(p, attr, val)
        except Exception:
            pass
    try:
        from app.sim_engine.league_hierarchy_bootstrap import _set_assignment, _team_label

        tid = str(getattr(team, "team_id", None) or getattr(team, "id", "") or "")
        _set_assignment(p, org_nhl_team_id=tid, level="ahl", club=_team_label(team))
    except Exception:
        pass


def staff_fill_user_ahl(session: Any, team: Any, rng: Any) -> List[Dict[str, Any]]:
    """Bring the GM's AHL club up to a dressable lineup without junk signings.

    Order, per missing spot: (1) the org's own ECHL players, (2) signed prospects old
    enough for pro hockey, (3) a real AHL-calibre free agent on a one-year AHL deal,
    and only then (4) a generated AHL-calibre player. Each move is returned with who
    and why so the caller can put it on the timeline.
    """
    out: List[Dict[str, Any]] = []
    if team is None:
        return out
    league = getattr(getattr(session, "sim", None), "league", None)
    sy = int(getattr(session, "season_calendar_year", 0) or getattr(league, "season_year", 2026) or 2026)
    try:
        from services.contract_economy import has_active_contract
    except Exception:  # pragma: no cover
        has_active_contract = lambda _p: False  # noqa: E731
    for _ in range(30):
        counts = summarize_ahl_roster(team)
        if counts["goalies"] < MIN_AHL_GOALIES:
            bucket, have, need = "G", counts["goalies"], MIN_AHL_GOALIES
        elif counts["defense"] < MIN_AHL_DEFENSE:
            bucket, have, need = "D", counts["defense"], MIN_AHL_DEFENSE
        elif counts["forwards"] < MIN_AHL_FORWARDS:
            bucket, have, need = "F", counts["forwards"], MIN_AHL_FORWARDS
        else:
            break
        why = f"AHL club had {have}/{need} {'goalies' if bucket == 'G' else ('defensemen' if bucket == 'D' else 'forwards')}"
        # 1) ECHL affiliate
        pool = [p for p in list(getattr(team, "echl_roster", None) or []) if position_bucket(p) == bucket and _farm_healthy(p)]
        if pool:
            p = max(pool, key=_ovr99)
            _to_ahl(team, p)
            out.append({"player": p, "name": _player_label(p), "pos": bucket, "ovr": round(_ovr99(p)), "how": "reassigned from the ECHL", "why": why})
            continue
        # 2) signed prospects old enough for the AHL
        pool = [
            p for p in list(getattr(team, "prospect_pool", None) or [])
            if position_bucket(p) == bucket and _farm_healthy(p) and _age_of(p) >= 20 and has_active_contract(p)
        ]
        if pool:
            p = max(pool, key=_ovr99)
            _to_ahl(team, p)
            out.append({"player": p, "name": _player_label(p), "pos": bucket, "ovr": round(_ovr99(p)), "how": "assigned from the prospect pool", "why": why})
            continue
        # 3) a real free agent who fits the level
        signed = None
        if league is not None:
            fas = [
                p for p in list(getattr(league, "free_agents", None) or [])
                if position_bucket(p) == bucket and _farm_healthy(p) and _age_of(p) >= 19
                and STAFF_AHL_SIGN_MIN_OVR <= _ovr99(p) <= STAFF_AHL_SIGN_MAX_OVR
            ]
            fas.sort(key=_ovr99, reverse=True)
            for p in fas[:4]:
                try:
                    from services.contract_economy import sign_minor_or_tryout_contract

                    res = sign_minor_or_tryout_contract(p, team, league, sy, {"contract_category": "ahl", "years": 1})
                except Exception:
                    res = {"ok": False}
                if res.get("ok"):
                    _to_ahl(team, p)
                    signed = p
                    break
        if signed is not None:
            out.append({"player": signed, "name": _player_label(signed), "pos": bucket, "ovr": round(_ovr99(signed)), "how": "signed to a one-year AHL deal (free agent)", "why": why})
            continue
        # 4) last resort: a generated AHL-calibre player (not a 50s filler)
        if rng is None:
            break
        try:
            from app.sim_engine.entities.player import Position
            from app.sim_engine.league_hierarchy_bootstrap import _spawn_player

            pos = Position.G if bucket == "G" else (Position.D if bucket == "D" else rng.choice([Position.C, Position.LW, Position.RW]))
            p = _spawn_player(rng, pos=pos, ovr_lo=0.62, ovr_hi=0.70, age_lo=22, age_hi=29, used_names=set(), league_players=[], pool_context="ahl")
        except Exception:
            break
        aav = 0.80
        p.contract = {
            "type": "AHL", "contract_type": "AHL", "years": 1, "years_remaining": 1,
            "aav_m": aav, "cap_hit_m": aav, "salary_m": aav, "rights_status": "UFA", "source": "staff_ahl_fill",
        }
        p.aav_m = aav
        p.cap_hit_m = aav
        _to_ahl(team, p)
        out.append({"player": p, "name": _player_label(p), "pos": bucket, "ovr": round(_ovr99(p)), "how": "signed to a one-year AHL deal (no free agent fit)", "why": why})
    return out


def _player_label(p: Any) -> str:
    ident = getattr(p, "identity", None)
    return str(getattr(ident, "name", None) or getattr(p, "name", None) or "Player")


_ORG_LISTS = (("roster", "NHL"), ("ahl_roster", "AHL"), ("echl_roster", "ECHL"))


def watch_user_org(session: Any, context: str = "") -> List[str]:
    """Report players who left the GM's NHL / AHL / ECHL lists since the last check.

    Farm players used to drop off the AHL list (contract expiry into RFA rights or free
    agency, waivers, retirement) with no line anywhere. Called at each sim day and each
    offseason step; the first call only records the baseline.
    """
    uid = str(getattr(session, "user_team_id", "") or "")
    league = getattr(getattr(session, "sim", None), "league", None)
    team = (getattr(session, "team_by_id", None) or {}).get(uid)
    if team is None or league is None:
        return []
    now: Dict[str, Any] = {}
    for attr, lvl in _ORG_LISTS:
        for p in list(getattr(team, attr, None) or []):
            pid = str(getattr(p, "id", "") or "")
            if pid and not is_retired(p):
                now[pid] = (lvl, p)
    prev = getattr(session, "_org_watch", None)
    session._org_watch = {k: v[0] for k, v in now.items()}
    names = dict(getattr(session, "_org_watch_names", None) or {})
    session._org_watch_names = {k: _player_label(v[1]) for k, v in now.items()}
    if not isinstance(prev, dict):
        return []
    gone = [pid for pid in prev if pid not in now]
    if not gone:
        return []
    # Where did each one go?
    obj: Dict[str, Any] = {}
    for attr in ("prospect_pool",):
        for p in list(getattr(team, attr, None) or []):
            obj[str(getattr(p, "id", "") or "")] = ("pool", p)
    rights = {str(r.get("player_id") or ""): r for r in list(getattr(team, "rfa_rights", None) or []) if isinstance(r, dict)}
    other: Dict[str, str] = {}
    for t in list(getattr(league, "teams", None) or []):
        if t is team:
            continue
        for attr, _lvl in _ORG_LISTS + (("prospect_pool", "pool"),):
            for p in list(getattr(t, attr, None) or []):
                other[str(getattr(p, "id", "") or "")] = str(getattr(t, "name", None) or getattr(t, "abbreviation", "") or "another club")
    fa = {str(getattr(p, "id", "") or "") for p in list(getattr(league, "free_agents", None) or [])}
    wire = {
        str(e.get("player_id") or "") for e in list(getattr(league, "waiver_wire", None) or [])
        if isinstance(e, dict) and not e.get("cleared") and not e.get("claimed_by")
    }
    lines: List[str] = []
    for pid in gone:
        lvl = prev.get(pid) or ""
        row = rights.get(pid)
        p = (row or {}).get("player_ref") if row else None
        if pid in obj:
            continue  # moved to his own prospect pool (juniors / slide): still the GM's
        if row is not None:
            why = "contract expired, you hold his RFA rights"
            nm = str((row or {}).get("name") or "")
        elif pid in other:
            why = f"now with {other[pid]}"
            nm = ""
        elif pid in wire:
            why = "on waivers"
            nm = ""
        elif pid in fa:
            why = "contract expired, now a free agent"
            nm = ""
        else:
            why = "retired or left the organization"
            nm = ""
        if not nm:
            nm = names.get(pid) or _org_watch_name(league, pid, p)
        lines.append(f"{nm} ({lvl}) — {why}")
    if not lines:
        return []
    text = "Left your organization" + (f" ({context})" if context else "") + ": " + "; ".join(lines[:20]) + ("…" if len(lines) > 20 else "") + "."
    try:
        session.timeline.append("ROSTER: " + text)
    except Exception:
        pass
    try:
        notes = list(getattr(session, "notifications", None) or [])
        notes.append({"title": "Organization changes", "headline": "Organization changes", "text": text,
                      "source": "roster", "day": int(getattr(session, "calendar_cursor", 0) or 0)})
        session.notifications = notes[-180:]
    except Exception:
        pass
    try:
        from services.franchise_sim import _append_showcase_popup

        farm = sum(1 for ln in lines if "(AHL)" in ln or "(ECHL)" in ln)
        _append_showcase_popup(session, f"org_watch:{getattr(session, 'season_calendar_year', '')}:{getattr(session, 'calendar_cursor', '')}:{context}:{len(gone)}:{gone[0]}", {
            "kind": "roster_move", "source_label": "Organization", "theme": "info",
            "is_user_team": True, "team_id": uid,
            "headline": f"{len(lines)} player{'s' if len(lines) != 1 else ''} left your organization"
            + (f" ({farm} from the farm)" if farm else ""),
            "summary": "; ".join(lines[:10]) + ("…" if len(lines) > 10 else ""),
        })
    except Exception:
        pass
    return lines


def _org_watch_name(league: Any, pid: str, p: Any = None) -> str:
    if p is not None:
        return _player_label(p)
    for attr in ("free_agents",):
        for q in list(getattr(league, attr, None) or []):
            if str(getattr(q, "id", "") or "") == pid:
                return _player_label(q)
    for t in list(getattr(league, "teams", None) or []):
        for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
            for q in list(getattr(t, attr, None) or []):
                if str(getattr(q, "id", "") or "") == pid:
                    return _player_label(q)
    for e in list(getattr(league, "waiver_wire", None) or []):
        if isinstance(e, dict) and str(e.get("player_id") or "") == pid:
            return str(e.get("name") or pid)
    return pid


def fill_league_roster_minimums(league: Any, rng: Any, *, skip_user: bool = True) -> int:
    """Top up CPU clubs. The GM's club is left alone: every contract that ran out in June
    used to pull his best AHL player onto the NHL roster and into the lines. His club is
    filled once, on opening night, by ``contract_economy.run_roster_fill_pass``."""
    if league is None or rng is None:
        return 0
    total = 0
    user_tid = str(getattr(league, "_franchise_user_team_id", "") or getattr(league, "user_team_id", "") or "")
    for team in list(getattr(league, "teams", None) or []):
        tid = str(getattr(team, "team_id", getattr(team, "id", "")) or "")
        if skip_user and user_tid and tid == user_tid:
            continue
        try:
            total += fill_team_roster_minimum(team, rng, is_user=bool(user_tid) and tid == user_tid)
        except Exception:
            continue
    return total
