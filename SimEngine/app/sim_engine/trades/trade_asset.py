"""
Normalized trade asset models and package parsing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

MAX_TRADE_TEAMS = 6
MAX_ASSETS_PER_CLUB = 10


def _safe_str(x: Any, default: str = "") -> str:
    return str(x) if x is not None else default


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


@dataclass
class PlayerTradeAsset:
    type: str = "player"
    player_id: str = ""
    source_team_id: str = ""
    acquiring_team_id: str = ""
    retained_pct: float = 0.0
    retained_cap_hit_m: float = 0.0
    player_name: str = ""
    ntc_waived: bool = False
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def asset_id(self) -> str:
        return self.player_id


@dataclass
class DraftPickTradeAsset:
    type: str = "pick"
    pick_id: str = ""
    year: int = 0
    round: int = 0
    original_team_id: str = ""
    current_owner_team_id: str = ""
    acquiring_team_id: str = ""
    source_team_id: str = ""
    protection: Optional[str] = None
    conditions: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def asset_id(self) -> str:
        return self.pick_id


@dataclass
class RetainedSalaryRecord:
    player_id: str
    player_name: str
    retaining_team_id: str
    benefiting_team_id: str
    original_cap_hit_m: float
    retained_pct: float
    retained_cap_hit_m: float
    seasons_remaining: int = 1


@dataclass
class TradePackage:
    assets_by_team: Dict[str, List[Dict[str, Any]]]
    participating_team_ids: List[str] = field(default_factory=list)
    normalized_assets: List[Union[PlayerTradeAsset, DraftPickTradeAsset]] = field(default_factory=list)
    incoming_by_team: Dict[str, List[Union[PlayerTradeAsset, DraftPickTradeAsset]]] = field(default_factory=dict)
    outgoing_by_team: Dict[str, List[Union[PlayerTradeAsset, DraftPickTradeAsset]]] = field(default_factory=dict)


_LEGACY_PICK_RE = re.compile(
    r"^pick-(?P<team>[^-]+)-(?P<year>\d{4})-r(?P<round>\d+)(?:-\d+)?$",
    re.IGNORECASE,
)
_CANONICAL_PICK_RE = re.compile(
    r"^(?P<year>\d{4})-round(?P<round>\d+)-(?P<team>.+)$",
    re.IGNORECASE,
)


def canonical_pick_id(year: int, round_num: int, original_team_id: str) -> str:
    slug = _team_slug(original_team_id)
    return f"{int(year)}-round{int(round_num)}-{slug}"


def _team_slug(team_id: str) -> str:
    tid = _safe_str(team_id).strip()
    if len(tid) <= 6:
        return tid.upper()
    return tid[-6:].upper()


def resolve_pick_id(raw_id: str, source_team_id: str = "") -> str:
    """Map frontend legacy IDs to canonical registry IDs when possible."""
    rid = _safe_str(raw_id).strip()
    if not rid:
        return rid
    m = _CANONICAL_PICK_RE.match(rid)
    if m:
        return canonical_pick_id(int(m.group("year")), int(m.group("round")), m.group("team"))
    m = _LEGACY_PICK_RE.match(rid)
    if m:
        team = m.group("team") or source_team_id
        return canonical_pick_id(int(m.group("year")), int(m.group("round")), team)
    return rid


_CONDITION_TRIGGERS = ("playoffs", "conf_final", "resign", "games", "points")
_CONDITION_MIN_N = {"games": 20, "points": 15}


def _validate_pick_conditions(assets: List[Any]) -> None:
    """A conditional pick upgrades one round when its trigger is met, so the trigger has
    to be about the club giving the pick and the player it gets in this deal. Before, the
    client wrote any trigger: "games" for one of the receiver's own players with n=0 was
    met at once and turned a CPU 2nd into its 1st (and conditions were priced as -3)."""
    incoming_players: Dict[str, set] = {}
    for a in assets:
        if isinstance(a, PlayerTradeAsset):
            incoming_players.setdefault(str(a.acquiring_team_id), set()).add(str(a.player_id))
    for a in assets:
        if not isinstance(a, DraftPickTradeAsset) or not a.conditions:
            continue
        conds = a.conditions if isinstance(a.conditions, list) else [a.conditions]
        giver = str(a.source_team_id)
        for c in conds:
            if not isinstance(c, dict):
                raise ValueError("Pick conditions must be structured (trigger, team, player, n)")
            trig = str(c.get("trigger") or "")
            if trig not in _CONDITION_TRIGGERS:
                raise ValueError(f"Unknown pick condition '{trig}'")
            if str(c.get("team_id") or giver) != giver:
                raise ValueError("A pick condition has to be about the club giving the pick")
            if trig in ("games", "points", "resign"):
                if str(c.get("player_id") or "") not in incoming_players.get(giver, set()):
                    raise ValueError("A player condition must name a player the pick's giver receives in this deal")
            if trig in _CONDITION_MIN_N:
                try:
                    n = int(c.get("n") or 0)
                except (TypeError, ValueError):
                    n = 0
                if n < _CONDITION_MIN_N[trig]:
                    raise ValueError(f"A '{trig}' condition needs at least {_CONDITION_MIN_N[trig]}")


def normalize_trade_package(
    assets_by_team: Dict[str, List[Dict[str, Any]]],
    *,
    team_by_id: Optional[Dict[str, Any]] = None,
) -> TradePackage:
    if not isinstance(assets_by_team, dict) or not assets_by_team:
        raise ValueError("Trade package is empty.")

    participating = sorted(str(k) for k in assets_by_team.keys() if str(k))
    if len(participating) < 2:
        raise ValueError("Trade package requires at least two teams.")

    def _admit(tid: str) -> None:
        if not tid or tid in participating:
            return
        participating.append(tid)
        incoming_by_team.setdefault(tid, [])
        outgoing_by_team.setdefault(tid, [])

    normalized: List[Union[PlayerTradeAsset, DraftPickTradeAsset]] = []
    incoming_by_team: Dict[str, List[Any]] = {tid: [] for tid in participating}
    outgoing_by_team: Dict[str, List[Any]] = {tid: [] for tid in participating}

    for acq_tid, assets in assets_by_team.items():
        acquiring_id = _safe_str(acq_tid)
        _admit(acquiring_id)
        for raw in assets or []:
            if not isinstance(raw, dict):
                continue
            asset_type = _safe_str(raw.get("type")).lower()
            source_tid = _safe_str(raw.get("team") or raw.get("source_team_id"))
            if not source_tid or source_tid == acquiring_id:
                continue
            if team_by_id is not None and source_tid not in team_by_id:
                raise ValueError(f"Unknown source team in trade package: {source_tid}")
            if team_by_id is not None and acquiring_id not in team_by_id:
                raise ValueError(f"Unknown acquiring team in trade package: {acquiring_id}")
            _admit(source_tid)

            if asset_type == "pick":
                _prot = raw.get("protection")
                if _prot not in (None, "", "none", "unprotected"):
                    _ps = str(_prot).lower().replace("_", "-")
                    _m = re.search(r"top-?(\d+)", _ps)
                    if not ("lottery" in _ps or (_m and 1 <= int(_m.group(1)) <= 20)):
                        raise ValueError(f"Pick protection '{_prot}' isn't allowed: use lottery or top-1 to top-20")
                raw_pick_id = _safe_str(raw.get("id") or raw.get("pick_id"))
                pick_id = resolve_pick_id(raw_pick_id, source_tid)
                asset = DraftPickTradeAsset(
                    pick_id=pick_id,
                    year=int(raw.get("year") or 0),
                    round=int(raw.get("round") or 0),
                    original_team_id=_safe_str(raw.get("original_team_id") or source_tid),
                    current_owner_team_id=source_tid,
                    acquiring_team_id=acquiring_id,
                    source_team_id=source_tid,
                    protection=raw.get("protection"),
                    conditions=raw.get("conditions"),
                    raw=dict(raw),
                )
            else:
                pid = _safe_str(raw.get("id") or raw.get("player_id"))
                if not pid:
                    continue
                retained_raw = _safe_float(raw.get("retained"), 0.0)
                if retained_raw < 0 or retained_raw > 50:
                    raise ValueError(
                        f"Retained salary for player {pid} must be between 0% and 50% (got {retained_raw}%)"
                    )
                retained = retained_raw
                waived = bool(
                    raw.get("ntc_waived")
                    or raw.get("ntcWaived")
                    or raw.get("clause_waived")
                )
                asset = PlayerTradeAsset(
                    player_id=pid,
                    source_team_id=source_tid,
                    acquiring_team_id=acquiring_id,
                    retained_pct=retained,
                    player_name=_safe_str(raw.get("name") or raw.get("player_name")),
                    ntc_waived=waived,
                    raw=dict(raw),
                )
            normalized.append(asset)
            incoming_by_team.setdefault(acquiring_id, []).append(asset)
            outgoing_by_team.setdefault(source_tid, []).append(asset)

    if not normalized:
        raise ValueError("Trade package contains no movable assets.")
    club_ids = sorted(set(participating))
    if len(club_ids) > MAX_TRADE_TEAMS:
        raise ValueError(f"A trade can include at most {MAX_TRADE_TEAMS} clubs.")
    for tid in club_ids:
        sent = len(outgoing_by_team.get(tid) or [])
        if sent > MAX_ASSETS_PER_CLUB:
            raise ValueError(f"Each club can send at most {MAX_ASSETS_PER_CLUB} assets in one trade.")
    _validate_pick_conditions(normalized)

    return TradePackage(
        assets_by_team=dict(assets_by_team),
        participating_team_ids=sorted(set(participating)),
        normalized_assets=normalized,
        incoming_by_team=incoming_by_team,
        outgoing_by_team=outgoing_by_team,
    )


def find_player_on_team_roster(team: Any, player_id: str) -> Tuple[Optional[Any], int]:
    """Active NHL roster only — not AHL/prospect assignments."""
    pid = _safe_str(player_id)
    roster = list(getattr(team, "roster", None) or [])
    for i, p in enumerate(roster):
        if _safe_str(getattr(p, "id", "")) == pid:
            return p, i
    return None, -1


def find_player_on_ahl_roster(team: Any, player_id: str) -> Tuple[Optional[Any], int]:
    pid = _safe_str(player_id)
    ahl = list(getattr(team, "ahl_roster", None) or [])
    for i, p in enumerate(ahl):
        if _safe_str(getattr(p, "id", "")) == pid:
            return p, i
    return None, -1


def find_player_on_echl_roster(team: Any, player_id: str) -> Tuple[Optional[Any], int]:
    pid = _safe_str(player_id)
    echl = list(getattr(team, "echl_roster", None) or [])
    for i, p in enumerate(echl):
        if _safe_str(getattr(p, "id", "")) == pid:
            return p, i
    return None, -1


def find_player_in_organization(team: Any, player_id: str) -> Tuple[Optional[Any], str, int]:
    """Return (player, location, index) where location is nhl|ahl|echl|prospect|rfa_rights|''."""
    p, i = find_player_on_team_roster(team, player_id)
    if p is not None:
        return p, "nhl", i
    p, i = find_player_on_ahl_roster(team, player_id)
    if p is not None:
        return p, "ahl", i
    p, i = find_player_on_echl_roster(team, player_id)
    if p is not None:
        return p, "echl", i
    pid = _safe_str(player_id)
    pool = list(getattr(team, "prospect_pool", None) or [])
    for i, p in enumerate(pool):
        if _safe_str(getattr(p, "id", "")) == pid:
            return p, "prospect", i
    rights = list(getattr(team, "rfa_rights", None) or [])
    for i, entry in enumerate(rights):
        if not isinstance(entry, dict):
            continue
        if _safe_str(entry.get("player_id")) != pid:
            continue
        player = entry.get("player_ref")
        if player is None:
            # A rights row that lost its live link (older saves, a reload mid-window):
            # re-link it from the league so the rights can still be traded.
            player = _resolve_player_globally(pid)
            if player is None:
                continue
            try:
                entry["player_ref"] = player
            except Exception:
                pass
        return player, "rfa_rights", i
    # Last pass: players keyed by ``player_id`` instead of ``id`` (QO / signing paths).
    for loc, attr in (("nhl", "roster"), ("ahl", "ahl_roster"), ("echl", "echl_roster"), ("prospect", "prospect_pool")):
        for i, p in enumerate(list(getattr(team, attr, None) or [])):
            if _safe_str(getattr(p, "player_id", "")) == pid:
                return p, loc, i
    return None, "", -1


#: League the trade engine is working with (set by ``build_league_trade_context``) so a
#: rights row without its live player link can be re-linked.
_LEAGUE_FOR_LOOKUP: Any = None


def register_lookup_league(league: Any) -> None:
    global _LEAGUE_FOR_LOOKUP
    _LEAGUE_FOR_LOOKUP = league


def _resolve_player_globally(pid: str) -> Optional[Any]:
    league = _LEAGUE_FOR_LOOKUP
    if league is None or not pid:
        return None
    pools: List[Any] = [getattr(league, "free_agents", None), getattr(league, "overseas_free_agents", None)]
    for tm in list(getattr(league, "teams", None) or []):
        for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
            pools.append(getattr(tm, attr, None))
    for pool in pools:
        for p in list(pool or []):
            if _safe_str(getattr(p, "id", "")) == pid or _safe_str(getattr(p, "player_id", "")) == pid:
                return p
    return None


def player_trade_roster_location(team: Any, player_id: str) -> str:
    """Return nhl|ahl|echl|prospect|rfa_rights|''."""
    _p, loc, _i = find_player_in_organization(team, player_id)
    return loc


def player_is_tradeable_draft_rights(player: Any) -> bool:
    """True for an unsigned drafted prospect whose exclusive rights can be dealt.

    Draft rights are assets in their own right, so a prospect in the pool is
    tradeable even though he holds no NHL contract.
    """
    if player is None or bool(getattr(player, "retired", False)):
        return False
    if not _safe_str(getattr(player, "nhl_rights_team_id", None) or getattr(player, "rights_team_id", None)):
        return False
    status = str(getattr(player, "rights_status", "") or "").lower()
    if status in ("rights_relinquished", "expired", "lapsed"):
        return False
    return True


def player_holds_nhl_spc(player: Any) -> bool:
    """True when the player has an NHL SPC (counts toward 50), not a pure AHL/ECHL deal."""
    if player is None or bool(getattr(player, "retired", False)):
        return False
    if str(getattr(player, "signed_status", "") or "").lower() == "unsigned":
        return False
    c = getattr(player, "contract", None)

    def _flag(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    for flag_key in ("is_nhl_spc", "nhl_spc", "standard_player_contract"):
        flagged = _flag(c, flag_key)
        if flagged is False:
            return False
        if flagged is True:
            try:
                if isinstance(c, dict):
                    yrs = int(c.get("years_remaining") or c.get("years") or 0)
                else:
                    yrs = int(getattr(c, "years_remaining", None) or getattr(c, "years", None) or 0)
            except (TypeError, ValueError):
                return False
            return yrs > 0

    raw_type = (
        _flag(c, "contract_type")
        or _flag(c, "type")
        or getattr(player, "contract_type", None)
        or ""
    )
    ctype = str(raw_type or "").strip().upper().replace("-", "_").replace(" ", "_")
    while "__" in ctype:
        ctype = ctype.replace("__", "_")
    if ctype in ("AHL_ONLY", "AHLONLY"):
        ctype = "AHL"
    if ctype in ("ECHL_ONLY", "ECHLONLY"):
        ctype = "ECHL"
    if ctype in ("AHL", "ECHL", "AHL_ECHL", "PTO", "ATO", "TRYOUT", "MINORS", "MINOR"):
        return False
    try:
        if isinstance(c, dict):
            yrs = int(c.get("years_remaining") or c.get("years") or 0)
        else:
            yrs = int(getattr(c, "years_remaining", None) or getattr(c, "years", None) or 0)
    except (TypeError, ValueError):
        return False
    return yrs > 0


def player_display_name(player: Any) -> str:
    ident = getattr(player, "identity", None)
    name = getattr(ident, "name", None) if ident else None
    if name:
        return str(name)
    return _safe_str(getattr(player, "name", "Player"))


def team_id_of(team: Any) -> str:
    # team_id=0 is valid; only fall back to "id" when team_id is truly absent.
    tid = getattr(team, "team_id", None)
    if tid is None:
        tid = getattr(team, "id", None)
    return _safe_str(tid)
