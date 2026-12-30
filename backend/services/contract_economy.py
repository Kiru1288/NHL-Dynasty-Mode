"""
Franchise contract & cap economy — single source of truth for cap snapshots,
contract generation, signing, RFA rights, buyouts, waivers, CPU FA, and valuation.

# Source of truth: contract_economy (franchise API + UI).
# SimEngine/app/sim_engine/entities/contract.py (PCDS negotiate_contract) is retained
# for the standalone sim runner only — not wired into franchise negotiation.
# DESIGN: user/CPU parity on the FA wire = skill matters, not info asymmetry. Intended.
"""

from __future__ import annotations

import logging
import marshal
import math
import contextlib
import contextvars
import hashlib
import random
from typing import Any, Dict, List, Optional, Tuple

from app.sim_engine.economy.cap_engine import buried_cap_hit_millions, calculate_team_cap_snapshot, can_sign_player, normalize_money_to_millions, player_cap_hit_millions
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)

CONTRACT_SCHEMA_VERSION = 2
OFFER_SHEET_MATCH_WINDOW_DAYS = 7
DEFAULT_MNTC_TEAM_COUNT = 10


def compute_prorated_cap_hit_m(
    aav_m: float,
    years: int,
    signing_bonus_m: float = 0.0,
) -> float:
    """Cap hit is the AAV. A signing bonus is a share of that AAV paid up front, not extra cap."""
    del years, signing_bonus_m
    return round(max(0.0, float(aav_m or 0.0)), 3)


def _offer_ntc_mode(offer: Dict[str, Any]) -> str:
    """Return FULL | MODIFIED | NONE from offer payload."""
    raw = str(offer.get("ntc_mode") or "").upper()
    if raw in ("FULL", "MODIFIED", "MNTC", "M-NTC"):
        return "MODIFIED" if raw in ("MODIFIED", "MNTC", "M-NTC") else "FULL"
    if bool(offer.get("m_ntc") or offer.get("mntc") or offer.get("modified_ntc")):
        return "MODIFIED"
    if bool(offer.get("ntc") or offer.get("no_trade_clause")):
        return "FULL"
    return "NONE"


def _contract_ntc_fields_from_offer(offer: Dict[str, Any]) -> Dict[str, Any]:
    mode = _offer_ntc_mode(offer)
    nmc = bool(offer.get("nmc") or offer.get("no_move_clause"))
    teams = list(offer.get("ntc_teams") or offer.get("approved_trade_teams") or [])
    return {
        "ntc_mode": "NONE" if nmc else mode,
        "ntc": mode in ("FULL", "MODIFIED") and not nmc,
        "nmc": nmc,
        "no_trade_clause": mode in ("FULL", "MODIFIED") and not nmc,
        "no_move_clause": nmc,
        "modified_no_trade_teams": (
            len(offer.get("modified_no_trade_teams") or [])
            if isinstance(offer.get("modified_no_trade_teams"), (list, tuple))
            else int(offer.get("modified_no_trade_teams") or DEFAULT_MNTC_TEAM_COUNT)
        )
        if mode == "MODIFIED"
        else 0,
        "ntc_teams": teams,
        "approved_trade_teams": teams,
        "clause_type": "NMC" if nmc else ("M-NTC" if mode == "MODIFIED" else "NTC" if mode == "FULL" else "None"),
    }


def rfa_offer_sheet_eligible(player: Any, entry: Optional[Dict[str, Any]] = None) -> bool:
    """Group-2 RFA: any restricted free agent who is not still a junior-age player.

    The CBA does not cap the prior salary of an offer-sheet target; the old
    $3.6M ceiling locked every established RFA out of offer sheets.
    """
    return _player_age(player) >= 20


def _emit_contract_storyline(session: Any, text: str, *, kind: str = "contracts", severity: str = "medium") -> None:
    if session is None or not text:
        return
    try:
        events = getattr(session, "storyline_events", None)
        if not isinstance(events, list):
            session.storyline_events = []
            events = session.storyline_events
        events.append({
            "id": f"contract-{_stable_seed(text) & 0xFFFFFFFF:08x}",
            "kind": kind,
            "severity": severity,
            "text": text,
            "headline": text[:120],
        })
        session.storyline_events = events[-200:]
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
_NON_NHL_SPC_TYPES = frozenset({
    "AHL", "ECHL", "AHL_ECHL", "PTO", "ATO", "TRYOUT",
    "AHL_ONLY", "ECHL_ONLY", "AHLONLY", "ECHLONLY", "MINORS", "MINOR",
})
_NHL_SPC_ALIASES = {
    "SPC": "STANDARD",
    "NHL": "STANDARD",
    "NHL_SPC": "STANDARD",
    "ONE_WAY": "STANDARD",
    "TWO_WAY": "STANDARD",
    "TWOWAY": "STANDARD",
    "ONEWAY": "STANDARD",
    "ENTRY_LEVEL": "ELC",
    "ENTRYLEVEL": "ELC",
}


def _normalize_contract_type_token(raw: Any) -> str:
    s = str(raw or "").strip().upper().replace("-", "_").replace(" ", "_")
    while "__" in s:
        s = s.replace("__", "_")
    if s in _NHL_SPC_ALIASES:
        return _NHL_SPC_ALIASES[s]
    if s in ("AHL_ONLY", "AHLONLY"):
        return "AHL"
    if s in ("ECHL_ONLY", "ECHLONLY"):
        return "ECHL"
    return s or "STANDARD"


#: 2026-27 league minimum (2025 MOU). ``league_minimum_aav`` steps it up by season.
LEAGUE_MINIMUM_AAV_M = 0.85
#: 2025 MOU minimum-salary schedule (season start year -> $M).
LEAGUE_MINIMUM_SCHEDULE_M = {2025: 0.775, 2026: 0.85, 2027: 0.90, 2028: 0.95, 2029: 1.0}


def _stable_seed(*parts: Any) -> int:
    """Process-independent seed. Python's hash() of strings is randomized per run,
    which rerolled every player's hidden negotiation personality on each restart."""
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:12], 16)
#: Cap the market-value curve is calibrated to (2026-27 upper limit).
MARKET_VALUE_CAP_ANCHOR_M = 104.0
MAX_SALARY_SHARE_OF_CAP = 0.20


def _governance_mods(league: Any) -> Dict[str, Any]:
    mods = _get(league, "governance_modifiers", None) if league is not None else None
    return mods if isinstance(mods, dict) else {}


def max_salary_share_of_cap(league: Any = None) -> float:
    """CBA max salary (20% of the upper limit), moved by Board of Governors rules."""
    delta = float(_governance_mods(league).get("max_salary_pct", 0.0) or 0.0)
    return max(0.05, min(0.45, MAX_SALARY_SHARE_OF_CAP + delta))


def league_minimum_aav(league: Any = None) -> float:
    delta = float(_governance_mods(league).get("min_salary_m", 0.0) or 0.0)
    base = LEAGUE_MINIMUM_AAV_M
    sy = 0
    # Offseason books are already next season (same source as the cap ceiling).
    # league.season_year stays on the year that just ended until the new season
    # is generated, so signing against it used last year's minimum all summer.
    books = _get(league, "_session_cap_books", None) if league is not None else None
    if isinstance(books, dict) and books.get("season_year"):
        try:
            sy = int(books["season_year"])
        except (TypeError, ValueError):
            sy = 0
    if not sy and league is not None:
        try:
            sy = int(_get(league, "season_year", 0) or 0)
        except (TypeError, ValueError):
            sy = 0
    if sy:
        yrs = sorted(LEAGUE_MINIMUM_SCHEDULE_M)
        if sy <= yrs[0]:
            base = LEAGUE_MINIMUM_SCHEDULE_M[yrs[0]]
        elif sy >= yrs[-1]:
            base = LEAGUE_MINIMUM_SCHEDULE_M[yrs[-1]]
        else:
            base = LEAGUE_MINIMUM_SCHEDULE_M.get(sy, base)
    return max(0.5, base + delta)


def league_max_salary_m(league: Any = None) -> float:
    """CBA maximum AAV for the season the books are on."""
    try:
        cap_ul = float(_league_salary_cap_upper_limit(league) or MARKET_VALUE_CAP_ANCHOR_M)
    except Exception:
        cap_ul = MARKET_VALUE_CAP_ANCHOR_M
    return round(max_salary_share_of_cap(league) * cap_ul, 3)


TOP_SALARY_SHARE = 0.165


def top_salary_m(player: Any, league: Any = None) -> float:
    """The most anybody asks or pays for him. The biggest real deals are about 16% of the cap;
    only a transcendent player gets the full CBA maximum."""
    full = league_max_salary_m(league)
    try:
        from app.sim_engine.progression.transcendent_gravity import is_transcendent

        if is_transcendent(player):
            return full
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return round(min(full, full * TOP_SALARY_SHARE / max(0.05, max_salary_share_of_cap(league))), 3)


def cba_max_term(league: Any = None, *, own_team: bool = True) -> int:
    """Max contract length. 2026-30 CBA: 7 years to re-sign, 6 as a UFA (8/7 before).
    Board of Governors rules can set new limits."""
    mods = _governance_mods(league)
    key = "max_term_own" if own_team else "max_term_ufa"
    if key in mods:
        return max(1, min(10, int(round(float(mods[key])))))
    try:
        sy = int(_get(league, "season_year", 2026) or 2026) if league is not None else 2026
    except (TypeError, ValueError):
        sy = 2026
    if sy >= 2026:
        return 7 if own_team else 6
    return 8 if own_team else 7
ELC_AAV_M = 0.95
# CBA entry-level maximum the roster may show. $950,000 AAV sits under this ceiling.
ROOKIE_ELC_MAX_AAV_M = 0.999999
CONTRACT_SLOTS_LIMIT = 50
CAP_SAFE_CORE_TOP_N = 6
CAP_SAFE_STAR_OVR = 88.0

BAD_CONTRACT_TYPES = (
    "overpaid_depth",
    "aging_star_term",
    "goalie_gamble",
    "panic_ufa",
    "clause_veteran",
    "injury_risk",
    "declining_expensive",
    "middle_six_top_six_pay",
)

BAD_TAG_MAP = {
    "overpaid_depth": "Bad Deal",
    "aging_star_term": "Heavy Term",
    "goalie_gamble": "Bad Deal",
    "panic_ufa": "Bad Deal",
    "clause_veteran": "Clause Locked",
    "injury_risk": "Buyout Risk",
    "declining_expensive": "Cap Casualty",
    "middle_six_top_six_pay": "Bad Deal",
}


# ---------------------------------------------------------------------------
# Player / team helpers (self-contained to avoid circular imports)
# ---------------------------------------------------------------------------

def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _set(obj: Any, key: str, value: Any) -> None:
    if obj is None:
        return
    if isinstance(obj, dict):
        obj[key] = value
    else:
        setattr(obj, key, value)


def _player_age(player: Any) -> int:
    ident = _get(player, "identity", None)
    try:
        return int(_get(ident, "age", 0) or _get(player, "age", 0) or 27)
    except (TypeError, ValueError):
        return 27


def _player_ovr(player: Any) -> float:
    fn = _get(player, "ovr", None)
    try:
        v = float(fn() if callable(fn) else fn or 0)
    except Exception:
        return 0.0
    return v * 99.0 if v <= 1.5 else v


def _player_potential(player: Any) -> float:
    ratings = _get(player, "ratings", None) or {}
    if isinstance(ratings, dict):
        try:
            return float(ratings.get("dev_potential", 0) or 0)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        return float(_get(player, "potential", 0) or 0)
    except Exception:
        return 0.0


def _player_pos(player: Any) -> str:
    try:
        from services.roster_compliance import position_code

        return position_code(player) or "C"
    except Exception:
        ident = _get(player, "identity", None)
        pos = _get(ident, "position", None) if ident else None
        if pos is not None and hasattr(pos, "value"):
            pos = pos.value
        return str(pos or _get(player, "position", "C") or "C").upper()


def _player_name(player: Any) -> str:
    ident = _get(player, "identity", None)
    return str(_get(ident, "name", "") or _get(player, "name", "") or "Unknown")


def _player_id(player: Any) -> str:
    return str(_get(player, "id", "") or _get(player, "player_id", "") or "")


_ACTIVE_ROSTER_SCOPE: Optional[Dict[Any, List[Any]]] = None


@contextlib.contextmanager
def active_roster_scope():
    """READ-ONLY blocks (desk builds): each club's active roster is computed once."""
    global _ACTIVE_ROSTER_SCOPE
    outer = _ACTIVE_ROSTER_SCOPE
    if outer is None:
        _ACTIVE_ROSTER_SCOPE = {}
    try:
        yield
    finally:
        if outer is None:
            _ACTIVE_ROSTER_SCOPE = None


def _active_roster(team: Any) -> List[Any]:
    """Active NHL roster — excludes retired, buried/minors, IR, and LTIR."""
    scope = _ACTIVE_ROSTER_SCOPE
    if scope is not None:
        roster = _get(team, "roster", None) or []
        key = (id(team), id(roster), len(roster))
        hit = scope.get(key)
        if hit is None:
            hit = _active_roster_uncached(team)
            scope[key] = hit
        return list(hit)
    return _active_roster_uncached(team)


def _active_roster_uncached(team: Any) -> List[Any]:
    try:
        from services.roster_compliance import iter_active_nhl_roster

        return iter_active_nhl_roster(team)
    except Exception:
        out = []
        for p in _get(team, "roster", None) or []:
            if _get(p, "retired", False):
                continue
            if _get(p, "is_buried", False) or _get(p, "buried", False) or _get(p, "in_minors", False):
                continue
            out.append(p)
        return out


def _all_rostered(team: Any) -> List[Any]:
    return [p for p in (_get(team, "roster", None) or []) if not _get(p, "retired", False)]


def _org_contract_players(team: Any) -> List[tuple]:
    """NHL, AHL and ECHL contracts. The prospect pool is not a contract list."""
    seen: set = set()
    out: List[tuple] = []
    for level, attr in (("NHL", "roster"), ("AHL", "ahl_roster"), ("ECHL", "echl_roster")):
        for p in list(_get(team, attr, None) or []):
            if _get(p, "retired", False):
                continue
            pid = _player_id(p)
            if pid and pid in seen:
                continue
            if pid:
                seen.add(pid)
            out.append((level, p))
    return out


ELC_AAV_TOLERANCE = 0.01


_ORG_POOL_ATTRS = (
    "roster", "ahl_roster", "echl_roster", "prospect_pool", "injured_reserve",
    "long_term_injured_reserve", "scratches", "reserve_list", "unsigned_draft_picks",
)


def owned_player_ids(league: Any) -> set:
    """Every player id that belongs to an organization (NHL/AHL/ECHL/prospect pool)."""
    out: set = set()
    for team in list(_get(league, "teams", None) or []):
        for attr in _ORG_POOL_ATTRS:
            for p in list(_get(team, attr, None) or []):
                pid = _player_id(p)
                if pid:
                    out.add(pid)
    return out


def prune_owned_from_fa_pools(league: Any) -> int:
    """A player under an org's control is never a free agent.

    Stale references (trades, signings, call-ups, rights) used to leave a copy of a
    signed player in league.free_agents / overseas_free_agents, so he showed on the FA
    wire while still under contract. Drop them from the pools.
    """
    if league is None:
        return 0
    owned = owned_player_ids(league)
    removed = 0
    for attr in ("free_agents", "overseas_free_agents"):
        pool = list(_get(league, attr, None) or [])
        if not pool:
            continue
        keep = []
        seen: set = set()
        for p in pool:
            pid = _player_id(p)
            if pid and (pid in owned or pid in seen):
                removed += 1
                continue
            if pid:
                seen.add(pid)
            keep.append(p)
        if len(keep) != len(pool):
            try:
                setattr(league, attr, keep)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    return removed


# ---------------------------------------------------------------------------
# Money normalization — single hydration path for legacy saves
# ---------------------------------------------------------------------------

MONEY_FIELDS = (
    "aav_m", "cap_hit_m", "base_salary_m", "salary_m",
    "signing_bonus_m", "performance_bonus_m", "buyout_penalty_m",
    "schedule_a_bonus_m", "schedule_b_bonus_m", "maximum_performance_bonus_m",
    "earned_bonuses_m", "minor_salary_m",
)
def normalize_money_m(value: Any) -> float:
    return normalize_money_to_millions(value)


# The only fields normalize_contract_dict reads from a non-dict contract (object
# contracts, or a player with no contract dict). uses_nhl_contract_slot keys its memo
# on these.
_OBJECT_CONTRACT_KEYS: Tuple[str, ...] = (
    "contract_type", "type", "years", "years_remaining", "aav_m", "cap_hit_m",
    "base_salary_m", "salary_m", "signing_bonus_m", "performance_bonus_m",
    "buyout_penalty_m", "rights_status", "rights", "expiry_status", "expiry_year",
    "no_trade_clause", "no_move_clause", "no_movement_clause", "clause_type", "ntc", "nmc", "two_way", "source",
    "ntc_mode", "ntc_teams", "modified_no_trade_teams", "approved_trade_teams",
    "bad_contract_type", "bad_contract_score", "aav", "cap_hit", "salary_aav",
    "term", "term_remaining", "remaining_years",
)


def normalize_contract_dict(raw: Any) -> Dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        src = dict(raw)
    else:
        src = {k: getattr(raw, k, None) for k in _OBJECT_CONTRACT_KEYS if hasattr(raw, k) or k in ("aav", "cap_hit")}

    out: Dict[str, Any] = {}
    for legacy, modern in (("aav", "aav_m"), ("cap_hit", "cap_hit_m"), ("salary", "salary_m")):
        if modern not in src or not src.get(modern):
            if src.get(legacy):
                src[modern] = src[legacy]

    for field in MONEY_FIELDS:
        if field in src and src[field] is not None:
            out[field] = round(max(0.0, normalize_money_m(src[field])), 3)

    aav = out.get("aav_m") or out.get("cap_hit_m") or 0.0
    bonus = float(out.get("signing_bonus_m") or src.get("signing_bonus_m") or 0.0)
    yrs_for_cap = max(1, int(out.get("years") or out.get("years_remaining") or src.get("years") or 1))
    if aav > 0:
        out.setdefault("aav_m", aav)
        prorated = compute_prorated_cap_hit_m(aav, yrs_for_cap, bonus)
        out.setdefault("cap_hit_m", prorated if bonus > 0 else aav)
        out.setdefault("base_salary_m", aav)
        out.setdefault("salary_m", aav)
    else:
        out.setdefault("aav_m", 0.0)
        out.setdefault("cap_hit_m", 0.0)
        out.setdefault("base_salary_m", 0.0)
        out.setdefault("salary_m", 0.0)
    out.setdefault("signing_bonus_m", 0.0)
    out.setdefault("performance_bonus_m", 0.0)
    out.setdefault("buyout_penalty_m", 0.0)
    out.setdefault("schedule_a_bonus_m", float(out.get("schedule_a_bonus_m") or 0.0))
    out.setdefault("schedule_b_bonus_m", float(out.get("schedule_b_bonus_m") or 0.0))
    out.setdefault(
        "maximum_performance_bonus_m",
        float(
            out.get("maximum_performance_bonus_m")
            or (out["schedule_a_bonus_m"] + out["schedule_b_bonus_m"])
            or out.get("performance_bonus_m")
            or 0.0
        ),
    )
    out.setdefault("earned_bonuses_m", float(out.get("earned_bonuses_m") or 0.0))
    out.setdefault("minor_salary_m", float(out.get("minor_salary_m") or 0.0))

    ctype_raw = str(src.get("contract_type") or src.get("type") or "STANDARD")
    ctype = _normalize_contract_type_token(ctype_raw)
    out["type"] = ctype
    out["contract_type"] = ctype
    # Explicit SPC flag — slot eligibility must not depend only on salary fields.
    if "is_nhl_spc" in src and src.get("is_nhl_spc") is not None:
        out["is_nhl_spc"] = bool(src.get("is_nhl_spc"))
    else:
        out["is_nhl_spc"] = ctype not in _NON_NHL_SPC_TYPES and ctype != ""
    out["nhl_spc"] = out["is_nhl_spc"]
    out["standard_player_contract"] = bool(out["is_nhl_spc"])

    yrs_rem = src.get("years_remaining")
    if yrs_rem is None:
        yrs_rem = src.get("term_remaining", src.get("remaining_years", src.get("term", src.get("years"))))
    if yrs_rem is None:
        out["years_remaining"] = 0
        out["years"] = max(0, int(src.get("years") or 0))
    else:
        try:
            out["years_remaining"] = max(0, int(yrs_rem))
            out["years"] = max(0, int(src.get("years") or out["years_remaining"] or 0))
        except (TypeError, ValueError):
            out["years_remaining"] = 0
            out["years"] = 0

    out["rights"] = str(src.get("rights_status") or src.get("rights") or "UFA").upper()
    out["rights_status"] = out["rights"]
    if src.get("rights_source"):
        out["rights_source"] = str(src.get("rights_source"))
    out["expiry_status"] = str(src.get("expiry_status") or out["rights"]).upper()
    out["expiry_year"] = int(src.get("expiry_year") or 0)
    out["ntc"] = bool(src.get("no_trade_clause") or src.get("ntc"))
    out["nmc"] = bool(src.get("no_move_clause") or src.get("no_movement_clause") or src.get("nmc"))
    ntc_mode = str(src.get("ntc_mode") or "").upper()
    if not ntc_mode:
        if out["nmc"]:
            ntc_mode = "NONE"
        elif int(src.get("modified_no_trade_teams") or 0) > 0 or src.get("clause_type") in ("M-NTC", "MNTC"):
            ntc_mode = "MODIFIED"
        elif out["ntc"]:
            ntc_mode = "FULL"
        else:
            ntc_mode = "NONE"
    out["ntc_mode"] = ntc_mode
    out["modified_no_trade_teams"] = int(src.get("modified_no_trade_teams") or 0)
    if ntc_mode == "MODIFIED" and out["modified_no_trade_teams"] <= 0:
        out["modified_no_trade_teams"] = DEFAULT_MNTC_TEAM_COUNT
    teams = list(src.get("ntc_teams") or src.get("approved_trade_teams") or [])
    out["ntc_teams"] = teams
    out["approved_trade_teams"] = teams
    # Full no-trade only. A modified list keeps ntc_mode / modified_no_trade_teams.
    out["ntc"] = ntc_mode == "FULL" and not out["nmc"]
    out["no_trade_clause"] = out["ntc"]
    out["no_move_clause"] = out["nmc"]
    out["two_way"] = bool(src.get("two_way", False))
    out["is_one_way"] = bool(src.get("is_one_way", not out["two_way"]))
    out["is_two_way"] = out["two_way"]
    out["is_entry_level"] = bool(src.get("is_entry_level", ctype == "ELC"))
    out["source"] = str(src.get("source") or "generated")
    out["schema_version"] = int(src.get("schema_version") or CONTRACT_SCHEMA_VERSION)
    # Preserve structured year arrays / bonus schedules when present
    for key in (
        "nhl_salary_by_year_m",
        "minor_salary_by_year_m",
        "signing_bonus_by_year_m",
        "performance_bonus_by_year_m",
        "cap_advantage_m",
        "bonus_conditions",
        "development_promise",
        "assignment_plan",
        "offer_template_id",
        "negotiation_id",
        "clause_type",
        "effective_season",
        "can_slide",
        "slide_eligible",
        "slide_years_used",
        "slide_triggered",
        "slide_games_threshold",
        "season_cap_hits",
        "clause_by_year",
        "clause_kicks_in_year",
        "clause_future_type",
        "clause_active",
        "clause_display",
        "extension_aav_m",
        "extension_years_remaining",
        "extension_years",
        "user_signed",
        "pending_july1_expiry",
    ):
        if key in src and src[key] is not None:
            out[key] = src[key]
    if src.get("bad_contract_type"):
        out["bad_contract_type"] = str(src["bad_contract_type"])
    _apply_contract_type_truth(out)
    if isinstance(src.get("pending_extension"), dict) and float(src["pending_extension"].get("aav_m") or 0) > 0:
        out["pending_extension"] = dict(src["pending_extension"])
    _repair_pending_extension_fields(out)
    _sync_term_from_season_cap_hits(out, out.get("effective_season"))
    return out


def _sync_term_from_season_cap_hits(c: Dict[str, Any], season_year: Optional[int] = None) -> None:
    """Align years_remaining / expiry with Spotrac season_cap_hits when present."""
    if not isinstance(c, dict):
        return
    # A deal already flagged for this July is in its last year on purpose.
    # The original cap grid still lists every season of the contract, and
    # rewriting years from that grid put the AAV back on next year's books.
    if c.get("pending_july1_expiry"):
        # Keep a real multi-year term if the flag is stale. Only a last-year
        # deal is protected from the old cap grid stretching it back out.
        try:
            stored = int(c.get("years_remaining") or 1)
        except (TypeError, ValueError):
            stored = 1
        if stored <= 1:
            c["years_remaining"] = 1 if stored == 0 else stored
        return
    hits = [float(h) for h in (c.get("season_cap_hits") or []) if float(h or 0) > 0.05]
    if not hits:
        return
    cap = float(c.get("cap_hit_m") or c.get("aav_m") or hits[0] or 0)
    start = 0
    if cap > 0:
        matched = None
        for i, hit in enumerate(hits):
            if abs(hit - cap) <= 0.35:
                matched = i
                break
        if matched is not None:
            start = matched
    end = start + 1
    while end < len(hits) and abs(hits[end] - hits[start]) <= 0.35:
        end += 1
    yrs = min(max(end - start, 1), 8)
    c["years_remaining"] = yrs
    c["years"] = max(int(c.get("years") or 0), yrs)
    deal_hits = hits[start:end]
    if deal_hits and not c.get("nhl_salary_by_year_m"):
        c["nhl_salary_by_year_m"] = [round(h, 3) for h in deal_hits]
    try:
        sy = int(season_year) if season_year is not None else 0
    except (TypeError, ValueError):
        sy = 0
    try:
        es = int(c.get("effective_season") or 0)
    except (TypeError, ValueError):
        es = 0
    # A deal that already starts next season (re-sign, or a term repair after the
    # year was played) must not be pulled back onto the season that just ended.
    if es > sy:
        sy = es
    if sy > 0:
        c["effective_season"] = sy
        c["expiry_year"] = sy + yrs
    _apply_clause_year_schedule(c, sy)


# CapWages "years remaining" is counted from the 2026-27 season.
CAPWAGES_SNAPSHOT_SEASON = 2026


def forward_years_from_reported(
    reported_years: int,
    season_year: int,
    *,
    season_already_played: bool,
) -> int:
    """Years still owed after this game's season, from a 2026-27 years-remaining report.

    A report of 2 in 2026-27 means this season and the next. Once that season has
    been played, one of those years is gone.
    """
    try:
        reported = int(reported_years)
        season = int(season_year)
    except (TypeError, ValueError):
        return 0
    if reported <= 0:
        return 0
    forward = reported - (season - CAPWAGES_SNAPSHOT_SEASON)
    if season_already_played:
        forward -= 1
    return int(forward)


def is_current_ufa_class(
    *,
    years_remaining: int,
    expiry_year: int,
    season_year: int,
    pending_july1: bool,
    extension_signed: bool,
) -> bool:
    """True only for deals that end this July — not anyone with a year still on the books."""
    if extension_signed:
        return False
    try:
        years = int(years_remaining or 0)
        expiry = int(expiry_year or 0)
        season = int(season_year or 0)
    except (TypeError, ValueError):
        return False
    fa_year = season + 1
    if years > 1 and not pending_july1:
        return False
    # expiry_year is the first offseason they are unsigned. 2028 means they play 2027-28.
    if expiry > fa_year and not pending_july1:
        return False
    if pending_july1 and years <= 1:
        return True
    return years <= 1 and (expiry <= 0 or expiry <= fa_year)


def stamp_forward_contract_term(
    contract: Dict[str, Any],
    player: Any,
    forward_years: int,
    season_year: int,
    *,
    season_already_played: bool,
) -> bool:
    """Write the years still left so a cap-sheet 1-year stub is not this July's UFA."""
    if not isinstance(contract, dict):
        return False
    if contract.get("user_signed"):
        return False
    src = str(contract.get("source") or "").lower()
    if src in ("signed", "re_sign", "ufa", "free_agent", "fa", "arbitration"):
        return False
    try:
        forward = int(forward_years)
    except (TypeError, ValueError):
        return False
    if forward <= 0:
        return False
    hits = [float(h) for h in (contract.get("season_cap_hits") or []) if float(h or 0) > 0.05]
    stored = int(contract.get("years_remaining") or 0)
    # A real multi-year grid already on the deal wins over an outside report.
    if len(hits) > 1 and stored > 1:
        return False
    start = int(season_year) + (1 if season_already_played else 0)
    contract["years_remaining"] = forward
    contract["years"] = max(int(contract.get("years") or 0), forward)
    contract["effective_season"] = start
    contract["expiry_year"] = start + forward
    contract.pop("pending_july1_expiry", None)
    aav = float(contract.get("aav_m") or contract.get("cap_hit_m") or 0)
    if aav > 0:
        contract["season_cap_hits"] = [round(aav, 3)] * min(forward, 8)
    if player is not None:
        try:
            setattr(player, "pending_july1_expiry", False)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return True


def _clause_token(raw: Any) -> str:
    text = str(raw or "").upper().replace(" ", "")
    if text in ("NMC", "NOMOVE", "NO-MOVE"):
        return "NMC"
    if text in ("M-NTC", "MNTC", "MODIFIED"):
        return "M-NTC"
    if text in ("NTC", "NOTRADE", "NO-TRADE"):
        return "NTC"
    return ""


def _clear_live_clause(c: Dict[str, Any]) -> None:
    c["no_move_clause"] = False
    c["no_trade_clause"] = False
    c["nmc"] = False
    c["ntc"] = False
    c["ntc_mode"] = "NONE"
    c["clause_type"] = "None"
    c["modified_no_trade_teams"] = 0
    c["clause_active"] = False


def _set_live_clause(c: Dict[str, Any], token: str) -> None:
    c["clause_active"] = True
    c["clause_future_type"] = ""
    if token == "NMC":
        c["no_move_clause"] = True
        c["nmc"] = True
        c["no_trade_clause"] = False
        c["ntc"] = False
        c["ntc_mode"] = "NONE"
        c["clause_type"] = "NMC"
        c["modified_no_trade_teams"] = 0
    elif token == "M-NTC":
        c["no_move_clause"] = False
        c["nmc"] = False
        c["no_trade_clause"] = False
        c["ntc"] = False
        c["ntc_mode"] = "MODIFIED"
        c["clause_type"] = "M-NTC"
        if int(c.get("modified_no_trade_teams") or 0) <= 0:
            c["modified_no_trade_teams"] = 10
    elif token == "NTC":
        c["no_move_clause"] = False
        c["nmc"] = False
        c["no_trade_clause"] = True
        c["ntc"] = True
        c["ntc_mode"] = "FULL"
        c["clause_type"] = "NTC"
        c["modified_no_trade_teams"] = 0


def clause_schedule_label(schedule: List[str], season_year: int) -> str:
    """Human label: active now, or 'NTC starts 2027-28', including a later upgrade."""
    events: List[tuple] = []
    prev = ""
    for i, raw in enumerate(schedule or []):
        tok = _clause_token(raw)
        if tok and tok != prev:
            events.append((tok, i))
        prev = tok
    if not events:
        return ""
    try:
        sy = int(season_year or 0)
    except (TypeError, ValueError):
        sy = 0
    parts: List[str] = []
    for n, (tok, i) in enumerate(events):
        year = (sy + i) if sy else 0
        if i == 0:
            parts.append(tok)
        elif n == 0 and year:
            parts.append(f"{tok} starts {year}-{str(year + 1)[-2:]}")
        elif year:
            parts.append(f"{tok} {year}-{str(year + 1)[-2:]}")
        else:
            parts.append(f"{tok} year {i + 1}")
    return " · ".join(parts)


def _apply_clause_year_schedule(c: Dict[str, Any], season_year: Optional[int] = None, age: Any = None) -> None:
    """Turn Spotrac's per-season clause marks into live vs not-yet-kicked-in flags.

    A mark on a later cap-hit cell does not block trades this season.
    """
    if not isinstance(c, dict):
        return
    raw = c.get("clause_by_year")
    if not isinstance(raw, list) or not any(_clause_token(x) for x in raw):
        return
    hits = [float(h) for h in (c.get("season_cap_hits") or []) if float(h or 0) > 0.05]
    sched = [_clause_token(x) for x in raw]
    if hits and len(sched) < len(hits):
        sched = sched + [""] * (len(hits) - len(sched))
    cap = float(c.get("cap_hit_m") or c.get("aav_m") or (hits[0] if hits else 0) or 0)
    start = 0
    if hits and cap > 0:
        for i, hit in enumerate(hits):
            if abs(hit - cap) <= 0.35:
                start = i
                break
    end = start + 1
    if hits:
        while end < len(hits) and abs(hits[end] - hits[start]) <= 0.35:
            end += 1
    pe = c.get("pending_extension")
    if isinstance(pe, dict) and end < len(sched) and any(sched[end:]):
        pe = dict(pe)
        pe["clause_by_year"] = sched[end:]
        if hits and end < len(hits):
            pe["season_cap_hits"] = [round(h, 3) for h in hits[end:]]
        c["pending_extension"] = pe
    from app.sim_engine.trades.trade_rules import clause_not_started

    if clause_not_started(c, age if age is not None else c.get("age")):
        # The mark belongs to the next deal: this season he can be traded freely.
        for i in range(start, min(end, len(sched))):
            sched[i] = ""
        _clear_live_clause(c)
    window = sched[start:] if start < len(sched) else []
    c["clause_by_year"] = sched
    try:
        sy = int(season_year if season_year else c.get("effective_season") or 0)
    except (TypeError, ValueError):
        sy = 0
    current = window[0] if window else ""
    future_i = next((i for i, tok in enumerate(window) if tok), None)
    if current:
        _set_live_clause(c, current)
        c["clause_kicks_in_year"] = sy if sy else int(c.get("clause_kicks_in_year") or 0)
        c["clause_future_type"] = ""
    elif future_i is not None:
        _clear_live_clause(c)
        c["clause_future_type"] = window[future_i]
        c["clause_kicks_in_year"] = (sy + future_i) if sy else int(c.get("clause_kicks_in_year") or 0)
    else:
        return
    label = clause_schedule_label(window, sy)
    if label:
        c["clause_display"] = label


def clause_timing_fields(player_or_contract: Any) -> Dict[str, Any]:
    """Active clause (blocks trades) plus the Spotrac kick-in label for UI."""
    c = normalize_contract_payload(player_or_contract)
    active = "None"
    if c.get("nmc") or c.get("no_move_clause"):
        active = "NMC"
    elif str(c.get("ntc_mode") or "").upper() in ("MODIFIED", "M-NTC", "MNTC") or str(c.get("clause_type") or "").upper() in ("M-NTC", "MNTC"):
        active = "M-NTC"
    elif c.get("ntc") or c.get("no_trade_clause") or str(c.get("ntc_mode") or "").upper() == "FULL":
        active = "NTC"
    display = str(c.get("clause_display") or "").strip()
    if not display or display == "None":
        display = active
    pending = str(c.get("clause_future_type") or "").strip()
    try:
        kick = int(c.get("clause_kicks_in_year") or 0)
    except (TypeError, ValueError):
        kick = 0
    if active != "None":
        pending = ""
    return {
        "clause": active,
        "clause_display": display if display else "None",
        "clause_pending": pending or None,
        "clause_kicks_in_year": kick or None,
        "clause_active": active != "None",
    }


def advance_dict_contract_one_season(c: Dict[str, Any], season_year: int) -> None:
    """Burn one contract year on dict-backed deals; keep season_cap_hits in step."""
    if not isinstance(c, dict):
        return
    hits = [float(h) for h in (c.get("season_cap_hits") or []) if float(h or 0) > 0.05]
    # Bank this season's cap advantage (cash paid above the cap hit) for
    # CBA recapture if the deal later ends early by retirement or buyout.
    try:
        yrs_now = int(c.get("years_remaining") or 0)
        if yrs_now > 0:
            sal = _tail_floats(c.get("nhl_salary_by_year_m"), yrs_now)
            bon = _tail_floats(c.get("signing_bonus_by_year_m"), yrs_now)
            if sal is not None or bon is not None:
                paid = (sal[0] if sal else 0.0) + (bon[0] if bon else 0.0)
                hit_now = hits[0] if hits else float(c.get("cap_hit_m") or c.get("aav_m") or 0.0)
                if paid > 0 and hit_now > 0:
                    c["cap_advantage_m"] = round(float(c.get("cap_advantage_m") or 0.0) + (paid - hit_now), 3)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    sched = c.get("clause_by_year")
    if isinstance(sched, list) and sched:
        c["clause_by_year"] = list(sched[1:])
    if hits:
        c["season_cap_hits"] = [round(h, 3) for h in hits[1:]]
        if c["season_cap_hits"]:
            nh = float(c["season_cap_hits"][0])
            if nh > 0 and abs(nh - float(c.get("cap_hit_m") or c.get("aav_m") or 0)) > 0.35:
                c["cap_hit_m"] = round(nh, 3)
                c["aav_m"] = round(nh, 3)
        arr = c.get("nhl_salary_by_year_m")
        if isinstance(arr, list) and len(arr) > 1:
            c["nhl_salary_by_year_m"] = [round(float(x), 3) for x in arr[1:]]
    try:
        es = int(c.get("effective_season") or season_year or 0)
    except (TypeError, ValueError):
        es = int(season_year or 0)
    if es > 0:
        c["effective_season"] = es + 1
    c["years_remaining"] = max(0, int(c.get("years_remaining", 0)) - 1)
    burned_years = int(c["years_remaining"])
    if c.get("season_cap_hits") or c.get("clause_by_year"):
        _sync_term_from_season_cap_hits(c, c.get("effective_season"))
        _apply_clause_year_schedule(c, c.get("effective_season"))
        # Import repair may lengthen a deal from its cap grid. A season tick must
        # not: the grid is often the original curve, and writing it back kept
        # expired contracts on the books for the rest of a franchise.
        try:
            if int(c.get("years_remaining") or 0) > burned_years:
                c["years_remaining"] = burned_years
                es = int(c.get("effective_season") or 0)
                if es > 0:
                    c["expiry_year"] = es + burned_years
        except (TypeError, ValueError):
            pass
    elif int(c.get("expiry_year") or 0) > 0:
        try:
            c["expiry_year"] = int(c["expiry_year"])
        except (TypeError, ValueError):
            pass


def _team_abbrev(team: Any) -> str:
    return str(
        _get(team, "abbrev", None)
        or _get(team, "abbr", None)
        or _get(team, "abbreviation", None)
        or ""
    ).upper()


def _contract_eligible_for_spotrac_restamp(player: Any, c: Dict[str, Any]) -> bool:
    if c.get("user_signed"):
        return False
    # A minor-league deal signed in this save is his contract now, not a stale Spotrac row.
    if str(c.get("contract_type") or c.get("type") or "").upper() in ("AHL", "ECHL", "AHL_ECHL", "AHL_ECHL_TWO_WAY", "AHL/ECHL", "PTO"):
        return False
    src = str(c.get("source") or "").lower()
    if src in ("re_sign", "ufa", "free_agent", "fa", "arbitration", "generated", "estimated", "bootstrap", "signed"):
        return False
    if "spotrac" in src or "real_nhl" in src:
        return True
    # A named source that isn't the import is a deal signed in this save (qualifying offer,
    # bridge, offer sheet...). The old real contract used to be stamped over it every fall:
    # an 87 goalie went back to his expired $2.0M.
    return not src and bool(getattr(player, "real_nhl_contract", False) or getattr(player, "real_nhl_import", False))


def _cache_missing_clause_schedule(cache: Any) -> bool:
    """True when a stored Spotrac pull predates per-year NTC/NMC marks."""
    if not isinstance(cache, dict) or not cache:
        return True
    for team_rows in list(cache.values())[:8]:
        if not isinstance(team_rows, dict):
            continue
        for row in list(team_rows.values())[:16]:
            rows = row if isinstance(row, list) else [row]
            for item in rows:
                if isinstance(item, dict) and "clause_by_year" in item:
                    return False
    return True


def _restamp_spotrac_contract_from_cache(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
    contracts_by_team: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bool:
    """Re-apply Spotrac yearly grid when term or clause years were dropped."""
    c = normalize_contract_dict(_get(player, "contract", None) or {})
    needs_hits = not c.get("season_cap_hits")
    needs_clause = "clause_by_year" not in c
    if not needs_hits and not needs_clause:
        return False
    if not _contract_eligible_for_spotrac_restamp(player, c):
        return False
    cache = contracts_by_team
    if cache is None and league is not None:
        cache = getattr(league, "real_nhl_spotrac_contracts", None)
    if not isinstance(cache, dict) or not cache:
        return False
    abbr = _team_abbrev(team)
    if not abbr:
        return False
    try:
        from services.real_nhl_contracts import match_contract_for_player

        fresh = match_contract_for_player(
            _player_name(player),
            abbr,
            cache,
            position_code=_player_pos(player),
        )
    except Exception:
        return False
    if not isinstance(fresh, dict):
        return False
    try:
        if int(fresh.get("expiry_year") or 0) and int(fresh["expiry_year"]) < int(c.get("expiry_year") or 0):
            return False  # the real deal ran out before the one he is on now
        if int(c.get("years_remaining") or 0) > int(fresh.get("years_remaining") or 0) > 0:
            return False
        # The import is a first-season snapshot: an extension it calls pending may be running.
        ext = fresh.get("pending_extension")
        if isinstance(ext, dict) and float(c.get("aav_m") or 0.0) > 0 and abs(
            float(ext.get("aav_m") or 0.0) - float(c.get("aav_m") or 0.0)
        ) < 0.01 and abs(float(fresh.get("aav_m") or 0.0) - float(c.get("aav_m") or 0.0)) >= 0.01:
            return False
    except (TypeError, ValueError):
        pass
    if needs_hits and not fresh.get("season_cap_hits"):
        return False
    if needs_clause and "clause_by_year" not in fresh and not needs_hits:
        return False
    merged = dict(c)
    keys = ["source"]
    if needs_hits:
        keys.extend([
            "season_cap_hits",
            "aav_m",
            "cap_hit_m",
            "years",
            "years_remaining",
            "rights_status",
            "pending_extension",
            "extension_aav_m",
            "extension_years_remaining",
            "extension_years",
        ])
    if needs_clause or needs_hits:
        keys.extend([
            "clause_by_year",
            "clause_future_type",
            "clause_kicks_in_year",
            "clause_active",
            "no_trade_clause",
            "no_move_clause",
            "ntc_mode",
            "clause_type",
            "modified_no_trade_teams",
        ])
    keep_signed_ext = (
        isinstance(c.get("pending_extension"), dict)
        and (
            c["pending_extension"].get("user_signed")
            or str(c["pending_extension"].get("source") or "").lower() == "signed"
        )
    )
    for key in keys:
        if key == "pending_extension" and keep_signed_ext:
            continue
        if fresh.get(key) is not None:
            merged[key] = fresh[key]
    merged["effective_season"] = int(season_year)
    apply_contract_to_player(player, merged, int(season_year))
    return True


def repair_player_contract_terms(
    player: Any,
    season_year: int,
    *,
    team: Any = None,
    league: Any = None,
    contracts_by_team: Optional[Dict[str, Dict[str, Any]]] = None,
) -> bool:
    """Normalize + align term fields from Spotrac season_cap_hits when available."""
    if player is None or bool(_get(player, "retired", False)):
        return False
    changed = False
    if team is not None:
        changed = _restamp_spotrac_contract_from_cache(
            player, team, league, season_year, contracts_by_team
        )
    hydrate_player_contract(player, season_year)
    c = normalize_contract_dict(_get(player, "contract", None) or {})
    if isinstance(_get(player, "contract", None), dict):
        live = _get(player, "contract", None)
        if isinstance(live, dict):
            live.update({k: v for k, v in c.items() if k in live or v is not None})
    return changed or bool(c.get("season_cap_hits"))


def iter_league_all_players(league: Any):
    """Yield (player, team_or_none) for every contracted body in the league."""
    seen: set = set()
    for team in list(_get(league, "teams", None) or []):
        for p in iter_org_contract_players(team):
            key = _org_player_dedupe_key(p)
            if key in seen:
                continue
            seen.add(key)
            yield p, team
    for pool in ("free_agents", "overseas_free_agents"):
        for p in list(_get(league, pool, None) or []):
            if bool(_get(p, "retired", False)):
                continue
            key = _org_player_dedupe_key(p)
            if key in seen:
                continue
            seen.add(key)
            yield p, None


def _maybe_load_spotrac_contract_cache(league: Any, season_year: int) -> Optional[Dict[str, Dict[str, Any]]]:
    """One Spotrac pull per session for Real NHL saves missing the embedded contract grid."""
    existing = getattr(league, "real_nhl_spotrac_contracts", None)
    stale_clauses = _cache_missing_clause_schedule(existing)
    if isinstance(existing, dict) and existing and not stale_clauses:
        return existing
    if stale_clauses and bool(getattr(league, "_spotrac_clause_schedule_refreshed", False)):
        return existing if isinstance(existing, dict) else None
    if not getattr(league, "real_nhl_import_meta", None):
        return existing if isinstance(existing, dict) else None
    if bool(getattr(league, "_spotrac_contract_cache_loaded", False)):
        return existing if isinstance(existing, dict) else None
    try:
        setattr(league, "_spotrac_contract_cache_loaded", True)
        if stale_clauses:
            setattr(league, "_spotrac_clause_schedule_refreshed", True)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    abbrs = sorted(
        {
            _team_abbrev(t)
            for t in list(_get(league, "teams", None) or [])
            if _team_abbrev(t)
        }
    )
    if not abbrs:
        return None
    try:
        from services.real_nhl_contracts import fetch_league_contracts_by_team

        by_team, _, _ = fetch_league_contracts_by_team(abbrs, int(season_year), max_workers=10)
        if isinstance(by_team, dict) and by_team:
            try:
                setattr(league, "real_nhl_spotrac_contracts", by_team)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            return by_team
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return None


def repair_league_contract_terms(
    league: Any,
    season_year: int,
    contracts_by_team: Optional[Dict[str, Dict[str, Any]]] = None,
) -> int:
    """League-wide Spotrac term repair (all 32 clubs + FA pools). Returns players touched."""
    if league is None:
        return 0
    # Opening the cap desk, the FA wire, and a cap sync all call this. Walking
    # every contract (and possibly refetching Spotrac) on each of those was a
    # multi-second hit, and a season sim that refreshed cap did it again.
    if contracts_by_team is None:
        try:
            if int(getattr(league, "_contract_terms_repaired_for", 0) or 0) == int(season_year):
                return 0
        except (TypeError, ValueError):
            pass
    cache = contracts_by_team
    if cache is None:
        cache = _maybe_load_spotrac_contract_cache(league, season_year)
    n = 0
    for player, team in iter_league_all_players(league):
        try:
            if repair_player_contract_terms(
                player,
                int(season_year),
                team=team,
                league=league,
                contracts_by_team=cache,
            ):
                n += 1
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        setattr(league, "_contract_terms_repaired_for", int(season_year))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return n


def _repair_pending_extension_fields(c: Dict[str, Any]) -> None:
    """Spotrac rows sometimes stamp extension_aav_m without nested pending_extension."""
    if not isinstance(c, dict):
        return
    pe = c.get("pending_extension")
    if isinstance(pe, dict) and float(pe.get("aav_m") or pe.get("cap_hit_m") or 0) > 0:
        return
    aav = float(c.get("extension_aav_m") or 0)
    yrs = int(c.get("extension_years_remaining") or c.get("extension_years") or 0)
    if aav > 0 and yrs > 0:
        c["pending_extension"] = {
            "aav_m": round(aav, 3),
            "cap_hit_m": round(aav, 3),
            "years": yrs,
            "years_remaining": yrs,
        }
        return
    hits = [float(h) for h in (c.get("season_cap_hits") or []) if float(h or 0) > 0.05]
    cur = float(c.get("cap_hit_m") or c.get("aav_m") or 0)
    if cur <= 0 or len(hits) < 2:
        return
    end = 0
    while end < len(hits) and abs(hits[end] - cur) <= 0.35:
        end += 1
    if end >= len(hits):
        return
    future = hits[end:]
    if not future or abs(future[0] - cur) <= 0.35:
        return
    ext_aav = round(sum(future) / len(future), 3)
    c["pending_extension"] = {
        "aav_m": ext_aav,
        "cap_hit_m": ext_aav,
        "years": min(len(future), 8),
        "years_remaining": min(len(future), 8),
    }
    c.setdefault("extension_aav_m", ext_aav)
    c.setdefault("extension_years_remaining", min(len(future), 8))


def _apply_contract_type_truth(c: Dict[str, Any]) -> None:
    """ELC label requires ELC_AAV_M cap hit; fake labels are relabeled."""
    cap = float(c.get("cap_hit_m") or c.get("aav_m") or 0.0)
    ctype = str(c.get("type") or c.get("contract_type") or "STANDARD").upper()
    true_elc_cap = cap > 0 and abs(cap - ELC_AAV_M) <= ELC_AAV_TOLERANCE
    if ctype == "ELC" and str(c.get("source") or "").startswith("real_nhl") and 0.5 <= cap <= 1.2:
        # Real entry-level deals carry their actual hit ($929K, $942K...). Keep the
        # ELC label (waiver exemption, slide) and the real number.
        return
    if ctype == "ELC":
        if true_elc_cap:
            c["cap_hit_m"] = ELC_AAV_M
            c["aav_m"] = ELC_AAV_M
            c["base_salary_m"] = ELC_AAV_M
            c["salary_m"] = ELC_AAV_M
            c["type"] = "ELC"
            c["contract_type"] = "ELC"
        else:
            rights = str(c.get("rights_status") or c.get("rights") or "RFA").upper()
            relabel = "RFA_BRIDGE" if "RFA" in rights else "STANDARD"
            c["type"] = relabel
            c["contract_type"] = relabel


_NORMALIZE_MEMO: "contextvars.ContextVar[Optional[Dict[int, Tuple[Any, Dict[str, Any]]]]]" = contextvars.ContextVar(
    "contract_normalize_memo", default=None
)


@contextlib.contextmanager
def contract_normalize_memo():
    """Reuse normalized contracts inside a read-only pass (payload serialization).

    Every accessor below re-normalizes the raw contract, and one serialized player row
    calls a dozen of them: the roster browser spent over half its build time redoing
    the same ~4,700 contracts. Only for code that does not change contracts meanwhile.
    """
    if _NORMALIZE_MEMO.get() is not None:
        yield
        return
    token = _NORMALIZE_MEMO.set({})
    try:
        yield
    finally:
        _NORMALIZE_MEMO.reset(token)


_NORMALIZED: Dict[bytes, Dict[str, Any]] = {}


def _contract_bytes(c: Dict[str, Any]) -> Optional[bytes]:
    """Every value in a contract as one key. None when it holds something that isn't plain data."""
    try:
        return marshal.dumps(c, 2)
    except (ValueError, TypeError):
        return None


def _copy_normalized(c: Dict[str, Any]) -> Dict[str, Any]:
    # Callers may edit the dict they get back; nested lists/dicts are copied one level down.
    return {k: (list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v) for k, v in c.items()}


def normalize_contract_payload(player_or_contract: Any) -> Dict[str, Any]:
    """Canonical read path for dict contracts and _GeneratedContract objects."""
    if player_or_contract is None:
        return {}
    memo = _NORMALIZE_MEMO.get()
    if memo is None:
        raw = _get(player_or_contract, "contract", None)
        if type(raw) is dict:
            # Same contract, same answer. Keyed by the contract's full contents, so any edit
            # is a miss. The sim asks this about 4,000 times a day.
            key = _contract_bytes(raw)
            if key is not None:
                done = _NORMALIZED.get(key)
                if done is None:
                    done = _normalize_contract_payload_uncached(player_or_contract)
                    if len(_NORMALIZED) > 20000:
                        _NORMALIZED.clear()
                    _NORMALIZED[key] = done
                return _copy_normalized(done)
    if memo is not None:
        raw = _get(player_or_contract, "contract", None)
        if raw is None:
            raw = player_or_contract
        hit = memo.get(id(raw))
        if hit is not None and hit[0] is raw:
            return _copy_normalized(hit[1])
        out = _normalize_contract_payload_uncached(player_or_contract)
        memo[id(raw)] = (raw, out)
        return _copy_normalized(out)
    return _normalize_contract_payload_uncached(player_or_contract)


def _heal_blown_up_hit(c: Dict[str, Any]) -> bool:
    """Some saves handed a club's whole cap room to one entry-level player ($83M for a $0.975M deal).

    The original cap grid is still on the contract, so read the real figure back from it.
    """
    try:
        hit = float(c.get("cap_hit_m") or c.get("aav_m") or 0.0)
        real = float((c.get("season_cap_hits") or [0])[0] or c.get("base_salary_m") or 0.0)
    except (TypeError, ValueError, IndexError):
        return False
    if hit <= 21.0 or not 0 < real < 2.0:
        return False
    for key in ("cap_hit_m", "aav_m", "salary_m"):
        if key in c:
            c[key] = round(real, 3)
    return True


def _normalize_contract_payload_uncached(player_or_contract: Any) -> Dict[str, Any]:
    if player_or_contract is None:
        return {}
    if _get(player_or_contract, "contract", None) is not None:
        raw = _get(player_or_contract, "contract", None)
    elif isinstance(player_or_contract, dict) and (
        "cap_hit_m" in player_or_contract or "contract_type" in player_or_contract or "type" in player_or_contract
    ):
        raw = player_or_contract
    elif hasattr(player_or_contract, "contract_type") or hasattr(player_or_contract, "cap_hit_m"):
        raw = player_or_contract
    else:
        raw = player_or_contract
    if raw is None:
        return {}
    out = normalize_contract_dict(raw)
    _heal_blown_up_hit(out)
    if isinstance(out.get("pending_extension"), dict) or str(out.get("contract_type") or "").upper() == "ELC":
        from app.sim_engine.trades.trade_rules import clause_not_started

        age = _player_age(player_or_contract) if raw is not player_or_contract else out.get("age")
        if clause_not_started(out, age):
            # Saves made before the import was fixed still carry next year's clause as this year's.
            _clear_live_clause(out)
            _apply_clause_year_schedule(out, out.get("effective_season"), age=age)
            if not out.get("clause_future_type"):
                out["clause_display"] = "None"
    return out


# ---------------------------------------------------------------------------
# Canonical contract accessors (screens / sim must use these)
# ---------------------------------------------------------------------------

def get_contract_cap_hit(contract: Any, season: Optional[int] = None) -> float:
    return _contract_cap_hit_n(normalize_contract_payload(contract), season)


def _contract_cap_hit_n(c: Dict[str, Any], season: Optional[int] = None) -> float:
    ctype = str(c.get("contract_type") or c.get("type") or "").upper()
    if ctype in ("AHL", "ECHL", "AHL_ECHL", "PTO", "ATO", "TRYOUT"):
        return float(c.get("cap_hit_m") or 0.0)
    # AAV is already the cap hit. Adding the signing bonus again charged the
    # bonus twice and, once years_remaining ticked to 1, dumped the whole bonus
    # onto this season.
    stored = c.get("cap_hit_m")
    try:
        stored_f = float(stored) if stored is not None else 0.0
    except (TypeError, ValueError):
        stored_f = 0.0
    aav = float(c.get("aav_m") or 0.0)
    if stored_f > 0 and aav > 0 and stored_f > aav + 1.0 and stored_f > aav * 1.25:
        return aav
    if stored_f > 0:
        return stored_f
    if aav > 0:
        return aav
    return aav


def get_contract_nhl_salary(contract: Any, season: Optional[int] = None) -> float:
    return _contract_nhl_salary_n(normalize_contract_payload(contract), season)


def _contract_nhl_salary_n(c: Dict[str, Any], season: Optional[int] = None) -> float:
    arr = c.get("nhl_salary_by_year_m")
    if isinstance(arr, list) and arr:
        idx = 0
        if season is not None and c.get("effective_season"):
            idx = max(0, int(season) - int(c["effective_season"]))
        return float(arr[min(idx, len(arr) - 1)])
    return float(c.get("salary_m") or c.get("base_salary_m") or c.get("aav_m") or 0.0)


def get_contract_minor_salary(contract: Any, season: Optional[int] = None) -> float:
    return _contract_minor_salary_n(normalize_contract_payload(contract), season)


def _contract_minor_salary_n(c: Dict[str, Any], season: Optional[int] = None) -> float:
    arr = c.get("minor_salary_by_year_m")
    if isinstance(arr, list) and arr:
        idx = 0
        if season is not None and c.get("effective_season"):
            idx = max(0, int(season) - int(c["effective_season"]))
        return float(arr[min(idx, len(arr) - 1)])
    return float(c.get("minor_salary_m") or 0.0)


def get_contract_bonus_total(contract: Any, season: Optional[int] = None) -> float:
    return _contract_bonus_total_n(normalize_contract_payload(contract), season)


def _contract_bonus_total_n(c: Dict[str, Any], season: Optional[int] = None) -> float:
    return float(
        c.get("maximum_performance_bonus_m")
        or (float(c.get("schedule_a_bonus_m") or 0) + float(c.get("schedule_b_bonus_m") or 0))
        or c.get("performance_bonus_m")
        or 0.0
    )


def get_contract_years_remaining(contract: Any, season: Optional[int] = None) -> int:
    return _contract_years_remaining_n(normalize_contract_payload(contract), season)


def _contract_years_remaining_n(c: Dict[str, Any], season: Optional[int] = None) -> int:
    return int(c.get("years_remaining") or 0)


def get_contract_clause(contract: Any, season: Optional[int] = None) -> Dict[str, Any]:
    return _contract_clause_n(normalize_contract_payload(contract), season)


def _contract_clause_n(c: Dict[str, Any], season: Optional[int] = None) -> Dict[str, Any]:
    return {
        "clause_type": c.get("clause_type") or (
            "NMC" if c.get("nmc") else (
                "M-NTC" if str(c.get("ntc_mode") or "").upper() == "MODIFIED" or int(c.get("modified_no_trade_teams") or 0) > 0
                else "NTC" if c.get("ntc") else "None"
            )
        ),
        "ntc": bool(c.get("ntc")),
        "nmc": bool(c.get("nmc")),
        "season": season,
    }


def is_contract_active(contract: Any, season: Optional[int] = None) -> bool:
    return _is_normalized_contract_active(normalize_contract_payload(contract), season)


def _is_normalized_contract_active(c: Dict[str, Any], season: Optional[int] = None) -> bool:
    """is_contract_active on a contract that is already normalized (no second pass)."""
    if not c:
        return False
    if int(c.get("years_remaining") or 0) <= 0 and float(c.get("aav_m") or 0) <= 0:
        return False
    if season is not None and c.get("expiry_year"):
        try:
            if int(season) >= int(c["expiry_year"]):
                return False
        except (TypeError, ValueError):
            pass
    return True


def does_contract_use_contract_slot(contract: Any, season: Optional[int] = None) -> bool:
    """NHL SPC eligibility — prefer explicit category; never infer solely from salary.

    Salary validation is separate: a malformed AAV does not drop an explicit SPC.
    """
    c = normalize_contract_payload(contract)
    if not c:
        return False
    ctype = _normalize_contract_type_token(c.get("contract_type") or c.get("type") or "")
    if ctype in _NON_NHL_SPC_TYPES:
        return False
    # Explicit flags win over inferred type aliases.
    if c.get("is_nhl_spc") is False or c.get("nhl_spc") is False or c.get("standard_player_contract") is False:
        return False
    if c.get("is_nhl_spc") is True or c.get("nhl_spc") is True or c.get("standard_player_contract") is True:
        return _is_normalized_contract_active(c, season)
    # Legacy: typed NHL deal without flag — active years gate; AAV is advisory only.
    if not _is_normalized_contract_active(c, season):
        return False
    yrs = int(c.get("years_remaining") or 0)
    if yrs <= 0:
        return False
    return True


_PLAIN_VALUES = frozenset((str, int, float, bool, type(None)))


def uses_nhl_contract_slot(player: Any, season: Optional[int] = None) -> bool:
    """NHL SPC consumes a 50-contract reserve slot regardless of NHL/AHL/ECHL assignment.

    One-way and two-way NHL deals both count. Pure AHL/ECHL/PTO deals do not.
    Retained-salary records are not SPCs and never count here.
    """
    if player is None or bool(_get(player, "retired", False)):
        return False
    if str(_get(player, "signed_status", "") or "").lower() == "unsigned":
        return False
    c = _get(player, "contract", None)
    if season is not None or isinstance(player, dict):
        return does_contract_use_contract_slot(player, season)
    # Every cap snapshot re-counts the 50-contract list, fully normalizing each deal
    # (~175k normalizations per 30 sim days). Memo on the player, keyed by everything
    # the normalization reads, so any change at all recomputes.
    if type(c) is dict:
        fp = (tuple(c), tuple([
            v if v.__class__ in _PLAIN_VALUES else tuple(v) if v.__class__ is list
            else tuple(sorted((str(a), repr(b)) for a, b in v.items())) if v.__class__ is dict else v
            for v in c.values()
        ]))
    elif isinstance(c, dict):
        fp = (id(c),) + tuple(
            (
                k,
                tuple(v) if isinstance(v, list)
                else tuple(sorted((str(a), repr(b)) for a, b in v.items())) if isinstance(v, dict)
                else v,
            )
            for k, v in c.items()
        )
    else:
        # Object contract, or no contract (the player object itself is read).
        raw = c if c is not None else player
        fp = (id(raw), c is None) + tuple(
            (hasattr(raw, k), tuple(v) if isinstance(v, list) else v)
            for k in _OBJECT_CONTRACT_KEYS
            for v in (getattr(raw, k, None),)
        )
    memo = getattr(player, "_slot_memo", None)
    if isinstance(memo, tuple) and len(memo) == 2 and memo[0] == fp:
        return bool(memo[1])
    res = does_contract_use_contract_slot(player, season)
    try:
        player._slot_memo = (fp, res)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return res


def _org_player_dedupe_key(player: Any) -> str:
    """Stable dedupe key. Missing IDs use object identity — never collapse many Nones to one."""
    pid = _player_id(player)
    if pid:
        return f"id:{pid}"
    return f"obj:{id(player)}"


def iter_org_contract_players(team: Any) -> List[Any]:
    """Unique org players across roster / AHL / ECHL / prospect_pool.

    prospect_pool may mix rights-only and signed development players; slot counting
    still filters via uses_nhl_contract_slot. Containers are ownership/assignment lists;
    flags like roster_location must be synced to the list that holds the player.
    """
    seen: set = set()
    out: List[Any] = []
    for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
        for p in list(_get(team, attr, None) or []):
            if bool(_get(p, "retired", False)):
                continue
            key = _org_player_dedupe_key(p)
            if key in seen:
                continue
            seen.add(key)
            out.append(p)
    return out


def get_contract_display_summary(contract: Any, season: Optional[int] = None) -> Dict[str, Any]:
    # Normalize once. Handing the normalized dict to the public accessors normalized
    # and copied it six more times per player row.
    c = normalize_contract_payload(contract)
    return {
        "type": c.get("contract_type") or c.get("type"),
        "years_remaining": _contract_years_remaining_n(c, season),
        "aav_m": float(c.get("aav_m") or 0),
        "cap_hit_m": _contract_cap_hit_n(c, season),
        "nhl_salary_m": _contract_nhl_salary_n(c, season),
        "minor_salary_m": _contract_minor_salary_n(c, season),
        "signing_bonus_m": float(c.get("signing_bonus_m") or 0),
        "performance_bonus_m": _contract_bonus_total_n(c, season),
        "two_way": bool(c.get("two_way")),
        "is_entry_level": bool(c.get("is_entry_level") or str(c.get("type") or "").upper() == "ELC"),
        "clause": _contract_clause_n(c, season),
        "schema_version": c.get("schema_version"),
    }


def get_player_contract_status(player: Any, season: Optional[int] = None) -> Dict[str, Any]:
    c = normalize_contract_payload(player)
    return {
        "has_contract": bool(c) and is_contract_active(c, season),
        "signed_status": str(getattr(player, "signed_status", "") or ""),
        "rights_status": str(getattr(player, "rights_status", "") or c.get("rights_status") or ""),
        "organizational_status": str(getattr(player, "organizational_status", "") or ""),
        "contract": get_contract_display_summary(c, season) if c else None,
        "elc_eligible": bool(getattr(player, "entry_level_contract_eligible", False)),
        "slide_eligible": bool(getattr(player, "elc_slide_eligible", False) or c.get("slide_eligible")),
    }


def contract_validation_result(
    *,
    allowed: bool,
    error_code: str = "",
    title: str = "",
    user_message: str = "",
    technical_message: str = "",
    blocking_reasons: Optional[List[str]] = None,
    warnings: Optional[List[str]] = None,
    **extra: Any,
) -> Dict[str, Any]:
    return {
        "allowed": bool(allowed),
        "ok": bool(allowed),
        "error_code": error_code or None,
        "title": title or None,
        "user_message": user_message or None,
        "technical_message": technical_message or None,
        "blocking_reasons": list(blocking_reasons or []),
        "warnings": list(warnings or []),
        **extra,
    }


def _contract_cap_hit_m(player: Any) -> float:
    c = normalize_contract_payload(player)
    if c.get("cap_hit_m", 0) > 0:
        return float(c["cap_hit_m"])
    try:
        return max(0.0, float(player_cap_hit_millions(player)))
    except Exception:
        return 0.0


def _contract_years_remaining(player: Any) -> int:
    c = normalize_contract_payload(player)
    if not c:
        return 0
    try:
        return max(0, int(c.get("years_remaining") or 0))
    except (TypeError, ValueError):
        return 0


def has_active_contract(player: Any) -> bool:
    c = normalize_contract_payload(player)
    if not c:
        return False
    yrs = _contract_years_remaining(player)
    if yrs <= 0:
        return False
    cap = _contract_cap_hit_m(player)
    if cap <= 0:
        return False
    ctype = str(c.get("type") or c.get("contract_type") or "").upper()
    if not ctype:
        return False
    if str(_get(player, "signed_status", "") or "").lower() == "unsigned":
        return False
    return True


def has_true_elc_contract(player: Any) -> bool:
    if not has_active_contract(player):
        return False
    c = normalize_contract_payload(player)
    if str(c.get("type") or c.get("contract_type") or "").upper() != "ELC":
        return False
    cap = _contract_cap_hit_m(player)
    return cap > 0 and abs(cap - ELC_AAV_M) <= ELC_AAV_TOLERANCE


def has_elc_contract(player: Any) -> bool:
    """Alias — only true ELC deals at ELC_AAV_M."""
    return has_true_elc_contract(player)


def _clear_expired_contract(player: Any) -> None:
    try:
        player.contract = None
        player.cap_hit_m = 0.0
        player.aav_m = 0.0
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def is_live_minor_contract(player: Any) -> bool:
    """An AHL / ECHL deal with time left. It carries no NHL cap hit, so has_active_contract
    (an NHL test) says no, and the cleanup below used to wipe every minor deal on refresh."""
    c = _get(player, "contract", None)
    if c is None:
        return False
    ctype = str(_get(c, "contract_type", "") or _get(c, "type", "") or "").upper()
    if ctype not in ("AHL", "ECHL", "AHL_ECHL", "AHL_ECHL_TWO_WAY", "AHL/ECHL"):
        return False
    try:
        yrs = int(_get(c, "years_remaining", 0) or 0)
        pay = float(_get(c, "minor_salary_m", 0) or _get(c, "aav_m", 0) or _get(c, "salary_m", 0) or 0)
    except (TypeError, ValueError):
        return False
    return yrs > 0 and pay > 0


def _strip_malformed_contract(player: Any) -> None:
    if _get(player, "contract", None) is not None and not has_active_contract(player) and not is_live_minor_contract(player):
        _clear_expired_contract(player)


def hydrate_player_contract(player: Any, season_year: Optional[int] = None) -> None:
    """Normalize legacy contract money on load. Idempotent."""
    _strip_malformed_contract(player)
    c = _get(player, "contract", None)
    if isinstance(c, dict) and bool(getattr(player, "pending_july1_expiry", False)):
        c["pending_july1_expiry"] = True
    if c is None:
        hit = player_cap_hit_millions(player)
        if hit <= 0:
            return
        normalized = normalize_contract_dict({
            "aav_m": hit, "cap_hit_m": hit,
            "years_remaining": max(0, int(_get(player, "years_remaining", 0) or 0)),
        })
    else:
        if isinstance(c, dict) and season_year is not None and not c.get("effective_season"):
            c = dict(c)
            c["effective_season"] = int(season_year)
        normalized = normalize_contract_dict(c)
        _heal_blown_up_hit(normalized)
        if season_year is not None:
            _sync_term_from_season_cap_hits(normalized, int(season_year))
            _apply_clause_year_schedule(normalized, normalized.get("effective_season") or int(season_year), age=_player_age(player))

    try:
        if isinstance(c, dict):
            c.clear()
            c.update(normalized)
        else:
            for k, v in normalized.items():
                try:
                    setattr(c, k, v)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
    except Exception:
        try:
            player.contract = normalized
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        player.cap_hit_m = normalized["cap_hit_m"]
        player.aav_m = normalized["aav_m"]
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    enforce_rookie_elc_maximum(player)
    if normalized.get("pending_july1_expiry"):
        try:
            setattr(player, "pending_july1_expiry", True)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


#: The date the running franchise is on. Moves deep in the sim have no session to ask.
TX_CLOCK: Dict[str, Any] = {"iso": "", "season": None}
_STAGE_DATE = {"awards": "06-20", "retirements": "06-21", "board_of_governors": "06-22", "salary_cap": "06-23", "development_report": "06-24",
               "draft_lottery": "06-24", "draft_combine": "06-25", "draft": "06-26", "draft_review": "06-27", "prospect_rights": "06-28",
               "re_sign": "06-30", "free_agency": "07-01"}


def summer_iso(session: Any) -> str:
    """The date in the offseason, "" at any other time.

    The calendar stands still in the summer, so everything that happened in June and July
    used to be dated the last day of the regular season. The stage tells the date.
    """
    if str(getattr(session, "phase", "") or "") != "offseason":
        return ""
    summer = _STAGE_DATE.get(str(getattr(session, "offseason_stage", "") or ""))
    year = int(getattr(session, "season_calendar_year", 0) or 0)
    if not summer or year <= 1900:
        return ""
    from datetime import date, timedelta

    day = date.fromisoformat(f"{year + 1}-{summer}")
    if summer == "07-01":
        day += timedelta(days=max(0, int(getattr(session, "fa_market_day", 0) or 0)))
    return day.isoformat()


def set_transaction_clock(session: Any) -> None:
    from services.franchise_sim import _calendar_iso_for_day

    iso = summer_iso(session) or str(_calendar_iso_for_day(session, int(getattr(session, "calendar_cursor", 0) or 0)) or "")[:10]
    TX_CLOCK["iso"] = iso
    TX_CLOCK["season"] = getattr(session, "season_calendar_year", None)
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is not None:
        league._today_iso = iso


def append_player_transaction(
    player: Any,
    *,
    kind: str,
    summary: str,
    season: Any = None,
    team_id: Any = None,
    detail: str = "",
) -> None:
    """Dossier career log: signings, trades, and the other moves that stick."""
    if player is None or not summary:
        return
    log = getattr(player, "transactions", None)
    if not isinstance(log, list):
        log = []
    row = {
        "type": str(kind or "move"),
        "summary": str(summary),
        "description": str(summary),
        "season": season if season is not None else TX_CLOCK["season"],
        "iso": TX_CLOCK["iso"],
    }
    if team_id not in (None, ""):
        row["team_id"] = str(team_id)
    if detail:
        row["detail"] = str(detail)
    if log and row["type"] == "trade" and log[-1].get("type") == "trade" and log[-1].get("season") == row["season"] and log[-1].get("iso", "") == row["iso"]:
        log.pop()  # the executor already logged this move; the caller's line says more
    if log and log[-1].get("summary") == row["summary"] and log[-1].get("season") == row["season"] and log[-1].get("iso", "") == row["iso"]:
        return
    log.append(row)
    try:
        # Signings and trades outlive the shuttle: drop the oldest call-ups first.
        while len(log) > 60:
            old = next((i for i, r in enumerate(log) if r.get("type") in ("callup", "senddown", "ir")), 0)
            log.pop(old)
        player.transactions = log
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _stamp_signing_club(player: Any, team: Any) -> None:
    """The contract helper has no club to write down; the signing itself does."""
    log = getattr(player, "transactions", None)
    tid = _get(team, "team_id", None) or _get(team, "id", None)
    if isinstance(log, list) and log and log[-1].get("type") == "signing" and tid not in (None, ""):
        log[-1].setdefault("team_id", str(tid))


def apply_contract_to_player(player: Any, contract: Dict[str, Any], season_year: int) -> None:
    payload = dict(contract or {})
    try:
        sy = int(season_year)
    except (TypeError, ValueError):
        sy = 0
    if sy > 0:
        payload.setdefault("effective_season", sy)
        _sync_term_from_season_cap_hits(payload, sy)
    normalized = normalize_contract_dict(payload)
    yrs = int(normalized.get("years_remaining") or normalized.get("years") or 1)
    if not normalized.get("expiry_year") and sy > 0:
        normalized["expiry_year"] = sy + yrs

    existing = _get(player, "contract", None)
    if isinstance(existing, dict):
        existing.clear()
        existing.update(normalized)
    elif existing is not None:
        for k, v in normalized.items():
            try:
                setattr(existing, k, v)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    else:
        try:
            player.contract = normalized
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        player.cap_hit_m = normalized["cap_hit_m"]
        player.aav_m = normalized["aav_m"]
        player.rights_status = normalized["rights_status"]
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if enforce_rookie_elc_maximum(player):
        fixed = _get(player, "contract", None)
        if isinstance(fixed, dict):
            normalized = fixed

    # Extension / re-sign replaces the pending July-1 burn — clear exclusivity flags
    # so the player is not force-expired into free agency on market open.
    try:
        setattr(player, "pending_july1_expiry", False)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        setattr(player, "ufa_exclusive", False)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if isinstance(normalized, dict):
        normalized.pop("pending_july1_expiry", None)
    existing_after = _get(player, "contract", None)
    if isinstance(existing_after, dict):
        existing_after.pop("pending_july1_expiry", None)

    try:
        source = str(normalized.get("source") or "")
        imported = source.startswith("real_nhl") or source in ("estimated", "bootstrap")
        if not imported:
            aav = float(normalized.get("aav_m") or normalized.get("cap_hit_m") or 0)
            yrs = int(normalized.get("years") or normalized.get("years_remaining") or 1)
            ctype = str(normalized.get("type") or normalized.get("contract_type") or "contract")
            append_player_transaction(
                player,
                kind="signing",
                summary=f"Signed a {yrs}-year {ctype} at ${aav:.2f}M AAV",
                season=sy or None,
            )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

def cap_books_for_session(session: Any) -> Dict[str, Any]:
    """One cap view for the hub, the salary-cap card, re-sign, and free agency.

    During the season the expiring class is still being paid, so it counts.
    Once the season is over, usable space is opening-day space: unsigned
    final-year deals come off, a signed extension replaces them, and the
    announced next cap is the ceiling.
    """
    in_season = _phase_is_in_season(session)
    try:
        sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
    except (TypeError, ValueError):
        sy = 2025
    cap_year = sy
    if not in_season and bool(getattr(session, "next_season_generated", False)):
        # The new league year already rolled (season reveal / preseason): this
        # season's books are the real ones. Opening-day mode here dropped every
        # deal in its final season and hid clubs that were over the cap.
        books = {
            "in_season": False,
            "season_year": sy,
            "count_expiring": True,
            "opening_day": False,
            "calendar_cursor": int(getattr(session, "calendar_cursor", 0) or 0),
            "regular_season_last_index": int(getattr(session, "nhl_regular_season_last_index", 192) or 192),
        }
        try:
            league = getattr(getattr(session, "sim", None), "league", None)
            if league is not None:
                league._session_cap_books = dict(books)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return books
    if not in_season:
        phase_now = str(getattr(session, "phase", "") or "").lower()
        league = getattr(getattr(session, "sim", None), "league", None)
        sched = getattr(league, "cap_schedule_m", None) if league is not None else None
        if phase_now in ("offseason", "post_cup"):
            # Opening-day books are next season's roster, so they are measured
            # against next season's cap from the first offseason screen. Waiting
            # for the salary-cap stage to set the schedule showed the old cap until
            # then (-$2.2M at Awards, +$10.2M two screens later).
            cap_year = sy + 1
        elif isinstance(sched, dict):
            try:
                if int(sy + 1) in {int(k) for k in sched}:
                    cap_year = sy + 1
            except (TypeError, ValueError):
                pass
    books = {
        "in_season": in_season,
        "season_year": cap_year,
        "count_expiring": in_season,
        "opening_day": not in_season,
        "calendar_cursor": int(getattr(session, "calendar_cursor", 0) or 0),
        "regular_season_last_index": int(getattr(session, "nhl_regular_season_last_index", 192) or 192),
    }
    try:
        league = getattr(getattr(session, "sim", None), "league", None)
        if league is not None:
            league._session_cap_books = dict(books)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return books


def offseason_books_snapshot(team: Any, league: Any) -> Optional[Dict[str, Any]]:
    """Opening-day cap snapshot on the same books the offseason screens show.

    Free-agent offers used to be checked against this season's cap while the
    desk displayed next season's opening-day space, so the two disagreed.
    Returns None during the season (the in-season snapshot is already right).
    """
    books = _get(league, "_session_cap_books", None)
    if not isinstance(books, dict) or books.get("in_season") or not books.get("opening_day"):
        return None
    try:
        return get_team_cap_snapshot_full(
            team,
            league,
            season_year=books.get("season_year"),
            calendar_cursor=int(books.get("calendar_cursor") or 0),
            regular_season_last_index=int(books.get("regular_season_last_index") or 192),
            count_expiring=False,
            opening_day=True,
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return None


def _phase_is_in_season(session: Any) -> bool:
    """Regular season and playoffs spend this year's cap, not next July's books."""
    phase = str(getattr(session, "phase", "") or "").lower()
    return phase in ("regular", "preseason", "playoffs", "playoff_ready")


def _close_band_m(want_aav: float) -> float:
    """How far under the ask still counts as the same offer.

    On a league-minimum deal, $100k is a real slice of the contract. On an $8M
    deal it is noise. The band is 2.5% of the ask, never under $80k and never
    over $400k.
    """
    ask = max(0.5, float(want_aav or 0.0))
    return max(0.08, min(0.40, ask * 0.025))


def _money_phrase(gap_m: float) -> str:
    mag = abs(float(gap_m or 0.0))
    if mag < 1.0:
        return f"${mag * 1000:.0f}k"
    return f"${mag:.2f}M"


def _agent_offer_dialogue(
    player: Any,
    *,
    gap_m: float,
    stay_label: str,
    years: int,
    want_years: int,
    accepted: bool,
    instant: bool,
    reason: str,
    counter_aav: Optional[float] = None,
    budged: bool = False,
    held_firm: bool = False,
) -> str:
    """What the agent says about the offer on the table. Millions, not nickels."""
    name = "The agent"
    try:
        from app.sim_engine.franchise.player_agent_engine import ensure_player_agent

        agent = ensure_player_agent(player, None)
        name = str((agent or {}).get("name") or name)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    who = _player_name(player)
    if accepted and instant:
        return f"{name}: {who} will sign this. Send the paperwork."
    if accepted:
        return f"{name}: {who} is taking this home. You'll have an answer in a day or two."
    if "protection" in (reason or "").lower():
        return f"{name}: {reason}. The money is not what is holding this up."
    if not accepted and gap_m >= 0 and reason and "over his ask" in reason:
        return f"{name}: It isn't the ask, it's the city. {reason}."
    if not accepted and held_firm:
        extra = ""
        if years + 1 < want_years:
            extra = f" He also wants {want_years} years, not {years}."
        return f"{name}: This offer upset him. He is not coming off the ask.{extra}"
    if years + 1 < want_years and gap_m > -0.5:
        money = ""
        if budged and counter_aav is not None:
            money = f" On the dollars, he will come down to ${float(counter_aav):.2f}M."
        return (
            f"{name}: The money is in the conversation. The term is not. "
            f"He wants {want_years} years, and you offered {years}.{money}"
        )
    if not accepted and budged and counter_aav is not None and gap_m < -0.05:
        return (
            f"{name}: He'll move. ${float(counter_aav):.2f}M AAV is the counter. "
            f"Meet that and this can get done."
        )
    # A hundred thousand is the story only on a small contract. On a star deal, say so.
    if abs(gap_m) <= 0.15 and not accepted:
        side = "under" if gap_m < 0 else "over"
        extra = f" {reason}." if reason else ""
        return (
            f"{name}: You're {_money_phrase(gap_m)} {side} the number. "
            f"That does not decide a deal this size.{extra} Tell me about term, a clause, or a bonus."
        )
    if -0.75 < gap_m < -0.15:
        return (
            f"{name}: {_money_phrase(gap_m)} short of the ask. We can bridge that if the term is what he asked for."
        )
    if gap_m <= -2.5:
        return (
            f"{name}: You're {_money_phrase(gap_m)} under the ask. That's the whole negotiation. "
            f"Come back closer and we'll keep talking."
        )
    if gap_m <= -0.75:
        return (
            f"{name}: Still {_money_phrase(gap_m)} short. A hundred thousand won't close it, "
            f"but we are not walking over nickels either."
        )
    if abs(gap_m) < 0.35:
        if stay_label == "High":
            return (
                f"{name}: {who} wants to stay. At the ask we're in the 70s — this is close if the term works."
            )
        if stay_label == "Low":
            return (
                f"{name}: That's the ask, and he is not itching to stay. Interest sits in the middle "
                f"until you go over it by millions."
            )
        return f"{name}: That's the number we asked for. Middle of the road until you sweeten it."
    if gap_m >= 2.0:
        return f"{name}: Now you're over the ask by real money. {who} will listen."
    if years + 1 < want_years:
        return f"{name}: The money is in range. The term is the problem — he wants {want_years} years."
    if reason:
        return f"{name}: {reason}. We can keep talking, but the gap has to be in the millions."
    return f"{name}: Put a real number on the table and I'll take it to {who}."


def _notify_contract_result(session: Any, text: str, *, priority: str = "HIGH") -> None:
    """Inbox line plus a popup so a submitted offer has a visible result."""
    if session is None or not text:
        return
    notes = getattr(session, "notifications", None)
    if not isinstance(notes, list):
        try:
            session.notifications = []
            notes = session.notifications
        except Exception:
            return
    row = {
        "id": f"notif:contract:{len(notes)}:{_stable_seed(text) & 0xFFFF:x}",
        "type": "contract",
        "title": "Contract",
        "text": str(text)[:240],
        "priority": priority,
        "source": "contract_desk",
    }
    notes.append(row)
    try:
        popups = getattr(session, "pending_ui_popups", None)
        if not isinstance(popups, list):
            session.pending_ui_popups = []
            popups = session.pending_ui_popups
        popups.append({
            "id": f"popup:{row['id']}",
            "type": "contract",
            "title": "Contract update",
            "text": row["text"],
            "priority": priority,
        })
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


# Snapshot memo for one read-only evaluation (evaluate_team_position_needs asked for
# the identical snapshot three times: directly, via the competitive window, and via the
# extension reserve). Only active inside that call; nothing mutates the team there.
_SNAP_SCOPE: Optional[Dict[Any, Dict[str, Any]]] = None
_SNAP_SCOPE_DEPTH = 0


@contextlib.contextmanager
def cap_snapshot_scope():
    """Share team cap snapshots inside a READ-ONLY block (no signings, trades or releases)."""
    global _SNAP_SCOPE, _SNAP_SCOPE_DEPTH
    _SNAP_SCOPE_DEPTH += 1
    if _SNAP_SCOPE is None:
        _SNAP_SCOPE = {}
    try:
        yield
    finally:
        _SNAP_SCOPE_DEPTH -= 1
        if _SNAP_SCOPE_DEPTH <= 0:
            _SNAP_SCOPE_DEPTH = 0
            _SNAP_SCOPE = None


def get_team_cap_snapshot_full(
    team: Any,
    league: Any = None,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
    calendar_cursor: int = 0,
    regular_season_last_index: int = 192,
    count_expiring: bool = False,
    opening_day: bool = False,
) -> Dict[str, Any]:
    scope = _SNAP_SCOPE
    if scope is None:
        return _get_team_cap_snapshot_full_uncached(
            team, league, sim, season_year=season_year, calendar_cursor=calendar_cursor,
            regular_season_last_index=regular_season_last_index, count_expiring=count_expiring,
            opening_day=opening_day,
        )
    key = (id(team), id(league), id(sim), season_year, calendar_cursor, regular_season_last_index,
           bool(count_expiring), bool(opening_day))
    hit = scope.get(key)
    if hit is None:
        hit = _get_team_cap_snapshot_full_uncached(
            team, league, sim, season_year=season_year, calendar_cursor=calendar_cursor,
            regular_season_last_index=regular_season_last_index, count_expiring=count_expiring,
            opening_day=opening_day,
        )
        scope[key] = hit
    return dict(hit)


def _get_team_cap_snapshot_full_uncached(
    team: Any,
    league: Any = None,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
    calendar_cursor: int = 0,
    regular_season_last_index: int = 192,
    count_expiring: bool = False,
    opening_day: bool = False,
) -> Dict[str, Any]:
    # Offseason: every snapshot is taken on the opening-day books the screens show
    # (next season's cap, deals ending this summer off). CPU clubs were budgeting
    # against the old cap and kept 10M+ of real room unspent, leaving rosters short.
    books = _get(league, "_session_cap_books", None)
    if (
        isinstance(books, dict)
        and books.get("opening_day")
        and not books.get("in_season")
        and not count_expiring
        and not opening_day
    ):
        opening_day = True
        if books.get("season_year"):
            season_year = int(books["season_year"])
    if season_year is None and isinstance(books, dict) and books.get("season_year"):
        # No season given: use the books' season, not league.salary_cap_m (which
        # lags a year until something asks for the new season).
        season_year = int(books["season_year"])

    season_label = None
    if season_year is not None:
        season_label = f"{int(season_year)}-{(int(season_year) + 1) % 100:02d}"

    raw = calculate_team_cap_snapshot(
        team,
        league=league,
        sim=sim,
        season_label=season_label,
        calendar_cursor=calendar_cursor,
        regular_season_last_index=regular_season_last_index,
        include_expiring=bool(count_expiring),
        opening_day=bool(opening_day),
    )
    try:
        from app.sim_engine.economy.cap_engine import (
            team_expiring_active_cap_hit_millions,
            team_following_season_active_cap_hit_millions,
        )

        raw["expiringRosterCapHit"] = round(
            float(team_expiring_active_cap_hit_millions(team, include_expiring=bool(count_expiring))),
            3,
        )
        raw["followingSeasonActiveCapHit"] = round(
            float(team_following_season_active_cap_hit_millions(team, include_expiring=bool(count_expiring))),
            3,
        )
    except Exception:
        raw["expiringRosterCapHit"] = 0.0
        raw["followingSeasonActiveCapHit"] = 0.0

    _all_rostered(team)
    slots_used = _count_team_contract_slots(team)

    # The cap for the season the "following season" numbers describe. It was
    # last season's history row or this cap x 1.03 ($107.1M for 2027-28 against
    # an announced $113.5M), which blocked extensions that fit.
    projected_next = None
    try:
        from app.sim_engine.economy.cap_engine import nhl_upper_limit_millions

        if season_year is not None:
            # Opening-day books already describe next season's roster.
            target = int(season_year) if opening_day else int(season_year) + 1
            projected_next = float(nhl_upper_limit_millions(target, league))
    except Exception:
        projected_next = None
    if not projected_next:
        hist = _get(league, "cap_history", None) or []
        if hist:
            projected_next = float(_get(hist[-1], "upperLimit", 0) or 0)
        elif raw.get("upperLimit"):
            projected_next = round(float(raw["upperLimit"]) * 1.03, 3)

    return {
        "upper_limit_m": float(raw.get("upperLimit") or 0),
        "lower_limit_m": float(raw.get("lowerLimit") or 0),
        "floor_payroll_m": float(raw.get("floorPayroll") or raw.get("totalCapHit") or 0),
        "total_cap_hit_m": float(raw.get("totalCapHit") or 0),
        "active_roster_cap_hit_m": float(raw.get("activeRosterCapHit") or 0),
        "expiring_roster_cap_hit_m": float(raw.get("expiringRosterCapHit") or 0),
        "following_season_active_cap_hit_m": float(raw.get("followingSeasonActiveCapHit") or 0),
        "buried_cap_hit_m": float(raw.get("buriedCapHit") or 0),
        "retained_salary_m": float(raw.get("retainedSalary") or 0),
        "buyout_cap_hit_m": float(raw.get("buyoutCapHit") or 0),
        "bonus_overage_m": float(raw.get("bonusOverage") or 0),
        "bonus_reserve_m": float(raw.get("performanceBonusReserve") or 0),
        "other_dead_cap_m": float(raw.get("otherDeadCap") or 0),
        "sanction_cap_penalty_m": float(raw.get("sanctionCapPenalty") or 0),
        "ltir_pool_m": float(raw.get("ltirPool") or 0),
        "real_cap_space_m": float(raw.get("realCapSpace") or 0),
        "usable_cap_space_m": float(raw.get("usableCapSpace") or raw.get("capSpace") or 0),
        "in_season_cap": bool(count_expiring),
        "offseason_space_m": float(raw.get("realCapSpace") or 0),
        "projected_next_year_upper_limit_m": projected_next,
        "contract_slots_used": int(slots_used),
        "contract_slots_limit": CONTRACT_SLOTS_LIMIT,
        # Alias for UI clarity — same integer as contract_slots_used (API-compatible).
        "nhl_spcs_used": int(slots_used),
        "nhl_spcs_limit": CONTRACT_SLOTS_LIMIT,
        "active_roster_count": int(raw.get("activeRosterCount") or 0),
        "active_roster_max": int(raw.get("activeRosterMax") or 23),
        "warnings": list(raw.get("warnings") or []),
        "_raw": raw,
    }


def sync_team_cap_fields(team: Any, league: Any, sim: Any = None, **kwargs) -> Dict[str, Any]:
    snap = get_team_cap_snapshot_full(team, league, sim, **kwargs)
    try:
        team.salary_cap_m = snap["upper_limit_m"]
        team.salary_cap = snap["upper_limit_m"]
        team.cap_limit = snap["upper_limit_m"]
        team.total_cap_hit = snap["total_cap_hit_m"]
        team.cap_hit = snap["total_cap_hit_m"]
        team.total_salary = snap["total_cap_hit_m"]
        team.cap_space = snap["usable_cap_space_m"]
        team.cap_space_m = snap["usable_cap_space_m"]
        team.cap_snapshot = snap
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return snap


def sync_all_team_cap_fields(league: Any, sim: Any = None, **kwargs) -> int:
    """Refresh usable cap space on every club — required so CPU FA bidding works."""
    # Contract terms are repaired against the season being played, not the cap
    # season the books are showing. In the offseason the books are next season;
    # repairing against it pushed every final-year deal a year forward (a July-1
    # UFA stayed signed, a 2028 expiry became 2029).
    sy = kwargs.pop("contract_season_year", None)
    if sy is None:
        sy = kwargs.get("season_year")
    if sy is not None and league is not None:
        try:
            repair_league_contract_terms(league, int(sy), kwargs.get("contracts_by_team"))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    n = 0
    for team in list(_get(league, "teams", None) or []):
        try:
            sync_team_cap_fields(team, league, sim, **kwargs)
            n += 1
        except Exception:
            continue
    return n


def team_cap_snapshot_legacy_compat(snap: Dict[str, Any]) -> Dict[str, float]:
    """Backward-compatible {salary_cap, cap_hit, cap_space} for old payloads."""
    return {
        "salary_cap": round(snap["upper_limit_m"], 3),
        "cap_hit": round(snap["total_cap_hit_m"], 3),
        "cap_space": round(snap["usable_cap_space_m"], 3),
    }


# ---------------------------------------------------------------------------
# Valuation — team importance, peer gap, fair AAV
# ---------------------------------------------------------------------------

def compute_team_importance_score(player: Any, team: Any) -> float:
    cache = _get(team, "_bootstrap_contract_ovr_cache", None)
    player_key = id(player)
    if isinstance(cache, dict):
        ovr = float((_get(cache, "by_player_id", None) or {}).get(player_key, _player_ovr(player)))
    else:
        ovr = _player_ovr(player)
    pos = _player_pos(player)
    roster = _active_roster(team)
    if not roster:
        return 0.5

    if isinstance(cache, dict):
        ovrs = list(_get(cache, "all_ovrs_desc", None) or [])
    else:
        ovrs = sorted((_player_ovr(p) for p in roster), reverse=True)
    rank = next((i for i, v in enumerate(ovrs) if v <= ovr + 0.01), len(ovrs))
    rank_score = 1.0 - (rank / max(1, len(ovrs)))

    next_best = ovrs[1] if len(ovrs) > 1 and ovrs[0] >= ovr - 0.01 else (ovrs[0] if ovrs else 0)
    if ovrs and ovrs[0] >= ovr - 0.01 and len(ovrs) > 1:
        next_best = ovrs[1]
    elif ovrs:
        next_best = max((v for v in ovrs if v < ovr - 0.01), default=ovrs[-1])
    gap = max(0.0, ovr - next_best)
    gap_score = min(1.0, gap / 12.0)

    if isinstance(cache, dict):
        pos_ovr_map = _get(cache, "pos_ovrs_desc", None) or {}
        pos_ovrs = list(pos_ovr_map.get(pos, []))
    else:
        pos_ovrs = sorted((_player_ovr(p) for p in roster if _player_pos(p) == pos or (pos == "D" and _player_pos(p) == "D")), reverse=True)
    pos_gap = 0.0
    if pos_ovrs:
        pos_next = pos_ovrs[1] if pos_ovrs[0] >= ovr - 0.01 and len(pos_ovrs) > 1 else pos_ovrs[0]
        pos_gap = max(0.0, ovr - pos_next)
    pos_gap_score = min(1.0, pos_gap / 10.0)

    stats = _get(player, "season_stats", None) or {}
    pts = float(stats.get("pts", 0) or 0) if isinstance(stats, dict) else 0.0
    prod_score = min(1.0, pts / 80.0)

    return round(min(1.0, 0.35 * rank_score + 0.30 * gap_score + 0.20 * pos_gap_score + 0.15 * prod_score), 3)


def compute_peer_gap_score(player: Any, team: Any) -> float:
    cache = _get(team, "_bootstrap_contract_ovr_cache", None)
    player_key = id(player)
    if isinstance(cache, dict):
        ovr = float((_get(cache, "by_player_id", None) or {}).get(player_key, _player_ovr(player)))
    else:
        ovr = _player_ovr(player)
    roster = _active_roster(team)
    if len(roster) < 2:
        return 0.0
    if isinstance(cache, dict):
        ovrs = list(_get(cache, "all_ovrs_desc", None) or [])
    else:
        ovrs = sorted((_player_ovr(p) for p in roster), reverse=True)
    if ovrs[0] >= ovr - 0.01:
        second = ovrs[1] if len(ovrs) > 1 else ovrs[0]
    else:
        second = ovrs[0]
    return round(min(15.0, max(0.0, ovr - second)), 2)


def _expected_ppg_for_player(player: Any) -> float:
    """Typical points/game for a skater of this rating (D score ~62% of forwards)."""
    try:
        from app.sim_engine.progression.development import _expected_ppg_for_ovr

        e = float(_expected_ppg_for_ovr(_player_ovr(player)))
    except Exception:
        e = max(0.08, (_player_ovr(player) - 50.0) * 0.02)
    if _player_pos(player) == "D":
        e *= 0.62
    return max(0.08, e)


def _player_production_score(player: Any) -> float:
    """On-ice results vs. what a player of this rating usually produces, in [0,1].

    0.5 = producing exactly to his rating (or no data). Reads, in order: imported
    ``season_stats``, the live franchise ledger line synced onto the player
    (``_live_season_line``), then last season's stamped ``production_score``.
    Small samples shrink toward last season (or toward his rating) so a hot week
    does not reprice a contract, but a hot half-season does.
    """
    stats = _get(player, "season_stats", None) or {}
    if not isinstance(stats, dict):
        stats = {}
    if _player_pos(player) != "G":
        pts = gp = None
        if stats:
            gp = float(stats.get("gp", stats.get("games_played", 0)) or 0)
            pts = float(stats.get("pts", stats.get("points", 0)) or 0)
        if not gp:
            live = _get(player, "_live_season_line", None)
            if isinstance(live, dict) and float(live.get("gp") or 0) > 0:
                gp = float(live.get("gp") or 0)
                pts = float(live.get("pts") or 0)
        exp = _expected_ppg_for_player(player)
        prior_rel, prior_gp = 1.0, 20.0
        stamped = _get(player, "production_score", None)
        try:
            stamped_f = float(stamped) if stamped is not None else None
        except (TypeError, ValueError):
            stamped_f = None
        if stamped_f is not None and 0.0 < stamped_f < 1.0:
            # Stamp scale: 0.32 + PPG*0.55 (franchise_offseason._dev_stamp_season_production).
            last_ppg = max(0.0, (stamped_f - 0.32) / 0.55)
            prior_rel, prior_gp = max(0.3, min(2.2, last_ppg / exp)), 30.0
        if gp and gp > 0:
            rel = (float(pts or 0) + prior_gp * exp * prior_rel) / ((gp + prior_gp) * exp)
        elif stamped_f is not None:
            rel = 1.0 + (prior_rel - 1.0) * 0.75
        else:
            return 0.5
        return max(0.0, min(1.0, 0.5 + (rel - 1.0) * 0.9))
    if not stats:
        return 0.5
    if _player_pos(player) == "G":
        sv = stats.get("save_pct") or stats.get("sv_pct")
        if sv:
            try:
                svf = float(sv)
                if svf > 1.5:
                    svf /= 100.0
                return max(0.0, min(1.0, (svf - 0.880) / (0.930 - 0.880)))
            except (TypeError, ValueError):
                pass
        return 0.5
    pts = float(stats.get("pts", stats.get("points", 0)) or 0)
    gp = float(stats.get("gp", stats.get("games_played", 0)) or 0)
    if gp > 0:
        ppg = pts / gp
        prod = (ppg - 0.20) / (0.90 - 0.20)
    else:
        prod = pts / 80.0
    return max(0.0, min(1.0, prod))


def _player_experience_factor(player: Any) -> float:
    """Professional experience confidence in [0,1] — scales how much of a
    potential premium the market will actually pay (item 16)."""
    stats = _get(player, "season_stats", None) or {}
    seasons = _get(player, "pro_seasons", None) or _get(player, "nhl_seasons", None)
    if seasons:
        try:
            return max(0.0, min(1.0, float(seasons) / 4.0))
        except (TypeError, ValueError):
            pass
    if isinstance(stats, dict):
        gp = float(stats.get("career_gp", stats.get("nhl_gp", 0)) or 0)
        if gp > 0:
            return max(0.0, min(1.0, gp / 200.0))
    age = _player_age(player)
    return max(0.0, min(1.0, (age - 18) / 6.0))


def _player_negotiation_profile(player: Any) -> Dict[str, float]:
    """Deterministic, hidden per-player personality (item 10) plus a small
    fixed interest variance (item 5). Stable across calls for the same id."""
    seed = _stable_seed(("nego", _player_id(player))) & 0xFFFFFFFF
    r = random.Random(seed)
    return {
        "security_pref": round(r.uniform(0.0, 1.0), 3),
        "gamble_pref": round(r.uniform(0.0, 1.0), 3),
        "loyalty": round(r.uniform(0.0, 1.0), 3),
        "competitiveness": round(r.uniform(0.0, 1.0), 3),
        "variance": round(r.uniform(-0.05, 0.05), 4),
    }


_MARKET_VALUE_MEMO: "contextvars.ContextVar[Optional[Dict[int, Tuple[Any, float]]]]" = contextvars.ContextVar(
    "market_value_memo", default=None
)


@contextlib.contextmanager
def market_value_memo():
    """Price each player once inside the block. Only for work that changes no ratings, stats or ages
    (one market day asks for the same few hundred values thousands of times)."""
    token = _MARKET_VALUE_MEMO.set({})
    try:
        yield
    finally:
        _MARKET_VALUE_MEMO.reset(token)


def compute_market_value(player: Any, league: Any = None) -> float:
    memo = _MARKET_VALUE_MEMO.get()
    if memo is None or league is None:
        return _compute_market_value(player, league)
    hit = memo.get(id(player))
    if hit is None or hit[0] is not player:
        hit = memo[id(player)] = (player, _compute_market_value(player, league))
    return hit[1]


def set_market_heat(session: Any) -> float:
    """Once a summer: when clubs have far more cap room than usual, players ask for more.

    Prices followed the cap but old contracts did not, so after two big cap jumps the
    clubs of a generated league paid 69% of the cap and 18 of them sat under the floor.
    A normal league pays 80% or more and is not touched.
    """
    league = getattr(getattr(session, "sim", None), "league", None)
    year = int(getattr(session, "season_calendar_year", 0) or 0)
    if league is None or _get(league, "market_heat_year", None) == year:
        return 1.0
    teams = list(_get(league, "teams", None) or [])
    pay = [sum(player_cap_hit_millions(p) for p in _get(t, "roster", None) or []) for t in teams]
    cap = float(_league_salary_cap_upper_limit(league) or MARKET_VALUE_CAP_ANCHOR_M)
    if not pay or sum(pay) <= 0:
        return 1.0
    heat = max(1.0, min(1.30, 0.80 / (sum(pay) / len(pay) / cap)))
    league.market_heat = round(heat, 3) if heat >= 1.03 else 1.0
    league.market_heat_year = year
    return league.market_heat


def _compute_market_value(player: Any, league: Any = None) -> float:
    """League-wide market value — independent of any negotiating team (item 3).

    Rating-driven baseline, shifted modestly by production (item 15) with a
    potential premium gated by professional experience (item 16). This is the
    'value 1: market value' of the five-value model.
    """
    ovr = _player_ovr(player)
    age = _player_age(player)
    pos = _player_pos(player)
    pot = _player_potential(player)

    def _star_curve(o: float) -> float:
        # Star premium is convex: an 88 is a first-liner (~$8M), 92+ franchise money
        # ($13M+), 95+ near the 20% max. The old linear 0.42 slope priced a 90 at ~$8M.
        return (
            LEAGUE_MINIMUM_AAV_M
            + max(0.0, o - 58.0) * 0.12
            + max(0.0, o - 82.0) * 0.62
            + max(0.0, o - 88.0) * 0.22
        )

    # Depth / replacement players hug the league minimum; mid-tier ramps faster,
    # stars pay the premium. On this rating scale a 4th-liner / 3rd-pair D is ~76-78
    # and a replacement call-up is low 70s: those asked $1.7M-$2.5M (1.15 + 0.18/pt
    # from 70), so the market had almost no league-minimum depth.
    if ovr < 72:
        base = LEAGUE_MINIMUM_AAV_M + max(0.0, ovr - 64.0) * 0.006
    elif ovr < 78:
        base = 0.90 + (ovr - 72.0) * 0.15
    elif ovr < 81:
        # Bridge bottom-six money into the third-line / second-pair curve.
        lo = 0.90 + 6.0 * 0.15
        base = lo + (ovr - 78.0) * (_star_curve(81.0) - lo) / 3.0
    else:
        base = _star_curve(ovr)
    # Production shifts value +/-~18%: a contract year well above his rating raises
    # the ask; a dud season lowers it. Rating still sets the band.
    base *= 0.82 + 0.36 * _player_production_score(player)
    # Only pay a youth-potential premium when there is some pro proof.
    if pot > 80 and age <= 24:
        base *= 1.0 + 0.08 * _player_experience_factor(player)
    if pos == "G" and ovr < 88:
        base *= 0.88
    if age >= 35:
        base *= 0.72
    elif age >= 32:
        base *= 0.84
    elif age <= 22:
        try:
            from app.sim_engine.progression.transcendent_gravity import is_transcendent

            _myth = is_transcendent(player)
        except Exception:
            _myth = False
        if not _myth:
            exp = _player_experience_factor(player)
            youth_ceiling = 3.2 + max(0.0, ovr - 80.0) * 0.55
            base = min(base, youth_ceiling) * (0.80 + 0.20 * exp)
    # True depth / AHL call-ups accept near-min money (CHEAP board, veterans, etc.).
    if ovr < 75:
        base = min(base, LEAGUE_MINIMUM_AAV_M + 0.85 + max(0.0, ovr - 65.0) * 0.10)
    # Salaries move with the cap (50/50 revenue split): the curve above is in 2026-27
    # dollars ($104M cap). Without this, a rising cap made every contract relatively
    # cheaper each season. Never deflates below today's prices.
    cap = _league_salary_cap_upper_limit(league) if league is not None else MARKET_VALUE_CAP_ANCHOR_M
    cap = max(MARKET_VALUE_CAP_ANCHOR_M, float(cap or MARKET_VALUE_CAP_ANCHOR_M))
    # Only money above the minimum rides the cap: the league minimum has its own
    # schedule, and scaling it put replacement players at ~$930K, not the minimum.
    _floor = league_minimum_aav(league)
    base = _floor + max(0.0, base - _floor) * (cap / MARKET_VALUE_CAP_ANCHOR_M) if base > _floor else base
    if ovr >= 78 and base > _floor:
        base = _floor + (base - _floor) * float(_get(league, "market_heat", 1.0) or 1.0)
    ceiling = max_salary_share_of_cap(league) * cap
    try:
        from app.sim_engine.progression.transcendent_gravity import (
            AGENT_INFLATION,
            AGENT_INFLATION_ELITE,
            is_transcendent,
            league_has_transcendent,
        )

        if is_transcendent(player):
            base = ceiling
        elif ovr >= 88 and league_has_transcendent(league):
            # His deal is the comp every agent walks into the room with.
            base *= AGENT_INFLATION_ELITE if ovr >= 92 else AGENT_INFLATION
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if ovr >= 88 and base < ceiling:
        # The biggest real deals land near 16-17% of the cap, not at the 20% maximum.
        # Past 13.5% each extra dollar of value buys 40 cents, so a max bid stays rare.
        knee = 0.135 * cap
        if base > knee:
            base = knee + 0.40 * (base - knee)
    base = min(base, ceiling)  # CBA: max salary = 20% of the upper limit
    return round(max(league_minimum_aav(league), base), 3)


def compute_market_value_from_row(row: Any, league: Any = None) -> float:
    """Analytics-row bridge into the franchise contract market curve."""
    if not isinstance(row, dict):
        return LEAGUE_MINIMUM_AAV_M
    from types import SimpleNamespace

    ovr_raw = float(row.get("overall") or row.get("ovr") or 0)
    ovr_01 = ovr_raw / 99.0 if ovr_raw > 1.5 else ovr_raw
    pot = float(row.get("potential") or row.get("dev_potential") or 0)
    adapter = SimpleNamespace(
        ovr=ovr_01,
        overall=ovr_raw,
        age=int(row.get("age") or 27),
        position=str(row.get("position") or row.get("pos") or "C"),
        potential=pot,
        ratings={"dev_potential": pot} if pot else {},
        season_stats=row.get("season_stats") if isinstance(row.get("season_stats"), dict) else {},
        pro_seasons=row.get("pro_seasons") or row.get("nhl_seasons"),
        nhl_seasons=row.get("nhl_seasons"),
    )
    return compute_market_value(adapter, league)


def locker_room_fa_penalty(player: Any) -> Tuple[float, bool, List[str]]:
    """Interest penalty, CPU hard-block, and risk tags for locker-room problems."""
    cancer = bool(
        getattr(player, "locker_room_cancer", False)
        or getattr(player, "brady_tkachuk_chaos", False)
    )
    disruptor = bool(getattr(player, "locker_room_disruptor", False))
    if cancer:
        return 42.0, True, ["Locker-room cancer"]
    if disruptor:
        return 16.0, False, ["Locker-room disruptor"]
    return 0.0, False, []


def compute_fair_aav(player: Any, team: Optional[Any] = None, league: Any = None) -> float:
    """Fair value is league-wide and independent of the negotiating team
    (items 2 & 3). Team-specific leverage now lives in compute_player_demand and
    is applied exactly once. `team` is accepted for backward compatibility but
    intentionally no longer changes the result."""
    return compute_market_value(player, league)


def compute_bad_contract_score(player: Any, team: Optional[Any] = None) -> float:
    aav = player_cap_hit_millions(player)
    if aav <= 0:
        return 0.0
    fair = compute_fair_aav(player, team)
    yrs = _contract_years_remaining(player)
    age = _player_age(player)
    overpay = aav - fair
    ratio = aav / max(0.75, fair)
    term_risk = 1.0
    if yrs >= 5 and age >= 30:
        term_risk = 1.25
    elif yrs >= 4 and age >= 32:
        term_risk = 1.35
    score = max(0.0, (overpay / max(0.5, fair)) * term_risk * (ratio - 1.0))
    return round(min(2.0, score), 3)


def compute_contract_tags(player: Any, team: Optional[Any] = None) -> List[str]:
    tags: List[str] = []
    c = normalize_contract_dict(_get(player, "contract", None) or {})
    aav = player_cap_hit_millions(player) or c.get("aav_m", 0)  # display / other tags; Bargain uses the charge below
    ovr = _player_ovr(player)
    yrs = _contract_years_remaining(player)
    _player_age(player)
    rights = c.get("rights_status", "UFA")

    if yrs <= 1:
        tags.append("Expiring")
    if c.get("pending_july1_expiry") or getattr(player, "pending_july1_expiry", False):
        tags.append("Extension Window")
    if c.get("type") == "ELC" or c.get("contract_type") == "ELC":
        tags.append("ELC Value")
    if c.get("type") == "RFA_BRIDGE":
        tags.append("Bridge Deal")

    bad_type = c.get("bad_contract_type")
    if bad_type and bad_type in BAD_TAG_MAP:
        tag = BAD_TAG_MAP[bad_type]
        if tag not in tags:
            tags.append(tag)
    elif compute_bad_contract_score(player, team) >= 0.35:
        tags.append("Bad Deal")

    fair = compute_fair_aav(player, team)
    # Bargain uses the cap charge, not the stored AAV. An ELC charges $0, so it
    # is an ELC Value deal and never a Hot-or-Not bargain.
    is_elc = str(c.get("type") or c.get("contract_type") or "").upper() in ("ELC", "ENTRY_LEVEL", "ENTRYLEVEL")
    charged = float(player_cap_hit_millions(player) or 0.0)
    if not is_elc and 0 < charged < fair * 0.82 and ovr >= 74:
        tags.append("Bargain")
    if ovr >= 88 and yrs >= 3:
        tags.append("Core Value")
    if c.get("nmc") or c.get("no_move_clause"):
        tags.append("Clause Locked")
    elif c.get("ntc") or c.get("no_trade_clause"):
        tags.append("Clause Locked")
    if rights == "RFA":
        tags.append("RFA")
    return tags


# ---------------------------------------------------------------------------
# Contract term generation — team-aware, bad contracts at bootstrap
# ---------------------------------------------------------------------------

def generate_contract_terms(
    player: Any,
    team: Optional[Any],
    league: Any,
    rng: random.Random,
    *,
    max_aav_m: Optional[float] = None,
    allow_bad: bool = False,
    context: str = "bootstrap",
) -> Tuple[float, int, Dict[str, Any]]:
    ovr = _player_ovr(player)
    age = _player_age(player)
    pos = _player_pos(player)
    pot = _player_potential(player)
    fair = compute_fair_aav(player, team, league)
    importance = compute_team_importance_score(player, team) if team else 0.5
    gap = compute_peer_gap_score(player, team) if team else 0.0

    # Bootstrap/history contracts reflect what the signing team paid, so team
    # leverage is applied locally here. compute_fair_aav is now league-wide
    # (items 2 & 3); negotiation demand applies its own single leverage.
    if team is not None:
        fair = fair * (1.0 + 0.12 * importance + 0.04 * min(gap, 10.0))

    spread = 0.18 + 0.08 * importance
    aav = fair * rng.uniform(1.0 - spread * 0.5, 1.0 + spread)

    if ovr >= 94:
        aav = max(aav, rng.uniform(11.0, 14.0))
    elif ovr >= 90:
        aav = max(aav, rng.uniform(8.5, 12.0))
    elif ovr >= 86:
        aav = max(aav, rng.uniform(6.0, 9.5))

    if gap >= 8.0 and ovr >= 86:
        aav *= rng.uniform(1.05, 1.18)
    if gap <= 3.0 and ovr >= 90:
        aav *= rng.uniform(0.92, 1.02)

    if pos == "G" and ovr < 90:
        aav *= 0.9
    if age <= 22 and ovr < 86:
        aav = min(aav, rng.uniform(0.85, 3.4))
    if age >= 35:
        aav *= rng.uniform(0.72, 0.95)

    meta: Dict[str, Any] = {}
    bad_type = None
    if allow_bad and context == "bootstrap" and rng.random() < 0.07:
        bad_type = _pick_bad_contract_type(player, team, rng)
        aav = _apply_bad_contract_premium(aav, fair, bad_type, rng)
        meta["bad_contract_type"] = bad_type

    aav = max(LEAGUE_MINIMUM_AAV_M, round(min(aav, _max_contract_m(league)), 3))
    if max_aav_m is not None:
        ceiling = max(0.0, float(max_aav_m))
        if ceiling < LEAGUE_MINIMUM_AAV_M:
            aav = round(max(0.0, ceiling), 3) or LEAGUE_MINIMUM_AAV_M
        else:
            aav = min(aav, ceiling)

    years = _term_for_profile(ovr, age, pot, importance, rng)
    if context != "bootstrap":
        years = min(years, cba_max_term(league, own_team=context not in ("ufa", "free_agent", "fa")))
    meta["team_importance_score"] = importance
    meta["peer_gap_score"] = gap
    meta["fair_aav_m"] = fair
    return aav, years, meta


def _term_for_profile(ovr: float, age: int, pot: float, importance: float, rng: random.Random) -> int:
    if age <= 22:
        return rng.randint(2, 3)
    if age <= 26:
        base = rng.randint(2, 8) if ovr >= 84 else rng.randint(1, 5)
        if importance >= 0.75 and ovr >= 84:
            base = min(8, base + rng.randint(0, 2))
        return base
    if age <= 30:
        return rng.randint(2, 7) if ovr >= 86 else rng.randint(1, 4)
    if age <= 34:
        return rng.randint(1, 3)
    return 1 if rng.random() < 0.75 else 2


def _pick_bad_contract_type(player: Any, team: Optional[Any], rng: random.Random) -> str:
    ovr = _player_ovr(player)
    age = _player_age(player)
    pos = _player_pos(player)
    weights: List[Tuple[str, float]] = []
    if ovr < 78:
        weights.append(("overpaid_depth", 3.0))
        weights.append(("middle_six_top_six_pay", 2.5))
    if age >= 32 and ovr >= 84:
        weights.append(("aging_star_term", 2.5))
    if pos == "G":
        weights.append(("goalie_gamble", 2.0))
    if age >= 30:
        weights.append(("declining_expensive", 2.0))
        weights.append(("clause_veteran", 1.5))
    weights.append(("panic_ufa", 1.0))
    weights.append(("injury_risk", 1.0))
    total = sum(w for _, w in weights)
    roll = rng.random() * total
    for kind, w in weights:
        roll -= w
        if roll <= 0:
            return kind
    return weights[0][0]


def _apply_bad_contract_premium(aav: float, fair: float, bad_type: str, rng: random.Random) -> float:
    mult = {
        "overpaid_depth": rng.uniform(1.35, 1.75),
        "aging_star_term": rng.uniform(1.15, 1.35),
        "goalie_gamble": rng.uniform(1.20, 1.50),
        "panic_ufa": rng.uniform(1.25, 1.55),
        "clause_veteran": rng.uniform(1.10, 1.30),
        "injury_risk": rng.uniform(1.15, 1.40),
        "declining_expensive": rng.uniform(1.20, 1.45),
        "middle_six_top_six_pay": rng.uniform(1.30, 1.65),
    }.get(bad_type, 1.25)
    return max(aav, fair * mult)


def resolved_rights_status(player: Any, contract: Any = None) -> str:
    """RFA vs UFA for desks and expiry.

    The cap sheet stamps every row UFA. A player under 27 is an RFA unless a
    term source (CapWages / Spotrac / a user signing) explicitly said UFA.
    """
    c = contract if isinstance(contract, dict) else (_get(player, "contract", None) or {})
    if not isinstance(c, dict):
        c = {}
    stored = str(
        c.get("rights_status") or c.get("rights") or _get(player, "rights_status", "") or "UFA"
    ).upper()
    if "RFA" in stored:
        # An "RFA" stamp can't outlive the age rule: 27+ is a UFA (CBA 10.1). Before,
        # any deal stamped RFA (a user-sent "rights" key, every arbitration award)
        # kept the player under RFA control at 30+.
        return "RFA" if _player_age(player) < 27 else "UFA"
    source = str(c.get("rights_source") or getattr(player, "rights_source", "") or "").lower()
    if stored == "UFA" and source in ("spotrac", "capwages", "user", "released"):
        return "UFA"
    if _player_age(player) < 27:
        return "RFA"
    return "UFA"


def _elc_years_already_burned(player: Any) -> bool:
    """Three pro seasons means the entry-level deal is done and a bridge is legal."""
    for key in ("pro_seasons", "nhl_seasons", "seasons_pro"):
        raw = _get(player, key, None)
        if raw is None:
            continue
        try:
            if int(raw) >= 3:
                return True
        except (TypeError, ValueError):
            continue
    return False


def _contract_money_m(contract: Any) -> float:
    for key in ("cap_hit_m", "aav_m", "aav", "cap_hit", "salary_m"):
        raw = _get(contract, key, None)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value > 250.0:
            value = value / 1_000_000.0
        if value > 0:
            return value
    return 0.0


def rookie_elc_cap_required(player: Any, contract: Any = None) -> bool:
    """True when this cap hit is an entry-level deal above $999,999."""
    contract = _get(player, "contract", None) if contract is None else contract
    if contract is None:
        return False
    if _contract_money_m(contract) <= ROOKIE_ELC_MAX_AAV_M:
        return False
    source = str(_get(contract, "source", None) or _get(player, "contract_source", "") or "").lower()
    # A Spotrac/CapWages row is the real hit. "bootstrap" on a real player means
    # that row was thrown away and replaced with a market AAV.
    if source.startswith("real_nhl") or "spotrac" in source or "capwages" in source:
        return False
    ctype = str(_get(contract, "contract_type", None) or _get(contract, "type", "") or "").upper()
    if ctype == "ELC" or bool(_get(contract, "is_entry_level", False)):
        return True
    age = _player_age(player)
    if not (0 < age <= 21) or _elc_years_already_burned(player):
        return False
    if bool(_get(contract, "user_signed", False)) or source in ("user", "user_signed"):
        return False
    return True


def enforce_rookie_elc_maximum(player: Any) -> bool:
    """Rewrite a rookie ELC whose cap hit is above $999,999 down to the ELC AAV."""
    contract = _get(player, "contract", None)
    if contract is None or not rookie_elc_cap_required(player, contract):
        return False
    hit = float(ELC_AAV_M)
    money_keys = ("cap_hit_m", "aav_m", "salary_m", "base_salary_m", "aav", "cap_hit", "salary")
    if isinstance(contract, dict):
        for key in money_keys:
            if key in contract:
                contract[key] = hit
        contract["cap_hit_m"] = hit
        contract["aav_m"] = hit
        contract["salary_m"] = hit
        contract["base_salary_m"] = hit
        contract["type"] = "ELC"
        contract["contract_type"] = "ELC"
        contract["is_entry_level"] = True
        contract["rights_status"] = "RFA"
        contract["rights"] = "RFA"
        try:
            years = max(1, min(3, int(contract.get("years_remaining") or contract.get("years") or 3)))
        except (TypeError, ValueError):
            years = 3
        contract["years"] = years
        contract["years_remaining"] = years
        hits = contract.get("season_cap_hits")
        if isinstance(hits, list) and hits:
            contract["season_cap_hits"] = [hit for _ in hits]
    else:
        for key in money_keys:
            try:
                setattr(contract, key, hit)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            contract.contract_type = "ELC"
            years = max(1, min(3, int(getattr(contract, "years_remaining", 3) or 3)))
            contract.years_remaining = years
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        player.cap_hit_m = hit
        player.aav_m = hit
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return True


def contract_type_and_rights(age: int, ovr: float, *, true_elc: bool = False) -> Tuple[str, str]:
    if true_elc:
        return ("ELC", "RFA")
    if age <= 23 and ovr < 82:
        return ("RFA_BRIDGE", "RFA")
    if age < 27:
        return ("STANDARD", "RFA")
    return ("STANDARD", "UFA")


def build_contract_for_player(
    player: Any,
    team: Optional[Any],
    league: Any,
    season_year: int,
    rng: random.Random,
    *,
    max_aav_m: Optional[float] = None,
    allow_bad: bool = False,
    override_aav: Optional[float] = None,
    override_years: Optional[int] = None,
    contract_type: Optional[str] = None,
) -> Dict[str, Any]:
    age = _player_age(player)
    ovr = _player_ovr(player)
    aav, years, meta = generate_contract_terms(
        player, team, league, rng, max_aav_m=max_aav_m, allow_bad=allow_bad,
    )
    if override_aav is not None:
        aav = round(float(override_aav), 3)
    if override_years is not None:
        years = max(1, int(override_years))

    ctype, rights = contract_type_and_rights(age, ovr)
    if contract_type:
        ctype = str(contract_type).upper()
    # First NHL deal at 18–21 is an ELC. Market AAV was writing $3M–$9M cap hits.
    # real_nhl_contract stays set even when this function is inventing the deal.
    if 0 < age <= 21 and not _elc_years_already_burned(player):
        ctype = "ELC"
        aav = ELC_AAV_M
        years = 3
    if ctype == "ELC":
        aav = ELC_AAV_M
        ctype = "ELC"

    ntc = bool(ovr >= 88 and age >= 28 and rng.random() < 0.55)
    nmc = bool(ovr >= 92 and age >= 29 and rng.random() < 0.40)
    if meta.get("bad_contract_type") == "clause_veteran":
        ntc = True if rng.random() < 0.7 else ntc

    two_way = bool(ovr < 72 and age <= 25)
    contract = {
        "type": ctype,
        "contract_type": ctype,
        "years": years,
        "years_remaining": years,
        "aav_m": aav,
        "cap_hit_m": aav,
        "base_salary_m": aav,
        "salary_m": aav,
        "signing_bonus_m": 0.0,
        "performance_bonus_m": 0.0,
        "buyout_penalty_m": 0.0,
        "rights_status": rights,
        "rights": rights,
        "expiry_status": rights,
        "expiry_year": int(season_year) + years,
        "ntc": ntc,
        "nmc": nmc,
        "no_trade_clause": ntc,
        "no_move_clause": nmc,
        "two_way": two_way,
        "source": "bootstrap" if allow_bad else "generated",
        **{k: v for k, v in meta.items() if k not in ("fair_aav_m",)},
    }
    return normalize_contract_dict(contract)


def build_elc_contract(
    season_year: int,
    performance_bonus_m: float = 0.0,
    *,
    offer: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if offer:
        try:
            from services.elc_offer_engine import offer_to_contract_dict

            return normalize_contract_dict(offer_to_contract_dict(offer, season_year))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return normalize_contract_dict({
        "type": "ELC",
        "contract_type": "ELC",
        "years": 3,
        "years_remaining": 3,
        "aav_m": ELC_AAV_M,
        "cap_hit_m": ELC_AAV_M,
        "base_salary_m": ELC_AAV_M,
        "salary_m": ELC_AAV_M,
        "signing_bonus_m": 0.0,
        "performance_bonus_m": performance_bonus_m,
        "schedule_a_bonus_m": 0.0,
        "schedule_b_bonus_m": 0.0,
        "minor_salary_m": 0.085,
        "two_way": True,
        "is_entry_level": True,
        "rights_status": "RFA",
        "rights": "RFA",
        "expiry_status": "RFA",
        "expiry_year": int(season_year) + 3,
        "effective_season": int(season_year),
        "source": "elc",
        "schema_version": CONTRACT_SCHEMA_VERSION,
    })


# ---------------------------------------------------------------------------
# Prospect / ELC pipeline
# ---------------------------------------------------------------------------

def _ensure_reserve_list(team: Any) -> List[Dict[str, Any]]:
    reserve = _get(team, "reserve_list", None)
    if not isinstance(reserve, list):
        try:
            team.reserve_list = []
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return getattr(team, "reserve_list", [])
    return reserve


def _contract_type(player: Any) -> str:
    c = normalize_contract_payload(player)
    return str(c.get("contract_type") or c.get("type") or "")


def is_elc_eligible(player: Any) -> bool:
    """NHL rule: a player who has never signed an NHL SPC and is 24 or younger signs an ELC.

    Rights-held prospects (draft picks in junior / college / Europe) were created without
    the ``entry_level_contract_eligible`` flag, so every one of them failed this check and
    no prospect could be signed ("Player is not ELC eligible"). A missing flag is now
    derived from the rule instead of read as False.
    """
    if str(_get(player, "signed_status", "") or "").lower() == "signed":
        return False
    if has_true_elc_contract(player):
        return False
    if has_active_contract(player):
        return False
    flag = _get(player, "entry_level_contract_eligible", None)
    if flag is True:
        return True
    try:
        age = int(_player_age(player))
    except Exception:
        age = 0
    if flag is None:
        return 0 < age <= 24
    # Explicit False: honour it unless the player plainly never held an NHL deal.
    never_signed = not _get(player, "contract", None) and not _get(player, "had_nhl_spc", False)
    status = str(_get(player, "signed_status", "") or "").lower()
    return bool(never_signed and status in ("", "unsigned", "rights", "rights_only", "draft_rights") and 0 < age <= 24)


def junior_exempt_from_contract_limit(player: Any) -> bool:
    """CBA junior exemption: an 18- or 19-year-old on an entry-level deal who is
    still playing junior (prospect pool, not on the NHL/AHL/ECHL lists) does not
    count toward the 50-contract limit. Without it, signed draft-age prospects
    (~7 per club by year 3) filled the list and CPU clubs could not re-sign anyone."""
    try:
        if _player_age(player) > 19:
            return False
    except Exception:
        return False
    c = _get(player, "contract", None)
    raw = _get(c, "contract_type", None) or _get(c, "type", None) or _get(player, "contract_type", None) or ""
    tok = _normalize_contract_type_token(raw)
    return tok in ("ELC", "ENTRY_LEVEL", "ENTRY") or bool(_get(c, "is_entry_level", False))


def _count_team_contract_slots(team: Any) -> int:
    """Count distinct NHL SPCs across the organization (assignment-agnostic).

    Junior-age ELC prospects still in the prospect pool are exempt (CBA)."""
    pool = list(_get(team, "prospect_pool", None) or [])
    pool_only: set = set()
    if pool:
        pro_ids = {
            id(p) for attr in ("roster", "ahl_roster", "echl_roster")
            for p in (_get(team, attr, None) or [])
        }
        pool_only = {id(p) for p in pool if id(p) not in pro_ids}
    n = 0
    for p in iter_org_contract_players(team):
        if not uses_nhl_contract_slot(p):
            continue
        if pool_only and id(p) in pool_only and junior_exempt_from_contract_limit(p):
            continue
        n += 1
    return n


def validate_contract_slots(team: Any, league: Any, *, additional: int = 1) -> Dict[str, Any]:
    used = _count_team_contract_slots(team)
    limit = CONTRACT_SLOTS_LIMIT
    if used + max(0, int(additional)) > limit:
        return {
            "ok": False,
            "reason": f"Contract slot limit reached ({used}/{limit})",
            "contract_slots_used": used,
            "contract_slots_limit": limit,
        }
    return {"ok": True, "contract_slots_used": used, "contract_slots_limit": limit}


def add_to_reserve_list(
    team: Any,
    player: Any,
    *,
    draft_year: Optional[int] = None,
    draft_overall: Optional[int] = None,
    added_season: Optional[int] = None,
) -> Dict[str, Any]:
    """Store stable identifiers only — never live player_ref objects."""
    reserve = _ensure_reserve_list(team)
    pid = _player_id(player)
    tid = str(_get(team, "team_id", None) or _get(team, "id", "") or "")
    rights_fields = {
        "rights_team_id": str(_get(player, "nhl_rights_team_id", None) or _get(player, "rights_team_id", None) or tid),
        "signed_status": str(_get(player, "signed_status", "unsigned") or "unsigned"),
        "rights_status": _get(player, "rights_status", None),
        "rights_type": _get(player, "rights_type", None),
        "rights_expiry_year": _get(player, "rights_expiry_year", None),
        "rights_signing_deadline": _get(player, "rights_signing_deadline", None),
        "current_team_id": _get(player, "current_team_id", None),
        "current_league_id": _get(player, "current_league_id", None),
        "organizational_status": _get(player, "organizational_status", None),
    }
    for entry in reserve:
        if str(entry.get("player_id", "")) == pid:
            entry.update({
                "name": _player_name(player),
                "position": _player_pos(player),
                "draft_year": draft_year or entry.get("draft_year"),
                "draft_overall_pick": draft_overall or entry.get("draft_overall_pick"),
                "entry_level_contract_eligible": True,
                **rights_fields,
            })
            entry.pop("player_ref", None)
            return entry
    entry = {
        "player_id": pid,
        "name": _player_name(player),
        "position": _player_pos(player),
        "draft_year": draft_year,
        "draft_overall_pick": draft_overall,
        "added_season": added_season,
        "entry_level_contract_eligible": True,
        **rights_fields,
    }
    reserve.append(entry)
    return entry


def remove_from_reserve_list(team: Any, player_id: str) -> Optional[Dict[str, Any]]:
    reserve = _ensure_reserve_list(team)
    pid = str(player_id)
    for idx, entry in enumerate(reserve):
        if str(entry.get("player_id", "")) == pid:
            return reserve.pop(idx)
    return None


def find_prospect_on_team(team: Any, player_id: str) -> Optional[Any]:
    pid = str(player_id)
    for entry in _ensure_reserve_list(team):
        if str(entry.get("player_id", "")) == pid:
            ref = entry.get("player_ref")
            if ref is not None:
                return ref
    for p in _get(team, "prospect_pool", None) or []:
        if _player_id(p) == pid:
            return p
    for p in _all_rostered(team):
        if _player_id(p) == pid:
            return p
    return None


def _elc_offer_from_body(player: Any, body: Dict[str, Any], season_year: int) -> Optional[Dict[str, Any]]:
    """A full offer dict, or a template with the GM's negotiated bonus amounts."""
    if isinstance(body.get("offer"), dict):
        return body.get("offer")
    keys = ("signing_bonus_total_m", "schedule_a_bonus_m", "schedule_b_bonus_m")
    if not any(body.get(k) is not None for k in keys):
        return None
    from services.elc_offer_engine import build_offer_from_template

    return build_offer_from_template(
        player,
        season_year=season_year,
        template_id=str(body.get("template_id") or "standard_elc"),
        assignment_plan=body.get("assignment_plan"),
        development_promise=body.get("development_promise"),
        term_years=body.get("term_years"),
        signing_bonus_total_m=body.get("signing_bonus_total_m"),
        schedule_a_bonus_m=body.get("schedule_a_bonus_m"),
        schedule_b_bonus_m=body.get("schedule_b_bonus_m"),
    )


def assign_elc_contract(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
    *,
    offer: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not is_elc_eligible(player) and not has_true_elc_contract(player):
        return contract_validation_result(
            allowed=False,
            error_code="not_elc_eligible",
            title="Not ELC eligible",
            user_message="Player is not ELC eligible",
            blocking_reasons=["Player is not ELC eligible"],
        )
    if has_true_elc_contract(player):
        return {
            "ok": True,
            "allowed": True,
            "contract": normalize_contract_dict(_get(player, "contract", None) or {}),
            "already_signed": True,
        }

    slot_check = validate_contract_slots(team, league, additional=1)
    if not slot_check.get("ok"):
        return contract_validation_result(
            allowed=False,
            error_code="contract_slots_full",
            title="Contract slots full",
            user_message=slot_check.get("reason") or "No contract slots available",
            blocking_reasons=[slot_check.get("reason") or "No contract slots available"],
            projected_contract_slots=slot_check,
        )

    contract = build_elc_contract(season_year, offer=offer)
    on_roster = player in _all_rostered(team)
    if on_roster:
        check = _validate_sign_cap(team, contract["aav_m"], league)
        if not check.get("ok"):
            return contract_validation_result(
                allowed=False,
                error_code="cap_exceeded",
                title="Cap exceeded",
                user_message=check.get("reason") or "Signing exceeds cap",
                blocking_reasons=[check.get("reason") or "Signing exceeds cap"],
                projected_cap_hit=contract["aav_m"],
                snapshot=check.get("snapshot"),
            )

    apply_contract_to_player(player, contract, season_year)
    try:
        player.signed_status = "signed"
        player.entry_level_contract_eligible = False
        player.rights_status = "RFA"
        player.prospect_status = "signed_prospect"
        player.organizational_status = "signed_unassigned"
        if contract.get("development_promise"):
            player.development_promise = contract.get("development_promise")
        if contract.get("slide_eligible") or contract.get("can_slide"):
            player.elc_slide_eligible = True
            player.elc_slide_years_remaining = max(
                1, int(getattr(player, "elc_slide_years_remaining", 1) or 1)
            )
            player.contract_burned = False
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    reserve = _ensure_reserve_list(team)
    for entry in reserve:
        if str(entry.get("player_id", "")) == _player_id(player):
            entry["signed_status"] = "signed"
            entry["entry_level_contract_eligible"] = False
            entry["organizational_status"] = "signed_unassigned"
            break

    # NHL CBA: signing a bonus-eligible ELC reserves the maximum potential
    # Schedule A/B bonus against THIS season's cap immediately (it's not free
    # cap space just because the bonus hasn't been earned yet). Fund the club's
    # bonus reserve here so usable_cap_space_m reflects that exposure now,
    # instead of the whole bonus silently becoming "overage" against next
    # season's cap once it's actually earned (see apply_earned_bonuses_to_team_cap).
    bonus_exposure_m = float(
        contract.get("maximum_performance_bonus_m")
        or contract.get("performance_bonus_m")
        or 0
    )
    # The ELC cap hit is pinned at ELC_AAV_M (that is how a true ELC is
    # recognised), so this year's slice of the signing bonus rides the same hold.
    try:
        _sb_years = list(contract.get("signing_bonus_by_year_m") or [])
        bonus_exposure_m += float(_sb_years[0]) if _sb_years else 0.0
    except (TypeError, ValueError, IndexError):
        pass
    # Stamp the hold with the cap season the books are on. Summer signings were
    # stamped with the season just played, and opening-day books drop any
    # reserve not stamped for next season, so the bonus never hit the cap.
    reserve_season = int(season_year)
    _books = getattr(league, "_session_cap_books", None)
    if isinstance(_books, dict) and _books.get("opening_day") and _books.get("season_year"):
        try:
            reserve_season = max(reserve_season, int(_books["season_year"]))
        except (TypeError, ValueError):
            pass
    if bonus_exposure_m > 0:
        try:
            current_reserve = float(getattr(team, "performance_bonus_reserve_m", 0) or 0)
            try:
                if int(getattr(team, "performance_bonus_reserve_season", 0) or 0) != reserve_season:
                    current_reserve = 0.0  # last season's hold was already released
            except (TypeError, ValueError):
                pass
            new_reserve = round(current_reserve + bonus_exposure_m, 4)
            team.performance_bonus_reserve_m = new_reserve
            team.performance_bonus_reserve = new_reserve
            team.bonus_reserve_m = new_reserve
            team.performance_bonus_reserve_season = reserve_season
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    sync_team_cap_fields(team, league)
    return {
        "ok": True,
        "allowed": True,
        "contract": contract,
        "projected_contract_slots": {
            "used": int(slot_check.get("contract_slots_used") or 0) + 1,
            "limit": slot_check.get("contract_slots_limit"),
        },
    }


def _free_affiliate_minimum_slot(team: Any) -> bool:
    """Drop one buried league-minimum two-way so a real prospect ELC can use the slot."""
    candidates = []
    for attr in ("ahl_roster", "echl_roster", "roster"):
        for p in list(_get(team, attr, None) or []):
            c = _get(p, "contract", None)
            if not isinstance(c, dict):
                continue
            source = str(c.get("source") or "")
            if source not in ("affiliate_nhl_spc", "ahl_spc", "echl_spc", "ahl_echl_two_way"):
                continue
            if attr == "roster" and not (
                _get(p, "in_minors", False) or _get(p, "is_buried", False) or _get(p, "buried", False)
            ):
                continue
            if not uses_nhl_contract_slot(p):
                continue
            try:
                ovr = float(_player_ovr(p))
            except Exception:
                ovr = 50.0
            candidates.append((ovr, p, c))
    if not candidates:
        return False
    candidates.sort(key=lambda row: row[0])
    player, c = candidates[0][1], candidates[0][2]
    _make_ahl_only(player, c)
    return True


def _make_ahl_only(player: Any, c: Any) -> None:
    """Contracts live as dicts and as small objects (generated players); both have to change."""
    for key, value in (("type", "AHL"), ("contract_type", "AHL"), ("is_nhl_spc", False), ("nhl_spc", False),
                       ("standard_player_contract", False), ("cap_hit_m", 0.0), ("two_way", False)):
        try:
            if isinstance(c, dict):
                c[key] = value
            else:
                setattr(c, key, value)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        player.cap_hit_m = 0.0
        player.is_nhl_spc = False
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _is_user_club(team: Any) -> bool:
    ident = getattr(team, "team_identity", None)
    return bool(isinstance(ident, dict) and ident.get("is_user"))


def _reclaimable_contract_slots(team: Any, most: int = 8) -> int:
    """NHL contracts a CPU club can turn into AHL deals to sign a real player.

    Clubs carried 50-60 overall farmhands on NHL contracts, hit the 50-contract limit and
    then sat out July: free agents asking fair money had nobody able to sign them."""
    if _is_user_club(team):
        return 0
    n = 0
    for attr in ("ahl_roster", "echl_roster"):
        for p in list(_get(team, attr, None) or []):
            c = _get(p, "contract", None)
            if c is None or not uses_nhl_contract_slot(p):
                continue
            tok = _normalize_contract_type_token(_get(c, "contract_type", "") or _get(c, "type", "") or "")
            if tok == "ELC" or _player_age(p) < 23 or _player_ovr(p) > 69:
                continue
            if float(_contract_cap_hit_m(p) or 0.0) > 1.25:
                continue
            n += 1
            if n >= most:
                return n
    return n


def _cpu_free_contract_slot(team: Any, keep_ovr: float) -> bool:
    """CPU club at 50 contracts making room to keep a real player.

    First the buried league-minimum two-way (same as the ELC path); failing that,
    the weakest minors veteran (23+, cheap NHL deal, well below the player being
    kept) is moved to an AHL-only deal. Clubs at the limit were letting 80+ UFAs and
    RFAs walk while carrying 70-overall AHL depth on NHL contracts."""
    if _free_affiliate_minimum_slot(team):
        return True
    # Over the limit already (keep_ovr 99): somebody has to go. Salaries grow with the cap, so $1.25M found nobody in year five.
    forced = float(keep_ovr) >= 99.0
    top_hit, top_ovr, top_pot = (2.25, 77.0, 86.0) if forced else (1.25, 99.0, 82.0)
    candidates = []
    for attr in ("ahl_roster", "echl_roster"):
        for p in list(_get(team, attr, None) or []):
            c = _get(p, "contract", None)
            if c is None or not uses_nhl_contract_slot(p):
                continue
            try:
                ovr = float(_player_ovr(p))
                age = _player_age(p)
                hit = float(_contract_cap_hit_m(p) or 0.0)
            except Exception:
                continue
            if age < 23 or hit > top_hit or ovr > min(top_ovr, float(keep_ovr) - 5.0):
                continue
            if age <= 24 and _player_potential99(p) > 86.0:
                continue                                  # still a real prospect
            tok = _normalize_contract_type_token(_get(c, "contract_type", "") or _get(c, "type", "") or "")
            if tok == "ELC":
                continue
            candidates.append((ovr, -age, p, c))
    if not candidates:
        # Only kids left to cut: the one with the lowest ceiling who will not make it. A club with ten 65-overall
        # entry-level deals let its own 82-overall restricted free agent walk for "no room".
        for attr in ("ahl_roster", "echl_roster", "prospect_pool"):
            for p in list(_get(team, attr, None) or []):
                c = _get(p, "contract", None)
                if c is None or not uses_nhl_contract_slot(p) or (attr == "prospect_pool" and junior_exempt_from_contract_limit(p)):
                    continue
                ovr, pot = float(_player_ovr(p)), _player_potential99(p)
                if _player_age(p) >= 20 and ovr <= min(72.0, float(keep_ovr) - 5.0) and 0.0 < pot <= top_pot:
                    candidates.append((ovr + pot, 0, p, c))
    if not candidates:
        return False
    candidates.sort(key=lambda row: (row[0], row[1]))
    player, c = candidates[0][2], candidates[0][3]
    _make_ahl_only(player, c)
    return True


def _cpu_elc_targets(team: Any, league: Any) -> list:
    tid = str(_get(team, "team_id", None) or _get(team, "id", "") or "")
    targets = list(_get(team, "prospect_pool", None) or []) + list(_all_rostered(team))
    if not tid:
        return targets
    for block in _get(league, "development_leagues", None) or []:
        teams = block.get("teams") if isinstance(block, dict) else None
        for tm in teams or []:
            players = tm.get("players") if isinstance(tm, dict) else None
            for p in players or []:
                rights = str(
                    _get(p, "nhl_rights_team_id", "") or _get(p, "rights_team_id", "") or ""
                )
                if rights == tid:
                    targets.append(p)
    return targets


def run_cpu_prospect_elc_pass(session: Any) -> Dict[str, Any]:
    """Sign CPU prospects who are ready or about to lose their rights. Never the user's."""
    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None) if sim else None
    if sim is None or league is None:
        return {"elc_signed": 0, "elc_skipped": 0}
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    try:
        from services.draft_rights_engine import should_cpu_auto_sign_elc
    except Exception:
        return {"elc_signed": 0, "elc_skipped": 0}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    elc_signed = 0
    elc_skipped = 0
    for team in _get(league, "teams", None) or []:
        tid = str(_get(team, "team_id", None) or _get(team, "id", "") or "")
        if tid and tid == user_tid:
            continue
        seen: set = set()
        for p in _cpu_elc_targets(team, league):
            pid = _player_id(p)
            if not pid or pid in seen:
                continue
            seen.add(pid)
            if not is_elc_eligible(p):
                continue
            ok, reason = should_cpu_auto_sign_elc(p, team, season_year=season_year, league=league)
            if not ok:
                elc_skipped += 1
                continue
            res = assign_elc_contract(p, team, league, season_year)
            if not res.get("ok") and str(res.get("error_code") or "") == "contract_slots_full":
                if _free_affiliate_minimum_slot(team):
                    res = assign_elc_contract(p, team, league, season_year)
            if res.get("ok") and not res.get("already_signed"):
                elc_signed += 1
                try:
                    setattr(p, "rights_status", "signed")
                    setattr(p, "organizational_status", "signed")
                    setattr(p, "signed_status", "signed")
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                _ = reason
            else:
                elc_skipped += 1
    return {"elc_signed": elc_signed, "elc_skipped": elc_skipped}


def assign_elc_from_offer(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
    offer: Dict[str, Any],
) -> Dict[str, Any]:
    return assign_elc_contract(player, team, league, season_year, offer=offer)


def apply_post_elc_assignment(
    session: Any,
    player: Any,
    team: Any,
    assignment_plan: Optional[str],
    *,
    season_year: int,
) -> Dict[str, Any]:
    """Apply developmental assignment after ELC sign — validates eligibility.

    This is the ONLY place a freshly-signed ELC player should land on the AHL roster.
    Every branch other than "assign_ahl" defensively clears any prior AHL placement so
    an assignment change (or a later NHL promotion) can never leave a player on both
    the AHL roster (in_minors=True) and an NHL-facing status at the same time.
    """
    plan = str(assignment_plan or "invite_camp").strip()
    age = _player_age(player)
    path = str(
        getattr(player, "development_path", None)
        or getattr(player, "post_draft_league", None)
        or ""
    ).upper()
    result: Dict[str, Any] = {"assignment": plan, "ok": True}

    from services.draft_rights_engine import move_prospect_to_ahl, remove_prospect_from_ahl

    if plan == "assign_ahl":
        if age < 20 and "EUROPE" not in path:
            return {
                "ok": False,
                "assignment": plan,
                "reason": "Not AHL-eligible under junior return rules",
                "organizational_status": getattr(player, "organizational_status", None),
            }
        try:
            setattr(player, "development_path", "AHL")
            setattr(player, "organizational_status", "signed_ahl")
            setattr(player, "current_league_id", getattr(player, "ahl_league_id", None) or "AHL")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        moved = False
        try:
            moved = bool(
                move_prospect_to_ahl(getattr(getattr(session, "sim", None), "league", None), player, team)
            )
        except Exception:
            moved = False
        result["organizational_status"] = "signed_ahl"
        result["in_minors"] = bool(getattr(player, "in_minors", False))
        if not moved:
            result["ok"] = False
            result["reason"] = "Failed to place player on the AHL roster"
        return _mirror_post_elc_assignment_to_reserve(team, player, result)

    if plan == "return_junior":
        ident = _get(player, "identity", None)
        junior_ages = []
        for raw in (
            _get(ident, "age", None) if ident is not None else None,
            _get(player, "age", None),
            age,
        ):
            try:
                if raw is not None:
                    junior_ages.append(int(raw))
            except (TypeError, ValueError):
                continue
        if max(junior_ages or [age]) >= 21:
            return {
                "ok": False,
                "assignment": plan,
                "reason": "A player 21 or older cannot be returned to junior",
            }
        try:
            setattr(player, "organizational_status", "signed_junior")
            if "JUNIOR" not in path and "CHL" not in path and "OHL" not in path:
                setattr(player, "development_path", path or "JUNIOR")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        result["organizational_status"] = "signed_junior"
    elif plan == "keep_college":
        try:
            setattr(player, "organizational_status", "signed_ncaa")
            setattr(player, "development_path", "NCAA")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        result["organizational_status"] = "signed_ncaa"
    elif plan == "keep_europe":
        try:
            setattr(player, "organizational_status", "overseas_loan")
            setattr(player, "development_path", "EUROPE")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        result["organizational_status"] = "overseas_loan"
    elif plan == "invite_camp":
        try:
            setattr(player, "camp_invite", True)
            setattr(player, "camp_invite_season", int(season_year))
            setattr(player, "organizational_status", "signed_unassigned")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        result["organizational_status"] = "signed_unassigned"
        result["camp_invite"] = True
    else:
        try:
            setattr(player, "organizational_status", "signed_unassigned")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        result["organizational_status"] = "signed_unassigned"

    try:
        remove_prospect_from_ahl(team, player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    result["in_minors"] = bool(getattr(player, "in_minors", False))
    return _mirror_post_elc_assignment_to_reserve(team, player, result)


def _mirror_post_elc_assignment_to_reserve(team: Any, player: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    for entry in _ensure_reserve_list(team):
        if str(entry.get("player_id", "")) == _player_id(player):
            entry["organizational_status"] = result.get("organizational_status")
            entry["signed_status"] = "signed"
            break
    return result


def _sign_minimum_nhl_deal(player: Any, year: int) -> Dict[str, Any]:
    minimum = {
        "type": "STANDARD",
        "contract_type": "STANDARD",
        "years": 1,
        "years_remaining": 1,
        "aav_m": float(LEAGUE_MINIMUM_AAV_M),
        "cap_hit_m": float(LEAGUE_MINIMUM_AAV_M),
        "base_salary_m": float(LEAGUE_MINIMUM_AAV_M),
        "salary_m": float(LEAGUE_MINIMUM_AAV_M),
        "start_year": year,
        "expiry_year": year + 1,
        "rights_status": "UFA",
        "rights": "UFA",
    }
    apply_contract_to_player(player, minimum, year)
    try:
        player.signed_status = "signed"
        player.entry_level_contract_eligible = False
        player.rights_status = "UFA"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return minimum


def upgrade_minor_league_deal(player: Any) -> bool:
    """An AHL/ECHL-only deal can't be played in the NHL: joining the club means signing a minimum NHL deal."""
    c = _get(player, "contract", None)
    if not isinstance(c, dict) or str(c.get("type") or "").upper() not in ("AHL", "ECHL"):
        return False
    try:
        year = int(c.get("expiry_year") or 0) - int(c.get("years_remaining") or 0)
    except (TypeError, ValueError):
        year = 0
    if year < 1900:
        return False
    _sign_minimum_nhl_deal(player, year)
    return True


def auto_sign_elc_on_promotion(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
) -> Dict[str, Any]:
    if has_true_elc_contract(player):
        return {"ok": True, "skipped": True, "reason": "already_true_elc"}
    if upgrade_minor_league_deal(player):
        sync_team_cap_fields(team, league)
        return {"ok": True, "contract": player.contract, "reason": "minor_league_deal_upgraded"}
    if has_active_contract(player):
        return {"ok": True, "skipped": True, "reason": "already_signed"}

    _strip_malformed_contract(player)

    age = _player_age(player)
    if age > 26:
        # Too old for an entry-level deal, but nobody plays for free: a one-year minimum contract.
        minimum = _sign_minimum_nhl_deal(player, int(season_year))
        sync_team_cap_fields(team, league)
        return {"ok": True, "contract": minimum, "reason": "too_old_for_elc"}

    try:
        player.entry_level_contract_eligible = True
        player.signed_status = "unsigned"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    result = assign_elc_contract(player, team, league, season_year)
    if result.get("ok"):
        return result

    fallback = build_elc_contract(season_year)
    apply_contract_to_player(player, fallback, season_year)
    try:
        player.signed_status = "signed"
        player.entry_level_contract_eligible = False
        player.rights_status = "RFA"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    sync_team_cap_fields(team, league)
    return {"ok": True, "contract": fallback, "fallback": True, "reason": result.get("reason")}


def install_prospect_contract_hooks(league: Any) -> None:
    try:
        league._on_nhl_roster_promotion = auto_sign_elc_on_promotion
        league._on_roster_make_room = make_roster_room_for_promotion
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def promote_prospect_to_nhl(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
    *,
    auto_elc: bool = True,
) -> Dict[str, Any]:
    roster = list(_get(team, "roster", None) or [])
    if player in roster:
        if auto_elc and is_elc_eligible(player):
            return assign_elc_contract(player, team, league, season_year)
        return {"ok": True, "already_on_roster": True}

    snap = get_team_cap_snapshot_full(team, league, season_year=season_year)
    if int(snap.get("active_roster_count", 0)) >= int(snap.get("active_roster_max", 23)):
        return {"ok": False, "reason": "Active roster is full"}

    pool = list(_get(team, "prospect_pool", None) or [])
    if player in pool:
        pool.remove(player)
        team.prospect_pool = pool

    roster.append(player)
    team.roster = roster
    try:
        player.status = "nhl"
        player.prospect_status = "nhl"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # A player moving onto the active NHL roster can never simultaneously be an AHL
    # assignment — clear any stale minors placement so the two systems can't conflict
    # (e.g. a signing flow that set assignment_plan=assign_ahl before also promoting).
    try:
        from services.draft_rights_engine import remove_prospect_from_ahl

        remove_prospect_from_ahl(team, player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    if auto_elc:
        elc = auto_sign_elc_on_promotion(player, team, league, season_year)
        if not elc.get("ok"):
            return elc

    sync_team_cap_fields(team, league)
    return {"ok": True, "player_id": _player_id(player), "promoted": True}


def run_prospect_promotion_pass(session: Any) -> Dict[str, Any]:
    """
    Promote ready org prospects. Auto-ELC only when there is a clear organizational reason
    (rights risk, readiness, age) — never blanket-sign every eligible prospect.
    """
    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None) if sim else None
    if sim is None or league is None:
        return {"promoted": 0, "elc_signed": 0, "elc_skipped": 0}

    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    rng = getattr(sim, "rng", None) or random.Random(season_year)

    try:
        from services.draft_rights_engine import process_draft_rights_deadlines

        process_draft_rights_deadlines(session, league, season_year)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # A man whose deal ran out is on the open market: his old club can't still promote him.
    market = {_player_id(p) for p in list(_get(league, "free_agents", None) or [])} - {""}
    if market:
        for team in _get(league, "teams", None) or []:
            pool = list(_get(team, "prospect_pool", None) or [])
            kept = [p for p in pool if _player_id(p) not in market]
            if len(kept) != len(pool):
                team.prospect_pool = kept

    for team in _get(league, "teams", None) or []:
        for p in list(_get(team, "prospect_pool", None) or []):
            if bool(_get(p, "entry_level_contract_eligible", False)):
                add_to_reserve_list(team, p, added_season=season_year)

    promoted = 0
    elc_signed = 0
    elc_skipped = 0
    try:
        _, ages, _ = sim._run_prospect_promotion(rng, season_year)
        promoted = len(ages or [])
    except Exception:
        for team in _get(league, "teams", None) or []:
            for p in list(_get(team, "prospect_pool", None) or []):
                age = _player_age(p)
                yrs = int(_get(p, "development_years_remaining", 2) or 0)
                if yrs > 0 and age < 22:
                    continue
                # Promote without forcing ELC; signing evaluated separately.
                result = promote_prospect_to_nhl(p, team, league, season_year, auto_elc=False)
                if result.get("promoted"):
                    promoted += 1

    user_tid = str(getattr(session, "user_team_id", "") or "")
    elc = run_cpu_prospect_elc_pass(session)
    elc_signed = int(elc.get("elc_signed") or 0)
    elc_skipped = int(elc.get("elc_skipped") or 0)

    wire = _ensure_waiver_wire(league)
    if any(not e.get("cleared") and not e.get("claimed_by") for e in wire):
        run_waiver_claim_pass(league, sim, season_year=season_year, user_team_id=user_tid)
        resolve_cleared_waivers(league, sim, season_year=season_year)

    return {"promoted": promoted, "elc_signed": elc_signed, "elc_skipped": elc_skipped}


# ---------------------------------------------------------------------------
# RFA rights
# ---------------------------------------------------------------------------

def _ensure_rfa_rights_list(team: Any) -> List[Dict[str, Any]]:
    rights = _get(team, "rfa_rights", None)
    if not isinstance(rights, list):
        try:
            team.rfa_rights = []
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return getattr(team, "rfa_rights", [])
    return rights


def qualifying_offer_aav(previous_aav_m: float) -> float:
    """
    NHL CBA qualifying-offer salary brackets (millions of previous NHL salary).
    Article 10 schedule (modern CBA):
    - Under $1.000M: 110%
    - $1.000M–$1.499M: 105%
    - $1.500M and above: 100%
    Always floored at LEAGUE_MINIMUM_AAV_M.
    """
    prev = max(0.0, float(previous_aav_m or 0.0))
    if prev < 1.0:
        qo = prev * 1.10
    elif prev < 1.5:
        qo = prev * 1.05
    else:
        qo = prev * 1.00
    return round(max(LEAGUE_MINIMUM_AAV_M, qo), 3)


# NHL offer-sheet compensation tiers as % of upper limit (single source of truth).
OFFER_SHEET_TIERS_PCT_OF_CAP: List[Tuple[float, float, str]] = [
    (0.0000, 0.01515, "none"),
    (0.01515, 0.02296, "3rd"),
    (0.02296, 0.04592, "2nd"),
    (0.04592, 0.06888, "1st+3rd"),
    (0.06888, 0.09184, "1st+2nd+3rd"),
    (0.09184, 0.11480, "2x1st(next3drafts)+2nd+3rd"),
    (0.11480, float("inf"), "4x1st(next5drafts)"),
]

_OFFER_SHEET_COMP_DEFS: Dict[str, Dict[str, Any]] = {
    "none": {"tier": "none", "rounds": [], "label": "No compensation"},
    "3rd": {"tier": "3rd", "rounds": [3], "label": "3rd-round pick"},
    "2nd": {"tier": "2nd", "rounds": [2], "label": "2nd-round pick"},
    "1st+3rd": {"tier": "1st_3rd", "rounds": [1, 3], "label": "1st + 3rd"},
    "1st+2nd+3rd": {"tier": "1st_2nd_3rd", "rounds": [1, 2, 3], "label": "1st + 2nd + 3rd"},
    "2x1st(next3drafts)+2nd+3rd": {
        "tier": "1st_1st_2nd_3rd",
        "rounds": [1, 1, 2, 3],
        "label": "Two 1sts + 2nd + 3rd",
    },
    "4x1st(next5drafts)": {
        "tier": "1st_1st_1st_1st",
        "rounds": [1, 1, 1, 1],
        "label": "Four 1st-round picks",
    },
}


def resolve_offer_sheet_tiers(current_cap_upper_limit: float) -> List[Dict[str, Any]]:
    """Resolve CBA offer-sheet thresholds from the current upper limit (millions)."""
    cap = float(current_cap_upper_limit or 0.0)
    if cap <= 0:
        cap = 88.0
    rows: List[Dict[str, Any]] = []
    for low_pct, high_pct, comp_key in OFFER_SHEET_TIERS_PCT_OF_CAP:
        meta = dict(_OFFER_SHEET_COMP_DEFS.get(comp_key) or _OFFER_SHEET_COMP_DEFS["none"])
        rows.append(
            {
                "aav_floor_m": round(low_pct * cap, 3),
                "aav_ceiling_m": None if high_pct == float("inf") else round(high_pct * cap, 3),
                "comp_key": comp_key,
                **meta,
            }
        )
    return rows


def _league_salary_cap_upper_limit(league: Any) -> float:
    # In the offseason the screens show next season's cap. Read that season's
    # table value instead of league.salary_cap_m, which only flips to the new
    # cap once some snapshot happens to ask for next season (so max salary and
    # offer-sheet tiers changed depending on which screen loaded first).
    books = _get(league, "_session_cap_books", None)
    if isinstance(books, dict) and books.get("season_year"):
        try:
            from app.sim_engine.economy.cap_engine import nhl_upper_limit_millions

            cap = float(nhl_upper_limit_millions(int(books["season_year"]), league))
            if cap > 0:
                return cap
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from app.sim_engine.economy.cap_engine import normalize_money_to_millions

        cap = normalize_money_to_millions(
            _get(league, "salary_cap_m", _get(league, "salary_cap", _get(_get(league, "economics", None), "salary_cap", 88.0)))
        )
        return float(cap) if cap > 0 else 88.0
    except Exception:
        return 88.0


def refresh_offer_sheet_compensation_tiers(league: Any) -> List[Dict[str, Any]]:
    """Recompute offer-sheet dollar thresholds whenever the league cap moves."""
    cap = _league_salary_cap_upper_limit(league)
    tiers = resolve_offer_sheet_tiers(cap)
    try:
        league.offer_sheet_compensation_tiers = tiers
        league.offer_sheet_compensation_cap_m = cap
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return tiers


def _active_offer_sheet_tiers(league: Any = None) -> List[Dict[str, Any]]:
    if league is not None:
        cached = _get(league, "offer_sheet_compensation_tiers", None)
        try:
            same_cap = abs(
                float(_get(league, "offer_sheet_compensation_cap_m", 0.0) or 0.0)
                - float(_league_salary_cap_upper_limit(league))
            ) < 1e-6
        except (TypeError, ValueError):
            same_cap = False
        if isinstance(cached, list) and cached and same_cap:
            return list(cached)
        _league_salary_cap_upper_limit(league)
        return refresh_offer_sheet_compensation_tiers(league)
    return resolve_offer_sheet_tiers(88.0)


def offer_sheet_compensation_tier(aav_m: float, league: Any = None) -> Dict[str, Any]:
    """
    NHL offer-sheet compensation grid by AAV (millions).
    Thresholds scale with the league salary-cap upper limit.
    """
    aav = float(aav_m or 0.0)
    tiers = _active_offer_sheet_tiers(league)
    # Highest compensation band first (descending floor).
    for row in sorted(tiers, key=lambda r: float(r.get("aav_floor_m") or 0.0), reverse=True):
        floor_m = float(row.get("aav_floor_m") or 0.0)
        if aav >= floor_m and row.get("tier") != "none":
            return {
                "tier": row.get("tier"),
                "rounds": list(row.get("rounds") or []),
                "label": row.get("label"),
                "aav_floor_m": floor_m,
                "comp_key": row.get("comp_key"),
            }
    return {
        "tier": "none",
        "rounds": [],
        "label": "No compensation",
        "aav_floor_m": 0.0,
        "comp_key": "none",
    }


def create_rfa_rights_entry(
    player: Any,
    team: Any,
    season_year: int,
) -> Dict[str, Any]:
    prev = player_cap_hit_millions(player) or LEAGUE_MINIMUM_AAV_M
    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
    return {
        "player_id": _player_id(player),
        "name": _player_name(player),
        "position": _player_pos(player),
        "age": _player_age(player),
        "overall": round(_player_ovr(player)),
        "original_team_id": tid,
        "rights_team_id": tid,
        "qualifying_offer_required": True,
        "qualified": False,
        "arbitration_eligible": arbitration_eligible(player),
        "offer_sheet_eligible": rfa_offer_sheet_eligible(player, {"previous_aav_m": prev}),
        "status": "RFA_RIGHTS",
        "expiry_year": int(season_year) + 1,
        "previous_aav_m": round(prev, 3),
        "qualifying_offer_aav_m": qualifying_offer_aav(prev),
        "arbitration_filed": False,
        "team_offer_m": None,
        "player_ask_m": None,
        "award_aav_m": None,
        "award_years": None,
        "player_ref": player,
    }


def add_rfa_rights(team: Any, player: Any, season_year: int, league: Any = None) -> Dict[str, Any]:
    rights_list = _ensure_rfa_rights_list(team)
    pid = _player_id(player)
    for r in rights_list:
        if str(r.get("player_id", "")) == pid:
            if r.get("player_ref") is None:
                r["player_ref"] = player
            return r
    entry = create_rfa_rights_entry(player, team, season_year)
    rights_list.append(entry)
    try:
        team.rfa_rights = rights_list
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # Keep the off-roster RFA discoverable for demand / negotiate / qualify.
    try:
        from services.draft_player_registry import register_player

        if league is not None:
            register_player(league, player)
        else:
            # Best-effort: registry lives on the league hanging off team when present.
            lg = _get(team, "league", None)
            if lg is not None:
                register_player(lg, player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return entry


def serialize_rfa_rights(team: Any) -> List[Dict[str, Any]]:
    out = []
    for r in _ensure_rfa_rights_list(team):
        row = {k: v for k, v in r.items() if k != "player_ref"}
        player = r.get("player_ref")
        if player is not None:
            try:
                from services.franchise_sim import shown_ovr_and_potential

                ovr_i, pot_i = shown_ovr_and_potential(player)
                row["overall"] = int(ovr_i)
                row["potential"] = int(pot_i)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        out.append(row)
    return out


def find_rfa_rights(team: Any, player_id: str) -> Optional[Dict[str, Any]]:
    for r in _ensure_rfa_rights_list(team):
        if str(r.get("player_id", "")) == str(player_id):
            return r
    return None


def resolve_rfa_player(entry: Optional[Dict[str, Any]], league: Any = None) -> Optional[Any]:
    """Resolve the live player object for an RFA-rights entry.

    Rights holders are off-roster and only kept via `player_ref`. After saves/reloads
    or registry rebuilds that miss rights, fall back to the league player registry and
    re-attach the ref so qualify / negotiate / arbitration keep working.
    """
    if not isinstance(entry, dict):
        return None
    player = entry.get("player_ref")
    if player is not None:
        return player
    pid = str(entry.get("player_id") or "")
    if not pid or league is None:
        return None
    try:
        from services.draft_player_registry import get_player, register_player

        player = get_player(league, pid)
        if player is not None:
            entry["player_ref"] = player
            register_player(league, player)
    except Exception:
        player = None
    return player


def remove_rfa_rights(team: Any, player_id: str) -> None:
    rights_list = _ensure_rfa_rights_list(team)
    team.rfa_rights = [r for r in rights_list if str(r.get("player_id", "")) != str(player_id)]


def clear_rfa_rights_for_player(league: Any, player_id: str, *, prefer_team: Any = None) -> None:
    """Drop RFA-rights ghosts after a player is signed (any club)."""
    pid = str(player_id or "")
    if not pid:
        return
    if prefer_team is not None:
        remove_rfa_rights(prefer_team, pid)
    if league is None:
        return
    for t in list(_get(league, "teams", None) or []):
        if prefer_team is not None and t is prefer_team:
            continue
        remove_rfa_rights(t, pid)


# ---------------------------------------------------------------------------
# Clause enforcement
# ---------------------------------------------------------------------------

def has_nmc(player: Any) -> bool:
    c = normalize_contract_payload(player)
    return bool(c.get("nmc") or c.get("no_move_clause") or c.get("no_movement_clause"))


def has_ntc(player: Any) -> bool:
    """Full no-trade only. A modified list (10-team NTC) is not a full block."""
    c = normalize_contract_payload(player)
    mode = str(c.get("ntc_mode") or "").upper()
    if mode in ("MODIFIED", "MNTC", "M-NTC") or int(c.get("modified_no_trade_teams") or 0) > 0:
        return False
    if str(c.get("clause_type") or "").upper() in ("M-NTC", "MNTC"):
        return False
    return bool(c.get("ntc") or c.get("no_trade_clause"))


def _modified_ntc_team_count(player: Any) -> int:
    c = normalize_contract_payload(player)
    raw = getattr(player, "contract", None)
    clauses = getattr(raw, "clauses", None) if raw is not None else None
    mntc = 0
    if clauses is not None:
        mntc = int(getattr(clauses, "modifiedNoTradeTeams", 0) or 0)
        clause_type = str(getattr(clauses, "clause_type", "") or "").lower()
        if mntc <= 0 and clause_type in ("m-ntc", "mntc"):
            mntc = max(mntc, int(getattr(clauses, "trade_list_size", 10) or 10))
    elif raw is not None:
        mntc = int(getattr(raw, "modified_no_trade_teams", 0) or 0)
    if mntc <= 0:
        mntc = int(c.get("modified_no_trade_teams") or 0)
    return max(0, mntc)


def _approved_trade_team_ids(player: Any) -> List[str]:
    approved = getattr(player, "approved_trade_teams", None)
    if approved:
        return [str(x) for x in approved]
    raw = getattr(player, "contract", None)
    if raw is not None:
        ap = getattr(raw, "approved_trade_teams", None)
        if ap:
            return [str(x) for x in ap]
    c = normalize_contract_payload(player)
    ap = c.get("approved_trade_teams")
    if isinstance(ap, (list, tuple, set)):
        return [str(x) for x in ap]
    return []


def can_waive_or_bury(player: Any) -> Tuple[bool, str]:
    if has_nmc(player):
        return False, "No-move clause blocks waiver/bury"
    return True, "ok"


def can_trade_player(player: Any, to_team_id: str = "") -> Tuple[bool, str]:
    if has_nmc(player):
        return False, "No-move clause blocks trade"
    mntc = _modified_ntc_team_count(player)
    c = normalize_contract_payload(player)
    modified = mntc > 0 or str(c.get("ntc_mode") or "").upper() in ("MODIFIED", "MNTC", "M-NTC")
    if modified:
        approved = _approved_trade_team_ids(player)
        dest = str(to_team_id or "")
        if not approved:
            return False, "Modified NTC — approved list not set"
        if dest:
            keys = {a.upper() for a in approved}
            if dest not in approved and dest.upper() not in keys:
                return False, "Modified NTC — destination not on approved list"
        return True, "ok"
    if has_ntc(player):
        return False, "No-trade clause — consent required"
    return True, "ok"


def can_buyout_player(player: Any) -> Tuple[bool, str]:
    if is_buyout_protected(player, None):
        return False, "Player is buyout protected"
    # CBA: an injured player can't be bought out (it dumped LTIR contracts for a third).
    if (
        int(_get(player, "_world_injury_games_remaining", 0) or 0) > 0
        or bool(_get(player, "on_ltir", False))
        or bool(_get(player, "on_ir", False))
    ):
        return False, "Injured players can't be bought out"
    if has_nmc(player):
        return False, "No-move clause complicates buyout"
    return True, "ok"


# ---------------------------------------------------------------------------
# Buyout / waive / bury estimates
# ---------------------------------------------------------------------------

# Cap-advantage recapture (CBA 50.5(d)): long front-loaded deals that end early
# (retirement / buyout) charge back the cap benefit banked in earlier seasons.
RECAPTURE_MIN_TERM_YEARS = 7


def _season_label(yr: int) -> str:
    return f"{int(yr)}-{(int(yr) + 1) % 100:02d}"


def _tail_floats(arr: Any, n: int) -> Optional[List[float]]:
    """Last ``n`` entries of a by-year array (arrays end at the contract's end)."""
    if not isinstance(arr, (list, tuple)) or n <= 0:
        return None
    try:
        vals = [max(0.0, float(x or 0.0)) for x in arr]
    except (TypeError, ValueError):
        return None
    if len(vals) < n:
        return None
    return vals[-n:]


def buyout_remaining_years(player: Any, team: Any = None, league: Any = None) -> int:
    """Contract seasons a buyout would actually cancel.

    Before the salary-cap stage burns a year, ``years_remaining`` still counts
    the season that just ended; that salary is already paid.
    """
    yrs = _contract_years_remaining(player)
    books = _get(league, "_session_cap_books", None) if league is not None else None
    if (
        isinstance(books, dict)
        and books.get("opening_day")
        and team is not None
        and not bool(_get(team, "_contract_year_burned", False))
    ):
        yrs -= 1
    return max(0, yrs)


def buyout_start_year(league: Any, season_year: int) -> int:
    start_year = int(season_year)
    books = _get(league, "_session_cap_books", None) if league is not None else None
    if isinstance(books, dict) and books.get("opening_day") and books.get("season_year"):
        # Summer buyouts hit the coming season first.
        start_year = max(start_year, int(books["season_year"]))
    return start_year


def cap_recapture_amount_m(player: Any) -> float:
    """Banked cap advantage (salary+bonus paid above the cap hit) on a long deal."""
    c = normalize_contract_payload(player) or {}
    try:
        term = int(c.get("years") or c.get("term") or 0)
    except (TypeError, ValueError):
        term = 0
    if term < RECAPTURE_MIN_TERM_YEARS:
        return 0.0
    try:
        adv = float(c.get("cap_advantage_m") or 0.0)
    except (TypeError, ValueError):
        adv = 0.0
    return round(max(0.0, adv), 3)


def estimate_buyout(
    player: Any,
    *,
    team: Any = None,
    league: Any = None,
    season_year: Optional[int] = None,
) -> Dict[str, Any]:
    """NHL CBA buyout: 2/3 of remaining base salary (1/3 under 26) paid over
    twice the remaining term. Signing bonuses are owed regardless, so during the
    original term the cap charge is (cap hit - salary saved + buyout payment);
    afterwards only the payment remains. Recapture is spread over the original
    remaining term."""
    aav = player_cap_hit_millions(player)
    yrs = buyout_remaining_years(player, team, league) if (team is not None or league is not None) else _contract_years_remaining(player)
    if aav <= 0 or yrs <= 0:
        return {"total_cost_m": 0, "years": 0, "annual_penalty_m": 0, "cap_savings_m": 0,
                "warning": "No contract", "schedule": [], "recapture_m": 0.0}
    c = normalize_contract_payload(player) or {}
    age = _player_age(player)
    share = (1.0 / 3.0) if age < 26 else (2.0 / 3.0)
    hits = _tail_floats([h for h in (c.get("season_cap_hits") or []) if float(h or 0) > 0.05], yrs) or [aav] * yrs
    bonuses = _tail_floats(c.get("signing_bonus_by_year_m"), yrs) or [0.0] * yrs
    salaries = _tail_floats(c.get("nhl_salary_by_year_m"), yrs)
    if salaries is None:
        salaries = [max(0.0, h - b) for h, b in zip(hits, bonuses)]
    penalty_years = 2 * yrs
    total_penalty = sum(salaries) * share
    payment = round(total_penalty / max(1, penalty_years), 3)
    recapture = cap_recapture_amount_m(player)
    recap_per = round(recapture / yrs, 3) if recapture > 0 else 0.0
    start = buyout_start_year(league, int(season_year if season_year is not None else _get(league, "season_year", 2025) or 2025))
    schedule: List[Dict[str, Any]] = []
    for i in range(penalty_years):
        if i < yrs:
            old_hit = hits[i]
            charge = max(0.0, old_hit - salaries[i] + payment)
            savings = old_hit - charge
            recap = recap_per
        else:
            old_hit = 0.0
            charge = payment
            savings = -payment
            recap = 0.0
        schedule.append({
            "season": _season_label(start + i),
            "old_cap_hit_m": round(old_hit, 3),
            "buyout_cap_hit_m": round(charge, 3),
            "recapture_m": round(recap, 3),
            "cap_savings_m": round(savings - recap, 3),
            "signing_bonus_m": round(bonuses[i], 3) if i < yrs else 0.0,
        })
    first_charge = schedule[0]["buyout_cap_hit_m"] + schedule[0]["recapture_m"] if schedule else payment
    return {
        "total_cost_m": round(total_penalty, 3),
        "years": penalty_years,
        "contract_years": yrs,
        "share": round(share, 4),
        "annual_penalty_m": payment,
        "cap_savings_m": round(max(0.0, hits[0] - first_charge), 3),
        "recapture_m": recapture,
        "schedule": schedule,
        "warning": "NMC may block" if has_nmc(player) else "",
    }


def estimate_bury_savings(player: Any) -> float:
    hit = player_cap_hit_millions(player)
    buried = buried_cap_hit_millions(player)
    return round(max(0.0, hit - buried), 3)


# ---------------------------------------------------------------------------
# Waivers, bury/unbury, cap consequences (Phase 3)
# ---------------------------------------------------------------------------
# Simplified waiver approximation:
# - Exempt: unsigned prospects, young/ELC/low-NHL-GP players
# - Required: established NHL-contract players assigned NHL -> minors
# - Buried cap relief uses cap_engine formula (min + bonus ~= $1.15M relief)

BURY_RELIEF_CAP_M = 1.15


def _player_nhl_games(player: Any) -> int:
    for src in (
        _get(player, "season_stats", None),
        _get(player, "career_stats", None),
        _get(player, "stats", None),
    ):
        if isinstance(src, dict):
            for key in ("gp", "games_played", "nhl_gp"):
                v = src.get(key)
                if v is not None:
                    try:
                        return max(0, int(v))
                    except (TypeError, ValueError):
                        pass
    try:
        return max(0, int(_get(player, "nhl_gp", _get(player, "games_played", 0)) or 0))
    except (TypeError, ValueError):
        return 0


def _has_signed_nhl_contract(player: Any) -> bool:
    return has_active_contract(player)


def _gp_trusted(player: Any) -> bool:
    """True when GP stat is explicitly tracked (non-zero or pro_seasons set)."""
    gp = _player_nhl_games(player)
    if gp > 0:
        return True
    for key in ("pro_seasons", "nhl_seasons", "seasons_pro"):
        v = _get(player, key, None)
        if v is not None:
            try:
                return int(v) >= 0
            except (TypeError, ValueError):
                pass
    return False


def is_waiver_exempt(player: Any, team: Any = None, league: Any = None) -> bool:
    """
    Simplified NHL waiver approximation.
    two_way flag is cosmetic and does not grant exemption.
    Missing bootstrap GP is not treated as zero pro experience.
    """
    if bool(_get(player, "waiver_exempt", False)):
        return True
    if str(_get(player, "signed_status", "") or "").lower() == "unsigned":
        return True
    if _get(player, "entry_level_contract_eligible", False) and not has_active_contract(player):
        return True
    if not has_active_contract(player):
        return True

    age = _player_age(player)
    gp = _player_nhl_games(player)

    if has_true_elc_contract(player):
        if age <= 21 and (not _gp_trusted(player) or gp < 60):
            return True
        if age <= 23 and _gp_trusted(player) and gp > 0 and gp < 25:
            return True
        return False

    if age <= 20:
        return True

    ctype = str(_contract_type(player) or "").upper()
    if ctype in ("RFA_BRIDGE",):
        if age <= 22 and (not _gp_trusted(player) or gp < 25):
            return True
        return False

    # Signed standard NHL contract
    if age >= 23:
        return False
    if age >= 21:
        if _gp_trusted(player) and gp > 0 and gp < 40:
            return True
        return False
    return True


def get_waiver_status(player: Any, team: Any = None, league: Any = None) -> str:
    if is_waiver_exempt(player, team, league):
        return "exempt"
    ws = str(_get(player, "waiver_status", "") or "").lower()
    if ws in ("on_waivers", "waiver_wire", "pending"):
        return "on_waivers"
    if ws == "cleared":
        return "cleared"
    if _get(player, "is_buried", False) or _get(player, "buried", False):
        return "buried"
    return "required"


def is_waiver_required_for_assignment(
    player: Any,
    from_roster: str = "nhl",
    to_roster: str = "minors",
    league: Any = None,
) -> bool:
    if str(from_roster).lower() != "nhl" or str(to_roster).lower() not in ("minors", "ahl", "buried"):
        return False
    if is_waiver_exempt(player, None, league):
        return False
    return get_waiver_status(player, None, league) in ("required", "on_waivers")


def calculate_buried_cap_hit(player: Any, league: Any = None) -> float:
    """Cap hit still charged while buried (after partial relief)."""
    _ = league
    if not (_get(player, "is_buried", False) or _get(player, "buried", False) or _get(player, "in_minors", False)):
        return player_cap_hit_millions(player)
    return buried_cap_hit_millions(player)


def get_team_buried_cap_total(team: Any, league: Any = None) -> float:
    from app.sim_engine.economy.cap_engine import team_buried_cap_hit_millions
    _ = league
    return round(float(team_buried_cap_hit_millions(team)), 3)


def get_team_active_cap_total(team: Any, league: Any = None) -> float:
    from app.sim_engine.economy.cap_engine import team_active_roster_cap_hit_millions
    _ = league
    return round(float(team_active_roster_cap_hit_millions(team)), 3)


def get_team_bury_relief_total(team: Any) -> float:
    relief = 0.0
    for p in _all_rostered(team):
        if not (_get(p, "is_buried", False) or _get(p, "buried", False)):
            continue
        hit = player_cap_hit_millions(p)
        relief += max(0.0, hit - buried_cap_hit_millions(p))
    return round(relief, 3)


def _file_on_farm(team: Any, player: Any) -> bool:
    """A man sent down leaves the NHL list for the AHL one.

    Only the GM's own moves did this. CPU cap and roster trims just set the flags, so the
    player stayed on the NHL list, played for nobody and could never be called back up.
    """
    roster = list(_get(team, "roster", None) or [])
    if not any(p is player for p in roster):
        return False
    farm = [p for p in list(_get(team, "ahl_roster", None) or []) if p is not player]
    team.roster = [p for p in roster if p is not player]
    team.ahl_roster = farm + [player]
    player.roster_location = "ahl"
    try:
        from services.lineup_integrity import _assign_affiliate

        _assign_affiliate(player, team, "ahl")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return True


def file_sent_down_players(league: Any) -> int:
    """Daily tidy: a man marked sent down is on his AHL club, a man signed to the NHL list isn't marked.

    Signing a buried player used to leave the mark on, so he took a contract and never dressed.
    """
    moved = 0
    for team in list(_get(league, "teams", None) or []):
        # Nobody is on the NHL list and a farm list at once: his own marks say which one is right.
        up = {id(p): p for p in list(_get(team, "roster", None) or [])}
        for attr in ("ahl_roster", "echl_roster"):
            for p in [q for q in list(_get(team, attr, None) or []) if id(q) in up]:
                down = bool(_get(p, "in_minors", False)) or str(_get(p, "roster_location", "") or "") in ("ahl", "echl")
                gone = "roster" if down else attr
                setattr(team, gone, [q for q in list(_get(team, gone, None) or []) if q is not p])
                up.pop(id(p), None)
                moved += 1
        for p in list(_get(team, "roster", None) or []):
            if _get(p, "retired", False) or _get(p, "on_ir", False) or _get(p, "on_ltir", False):
                continue
            if _get(p, "is_buried", False) and _get(p, "in_minors", False):
                moved += int(_file_on_farm(team, p))
            elif _get(p, "is_buried", False) and str(_get(p, "roster_location", "") or "") == "nhl":
                p.is_buried = False
    return moved


def bury_player_contract(team: Any, player: Any, league: Any = None, *, skip_waiver_check: bool = False) -> Dict[str, Any]:
    if has_nmc(player):
        return {"ok": False, "reason": "No-move clause blocks bury"}
    if not skip_waiver_check and is_waiver_required_for_assignment(player, "nhl", "minors", league):
        return {"ok": False, "reason": "waiver_required", "requires_waivers": True}

    try:
        player.is_buried = True
        player.buried = True
        player.in_minors = True
        player.waiver_status = "buried"
        player.roster_location = "minors"
        _file_on_farm(team, player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    sync_team_cap_fields(team, league)
    return {
        "ok": True,
        "player_id": _player_id(player),
        "bury_savings_m": estimate_bury_savings(player),
        "buried_cap_hit_m": calculate_buried_cap_hit(player, league),
    }


def unbury_player_contract(team: Any, player: Any, league: Any = None) -> Dict[str, Any]:
    snap = get_team_cap_snapshot_full(team, league)
    added = player_cap_hit_millions(player) - buried_cap_hit_millions(player)
    if snap["usable_cap_space_m"] - max(0.0, added) < -0.01:
        return {"ok": False, "reason": "Insufficient cap to recall"}
    from services.roster_compliance import iter_active_nhl_roster, ACTIVE_ROSTER_MAX
    if len(iter_active_nhl_roster(team)) >= ACTIVE_ROSTER_MAX:
        return {"ok": False, "reason": "Active roster full"}

    try:
        player.is_buried = False
        player.buried = False
        player.in_minors = False
        player.waiver_status = None
        player.roster_location = "nhl"
        for attr in ("ahl_roster", "echl_roster"):
            farm = list(_get(team, attr, None) or [])
            if any(p is player for p in farm):
                setattr(team, attr, [p for p in farm if p is not player])
        roster = list(_get(team, "roster", None) or [])
        if not any(p is player for p in roster):
            team.roster = roster + [player]
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    sync_team_cap_fields(team, league)
    return {"ok": True, "player_id": _player_id(player)}


def _ensure_waiver_wire(league: Any) -> List[Dict[str, Any]]:
    wire = _get(league, "waiver_wire", None)
    if not isinstance(wire, list):
        try:
            league.waiver_wire = []
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return getattr(league, "waiver_wire", [])
    return wire


def _append_waiver_history(league: Any, entry: Dict[str, Any]) -> None:
    history = _get(league, "waiver_history", None)
    if not isinstance(history, list):
        try:
            league.waiver_history = []
        except Exception:
            return
        history = getattr(league, "waiver_history", [])
    history.append(dict(entry))


def is_core_player_protected(player: Any, team: Any, league: Any = None) -> bool:
    _ = league
    if has_nmc(player):
        return True
    ovr = _player_ovr(player)
    age = _player_age(player)
    if ovr >= 86.0:
        return True
    if has_true_elc_contract(player) and age <= 22:
        return True
    pot = _player_potential(player)
    if age <= 23 and pot >= 78:
        return True
    if team is not None:
        pos = _position_bucket(player)
        if pos == "G" and ovr >= 82:
            peers = [_player_ovr(p) for p in _active_roster(team) if _position_bucket(p) == "G"]
            if peers and ovr >= max(peers) - 1.0:
                return True
    return False


def is_waiver_protected_from_compliance(player: Any, team: Any, league: Any = None) -> bool:
    return is_core_player_protected(player, team, league)


def is_buyout_protected(player: Any, team: Any, league: Any = None) -> bool:
    if has_true_elc_contract(player):
        return True
    if is_core_player_protected(player, team, league):
        return True
    age = _player_age(player)
    if has_true_elc_contract(player) and age <= 24:
        return True
    return False


def is_compliance_protected(player: Any, team: Any) -> bool:
    return is_waiver_protected_from_compliance(player, team)


def expose_player_to_waivers(
    team: Any,
    player: Any,
    league: Any,
    *,
    reason: str = "roster",
    season_year: Optional[int] = None,
) -> Dict[str, Any]:
    ok, block_reason = can_waive_or_bury(player)
    if not ok:
        return {"ok": False, "reason": block_reason}
    # The user can waive anyone who is legally eligible, including a star.
    # CPU compliance passes still refuse to expose a core player.
    if reason not in ("manual_waive", "send_down", "send_down_echl") and is_compliance_protected(player, team):
        return {"ok": False, "reason": "compliance_protected"}
    if is_waiver_exempt(player, team, league):
        return {"ok": False, "reason": "waiver_exempt_use_bury"}

    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
    wire = _ensure_waiver_wire(league)
    pid = _player_id(player)
    for entry in wire:
        if str(entry.get("player_id", "")) == pid and not entry.get("cleared"):
            return {"ok": False, "reason": "already_on_waivers"}

    ovr = _player_ovr(player)
    pos = _position_bucket(player)
    entry = {
        "player_id": pid,
        "name": _player_name(player),
        "position": pos,
        "overall": round(ovr),
        "ovr_band": ovr_band(ovr),
        "cap_hit_m": round(player_cap_hit_millions(player), 3),
        "years_remaining": _contract_years_remaining(player),
        "original_team_id": tid,
        "season_year": int(season_year or 0),
        "reason": reason,
        "waiver_status": "on_waivers",
        "claimed_by": None,
        "cleared": False,
        "player_ref": player,
    }
    wire.append(entry)
    _append_waiver_history(league, entry)

    roster = list(_get(team, "roster", None) or [])
    if player in roster:
        roster.remove(player)
        team.roster = roster

    try:
        player.waiver_status = "on_waivers"
        player.on_waiver_wire = True
        player.active_roster = False
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    sync_team_cap_fields(team, league)
    return {"ok": True, "waiver_entry": entry}


def make_roster_room_for_promotion(
    team: Any,
    incoming_player: Any,
    league: Any,
    season_year: int,
) -> Dict[str, Any]:
    """Make one active roster slot before NHL promotion (bury exempt, else waive depth)."""
    _ = incoming_player
    if len(_active_roster(team)) < 23:
        return {"ok": True, "action": "none"}

    candidates = sorted(
        [p for p in _active_roster(team) if not is_compliance_protected(p, team)],
        key=lambda p: (_player_ovr(p), -player_cap_hit_millions(p)),
    )
    for p in candidates:
        if is_waiver_exempt(p, team, league):
            res = bury_player_contract(team, p, league, skip_waiver_check=True)
            if res.get("ok"):
                return {"ok": True, "action": "buried", "player_id": _player_id(p)}
    for p in candidates:
        if is_waiver_exempt(p, team, league):
            continue
        if _player_ovr(p) >= 80:
            continue
        res = expose_player_to_waivers(team, p, league, reason="promotion_room", season_year=season_year)
        if res.get("ok"):
            return {"ok": True, "action": "waived", "player_id": _player_id(p)}
    return {"ok": False, "reason": "no_movable_player"}


CPU_WAIVER_CLAIM_MIN_FIT = 0.62


def score_waiver_claim_fit(
    team: Any,
    player: Any,
    needs_ctx: Dict[str, Any],
    league: Any,
) -> float:
    """Rate a waiver claim against the club’s lineup and contract needs.

    Built like a real front office decides a claim:
    * Does he make our lineup better? Overall against the last player who dresses at his
      position group (12th F / 6th D / 2nd G), plus positional need.
    * What is he worth as an asset? Youth with upside, a cheap deal.
    * Can we carry the contract? Overpay x years, weighed by our cap room (a club with $20M
      of space shrugs at an extra $2M; a capped-out contender can't), our window (contenders
      hate term, rebuilders hate aging money) and the salary floor (clubs under it want salary).
    """
    pos = _position_bucket(player)
    grp = _group_of(pos)
    ovr = _player_ovr(player)
    age = _player_age(player)
    need = float(needs_ctx["need_score"].get(pos, 0))
    cap = float(needs_ctx.get("cap_space_m", 0))
    hit = player_cap_hit_millions(player)
    window = str(needs_ctx.get("window") or "bubble")
    if cap < hit:
        return 0.0  # the claim is illegal without the room

    try:
        pot = float(_player_potential(player) or 0.0)
    except Exception:
        pot = 0.0
    pot = pot * 99.0 if 0.0 < pot <= 1.5 else pot
    upside = max(0.0, pot - ovr) * (1.0 if age <= 23 else 0.8) if age <= 25 else 0.0

    repl = float((needs_ctx.get("repl_ovr") or {}).get(grp) or 0.0)
    if not repl:
        try:
            repl = float(_replacement_levels(team).get(grp) or 60.0)
        except Exception:
            repl = 60.0
    upgrade = ovr - repl
    # Already stacked at his exact position: only a real upgrade on what's there gets a claim.
    if needs_ctx["overload"].get(pos) and (upgrade < 2 or ovr < float(needs_ctx["avg_ovr"].get(pos, 0) or 0) + 2) and upside < 8:
        return 0.0
    goalie_shortage = grp == "G" and needs_ctx["counts"].get("G", 0) < 2
    if upgrade < 2 and not goalie_shortage and not (age <= 25 and upside >= 6 and upgrade >= -2):
        return 0.0  # A cheap contract alone does not earn a roster spot.
    if upgrade < -4 and need < 0.45 and upside < 8:
        return 0.0  # wouldn't dress and isn't a prospect

    lineup = min(0.55, upgrade * 0.055) if upgrade > 0 else max(-0.25, upgrade * 0.04)
    if grp == "G" and needs_ctx["counts"].get("G", 0) <= 1:
        lineup += 0.30
    up = min(0.20, upside * 0.016) if upside >= 4 else 0.0
    if window == "contender":
        lineup *= 1.3
        up *= 0.6
    elif window == "rebuilder":
        lineup *= 0.65 if age >= 28 else 1.0
        up *= 1.4

    score = 0.15 + lineup + need * 0.25 + up
    score += waiver_contract_adjustment(player, league, cap_space_m=cap, window=window, hit=hit)
    floor_gap = float(needs_ctx.get("floor_gap_m") or 0.0)
    if floor_gap > 0.5:
        score += min(0.22, min(hit, floor_gap) * 0.05)  # salary they have to spend anyway
    return max(0.0, min(1.2, score))


def waiver_contract_adjustment(player: Any, league: Any = None, *, cap_space_m: float = 10.0,
                               window: str = "bubble", hit: Optional[float] = None) -> float:
    """Contract side of a claim: overpay x years left, priced by how much the club's cap can
    absorb, plus aging money for rebuilders / term for contenders. Bargains help."""
    try:
        hit = float(player_cap_hit_millions(player) if hit is None else hit) or 0.0
        fair = float(compute_market_value(player, league) or 0.0)
    except Exception:
        return 0.0
    c = _get(player, "contract", None)
    try:
        years = int((c.get("years_remaining") if isinstance(c, dict) else _get(c, "years_remaining", 1)) or 1)
    except (TypeError, ValueError):
        years = 1
    years = max(1, years)
    age = _player_age(player)
    hit = max(hit, LEAGUE_MINIMUM_AAV_M)  # a $0 line (ELC slide, missing deal) still costs the minimum
    over = hit - fair
    room_after = float(cap_space_m) - hit
    # Cap elasticity: what an overpaid dollar costs this club.
    elastic = 1.5 if room_after < 2.0 else 1.0 if room_after < 6.0 else 0.6 if room_after < 12.0 else 0.4
    adj = 0.0
    if over > 0.35:
        term = years ** 0.75
        if window == "contender" and years >= 3:
            term *= 1.25
        adj -= over * 0.07 * term * elastic
    elif over < -0.5:
        adj += min(0.14, -over * 0.03 * min(years, 3) / 1.5)
    if age >= 32 and years >= 2:
        aging = 0.04 * (years - 1) * (1.0 + (age - 32) * 0.25)
        adj -= aging * (1.4 if window == "rebuilder" else 1.0)
    return round(adj, 3)

def _waiver_claim_priority(team: Any) -> float:
    for key in ("points", "pts", "wins", "w"):
        v = _get(team, key, None)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "0")
    try:
        return float(int(tid))
    except ValueError:
        return 999.0


def _transfer_waiver_player(player: Any, from_team: Any, to_team: Any, league: Any) -> None:
    if from_team is not None:
        roster = list(_get(from_team, "roster", None) or [])
        if player in roster:
            roster.remove(player)
            from_team.roster = roster
        sync_team_cap_fields(from_team, league)

    roster_to = list(_get(to_team, "roster", None) or [])
    if player not in roster_to:
        roster_to.append(player)
        to_team.roster = roster_to

    tid = str(_get(to_team, "team_id", "") or _get(to_team, "id", "") or "")
    try:
        player.team_id = tid
        player.current_team_id = tid
        player.waiver_status = None
        player.on_waiver_wire = False
        player.is_buried = False
        player.buried = False
        player.in_minors = False
        player.roster_location = "nhl"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    sync_team_cap_fields(to_team, league)


def run_waiver_claim_pass(
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
    user_team_id: str = "",
) -> Dict[str, Any]:
    wire = _ensure_waiver_wire(league)
    pending = [e for e in wire if not e.get("cleared") and not e.get("claimed_by")]
    claims: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    teams = list(_get(league, "teams", None) or [])
    claim_order = sorted(
        [t for t in teams if str(_get(t, "team_id", "") or _get(t, "id", "")) != str(user_team_id)],
        key=_waiver_claim_priority,
    )

    # Club needs only change when someone is claimed; read them once in between.
    needs_by_team: Dict[str, Dict[str, Any]] = {}
    for entry in list(pending):
        player = entry.get("player_ref")
        if player is None:
            continue
        orig_tid = str(entry.get("original_team_id", ""))
        orig_team = next(
            (t for t in teams if str(_get(t, "team_id", "") or _get(t, "id", "")) == orig_tid),
            None,
        )
        if orig_team is not None and any(
            q is player
            # Farm lists only: a player on waivers normally still sits on the NHL list,
            # and checking it too cancelled every legitimate claim.
            for attr in ("ahl_roster", "echl_roster")
            for q in list(_get(orig_team, attr, None) or [])
        ):
            # Already assigned to his club's farm team (a summer send-down): the entry is
            # stale. Claiming it now took a player off the GM's AHL roster with no alert.
            entry["cleared"] = True
            entry["waiver_status"] = "cleared"
            try:
                player.on_waiver_wire = False
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            needs_by_team.clear()
            continue

        best_score = 0.0
        best_team = None
        for team in claim_order:
            tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
            if tid == orig_tid:
                continue
            ctx = needs_by_team.get(tid)
            if ctx is None:
                ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
                needs_by_team[tid] = ctx
            if ctx["slots_remaining"] <= 0:
                continue
            if ctx["cap_space_m"] < float(entry.get("cap_hit_m", 0)):
                continue
            fit = score_waiver_claim_fit(team, player, ctx, league)
            if fit >= CPU_WAIVER_CLAIM_MIN_FIT and fit > best_score:
                best_score = fit
                best_team = team

        if best_team is None:
            failures.append({"player_id": entry.get("player_id"), "reason": "no_claimer"})
            continue

        claim_tid = str(_get(best_team, "team_id", "") or _get(best_team, "id", ""))
        needs_by_team.clear()
        _transfer_waiver_player(player, orig_team, best_team, league)
        try:
            # The claim lands on the NHL roster; the claimer makes room like a real club.
            from app.sim_engine.trades.roster_balance import auto_send_down_overflow

            auto_send_down_overflow(best_team, protect_ids=[str(entry.get("player_id") or "")])
            sync_team_cap_fields(best_team, league)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        entry["claimed_by"] = claim_tid
        entry["waiver_status"] = "claimed"
        if getattr(league, "_challenge", None):
            from services.challenges import note_in

            note_in(league, best_team, player)
        claims.append({
            "player_id": entry.get("player_id"),
            "from_team_id": orig_tid,
            "to_team_id": claim_tid,
            "position": entry.get("position"),
            "overall": entry.get("overall"),
            "ovr_band": entry.get("ovr_band"),
            "fit_score": round(best_score, 3),
        })

    return {"claims": claims, "failures": failures, "pending_after": len([e for e in wire if not e.get("cleared") and not e.get("claimed_by")])}


def resolve_cleared_waivers(league: Any, sim: Any = None, *, season_year: Optional[int] = None) -> Dict[str, Any]:
    wire = _ensure_waiver_wire(league)
    cleared: List[Dict[str, Any]] = []
    buried_after: List[Dict[str, Any]] = []
    teams = {str(_get(t, "team_id", "") or _get(t, "id", "")): t for t in (_get(league, "teams", None) or [])}

    for entry in wire:
        if entry.get("claimed_by") or entry.get("cleared"):
            continue
        player = entry.get("player_ref")
        if player is None:
            continue
        tid = str(entry.get("original_team_id", ""))
        team = teams.get(tid)
        entry["cleared"] = True
        entry["waiver_status"] = "cleared"
        try:
            player.waiver_status = "cleared"
            player.on_waiver_wire = False
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        cleared.append({
            "player_id": entry.get("player_id"),
            "team_id": tid,
            "position": entry.get("position"),
            "overall": entry.get("overall"),
            "ovr_band": entry.get("ovr_band"),
        })
        farm_listed = team is not None and any(
            q is player for attr in ("ahl_roster", "echl_roster") for q in list(_get(team, attr, None) or [])
        )
        if farm_listed:
            # Already on his farm club: putting him on the NHL list as well made the
            # daily de-dupe drop him from the AHL roster.
            try:
                player.in_minors = True
                player.waiver_status = "cleared"
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            continue
        if team is not None:
            roster = list(_get(team, "roster", None) or [])
            if player not in roster:
                roster.append(player)
                team.roster = roster
        if team is not None and player in (_get(team, "roster", None) or []):
            res = bury_player_contract(team, player, league, skip_waiver_check=True)
            if res.get("ok"):
                buried_after.append({"player_id": entry.get("player_id"), "team_id": tid})

    return {"cleared": cleared, "buried_after_clear": buried_after}


def identify_buyout_candidates(
    team: Any,
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in _all_rostered(team):
        if is_compliance_protected(p, team):
            continue
        if is_buyout_protected(p, team, league):
            continue
        if has_true_elc_contract(p):
            continue
        if _player_age(p) <= 24:
            continue
        aav = player_cap_hit_millions(p)
        if aav <= 1.25:
            continue
        ovr = _player_ovr(p)
        fair = compute_fair_aav(p, team, league)
        bad = compute_bad_contract_score(p, team)
        age = _player_age(p)
        if ovr >= 84 and bad < 0.18:
            continue
        fit_penalty = max(0.0, (aav - fair) / max(0.1, fair)) + bad
        if age >= 30:
            fit_penalty += 0.15
        if fit_penalty < 0.12:
            continue
        ok, _ = can_buyout_player(p)
        if not ok:
            continue
        est = estimate_buyout(p, team=team, league=league, season_year=season_year)
        if int(est.get("years") or 0) <= 0:
            continue
        out.append({
            "player_id": _player_id(p),
            "name": _player_name(p),
            "overall": round(ovr),
            "ovr_band": ovr_band(ovr),
            "aav_m": round(aav, 3),
            "fair_aav_m": round(fair, 3),
            "bad_score": round(bad, 3),
            "buyout_score": round(fit_penalty, 3),
            "cap_savings_m": est.get("cap_savings_m", 0),
            "player_ref": p,
        })
    out.sort(key=lambda r: -float(r.get("buyout_score", 0)))
    return out[:5]


def execute_cpu_buyout(team: Any, player: Any, league: Any, season_year: int) -> Dict[str, Any]:
    return execute_buyout(team, player, league, season_year)


def run_cpu_buyout_pass(session: Any, *, max_buyouts: int = 8) -> Dict[str, Any]:
    league = getattr(session.sim, "league", None)
    sim = session.sim
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    executed: List[Dict[str, Any]] = []
    # CBA: no in-season buyouts. CPU clubs use the summer window (and, at the
    # opening-day compliance pass, the arbitration-style late window).
    phase = str(getattr(session, "phase", "") or "").lower()
    if phase not in ("offseason", "post_cup"):
        return {"buyouts": executed, "count": 0, "skipped": "outside_buyout_window"}

    for team in _get(league, "teams", None) or []:
        if len(executed) >= max_buyouts:
            break
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
        if tid == user_tid:
            continue
        snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
        if snap["usable_cap_space_m"] >= -0.01:
            continue
        for cand in identify_buyout_candidates(team, league, sim, season_year=season_year):
            if len(executed) >= max_buyouts:
                break
            player = cand.get("player_ref")
            if player is None:
                continue
            # Pay to be rid of him only when nobody would take him.
            verdict = sell_before_waiving(session, team, player)
            if verdict == "sold":
                snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
                if snap["usable_cap_space_m"] >= -0.01:
                    break
                continue
            if verdict == "keep":
                continue
            res = execute_cpu_buyout(team, player, league, season_year)
            if res.get("ok"):
                executed.append({
                    "team_id": tid,
                    "player_id": cand.get("player_id"),
                    "overall": cand.get("overall"),
                    "ovr_band": cand.get("ovr_band"),
                    "aav_m": cand.get("aav_m"),
                    "cap_savings_m": res.get("saved_aav_m"),
                    "buyout": res.get("buyout"),
                })
                snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
                if snap["usable_cap_space_m"] >= -0.01:
                    break
    return {"buyouts": executed, "count": len(executed)}


def run_cpu_discretionary_buyouts(session: Any, *, max_league: int = 4) -> Dict[str, Any]:
    """Summer buyouts of clearly bad deals by CPU clubs that are not over the cap.

    Real clubs buy out a handful of contracts every June; only the worst fits
    with real savings go, and only some clubs pull the trigger. Once per summer.
    """
    league = getattr(session.sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    if int(getattr(session, "_cpu_discretionary_buyouts_season", 0) or 0) == season_year:
        return {"buyouts": [], "count": 0, "skipped": "already_ran"}
    ok, _ = buyout_window_status(session, None)
    if not ok:
        return {"buyouts": [], "count": 0, "skipped": "outside_buyout_window"}
    try:
        session._cpu_discretionary_buyouts_season = season_year
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    import random as _random

    rng = _random.Random(f"cpu-buyouts-{season_year}-{getattr(session, 'user_team_id', '')}")
    user_tid = str(getattr(session, "user_team_id", "") or "")
    executed: List[Dict[str, Any]] = []
    teams = list(_get(league, "teams", None) or [])
    rng.shuffle(teams)
    for team in teams:
        if len(executed) >= max_league:
            break
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
        if tid == user_tid:
            continue
        for cand in identify_buyout_candidates(team, league, session.sim, season_year=season_year)[:1]:
            # Only the ugly ones: well over fair value with real first-year relief.
            if float(cand.get("buyout_score") or 0) < 0.7 or float(cand.get("cap_savings_m") or 0) < 1.5:
                continue
            if rng.random() > 0.35:
                continue
            player = cand.get("player_ref")
            res = execute_buyout(team, player, league, season_year) if player is not None else {}
            if res.get("ok"):
                executed.append({
                    "team_id": tid,
                    "player_id": cand.get("player_id"),
                    "name": cand.get("name"),
                    "aav_m": cand.get("aav_m"),
                    "cap_savings_m": cand.get("cap_savings_m"),
                    "buyout": res.get("buyout"),
                })
    return {"buyouts": executed, "count": len(executed)}


def run_cap_compliance_pipeline(
    session: Any,
    *,
    include_buyouts: bool = True,
    teams: Optional[List[Any]] = None,
    cap_casualty_trades: bool = True,
    keep_lineup: bool = False,
) -> Dict[str, Any]:
    """
    ``keep_lineup``: in season, nobody goes down whom the club needs to dress a full side.

    Cap order: exempt down -> bury -> waive -> claim pass -> clear/bury -> buyout
    -> recalc cap -> cap casualty trades -> final sync.
    """
    league = getattr(session.sim, "league", None)
    sim = session.sim
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")

    report: Dict[str, Any] = {
        "exempt_sent_down": [],
        "buried": [],
        "waived": [],
        "claims": [],
        "cleared": [],
        "buyouts": [],
        "cap_casualty_trades": [],
    }

    all_teams = list(_get(league, "teams", None) or [])
    teams = list(teams) if teams is not None else all_teams
    for team in teams:
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))

        def _needs_relief() -> bool:
            snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
            return snap["usable_cap_space_m"] < -0.01 or len(_active_roster(team)) > 23

        def _locked(p: Any) -> bool:
            return is_compliance_protected(p, team) or (keep_lineup and not _can_spare(team, p))

        def _cap_over_m() -> float:
            snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
            return max(0.0, -float(snap["usable_cap_space_m"]))

        def _waive_veterans(*, max_rounds: int, cap_pressure: bool) -> None:
            for _ in range(max_rounds):
                if not _needs_relief():
                    break
                candidates = sorted(
                    [p for p in _active_roster(team) if not _locked(p)],
                    # Good young players last: every one of them gets claimed for nothing.
                    key=lambda p: (_player_age(p) <= 25 and _player_potential(p) >= 82, -player_cap_hit_millions(p), _player_ovr(p)),
                )
                moved = False
                over = _cap_over_m()
                ovr_limit = 84.0 if cap_pressure and over >= 0.5 else 82.0
                for p in candidates:
                    if is_waiver_exempt(p, team, league):
                        continue
                    if _player_ovr(p) >= ovr_limit:
                        continue
                    first = sell_before_waiving(session, team, p) if keep_lineup else ""
                    if first == "sold":
                        moved = True
                        break
                    if first == "keep" and over < 1.0:
                        continue
                    res = expose_player_to_waivers(
                        team, p, league, reason="cap_compliance", season_year=season_year,
                    )
                    if res.get("ok"):
                        report["waived"].append({"team_id": tid, "player_id": _player_id(p), **res})
                        moved = True
                        break
                if not moved:
                    break

        # 0) Roster limit trim (NHL 23-man cap)
        for _ in range(10):
            if len(_active_roster(team)) <= 23:
                break
            candidates = sorted(
                [p for p in _active_roster(team) if not _locked(p)],
                key=lambda p: (_player_ovr(p), -player_cap_hit_millions(p)),
            )
            moved = False
            # First pass spares 80+ players; if every extra body is that good, the
            # weakest one still has to go or the club opens the season at 24-25.
            for ovr_guard in (80.0, 999.0):
                for p in candidates:
                    if is_waiver_exempt(p, team, league):
                        res = bury_player_contract(team, p, league, skip_waiver_check=True)
                        if res.get("ok"):
                            report["exempt_sent_down"].append({"team_id": tid, "player_id": _player_id(p), **res})
                            moved = True
                            break
                    if _player_ovr(p) >= ovr_guard:
                        continue
                    res = expose_player_to_waivers(team, p, league, reason="roster_trim", season_year=season_year)
                    if res.get("ok"):
                        report["waived"].append({"team_id": tid, "player_id": _player_id(p), **res})
                        moved = True
                        break
                if moved:
                    break
            if not moved:
                break

        # 1) Exempt depth down without waivers
        for _ in range(8):
            if not _needs_relief():
                break
            candidates = sorted(
                [p for p in _active_roster(team) if not _locked(p)],
                key=lambda p: (_player_ovr(p), -player_cap_hit_millions(p)),
            )
            moved = False
            for p in candidates:
                if not is_waiver_exempt(p, team, league):
                    continue
                res = bury_player_contract(team, p, league, skip_waiver_check=True)
                if res.get("ok"):
                    report["exempt_sent_down"].append({"team_id": tid, "player_id": _player_id(p), **res})
                    moved = True
                    break
            if not moved:
                break

        cap_pressure = _cap_over_m() >= 0.01
        if cap_pressure:
            _waive_veterans(max_rounds=4, cap_pressure=True)

        # 2) Bury replacement-level players (cleared or exempt-only already handled)
        for _ in range(6):
            if not _needs_relief():
                break
            candidates = sorted(
                [p for p in _active_roster(team) if not _locked(p)],
                key=lambda p: (_player_ovr(p), -player_cap_hit_millions(p)),
            )
            moved = False
            for p in candidates:
                if is_waiver_required_for_assignment(p, "nhl", "minors", league):
                    continue
                if player_cap_hit_millions(p) <= LEAGUE_MINIMUM_AAV_M + 0.05:
                    continue
                res = bury_player_contract(team, p, league, skip_waiver_check=True)
                if res.get("ok"):
                    report["buried"].append({"team_id": tid, "player_id": _player_id(p), **res})
                    moved = True
                    break
            if not moved:
                break

        # 3) Waive veterans if still over cap / roster
        _waive_veterans(max_rounds=4, cap_pressure=cap_pressure)

    claim_pass = run_waiver_claim_pass(league, sim, season_year=season_year, user_team_id=user_tid)
    report["claims"] = claim_pass.get("claims") or []

    clear_pass = resolve_cleared_waivers(league, sim, season_year=season_year)
    report["cleared"] = clear_pass.get("cleared") or []
    report["buried"].extend(clear_pass.get("buried_after_clear") or [])

    if include_buyouts:
        buyout_pass = run_cpu_buyout_pass(session)
        report["buyouts"] = buyout_pass.get("buyouts") or []
        still_over = any(
            get_team_cap_snapshot_full(t, league, sim, season_year=season_year)["usable_cap_space_m"] < -0.01
            for t in teams
        )
        if still_over:
            extra = run_cpu_buyout_pass(session, max_buyouts=12)
            report["buyouts"].extend(extra.get("buyouts") or [])

    for team in teams:
        sync_team_cap_fields(team, league, sim, season_year=season_year)

    if cap_casualty_trades:
        cap_pass = run_cpu_cap_casualty_trade_pass(session)
        report["cap_casualty_trades"] = cap_pass.get("cap_casualty_trades") or []

    for team in teams:
        sync_team_cap_fields(team, league, sim, season_year=season_year)

    return report


# ---------------------------------------------------------------------------
# Offer evaluation
# ---------------------------------------------------------------------------

def _logistic(x: float) -> float:
    """Numerically safe logistic squashing to (0,1)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _smoothstep(x: float) -> float:
    t = max(0.0, min(1.0, float(x)))
    return t * t * (3.0 - 2.0 * t)


def _offer_protection_tier(ntc_mode: str, nmc: bool) -> int:
    """Monotonic protection value: None < M-NTC < NTC < NMC."""
    if nmc:
        return 3
    mode = str(ntc_mode or "NONE").upper()
    if mode == "FULL":
        return 2
    if mode == "MODIFIED":
        return 1
    return 0


def _preferred_protection_tier(preferred_clause: str) -> int:
    pref = str(preferred_clause or "None").upper().replace("_", "-")
    if pref in ("NMC",):
        return 3
    if pref in ("NTC", "FULL NTC"):
        return 2
    if pref in ("M-NTC", "MNTC", "MODIFIED", "MODIFIED NTC"):
        return 1
    return 0


# Share of a full no-move clause. A modified list is partial, a full no-trade
# is most of the control, and a no-move is the whole thing.
_CLAUSE_TIER_WEIGHT = (0.0, 0.40, 0.70, 1.0)


def _clause_interest_component(
    preferred_clause: str,
    ntc_mode: str,
    nmc: bool,
    security: float,
) -> Tuple[float, str]:
    """Interest points from trade protection. NMC > NTC > M-NTC > none.

    The number is the meter movement itself. A player who does not care treats
    a clause as a sweetener. A player who wants control, or whose personality
    is built around security, moves by a wide margin when the clause changes.
    """
    offer_tier = _offer_protection_tier(ntc_mode, nmc)
    want_tier = _preferred_protection_tier(preferred_clause)
    sec = max(0.0, min(1.0, float(security or 0.5)))
    care = sec
    if want_tier > 0:
        # Naming a clause means it is a priority, even if security rolled average.
        care = max(care, 0.62 + 0.28 * (want_tier / 3.0))
    # Full no-move versus nothing: about 10 points if he is indifferent,
    # about 28 if control is the point of the deal.
    span = 10.0 + 18.0 * care
    offered = _CLAUSE_TIER_WEIGHT[offer_tier] * span

    if want_tier <= 0:
        if offer_tier <= 0:
            return 0.0, "Clauses not a priority"
        return offered * 0.72, (
            "NMC is a sweetener"
            if offer_tier == 3
            else ("NTC is a sweetener" if offer_tier == 2 else "M-NTC is a sweetener")
        )

    wanted = _CLAUSE_TIER_WEIGHT[want_tier] * span
    labels = {1: "M-NTC matches demand", 2: "NTC matches demand", 3: "NMC matches demand"}
    if offered >= wanted - 1e-9:
        extra = offered - wanted
        note = labels.get(offer_tier, "Protection matches demand") if extra < 0.5 else "Protection exceeds ask"
        return wanted * 0.55 + extra * 0.40, note
    short = wanted - offered
    return wanted * 0.55 - short * 1.15, "Missing expected protection"


def _demand_context_multiplier(context: str) -> float:
    c = str(context or "").lower()
    if c == "ufa":
        return 1.05
    if c == "rfa":
        return 0.98
    return 1.0  # re_sign / offer — your own player, no open-market premium


def depth_market_tier(player: Any) -> str:
    """'' for real NHL players; 'fringe' / 'ahl' / 'echl' for depth and minor-league talent.

    Young high-ceiling prospects are never "depth": they bet on themselves.
    """
    try:
        ovr = float(_player_ovr(player))
        age = int(_player_age(player))
        pot = float(_player_potential(player))
    except Exception:
        return ""
    if age <= 22 and pot >= 80 and ovr >= 66:
        return ""
    if ovr < 64:
        return "echl"
    if ovr < 72:
        return "ahl"
    if ovr < 74 and age >= 25:
        return "fringe"
    return ""


def _depth_flex_roll(player: Any, league: Any, tag: str, share: float) -> Tuple[bool, random.Random]:
    """Stable per player and season: is this depth player one of the majority who takes the minimum?"""
    try:
        sy = int(_get(league, "season_year", 0) or 0) if league is not None else 0
    except (TypeError, ValueError):
        sy = 0
    rng = random.Random(_stable_seed((tag, _player_id(player), sy)) & 0xFFFFFFFF)
    return rng.random() < share, rng


#: Share of depth / minor-league players who take the league minimum (NHL) and an AHL
#: minimum deal without haggling. The rest ask a little more.
DEPTH_MIN_TAKER_SHARE = 0.72
MINOR_MIN_TAKER_SHARE = 0.75


def compute_player_demand(
    player: Any,
    team: Any,
    league: Any = None,
    *,
    context: str = "ufa",
    days_on_market: int = 0,
    offer_count: int = 0,
) -> Dict[str, Any]:
    """Value 2 of the five-value model: player demand = league market value
    adjusted ONCE by team leverage, market context, and hidden personality.

    Team importance / peer-gap are applied here and nowhere else (item 2), so a
    star is not charged a premium on top of an already-inflated baseline.
    ``days_on_market`` / ``offer_count`` apply bounded cold-market flexibility so
    unsigned players do not hold identical July asks into September.
    """
    market = compute_market_value(player, league)
    importance = compute_team_importance_score(player, team) if team is not None else 0.5
    gap = compute_peer_gap_score(player, team) if team is not None else 0.0
    prof = _player_negotiation_profile(player)

    # Leverage is modest: being your best player is a reason to pay market, not
    # 30% over it (a 33-year-old was asking 1.32x market).
    leverage = 1.0 + 0.06 * importance + 0.012 * min(gap, 10.0)
    want = market * leverage * _demand_context_multiplier(context)
    # Bet-on-self players push AAV up; security-minded shade it down for term.
    want *= 1.0 + 0.05 * (prof["gamble_pref"] - prof["security_pref"] * 0.6)
    # Loyalty shades the ask itself: a player who wants to stay prices at the
    # market middle. A player who does not asks a real premium.
    loyalty_now = float(prof.get("loyalty") or 0.5)
    if loyalty_now >= 0.62:
        want *= 0.98
    elif loyalty_now <= 0.38:
        want *= 1.08
    ovr = _player_ovr(player)
    # Replacement-level depth has no leverage: he signs for about his market
    # number (league minimum), not +5% open-market and +8% attitude on top.
    if ovr < 74:
        want = min(want, market * 1.03)
    # Open-market steals: every summer a few useful players are overlooked and
    # take well under value (late to market, wants a fresh start, agent misread
    # the room). Stable per player and season so the ask does not flicker.
    market_steal = False
    if str(context or "").lower() in ("ufa", "free_agency", "free_agent", "fa", "") and ovr >= 72:
        try:
            _sy = int(_get(league, "season_year", 0) or 0) if league is not None else 0
        except (TypeError, ValueError):
            _sy = 0
        _srng = random.Random(_stable_seed(("fa_steal", _player_id(player), _sy)) & 0xFFFFFFFF)
        if _srng.random() < 0.14:
            market_steal = True
            want *= 0.55 + 0.25 * _srng.random()
    want = max(LEAGUE_MINIMUM_AAV_M, round(want, 3))

    age = _player_age(player)
    pot = _player_potential(player)
    term_rng = random.Random(_stable_seed(("term", _player_id(player))) & 0xFFFFFFFF)
    base_years = _term_for_profile(ovr, age, pot, importance, term_rng)
    yr_shift = int(round(prof["security_pref"] * 1.5 - prof["gamble_pref"] * 1.5))
    want_years = max(1, min(cba_max_term(league, own_team=context not in ("ufa", "free_agent", "fa")), base_years + yr_shift))

    # Minimum he will actually sign for — loyal / patient players flex lower.
    # Solid NHL depth (not stars) accept more below-market AAV so prove-it /
    # short-money deals can close instead of endless counters.
    floor_ratio = 0.90 - 0.06 * prof["loyalty"]
    if ovr < 76:
        floor_ratio = min(floor_ratio, 0.78 - 0.06 * prof["loyalty"])
    elif ovr < 84:
        floor_ratio = min(floor_ratio, 0.84 - 0.07 * prof["loyalty"])
    min_acceptable = max(LEAGUE_MINIMUM_AAV_M, round(want * floor_ratio, 3))

    days = max(0, int(days_on_market or 0))
    offers = max(0, int(offer_count or 0))
    ctx_lower = str(context or "").lower()
    # Cold-market decay for UFAs; RFAs soften slower (no open bidding war).
    decay_start = 5 if ovr < 84 else 8
    is_ufa_ctx = ctx_lower in ("ufa", "free_agency", "")
    is_rfa_ctx = ctx_lower == "rfa"
    if days >= decay_start and is_ufa_ctx:
        # Cold-market floor drop: fringe → near min; elite floors stay elevated.
        if ovr < 70:
            decay = 0.88 if offers == 0 else 0.94
            floor_m = LEAGUE_MINIMUM_AAV_M
        elif ovr < 76:
            decay = 0.90 if offers == 0 else 0.95
            floor_m = LEAGUE_MINIMUM_AAV_M
        elif ovr < 82:
            decay = 0.92 if offers == 0 else 0.955
            floor_m = max(LEAGUE_MINIMUM_AAV_M, market * 0.58)
        elif ovr < 88:
            decay = 0.95 if offers == 0 else 0.97
            floor_m = max(LEAGUE_MINIMUM_AAV_M, market * 0.72)
        else:
            decay = 0.97 if offers == 0 else 0.985
            floor_m = max(LEAGUE_MINIMUM_AAV_M, market * 0.80)
        want = max(floor_m, round(want * decay, 3))
        min_acceptable = max(floor_m, round(min_acceptable * decay, 3))
        if days >= 20 and ovr < 82:
            want_years = min(want_years, 2 if ovr < 76 else 3)
        if days >= 25 and ovr >= 86 and offers <= 1:
            want_years = min(want_years, 4)
            want = max(floor_m, round(want * 0.97, 3))
            min_acceptable = max(floor_m, round(min_acceptable * 0.96, 3))

    # RFAs exempt from full UFA decay — compensation rights limit bidding pressure.
    # Apply 0.5× UFA decay rate starting day 10 unsigned.
    if is_rfa_ctx and days >= 10:
        rfa_decay = 0.985 if offers == 0 else 0.992
        if ovr < 76:
            rfa_decay = 0.97 if offers == 0 else 0.98
        elif ovr < 82:
            rfa_decay = 0.978 if offers == 0 else 0.985
        # Half-strength vs UFA path
        blend = 1.0 - (1.0 - rfa_decay) * 0.5
        floor_m = max(LEAGUE_MINIMUM_AAV_M, market * (0.65 if ovr < 76 else 0.72))
        want = max(floor_m, round(want * blend, 3))
        min_acceptable = max(floor_m, round(min_acceptable * blend, 3))

    # Meetings: an agreed hometown discount / agent framing reprices the ask for this club.
    try:
        from services.negotiation_meetings import demand_multiplier

        _mm = demand_multiplier(player, team, context)
        if abs(_mm - 1.0) > 1e-6:
            want = max(LEAGUE_MINIMUM_AAV_M, round(want * _mm, 3))
            min_acceptable = max(LEAGUE_MINIMUM_AAV_M, round(min_acceptable * _mm, 3))
        from services.negotiation_meetings import demand_discount_m

        _disc = float(demand_discount_m(player, team, context) or 0.0)
        if _disc > 0:
            want = max(LEAGUE_MINIMUM_AAV_M, round(want - _disc, 3))
            min_acceptable = max(LEAGUE_MINIMUM_AAV_M, round(min(min_acceptable, want * 0.94), 3))
        if abs(_mm - 1.0) > 1e-6 or _disc > 0:
            try:
                cap_ul = float(_league_salary_cap_upper_limit(league) or MARKET_VALUE_CAP_ANCHOR_M)
            except Exception:
                cap_ul = MARKET_VALUE_CAP_ANCHOR_M
            salary_ceiling = round(max_salary_share_of_cap(league) * max(MARKET_VALUE_CAP_ANCHOR_M, cap_ul), 3)
            from services.negotiation_meetings import league_ask_multiplier

            # The floor stops talks from gutting an ask; a league-wide pay cut moves it too.
            discount_floor = max(LEAGUE_MINIMUM_AAV_M, round(float(market) * 0.55 * min(1.0, league_ask_multiplier()), 3))
            want = min(salary_ceiling, max(discount_floor, want))
            min_acceptable = min(want, max(LEAGUE_MINIMUM_AAV_M, min_acceptable))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        from app.sim_engine.progression.transcendent_gravity import is_transcendent

        if not is_transcendent(player):
            want = min(want, top_salary_m(player, league))
            min_acceptable = min(want, min_acceptable)
        if is_transcendent(player):
            # No hometown discount, no cold market, no "steal." The max, for the max term.
            try:
                cap_ul = float(_league_salary_cap_upper_limit(league) or MARKET_VALUE_CAP_ANCHOR_M)
            except Exception:
                cap_ul = MARKET_VALUE_CAP_ANCHOR_M
            ceiling = round(max_salary_share_of_cap(league) * max(MARKET_VALUE_CAP_ANCHOR_M, cap_ul), 3)
            market = ceiling
            want = ceiling
            min_acceptable = ceiling
            want_years = cba_max_term(league, own_team=str(context or "").lower() not in ("ufa", "free_agent", "fa"))
            market_steal = False
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # The ask can never sit under the CBA minimum for the season the deal is booked
    # in (the constant is the 2026 $0.85M; 2028 is $0.95M), or the desk showed an ask
    # the contract check then refused ("Can't submit: league minimum").
    try:
        _lmin = float(league_minimum_aav(league))
    except Exception:
        _lmin = LEAGUE_MINIMUM_AAV_M
    # Depth / minor-league market: these players are looking for a job, not leverage.
    # Most take the minimum on a short deal; a few ask a little more or a second year.
    # (They were asking 3-4 years at 61 OVR and turning down 1-year minimum offers.)
    depth_tier = depth_market_tier(player)
    depth_flex = False
    if depth_tier and str(context or "").lower() not in ("bootstrap",):
        depth_flex, _drng = _depth_flex_roll(player, league, "depth_ask", DEPTH_MIN_TAKER_SHARE)
        if depth_flex:
            want = _lmin
            want_years = 1 if (age >= 27 or ovr < 66 or _drng.random() < 0.6) else 2
        else:
            want = min(float(want), round(_lmin * (1.02 + 0.06 * _drng.random()), 3))
            want_years = max(1, min(int(want_years), 2))
        min_acceptable = _lmin
    want = round(max(_lmin, float(want)), 3)
    min_acceptable = round(max(_lmin, min(float(min_acceptable), want)), 3)
    return {
        "depth_tier": depth_tier,
        "depth_flex": depth_flex,
        "market_value_m": market,
        "want_aav_m": want,
        "min_acceptable_aav_m": min_acceptable,
        "want_years": want_years,
        "importance": round(importance, 3),
        "peer_gap": round(gap, 2),
        "profile": prof,
        "days_on_market": days,
        "offer_count": offers,
        "market_steal": market_steal,
    }


def term_price_lean(player: Any, demand: Mapping[str, Any]) -> str:
    """Which way he leans on contract length: 'long', 'short' or 'flat' (depth on the minimum, max-money stars)."""
    want_years = max(1, int(demand.get("want_years") or 1))
    if demand.get("depth_tier"):
        return "flat"
    try:
        from app.sim_engine.progression.transcendent_gravity import is_transcendent

        if is_transcendent(player):
            return "flat"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if _player_age(player) >= 32:
        return "short"
    prof = demand.get("profile") or {}
    tilt = float(prof.get("security_pref") or 0.5) - float(prof.get("gamble_pref") or 0.5)
    if want_years >= 5:
        return "long"
    if want_years <= 2:
        return "short"
    return "long" if tilt >= 0 else "short"


def term_price_multiplier(player: Any, demand: Mapping[str, Any], years: int) -> float:
    """His price at this length, as a share of his price at the length he wants.

    Wants a long deal: every year you cut costs more, an extra year earns a small discount.
    Wants a short deal: every year you add costs more (you are buying seasons he could sell
    for more later), a shorter one is slightly cheaper.
    """
    lean = term_price_lean(player, demand)
    want_years = max(1, int(demand.get("want_years") or 1))
    gap = int(years) - want_years
    if lean == "flat" or gap == 0:
        return 1.0
    prof = demand.get("profile") or {}
    security = max(0.0, min(1.0, float(prof.get("security_pref") or 0.5)))
    gamble = max(0.0, min(1.0, float(prof.get("gamble_pref") or 0.5)))
    if lean == "long":
        if gap < 0:
            return 1.0 + min(0.30, -gap * (0.045 + 0.035 * security))
        return 1.0 - min(0.06, gap * (0.015 + 0.015 * security))
    if gap > 0:
        upside = max(0.0, min(12.0, _player_potential(player) - _player_ovr(player))) if _player_age(player) <= 26 else 0.0
        return 1.0 + min(0.45, gap * (0.035 + 0.035 * gamble + 0.003 * upside))
    return 1.0 - min(0.06, -gap * (0.02 + 0.02 * gamble))


def fa_preferred_clause(ovr: float, years: int, security: float, days_unsigned: int = 0) -> str:
    """Trade protection a player expects for this term. Stars / security-minded want clauses."""
    if days_unsigned >= 25 and ovr >= 88:
        # Late-market unsigned stars soften clause demands rather than stay unsigned forever.
        return "NTC" if years >= 5 and security >= 0.7 else "None"
    if years >= 5 and ovr >= 88 and security >= 0.45:
        return "NMC"
    if years >= 4 and ovr >= 84 and security >= 0.55:
        return "NTC"
    if years >= 5 and ovr >= 82 and security >= 0.75:
        return "NTC"
    if years >= 4 and 80 <= ovr < 88 and 0.40 <= security < 0.65:
        return "M-NTC"
    return "None"


def fa_board_terms(
    player: Any,
    team: Any,
    league: Any,
    *,
    board_ask_m: Optional[float] = None,
    days_on_market: int = 0,
) -> Dict[str, Any]:
    """The ask the FA board shows: the same AAV, term and clause the player judges offers by.

    The board used to show a separate projected ask, so offering the listed ask could
    still land at 20-40 interest. Asks are also held to the CBA (max salary, UFA term).
    """
    demand = compute_player_demand(player, team, league, context="ufa", days_on_market=int(days_on_market or 0))
    aav = float(board_ask_m or 0.0) or float(demand.get("want_aav_m") or 0.0)
    try:
        cap_ul = float(_league_salary_cap_upper_limit(league) or MARKET_VALUE_CAP_ANCHOR_M)
    except Exception:
        cap_ul = MARKET_VALUE_CAP_ANCHOR_M
    max_sal = round(max_salary_share_of_cap(league) * cap_ul, 3)
    aav = round(min(max(aav, league_minimum_aav(league)), max_sal), 3)
    years = max(1, min(int(demand.get("want_years") or 1), cba_max_term(league, own_team=False)))
    security = float((demand.get("profile") or {}).get("security_pref") or 0.5)
    clause = fa_preferred_clause(_player_ovr(player), years, security, int(days_on_market or 0))
    try:
        from app.sim_engine.progression.transcendent_gravity import is_transcendent

        if is_transcendent(player):
            clause = "NMC"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {"ask_aav_m": aav, "ask_years": years, "wants_clause": clause}


_CANADIAN_CITY_HINTS = ("toronto", "montreal", "montréal", "ottawa", "winnipeg", "edmonton", "calgary", "vancouver", "quebec", "québec")
_CANADIAN_NAME_HINTS = ("maple leaf", "canadien", "senator", "jets", "oiler", "flame", "canuck", "nordique")
_NO_STATE_TAX_CITIES = ("florida", "sunrise", "miami", "tampa", "dallas", "nashville", "vegas", "seattle", "houston")
_HIGH_TAX_CITIES = ("new york", "new jersey", "newark", "los angeles", "san jose", "anaheim", "boston", "minnesota", "st. paul")
_WARM_CITIES = ("florida", "sunrise", "tampa", "los angeles", "anaheim", "san jose", "vegas", "dallas", "arizona", "utah", "carolina", "raleigh", "nashville")
# Top-of-lineup and last-real-role slots per position bucket.
_ROLE_TOP_SLOTS = {"C": 2, "LW": 2, "RW": 2, "LD": 2, "RD": 2, "G": 1}
_ROLE_DEPTH_SLOTS = {"C": 4, "LW": 4, "RW": 4, "LD": 3, "RD": 3, "G": 2}


def _team_is_canadian(team: Any) -> bool:
    city = str(_get(team, "city", "") or "").lower()
    if any(h in city for h in _CANADIAN_CITY_HINTS):
        return True
    name = str(_get(team, "name", "") or "").lower()
    return any(h in name for h in _CANADIAN_NAME_HINTS)


def _player_is_canadian(player: Any) -> bool:
    ident = _get(player, "identity", None)
    bc = str(_get(ident, "birth_country", "") or _get(player, "birth_country", "") or _get(player, "nationality", "") or "")
    return bc.strip().upper() in ("CAN", "CA", "CANADA")


def _destination_roll(player: Any, key: str) -> float:
    digest = hashlib.sha1(f"dest|{key}|{_player_id(player)}".encode("utf-8", errors="ignore")).hexdigest()
    return int(digest[:8], 16) / float(0xFFFFFFFF)


def _team_on_paper(team: Any) -> float:
    """0..1 roster quality (top-18 skaters + starter), with the GM window as a nudge."""
    ovrs = sorted((_player_ovr(p) for p in _active_roster(team)), reverse=True)[:19]
    q = max(0.0, min(1.0, (sum(ovrs) / len(ovrs) - 70.0) / 16.0)) if ovrs else 0.5
    window = str(_get(team, "gm_window", "") or _get(team, "window", "") or "").lower()
    if "contend" in window or "win_now" in window:
        q += 0.08
    elif "rebuild" in window or "tank" in window:
        q -= 0.10
    return max(0.0, min(1.0, q))


def fan_fa_interest_points(fan: float) -> float:
    """Free-agent interest from a club's fan confidence (0-100).

    100 -> +40, 85 -> +27.5, 70 -> +15, 55 -> 0, 40 -> -10 (floor -10).
    """
    f = max(0.0, min(100.0, float(fan)))
    if f >= 70.0:
        return 15.0 + (f - 70.0) / 30.0 * 25.0
    if f >= 55.0:
        return (f - 55.0) / 15.0 * 15.0
    if f >= 40.0:
        return -(55.0 - f) / 15.0 * 10.0
    return -10.0


def player_destination_factors(
    player: Any,
    team: Any,
    league: Any = None,
    *,
    own_club: Optional[bool] = None,
) -> Dict[str, Any]:
    """Why a player does (or does not) want to sign in this city with this roster.

    Each factor is in interest points (the same 0-100 meter as offers). Preferences
    are stable per player: who likes the big-market spotlight, who will not play in
    a Canadian market, who wants to win now. Same inputs always give the same answer.
    """
    if player is None or team is None:
        return {"score": 0.0, "factors": [], "dealbreaker": False, "label": "Neutral", "summary": ""}
    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
    if own_club is None:
        own_club = any(
            p is player
            for attr in ("roster", "ahl_roster", "echl_roster")
            for p in list(_get(team, attr, None) or [])
        ) or (tid and tid == str(_get(player, "ufa_from_team_id", "") or _get(player, "previous_nhl_team_id", "") or "")) or any(
            # His RFA rights are held here (off the roster until he signs): talks with
            # the rights club are own-club talks. The re-sign desk said so, the offer
            # evaluator didn't, so his read of the city and the "price here" differed.
            isinstance(e, dict) and str(e.get("player_id") or "") == _player_id(player)
            for e in list(_get(team, "rfa_rights", None) or [])
        )
    age = _player_age(player)
    ovr = _player_ovr(player)
    market = _get(team, "market", None)
    size = str(_get(market, "market_size", "") or _get(team, "market_size", "") or "medium").lower()
    media = float(_get(market, "media_pressure", 0.55) or 0.55)
    tax = float(_get(market, "tax_advantage", 0.5) or 0.5)
    weather = float(_get(market, "weather_quality", 0.5) or 0.5)
    city_l = str(_get(team, "city", "") or "").lower()
    # The generated market profile is flat on taxes; the real split is no state
    # income tax (FL, TX, TN, NV, WA) vs. Canadian and high-tax US markets.
    if any(h in city_l for h in _NO_STATE_TAX_CITIES):
        tax = max(tax, 0.85)
    elif _team_is_canadian(team) or any(h in city_l for h in _HIGH_TAX_CITIES):
        tax = min(tax, 0.32)
    if any(h in city_l for h in _WARM_CITIES):
        weather = max(weather, 0.8)
    # He already lives there: the city matters less than for a newcomer.
    city_weight = 0.5 if own_club else 1.0
    factors: List[Dict[str, Any]] = []

    def _add(key: str, label: str, pts: float) -> None:
        pts = round(float(pts), 1)
        if abs(pts) < 0.5:
            return
        factors.append({"key": key, "label": label, "effect": pts, "tone": "good" if pts > 0 else "bad"})

    # Market size / media spotlight.
    spotlight = _destination_roll(player, "spotlight") * 2.0 - 1.0  # -1 quiet .. +1 loves the stage
    if size == "large" or media >= 0.7:
        if spotlight >= 0.25:
            _add("market", "Big market: he likes the spotlight", (2.0 + 4.0 * spotlight) * city_weight)
        elif spotlight <= -0.25:
            _add("market", "Big-market media pressure: he'd rather avoid it", (-2.0 + 5.0 * spotlight) * city_weight)
    elif size == "small":
        if spotlight >= 0.4:
            _add("market", "Small market: he wants a bigger stage", -3.0 * spotlight * city_weight)
        elif spotlight <= -0.25:
            _add("market", "Small market: he likes the quieter city", 3.0 * -spotlight * city_weight)

    # Canadian market.
    dealbreaker = False
    if _team_is_canadian(team):
        if _player_is_canadian(player):
            _add("canada", "Canadian: wants to play at home in Canada", 4.5 * city_weight)
        else:
            stance = _destination_roll(player, "canada")
            if stance < 0.18:
                dealbreaker = not own_club
                _add("canada", "Won't sign in a Canadian market (taxes, media fishbowl)", -11.0 * city_weight)
            elif stance < 0.40:
                _add("canada", "Wary of Canadian taxes and media", -4.0 * city_weight)

    # Hometown.
    ident = _get(player, "identity", None)
    birth_city = str(_get(ident, "birth_city", "") or "").strip().lower()
    team_city = str(_get(team, "city", "") or "").strip().lower()
    if birth_city and team_city and (birth_city in team_city or team_city in birth_city):
        _add("hometown", "Hometown team", 6.0)

    try:
        from services.agent_desk import pair_factor

        _pair_text, _pair_pts = pair_factor(player, team)
        if _pair_pts:
            _add("agent_pair", _pair_text, _pair_pts)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.the_room import pal_factor

        _pal_text, _pal_pts = pal_factor(player, team, bool(own_club))
        if _pal_pts:
            _add("friends", _pal_text, _pal_pts)
        from services.hockey_schools import pull

        _school_text, _school_pts = pull(player, team)
        if _school_pts:
            _add("school", _school_text, _school_pts)
        from services.games_abroad import pull as abroad_pull

        _abroad_text, _abroad_pts = abroad_pull(player, team)
        if _abroad_pts:
            _add("abroad", _abroad_text, _abroad_pts)
        from services.gm_desks_more import pull as visit_pull

        _visit_text, _visit_pts = visit_pull(player, team)
        if _visit_pts:
            _add("visit", _visit_text, _visit_pts)
        from services.house_rules import pull as house_pull

        _house_text, _house_pts = house_pull(player, team)
        if _house_pts:
            _add("house_rules", _house_text, _house_pts)
        from services.draft_rumours import pull as rumour_pull

        _lie_text, _lie_pts = rumour_pull(player, team)
        if _lie_pts:
            _add("rumour", _lie_text, _lie_pts)
        from services.allstar import pull as weekend_pull

        _show_text, _show_pts = weekend_pull(player, team)
        if _show_pts:
            _add("allstar", _show_text, _show_pts)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    bond = _get(player, "national_gm_bond", None)
    if isinstance(bond, dict) and str(bond.get("team_id") or "") == tid and tid:
        _add("national_gm", f"You took him to play for {bond.get('country')}", 5.0)
    arb = _get(player, "arb_scar", None)
    if isinstance(arb, dict) and str(arb.get("team_id") or "") == tid and tid:
        from services.arbitration_room import scar as _arb_scar

        _left = _arb_scar(player, season_year)
        if _left > 0:
            _add("arbitration", "He remembers what you said about him in arbitration", -1.6 * _left)

    # Fan base: players want to play in a building that's rocking. This is a big
    # lever on its own (kept out of the fit clamp below): +15 to +40 interest for a
    # club whose fans are loyal-to-electric, down to -10 when they've turned.
    fan_pts = 0.0
    try:
        from app.sim_engine.league.game_rules import team_fan_confidence

        fan = team_fan_confidence(team)
        fan_pts = fan_fa_interest_points(fan) * (0.5 if own_club else 1.0)
        if fan_pts >= 0.5:
            label = (
                "Electric fan base: sold-out, rocking building" if fan >= 85
                else "Loyal fans: great place to play" if fan >= 70
                else "Fans are behind the club"
            )
            factors.append({"key": "fans", "label": label, "effect": round(fan_pts, 1), "tone": "good"})
        elif fan_pts <= -0.5:
            label = "Restless fans, empty seats" if fan < 45 else "Lukewarm fan base"
            factors.append({"key": "fans", "label": label, "effect": round(fan_pts, 1), "tone": "bad"})
    except Exception:
        fan_pts = 0.0
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # The sweater and the letters: a brand players want to wear, a banner tradition,
    # and the captaincy (legacy_hall.apply_brand_week stamps _brand_fx weekly).
    try:
        bfx = _get(team, "_brand_fx", None) or {}
        if own_club and str(_get(player, "id", None) or _get(player,"player_id","")) in bfx.get("legacy_chasers", ()):
            _add("legacy", "Close to a franchise record here", 2.0)
        bp = float(bfx.get("fa_pts") or 0.0) * (0.4 if own_club else 1.0)
        if bp >= 0.5:
            _add("brand", "Iconic sweater and brand: he wants to wear it", bp)
        elif bp <= -0.5:
            _add("brand", "Tired, unloved brand", bp)
        tp = float(bfx.get("tradition_pts") or 0.0) * (0.5 if own_club else 1.0)
        if tp >= 0.5:
            _add("tradition", "Banners in the rafters: a winning tradition", tp)
        role = _get(player, "captaincy", None)
        if own_club and role == "C":
            _add("captaincy", "He wears the C here", 5.0)
        elif own_club and role == "A":
            _add("captaincy", "He wears an A here", 2.5)
        elif not own_club:
            if bfx.get("strong_leaders"):
                _add("leaders", "Respected leadership group in the room", 1.5)
            if bfx.get("captain_open") and age >= 27 and ovr >= 80:
                _add("captaincy", "The C is open there", 2.0)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        from services.club_building import fx as _room

        wing = _room(team, "wing", 0.0) * (0.5 if own_club else 1.0)
        if abs(wing) >= 0.7:
            _add("building", "First-class players' wing" if wing > 0 else "Dated dressing rooms and players' wing", wing)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        from services.player_poll import fa_points

        poll = fa_points(team) * (0.5 if own_club else 1.0)
        if abs(poll) >= 0.7:
            _add("poll", "The players voted this one of the best clubs to play for" if poll > 0 else "The players' poll warned him about this club", poll)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # Taxes and climate.
    tax_pts = (tax - 0.5) * (10.0 if age >= 27 else 6.0)
    clim_pts = (weather - 0.5) * 5.0
    if abs(tax_pts) + abs(clim_pts) >= 0.5:
        if tax_pts >= 0 and clim_pts >= 0:
            lbl = "City: good tax situation and climate"
        elif tax_pts < 0 and clim_pts < 0:
            lbl = "City: high taxes and rough winters"
        elif abs(tax_pts) >= abs(clim_pts):
            lbl = "City: tax situation" if tax_pts > 0 else "City: high taxes"
        else:
            lbl = "City: climate and lifestyle" if clim_pts > 0 else "City: rough winters"
        _add("city", lbl, (tax_pts + clim_pts) * city_weight)

    # Roster: can this team win?
    quality = _team_on_paper(team)
    win_now = 1.0 if age >= 31 else (0.75 if age >= 28 else 0.4)
    if _destination_roll(player, "ring") >= 0.7:
        win_now += 0.35
    roster_pts = (quality - 0.5) * 22.0 * win_now
    if roster_pts >= 0.5:
        _add("roster", "Roster can contend: he wants to win", roster_pts)
    elif roster_pts <= -0.5:
        _add("roster", "Weak or rebuilding roster", roster_pts)

    # Role: where he slots on the depth chart.
    if ovr >= 70:
        bucket = _position_bucket(player)
        better = sum(
            1 for p in _active_roster(team)
            if p is not player and _position_bucket(p) == bucket and _player_ovr(p) > ovr + 0.5
        )
        if better < _ROLE_TOP_SLOTS.get(bucket, 2):
            _add("role", "Top-of-lineup role available", 4.0 if ovr >= 80 else 2.5)
        elif better >= _ROLE_DEPTH_SLOTS.get(bucket, 4):
            _add("role", "Blocked on the depth chart: limited role", -6.0 if ovr >= 78 else -3.5)

    # Fans were +40 on top of a clamped fit and maxed every offer's fit bonus on
    # their own. They now count like any other factor (about -2.5 .. +10) and the
    # whole read shares one clamp, so contender / role / hometown / taxes matter.
    fan_eff = fan_pts * 0.25
    for f in factors:
        if f.get("key") == "fans":
            f["effect"] = round(fan_eff, 1)
    fit = sum(f["effect"] for f in factors if f.get("key") != "fans")
    score = max(-20.0, min(20.0, fit + fan_eff))
    factors.sort(key=lambda f: -abs(f["effect"]))
    if score >= 14:
        label = "Dying to play here"
    elif score >= 5:
        label = "Wants to sign here"
    elif score >= 1.5:
        label = "Likes the fit"
    elif score <= -8 or dealbreaker:
        label = "Doesn't want to sign here"
    elif score <= -2:
        label = "Cool on the fit"
    else:
        label = "Neutral"
    top = factors[0]["label"] if factors else ""
    return {
        "score": round(score, 1),
        "factors": factors,
        "dealbreaker": bool(dealbreaker),
        "label": label,
        "summary": top,
        "own_club": bool(own_club),
    }


def evaluate_contract_offer(
    player: Any,
    team: Any,
    offer: Dict[str, Any],
    league: Any = None,
    *,
    context: str = "ufa",
) -> Dict[str, Any]:
    """Value 4 of the five-value model: does the player LIKE this offer?

    Interest is continuous and weights salary, term, age fit, relationship/stay
    interest, NTC/NMC clauses, and signing bonus. Cap space is NOT part of interest.
    """
    aav_m = normalize_money_m(offer.get("aav_m") or offer.get("aav") or 0)
    years = max(1, int(offer.get("years") or offer.get("term") or 1))
    bonus_m = normalize_money_m(offer.get("signing_bonus_m") or offer.get("signing_bonus") or 0)
    cap_hit_m = compute_prorated_cap_hit_m(aav_m, years, bonus_m)
    ntc_mode = _offer_ntc_mode(offer)
    nmc = bool(offer.get("nmc"))
    ntc = ntc_mode in ("FULL", "MODIFIED") and not nmc
    age = _player_age(player)
    ovr = _player_ovr(player)

    demand = compute_player_demand(
        player,
        team,
        league,
        context=context,
        days_on_market=int(offer.get("days_on_market") or getattr(player, "days_on_market", 0) or 0),
        offer_count=int(offer.get("offer_count") or getattr(player, "fa_offer_count", 0) or 0),
    )
    want_aav = demand["want_aav_m"]
    want_years = demand["want_years"]
    min_acceptable = demand["min_acceptable_aav_m"]
    # Open market: the number on the FA board IS his ask (it already carries
    # days-on-market decay). Negotiating against a second, hidden number made the
    # board ask unsignable and kept the user out of the cold-market discount.
    if str(context or "").lower() in ("ufa", "free_agent", "fa", "free_agency"):
        try:
            _sess_b = offer.get("_franchise_session") or offer.get("_session")
            _book = getattr(_sess_b, "fa_market_book", None) if _sess_b is not None else None
            _ent = ((_book or {}).get("entries") or {}).get(_player_id(player)) if isinstance(_book, dict) else None
            _board = float((_ent or {}).get("ask_aav_m") or 0.0)
            if _board > 0 and want_aav > 0:
                _ratio = _board / want_aav
                want_aav = round(_board, 3)
                min_acceptable = max(LEAGUE_MINIMUM_AAV_M, round(min_acceptable * _ratio, 3))
                demand["want_aav_m"] = want_aav
                demand["min_acceptable_aav_m"] = min_acceptable
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        # A max-salary offer meets any ask; a max-term offer meets any term demand.
        try:
            _cap_ul = float(_league_salary_cap_upper_limit(league) or MARKET_VALUE_CAP_ANCHOR_M)
            _max_sal = min(round(max_salary_share_of_cap(league) * _cap_ul, 3), top_salary_m(player, league))
            if want_aav > _max_sal:
                min_acceptable = min(min_acceptable, _max_sal)
                want_aav = _max_sal
                demand["want_aav_m"] = want_aav
                demand["min_acceptable_aav_m"] = min_acceptable
            want_years = min(int(want_years), cba_max_term(league, own_team=False))
            demand["want_years"] = want_years
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    # The GM's own talks: his price moves with the length on the table.
    _sess_t = offer.get("_franchise_session") or offer.get("_session")
    _tid_t = str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")
    term_priced = bool(_sess_t is not None and _tid_t and _tid_t == str(getattr(_sess_t, "user_team_id", "") or ""))
    term_mult = 1.0
    term_lean = "flat"
    _price_cap = 0.0
    _price_floor = LEAGUE_MINIMUM_AAV_M
    if term_priced:
        term_lean = term_price_lean(player, demand)
        term_mult = term_price_multiplier(player, demand, years)
        _price_cap = max(top_salary_m(player, league), float(want_aav))
        _price_floor = float(league_minimum_aav(league))
        _was = float(want_aav)
        want_aav = round(max(_price_floor, min(_price_cap, _was * term_mult)), 3)
        term_mult = want_aav / _was if _was > 0 else 1.0
        min_acceptable = round(max(_price_floor, min(float(min_acceptable) * term_mult, want_aav)), 3)
    prof = demand["profile"]
    security = float(prof["security_pref"])
    gamble = float(prof["gamble_pref"])
    loyalty = float(prof["loyalty"])
    importance = float(demand.get("importance") or 0.5)
    offer_count = int(demand.get("offer_count") or 0)

    try:
        morale = float(getattr(player, "morale", None) or getattr(player, "happiness", 70) or 70)
    except Exception:
        morale = 70.0

    # Preferred protection: stars / security-minded want real clauses.
    days_unsigned = int(offer.get("days_on_market") or getattr(player, "days_on_market", 0) or 0)
    preferred_clause = fa_preferred_clause(ovr, years, security, days_unsigned)

    # --- Continuous interest (0..100) ---
    # Cap hit is the number on the offer sheet (AAV plus amortized bonus).
    # The meter moves with the dollars. On a multi-million deal, $100k is about
    # two points and a million is a real swing. Nothing snaps when the offer
    # crosses the accept line, the asking price, or a percent of the ask.
    money_m = cap_hit_m if cap_hit_m > 0 else aav_m
    r = aav_m / max(0.25, want_aav)
    # The bonus is not extra AAV. Interest moves on the salary, not the check up front.
    gap_m = aav_m - want_aav
    salary_scale_m = max(2.5, want_aav * 0.35)
    salary_component = 46.0 * math.tanh(gap_m / salary_scale_m)
    term_gap = years - want_years
    term_component = 7.0 * math.tanh(term_gap * (0.35 + 0.25 * security))
    fit_component = 0.0
    if age >= 32:
        fit_component -= max(0, years - 3) * (2.5 + 3.0 * (1.0 - security))
    if age <= 24 and years >= 4:
        fit_component += 6.0
    variance_component = max(-6.0, min(6.0, float(prof.get("variance") or 0.0) * 8.0))

    # Stay-interest / relationship — High/Med/Low on the board maps here.
    relationship_component = (
        (loyalty - 0.5) * 14.0
        + (morale - 55.0) * 0.18
        + (importance - 0.5) * 10.0
    )
    try:
        session = offer.get("_franchise_session") or offer.get("_session")
        pid = str(getattr(player, "id", "") or getattr(player, "player_id", "") or "")
        tid = str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")
        if session is not None and pid:
            from app.sim_engine.franchise.storyline_engine import _u_sync_player_entities

            entities = _u_sync_player_entities(session)
            entity = entities.get(pid) or {}
            life = entity.get("life") or {}
            city_attachment = float(life.get("city_attachment") or 40)
            home_owned = bool(life.get("home_owned"))
            user_tid = str(getattr(session, "user_team_id", "") or "")
            own_ctx = str(context or "").lower() not in ("ufa", "free_agent", "fa", "free_agency")
            # Roots in his current city only help the club he already plays for, and his
            # trust in the GM only counts in talks with the user's club.
            if own_ctx:
                relationship_component += (city_attachment - 50) * 0.08
                if home_owned:
                    relationship_component += 4.0
            if tid and tid == user_tid:
                gm_trust = float((entity.get("state") or {}).get("gm_trust", 55) or 55)
                relationship_component += (gm_trust - 55.0) * 0.15
            # GM meetings: what you told him ("you're a priority", "anchor below market")
            # carries into talks with YOUR club. Ledger values sit on a 55 baseline.
            if own_ctx and tid and tid == user_tid:
                gr = entity.get("gm_relationship") or {}
                goodwill = float(gr.get("negotiation_goodwill", 55) or 55) - 55.0
                loyal_rel = float(gr.get("loyalty", 55) or 55) - 55.0
                grievance = max(0.0, float(gr.get("grievance", 55) or 55) - 55.0)
                trust_rel = float(gr.get("trust", 55) or 55) - 55.0
                relationship_component += max(
                    -14.0,
                    min(14.0, goodwill * 0.55 + loyal_rel * 0.30 + trust_rel * 0.20 - grievance * 0.60),
                )
        if session is not None:
            # Recruiting pitch / agent meeting / agent trust (user club only).
            from services.negotiation_meetings import interest_adjustment

            relationship_component += interest_adjustment(session, player, team, context)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # City, market, Canada, roster and role. A bad fit costs interest and has to
    # be paid for; a good fit lets him take a bit less.
    try:
        destination = player_destination_factors(player, team, league)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        destination = {"score": 0.0, "factors": [], "dealbreaker": False, "label": "Neutral", "summary": ""}
    dest_score = float(destination.get("score") or 0.0)
    stay_interest = max(
        0.0,
        min(
            100.0,
            50.0 + (loyalty - 0.5) * 40.0 + (morale - 50.0) * 0.45 + importance * 20.0
            + (dest_score * 0.6 if destination.get("own_club") else 0.0),
        ),
    )
    if stay_interest >= 70:
        stay_label = "High"
    elif stay_interest < 45:
        stay_label = "Low"
    else:
        stay_label = "Medium"

    # At the asking price a player who wants to stay sits in the 70s, and one
    # who does not sits in the middle. Stay interest slides that anchor; it is
    # not a High/Medium/Low switch. Salary then moves off the anchor in millions.
    ask_anchor = max(40.0, min(80.0, 62.0 + (stay_interest - 50.0) * 0.40))
    loyalty_part = (
        (loyalty - 0.5) * 14.0
        + (morale - 55.0) * 0.18
        + (importance - 0.5) * 10.0
    )
    # GM meetings, recruiting pitches, agent trust, city ties and broken promises are
    # designed as direct interest points (interest_adjustment: -18..+24). They used to
    # be clipped to +-8, weighted 0.35 and squeezed under the +-6 "other" cap: +-2.8 at most.
    extra_relationship = max(-18.0, min(24.0, relationship_component - loyalty_part))

    clause_component, clause_note = _clause_interest_component(
        preferred_clause,
        ntc_mode,
        nmc,
        security,
    )

    # Signing bonus is a sweetener. It cannot close a multi-million AAV gap.
    bonus_component = 0.0
    total_value = max(aav_m * years, 0.25)
    bonus_share = bonus_m / total_value if bonus_m > 0 else 0.0
    if bonus_m > 0:
        bonus_component = min(4.0, 8.0 * bonus_share)
    elif gamble >= 0.6 and want_aav >= 4.0:
        bonus_component -= 1.5

    meta = getattr(player, "_franchise_assignment", None) or {}
    overseas_import = bool(meta.get("overseas")) or str(context or "").lower() == "overseas"
    import_component = 0.0
    if overseas_import:
        import_component -= 7.0
        if r >= 1.08:
            import_component += 5.0
        elif r >= 1.02:
            import_component += 2.5

    lr_penalty, _lr_block, lr_tags = locker_room_fa_penalty(player)
    if not str(context or "").lower() in ("ufa", "free_agent", "fa", "free_agency"):
        _lr_block = False  # CPU hard-block is for open-market pursuit, not your own player

    other = (
        term_component * 0.35
        + fit_component * 0.25
        + bonus_component * 0.40
        + variance_component * 0.20
        + import_component * 0.35
        - lr_penalty * 0.25
    )
    other = max(-6.0, min(6.0, other))
    # Clauses sit outside that cap. A no-move is worth real interest on its own,
    # and withholding one he asked for is a hole in the offer, not a 2-point nudge.
    interest = (
        ask_anchor + salary_component + other + clause_component
        + extra_relationship * 0.75
        + dest_score * (0.5 if destination.get("own_club") else 1.0)
    )
    # Signing-bonus demand is a lever, not a wall: a shortfall costs interest,
    # and a clear salary overpay buys some of it back.
    bonus_short = False
    _short_m = float(offer.get("_bonus_shortfall_m") or 0.0)
    _dem_m = float(offer.get("_bonus_demand_m") or 0.0)
    if _short_m > 0 and _dem_m > 0:
        _frac = min(1.0, _short_m / _dem_m)
        _buyback = max(0.0, min(1.0, gap_m / max(0.5, want_aav * 0.15)))
        interest -= 9.0 * _frac * (1.0 - 0.7 * _buyback)
        bonus_short = _frac >= 0.5 and _buyback < 0.5
    # Raw score; the 0..100 meter is a soft cap applied once at the end.
    interest = max(0.0, min(130.0, interest))

    # Bonus / loyalty flexes the cash floor so AAV can sit under market want.
    effective_min = min_acceptable
    if bonus_share >= 0.12:
        effective_min = max(
            LEAGUE_MINIMUM_AAV_M,
            round(min_acceptable * 0.97, 3),
        )
    elif stay_interest >= 70 and (ntc or nmc or bonus_m > 0):
        effective_min = max(
            LEAGUE_MINIMUM_AAV_M,
            round(min_acceptable * (0.94 - 0.03 * loyalty), 3),
        )

    meets_floor = max(aav_m, money_m) >= effective_min
    # Depth players soften as the offer approaches their ask. The bump is earned
    # across roughly a million and a half, so $100k cannot dump several points.
    if ovr < 84:
        depth_span = max(1.5, want_aav * 0.60)
        interest = min(130.0, interest + 8.0 * _smoothstep(0.5 + gap_m / depth_span))
    if ovr < 84 and r >= 0.82 and interest >= 50.0:
        near_market = _smoothstep((r - 0.80) / 0.10)
        if not meets_floor and near_market >= 0.35:
            meets_floor = True
    # Fringe / depth free agents (AHL-calibre and below) don't play hard to get: any real
    # NHL contract near their ask is a win for them, and an extra year is a bonus.
    if ovr < 74 and str(context or "").lower() in ("ufa", "free_agent", "fa", ""):
        fringe = max(0.0, min(1.0, (74.0 - ovr) / 14.0))
        if aav_m >= LEAGUE_MINIMUM_AAV_M * 0.999:
            # Same bump as the old 85% wall, spread across a couple of million
            # instead of landing all at once on the $100k that crosses 85%.
            span = max(2.5, want_aav * 0.80)
            ramp = _smoothstep(0.35 + (aav_m - want_aav * 0.75) / span)
            bump = (16.0 + 22.0 * fringe + (3.0 if term_gap > 0 else 0.0)) * ramp
            interest = min(130.0, interest + bump)
            if r >= 0.85:
                meets_floor = True
    if ovr < 76:
        accept_cut = 52.0
    elif ovr < 83:
        accept_cut = 54.0
    elif ovr < 87:
        accept_cut = 57.0
    else:
        accept_cut = 60.0
    # Late-market stars soften threshold so cap-strapped summers still move.
    if ovr >= 87 and days_unsigned >= 10:
        accept_cut -= min(10.0, 2.0 + (days_unsigned - 9) * 0.45)
    if ovr >= 88 and days_unsigned >= 22 and offer_count <= 2:
        accept_cut -= 3.0
    accept_cut = max(48.0, accept_cut)
    accepted = interest >= accept_cut and meets_floor
    close_band = _close_band_m(want_aav)
    # A player who doesn't want to stay still signs inside the close band.
    # A dollar under the ask used to end the talks.
    if accepted and stay_label == "Low" and gap_m < -close_band:
        accepted = False
    # Money at the ask does not buy a one-year deal when he asked for four or five.
    # A real overpay (about 12% or $750k) can still shorten the term.
    term_short = years < max(1, want_years - 1)
    term_buyout = max(0.75, want_aav * 0.12)
    # His ask is his ask: meeting it (with acceptable term and the protection he
    # wants) gets a yes. Previously the at-ask anchor sat under the acceptance bar
    # and a +$750K rule rejected offers at, and even 20-40% over, the ask.
    _clause_ok = _offer_protection_tier(ntc_mode, nmc) >= _preferred_protection_tier(preferred_clause)
    _term_ok = years >= max(1, want_years - 1) and not (age >= 32 and years > want_years + 2)
    if term_priced and years < want_years:
        # The shorter deal is already in his price: paying it settles the length.
        term_short = False
        _term_ok = True
    # A city he doesn't want costs a premium over his ask (about 1.2% per point,
    # 15%+ when he won't play in that market at all).
    fit_premium = max(0.0, -dest_score) * 0.012
    _days_mkt = int(offer.get("days_on_market") or getattr(player, "days_on_market", 0) or 0)
    _hard_no = bool(destination.get("dealbreaker")) and not destination.get("own_club") and _days_mkt < 20
    if destination.get("dealbreaker"):
        # Early in the market a dealbreaker city needs a real premium (30%); after
        # three weeks unsigned it drops to 15%. Before, it was a flat no at any price:
        # $22.7M against a $9.8M ask was refused with "not coming off the ask".
        fit_premium = max(fit_premium, 0.30 if _hard_no else 0.15)
    fit_ask = want_aav * (1.0 + fit_premium)
    meets_ask = False
    # Does the city premium actually bind for this club? (Same tests as the rejections below.)
    _premium_binds = (not destination.get("own_club")) and (
        _hard_no or ((destination.get("dealbreaker") or dest_score <= -6.0) and ovr >= 74)
    )
    if _hard_no and aav_m >= fit_ask - 1e-6:
        _hard_no = False
    if _hard_no:
        accepted = False
    # Fringe players take any NHL job; real players hold out for the premium
    # when the fit is clearly bad.
    if (
        accepted
        and aav_m < fit_ask - close_band
        and not destination.get("own_club")
        and ovr >= 74
        and (destination.get("dealbreaker") or dest_score <= -6.0)
    ):
        accepted = False
    if (
        not _hard_no
        and aav_m >= fit_ask - close_band
        and _clause_ok
        and _term_ok
        and not bonus_short
        and not _lr_block
    ):
        # Meeting the ask (term and protection included) is a yes. The meter
        # stays on the salary curve — it does not snap up to the accept line.
        meets_floor = True
        accepted = True
        meets_ask = True
    if accepted and term_short and gap_m < term_buyout:
        accepted = False
    clause_missing = preferred_clause != "None" and not _clause_ok
    if accepted and clause_missing and gap_m < max(0.60, want_aav * 0.08):
        accepted = False
    meets_ask = bool(meets_ask and accepted)

    # Open market: he compares your offer with the best CPU bid on the board
    # (salary, term and fit), not just with his ask.
    market_rival: Optional[Dict[str, Any]] = None
    market_ratio: Optional[float] = None
    beat_aav: Optional[float] = None
    outbid = False
    _sess_mk = offer.get("_franchise_session") or offer.get("_session")
    _tid_mk = str(getattr(team, "team_id", "") or getattr(team, "id", "") or "")
    if (
        str(context or "").lower() in ("ufa", "free_agent", "fa", "free_agency")
        and _sess_mk is not None
        and _tid_mk
        and _tid_mk == str(getattr(_sess_mk, "user_team_id", "") or "")
    ):
        try:
            from services.fa_market_engine import user_fa_offer_standing

            standing = user_fa_offer_standing(_sess_mk, player, aav_m, years, league=league)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
            standing = None
        if standing and standing.get("rival"):
            market_rival = standing["rival"]
            market_ratio = float(standing.get("ratio") or 0.0)
            rival_aav = float(market_rival.get("aav_m") or 0.0)
            short_m = rival_aav - aav_m
            noise = _close_band_m(rival_aav or want_aav)
            if short_m > noise:
                interest -= min(16.0, ((short_m - noise) / max(0.4, rival_aav * 0.08)) * 10.0)
                # Clearly beaten: about 7% or $450k, whichever is more. $100k is not that.
                if short_m > max(0.45, rival_aav * 0.07):
                    accepted = False
                    outbid = True
                    beat_aav = standing.get("match_aav_m")
            elif short_m > 0:
                interest -= min(3.0, (short_m / max(0.05, noise)) * 2.0)
            else:
                interest += min(5.0, max(0.0, -short_m) / max(0.5, rival_aav * 0.1) * 4.0)
            interest = max(0.0, interest)

    hard_agent = False
    try:
        from app.sim_engine.franchise.player_agent_engine import (
            agent_deal_difficulty,
            ensure_player_agent,
        )

        _agent = ensure_player_agent(
            player, offer.get("_franchise_session") or offer.get("_session")
        )
        hard_agent = agent_deal_difficulty(_agent or {})[0] == "hard"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    ask_line = fit_ask if _premium_binds else want_aav

    # Soft ceiling: the meter climbs slowly past 70, so overpaying has diminishing
    # returns and a 100 is close to unreachable. Clause points are applied after
    # it, so a no-move still moves the number the player is looking at.
    interest -= clause_component
    if interest > 70.0:
        interest = 70.0 + 30.0 * math.tanh((interest - 70.0) / 40.0)
    interest = max(0.0, min(100.0, interest + clause_component))
    # Hard negotiators weigh the meter at 70 and the ask at 30. A hot reading
    # pulls them off the number; the ask still has a say, it just doesn't veto.
    ask_score = 100.0
    decision = float(interest)
    if hard_agent:
        money_fit = min(1.0, aav_m / max(0.25, float(ask_line)))
        term_fit = min(1.0, years / max(1, int(want_years)))
        clause_fit = 1.0 if _clause_ok else 0.0
        bonus_fit = 0.0 if bonus_short else 1.0
        ask_score = 100.0 * (
            0.55 * money_fit + 0.25 * term_fit + 0.12 * clause_fit + 0.08 * bonus_fit
        )
        decision = 0.70 * float(interest) + 0.30 * ask_score
        if decision >= 72.0 and not outbid and not _hard_no and not _lr_block:
            accepted = True
            meets_floor = True
            # A hot meter can pull a hard agent off the dollars, not off the stated
            # needs: the protection he named and a term he can live with still have to
            # be there (unless the money clearly pays for them, same rule as above).
            # Before, a 7-year/NMC ask signed at 5 years with no clause, "immediately".
            if term_short and gap_m < term_buyout:
                accepted = False
            if clause_missing and gap_m < max(0.60, want_aav * 0.08):
                accepted = False
    instant_accept = accepted and interest >= (80.0 if ovr < 84 else 88.0)
    if accepted and demand.get("depth_flex") and market_rival is None:
        # A depth player who wanted the minimum and got it signs on the spot.
        instant_accept = True
    if hard_agent and aav_m + 1e-6 < float(ask_line) and decision < 85.0:
        instant_accept = False
    if instant_accept and market_rival is not None and (market_ratio or 0.0) < 1.08:
        # A close race with another club: he takes a few days to weigh it.
        instant_accept = False

    if outbid and market_rival is not None:
        _rv_name = str(market_rival.get("team_abbrev") or market_rival.get("team_name") or "Another club")
        reason = (
            f"{_rv_name} has a better offer on the table "
            f"(${float(market_rival.get('aav_m') or 0):.2f}M × {int(market_rival.get('years') or 1)} yrs)"
            + (f" — you'd need about ${float(beat_aav):.2f}M at this term" if beat_aav else "")
        )
    elif accepted and instant_accept:
        reason = "Accepted immediately"
    elif accepted and str(context or "").lower() in ("re_sign", "extension", "rfa"):
        reason = "He'll take it home and talk to his family. No promises: answer in a day or two."
    elif accepted and market_rival is not None:
        reason = "Considering — weighing your offer against other clubs (not a sure thing)"
    elif accepted:
        reason = "Considering — he could still say no after thinking it over"
    elif bonus_short:
        reason = "Wants cash up front (signing bonus)"
    elif (
        not destination.get("own_club")
        and (destination.get("dealbreaker") or dest_score <= -6.0)
        and aav_m < fit_ask - close_band
    ):
        neg = [f for f in destination.get("factors") or [] if float(f.get("effect") or 0) < 0]
        reason = (
            f"{neg[0]['label']}: wants about {fit_premium * 100:.0f}% over his ask (${fit_ask:.2f}M) to sign here"
            if neg else f"Not sold on the fit: wants about ${fit_ask:.2f}M to sign here"
        )
    elif not meets_floor:
        reason = "Wants higher AAV"
    elif clause_missing:
        reason = f"Wants {preferred_clause} protection"
    elif years < want_years - 1:
        reason = "Wants more term"
    else:
        reason = "Wants more money"

    # Days until a non-instant accept resolves (1–5). Stronger interest = sooner.
    if accepted and not instant_accept:
        resolve_days = max(1, min(5, int(round((88.0 - interest) / 7.0)) + 1))
        if market_rival is not None:
            # Rival clubs get a chance to answer before he decides.
            resolve_days = max(2, resolve_days)
    else:
        resolve_days = 0

    counter_years = max(years, want_years)
    if age >= 32:
        # A veteran's own term rule rejects anything past want+2; never counter with it.
        counter_years = min(counter_years, want_years + 1)
    # He comes off the ask toward his floor. He holds the ask only when the
    # offer is an insult, or he already does not want to be here and you are short.
    lowball = aav_m < want_aav * 0.85 and (want_aav - aav_m) >= 0.25
    held_firm = bool(lowball or (stay_label == "Low" and loyalty <= 0.38 and gap_m < -0.15))
    room = max(0.0, want_aav - effective_min)
    budged = False
    if held_firm or room < 0.05:
        counter_base = want_aav
    else:
        flex = 0.04 + 0.035 * max(0.0, min(1.0, float(loyalty)))
        if stay_label == "High":
            flex += 0.02
        elif stay_label == "Medium":
            flex += 0.01
        move = min(room, max(0.10, want_aav * flex))
        counter_base = want_aav - move
        budged = move >= 0.05
    if not destination.get("own_club") and ovr >= 74 and (destination.get("dealbreaker") or dest_score <= -6.0):
        counter_base = max(counter_base, fit_ask)
        budged = False
        held_firm = aav_m < want_aav  # over his ask is not an insult, the city is the issue
    if hard_agent and not outbid and not _hard_no:
        # Same 70/30 reading: he closes that share of the gap from the ask
        # toward the offer, on dollars and on term.
        give = max(0.0, min(1.0, decision / 100.0))
        landing = max(float(effective_min), min(float(ask_line), float(aav_m)))
        counter_base = float(ask_line) - give * max(0.0, float(ask_line) - landing)
        if accepted and counter_base > aav_m:
            counter_base = float(aav_m)
        budged = float(ask_line) - counter_base >= 0.05
        held_firm = (not budged) and aav_m + 1e-6 < float(ask_line)
        if years < int(want_years):
            counter_years = int(round(years + (int(want_years) - years) * (1.0 - give)))
            counter_years = max(int(years), min(int(want_years), counter_years))
    counter_aav = round(max(effective_min, counter_base), 3)
    # Never counter above an offer that already meets his number (the old +2%
    # rule escalated forever: offer $2.54M vs a $2.12M ask -> counter $2.59M).
    if aav_m >= counter_aav:
        counter_aav = round(aav_m, 3)
    if beat_aav:
        counter_aav = round(max(counter_aav, float(beat_aav) + 0.05), 3)
        try:
            _cap_ul_b = float(_league_salary_cap_upper_limit(league) or MARKET_VALUE_CAP_ANCHOR_M)
            counter_aav = min(counter_aav, round(max_salary_share_of_cap(league) * _cap_ul_b, 3))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if not accepted and not outbid:
        # A no needs a number that differs from the one he just turned down. Meeting him on most of
        # the gap used to land on the offer itself: "his counter" repeated your own terms.
        short = float(ask_line) - float(aav_m)
        if short >= 0.05:
            counter_aav = round(max(counter_aav, float(aav_m) + max(0.05, 0.35 * short)), 3)
        elif int(counter_years) <= int(years) and not clause_missing and not bonus_short:
            counter_aav = round(max(counter_aav, float(aav_m) + max(0.05, 0.04 * float(aav_m))), 3)
    # The 4% nudge could carry a counter past the CBA maximum ($31.6M under a $140M cap).
    counter_aav = min(counter_aav, max(top_salary_m(player, league), min(float(aav_m), league_max_salary_m(league))))
    # A yes is the offer on the table. The counter cannot ask for more money
    # or more years than the deal he just accepted.
    if accepted:
        counter_aav = round(min(float(counter_aav), float(aav_m)), 3)
        counter_years = min(int(counter_years), int(years))
        budged = float(ask_line) - float(counter_aav) >= 0.05
        held_firm = False
    counter_nmc = bool(nmc or preferred_clause == "NMC")
    if counter_nmc:
        counter_ntc = False
        counter_ntc_mode = "NONE"
    elif preferred_clause == "M-NTC" or (ntc_mode == "MODIFIED" and preferred_clause not in ("NTC", "NMC")):
        counter_ntc = True
        counter_ntc_mode = "MODIFIED"
    elif preferred_clause == "NTC" or ntc_mode == "FULL":
        counter_ntc = True
        counter_ntc_mode = "FULL"
    else:
        counter_ntc = False
        counter_ntc_mode = "NONE"
    counter_bonus = 0.0
    if bonus_m <= 0 and gamble >= 0.55 and want_aav >= 3.5:
        counter_bonus = round(min(want_aav * 0.35, want_aav * years * 0.08), 3)

    projected: Optional[float] = None
    projected_next_season: Optional[float] = None
    cap_delta_m: Optional[float] = None
    in_season_cap = _phase_is_in_season(offer.get("_session") or offer.get("_franchise_session"))
    try:
        ctx_l = str(context or "").lower()
        snap = None
        if not in_season_cap and ctx_l not in ("re_sign", "extension", "rfa"):
            snap = offseason_books_snapshot(team, league)
        if snap is None:
            snap = get_team_cap_snapshot_full(team, league, count_expiring=in_season_cap)
        usable = float(snap["usable_cap_space_m"])
        old_hit = max(0.0, float(player_cap_hit_millions(player)))
        if ctx_l in ("re_sign", "extension", "rfa") and old_hit > 0:
            yrs_left = max(0, int(_contract_years_remaining(player)))
            # A July-1 flag means this year's snapshot already dropped his hit.
            # Subtracting it again makes next year look richer than it is, and
            # leaving every other expiring deal in the total makes it look broke.
            try:
                from app.sim_engine.economy.cap_engine import _is_pending_july1_expiry

                hit_counted = bool(in_season_cap) or not _is_pending_july1_expiry(player)
            except Exception:
                hit_counted = True
            counted_hit = old_hit if hit_counted else 0.0
            starts_later = _extension_starts_next_season(player, in_season=bool(in_season_cap))
            if starts_later:
                cap_delta_m = 0.0
            elif in_season_cap:
                cap_delta_m = max(0.0, cap_hit_m - counted_hit)
            else:
                cap_delta_m = 0.0 if yrs_left > 1 else max(0.0, cap_hit_m - counted_hit)
            projected = round(usable - cap_delta_m, 3)
            if starts_later or yrs_left <= 1:
                try:
                    from app.sim_engine.economy.cap_engine import pending_extension_cap_hit_millions

                    booked = pending_extension_cap_hit_millions(player) if yrs_left <= 1 else 0.0
                except Exception:
                    booked = 0.0
                projected_next_season = _next_season_space_after_offer(
                    snap,
                    offer_hit_m=cap_hit_m if yrs_left <= 1 else 0.0,
                    booked_hit_m=booked,
                )
        else:
            cap_delta_m = cap_hit_m
            projected = round(usable - cap_hit_m, 3)
    except Exception:
        projected = None
        projected_next_season = None
        cap_delta_m = None

    variance_raw = float(prof.get("variance") or 0.0)
    if hard_agent and budged:
        agent_mood = "Interest is outweighing the ask. He'll move."
    elif hard_agent and held_firm:
        agent_mood = "Interest isn't high enough to pull him off the ask."
    elif held_firm:
        agent_mood = "He's dug in. This offer upset him."
    elif budged:
        agent_mood = "He'll move off the ask."
    elif variance_raw >= 0.025:
        agent_mood = "Agent is firm on ask."
    elif variance_raw <= -0.025:
        agent_mood = "Agent seemed flexible."
    else:
        agent_mood = "Agent confidence unknown."

    risk_tags: List[str] = list(lr_tags)
    if compute_bad_contract_score(player, team) >= 0.3:
        risk_tags.append("Overpay risk")
    if years >= 5 and age >= 30:
        risk_tags.append("Term risk")
    if nmc:
        risk_tags.append("Full NMC")
    elif ntc_mode == "MODIFIED":
        risk_tags.append("M-NTC")
    elif ntc_mode == "FULL" or ntc:
        risk_tags.append("NTC")

    # His price at every length, so the room can print it on the year buttons.
    term_prices: List[Dict[str, Any]] = []
    if term_priced and term_mult > 0:
        _line = float(fit_ask if _premium_binds else want_aav) / term_mult
        for _y in range(1, cba_max_term(league, own_team=str(context or "").lower() not in ("ufa", "free_agent", "fa", "free_agency")) + 1):
            term_prices.append({
                "years": _y,
                "aav_m": round(max(_price_floor, min(max(_price_cap, float(fit_ask)), _line * term_price_multiplier(player, demand, _y))), 3),
                "ok": not (age >= 32 and _y > want_years + 2),
            })

    return {
        "accepted": bool(accepted),
        "term_prices": term_prices,
        "term_lean": term_lean,
        "meets_ask": bool(meets_ask and accepted and not outbid),
        "instant_accept": bool(instant_accept),
        "pending_decision": bool(accepted and not instant_accept),
        "resolve_days": int(resolve_days),
        "interest": round(interest, 1),
        "accept_cut": round(accept_cut, 1),
        "interest_range_low": round(max(0.0, interest - 5.0), 1),
        "interest_range_high": round(min(100.0, interest + 5.0), 1),
        "agent_mood": agent_mood,
        "stay_interest": round(stay_interest, 1),
        "stay_label": stay_label,
        "reason": reason,
        "aav_m": round(aav_m, 3),
        "cap_hit_m": round(cap_hit_m, 3),
        "signing_bonus_m": round(bonus_m, 3),
        "counter_offer": {
            "aav_m": counter_aav,
            "years": counter_years,
            "ntc": counter_ntc,
            "nmc": counter_nmc,
            "ntc_mode": counter_ntc_mode,
            "signing_bonus_m": counter_bonus,
            "cap_hit_m": compute_prorated_cap_hit_m(counter_aav, counter_years, counter_bonus),
        },
        "risk_tags": risk_tags,
        "projected_cap_after_m": projected,
        "projected_cap_space_next_season_m": projected_next_season,
        "cap_limit_basis": "current_season" if in_season_cap else "contract_start",
        "cap_delta_m": cap_delta_m,
        "agent_dialogue": _agent_offer_dialogue(
            player,
            gap_m=gap_m,
            stay_label=stay_label,
            years=years,
            want_years=want_years,
            accepted=bool(accepted),
            instant=bool(instant_accept),
            reason=reason,
            counter_aav=counter_aav,
            budged=budged,
            held_firm=held_firm,
        ),
        "market_value_m": demand["market_value_m"],
        "best_rival_offer": (
            {
                "team_id": market_rival.get("team_id"),
                "team_name": market_rival.get("team_name"),
                "team_abbrev": market_rival.get("team_abbrev"),
                "aav_m": market_rival.get("aav_m"),
                "years": market_rival.get("years"),
            }
            if market_rival is not None else None
        ),
        "outbid": bool(outbid),
        "match_aav_m": beat_aav,
        "want_aav_m": want_aav,
        "min_acceptable_aav_m": effective_min,
        "want_years": want_years,
        "preferred_clause": preferred_clause,
        "security_pref": round(security, 3),
        "clause_note": clause_note,
        "components": {
            "salary": round(salary_component, 1),
            "term": round(term_component, 1),
            "fit": round(fit_component, 1),
            "relationship": round(relationship_component, 1),
            "clauses": round(clause_component, 1),
            "signing_bonus": round(bonus_component, 1),
            "destination": round(dest_score, 1),
        },
        "destination_fit": destination,
        "interest_factors": list(destination.get("factors") or []),
        "fit_premium_pct": round(fit_premium * 100.0, 1),
        # His price for THIS club: the ask plus a city premium when it binds. The
        # negotiation room opens on this number so meeting it really is a yes.
        "team_ask_aav_m": round(fit_ask if _premium_binds else want_aav, 3),
        "team_premium_reason": (
            next((str(f.get("label")) for f in destination.get("factors") or [] if float(f.get("effect") or 0) < 0), "Not sold on the fit")
            if _premium_binds else ""
        ),
    }


# ---------------------------------------------------------------------------
# Team needs & CPU signing intelligence
# ---------------------------------------------------------------------------

CPU_POSITIONS = ("C", "LW", "RW", "LD", "RD", "G")
CPU_POSITION_MIN = {"C": 3, "LW": 3, "RW": 3, "LD": 3, "RD": 3, "G": 2}
CPU_POSITION_OVERLOAD = {"C": 5, "LW": 5, "RW": 5, "LD": 6, "RD": 6, "G": 3}
CPU_SIGN_MIN_FIT_SCORE = 0.38


def ovr_band(ovr: float) -> str:
    o = float(ovr)
    if o >= 90:
        return "90+"
    if o >= 85:
        return "85-89"
    if o >= 80:
        return "80-84"
    if o >= 75:
        return "75-79"
    if o >= 70:
        return "70-74"
    return "under-70"


def _position_bucket(player: Any) -> str:
    pos = _player_pos(player)
    if pos in CPU_POSITIONS:
        return pos
    if pos == "D":
        hand = str(
            _get(_get(player, "identity", None), "shoots", None)
            or _get(player, "shoots", "L")
            or "L"
        ).upper()
        return "LD" if hand == "L" else "RD"
    if pos in ("W",):
        return "LW"
    return "C"


def _team_position_snapshot(team: Any) -> Tuple[Dict[str, int], Dict[str, float], Dict[str, float]]:
    counts = {k: 0 for k in CPU_POSITIONS}
    quality_sum = {k: 0.0 for k in CPU_POSITIONS}
    best_ovr = {k: 0.0 for k in CPU_POSITIONS}

    for p in _active_roster(team):
        bucket = _position_bucket(p)
        ovr = _player_ovr(p)
        counts[bucket] = counts.get(bucket, 0) + 1
        quality_sum[bucket] = quality_sum.get(bucket, 0.0) + ovr
        best_ovr[bucket] = max(best_ovr.get(bucket, 0.0), ovr)

    avg_ovr = {k: quality_sum[k] / max(1, counts[k]) for k in CPU_POSITIONS}
    return counts, avg_ovr, best_ovr


def compute_priority_extension_reserve_m(
    team: Any,
    league: Any = None,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
) -> float:
    """Cap dollars reserved for impending core extensions / own RFAs before open-market spend.

    Purpose: prevent clubs from blowing future flexibility on marginal UFAs, then
    discovering they cannot afford their own stars. Bound so rebuilders and depth
    clubs do not hoard the entire cap for fringe expirings.
    """
    reserved = 0.0
    core_hits = 0
    for p in _all_rostered(team):
        yrs = _contract_years_remaining(p)
        if yrs != 1:
            continue
        ovr = _player_ovr(p)
        if ovr < 82:
            continue
        # Only true core / franchise priorities create hard reserves.
        if ovr < 86 and core_hits >= 2:
            continue
        fair = compute_market_value(p, league)
        # Reserve a discounted share — not the full ask — so the club can still
        # fill holes while protecting space for the re-sign.
        share = 0.85 if ovr >= 90 else (0.70 if ovr >= 86 else 0.45)
        reserved += fair * share
        core_hits += 1
        if core_hits >= 3:
            break

    # Qualified RFA rights that still need contracts.
    for entry in _ensure_rfa_rights_list(team):
        if entry.get("status") == "RELEASED":
            continue
        ovr = float(entry.get("overall") or 0)
        if ovr < 80:
            continue
        qo = float(entry.get("qualifying_offer_aav_m") or LEAGUE_MINIMUM_AAV_M)
        reserved += qo * (0.90 if ovr >= 86 else 0.55)

    snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
    usable = max(0.0, float(snap.get("usable_cap_space_m", 0) or 0))
    # Never reserve more than 45% of usable space or the club cannot function.
    return round(min(reserved, usable * 0.45), 3)


def get_team_competitive_window(
    team: Any,
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
) -> str:
    raw = str(_get(team, "gm_window", _get(team, "window", "")) or "").lower()
    aliases = {
        "contend": "contender",
        "contender": "contender",
        "win_now": "contender",
        "rebuild": "rebuilder",
        "rebuilder": "rebuilder",
        "tank": "rebuilder",
        "bubble": "bubble",
        "balanced": "bubble",
        "emerging": "bubble",
        "retool": "bubble",
        "declining": "rebuilder",
    }
    if raw in aliases:
        window = aliases[raw]
    else:
        roster = _active_roster(team)
        avg = sum(_player_ovr(p) for p in roster) / max(1, len(roster)) if roster else 75.0
        if avg >= 84.0:
            window = "contender"
        elif avg <= 76.0:
            window = "rebuilder"
        else:
            window = "bubble"

    snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
    # Real teams frequently sit with $1-2M of "tight but workable" room and still
    # chase free agents (they just can't overpay). A too-generous cap_strapped
    # trigger here previously mislabeled most of the league as broke every
    # summer, which — combined with cpu_signing_blocked's luxury gate — starved
    # the CPU free-agent market down to a handful of active clubs. Only flag a
    # team as genuinely cap_strapped once it's below roughly one league-minimum
    # contract of breathing room.
    if float(snap.get("usable_cap_space_m", 0)) < 1.0:
        return "cap_strapped"
    slots_used = int(snap.get("contract_slots_used", 0))
    slots_limit = int(snap.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT))
    if slots_limit - slots_used <= 2 and float(snap.get("usable_cap_space_m", 0)) < 3.0:
        return "cap_strapped"
    return window


def evaluate_team_position_needs(
    team: Any,
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
) -> Dict[str, Any]:
    global _SNAP_SCOPE, _SNAP_SCOPE_DEPTH
    _SNAP_SCOPE_DEPTH += 1
    if _SNAP_SCOPE is None:
        _SNAP_SCOPE = {}
    try:
        return _evaluate_team_position_needs_impl(team, league, sim, season_year=season_year)
    finally:
        _SNAP_SCOPE_DEPTH -= 1
        if _SNAP_SCOPE_DEPTH <= 0:
            _SNAP_SCOPE_DEPTH = 0
            _SNAP_SCOPE = None


def _evaluate_team_position_needs_impl(
    team: Any,
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
) -> Dict[str, Any]:
    counts, avg_ovr, best_ovr = _team_position_snapshot(team)
    need_score: Dict[str, float] = {}
    overload: Dict[str, bool] = {}
    signed_prospect_counts = {k: 0 for k in CPU_POSITIONS}

    for p in _get(team, "prospect_pool", None) or []:
        if not (_get(p, "contract", None) and _contract_years_remaining(p) > 0):
            continue
        bucket = _position_bucket(p)
        signed_prospect_counts[bucket] = signed_prospect_counts.get(bucket, 0) + 1

    for pos in CPU_POSITIONS:
        n = counts.get(pos, 0)
        min_t = CPU_POSITION_MIN[pos]
        over_t = CPU_POSITION_OVERLOAD[pos]
        overload[pos] = n >= over_t
        if pos == "G":
            avg_g = avg_ovr.get("G", 0.0)
            if n == 0:
                need_score[pos] = 0.95
            elif n == 1:
                need_score[pos] = 0.42 if avg_g < 78 else 0.18
            elif n >= 2:
                need_score[pos] = 0.04 if avg_g >= 76 else 0.22
        elif n < min_t:
            need_score[pos] = min(1.0, 0.45 + (min_t - n) * 0.22)
        elif n == min_t:
            avg = avg_ovr.get(pos, 0.0)
            need_score[pos] = 0.55 if avg < 76 else 0.35
        elif overload[pos]:
            need_score[pos] = 0.05
        else:
            need_score[pos] = max(0.08, 0.42 - (n - min_t) * 0.12)

        if signed_prospect_counts.get(pos, 0) >= 2 and need_score[pos] > 0.2:
            need_score[pos] = max(0.1, need_score[pos] - 0.15)

    primary_needs = sorted(CPU_POSITIONS, key=lambda p: (-need_score[p], counts.get(p, 0)))

    snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
    slots_used = int(snap.get("contract_slots_used", 0))
    slots_limit = int(snap.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT))
    usable = float(snap.get("usable_cap_space_m", 0))
    reserve = compute_priority_extension_reserve_m(
        team, league, sim, season_year=season_year
    )
    spendable = max(0.0, usable - reserve)

    return {
        "counts": counts,
        "avg_ovr": avg_ovr,
        "best_ovr": best_ovr,
        "need_score": need_score,
        "overload": overload,
        "primary_needs": primary_needs,
        "signed_prospect_counts": signed_prospect_counts,
        "window": get_team_competitive_window(team, league, sim, season_year=season_year),
        "cap_space_m": usable,
        "extension_reserve_m": reserve,
        "spendable_cap_space_m": spendable,
        "slots_remaining": max(0, slots_limit - slots_used + (
            _reclaimable_contract_slots(team) if slots_limit - slots_used < 6 else 0)),
        "roster_count": len(_active_roster(team)),
        "repl_ovr": _replacement_levels(team),
        "floor_gap_m": max(0.0, float(snap.get("lower_limit_m") or 0.0) - float(snap.get("floor_payroll_m") or snap.get("total_cap_hit_m") or 0.0)),
    }


_DRESSED = {"F": 12, "D": 6, "G": 2}


def _group_of(bucket: str) -> str:
    return "G" if bucket == "G" else "D" if bucket in ("LD", "RD") else "F"


def _replacement_levels(team: Any) -> Dict[str, float]:
    """Overall of the last player who dresses at each group (12th F, 6th D, 2nd G)."""
    groups: Dict[str, List[float]] = {"F": [], "D": [], "G": []}
    for p in _active_roster(team):
        groups[_group_of(_position_bucket(p))].append(_player_ovr(p))
    out = {}
    for g, n in _DRESSED.items():
        vals = sorted(groups[g], reverse=True)
        out[g] = vals[n - 1] if len(vals) >= n else 60.0
    return out


def compute_team_needs(team: Any) -> Dict[str, str]:
    """Legacy high/medium/low need labels — kept for contract office compatibility."""
    ctx = evaluate_team_position_needs(team, None)

    def level(pos: str) -> str:
        score = float(ctx["need_score"].get(pos, 0))
        if score >= 0.55:
            return "high"
        if score >= 0.30:
            return "medium"
        return "low"

    return {pos: level(pos) for pos in ("C", "LW", "RW", "LD", "RD", "G")}


def cpu_signing_blocked(
    team: Any,
    player: Any,
    ctx: Dict[str, Any],
    offer_aav: float,
) -> Optional[str]:
    pos = _position_bucket(player)
    ovr = _player_ovr(player)
    counts = ctx["counts"]
    best = ctx["best_ovr"].get(pos, 0.0)
    window = ctx["window"]
    need = float(ctx["need_score"].get(pos, 0))
    spendable = float(ctx.get("spendable_cap_space_m", ctx.get("cap_space_m", 0)) or 0)

    _lr_penalty, lr_block, _lr_tags = locker_room_fa_penalty(player)
    if lr_block:
        return "locker_room_cancer"

    # Better than somebody who dresses every night: a club signs him and sends the weakest
    # regular down, however many bodies it already has there.
    upgrade = ovr - float((ctx.get("repl_ovr") or {}).get(_group_of(pos)) or 99.0)
    room_for_one = int(ctx.get("roster_count") or 0) <= 25
    if ctx["overload"].get(pos) and ovr < best + 3.0 and ovr < 88 and not (upgrade >= 2.0 and room_for_one and (ovr >= 76 or need >= 0.28)):
        return "position_overload"
    if pos == "G" and counts.get("G", 0) >= 2 and ovr < 82 and not (upgrade >= 3.0 and room_for_one):
        return "goalie_overload"
    if pos == "G" and counts.get("G", 0) >= 3:
        return "goalie_overload_hard"
    # Replacement-level: never chase without a real hole.
    if ovr < 70 and need < 0.45:
        return "fringe_no_need"
    if ovr < 76 and need < 0.28 and ovr < best + 1.0:
        return "depth_no_upgrade"
    if window == "rebuilder" and _player_age(player) >= 33 and offer_aav >= 4.5 and ovr < 84:
        return "rebuilder_old_expensive"
    # Cap-strapped clubs still fill out a bottom-six/AHL taxi squad every summer —
    # only reject genuinely extravagant depth overpays, not a normal $1-1.5M
    # depth deal, or the whole strapped half of the league goes silent on FAs.
    if window == "cap_strapped" and offer_aav > LEAGUE_MINIMUM_AAV_M + 0.75 and ovr < 76:
        return "cap_strapped_luxury"
    if ctx["slots_remaining"] <= 3 and ovr < 72 and need < 0.35:
        return "slot_pressure_non_need"
    # Do not spend reserved extension money on marginal open-market adds.
    # Emergency holes (no goalie, severe need) may still use reserved dollars.
    if (
        ovr < 82
        and offer_aav > spendable + 1e-6
        and need < 0.55
        and not (pos == "G" and counts.get("G", 0) == 0)
    ):
        return "extension_reserve"
    return None


def score_free_agent_fit(
    team: Any,
    player: Any,
    ctx: Dict[str, Any],
    offer_aav: float,
    years: int,
    league: Any,
) -> Tuple[float, List[str]]:
    pos = _position_bucket(player)
    ovr = _player_ovr(player)
    age = _player_age(player)
    window = ctx["window"]
    need = float(ctx["need_score"].get(pos, 0))
    counts = ctx["counts"]
    best = ctx["best_ovr"].get(pos, 0.0)
    reasons: List[str] = []

    lr_penalty, lr_block, lr_tags = locker_room_fa_penalty(player)
    if lr_block:
        return 0.0, lr_tags + ["locker_room_veto"]
    if lr_penalty > 0:
        reasons.extend(lr_tags)

    score = 0.12 + (ovr / 99.0) * 0.28 + need * 0.42
    if lr_penalty > 0:
        score -= min(0.35, lr_penalty / 100.0)
    # Team identity: clubs chase free agents who fit how they play.
    try:
        _ident = getattr(team, "team_identity", None)
        if isinstance(_ident, dict) and not _ident.get("is_user"):
            from app.sim_engine.systems.team_identity import player_identity_fit

            _fit = player_identity_fit(_ident, player)
            score += 0.16 * (_fit - 0.5)
            if _fit >= 0.68:
                reasons.append("identity_fit")
            elif _fit <= 0.36:
                reasons.append("identity_mismatch")
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    if ovr >= best + 5:
        score += 0.14
        reasons.append("clear_upgrade")
    elif ovr >= best + 1:
        score += 0.06
        reasons.append("roster_upgrade")

    if ctx["overload"].get(pos):
        # Elite clear upgrades still move the needle — depth-chart congestion is not
        # a veto on a 90+ defenseman just because a club already carries five RD.
        if ovr >= 88 or ovr >= best + 4:
            score -= 0.08
            reasons.append("upgrade_despite_depth")
        else:
            score -= 0.50
            reasons.append("overload_penalty")
    elif counts.get(pos, 0) >= CPU_POSITION_OVERLOAD[pos] - 1 and ovr < best + 2:
        score -= 0.22
        reasons.append("near_overload")

    if pos == "G":
        if counts.get("G", 0) == 0:
            score += 0.28
            reasons.append("goalie_emergency")
        elif counts.get("G", 0) == 1 and need >= 0.35:
            score += 0.10
            reasons.append("backup_goalie_need")
        elif counts.get("G", 0) >= 2:
            score -= 0.55
            reasons.append("third_goalie_penalty")

    if window == "contender":
        if ovr >= 82 and need >= 0.35:
            score += 0.10
            reasons.append("contender_need_fit")
        if age > 34 and years > 2:
            score -= 0.18
            reasons.append("contender_term_risk")
        if ovr < 78 and need < 0.40:
            score -= 0.12
            reasons.append("contender_luxury_depth")
    elif window == "rebuilder":
        if age >= 32 and offer_aav >= 4.0:
            score -= 0.35
            reasons.append("rebuilder_vet_overpay")
        if age <= 27 and ovr >= 74:
            score += 0.08
            reasons.append("rebuilder_youth")
        if years > 3 and age >= 30:
            score -= 0.20
            reasons.append("rebuilder_long_term")
    elif window == "cap_strapped":
        if offer_aav > LEAGUE_MINIMUM_AAV_M + 0.05:
            score -= 0.25
            reasons.append("cap_strapped_cost")
        if need < 0.45:
            score -= 0.20
            reasons.append("cap_strapped_non_essential")
    else:
        if need >= 0.50:
            score += 0.08
            reasons.append("bubble_hole_fill")
        if years >= 5 and ovr < 82:
            score -= 0.15
            reasons.append("bubble_long_deal")

    fair = compute_fair_aav(player, team, league)
    if offer_aav > fair * 1.15 and ovr < 80:
        score -= 0.12
        reasons.append("overpay_depth")

    cap_after = float(ctx["cap_space_m"]) - offer_aav
    if cap_after < 0:
        score -= 0.40
        reasons.append("cap_negative")
    elif cap_after < 1.5 and need < 0.45:
        score -= 0.10
        reasons.append("cap_tight_non_need")

    return max(0.0, min(1.25, score)), reasons


def validate_post_fa_roster_shape(team: Any, league: Any, sim: Any = None) -> List[Dict[str, Any]]:
    """Return warning rows for suspicious post-FA roster shapes."""
    ctx = evaluate_team_position_needs(team, league, sim)
    issues: List[Dict[str, Any]] = []
    tid = str(_get(team, "team_id", "") or _get(team, "id", ""))

    counts = ctx["counts"]
    if counts.get("G", 0) >= 4:
        issues.append({"team_id": tid, "code": "goalie_overload", "counts": dict(counts)})
    for pos in ("C", "LW", "RW"):
        if counts.get(pos, 0) >= 7:
            issues.append({"team_id": tid, "code": f"{pos.lower()}_overload", "counts": dict(counts)})
    for pos in ("LD", "RD"):
        if counts.get(pos, 0) >= 6:
            issues.append({"team_id": tid, "code": f"{pos.lower()}_overload", "counts": dict(counts)})

    primary = ctx["primary_needs"][0] if ctx["primary_needs"] else "C"
    if float(ctx["need_score"].get(primary, 0)) >= 0.55 and counts.get(primary, 0) < CPU_POSITION_MIN[primary]:
        issues.append({"team_id": tid, "code": "unmet_primary_need", "position": primary, "counts": dict(counts)})

    low_ovr = sum(1 for p in _active_roster(team) if _player_ovr(p) < 70)
    if low_ovr >= 6 and ctx["window"] in ("contender", "bubble"):
        issues.append({"team_id": tid, "code": "too_many_fringe", "fringe_count": low_ovr})

    return issues


# ---------------------------------------------------------------------------
# Contract actions
# ---------------------------------------------------------------------------

def _validate_sign_cap_ahl(team: Any, cap_hit_m: float, league: Any, season_year: int) -> Dict[str, Any]:
    """Signing straight to the AHL: no NHL roster spot; only the bury residual hits the cap."""
    from app.sim_engine.economy.cap_engine import _session_books_snapshot_kwargs, nhl_bury_threshold_millions

    _bk = _session_books_snapshot_kwargs(league, False)
    snap = calculate_team_cap_snapshot(team, league=league, **_bk)
    _bury_year = int(str(_bk.get("season_label") or "").split("-")[0] or 0) or int(season_year or 0) or None
    needed = max(0.0, float(cap_hit_m) - float(nhl_bury_threshold_millions(_bury_year)))
    if float(snap.get("usableCapSpace", 0.0) or 0.0) + 1e-6 < needed:
        return {"ok": False, "reason": "Insufficient cap space even if assigned to the AHL", "snapshot": snap}
    return {"ok": True, "reason": "ok_ahl", "snapshot": snap, "assign_ahl": True}


def _extension_starts_next_season(player: Any, *, in_season: bool) -> bool:
    """A final-year extension keeps this year's cap hit. The new AAV starts next season."""
    if player is None:
        return False
    if _contract_years_remaining(player) < 1:
        return False
    try:
        from app.sim_engine.economy.cap_engine import _is_pending_july1_expiry

        if (not in_season) and _is_pending_july1_expiry(player):
            return False
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return True


def _next_season_space_after_offer(
    snap: Dict[str, Any],
    *,
    offer_hit_m: float,
    booked_hit_m: float = 0.0,
) -> Optional[float]:
    """Room next season after replacing one already-booked extension hit with this offer."""
    upper_next = float(
        snap.get("projected_next_year_upper_limit_m")
        or snap.get("upper_limit_m")
        or 0
    )
    if upper_next <= 0:
        upper_next = float(snap.get("upper_limit_m") or 88.0) * 1.03
    following = snap.get("following_season_active_cap_hit_m")
    if following is None:
        return None
    dead_next = (
        float(snap.get("buried_cap_hit_m") or 0)
        + float(snap.get("retained_salary_m") or 0)
        + float(snap.get("buyout_cap_hit_m") or 0)
        + float(snap.get("other_dead_cap_m") or 0)
    )
    next_active = max(0.0, float(following) - max(0.0, float(booked_hit_m)) + max(0.0, float(offer_hit_m)))
    return round(upper_next - (next_active + dead_next), 3)


def _validate_sign_cap(
    team: Any,
    aav_m: float,
    league: Any,
    *,
    player: Any = None,
    context: Optional[str] = None,
    in_season: bool = False,
) -> Dict[str, Any]:
    needed = max(0.0, float(aav_m))
    ctx = str(context or "").lower()
    on_team = False
    if player is not None and ctx in ("re_sign", "extension", "rfa"):
        pid = _player_id(player)
        on_team = bool(pid and pid in {_player_id(p) for p in _all_rostered(team)})
        if on_team and _extension_starts_next_season(player, in_season=bool(in_season)):
            # This year's payroll does not move. The extension has to fit next year,
            # after every other signed extension is already on the books.
            now = can_sign_player(
                team, 0.0, league=league, player=player, include_expiring=bool(in_season),
            )
            if not now.get("ok") and "roster" in str(now.get("reason") or "").lower():
                return now
            try:
                from app.sim_engine.economy.cap_engine import pending_extension_cap_hit_millions

                snap = get_team_cap_snapshot_full(team, league, count_expiring=bool(in_season))
                booked = pending_extension_cap_hit_millions(player) if _contract_years_remaining(player) <= 1 else 0.0
                space = _next_season_space_after_offer(snap, offer_hit_m=needed, booked_hit_m=booked)
            except Exception:
                space = None
            if space is not None and space < -0.05:
                return {
                    "ok": False,
                    "reason": (
                        f"That extension starts next season and would leave the club "
                        f"${abs(space):.2f}M over the cap"
                    ),
                    "snapshot": snap,
                }
            return {"ok": True, "reason": "ok", "snapshot": now.get("snapshot"), "next_season_space_m": space}
        if on_team:
            old_hit = max(0.0, float(player_cap_hit_millions(player)))
            try:
                from app.sim_engine.economy.cap_engine import _is_pending_july1_expiry

                hit_counted = bool(in_season) or not _is_pending_july1_expiry(player)
            except Exception:
                hit_counted = True
            if old_hit > 0 and hit_counted:
                needed = max(0.0, needed - old_hit)
    result = can_sign_player(
        team,
        needed,
        league=league,
        player=player,
        include_expiring=bool(in_season),
    )
    if not on_team and not in_season:
        snap = offseason_books_snapshot(team, league)
        if snap is not None:
            # No 23-man limit in the summer (only the 50-contract cap). The
            # compliance pipeline trims to 23 before opening night; refusing here
            # walked 80-OVR RFAs and stalled CPU free agency.
            if float(snap.get("usable_cap_space_m") or 0.0) < needed:
                return {"ok": False, "reason": "Insufficient usable cap space", "snapshot": snap.get("_raw")}
            return {"ok": True, "reason": "ok", "snapshot": snap.get("_raw")}
    return result


def _find_player_in_league(league: Any, player_id: str) -> Tuple[Optional[Any], Optional[Any]]:
    pid = str(player_id)
    for p in _get(league, "free_agents", None) or []:
        if _player_id(p) == pid:
            return p, None
    # Overseas/minor-league unsigned players are also part of the signable pool.
    for p in _get(league, "overseas_free_agents", None) or []:
        if _player_id(p) == pid:
            return p, None
    for team in _get(league, "teams", None) or []:
        for p in _all_rostered(team):
            if _player_id(p) == pid:
                return p, team
        # AHL / ECHL players (incl. ECHL players with no contract on file) and the
        # prospect pool: the re-sign desk lists them, so offers must find them.
        for attr in ("ahl_roster", "echl_roster", "prospect_pool"):
            for p in _get(team, attr, None) or []:
                if _player_id(p) == pid and not _get(p, "retired", False):
                    return p, team
        for r in _ensure_rfa_rights_list(team):
            if str(r.get("player_id", "")) == pid:
                player = resolve_rfa_player(r, league)
                if player is not None:
                    return player, team
    # Last resort: registry (covers RFA refs that lost their team list attachment).
    try:
        from services.draft_player_registry import get_player

        player = get_player(league, pid)
        if player is not None:
            return player, None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return None, None


def _remove_from_unsigned_pools(league: Any, player: Any) -> None:
    """Purge a newly-signed player from every unsigned pool so no duplicate copy survives.

    Covers the NHL free-agent pool, the overseas free-agent pool, and any external
    development-league team roster the player may have been assigned to. Also clears the
    overseas/free-agent assignment markers so the player is no longer treated as unsigned.
    """
    pid = _player_id(player)

    fa_pool = list(_get(league, "free_agents", None) or [])
    league.free_agents = [p for p in fa_pool if _player_id(p) != pid]

    overseas = list(_get(league, "overseas_free_agents", None) or [])
    if overseas:
        league.overseas_free_agents = [p for p in overseas if _player_id(p) != pid]

    for block in _get(league, "development_leagues", None) or []:
        if not isinstance(block, dict):
            continue
        for tm in block.get("teams") or []:
            players = tm.get("players")
            if isinstance(players, list) and any(_player_id(p) == pid for p in players):
                tm["players"] = [p for p in players if _player_id(p) != pid]

    meta = getattr(player, "_franchise_assignment", None)
    if isinstance(meta, dict):
        meta.pop("overseas", None)
        meta.pop("overseas_league", None)
        meta["level"] = "nhl_signed"


# ---------------------------------------------------------------------------
# Minor-league / tryout contracts (do not consume NHL 50-slot by default)
# ---------------------------------------------------------------------------

AHL_MIN_SALARY_M = 0.055
ECHL_MIN_SALARY_M = 0.025
PTO_DEFAULT_DAYS = 25


def build_ahl_contract(season_year: int, *, aav_m: float = 0.085, years: int = 1, echl_salary_m: float = 0.04) -> Dict[str, Any]:
    aav = max(AHL_MIN_SALARY_M, float(aav_m or AHL_MIN_SALARY_M))
    y = max(1, min(3, int(years or 1)))
    return normalize_contract_dict({
        "type": "AHL",
        "contract_type": "AHL",
        "years": y,
        "years_remaining": y,
        "aav_m": aav,
        "cap_hit_m": 0.0,  # No NHL cap hit
        "base_salary_m": aav,
        "salary_m": aav,
        "minor_salary_m": aav,
        "nhl_salary_by_year_m": [0.0] * y,
        "minor_salary_by_year_m": [aav] * y,
        "echl_salary_m": float(echl_salary_m or ECHL_MIN_SALARY_M),
        "two_way": False,
        "is_entry_level": False,
        "rights_status": "AHL",
        "expiry_year": int(season_year) + y,
        "effective_season": int(season_year),
        "source": "ahl_spc",
        "schema_version": CONTRACT_SCHEMA_VERSION,
    })


def build_ahl_echl_two_way_contract(
    season_year: int,
    *,
    ahl_salary_m: float = 0.085,
    echl_salary_m: float = 0.04,
    years: int = 1,
) -> Dict[str, Any]:
    ahl = max(AHL_MIN_SALARY_M, float(ahl_salary_m or AHL_MIN_SALARY_M))
    echl = max(ECHL_MIN_SALARY_M, float(echl_salary_m or ECHL_MIN_SALARY_M))
    y = max(1, min(2, int(years or 1)))
    return normalize_contract_dict({
        "type": "AHL_ECHL",
        "contract_type": "AHL_ECHL",
        "years": y,
        "years_remaining": y,
        "aav_m": ahl,
        "cap_hit_m": 0.0,
        "salary_m": ahl,
        "minor_salary_m": ahl,
        "echl_salary_m": echl,
        "nhl_salary_by_year_m": [0.0] * y,
        "minor_salary_by_year_m": [ahl] * y,
        "assignment_levels": ["AHL", "ECHL"],
        "two_way": True,
        "rights_status": "AHL",
        "expiry_year": int(season_year) + y,
        "effective_season": int(season_year),
        "source": "ahl_echl_two_way",
        "schema_version": CONTRACT_SCHEMA_VERSION,
    })


def build_echl_contract(season_year: int, *, aav_m: float = 0.03, years: int = 1) -> Dict[str, Any]:
    aav = max(ECHL_MIN_SALARY_M, float(aav_m or ECHL_MIN_SALARY_M))
    y = max(1, min(2, int(years or 1)))
    return normalize_contract_dict({
        "type": "ECHL",
        "contract_type": "ECHL",
        "years": y,
        "years_remaining": y,
        "aav_m": aav,
        "cap_hit_m": 0.0,
        "salary_m": aav,
        "minor_salary_m": aav,
        "echl_salary_m": aav,
        "nhl_salary_by_year_m": [0.0] * y,
        "minor_salary_by_year_m": [aav] * y,
        "assignment_levels": ["ECHL"],
        "rights_status": "ECHL",
        "expiry_year": int(season_year) + y,
        "effective_season": int(season_year),
        "source": "echl_spc",
        "schema_version": CONTRACT_SCHEMA_VERSION,
    })


def build_pto_contract(season_year: int, *, days: int = PTO_DEFAULT_DAYS) -> Dict[str, Any]:
    d = max(7, min(45, int(days or PTO_DEFAULT_DAYS)))
    return normalize_contract_dict({
        "type": "PTO",
        "contract_type": "PTO",
        "years": 0,
        "years_remaining": 0,
        "aav_m": 0.0,
        "cap_hit_m": 0.0,
        "salary_m": 0.0,
        "pto_days": d,
        "pto_expires_season": int(season_year),
        "is_tryout": True,
        "rights_status": "PTO",
        "expiry_year": int(season_year),
        "effective_season": int(season_year),
        "source": "professional_tryout",
        "schema_version": CONTRACT_SCHEMA_VERSION,
    })


MINOR_CONTRACT_TYPES = frozenset({"AHL", "ECHL", "AHL_ECHL", "AHL_ECHL_TWO_WAY", "AHL/ECHL", "PTO"})


def _contract_type_of(contract: Any) -> str:
    if isinstance(contract, dict):
        return str(contract.get("contract_type") or contract.get("type") or "").upper()
    return str(getattr(contract, "contract_type", "") or getattr(contract, "type", "") or "").upper()


def nhl_deal_still_running(player: Any) -> bool:
    """An NHL contract that is still being paid. An AHL-only deal can't replace it: that would
    tear up an NHL contract (and its cap hit) mid-term. Final-year deals marked to expire on
    July 1 are done, so the AHL offer goes through then."""
    c = _get(player, "contract", None)
    if c is None or _contract_type_of(c) in MINOR_CONTRACT_TYPES:
        return False
    try:
        yrs = int(_get(c, "years_remaining", 0) or 0)
        hit = float(_get(c, "cap_hit_m", 0) or 0)
    except (TypeError, ValueError):
        return False
    pending = bool(_get(c, "pending_july1_expiry", False)) or bool(getattr(player, "pending_july1_expiry", False))
    return yrs >= 1 and hit > 0 and not pending


def _farm_level(player: Any, team: Any = None) -> str:
    """'echl' / 'ahl' / '' from where he actually plays: the club's farm rosters first, then tags."""
    if team is not None:
        if any(player is q for q in (_get(team, "echl_roster", None) or [])):
            return "echl"
        if any(player is q for q in (_get(team, "ahl_roster", None) or [])):
            return "ahl"
    loc = str(getattr(player, "roster_location", "") or "").lower()
    if loc in ("echl", "ahl"):
        return loc
    league_id = str(getattr(player, "current_league_id", "") or "").upper()
    if league_id in ("ECHL", "AHL"):
        return league_id.lower()
    return ""


def _ahl_only_offer_open(player: Any, contract: Any, ovr: float, team: Any = None) -> bool:
    """ECHL players, and AHL players under 70, can be offered an AHL-only deal any time,
    unless an NHL contract is still running (then it waits until that deal expires)."""
    if nhl_deal_still_running(player):
        return False
    ctype = _contract_type_of(contract)
    level = _farm_level(player, team)
    if ctype == "ECHL" or level == "echl":
        return True
    if (ctype == "AHL" or level == "ahl") and float(ovr or 0) < 70.0:
        return True
    return False


def _plays_echl(player: Any, tier: str) -> bool:
    if tier == "echl":
        return True
    if str(getattr(player, "roster_location", "") or "").lower() == "echl":
        return True
    if str(getattr(player, "current_league_id", "") or "").upper() == "ECHL":
        return True
    c = getattr(player, "contract", None)
    if isinstance(c, dict) and str(c.get("contract_type") or c.get("type") or "").upper() == "ECHL":
        return True
    return False


def minor_deal_answer(player: Any, league: Any, category: str, offer: Dict[str, Any]) -> Dict[str, Any]:
    """Does he take this AHL / ECHL / AHL-ECHL deal? Minor-league talent mostly takes the
    minimum to keep a job; real NHL players want an NHL contract."""
    cat = str(category or "ahl").lower()
    aav = normalize_money_m(offer.get("aav_m") or offer.get("minor_salary_m") or 0)
    years = max(1, int(offer.get("years") or 1))
    ovr = float(_player_ovr(player))
    age = int(_player_age(player))
    pot = float(_player_potential(player))
    tier = depth_market_tier(player)
    try:
        lmin = float(league_minimum_aav(league))
    except Exception:
        lmin = LEAGUE_MINIMUM_AAV_M
    floor = ECHL_MIN_SALARY_M if cat == "echl" else AHL_MIN_SALARY_M
    # ECHL players take an AHL-only deal at the minimum, even the ones good enough to want NHL money later.
    if cat == "ahl" and _plays_echl(player, tier):
        return {
            "accepted": True, "interest": 94, "ask_aav_m": floor, "want_years": 1,
            "reason": "Takes the AHL-only deal at the league minimum",
        }
    on_minor_deal = _contract_type_of(_get(player, "contract", None)) in MINOR_CONTRACT_TYPES
    if cat == "ahl" and on_minor_deal and ovr < 78 and not (age <= 22 and pot >= 80):
        # Already playing on a minor deal: he re-ups at the minimum rather than asking well above it.
        return {
            "accepted": True, "interest": 90, "ask_aav_m": floor, "want_years": 1,
            "reason": "Re-ups on an AHL deal at the league minimum",
        }
    if not tier and ovr >= 72:
        # A real NHLer (or a young bet-on-himself prospect) wants an NHL deal.
        return {
            "accepted": False, "interest": 30, "ask_aav_m": lmin, "want_years": 1,
            "counter_aav_m": lmin, "counter_category": "nhl_two_way",
            "reason": f"Wants an NHL contract: a two-way at the league minimum (${lmin:.3f}M) would do it",
        }
    if cat == "echl" and tier in ("ahl", "fringe"):
        ask = AHL_MIN_SALARY_M
        return {
            "accepted": False, "interest": 40, "ask_aav_m": ask, "want_years": 1,
            "counter_aav_m": ask, "counter_category": "ahl",
            "reason": "He's an AHL player: he'll sign an AHL deal, not an ECHL one",
        }
    # An AHL-only offer is a step up for an ECHL player and a job for a low-end
    # AHLer. They take the league minimum. Better AHL players mostly do too;
    # the few who haggle ask a few tens of thousands, not a six-figure bump.
    if cat == "ahl" and (ovr < 70.0 or tier in ("ahl", "echl")):
        return {
            "accepted": True, "interest": 94, "ask_aav_m": floor, "want_years": 1,
            "reason": "Takes the AHL-only deal at the league minimum",
        }
    share = 0.94 if cat == "ahl" else (0.95 if tier == "echl" else MINOR_MIN_TAKER_SHARE)
    flex, rng = _depth_flex_roll(player, league, "minor_ask", share)
    if flex or (cat == "ahl" and ovr < 74.0):
        ask = floor
    else:
        ask = round(floor + 0.01 + rng.random() * 0.03, 3)
    want_years = 2 if (age <= 24 and pot >= 72 and not flex) else 1
    if years > 3:
        return {
            "accepted": False, "interest": 45, "ask_aav_m": ask, "want_years": want_years,
            "counter_aav_m": max(aav, ask), "reason": "Wants a short minor-league deal (1-2 years)",
        }
    if aav + 1e-6 >= ask:
        return {
            "accepted": True, "interest": 88 if flex else 80, "ask_aav_m": ask, "want_years": want_years,
            "reason": "Takes the job" if flex else "Deal at his number",
        }
    return {
        "accepted": False, "interest": 55, "ask_aav_m": ask, "want_years": want_years,
        "counter_aav_m": ask,
        "reason": f"Wants ${ask * 1000:.0f}K in the {'ECHL' if cat == 'echl' else 'AHL'} to sign",
    }


def sign_minor_or_tryout_contract(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
    offer: Dict[str, Any],
    *,
    sync_cap: bool = True,
) -> Dict[str, Any]:
    """Sign AHL / ECHL / AHL-ECHL two-way / PTO — no NHL slot / no NHL cap hit.

    ``sync_cap=False`` is for callers signing a batch: they sync the club once at the end."""
    category = str(offer.get("contract_category") or offer.get("contract_type") or "").lower()
    years = max(1, int(offer.get("years") or 1))
    aav = normalize_money_m(offer.get("aav_m") or offer.get("minor_salary_m") or 0)

    if category in ("pto", "tryout", "professional_tryout"):
        contract = build_pto_contract(season_year, days=int(offer.get("pto_days") or PTO_DEFAULT_DAYS))
        apply_contract_to_player(player, contract, season_year)
        _stamp_signing_club(player, team)
        try:
            player.signed_status = "pto"
            player.organizational_status = "tryout"
            player.status = "tryout"
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return {"ok": True, "allowed": True, "contract": contract, "contract_category": "pto"}

    # Summer deals are for next season. Dated on the season that just ended, a one-year
    # AHL re-signing already looked expired and was dropped when free agency opened.
    books = _get(league, "_session_cap_books", None)
    old = _get(player, "contract", None)
    if (
        bool(getattr(player, "pending_july1_expiry", False))
        or bool(isinstance(old, dict) and old.get("pending_july1_expiry"))
        or (
            isinstance(books, dict) and books.get("opening_day") and not books.get("in_season")
            and int(books.get("season_year") or 0) > int(season_year)
        )
    ):
        season_year = int(season_year) + 1

    if category in ("echl",):
        aav = max(aav, ECHL_MIN_SALARY_M)
        contract = build_echl_contract(season_year, aav_m=aav, years=years)
        dest = "ECHL"
    elif category in ("ahl_echl_two_way", "ahl_echl", "ahl/echl"):
        contract = build_ahl_echl_two_way_contract(
            season_year,
            ahl_salary_m=aav or AHL_MIN_SALARY_M,
            echl_salary_m=normalize_money_m(offer.get("echl_salary_m") or ECHL_MIN_SALARY_M),
            years=years,
        )
        dest = "AHL"
    else:
        aav = max(aav, AHL_MIN_SALARY_M)
        contract = build_ahl_contract(
            season_year,
            aav_m=aav,
            years=years,
            echl_salary_m=normalize_money_m(offer.get("echl_salary_m") or ECHL_MIN_SALARY_M),
        )
        dest = "AHL"
        category = "ahl"

    # Supersede lower agreements
    apply_contract_to_player(player, contract, season_year)
    _stamp_signing_club(player, team)
    try:
        player.signed_status = "signed"
        player.entry_level_contract_eligible = False
        player.organizational_status = f"signed_{dest.lower()}"
        player.development_path = dest
        player.current_league_id = dest
        player.status = "minor"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # Minor-league deals go on the farm roster they were signed for — not the
    # prospect pool (that list is the Rights Held screen) and not the NHL roster.
    roster = list(_get(team, "roster", None) or [])
    if player in roster:
        roster.remove(player)
        team.roster = roster
    pool = list(_get(team, "prospect_pool", None) or [])
    if player in pool:
        pool.remove(player)
        team.prospect_pool = pool
    farm_key = "echl_roster" if dest == "ECHL" else "ahl_roster"
    other_key = "ahl_roster" if farm_key == "echl_roster" else "echl_roster"
    other = list(_get(team, other_key, None) or [])
    if player in other:
        other.remove(player)
        setattr(team, other_key, other)
    farm = list(_get(team, farm_key, None) or [])
    if player not in farm:
        farm.append(player)
        setattr(team, farm_key, farm)
    try:
        player.in_minors = True
        player.is_buried = False
        player.roster_location = dest.lower()
        player.team_id = _get(team, "team_id", None) or _get(team, "id", None)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # Remove from FA pool if present
    try:
        fa = list(_get(league, "free_agents", None) or [])
        pid = _player_id(player)
        league.free_agents = [p for p in fa if _player_id(p) != pid]
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    if sync_cap:
        sync_team_cap_fields(team, league)
    return {
        "ok": True,
        "allowed": True,
        "contract": contract,
        "contract_category": category,
        "assignment": dest,
        "uses_nhl_slot": False,
        "nhl_cap_hit_m": 0.0,
    }


# ---------------------------------------------------------------------------
# Negotiation flow rules: extension eligibility, in-season reluctance, walk-away
# ---------------------------------------------------------------------------

_FA_CONTEXTS = ("ufa", "free_agent", "fa", "free_agency")
TALKS_MAX_REJECTIONS = 6
TALKS_MAX_LOWBALLS = 4
LOWBALL_RATIO = 0.85


def _talks_window(session: Any) -> str:
    phase = str(getattr(session, "phase", "") or "").lower()
    bucket = "off" if phase in ("offseason", "post_cup") else "season"
    if bucket == "off" and str(getattr(session, "offseason_stage", "") or "") == "free_agency":
        bucket = "fa"
    return f"{int(getattr(session, 'season_calendar_year', 0) or 0)}-{bucket}"


def _talks_entry(session: Any, player_id: str) -> Dict[str, Any]:
    root = getattr(session, "contract_talks", None)
    if not isinstance(root, dict):
        root = {}
        session.contract_talks = root
    key = f"{player_id}|{_talks_window(session)}"
    ent = root.get(key)
    if not isinstance(ent, dict):
        ent = {"rejections": 0, "lowballs": 0, "closed": False}
        root[key] = ent
    return ent


def _is_user_team(session: Any, team: Any) -> bool:
    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
    return bool(tid) and tid == str(getattr(session, "user_team_id", "") or "")


def _mind_extension_reluctance(session: Any, player_id: str) -> float:
    """Goals and beliefs: a 'get paid' goal waits for July; 'stay home' leans in."""
    try:
        from app.sim_engine.franchise.player_mind import entity_for, extension_reluctance

        from app.sim_engine.franchise.special_teams_roles import pressure
        return float(extension_reluctance(entity_for(session, player_id))) + pressure(session, player_id) / 100
    except Exception:
        return 0.0


def in_season_talks_reluctance(player: Any, season_year: int) -> float:
    """Chance (stable per player per season) he refuses to talk contract mid-season."""
    prof = _player_negotiation_profile(player)
    ovr = _player_ovr(player)
    p = (
        0.08
        + (0.14 if ovr >= 86 else (0.05 if ovr >= 80 else 0.0))
        + 0.10 * float(prof.get("gamble_pref") or 0.5)
        - 0.18 * float(prof.get("loyalty") or 0.5)
    )
    return max(0.04, min(0.35, p))


def _negotiation_gate(
    session: Any, player: Any, team: Any, league: Any, ctx: str, aav_m: float, season_year: int
) -> Optional[Dict[str, Any]]:
    """Rules that stop a user offer before the player even weighs it."""
    if session is None or not _is_user_team(session, team):
        return None
    pid = _player_id(player)
    name = _player_name(player)
    own = str(ctx or "").lower() not in _FA_CONTEXTS
    # CBA: an extension can only be signed in the final year of the current deal.
    if own and str(ctx or "").lower() in ("re_sign", "offer", "extension", ""):
        on_roster = pid in {_player_id(p) for p in _all_rostered(team)}
        if on_roster:
            c_live = normalize_contract_dict(_get(player, "contract", None) or {})
            if isinstance(c_live, dict):
                _repair_pending_extension_fields(c_live)
                live = _get(player, "contract", None)
                if isinstance(live, dict):
                    live.update({k: v for k, v in c_live.items() if k == "pending_extension" or k.startswith("extension_")})
            try:
                from app.sim_engine.economy.cap_engine import pending_extension_cap_hit_millions

                ext_hit = pending_extension_cap_hit_millions(player)
            except Exception:
                ext_hit = 0.0
            if ext_hit > 0:
                ext = c_live.get("pending_extension") if isinstance(c_live, dict) else None
                ext_years = int((ext or {}).get("years") or (ext or {}).get("years_remaining") or 0) if isinstance(ext, dict) else 0
                return {
                    "ok": False,
                    "status": "invalid",
                    "reason": (
                        f"{name} already signed an extension at ${ext_hit:.2f}M"
                        + (f" for {ext_years} years" if ext_years else "")
                        + ". It starts after this deal."
                    ),
                }
            try:
                stamp_aav = float(c_live.get("extension_aav_m") or 0)
                stamp_yrs = int(c_live.get("extension_years_remaining") or c_live.get("extension_years") or 0)
            except (TypeError, ValueError):
                stamp_aav, stamp_yrs = 0.0, 0
            if stamp_aav > 0 and stamp_yrs > 0:
                return {
                    "ok": False,
                    "status": "invalid",
                    "reason": (
                        f"{name} already signed an extension at ${stamp_aav:.2f}M"
                        + (f" for {stamp_yrs} years" if stamp_yrs else "")
                        + ". It starts after this deal."
                    ),
                }
        yrs = int(_contract_years_remaining(player) or 0)
        if on_roster and yrs > 1:
            return {
                "ok": False,
                "status": "invalid",
                "reason": f"Extensions open in the final year of his contract — {name} has {yrs} years left.",
            }
    talks = _talks_entry(session, pid)
    if talks.get("closed"):
        when = "after the season" if _talks_window(session).endswith("season") else "in the next negotiating window"
        return {
            "ok": False,
            "status": "rejected",
            "reason": f"{name} has ended talks for now. His camp will listen again {when}.",
            "talks": dict(talks),
        }
    phase = str(getattr(session, "phase", "") or "").lower()
    if own and phase in ("regular", "playoffs", "playoff_ready"):
        roll = random.Random(_stable_seed("in_season_talks", pid, int(season_year))).random()
        if roll < in_season_talks_reluctance(player, season_year) + _mind_extension_reluctance(session, pid):
            try:
                want = float(compute_player_demand(player, team, league, context="re_sign").get("want_aav_m") or 0.0)
            except Exception:
                want = 0.0
            blow_away = round(want * 1.04, 2)
            if want <= 0 or aav_m < blow_away:
                return {
                    "ok": False,
                    "status": "deferred",
                    "reason": (
                        f"{name} doesn't want to talk contract during the season — he'll negotiate "
                        f"after the season. Only an offer of ${blow_away:.2f}M+ would change his mind."
                    ),
                    "blow_away_aav_m": blow_away,
                }
    return None


def _record_talks_round(
    session: Any, player: Any, team: Any, aav_m: float, want_aav_m: float
) -> Dict[str, Any]:
    """Count a rejected/countered user offer. Lowballs sour talks and raise his number;
    too many rounds and he walks away until the next window."""
    if session is None or not _is_user_team(session, team):
        return {}
    pid = _player_id(player)
    talks = _talks_entry(session, pid)
    talks["rejections"] = int(talks.get("rejections") or 0) + 1
    if want_aav_m > 0 and aav_m < want_aav_m * LOWBALL_RATIO:
        talks["lowballs"] = int(talks.get("lowballs") or 0) + 1
        try:
            from services.negotiation_meetings import _bump_gm_ledger, _contract_expiry

            _bump_gm_ledger(session, pid, "negotiation_goodwill", -3.0)
            from services.negotiation_meetings import _price_swing_pct

            insult = min(18.0, 9.0 * int(talks["lowballs"]))
            setattr(player, "_lowball_ask_shift", {
                "team_id": str(_get(team, "team_id", "") or _get(team, "id", "")),
                "expiry": _contract_expiry(player),
                "pct": _price_swing_pct(insult, want_aav_m),
            })
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if talks["rejections"] >= TALKS_MAX_REJECTIONS or int(talks.get("lowballs") or 0) >= TALKS_MAX_LOWBALLS:
        talks["closed"] = True
    talks["rounds_left"] = max(0, TALKS_MAX_REJECTIONS - int(talks["rejections"]))
    return dict(talks)


def sync_live_production_lines(session: Any) -> int:
    """Copy this season's ledger GP/points onto each player so contract value can
    see how he's actually playing (``_player_production_score``)."""
    pss = getattr(session, "player_season_stats", None)
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None:
        return 0
    if not isinstance(pss, dict):
        pss = {}
    players: List[Any] = []
    for t in list(_get(league, "teams", None) or []):
        players.extend(list(_get(t, "roster", None) or []))
    players.extend(list(_get(league, "free_agents", None) or []))
    n = 0
    for p in players:
        pid = _player_id(p)
        row = pss.get(pid) if pid else None
        try:
            if isinstance(row, dict) and int(row.get("gp") or 0) > 0:
                setattr(p, "_live_season_line", {
                    "gp": int(row.get("gp") or 0),
                    "pts": int(row.get("pts") or (int(row.get("g") or 0) + int(row.get("a") or 0))),
                })
                n += 1
            elif getattr(p, "_live_season_line", None) is not None:
                setattr(p, "_live_season_line", None)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return n


def sign_player_to_team(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
    offer: Dict[str, Any],
) -> Dict[str, Any]:
    """The one door every signing goes through. A challenge counts the new players that come in by it."""
    ch = getattr(league, "_challenge", None)
    if not ch or offer.get("evaluate_only"):
        return _sign_player_to_team(player, team, league, season_year, offer)
    from services.challenges import note_in, ours

    new = not ours(team, player)
    res = _sign_player_to_team(player, team, league, season_year, offer)
    minor = str(offer.get("contract_category") or offer.get("contract_type") or "").lower() in ("ahl", "echl", "ahl_echl", "ahl_echl_two_way")
    if new and not minor and ours(team, player):
        note_in(league, team, player)
    return res


def _sign_player_to_team(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
    offer: Dict[str, Any],
) -> Dict[str, Any]:
    category = str(offer.get("contract_category") or offer.get("contract_type") or "").lower()
    if category in (
        "ahl",
        "echl",
        "ahl_echl_two_way",
        "ahl_echl",
        "ahl/echl",
        "pto",
        "tryout",
        "professional_tryout",
    ):
        if category not in ("pto", "tryout", "professional_tryout") and nhl_deal_still_running(player):
            yrs_left = int(_get(_get(player, "contract", None), "years_remaining", 1) or 1)
            return {
                "ok": False, "status": "rejected", "allowed": False,
                "reason": (f"{_player_name(player)} is under an NHL contract"
                           + (f" for {yrs_left} more seasons" if yrs_left > 1 else " through this season")
                           + ". Offer the AHL-only deal when it expires."),
                "evaluation": {"accepted": False, "instant_accept": False, "reason": "NHL contract still running"},
            }
        if category not in ("pto", "tryout", "professional_tryout"):
            ans = minor_deal_answer(player, league, category, offer)
            if offer.get("evaluate_only") or offer.get("preview") or not ans["accepted"]:
                st = "evaluated" if (offer.get("evaluate_only") or offer.get("preview")) else ("countered" if ans.get("counter_aav_m") else "rejected")
                return {
                    "ok": st == "evaluated",
                    "status": st,
                    "reason": ans["reason"],
                    "evaluation": {
                        "accepted": ans["accepted"],
                        "instant_accept": ans["accepted"],
                        "interest": ans["interest"],
                        "want_aav_m": ans["ask_aav_m"],
                        "want_years": ans["want_years"],
                        "reason": ans["reason"],
                        "contract_category": category,
                        "counter_offer": (
                            {"aav_m": ans["counter_aav_m"], "years": ans["want_years"], "contract_category": ans.get("counter_category") or category}
                            if ans.get("counter_aav_m") else {}
                        ),
                    },
                    "player_response": {
                        "status": "accepted" if ans["accepted"] else st,
                        "interest": ans["interest"],
                        "want_aav_m": ans["ask_aav_m"],
                        "feedback": ans["reason"],
                        "counter_cap_hit": ans.get("counter_aav_m"),
                        "counter_term": ans["want_years"] if ans.get("counter_aav_m") else None,
                    },
                }
        res = sign_minor_or_tryout_contract(player, team, league, season_year, offer)
        if isinstance(res, dict) and res.get("ok"):
            res.setdefault("status", "accepted")
            res.setdefault("player_response", {"status": "accepted", "feedback": "Signed."})
        return res

    aav_m = round(normalize_money_m(offer.get("aav_m") or offer.get("aav") or 0), 3)
    years = max(1, int(offer.get("years") or offer.get("term") or 1))
    bonus_m = round(normalize_money_m(offer.get("signing_bonus_m") or offer.get("signing_bonus") or 0), 3)
    _ctx = str(offer.get("context") or "").lower()
    from services.challenges import block_signing

    _house = block_signing(league, team, player, aav_m, years)
    if _house:
        return {"ok": False, "status": "rejected", "allowed": False, "reason": _house,
                "evaluation": {"accepted": False, "instant_accept": False, "reason": _house},
                "player_response": {"status": "rejected", "feedback": _house}}
    # Live preview: always return the player's read of the offer (so the interest bar
    # moves with every tweak), and report any rule the offer breaks alongside it.
    if offer.get("evaluate_only") and not offer.get("_eval_checked"):
        shadow = dict(offer)
        shadow["_eval_checked"] = True
        checked = sign_player_to_team(player, team, league, season_year, shadow)
        if isinstance(checked, dict) and checked.get("status") == "evaluated":
            return checked
        evaluation = evaluate_contract_offer(player, team, offer, league, context=_ctx or "ufa")
        evaluation = _agent_poker_face(evaluation, offer.get("_session") or offer.get("_franchise_session"), player)
        reason = str((checked or {}).get("reason") or "")
        return {
            "ok": True,
            "status": "evaluated",
            "evaluation": evaluation,
            "offer_invalid": True,
            "invalid_reason": reason,
            "player_response": {
                "status": "evaluated",
                "interest": evaluation.get("interest"),
                "accept_cut": evaluation.get("accept_cut"),
                "want_aav_m": evaluation.get("want_aav_m"),
                "team_ask_aav_m": evaluation.get("team_ask_aav_m"),
                "want_years": evaluation.get("want_years"),
                "feedback": f"{_offer_feedback_label(evaluation, aav_m, years)} · Can't submit: {reason}" if reason else _offer_feedback_label(evaluation, aav_m, years),
            },
        }
    _bo_tid = str(_get(player, "bought_out_by_team_id", "") or "")
    if _bo_tid and _bo_tid == str(_get(team, "team_id", "") or _get(team, "id", "")):
        try:
            _bo_season = int(_get(player, "bought_out_season", 0) or 0)
        except (TypeError, ValueError):
            _bo_season = 0
        _bo_sess = offer.get("_session") or offer.get("_franchise_session")
        _bo_phase = str(getattr(_bo_sess, "phase", "") or "").lower()
        # Same summer, or any time in the season that follows; free again the summer after.
        if int(season_year) <= _bo_season or (int(season_year) == _bo_season + 1 and _bo_phase not in ("offseason", "post_cup")):
            return {"ok": False, "status": "invalid", "reason": "You bought him out: the CBA bars you from signing him back for a year"}
    if not offer.get("force") and not offer.get("resolve_pending") and _ctx not in ("bootstrap",):
        _gate = _negotiation_gate(
            offer.get("_session") or offer.get("_franchise_session"),
            player, team, league, _ctx, aav_m, int(season_year),
        )
        if _gate is not None:
            return _gate
    if _ctx not in ("bootstrap",) and offer.get("force"):
        # Forced (CPU) signings skip the user-facing checks below, but the CBA
        # salary bounds still apply: CPU clubs were handing out $25M AAVs.
        _hi = league_max_salary_m(league)
        _lo = league_minimum_aav(league)
        try:
            years = min(int(years), int(cba_max_term(league, own_team=_ctx not in ("ufa", "free_agent", "fa"))))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if aav_m > _hi:
            aav_m = _hi
        elif aav_m < _lo and category not in ("elc", "entry_level"):
            aav_m = round(_lo, 3)
    if _ctx not in ("bootstrap",) and not offer.get("force"):
        try:
            _cap_ul = float(_league_salary_cap_upper_limit(league) or MARKET_VALUE_CAP_ANCHOR_M)
        except Exception:
            _cap_ul = MARKET_VALUE_CAP_ANCHOR_M
        _max_sal = round(max_salary_share_of_cap(league) * _cap_ul, 3)
        _min_sal = league_minimum_aav(league)
        if category in _ELC_CATEGORIES and not is_elc_eligible(player):
            # "elc" skipped the league minimum: any veteran could be signed for pennies.
            return {"ok": False, "status": "invalid", "reason": "Only entry-level-eligible players can sign an ELC (use the ELC desk)"}
        _hit_with_bonus = compute_prorated_cap_hit_m(aav_m, years, bonus_m)
        if _hit_with_bonus > _max_sal + 1e-6 and aav_m <= _max_sal + 1e-6:
            return {
                "ok": False,
                "status": "invalid",
                "reason": f"CBA limit: salary plus signing bonus is ${_hit_with_bonus:.2f}M a year, over the ${_max_sal:.2f}M max",
                "max_salary_m": _max_sal,
            }
        if aav_m > _max_sal + 1e-6:
            return {
                "ok": False,
                "status": "invalid",
                "reason": f"CBA limit: max salary is ${_max_sal:.2f}M AAV ({max_salary_share_of_cap(league):.0%} of the cap)",
                "max_salary_m": _max_sal,
            }
        if aav_m + 1e-6 < _min_sal and category not in ("elc", "entry_level"):
            return {
                "ok": False,
                "status": "invalid",
                "reason": f"CBA limit: league minimum salary is ${_min_sal:.3f}M",
                "min_salary_m": _min_sal,
            }
        _own = _ctx not in ("ufa", "free_agent", "fa")
        _max_term = cba_max_term(league, own_team=_own)
        if years > _max_term:
            return {
                "ok": False,
                "status": "invalid",
                "reason": f"CBA limit: {'re-signing' if _own else 'free-agent'} contracts max out at {_max_term} years",
                "max_term": _max_term,
            }
    # Extensions: only in the final year of the deal, and only once. A second
    # re-sign silently replaced an extension already on file, and a deal with
    # 2+ years left was checked against a season that still carried the old hit.
    _cur_c = _get(player, "contract", None)
    if (
        (offer.get("_session") is not None or offer.get("_franchise_session") is not None)
        and _ctx in ("extension", "re_sign", "rfa")
        and isinstance(_cur_c, dict)
        and float(_cur_c.get("aav_m") or _cur_c.get("cap_hit_m") or 0) > 0
        and any(
            p is player
            for attr in ("roster", "ahl_roster", "echl_roster")
            for p in list(_get(team, attr, None) or [])
        )
    ):
        _pe = _cur_c.get("pending_extension")
        if isinstance(_pe, dict) and float(_pe.get("aav_m") or _pe.get("cap_hit_m") or 0) > 0:
            return {
                "ok": False,
                "status": "invalid",
                "reason": (
                    f"Already extended: {int(_pe.get('years') or _pe.get('years_remaining') or 0)}y x "
                    f"${float(_pe.get('aav_m') or 0):.2f}M starts after the current deal"
                ),
            }
        _july = bool(_cur_c.get("pending_july1_expiry") or getattr(player, "pending_july1_expiry", False))
        try:
            _yrs_now = int(_cur_c.get("years_remaining") or 0)
        except (TypeError, ValueError):
            _yrs_now = 0
        if _yrs_now >= 2 and not _july:
            return {
                "ok": False,
                "status": "invalid",
                "reason": (
                    f"CBA: extensions can only be signed in the final year of a contract "
                    f"({_yrs_now} years left)"
                ),
            }
    if _ctx in ("ufa", "free_agent", "fa") and not offer.get("force"):
        # Some free agents only sign where they get cash up front (league_governance).
        try:
            from services.league_governance import fa_bonus_demand_pct

            want_pct = float(fa_bonus_demand_pct(player, league) or 0.0)
        except Exception:
            want_pct = 0.0
        if want_pct > 0:
            try:
                from services.franchise_offseason import team_signing_bonus_eligibility

                _s_cap = offer.get("_session")
                if _s_cap is not None:
                    _e_cap = team_signing_bonus_eligibility(
                        _s_cap, str(_get(team, "team_id", "") or _get(team, "id", ""))
                    )
                    # A player can't demand more than the rules let this club pay.
                    want_pct = min(want_pct, float(_e_cap.get("max_bonus_pct") or 0.0))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        if want_pct > 0:
            # Bonus demand is anchored on his own ask, not on whatever the club offers —
            # and a clear overpay on salary buys out the cash-up-front demand.
            try:
                _ask_aav = float(compute_player_demand(player, team, league, context="ufa").get("want_aav_m") or 0.0)
            except Exception:
                _ask_aav = 0.0
            if _ask_aav > 0 and aav_m >= _ask_aav * 1.2:
                want_pct = 0.0
            base_aav = min(aav_m, _ask_aav) if _ask_aav > 0 else aav_m
            want_m = round(max(0.0, base_aav) * want_pct, 2)
            if want_pct > 0 and bonus_m + 1e-6 < want_m:
                # Interest penalty in evaluate_contract_offer, not a submission wall.
                offer = {
                    **offer,
                    "_bonus_shortfall_m": round(want_m - bonus_m, 3),
                    "_bonus_demand_m": want_m,
                }
    if bonus_m > 0 and not offer.get("force"):
        _sess_b = offer.get("_session")
        _elig = None
        if _sess_b is not None:
            try:
                from services.franchise_offseason import team_signing_bonus_eligibility

                _tid_b = str(_get(team, "team_id", "") or _get(team, "id", ""))
                _elig = team_signing_bonus_eligibility(_sess_b, _tid_b)
            except Exception:
                _elig = None
        if isinstance(_elig, dict) and _elig.get("revenue_m") is not None:
            # Same rule the contract screens display — no more UI/engine disagreement.
            if not _elig.get("eligible"):
                return {
                    "ok": False,
                    "status": "invalid",
                    "reason": str(_elig.get("label") or "Signing bonuses are locked for your club"),
                }
            _max_pct_b = float(_elig.get("max_bonus_pct") or 0.0)
            _max_bonus_m = max(0.0, aav_m) * _max_pct_b
            if aav_m <= 0 or bonus_m > _max_bonus_m + 0.005:
                return {
                    "ok": False,
                    "status": "invalid",
                    "reason": (
                        f"Signing bonus ${bonus_m:.2f}M exceeds your limit of "
                        f"${_max_bonus_m:.2f}M ({_max_pct_b:.0%} of AAV)"
                    ),
                    "max_bonus_pct": _max_pct_b,
                    "max_bonus_m": round(_max_bonus_m, 3),
                }
    if bonus_m > 0 and offer.get("_session") is None and not offer.get("force"):
        from services.franchise_offseason import (
            signing_bonus_max_pct_for_revenue,
            signing_bonus_revenue_floor,
        )

        SIGNING_BONUS_REVENUE_FLOOR_M = signing_bonus_revenue_floor(league)
        revenue_m = None
        profit_m = None
        try:
            revenue_m = float(getattr(team, "revenue_m", None) or getattr(team, "annual_revenue_m", None) or 0) or None
        except Exception:
            revenue_m = None
        try:
            _p = getattr(team, "profit_m", None)
            if _p is None:
                _p = getattr(team, "annual_profit_m", None)
            profit_m = float(_p) if _p is not None else None
        except (TypeError, ValueError):
            profit_m = None
        # Revenue and profit from the same annual model the eligibility screen shows.
        # No code sets team.profit_m, so profit was always unknown here and the
        # "losing money: bonus room halved / locked" rule was never enforced.
        session = offer.get("_session") or offer.get("_franchise_session")
        if (revenue_m is None or profit_m is None) and session is not None:
            try:
                from services.league_operations import calculate_team_revenue

                tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
                row = calculate_team_revenue(
                    session, team, tid,
                    is_user=tid == str(getattr(session, "user_team_id", "") or ""), annual=True,
                )
                if revenue_m is None:
                    revenue_m = float(row.get("revenue") or row.get("revenue_m") or 0) or None
                if profit_m is None and row.get("profit") is not None:
                    profit_m = float(row.get("profit"))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        if revenue_m is None:
            return {"ok": False, "reason": "Team revenue unavailable — cannot validate signing bonus"}
        if profit_m is not None and profit_m <= -15.0:
            return {
                "ok": False,
                "reason": f"Signing bonuses locked — club is losing ${abs(profit_m):.1f}M a year",
                "profit_m": profit_m,
            }
        if revenue_m < SIGNING_BONUS_REVENUE_FLOOR_M:
            return {
                "ok": False,
                "reason": (
                    f"Signing bonus not allowed — NHL revenue eligibility requires "
                    f"${SIGNING_BONUS_REVENUE_FLOOR_M:.0f}M (club at ${revenue_m:.1f}M)"
                ),
                "revenue_m": revenue_m,
                "floor_m": SIGNING_BONUS_REVENUE_FLOOR_M,
            }
        max_pct = signing_bonus_max_pct_for_revenue(revenue_m, league)
        if profit_m is not None and profit_m < 0:
            max_pct *= 0.5
        if aav_m > 0 and bonus_m > aav_m * max_pct + 1e-6:
            return {
                "ok": False,
                "reason": f"Signing bonus exceeds revenue-based flexibility ({max_pct:.0%} of AAV)",
                "max_bonus_pct": max_pct,
                "revenue_m": revenue_m,
            }

    already_contracted = (
        _player_id(player) in {_player_id(p) for p in _all_rostered(team)}
        and has_active_contract(player)
    )
    slot_check = validate_contract_slots(team, league, additional=0 if already_contracted else 1)
    if not slot_check.get("ok") and not _is_user_club(team) and not _is_user_team(
        offer.get("_session") or offer.get("_franchise_session"), team
    ) and _cpu_free_contract_slot(team, max(74.0, float(_player_ovr(player)))):
        slot_check = validate_contract_slots(team, league, additional=0 if already_contracted else 1)
    if not slot_check.get("ok"):
        return {
            "ok": False,
            "status": "invalid",
            "reason": slot_check.get("reason"),
            "contract_slots": slot_check,
        }
    _sign_hit = compute_prorated_cap_hit_m(aav_m, years, bonus_m)
    assign_ahl = bool(offer.get("assign_ahl")) or category in ("two_way", "nhl_two_way", "two-way")
    _sign_session = offer.get("_session") or offer.get("_franchise_session")
    nhl_only = bool(offer.get("nhl_only") or offer.get("nhl_roster"))
    waive_after = False
    # At or under the bury threshold the whole hit is $0 in the AHL. Waiver-exempt
    # players and two-way deals go straight down. Anyone else has to clear waivers.
    # An "NHL roster" offer keeps him up. An everyday NHLer is not sent down on a re-sign.
    _on_roster = any(p is player for p in list(_get(team, "roster", None) or []))
    _already_down = bool(
        _get(player, "is_buried", False)
        or _get(player, "buried", False)
        or _get(player, "in_minors", False)
        or any(p is player for p in list(_get(team, "ahl_roster", None) or []))
        or any(p is player for p in list(_get(team, "echl_roster", None) or []))
    )
    _two_way_deal = category in ("two_way", "nhl_two_way", "two-way") or bool(offer.get("two_way"))
    if (
        not nhl_only
        and float(aav_m) <= float(BURY_RELIEF_CAP_M) + 1e-9
        and _is_user_team(_sign_session, team)
        and (_already_down or not _on_roster)
    ):
        if _two_way_deal or _already_down or is_waiver_exempt(player, team, league):
            assign_ahl = True
        elif _sign_session is not None and not has_nmc(player):
            waive_after = True
    # A two-way label on someone already in the NHL lineup does not send him down.
    if _on_roster and not _already_down and not bool(offer.get("assign_ahl")):
        assign_ahl = False
        waive_after = False
    if assign_ahl or waive_after:
        check = _validate_sign_cap_ahl(team, _sign_hit, league, season_year)
        if not check.get("ok"):
            return {"ok": False, "status": "invalid", "reason": check.get("reason"), "snapshot": check.get("snapshot")}
    else:
        _in_season_offer = _phase_is_in_season(offer.get("_session") or offer.get("_franchise_session"))
        check = _validate_sign_cap(
            team,
            _sign_hit,
            league,
            player=player,
            context=str(offer.get("context") or ""),
            in_season=_in_season_offer,
        )
        if not check.get("ok") and _ctx in ("ufa", "free_agent", "fa", "") and not nhl_only:
            # Full roster or tight cap isn't a dead end: sign him and assign him to the AHL,
            # where only the bury residual counts against the cap.
            ahl_check = _validate_sign_cap_ahl(team, _sign_hit, league, season_year)
            if ahl_check.get("ok"):
                assign_ahl = True
                check = ahl_check
        if not check.get("ok"):
            return {
                "ok": False,
                "status": "invalid",
                "reason": check.get("reason"),
                "snapshot": check.get("snapshot"),
            }
    offer = {**offer, "assign_ahl": assign_ahl, "waive_after_sign": waive_after}

    if offer.get("evaluate_only"):
        evaluation = evaluate_contract_offer(
            player, team, offer, league, context=str(offer.get("context") or "ufa")
        )
        evaluation = _agent_poker_face(evaluation, offer.get("_session") or offer.get("_franchise_session"), player)
        return {
            "ok": True,
            "status": "evaluated",
            "evaluation": evaluation,
            "player_response": {
                "status": "evaluated",
                "interest": evaluation.get("interest"),
                "accept_cut": evaluation.get("accept_cut"),
                "stay_interest": evaluation.get("stay_interest"),
                "stay_label": evaluation.get("stay_label"),
                "want_aav_m": evaluation.get("want_aav_m"),
                "team_ask_aav_m": evaluation.get("team_ask_aav_m"),
                "want_years": evaluation.get("want_years"),
                "preferred_clause": evaluation.get("preferred_clause"),
                "clause_note": evaluation.get("clause_note"),
                "feedback": _offer_feedback_label(evaluation, aav_m, years)
                + (
                    " · He'd report to the AHL — at this cap hit the bury relief makes it $0."
                    if offer.get("assign_ahl")
                    else (
                        " · He isn't waiver-exempt, so he has to clear waivers to go to the AHL. If he clears, the hit is $0."
                        if offer.get("waive_after_sign")
                        else ""
                    )
                ),
                "assign_ahl": bool(offer.get("assign_ahl")),
                "agent_mood": evaluation.get("agent_mood"),
                "counter_cap_hit": (evaluation.get("counter_offer") or {}).get("aav_m"),
                "counter_term": (evaluation.get("counter_offer") or {}).get("years"),
                "instant_accept": evaluation.get("instant_accept"),
                "pending_decision": evaluation.get("pending_decision"),
                "resolve_days": evaluation.get("resolve_days"),
                "best_rival_offer": evaluation.get("best_rival_offer"),
                "outbid": evaluation.get("outbid"),
                "match_aav_m": evaluation.get("match_aav_m"),
                "reason": evaluation.get("reason"),
                "projected_cap_after_m": evaluation.get("projected_cap_after_m"),
                "projected_cap_space_next_season_m": evaluation.get("projected_cap_space_next_season_m"),
            },
        }

    eval_result = evaluate_contract_offer(player, team, offer, league, context=str(offer.get("context") or "ufa"))
    if offer.get("_counter_accept"):
        # Meeting his own counter is a yes (verified against the stored counter).
        eval_result = {**eval_result, "accepted": True, "pending_decision": False, "instant_accept": True}
    session = offer.get("_session")
    pid = _player_id(player)

    if session is not None and pid:
        neg_map = getattr(session, "resign_negotiations", None)
        if not isinstance(neg_map, dict):
            session.resign_negotiations = {}
            neg_map = session.resign_negotiations
        entry = neg_map.get(pid) if isinstance(neg_map.get(pid), dict) else None
        if entry is None:
            entry = {
                "negotiation_id": f"nego-{pid}",
                "player_id": pid,
                "status": "open",
                "current_round": 0,
                "team_offers": [],
                "player_counters": [],
            }
            neg_map[pid] = entry
        entry["current_round"] = int(entry.get("current_round") or 0) + 1
        entry.setdefault("team_offers", []).append(
            {
                "round": entry["current_round"],
                "aav_m": aav_m,
                "years": years,
                "ntc": bool(offer.get("ntc")),
                "nmc": bool(offer.get("nmc")),
                "signing_bonus_m": bonus_m,
                "interest": eval_result.get("interest"),
            }
        )

    if not eval_result.get("accepted") and not offer.get("force"):
        interest = float(eval_result.get("interest") or 0)
        status = "rejected" if interest < 28.0 and not eval_result.get("outbid") else "countered"
        counter = eval_result.get("counter_offer") or {}
        _talks = _record_talks_round(session, player, team, aav_m, float(eval_result.get("want_aav_m") or 0.0))
        if _talks:
            left = int(_talks.get("rounds_left") or 0)
            spoken = str(eval_result.get("agent_dialogue") or "")
            if _talks.get("closed"):
                status = "rejected"
                eval_result = {
                    **eval_result,
                    "reason": f"{eval_result.get('reason') or 'No deal'} — he's ended talks for now",
                    "agent_dialogue": f"{spoken} That's the last conversation this window.".strip(),
                }
            elif left > 0 and spoken:
                eval_result = {
                    **eval_result,
                    "agent_dialogue": f"{spoken} We can go back and forth {left} more time{'s' if left != 1 else ''}.",
                }
        if session is not None and pid and status == "countered":
            neg_map = getattr(session, "resign_negotiations", {}) or {}
            entry = neg_map.get(pid) if isinstance(neg_map.get(pid), dict) else None
            if entry is not None:
                entry.setdefault("player_counters", []).append(
                    {
                        "round": entry.get("current_round"),
                        "aav_m": counter.get("aav_m"),
                        "years": counter.get("years"),
                        "ntc": counter.get("ntc"),
                        "nmc": counter.get("nmc"),
                        "signing_bonus_m": counter.get("signing_bonus_m"),
                    }
                )
                entry["status"] = "countered"
                entry["pending_offer"] = None
        elif session is not None and pid and status == "rejected":
            neg_map = getattr(session, "resign_negotiations", {}) or {}
            entry = neg_map.get(pid) if isinstance(neg_map.get(pid), dict) else None
            if entry is not None:
                entry["status"] = "rejected"
                entry["pending_offer"] = None
        if session is not None and pid and str(offer.get("context") or "") in ("re_sign", "extension", ""):
            try:
                from services.franchise_offseason import upsert_resign_phase_outcome

                upsert_resign_phase_outcome(
                    session,
                    player_id=pid,
                    phase_status=status,
                    name=_player_name(player),
                    last_offer={
                        "aav_m": aav_m,
                        "years": years,
                        "ntc": bool(offer.get("ntc")),
                        "nmc": bool(offer.get("nmc")),
                        "signing_bonus_m": bonus_m,
                    },
                    terms={
                        "aav_m": counter.get("aav_m") if status == "countered" else None,
                        "years": counter.get("years") if status == "countered" else None,
                    } if status == "countered" else None,
                    reason=str(eval_result.get("reason") or ""),
                )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        counter_feedback = _offer_feedback_label(eval_result, aav_m, years)
        if status == "countered":
            caav = counter.get("aav_m")
            cy = counter.get("years")
            if caav is not None and cy is not None:
                counter_feedback = (
                    f"{counter_feedback} — countering at ${float(caav):.2f}M × {int(cy)} years"
                )
        if status == "countered":
            _notify_contract_result(
                session,
                f"{_player_name(player)} countered the offer. {counter_feedback}",
                priority="MEDIUM",
            )
        else:
            _notify_contract_result(
                session,
                f"{_player_name(player)} turned down the offer. {eval_result.get('reason') or 'Not enough to sign.'}",
                priority="HIGH",
            )
        return {
            "ok": False,
            "status": status,
            "reason": eval_result.get("reason"),
            "evaluation": eval_result,
            "player_response": {
                "status": status,
                "reason": eval_result.get("reason"),
                "interest": eval_result.get("interest"),
                "stay_interest": eval_result.get("stay_interest"),
                "stay_label": eval_result.get("stay_label"),
                "counter_cap_hit": counter.get("aav_m"),
                "counter_term": counter.get("years"),
                "counter_ntc": counter.get("ntc"),
                "counter_nmc": counter.get("nmc"),
                "ntc_mode": counter.get("ntc_mode"),
                "counter_signing_bonus_m": counter.get("signing_bonus_m"),
                "want_aav_m": eval_result.get("want_aav_m"),
                "want_years": eval_result.get("want_years"),
                "preferred_clause": eval_result.get("preferred_clause"),
                "clause_note": eval_result.get("clause_note"),
                "accept_cut": eval_result.get("accept_cut"),
                "agent_mood": eval_result.get("agent_mood"),
                "cap_hit_m": eval_result.get("cap_hit_m"),
                "aav_m": eval_result.get("aav_m"),
                "feedback": counter_feedback,
                "best_rival_offer": eval_result.get("best_rival_offer"),
                "outbid": eval_result.get("outbid"),
                "match_aav_m": eval_result.get("match_aav_m"),
            },
            "negotiation": (getattr(session, "resign_negotiations", {}) or {}).get(pid) if session else None,
            "talks": _talks,
        }

    # Competitive but not insane: hold pending until day sim resolves (unless force/resolve).
    if (
        eval_result.get("pending_decision")
        and not offer.get("force")
        and not offer.get("resolve_pending")
        and session is not None
    ):
        resolve_days = max(1, int(eval_result.get("resolve_days") or 2))
        neg_map = getattr(session, "resign_negotiations", None)
        if not isinstance(neg_map, dict):
            session.resign_negotiations = {}
            neg_map = session.resign_negotiations
        entry = neg_map.get(pid) if isinstance(neg_map.get(pid), dict) else {
            "negotiation_id": f"nego-{pid}",
            "player_id": pid,
            "team_offers": [],
            "player_counters": [],
            "current_round": 1,
        }
        entry["status"] = "pending"
        entry["pending_offer"] = {
            "aav_m": aav_m,
            "years": years,
            "ntc": bool(offer.get("ntc")),
            "nmc": bool(offer.get("nmc")),
            "ntc_mode": str(offer.get("ntc_mode") or ""),
            "m_ntc": bool(offer.get("m_ntc")),
            "modified_no_trade_teams": (
                len(offer.get("modified_no_trade_teams") or [])
                if isinstance(offer.get("modified_no_trade_teams"), (list, tuple))
                else int(offer.get("modified_no_trade_teams") or 0)
            ),
            "ntc_teams": list(offer.get("ntc_teams") or offer.get("approved_trade_teams") or []),
            "signing_bonus_m": bonus_m,
            "two_way": bool(offer.get("two_way")),
            "contract_category": offer.get("contract_category") or offer.get("contract_type"),
            "context": str(offer.get("context") or "re_sign"),
            "interest": eval_result.get("interest"),
            "resolve_days": resolve_days,
            "days_held": 0,
            "submitted_window_day": int(getattr(session, "own_fa_window_day", 0) or 0),
        }
        neg_map[pid] = entry
        try:
            from services.franchise_offseason import invalidate_offseason_decision_payloads, upsert_resign_phase_outcome
            invalidate_offseason_decision_payloads(session, reason="pending_offer")
            upsert_resign_phase_outcome(
                session,
                player_id=pid,
                phase_status="pending",
                name=_player_name(player),
                last_offer={
                    "aav_m": aav_m,
                    "years": years,
                    "ntc": bool(offer.get("ntc")),
                    "nmc": bool(offer.get("nmc")),
                    "signing_bonus_m": bonus_m,
                    "resolve_days": resolve_days,
                },
                reason=str(eval_result.get("reason") or ""),
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        _notify_contract_result(
            session,
            f"Offer sent to {_player_name(player)}: ${aav_m:.2f}M × {years}y. Decision in about {resolve_days} day{'s' if resolve_days != 1 else ''}.",
            priority="MEDIUM",
        )
        return {
            "ok": True,
            "status": "pending",
            "reason": eval_result.get("reason"),
            "evaluation": eval_result,
            "player_response": {
                "status": "pending",
                "reason": eval_result.get("reason"),
                "interest": eval_result.get("interest"),
                "stay_interest": eval_result.get("stay_interest"),
                "stay_label": eval_result.get("stay_label"),
                "resolve_days": resolve_days,
                "feedback": "Offer is on the table — Sim Day to hear back",
                "preferred_clause": eval_result.get("preferred_clause"),
                "clause_note": eval_result.get("clause_note"),
                "accept_cut": eval_result.get("accept_cut"),
                "agent_mood": eval_result.get("agent_mood"),
                "cap_hit_m": eval_result.get("cap_hit_m"),
                "aav_m": eval_result.get("aav_m"),
            },
            "negotiation": entry,
        }

    if session is not None and pid:
        neg_map = getattr(session, "resign_negotiations", {}) or {}
        entry = neg_map.get(pid)
        if isinstance(entry, dict):
            entry["status"] = "accepted"
            entry["pending_offer"] = None

    # A re-sign of a deal that dies this July starts next season. Counting the
    # new term from the season that just ended left the signing looking expiring.
    _cur_live = _get(player, "contract", None)
    _ctx_ext = str(offer.get("context") or "").lower() in ("extension", "re_sign", "rfa")
    _yrs_live = 0
    if isinstance(_cur_live, dict):
        try:
            _yrs_live = int(_cur_live.get("years_remaining") or 0)
        except (TypeError, ValueError):
            _yrs_live = 0
    # One year still on the books is this season's cap hit. Replacing it with
    # the extension AAV charged the raise immediately and pushed clubs over the
    # cap. Only a deal that dies this July (or has no years left) is replaced.
    july_flag = bool(
        (isinstance(_cur_live, dict) and _cur_live.get("pending_july1_expiry"))
        or getattr(player, "pending_july1_expiry", False)
    )
    final_year_now = _ctx_ext and (july_flag or _yrs_live < 1)
    july_now = bool(final_year_now)
    deal_start = int(season_year) + (1 if july_now and _ctx_ext else 0)
    # Summer signings (free agents, depth deals) are for next season. Stamping
    # them on the season that just ended made a 1-year July signing look
    # unsigned for the season it was signed for.
    _books_now = _get(league, "_session_cap_books", None)
    if (
        not _ctx_ext
        and category not in ("elc", "entry_level")
        and isinstance(_books_now, dict)
        and _books_now.get("opening_day")
        and not _books_now.get("in_season")
        and int(_books_now.get("season_year") or 0) > int(season_year)
    ):
        deal_start = int(season_year) + 1
    contract = normalize_contract_dict({
        "type": offer.get("type") or "STANDARD",
        "years": years,
        "years_remaining": years,
        "aav_m": aav_m,
        "cap_hit_m": compute_prorated_cap_hit_m(aav_m, years, bonus_m),
        "base_salary_m": aav_m,
        "salary_m": aav_m,
        "signing_bonus_m": bonus_m,
        "rights_status": (
            str(offer.get("rights")).upper()
            if str(offer.get("rights") or "").upper() in ("UFA", "RFA")
            else (
                "UFA"
                if str(offer.get("context") or "").lower() in ("ufa", "free_agency", "fa")
                else resolved_rights_status(player)
            )
        ),
        "rights_source": "user" if str(offer.get("rights") or "").upper() in ("UFA", "RFA") else "",
        "expiry_year": deal_start + years,
        "effective_season": deal_start,
        "two_way": bool(offer.get("two_way")),
        "source": "signed",
        "user_signed": True,
        **_contract_ntc_fields_from_offer(offer),
    })
    if str(contract.get("ntc_mode") or "") == "MODIFIED" and not (contract.get("ntc_teams") or contract.get("approved_trade_teams")):
        try:
            from types import SimpleNamespace

            from services.trade_demand_engine import seed_mntc_destinations

            seed_mntc_destinations(
                SimpleNamespace(
                    id=_player_id(player), contract=contract, age=_player_age(player),
                    identity=_get(player, "identity", None),
                    nationality=_get(player, "nationality", ""),
                ),
                league,
                list_size=int(contract.get("modified_no_trade_teams") or 10),
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    # Signed-state and playoff-eligibility are tracked separately (default eligible).
    playoff_eligible = bool(offer.get("playoff_eligible", True))
    contract["playoff_eligible"] = playoff_eligible
    if offer.get("signed_day") is not None:
        contract["signed_day"] = int(offer.get("signed_day") or 0)
    # Extension signed while the current deal still has a season to run: it kicks in
    # on July 1 after that season (current cap hit stays), like the NHL.
    cur = _get(player, "contract", None)
    ctx_ext = str(offer.get("context") or "").lower() in ("extension", "re_sign", "rfa")
    if (
        ctx_ext
        and isinstance(cur, dict)
        and int(cur.get("years_remaining") or 0) >= 1
        and not final_year_now
        and not cur.get("pending_july1_expiry")
        and not getattr(player, "pending_july1_expiry", False)
        and float(cur.get("aav_m") or cur.get("cap_hit_m") or 0) > 0
    ):
        ext = dict(contract)
        ext["source"] = "signed"
        ext["user_signed"] = True
        ext_start = int(cur.get("expiry_year") or (int(season_year) + int(cur.get("years_remaining") or 1)))
        ext["effective_season"] = ext_start
        ext["expiry_year"] = ext_start + int(years)
        cur["pending_extension"] = ext
        cur["extension_aav_m"] = round(aav_m, 3)
        cur["extension_years_remaining"] = int(years)
        try:
            player.playoff_eligible = playoff_eligible
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        _remove_from_unsigned_pools(league, player)
        if session is not None and pid:
            try:
                from services.franchise_offseason import upsert_resign_phase_outcome

                upsert_resign_phase_outcome(
                    session,
                    player_id=pid,
                    phase_status="accepted",
                    name=_player_name(player),
                    terms={
                        "aav_m": aav_m,
                        "years": years,
                        "expiry_year": ext.get("expiry_year"),
                    },
                    last_offer={"aav_m": aav_m, "years": years},
                )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        _notify_contract_result(
            session,
            f"{_player_name(player)} signed the extension: {years} years at ${aav_m:.2f}M AAV. It starts after the current deal.",
        )
        if session is not None:
            _books = cap_books_for_session(session)
            sync_team_cap_fields(
                team,
                league,
                getattr(session, "sim", None),
                season_year=_books["season_year"],
                calendar_cursor=_books["calendar_cursor"],
                regular_season_last_index=_books["regular_season_last_index"],
                count_expiring=_books["count_expiring"],
                opening_day=_books["opening_day"],
            )
        return {
            "ok": True,
            "status": "accepted",
            "signed": True,
            "player_id": _player_id(player),
            "evaluation": eval_result,
            "final_term": years,
            "final_cap_hit": ext.get("cap_hit_m"),
            "expiry_year": ext.get("expiry_year"),
            "contract_type": ext.get("contract_type") or ext.get("type"),
            "pending_extension": True,
            "contract": dict(cur),
            "extension": ext,
            "message": f"Extension signed: {years}y x ${aav_m:.2f}M starts after the current deal (current ${float(cur.get('aav_m') or 0):.2f}M stays this season).",
        }
    apply_contract_to_player(player, contract, season_year)
    if str(offer.get("context") or "").lower() in ("ufa", "free_agency", "fa"):
        # Anyone could have had him for the same money: trade partners remember that for a while.
        try:
            _off = str(getattr(session, "phase", "") or "").lower() in ("offseason", "post_cup")
            if session is None:
                # CPU signings carry no session: a deal whose first year is next season is a summer one.
                _off = _contract_expiry_year(player) - _contract_years_remaining(player) > int(season_year)
            player.fa_signed_mark = {
                "team_id": _team_id(team),
                "season": int(season_year) + (1 if _off else 0),
                "day": 0 if _off else int(getattr(session, "calendar_cursor", 0) or 0),
            }
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    _stamp_signing_club(player, team)
    try:
        player.playoff_eligible = playoff_eligible
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    _remove_from_unsigned_pools(league, player)
    # Negotiated re-sign of an RFA must clear rights or the ghost "Rights" row
    # stays on the Contract Table with a blank ask / stale QO path.
    clear_rfa_rights_for_player(league, _player_id(player), prefer_team=team)

    if offer.get("assign_ahl"):
        team.roster = [p for p in list(_get(team, "roster", None) or []) if p is not player]
        ahl = list(_get(team, "ahl_roster", None) or [])
        if not any(p is player for p in ahl):
            ahl.append(player)
        team.ahl_roster = ahl
        try:
            player.in_minors = True
            player.is_buried = True
            player.roster_location = "ahl"
            player.on_ir = False
            player.on_ltir = False
            player.organizational_status = "minors"
            if isinstance(getattr(player, "contract", None), dict) and (
                offer.get("two_way") or str(offer.get("contract_category") or "").lower() in ("two_way", "nhl_two_way", "two-way")
            ):
                player.contract["two_way"] = True
                player.contract["is_two_way"] = True
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    else:
        roster = list(_get(team, "roster", None) or [])
        if player not in roster:
            roster.append(player)
            team.roster = roster

        # FA / re-sign desks put players on the active NHL list — clear any leftover
        # minors/IR flags that would leave Roster Check pretending the club is short.
        try:
            player.is_buried = False
            player.buried = False
            player.in_minors = False
            player.on_ir = False
            player.on_ltir = False
            player.organizational_status = "signed"
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if offer.get("waive_after_sign") and session is not None:
            try:
                from services.waivers import place_on_waivers

                offer["_waiver_result"] = place_on_waivers(
                    session, team, player, reason="sign_bury", manual=True
                )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        player.team_id = str(_get(team, "team_id", "") or _get(team, "id", ""))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    if session is not None and pid and str(offer.get("context") or "") in ("re_sign", "extension", "ufa", ""):
        try:
            from services.franchise_offseason import upsert_resign_phase_outcome

            upsert_resign_phase_outcome(
                session,
                player_id=pid,
                phase_status="accepted",
                name=_player_name(player),
                terms={
                    "aav_m": aav_m,
                    "years": years,
                    "expiry_year": contract.get("expiry_year"),
                    "ntc": bool(offer.get("ntc")),
                    "nmc": bool(offer.get("nmc")),
                },
                last_offer={
                    "aav_m": aav_m,
                    "years": years,
                    "ntc": bool(offer.get("ntc")),
                    "nmc": bool(offer.get("nmc")),
                    "signing_bonus_m": bonus_m,
                },
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    if session is not None:
        _books = cap_books_for_session(session)
        sync_team_cap_fields(
            team,
            league,
            getattr(session, "sim", None),
            season_year=_books["season_year"],
            calendar_cursor=_books["calendar_cursor"],
            regular_season_last_index=_books["regular_season_last_index"],
            count_expiring=_books["count_expiring"],
            opening_day=_books["opening_day"],
        )
    else:
        sync_team_cap_fields(team, league)
    _waived = (offer.get("_waiver_result") or {}).get("waiver_entry") or {}
    _claimed = bool(_waived.get("claimed_by"))
    _cleared = bool(_waived.get("cleared"))
    if _claimed:
        signed_line = f"{_player_name(player)} signed and was claimed off waivers."
    elif offer.get("assign_ahl") or _cleared:
        signed_line = f"{_player_name(player)} signed and was assigned to the AHL."
    else:
        signed_line = f"{_player_name(player)} signed: {years} years at ${aav_m:.2f}M AAV."
    _notify_contract_result(session, signed_line)
    return {
        "ok": True,
        "status": "accepted",
        "player_id": _player_id(player),
        "contract": contract,
        "evaluation": eval_result,
        "final_term": years,
        "final_cap_hit": contract.get("cap_hit_m"),
        "expiry_year": contract.get("expiry_year"),
        "contract_type": contract.get("contract_type") or contract.get("type"),
        "assigned_to_ahl": bool(offer.get("assign_ahl") or _cleared),
        "waiver_claimed": _claimed,
        "message": (
            f"{_player_name(player)} was claimed off waivers. His contract leaves your books."
            if _claimed
            else (
                f"{_player_name(player)} signed and assigned to the AHL — the bury relief makes the cap hit $0."
                if offer.get("assign_ahl") or _cleared
                else None
            )
        ),
    }


#: Preview interest reads up to this many points off the truth (per player, per day).
AGENT_POKER_FACE_PTS = 4.0


def _agent_poker_face(evaluation: Dict[str, Any], session: Any, player: Any) -> Dict[str, Any]:
    """A preview is the agent's read, not the player's real answer.

    The shown interest carries a fixed per-player, per-day offset, and near the line
    the shown yes/no follows that read. Re-previewing all day can't find his exact floor.
    """
    import zlib

    if not isinstance(evaluation, dict):
        return evaluation
    day = int(getattr(session, "calendar_cursor", 0) or 0) if session is not None else 0
    seed = zlib.crc32(f"poker|{_player_id(player)}|{day}".encode())
    offset = ((seed % 2001) / 1000.0 - 1.0) * AGENT_POKER_FACE_PTS
    true_i = float(evaluation.get("interest") or 0.0)
    cut = float(evaluation.get("accept_cut") or 0.0)
    shown = max(0.0, min(100.0, true_i + offset))
    out = dict(evaluation)
    out["interest"] = round(shown, 1)
    out["interest_range_low"] = round(max(0.0, shown - 5.0), 1)
    out["interest_range_high"] = round(min(100.0, shown + 5.0), 1)
    # An offer that meets his stated ask (term and protection included) is a yes, and
    # the read says so: the poker face blurs the meter, it doesn't turn his ask into a no.
    if cut > 0 and abs(true_i - cut) < AGENT_POKER_FACE_PTS and not out.get("outbid") and not out.get("meets_ask"):
        read_yes = shown >= cut
        out["accepted"] = read_yes
        out["instant_accept"] = bool(read_yes and out.get("instant_accept"))
        out["pending_decision"] = bool(read_yes and not out["instant_accept"])
        if read_yes and not out.get("resolve_days"):
            out["resolve_days"] = 2
    return out


def _offer_feedback_label(evaluation: Dict[str, Any], aav_m: float, years: int) -> str:
    """Descriptive negotiation feedback — no hidden formula leakage."""
    interest = float(evaluation.get("interest") or 0)
    want_aav = float(evaluation.get("want_aav_m") or 0) or 0.01
    want_years = int(evaluation.get("want_years") or 1)
    reason = str(evaluation.get("reason") or "")
    clause_note = str(evaluation.get("clause_note") or "")
    if evaluation.get("outbid"):
        return f"Outbid: {reason}" if reason else "Another club has a better offer"
    if evaluation.get("instant_accept"):
        return "Slam dunk — signing immediately"
    if evaluation.get("pending_decision"):
        days = int(evaluation.get("resolve_days") or 1)
        return f"On the table — decision in about {days} day{'s' if days != 1 else ''}"
    if interest >= 75:
        return "Strong offer"
    if interest >= 62:
        return "Competitive"
    reason_up = reason.upper()
    if "M-NTC" in reason_up or "MODIFIED" in reason_up:
        return clause_note or "Modified no-trade list is a concern"
    if "NMC" in reason_up or ("NTC" in reason_up and "M-NTC" not in reason_up) or "protection" in reason.lower():
        return clause_note or "Clause protection is a concern"
    if "term" in reason.lower() or years < want_years - 1:
        return "Term is a concern"
    if aav_m < want_aav * 0.85:
        return "Salary is a concern"
    if interest < 40:
        return "Player is unwilling to negotiate"
    return "Below expectations"


#: A player takes his qualifying offer when it's at least this share of his RFA ask.
QO_ACCEPT_SHARE = 0.92


def _sign_rfa_one_year(team: Any, player: Any, entry: Dict[str, Any], league: Any, season_year: int,
                       aav_m: float, years: int, source: str, *, sync: bool = True) -> Dict[str, Any]:
    # RFA rights only exist in the summer (re-sign desk -> free agency -> pre-season
    # settle), so every RFA deal covers the season AHEAD, like any July signing
    # (effective season_year+1). It used to expire at season_year+years: a one-year
    # QO, bridge or holdout settlement was read as "ends this July", the pre-season
    # roster sweep expired it, and the player fell back into unqualified rights with
    # no roster spot — a qualified RFA the user held simply vanished.
    start = int(season_year) + 1
    contract = normalize_contract_dict({
        "type": "STANDARD",
        "years": int(years),
        "years_remaining": int(years),
        "aav_m": round(float(aav_m), 3),
        "cap_hit_m": round(float(aav_m), 3),
        "rights_status": "RFA",
        "effective_season": start,
        "expiry_year": start + int(years),
        "source": source,
    })
    apply_contract_to_player(player, contract, start)
    entry["qualified"] = True
    entry.pop("qualified_unsigned", None)
    remove_rfa_rights(team, _player_id(player))
    roster = list(_get(team, "roster", None) or [])
    ahl = list(_get(team, "ahl_roster", None) or [])
    if player not in roster and player not in ahl:
        # NHL only when there's an open spot or he beats the weakest regular at his
        # position group; otherwise the farm (a pile of depth RFAs settling on the
        # NHL list blew the user's roster to 26+).
        def _o(p: Any) -> float:
            try:
                v = p.ovr() if callable(getattr(p, "ovr", None)) else float(getattr(p, "ovr", 0) or 0)
                v = float(v)
                return v * 99.0 if v <= 1.5 else v
            except Exception:
                return 0.0
        def _is_goalie(p: Any) -> bool:
            pos = _get(p, "position", "")
            return str(getattr(pos, "value", pos) or "").upper().startswith("G")
        active = [p for p in roster if not getattr(p, "retired", False) and not getattr(p, "in_minors", False)]
        goalie = _is_goalie(player)
        same = [p for p in active if _is_goalie(p) == goalie]
        to_nhl = len(active) < 23 and (not same or _o(player) >= min(_o(p) for p in same) - 1.0)
        try:
            exempt = bool(is_waiver_exempt(player, team, league))
        except Exception:
            exempt = True
        if to_nhl or not exempt:
            roster.append(player)
            team.roster = roster
            for k, v in (("in_minors", False), ("roster_location", "nhl")):
                try:
                    setattr(player, k, v)
                except Exception:
                    pass
        else:
            ahl.append(player)
            team.ahl_roster = ahl
            for k, v in (("in_minors", True), ("roster_location", "ahl")):
                try:
                    setattr(player, k, v)
                except Exception:
                    pass
    if sync:
        sync_team_cap_fields(team, league)
    return contract


def qualify_rfa(team: Any, player_id: str, league: Any, season_year: int, force: bool = False, *, user: bool = False,
                budget_snap: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Tender the qualifying offer (CBA 10.2).

    A QO is an offer that keeps the club's rights, not a signed contract. Before, it
    signed the player on the spot at 105-110% of his ELC, so a star coming off his
    entry deal was locked at ~$1M for a year with one click, and again every summer
    until 27 (the deal stayed RFA). Now:
    - he signs it only if it's close to what he's worth (depth players, QO_ACCEPT_SHARE);
    - otherwise the user's club holds a tender: rights stay, talks / arbitration /
      offer sheets go on, and an unsigned tender settles at his ask before the season
      (settle_tendered_rfas);
    - a CPU club re-signs him at his RFA ask instead of the QO number.
    """
    entry = find_rfa_rights(team, player_id)
    if not entry:
        return {"ok": False, "reason": "RFA rights not found"}
    player = resolve_rfa_player(entry, league)
    if player is None:
        return {"ok": False, "reason": "Player reference missing"}

    qo = float(entry.get("qualifying_offer_aav_m") or qualifying_offer_aav(entry.get("previous_aav_m") or 0) or LEAGUE_MINIMUM_AAV_M)
    try:
        # A tender is a contract for the coming season: never under that season's minimum
        # ($0.935M QOs were being signed against a $0.95M 2028-29 minimum).
        qo = max(qo, float(league_minimum_aav(league)))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # A qualifying offer becomes a real contract, so it consumes a contract slot — the
    # player is currently held in rfa_rights (off-roster) and re-enters the 50-contract
    # count once signed. Validate the slot before the cap so a full org is told why.
    # CPU summer pass: ``budget_snap`` is the club's opening-day snapshot (the same
    # books _validate_sign_cap reads for an off-roster RFA), kept current here as
    # tenders land. Three full cap rebuilds per QO made the settle day of the
    # re-sign window take ~3 s.
    def _budget_room() -> Tuple[int, float]:
        b = budget_snap or {}
        return (
            int(b.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)) - int(b.get("contract_slots_used", 0)),
            float(b.get("usable_cap_space_m", 0) or 0),
        )

    def _budget_take(aav: float) -> None:
        if budget_snap is not None:
            budget_snap["usable_cap_space_m"] = round(float(budget_snap.get("usable_cap_space_m", 0) or 0) - float(aav), 3)
            budget_snap["contract_slots_used"] = int(budget_snap.get("contract_slots_used", 0)) + 1

    if not force and budget_snap is not None and not user:
        _slots_free, _space = _budget_room()
        if _slots_free <= 0:
            return {"ok": False, "reason": f"Contract slot limit reached ({CONTRACT_SLOTS_LIMIT - _slots_free}/{CONTRACT_SLOTS_LIMIT})"}
        if _space < qo:
            return {"ok": False, "reason": "Insufficient usable cap space"}
    elif not force:
        slot_check = validate_contract_slots(team, league, additional=1)
        if not slot_check.get("ok"):
            return {"ok": False, "reason": slot_check.get("reason"), "contract_slots": slot_check}
        check = _validate_sign_cap(team, qo, league)
        if not check.get("ok"):
            return {"ok": False, "reason": check.get("reason")}

    try:
        # The user's desk and negotiation room price his RFAs in the "re_sign" context;
        # the QO test and the "he's asking" line use that same number for his club.
        want = float(compute_player_demand(player, team, league, context="re_sign" if user else "rfa").get("want_aav_m") or 0.0)
    except Exception:
        want = 0.0
    if want <= 0 or qo >= want * QO_ACCEPT_SHARE:
        # The QO is within ~8% of his ask: he takes it, for the user's club too (it used
        # to sit as a "tender" for the whole summer and settle at camp with no word).
        contract = _sign_rfa_one_year(team, player, entry, league, season_year, qo, 1, "qualifying_offer",
                                      sync=budget_snap is None or user)
        _budget_take(qo)
        return {"ok": True, "status": "signed", "accepted_qo": True, "player_id": player_id, "contract": contract,
                "qualifying_offer_aav_m": round(qo, 3), "want_aav_m": round(want, 3),
                "message": (f"{_player_name(player)} accepted his qualifying offer: 1 year at ${qo:.2f}M"
                            + (f" (he was asking about ${want:.2f}M)." if want > 0 else "."))}
    if user:
        entry["qualified"] = True
        entry["qualified_unsigned"] = True
        entry["tender_aav_m"] = round(qo, 3)
        entry["status"] = "QUALIFIED"
        return {"ok": True, "status": "tendered", "player_id": player_id, "qualifying_offer_aav_m": round(qo, 3),
                "want_aav_m": round(want, 3),
                "message": (f"Qualifying offer tendered (${qo:.2f}M). You hold {_player_name(player)}'s rights. "
                            f"He's asking about ${want:.2f}M: negotiate, take him to arbitration, or match any offer sheet.")}
    # CPU club: re-signs him at his ask (a bridge), not the QO number.
    aav = round(max(qo, want * 0.97), 3)
    years = 2 if _player_age(player) <= 23 else 1
    if not force:
        fits = (_budget_room()[1] >= aav) if budget_snap is not None else bool(_validate_sign_cap(team, aav, league).get("ok"))
        if not fits:
            return {"ok": False, "reason": "Can't fit his RFA ask under the cap"}
    contract = _sign_rfa_one_year(team, player, entry, league, season_year, aav, years, "rfa_bridge",
                                  sync=budget_snap is None)
    _budget_take(aav)
    return {"ok": True, "status": "signed", "player_id": player_id, "contract": contract}


def settle_tendered_rfas(session: Any) -> List[Dict[str, Any]]:
    """Before the season turns, a tendered RFA still unsigned takes a one-year deal at
    his ask (the holdout ends). Never at the QO price: waiting him out isn't a discount."""
    league = getattr(getattr(session, "sim", None), "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    out: List[Dict[str, Any]] = []
    for team in list(_get(league, "teams", None) or []):
        for entry in list(_ensure_rfa_rights_list(team)):
            if not entry.get("qualified_unsigned") or entry.get("arbitration_filed") or entry.get("offer_sheet_pending"):
                continue
            player = resolve_rfa_player(entry, league)
            if player is None:
                continue
            _is_user_club = str(_get(team, "team_id", "") or _get(team, "id", "")) == str(getattr(session, "user_team_id", "") or "")
            try:
                # The user's desk shows his ask in the re_sign context; settle on that same number.
                want = float(compute_player_demand(
                    player, team, league, context="re_sign" if _is_user_club else "rfa",
                ).get("want_aav_m") or 0.0)
            except Exception:
                want = 0.0
            qo_m = float(entry.get("tender_aav_m") or entry.get("qualifying_offer_aav_m") or LEAGUE_MINIMUM_AAV_M)
            aav = round(max(qo_m, want), 3)
            _sign_rfa_one_year(team, player, entry, league, season_year, aav, 1, "rfa_holdout_settled")
            out.append({"player_id": _player_id(player), "name": _player_name(player), "aav_m": aav})
            _emit_contract_storyline(session, f"{_player_name(player)} ends his holdout: 1 year at ${aav:.2f}M", kind="rfa")
            if str(_get(team, "team_id", "") or _get(team, "id", "")) == str(getattr(session, "user_team_id", "") or ""):
                _notify_contract_result(
                    session,
                    f"{_player_name(player)} ended his holdout and signed for 1 year at ${aav:.2f}M "
                    f"(your qualifying offer was ${qo_m:.2f}M; tendered RFAs settle at their ask before camp).",
                )
    return out


def release_rfa_rights(team: Any, player_id: str, league: Any, session: Any = None, *, sync: bool = True) -> Dict[str, Any]:
    entry = find_rfa_rights(team, player_id)
    if not entry:
        return {"ok": False, "reason": "RFA rights not found"}
    player = resolve_rfa_player(entry, league)
    name = _player_name(player) if player is not None else str(
        entry.get("name") if isinstance(entry, dict) else player_id
    )
    snapshot = {
        "player_id": str(player_id),
        "name": name,
        "position": _player_pos(player) if player is not None else (entry.get("position") if isinstance(entry, dict) else None),
        "overall": round(_player_ovr(player)) if player is not None else None,
        "contract_status": "rfa_rights",
        "expiry_status": "RFA",
        "previous_aav_m": entry.get("previous_aav_m") if isinstance(entry, dict) else None,
        "qualifying_offer_aav_m": entry.get("qualifying_offer_aav_m") if isinstance(entry, dict) else None,
    }
    remove_rfa_rights(team, player_id)
    pid = str(player_id or "")
    for attr in ("roster", "ahl_roster", "echl_roster"):
        roster = [
            p for p in list(_get(team, attr, None) or [])
            if _player_id(p) != pid
        ]
        try:
            setattr(team, attr, roster)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if player is not None:
        fa_pool = list(_get(league, "free_agents", None) or [])
        if player not in fa_pool and not any(_player_id(p) == pid for p in fa_pool):
            fa_pool.append(player)
            league.free_agents = fa_pool
        _clear_expired_contract(player)
        try:
            player.rights_status = "UFA"
            player.rights_source = "released"  # a walked RFA is a real UFA; don't reclaim him
            player.pending_july1_expiry = False
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if sync:
        try:
            sync_team_cap_fields(team, league)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if session is not None:
        try:
            session._cached_trade_assets_payload = None
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if session is not None:
        try:
            from services.franchise_offseason import upsert_resign_phase_outcome

            upsert_resign_phase_outcome(
                session,
                player_id=str(player_id),
                phase_status="released",
                snapshot_row=snapshot,
                name=name,
                reason="walked_away",
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return {"ok": True, "player_id": player_id, "status": "released"}


_BUYOUT_PRE_JULY1_STAGES = frozenset({
    "awards", "retirements", "board_of_governors", "salary_cap", "development_report",
    "draft_lottery", "draft_combine", "draft", "draft_review", "prospect_rights", "re_sign",
})


def _team_had_arbitration_award(team: Any) -> bool:
    for p in _all_rostered(team):
        c = normalize_contract_payload(p) or {}
        if str(c.get("source") or "").lower() == "arbitration":
            return True
    return False


def buyout_window_status(session: Any, team: Any = None) -> Tuple[bool, str]:
    """CBA buyout periods: end of the playoffs through June 30, plus the second
    window that opens for a club after an RFA arbitration award."""
    if session is None:
        return True, "ok"
    phase = str(getattr(session, "phase", "") or "").lower()
    if phase == "post_cup":
        return True, "ok"
    if phase == "offseason":
        stage = str(getattr(session, "offseason_stage", "") or "awards")
        if stage in _BUYOUT_PRE_JULY1_STAGES:
            return True, "ok"
        if stage == "free_agency" and team is not None and _team_had_arbitration_award(team):
            return True, "arbitration_window"
        return False, "Buyout window closed: buyouts run from the end of the playoffs to June 30 (or after an arbitration award)"
    return False, "Buyouts are only allowed in the offseason buyout window (after the playoffs through June 30)"


def execute_buyout(team: Any, player: Any, league: Any, season_year: int) -> Dict[str, Any]:
    ok, reason = can_buyout_player(player)
    if not ok:
        return {"ok": False, "reason": reason}
    est = estimate_buyout(player, team=team, league=league, season_year=season_year)
    if int(est.get("years") or 0) <= 0:
        return {"ok": False, "reason": "No contract years left to buy out"}
    aav = player_cap_hit_millions(player)

    buyouts = _get(team, "buyout_cap_hits", None)
    if not isinstance(buyouts, list):
        buyouts = []
    # Per-season charges from the CBA schedule (signing bonuses stay on the
    # books during the original term). Summer buyouts hit the coming season.
    for row in est.get("schedule") or []:
        buyouts.append({
            "season": row["season"],
            "amount_m": row["buyout_cap_hit_m"],
            "player_id": _player_id(player),
            "player_name": _player_name(player),
            "source": "buyout",
        })
        if float(row.get("recapture_m") or 0) > 0:
            buyouts.append({
                "season": row["season"],
                "amount_m": row["recapture_m"],
                "player_id": _player_id(player),
                "player_name": _player_name(player),
                "source": "recapture",
            })
    _set(team, "buyout_cap_hits", buyouts)

    # Minor-leaguers can be bought out too: clear him off every list.
    for attr in ("roster", "ahl_roster", "echl_roster"):
        lst = list(_get(team, attr, None) or [])
        if player in lst:
            lst.remove(player)
            _set(team, attr, lst)

    fa_pool = list(_get(league, "free_agents", None) or [])
    if player not in fa_pool:
        fa_pool.append(player)
        league.free_agents = fa_pool

    try:
        player.contract = None
        player.cap_hit_m = 0
        player.aav_m = 0
        player.in_minors = False
        player.is_buried = False
        # CBA 50.9(e): the club that bought him out can't sign him back for a year.
        # Nothing stopped buy-out-and-re-sign-cheaper before.
        player.bought_out_by_team_id = str(_get(team, "team_id", "") or _get(team, "id", ""))
        player.bought_out_season = int(season_year)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    sync_team_cap_fields(team, league)
    return {"ok": True, "buyout": est, "saved_aav_m": aav}


def execute_waive(team: Any, player: Any, league: Any, *, season_year: Optional[int] = None) -> Dict[str, Any]:
    return expose_player_to_waivers(team, player, league, reason="manual_waive", season_year=season_year)


def execute_bury(team: Any, player: Any, league: Any) -> Dict[str, Any]:
    if is_waiver_required_for_assignment(player, "nhl", "minors", league):
        cleared = str(_get(player, "waiver_status", "") or "").lower() == "cleared"
        if not cleared:
            return {"ok": False, "reason": "waiver_required", "requires_waivers": True}
    return bury_player_contract(team, player, league, skip_waiver_check=True)


def sign_elc(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
    *,
    promote_to_nhl: bool = False,
    offer: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not is_elc_eligible(player):
        if has_true_elc_contract(player):
            return {"ok": True, "contract": normalize_contract_dict(_get(player, "contract", None) or {}), "already_signed": True}
        return {"ok": False, "reason": "Player is not ELC eligible"}

    result = assign_elc_contract(player, team, league, season_year, offer=offer)
    if not result.get("ok"):
        return result

    # Keep signed prospects on reserve list unless promoted to NHL.
    if promote_to_nhl:
        remove_from_reserve_list(team, _player_id(player))
        roster = list(_get(team, "roster", None) or [])
        if player not in roster:
            snap = get_team_cap_snapshot_full(team, league, season_year=season_year)
            if int(snap.get("active_roster_count", 0)) >= int(snap.get("active_roster_max", 23)):
                return {"ok": False, "reason": "ELC signed but active roster is full", "contract": result.get("contract")}
            pool = list(_get(team, "prospect_pool", None) or [])
            if player in pool:
                pool.remove(player)
                team.prospect_pool = pool
            roster.append(player)
            team.roster = roster
            try:
                player.organizational_status = "signed_nhl"
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

    sync_team_cap_fields(team, league)
    return {"ok": True, "contract": result.get("contract")}


def offer_sheet_missing_own_picks(
    league: Any, team: Any, rounds: List[Any], season_year: int
) -> List[int]:
    """Rounds the tendering club cannot pay with its OWN picks (CBA 10.4: no acquired picks).

    Returns [] when the pick registry is unavailable so a missing registry never blocks play.
    """
    need: Dict[int, int] = {}
    for r in rounds or []:
        try:
            need[int(r)] = need.get(int(r), 0) + 1
        except (TypeError, ValueError):
            continue
    if not need or league is None:
        return []
    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
    try:
        from app.sim_engine.trades.trade_pick_registry import get_team_owned_picks

        owned = get_team_owned_picks(league, tid, min_year=int(season_year))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return []
    if not owned:
        return []
    have: Dict[int, int] = {}
    for p in owned:
        if str(p.get("original_team_id") or tid) != tid:
            continue
        rnd = int(p.get("round") or 0)
        have[rnd] = have.get(rnd, 0) + 1
    missing: List[int] = []
    for rnd, cnt in sorted(need.items()):
        if have.get(rnd, 0) < cnt:
            missing.append(rnd)
    return missing


def offer_sheet_trade_off(
    rights_team: Any, player: Any, sheet: Dict[str, Any], league: Any, season_year: int
) -> Tuple[float, float]:
    """(what the player is worth on the sheet's contract, what the compensation picks are worth)."""
    import copy

    from app.sim_engine.trades.trade_value import effective_package_total, evaluate_pick_asset_value, evaluate_player_asset_value

    aav_m, years = float(sheet.get("aav_m") or 0), max(1, int(sheet.get("years") or 1))
    otid = str(sheet.get("offering_team_id") or "")
    other = next((t for t in (_get(league, "teams", None) or []) if _team_id(t) == otid and t is not rights_team), None)
    if other is None:
        other = next((t for t in (_get(league, "teams", None) or []) if t is not rights_team), None)
    ctx = {"season_year": season_year, "league": league}
    signed = copy.copy(player)
    signed.contract = normalize_contract_dict({
        "type": "STANDARD", "years": years, "years_remaining": years, "aav_m": aav_m, "cap_hit_m": aav_m,
        "expiry_year": int(season_year) + years,
    })
    signed.contract_status = "signed"
    row = evaluate_player_asset_value(signed, rights_team, other, league, context=ctx)
    # An unsigned RFA is priced down because he might leave. Matching ends that doubt.
    worth = float(row.get("total") or 0.0) / max(0.5, float(row.get("rights_mult") or 1.0))
    # Money a club can't otherwise spend is not a cost; every dollar over his price is when the cap binds.
    space = float(get_team_cap_snapshot_full(rights_team, league).get("usable_cap_space_m") or 0.0)
    over = max(0.0, aav_m - float(compute_market_value(player, league) or 0.0)) * min(years, 5)
    worth -= over * (1.5 if space - aav_m >= 12.0 else 5.0)
    values, seen = [], {}
    for r in sheet.get("compensation_rounds") or []:
        r = int(r)
        seen[r] = seen.get(r, 0) + 1
        row = {"year": int(season_year) + seen[r], "round": r, "original_team_id": otid, "owner_team_id": otid}
        values.append(float(evaluate_pick_asset_value(row, rights_team, other, league, context=ctx).get("total") or 0.0))
    # Picks are spread over four drafts and most never become him: the same taper trades use,
    # and the same doubt a GM applies when a proven young player is the price.
    risk = 0.68 if _player_ovr(player) >= 80 and _player_age(player) <= 26 else 1.0
    picks = effective_package_total(values, ["pick"] * len(values)) * risk
    return worth, picks


def _clear_cap_room(session: Any, team: Any, need_m: float, keep: Any, season_year: int, *, most: int = 3) -> bool:
    """A CPU club trades its least useful contracts until ``need_m`` fits. Never more than ``most`` moves."""
    league, sim = session.sim.league, session.sim
    if _team_id(team) == str(getattr(session, "user_team_id", "") or "") or not _trades_open(session):
        return False
    team_by_id = dict(getattr(session, "team_by_id", None) or _team_by_id_from_league(league))

    def short() -> float:
        snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
        return float(need_m) - float(snap.get("usable_cap_space_m") or 0.0)

    for _ in range(most):
        gap = short()
        if gap <= 0.0:
            return True
        cands = [
            p for p in _active_roster(team)
            if p is not keep and player_cap_hit_millions(p) >= 1.0 and not has_nmc(p)
            and _player_ovr(p) < _player_ovr(keep) and not is_core_player_protected(p, team, league) and _can_spare(team, p)
        ]
        cands.sort(key=lambda p: max(0.0, _player_ovr(p) - 78.0) ** 1.5 + 6.0 * max(0.0, gap - player_cap_hit_millions(p)))
        room = _clubs_with_room(session, team, season_year)
        if not any(_sell_player(session, team, p, room, team_by_id, season_year, reason="offer_sheet_room", at_least=0.6) for p in cands[:6]):
            return False
    return short() <= 0.0


def cpu_should_match_offer_sheet(
    rights_team: Any, player: Any, sheet: Dict[str, Any], league: Any, session: Any = None
) -> Tuple[bool, str]:
    """CPU match call: is he worth more than the picks, even at that price? Then find the cap room."""
    aav_m = float(sheet.get("aav_m") or 0)
    years = max(1, int(sheet.get("years") or 1))
    season_year = int(getattr(session, "season_calendar_year", 0) or _get(league, "season_year", 0) or 2025)
    try:
        worth, comp = offer_sheet_trade_off(rights_team, player, sheet, league, season_year)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        worth, comp = 0.0, 0.0
    keeper = worth > 0.0 and worth >= comp * 1.05
    if keeper and session is not None and not can_sign_player(rights_team, aav_m, league=league, player=player).get("ok"):
        _clear_cap_room(session, rights_team, aav_m, player, season_year)
    core_young = _player_ovr(player) >= 82 and _player_age(player) <= 25
    if not can_sign_player(rights_team, aav_m, league=league, player=player).get("ok"):
        # A club will clear a little room (a depth trade / waiver) to keep a young core
        # player rather than lose him to a cap-timed sheet.
        short_ok = False
        if core_young:
            try:
                usable = float(get_team_cap_snapshot_full(rights_team, league).get("usable_cap_space_m") or 0.0)
                short_ok = usable + 2.5 >= aav_m
            except Exception:
                short_ok = False
        if not short_ok:
            return False, "cap"
    if not validate_contract_slots(rights_team, league, additional=1).get("ok"):
        return False, "contract_slots"
    market = float(compute_market_value(player, league) or 0.0)
    age = _player_age(player)
    ovr = _player_ovr(player)
    # Surplus per year of control; youth and ceiling make a pricey match tolerable.
    youth = 1.0 + max(0.0, (25 - age)) * 0.04
    surplus = (market * youth - aav_m) * min(years, 5)
    # Picks the club would collect instead (rough $M-equivalent value per round).
    pick_val = {1: 6.0, 2: 2.5, 3: 1.2}
    comp_val = sum(pick_val.get(int(r), 0.0) for r in (sheet.get("compensation_rounds") or []))
    star = ovr >= 84 and age <= 26
    if keeper:
        return True, "worth_more_than_the_picks"
    if star and aav_m <= market * 1.1:
        return True, "core_player"
    if core_young and aav_m <= market * 1.1:
        return True, "core_player"
    if surplus - comp_val * 0.25 >= -0.5 * years and aav_m <= market * 1.2:
        return True, "value"
    return False, "overpay"


def execute_offer_sheet(
    offering_team: Any,
    rights_team: Any,
    player: Any,
    league: Any,
    season_year: int,
    offer: Dict[str, Any],
    *,
    session: Any = None,
) -> Dict[str, Any]:
    aav_m = normalize_money_m(offer.get("aav_m") or 0)
    years = max(1, int(offer.get("years") or 1))
    _sheet_max = cba_max_term(league, own_team=False)
    if years > _sheet_max:
        return {
            "ok": False,
            "status": "invalid",
            "reason": f"CBA limit: offer sheets max out at {_sheet_max} years",
            "max_term": _sheet_max,
        }
    if offering_team is rights_team:
        return {"ok": False, "reason": "You can't tender an offer sheet to your own RFA"}
    if session is not None:
        _ph = str(getattr(session, "phase", "") or "").lower()
        _stage = str(getattr(session, "offseason_stage", "") or "").lower()
        if not (_ph == "offseason" and _stage == "free_agency"):
            return {"ok": False, "reason": "Offer sheets can only be tendered once free agency opens"}
    entry = find_rfa_rights(rights_team, _player_id(player))
    if not entry:
        return {"ok": False, "reason": "RFA rights not found"}
    if not rfa_offer_sheet_eligible(player, entry):
        return {"ok": False, "reason": "Player not offer-sheet eligible (must be 20 or older)"}
    if isinstance(entry.get("offer_sheet_pending"), dict) and str(entry["offer_sheet_pending"].get("status") or "pending") == "pending":
        return {"ok": False, "reason": "He already has an offer sheet pending"}
    bonus_m = round(normalize_money_m(offer.get("signing_bonus_m") or 0), 3)
    _max_sal = league_max_salary_m(league)
    if aav_m < league_minimum_aav(league) - 1e-6:
        return {"ok": False, "reason": f"CBA limit: league minimum salary is ${league_minimum_aav(league):.3f}M"}

    cap_hit = compute_prorated_cap_hit_m(aav_m, years, bonus_m)
    if cap_hit > _max_sal + 1e-6:
        return {"ok": False, "reason": f"CBA limit: max salary is ${_max_sal:.2f}M a year"}
    check = _validate_sign_cap(offering_team, cap_hit, league)
    if not check.get("ok"):
        return {"ok": False, "reason": check.get("reason")}

    # CBA 10.4: compensation uses total value over at most five years. Using the real
    # term let a 7-year sheet drop a whole compensation tier.
    comp_aav = round((aav_m * years + bonus_m) / max(1, min(years, 5)), 3)
    tier_info = offer_sheet_compensation_tier(comp_aav, league)
    # Picks already promised on your other pending sheets can't be promised twice.
    _otid = str(_get(offering_team, "team_id", "") or _get(offering_team, "id", ""))
    _committed = [
        r for sh in list(_get(league, "pending_offer_sheets", None) or [])
        if str(sh.get("offering_team_id") or "") == _otid and str(sh.get("status") or "pending") == "pending"
        for r in (sh.get("compensation_rounds") or [])
    ]
    missing = offer_sheet_missing_own_picks(
        league, offering_team, list(tier_info.get("rounds") or []) + _committed, season_year
    )
    if missing:
        return {
            "ok": False,
            "reason": "Offer sheet compensation must be your own picks: missing "
            + ", ".join(f"round {r}" for r in missing),
            "missing_rounds": missing,
            "compensation_label": tier_info.get("label"),
        }
    # The player has to want it: an RFA signs a sheet the way a UFA signs a deal.
    if session is not None:
        _ev = evaluate_contract_offer(player, offering_team, {**offer, "signing_bonus_m": bonus_m, "_session": session}, league, context="ufa")
        if not _ev.get("accepted") and not _ev.get("pending_decision"):
            return {"ok": False, "status": "rejected", "reason": f"{_player_name(player)} won't sign that sheet: {_ev.get('reason') or 'not enough'}", "evaluation": _ev}
    # Server clock only (a client filed_day could skip the rights holder's match window).
    filed_day = int(
        getattr(session, "fa_market_day", None)
        or getattr(session, "calendar_days_finished", 0)
        or 0
    )
    sheet_id = f"os-{ _player_id(player) }-{filed_day}"
    pending = {
        "offer_sheet_id": sheet_id,
        "player_id": _player_id(player),
        "player_name": _player_name(player),
        "offering_team_id": str(_get(offering_team, "team_id", "") or _get(offering_team, "id", "")),
        "rights_team_id": str(_get(rights_team, "team_id", "") or _get(rights_team, "id", "")),
        "aav_m": aav_m,
        "years": years,
        "signing_bonus_m": bonus_m,
        "compensation_aav_m": comp_aav,
        "compensation_tier": tier_info["tier"],
        "compensation_rounds": list(tier_info.get("rounds") or []),
        "compensation_label": tier_info.get("label"),
        "match_deadline_days": OFFER_SHEET_MATCH_WINDOW_DAYS,
        "filed_day": filed_day,
        "expires_day": filed_day + OFFER_SHEET_MATCH_WINDOW_DAYS,
        "status": "pending",
    }
    entry["offer_sheet_pending"] = dict(pending)
    entry["offer_sheet_eligible"] = True
    sheets = list(_get(league, "pending_offer_sheets", None) or [])
    sheets.append(pending)
    league.pending_offer_sheets = sheets
    if session is not None:
        off_name = str(_get(offering_team, "name", "") or _get(offering_team, "city", "") or "A club")
        _emit_contract_storyline(
            session,
            f"{off_name} files offer sheet on {_player_name(player)} — {years}y/${aav_m:.2f}M AAV",
            kind="offer_sheet",
            severity="high",
        )
    return {"ok": True, "offer_sheet": pending}


#: Club walk-away right applies to awards at or above this share of the cap
#: (CBA 12.10 threshold, indexed: ~$4.54M on an $83.5M cap).
ARBITRATION_WALK_AWAY_CAP_PCT = 0.0544
#: A club-elected award may not fall below this share of the prior salary.
CLUB_ELECTED_FLOOR_PCT = 0.85


def _arbitration_years_of_service(player: Any) -> Tuple[int, int]:
    """(age at first SPC, professional seasons) with sensible fallbacks."""
    age = _player_age(player)
    signed_age = _get(player, "age_at_signing", None) or _get(player, "elc_signed_age", None)
    if signed_age is None:
        c = _get(player, "contract", None)
        signed_age = _get(c, "age_at_signing", None) if c is not None else None
    try:
        signed_age = int(signed_age) if signed_age is not None else None
    except (TypeError, ValueError):
        signed_age = None
    pro = _get(player, "pro_seasons", None) or _get(player, "nhl_seasons", None) or _get(player, "seasons_pro", None)
    try:
        pro = int(pro) if pro is not None else None
    except (TypeError, ValueError):
        pro = None
    if signed_age is None:
        signed_age = max(18, min(age, 19 if pro is None else age - pro))
    if pro is None:
        pro = max(0, age - signed_age)
    return signed_age, pro


def arbitration_eligible(player: Any) -> bool:
    """CBA 12.1(a): service needed by age at first SPC: 18-20 -> 4 yrs, 21 -> 3, 22-23 -> 2, 24+ -> 1."""
    if player is None:
        return False
    signed_age, pro = _arbitration_years_of_service(player)
    if signed_age <= 20:
        need = 4
    elif signed_age == 21:
        need = 3
    elif signed_age <= 23:
        need = 2
    else:
        need = 1
    return pro >= need


def arbitration_walk_away_threshold_m(league: Any = None) -> float:
    return round(ARBITRATION_WALK_AWAY_CAP_PCT * _league_salary_cap_upper_limit(league), 3)


def arbitration_comparables(player: Any, league: Any, *, limit: int = 5) -> List[Dict[str, Any]]:
    """Comparable non-UFA contracts: same position group, similar age and rating."""
    if league is None:
        return []
    pid = _player_id(player)
    pos = _position_bucket(player)
    age = _player_age(player)
    ovr = _player_ovr(player)
    rows: List[Tuple[float, Dict[str, Any]]] = []
    for team in _get(league, "teams", None) or []:
        for p in _get(team, "roster", None) or []:
            if _player_id(p) == pid or _position_bucket(p) != pos:
                continue
            p_age = _player_age(p)
            p_ovr = _player_ovr(p)
            if abs(p_age - age) > 3 or abs(p_ovr - ovr) > 4:
                continue
            c = _get(p, "contract", None)
            src = str(_get(c, "source", "") or "").lower() if c is not None else ""
            if src in ("ufa", "free_agent", "fa"):
                continue  # CBA: UFA deals are not admissible comps
            aav = float(player_cap_hit_millions(p) or 0.0)
            if aav <= LEAGUE_MINIMUM_AAV_M:
                continue
            dist = abs(p_ovr - ovr) * 1.0 + abs(p_age - age) * 0.5
            rows.append((dist, {
                "player_id": _player_id(p),
                "name": _player_name(p),
                "position": _player_pos(p),
                "age": p_age,
                "overall": round(p_ovr),
                "aav_m": round(aav, 3),
                "team_abbrev": _team_abbrev(team),
            }))
    rows.sort(key=lambda r: r[0])
    return [r[1] for r in rows[:limit]]


def compute_arbitration_award(
    player: Any,
    team: Any,
    league: Any,
    *,
    team_offer_m: float,
    player_ask_m: float,
    season_year: int,
    comps: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[float, int]:
    """Arbitration award: production 0.30 + comps 0.30 + market 0.20 + age_fit 0.10 + cap 0.10.

    Result is clamped between the two submissions. Younger players on reasonable
    awards may receive two-year deals; older / rich awards stay one year.
    """
    team_offer = float(team_offer_m or LEAGUE_MINIMUM_AAV_M)
    player_ask = float(player_ask_m or team_offer)
    lo, hi = (team_offer, player_ask) if player_ask >= team_offer else (player_ask, team_offer)
    market = compute_market_value(player, league)
    if comps is None:
        comps = arbitration_comparables(player, league)
    comp_avg = (
        sum(float(c.get("aav_m") or 0) for c in comps) / len(comps) if comps else market
    )
    prod = _player_production_score(player)
    age = _player_age(player)
    age_fit = max(0.0, min(1.0, 1.0 - abs(age - 26) / 12.0))
    try:
        snap = get_team_cap_snapshot_full(team, league)
        usable = float(snap.get("usable_cap_space_m", 0) or 0)
        cap_situation = max(0.0, min(1.0, usable / max(1.0, hi)))
    except Exception:
        cap_situation = 0.5
    base = (
        0.30 * (lo + (hi - lo) * prod)
        + 0.30 * max(lo, min(hi, comp_avg))
        + 0.20 * max(lo, min(hi, market))
        + 0.10 * (lo + (hi - lo) * age_fit)
        + 0.10 * (lo + (hi - lo) * cap_situation)
    )
    var = random.Random(
        _stable_seed(("arb", _player_id(player), int(season_year))) & 0xFFFFFFFF
    ).uniform(-0.03, 0.03)
    award = round(min(hi, max(lo, base * (1.0 + var))), 3)
    years = 2 if (age <= 27 and award <= market * 1.1) else 1
    return award, years


def execute_arbitration_file(
    team: Any,
    player_id: str,
    player_ask_m: float,
    *,
    elected_by: str = "player",
    term_years: Optional[int] = None,
    league: Any = None,
) -> Dict[str, Any]:
    """File for salary arbitration. ``elected_by``: "player" (player-elected) or "club"."""
    entry = find_rfa_rights(team, player_id)
    if not entry:
        return {"ok": False, "reason": "RFA rights not found"}
    player = resolve_rfa_player(entry, league)
    eligible = arbitration_eligible(player) if player is not None else bool(entry.get("arbitration_eligible"))
    entry["arbitration_eligible"] = eligible
    if not eligible:
        return {"ok": False, "reason": "Not arbitration eligible (not enough pro service for his signing age)"}
    if entry.get("arbitration_filed"):
        return {"ok": False, "reason": "Arbitration already filed"}
    side = "club" if str(elected_by or "").lower() == "club" else "player"
    prev = float(entry.get("previous_aav_m") or LEAGUE_MINIMUM_AAV_M)
    market = compute_market_value(player, league) if player is not None else prev
    qo = float(entry.get("qualifying_offer_aav_m") or LEAGUE_MINIMUM_AAV_M)
    ask = normalize_money_m(player_ask_m) if player_ask_m else 0.0
    if ask <= 0:
        ask = max(qo, market * 1.12)
    team_offer = qo
    if side == "club":
        # Club-elected: the club submits ~90% of market but never under 85% of last salary.
        team_offer = max(min(qo, market * 0.9), prev * CLUB_ELECTED_FLOOR_PCT, LEAGUE_MINIMUM_AAV_M)
        ask = max(qo, market * 1.12)
    # The non-electing side picks the term (CBA 12.9); 0 = arbitrator decides.
    years = int(term_years or 0)
    if years not in (1, 2):
        years = 0
    entry["arbitration_filed"] = True
    entry["arbitration_elected_by"] = side
    entry["arbitration_term_years"] = years or None
    entry["player_ask_m"] = round(max(ask, team_offer), 3)
    entry["team_offer_m"] = round(team_offer, 3)
    entry.pop("arbitration_hearing", None)
    return {"ok": True, "arbitration": {k: entry.get(k) for k in (
        "player_id", "team_offer_m", "player_ask_m", "arbitration_filed",
        "arbitration_elected_by", "arbitration_term_years",
    )}}


def execute_arbitration_hearing(team: Any, player_id: str, league: Any, season_year: int) -> Dict[str, Any]:
    """Run (or return) the hearing: comps, the award between the submissions, walk-away right."""
    entry = find_rfa_rights(team, player_id)
    if not entry or not entry.get("arbitration_filed"):
        return {"ok": False, "reason": "Arbitration not filed"}
    cached = entry.get("arbitration_hearing")
    if isinstance(cached, dict) and cached.get("award_aav_m"):
        return {"ok": True, "hearing": dict(cached)}
    player = resolve_rfa_player(entry, league)
    if player is None:
        return {"ok": False, "reason": "Player missing"}
    team_offer = float(entry.get("team_offer_m") or LEAGUE_MINIMUM_AAV_M)
    player_ask = float(entry.get("player_ask_m") or team_offer)
    comps = arbitration_comparables(player, league)
    award, years = compute_arbitration_award(
        player, team, league,
        team_offer_m=team_offer, player_ask_m=player_ask,
        season_year=season_year, comps=comps,
    )
    side = str(entry.get("arbitration_elected_by") or "player")
    if side == "club":
        award = max(award, round(float(entry.get("previous_aav_m") or 0) * CLUB_ELECTED_FLOOR_PCT, 3))
    chosen = entry.get("arbitration_term_years")
    if chosen in (1, 2):
        years = int(chosen)
    threshold = arbitration_walk_away_threshold_m(league)
    hearing = {
        "player_id": str(player_id),
        "name": _player_name(player),
        "elected_by": side,
        "team_offer_m": round(team_offer, 3),
        "player_ask_m": round(player_ask, 3),
        "award_aav_m": award,
        "award_years": years,
        "comparables": comps,
        "comparable_avg_m": round(sum(c["aav_m"] for c in comps) / len(comps), 3) if comps else None,
        "walk_away_threshold_m": threshold,
        # Only player-elected awards can be walked away from (CBA 12.10).
        "walk_away_allowed": side == "player" and award >= threshold,
        "season_year": int(season_year),
    }
    entry["arbitration_hearing"] = hearing
    entry["award_aav_m"] = award
    entry["award_years"] = years
    return {"ok": True, "hearing": dict(hearing)}


def execute_arbitration_settle(
    team: Any,
    player_id: str,
    league: Any,
    season_year: int,
    *,
    walk_away: bool = False,
    session: Any = None,
) -> Dict[str, Any]:
    entry = find_rfa_rights(team, player_id)
    if not entry or not entry.get("arbitration_filed"):
        return {"ok": False, "reason": "Arbitration not filed"}
    player = resolve_rfa_player(entry, league)
    if player is None:
        return {"ok": False, "reason": "Player missing"}

    heard = execute_arbitration_hearing(team, player_id, league, season_year)
    if not heard.get("ok"):
        return heard
    hearing = heard["hearing"]
    award = float(hearing["award_aav_m"])
    years = int(hearing["award_years"])
    if walk_away:
        if not hearing.get("walk_away_allowed"):
            return {
                "ok": False,
                "reason": f"Walk-away only applies to player-elected awards of ${hearing['walk_away_threshold_m']:.2f}M or more",
                "hearing": hearing,
            }
        rel = release_rfa_rights(team, player_id, league, session)
        if not rel.get("ok"):
            return rel
        return {"ok": True, "outcome": "walked_away", "hearing": hearing}

    contract = normalize_contract_dict({
        "type": "STANDARD", "years": years, "years_remaining": years,
        "aav_m": award, "cap_hit_m": award, "rights_status": "RFA",
        "expiry_year": int(season_year) + years, "source": "arbitration",
    })
    apply_contract_to_player(player, contract, season_year)
    remove_rfa_rights(team, player_id)
    roster = list(_get(team, "roster", None) or [])
    if player not in roster:
        roster.append(player)
        team.roster = roster
    sync_team_cap_fields(team, league)
    return {"ok": True, "outcome": "awarded", "award_aav_m": award, "award_years": years, "hearing": hearing}


def run_player_arbitration_elections(session: Any) -> List[Dict[str, Any]]:
    """Unsigned, qualified, eligible RFAs of the user's club file player-elected arbitration.

    Cheap: only walks the user's rights list, and never re-files.
    """
    league = getattr(getattr(session, "sim", None), "league", None)
    team = (getattr(session, "team_by_id", None) or {}).get(str(getattr(session, "user_team_id", "") or ""))
    if league is None or team is None:
        return []
    filed: List[Dict[str, Any]] = []
    for entry in list(_ensure_rfa_rights_list(team)):
        if entry.get("arbitration_filed") or not entry.get("qualified") or entry.get("offer_sheet_pending"):
            continue
        player = resolve_rfa_player(entry, league)
        if player is None or not arbitration_eligible(player):
            continue
        # Players who see real upside over the QO take it to a hearing.
        market = compute_market_value(player, league)
        if market < float(entry.get("qualifying_offer_aav_m") or 0) * 1.15:
            continue
        res = execute_arbitration_file(team, entry.get("player_id"), market * 1.15, elected_by="player", league=league)
        if res.get("ok"):
            filed.append(res["arbitration"])
            _emit_contract_storyline(
                session,
                f"{_player_name(player)} files for salary arbitration (asking ${market * 1.15:.2f}M)",
                kind="arbitration",
                severity="high",
            )
            try:
                from services.user_season_alerts import _popup

                _popup(session, f"arb:{_player_id(player)}:{getattr(session, 'season_calendar_year', 0)}", {
                    "headline": f"{_player_name(player)} takes you to arbitration",
                    "summary": f"He wants ${market * 1.15:.1f}M. Make your case at the hearing, or settle before it starts. If you do nothing, the ruling comes at the end of the summer.",
                    "source_label": "Contracts", "theme": "warning", "event_type": "arbitration", "summer": True, "player_id": _player_id(player),
                    "actions": [{"id": "open_hearing", "label": "Go to the hearing", "player_id": _player_id(player), "primary": True}],
                })
            except Exception:
                _swallowed_log.debug("arbitration popup failed", exc_info=True)
    return filed


# ---------------------------------------------------------------------------
# Contract expiry / tick
# ---------------------------------------------------------------------------

_OLD_DEAL_GRID_KEYS = frozenset({
    "season_cap_hits",
    "nhl_salary_by_year_m",
    "minor_salary_by_year_m",
    "signing_bonus_by_year_m",
    "performance_bonus_by_year_m",
    "clause_by_year",
    "start_year",
    "deal_start",
    "signed_day",
})


def activate_pending_extension(player: Any, season_year: int) -> bool:
    """Swap in a signed extension when the current contract's final season is done."""
    c = _get(player, "contract", None)
    if not isinstance(c, dict) or not isinstance(c.get("pending_extension"), dict):
        return False
    ext = dict(c.pop("pending_extension") or {})
    years = int(ext.get("years") or ext.get("years_remaining") or 0)
    aav = float(ext.get("aav_m") or ext.get("cap_hit_m") or 0)
    if years <= 0 or aav <= 0:
        return False
    # The old deal's per-season grids describe the old deal. Carrying them over
    # let the term sync re-read the old Spotrac cap grid, so a 4-year extension
    # came out as the old term (or one year) at the old salary.
    new = {
        k: v for k, v in c.items()
        if k not in _OLD_DEAL_GRID_KEYS and k not in ("extension_aav_m", "extension_years_remaining")
    }
    new.update({k: v for k, v in ext.items() if k not in ("years",)})
    new["effective_season"] = int(ext.get("effective_season") or (int(season_year) + 1))
    new["aav_m"] = round(aav, 3)
    new["cap_hit_m"] = round(float(ext.get("cap_hit_m") or aav), 3)
    new["years"] = years
    new["years_remaining"] = years
    new["expiry_year"] = int(ext.get("expiry_year") or (int(season_year) + 1 + years))
    new.pop("pending_july1_expiry", None)
    new["contract_type"] = str(ext.get("contract_type") or "STANDARD")
    new["rights_status"] = str(ext.get("rights_status") or "UFA")
    apply_contract_to_player(player, new, int(season_year) + 1)
    try:
        setattr(player, "pending_july1_expiry", False)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return True


def _off_injured_list(team: Any, player: Any) -> None:
    """A man whose deal ran out while hurt is no longer on that club's injured list.

    He stayed on it, so the market took him for a rostered player and dropped him, and in October
    the list was wiped: a hurt free agent ended up nowhere at all."""
    pid = _player_id(player)
    for attr in ("injured_reserve", "ltir", "ir_list"):
        rows = getattr(team, attr, None)
        if not isinstance(rows, list) or not rows:
            continue
        rows[:] = [
            r for r in rows
            if r is not player and str((r.get("player_id") if isinstance(r, dict) else _player_id(r)) or "") != str(pid)
        ]


def handle_player_contract_expiry(
    player: Any,
    team: Any,
    league: Any,
    season_year: int,
    *,
    defer_july1_ufa: bool = False,
    force_expire: bool = False,
) -> str:
    """Returns 'kept', 'ufa', or 'rfa_rights'.

    When ``defer_july1_ufa`` is set (salary-cap stage), final-year UFAs stay on the
    roster with ``pending_july1_expiry`` so clubs can still negotiate extensions
    through the re-sign desk until Free Agency / July 1. RFAs still expire into
    rights immediately so qualifying offers can run. Call again with
    ``force_expire=True`` (or ``expire_pending_july1_contracts``) to burn them.
    """
    c = _get(player, "contract", None)
    if c is None and not has_active_contract(player):
        return "kept"

    if force_expire:
        if isinstance(c, dict) and isinstance(c.get("pending_extension"), dict):
            if activate_pending_extension(player, season_year):
                return "kept"
        if isinstance(c, dict):
            try:
                c["years_remaining"] = 0
                c.pop("pending_july1_expiry", None)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        elif c is not None:
            try:
                if hasattr(c, "years_remaining"):
                    c.years_remaining = 0
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            setattr(player, "pending_july1_expiry", False)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    else:
        yrs_before = _contract_years_remaining(player)
        norm_peek = normalize_contract_payload(player)
        rights_peek = resolved_rights_status(player, norm_peek)
        ctype_peek = str(norm_peek.get("type") or norm_peek.get("contract_type") or "").upper()
        is_rfa = rights_peek == "RFA" or ctype_peek == "RFA_BRIDGE"
        if _contract_type_of(c) in MINOR_CONTRACT_TYPES:
            # An AHL-only or ECHL deal carries no NHL qualifying offer. It waits for July 1,
            # so the farm desk (services/farm_desk.py) can renew or upgrade it first.
            is_rfa = False

        # An already-signed extension takes over when the current deal's last season ends
        # (July 1 like the NHL): new AAV/term, no trip to the re-sign desk or free agency.
        if yrs_before == 1 and isinstance(c, dict) and isinstance(c.get("pending_extension"), dict):
            if activate_pending_extension(player, season_year):
                return "kept"
        # Keep final-year UFAs signed until July 1 / Free Agency for extensions.
        if defer_july1_ufa and yrs_before == 1 and not is_rfa:
            if isinstance(c, dict):
                try:
                    c["pending_july1_expiry"] = True
                    c["years_remaining"] = 1
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            try:
                setattr(player, "pending_july1_expiry", True)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            return "kept"

        if c is not None and hasattr(c, "tick_year"):
            try:
                c.tick_year()
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        elif isinstance(c, dict):
            try:
                advance_dict_contract_one_season(c, int(season_year))
            except Exception:
                try:
                    c["years_remaining"] = max(0, int(c.get("years_remaining", 0)) - 1)
                except (TypeError, ValueError):
                    c["years_remaining"] = 0

    yrs = _contract_years_remaining(player)
    if yrs > 0:
        return "kept"

    norm = normalize_contract_payload(player)
    rights = resolved_rights_status(player, norm)
    ctype = str(norm.get("type") or norm.get("contract_type") or "").upper()
    if rights == "RFA" or ctype == "RFA_BRIDGE":
        add_rfa_rights(team, player, season_year, league)
        _clear_expired_contract(player)
        try:
            setattr(player, "pending_july1_expiry", False)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        _off_injured_list(team, player)
        return "rfa_rights"

    _off_injured_list(team, player)
    fa_pool = list(_get(league, "free_agents", None) or [])
    if player not in fa_pool:
        fa_pool.append(player)
        league.free_agents = fa_pool
    _clear_expired_contract(player)
    try:
        player.rights_status = "UFA"
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        setattr(player, "pending_july1_expiry", False)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # Home-team exclusive window: former club gets first crack on the re-sign desk
    # before open free agency. Tag so the desk / market can find them.
    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
    try:
        if tid:
            player.ufa_from_team_id = tid
            player.previous_nhl_team_id = tid
            player.ufa_exclusive = True
            player.ufa_exclusive_season = int(season_year)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return "ufa"


def _offseason_move_lock_reason(session: Any) -> Optional[str]:
    try:
        from services.roster_moves import offseason_move_lock

        return offseason_move_lock(session)
    except Exception:
        return None


def _note_user_org_expiries(session: Any, league: Any, rows: List[Dict[str, Any]], where: Dict[str, str]) -> None:
    """July 1: tell the GM which of his players' deals ran out (AHL / ECHL included).

    Farm players used to drop off the AHL list at the rollover with no line anywhere."""
    uid = str(getattr(session, "user_team_id", "") or "")
    mine = [r for r in rows if str(r.get("team_id") or "") == uid]
    if not mine:
        return
    lvl = {"roster": "NHL", "ahl_roster": "AHL", "echl_roster": "ECHL"}
    parts = []
    for r in mine:
        tag = lvl.get(where.get(str(r.get("player_id") or ""), ""), "")
        status = "RFA rights kept" if r.get("outcome") == "rfa_rights" else "free agent"
        parts.append(f"{r.get('name')} ({tag + ', ' if tag else ''}{status})")
    farm = [p for p in parts if "(AHL" in p or "(ECHL" in p]
    text = f"July 1: {len(mine)} contract{'s' if len(mine) != 1 else ''} expired — " + ", ".join(parts[:30]) + "."
    try:
        session.timeline.append("CONTRACTS: " + text)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        notes = list(getattr(session, "notifications", None) or [])
        notes.append({"title": "Contracts expired", "headline": "Contracts expired", "text": text,
                      "source": "contracts", "day": int(getattr(session, "calendar_cursor", 0) or 0)})
        session.notifications = notes[-180:]
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.franchise_sim import _append_showcase_popup

        _append_showcase_popup(session, f"july1_expiry:{getattr(session, 'season_calendar_year', '')}", {
            "kind": "contracts", "source_label": "Contracts", "theme": "info", "is_user_team": True, "team_id": uid,
            "headline": f"{len(mine)} of your contracts expired on July 1"
            + (f" ({len(farm)} from the farm)" if farm else ""),
            "summary": ", ".join(parts[:14]) + (" …" if len(parts) > 14 else "")
            + ". RFAs stay on your rights list; free agents can be re-signed on the open market.",
        })
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def expire_pending_july1_contracts(session: Any) -> Dict[str, Any]:
    """Burn deferred final-year UFAs when Free Agency / July 1 opens."""
    if bool(getattr(session, "july1_contracts_expired", False)):
        return {
            "expired_ufas": [],
            "expired_rfas": [],
            "skipped": True,
            "reason": "july1_already_expired",
        }

    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None) if sim is not None else None
    if league is None:
        return {"expired_ufas": [], "expired_rfas": [], "ok": False, "reason": "no_league"}

    try:
        # The GM's own farm deals renew first, so they never reach the market by accident.
        from services.farm_desk import auto_sign_farm

        auto_sign_farm(session)
    except Exception:
        _swallowed_log.exception("farm auto-sign failed")

    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    expired_ufas: List[Dict[str, Any]] = []
    expired_rfas: List[Dict[str, Any]] = []
    _where: Dict[str, str] = {}
    _uid = str(getattr(session, "user_team_id", "") or "")
    for _t in list(getattr(league, "teams", None) or []):
        if str(_get(_t, "team_id", "") or "") != _uid:
            continue
        for _attr in ("roster", "ahl_roster", "echl_roster"):
            for _p in list(getattr(_t, _attr, None) or []):
                _where[_player_id(_p)] = _attr

    def _is_pending(player: Any) -> bool:
        if bool(getattr(player, "pending_july1_expiry", False)):
            return True
        c = _get(player, "contract", None)
        return bool(isinstance(c, dict) and c.get("pending_july1_expiry"))

    for team in list(getattr(league, "teams", None) or []):
        for attr in ("roster", "ahl_roster", "echl_roster"):
            roster = list(getattr(team, attr, None) or [])
            if not roster:
                continue
            kept: List[Any] = []
            for p in roster:
                if getattr(p, "retired", False):
                    continue
                if not _is_pending(p):
                    kept.append(p)
                    continue
                if _contract_years_remaining(p) > 1:
                    _clear_stale_july1_flag(p)
                    kept.append(p)
                    continue
                outcome = handle_player_contract_expiry(
                    p, team, league, season_year, force_expire=True
                )
                if outcome == "kept":
                    kept.append(p)
                    continue
                row = {
                    "player_id": _player_id(p),
                    "name": _player_name(p),
                    "team_id": str(_get(team, "team_id", "") or ""),
                    "outcome": outcome,
                }
                if outcome == "rfa_rights":
                    expired_rfas.append(row)
                else:
                    expired_ufas.append(row)
            setattr(team, attr, kept)

    # Contracts already at 0 years that never got the July 1 flag were staying
    # on the roster, so the open market could come up empty.
    for team in list(getattr(league, "teams", None) or []):
        for attr in ("roster", "ahl_roster", "echl_roster"):
            roster = list(getattr(team, attr, None) or [])
            if not roster:
                continue
            kept = []
            changed = False
            for p in roster:
                if getattr(p, "retired", False) or getattr(p, "deceased", False):
                    continue
                c = _get(p, "contract", None)
                if not isinstance(c, dict) or "years_remaining" not in c:
                    kept.append(p)
                    continue
                try:
                    yrs_left = int(c.get("years_remaining") or 0)
                except (TypeError, ValueError):
                    kept.append(p)
                    continue
                if _is_pending(p) or yrs_left > 0:
                    kept.append(p)
                    continue
                if isinstance(c.get("pending_extension"), dict):
                    if activate_pending_extension(p, season_year):
                        kept.append(p)
                        changed = True
                        continue
                outcome = handle_player_contract_expiry(p, team, league, season_year, force_expire=True)
                changed = True
                if outcome == "kept":
                    kept.append(p)
                    continue
                row = {
                    "player_id": _player_id(p),
                    "name": _player_name(p),
                    "team_id": str(_get(team, "team_id", "") or ""),
                    "outcome": outcome,
                }
                if outcome == "rfa_rights":
                    expired_rfas.append(row)
                else:
                    expired_ufas.append(row)
            if changed:
                setattr(team, attr, kept)

    # Refresh cached cap mirrors league-wide now that deferred UFAs/RFAs are
    # actually off the books, so usable_cap_space_m (and any code still
    # reading the team.cap_space / cap_snapshot mirrors) reflects the freed
    # room immediately rather than a stale pre-July-1 snapshot.
    for team in list(getattr(league, "teams", None) or []):
        try:
            sync_team_cap_fields(team, league, sim, season_year=season_year)
        except Exception:
            continue

    try:
        session.july1_contracts_expired = True
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        _note_user_org_expiries(session, league, expired_ufas + expired_rfas, _where)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {
        "expired_ufas": expired_ufas,
        "expired_rfas": expired_rfas,
        "expired_ufa_count": len(expired_ufas),
        "expired_rfa_count": len(expired_rfas),
    }


def _has_pending_extension(player: Any) -> bool:
    c = _get(player, "contract", None)
    if not isinstance(c, dict) or not isinstance(c.get("pending_extension"), dict):
        return False
    ext = c.get("pending_extension") or {}
    return float(ext.get("aav_m") or ext.get("cap_hit_m") or 0) > 0


def _contract_expiry_year(player: Any) -> int:
    c = _get(player, "contract", None)
    if c is None:
        return 0
    # Bootstrap deals are _GeneratedContract objects, not dicts. Reading 0 here
    # made every 1-year-left object deal look like this July's UFA (the FA note
    # said the club let a player go whose deal ran another season).
    try:
        return int(_get(c, "expiry_year", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _walks_without_new_deal(player: Any, season_year: int) -> bool:
    """True when this player was not re-signed and their deal dies this July.

    A stored extension does not by itself keep the old year on the books. The
    roster pass swaps that extension in before anyone is released.
    """
    c = _get(player, "contract", None)
    pending = bool(getattr(player, "pending_july1_expiry", False))
    if isinstance(c, dict):
        pending = pending or bool(c.get("pending_july1_expiry"))
    return is_current_ufa_class(
        years_remaining=_contract_years_remaining(player),
        expiry_year=_contract_expiry_year(player),
        season_year=int(season_year),
        pending_july1=pending,
        extension_signed=False,
    )


def _unsigned_entering_season(player: Any, season_year: int) -> bool:
    """True when the contract on file does not cover the season already underway."""
    if _has_pending_extension(player):
        return False
    c = _get(player, "contract", None)
    if c is None and not has_active_contract(player):
        return False
    years = _contract_years_remaining(player)
    expiry = _contract_expiry_year(player)
    start = 0
    src = ""
    if isinstance(c, dict):
        try:
            start = int(c.get("effective_season") or c.get("start_year") or c.get("deal_start") or 0)
        except (TypeError, ValueError):
            start = 0
        src = str(c.get("source") or "").lower()
    signed_for_this_year = src in ("signed", "re_sign", "user") or bool(getattr(player, "user_signed", False))
    if signed_for_this_year and years >= 1 and (start >= int(season_year) or expiry > int(season_year)):
        return False
    pending = bool(getattr(player, "pending_july1_expiry", False))
    if isinstance(c, dict):
        pending = pending or bool(c.get("pending_july1_expiry"))
    if years > 1 and not pending:
        return False
    if expiry > int(season_year):
        return False
    if expiry <= 0:
        return years <= 0
    return True


def _park_unsigned_player(player: Any, team: Any, league: Any, season_year: Optional[int] = None) -> None:
    """Roster slot is gone. Keep them in the free-agent pool if they are not already filed."""
    pid = _player_id(player)
    _off_injured_list(team, player)
    for row in list(_get(team, "rfa_rights", None) or []):
        if isinstance(row, dict) and str(row.get("player_id") or "") == pid:
            _clear_expired_contract(player)
            return
    fa_pool = list(_get(league, "free_agents", None) or [])
    if not any(_player_id(p) == pid for p in fa_pool):
        fa_pool.append(player)
        try:
            league.free_agents = fa_pool
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    _clear_expired_contract(player)
    try:
        player.rights_status = "UFA"
        player.pending_july1_expiry = False
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # Same former-club tag the normal expiry path sets. Without it the CPU
    # own-UFA re-sign pass cannot see the player and every star hits the market.
    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
    if tid:
        # Always this club: a stale tag from an earlier summer sent him to the wrong desk.
        try:
            player.ufa_from_team_id = tid
            player.previous_nhl_team_id = tid
            if season_year:
                player.ufa_exclusive_season = int(season_year)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


def _resign_phase_status(session: Any, player_id: str) -> str:
    outcomes = getattr(session, "resign_phase_outcomes", None) or {}
    if not isinstance(outcomes, dict):
        return ""
    row = outcomes.get(str(player_id or ""))
    if not isinstance(row, dict):
        return ""
    return str(row.get("phase_status") or "").lower()


def _drop_unsigned_from_org_lists(session: Any, should_drop: Any) -> Dict[str, Any]:
    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None) if sim is not None else None
    if league is None:
        return {"released": 0, "user_released": [], "cap_freed_m": 0.0}
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    released = 0
    user_released: List[Dict[str, Any]] = []
    still_rostered: set = set()
    for team in list(_get(league, "teams", None) or []):
        tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
        for attr in ("roster", "ahl_roster", "echl_roster"):
            roster = list(_get(team, attr, None) or [])
            if not roster:
                continue
            kept: List[Any] = []
            changed = False
            for p in roster:
                if getattr(p, "retired", False):
                    changed = True
                    continue
                pid = _player_id(p)
                if not should_drop(p):
                    kept.append(p)
                    if pid:
                        still_rostered.add(pid)
                    continue
                if _has_pending_extension(p) and activate_pending_extension(p, season_year):
                    kept.append(p)
                    if pid:
                        still_rostered.add(pid)
                    changed = True
                    continue
                hit = float(player_cap_hit_millions(p) or 0)
                outcome = handle_player_contract_expiry(
                    p, team, league, season_year, force_expire=True
                )
                changed = True
                if outcome == "kept" and not should_drop(p):
                    kept.append(p)
                    if pid:
                        still_rostered.add(pid)
                    continue
                if outcome == "kept":
                    _park_unsigned_player(p, team, league, season_year)
                released += 1
                if tid and tid == user_tid:
                    user_released.append({
                        "player_id": pid,
                        "name": _player_name(p),
                        "cap_hit_m": round(hit, 2),
                        "list": attr,
                    })
            if changed:
                setattr(team, attr, kept)
        try:
            sync_team_cap_fields(team, league, sim, season_year=season_year)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    if still_rostered:
        fas = [
            p for p in list(_get(league, "free_agents", None) or [])
            if _player_id(p) not in still_rostered
        ]
        try:
            league.free_agents = fas
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        for team in list(_get(league, "teams", None) or []):
            rights = [
                row for row in list(_get(team, "rfa_rights", None) or [])
                if not (isinstance(row, dict) and str(row.get("player_id") or "") in still_rostered)
            ]
            try:
                team.rfa_rights = rights
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    cap_freed = round(sum(float(row.get("cap_hit_m") or 0) for row in user_released), 2)
    try:
        session._cached_trade_assets_payload = None
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return {"released": released, "user_released": user_released, "cap_freed_m": cap_freed}


def release_unresigned_free_agents(session: Any) -> Dict[str, Any]:
    """Take unsigned July free agents off every roster before the next season.

    Re-sign and July 1 are supposed to do this. Players whose deal was still
    the old contract stayed on the list into October and kept last year's hit.
    A desk status of released means the club already let them walk, even if the
    contract row still shows a year left.
    """
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    try:
        if not bool(getattr(session, "july1_contracts_expired", False)):
            expire_pending_july1_contracts(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    def _should(player: Any) -> bool:
        pid = _player_id(player)
        status = _resign_phase_status(session, pid)
        if status == "accepted":
            return False
        if status == "released":
            # The desk mark outlives the summer: he may have signed somewhere since (or back
            # here off the market), and a new deal is a new deal.
            mark = getattr(player, "fa_signed_mark", None)
            if isinstance(mark, dict) and int(mark.get("season") or 0) > season_year:
                return _walks_without_new_deal(player, season_year)
            return True
        return _walks_without_new_deal(player, season_year)

    dropped = _drop_unsigned_from_org_lists(session, _should)
    if dropped.get("user_released"):
        names = ", ".join(
            f"{row.get('name') or 'Player'} (${float(row.get('cap_hit_m') or 0):.2f}M)"
            for row in dropped["user_released"][:8]
        )
        extra = len(dropped["user_released"]) - 8
        if extra > 0:
            names = f"{names}, and {extra} more"
        try:
            session.fa_cap_release_note = {
                "players": list(dropped["user_released"]),
                "cap_freed_m": dropped.get("cap_freed_m") or 0,
                "text": (
                    f"{len(dropped['user_released'])} unsigned player"
                    f"{'' if len(dropped['user_released']) == 1 else 's'} left the roster. "
                    f"${float(dropped.get('cap_freed_m') or 0):.2f}M came off the books: {names}."
                ),
            }
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return dropped


def release_leftover_unsigned_agents(session: Any) -> Dict[str, Any]:
    """Drop unsigned players who are already on next year's roster with the old hit."""
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    return _drop_unsigned_from_org_lists(
        session, lambda p: _unsigned_entering_season(p, season_year)
    )


# ---------------------------------------------------------------------------
# Bootstrap cap compliance (creation only)
# ---------------------------------------------------------------------------

def _protected_core_ids(roster: List[Any]) -> set:
    if not roster:
        return set()
    by_ovr = sorted(roster, key=lambda p: -_player_ovr(p))
    protected = {id(p) for p in by_ovr[:CAP_SAFE_CORE_TOP_N]}
    for p in roster:
        if _player_ovr(p) >= CAP_SAFE_STAR_OVR:
            protected.add(id(p))
    return protected


def _record_bootstrap_trim(
    league: Any,
    team_id: str,
    player_id: str,
    old_aav_m: float,
    new_aav_m: float,
    reason: str,
) -> None:
    log = _get(league, "_bootstrap_cap_trim_log", None)
    if not isinstance(log, list):
        try:
            league._bootstrap_cap_trim_log = []
        except Exception:
            return
        log = getattr(league, "_bootstrap_cap_trim_log", [])
    log.append({
        "team_id": team_id,
        "player_id": player_id,
        "old_aav_m": round(float(old_aav_m), 3),
        "new_aav_m": round(float(new_aav_m), 3),
        "reduction_m": round(max(0.0, float(old_aav_m) - float(new_aav_m)), 3),
        "reason": reason,
        "true_elc_skipped": False,
    })


def fix_league_contract_truth(league: Any) -> Dict[str, int]:
    """Normalize and repair contract labels across the league."""
    fixed = 0
    stripped = 0
    for team in _get(league, "teams", None) or []:
        for p in list(_all_rostered(team)) + list(_get(team, "prospect_pool", None) or []):
            before_type = str(_contract_type(p) or "").upper()
            hydrate_player_contract(p)
            if _get(p, "contract", None) is not None and not has_active_contract(p) and not is_live_minor_contract(p):
                _strip_malformed_contract(p)
                stripped += 1
            after_type = str(_contract_type(p) or "").upper()
            if before_type == "ELC" and after_type != "ELC":
                fixed += 1
    return {"fake_elc_relabeled": fixed, "malformed_stripped": stripped}


def rebalance_team_cap_at_bootstrap(
    team: Any,
    league: Any,
    season_year: int,
    rng: random.Random,
) -> bool:
    snap = get_team_cap_snapshot_full(team, league, season_year=season_year)
    cap_m = snap["upper_limit_m"]
    if snap["usable_cap_space_m"] >= -1e-6:
        return False

    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
    roster = _active_roster(team)
    protected = _protected_core_ids(roster)
    changed = False

    def payroll() -> float:
        return get_team_cap_snapshot_full(team, league, season_year=season_year)["total_cap_hit_m"]

    over = payroll() - cap_m

    try:
        from services.real_nhl_contracts import is_real_nhl_contract
    except Exception:
        def is_real_nhl_contract(_p: Any) -> bool:  # type: ignore
            return False

    if getattr(league, "real_nhl_import_meta", None):
        # Preserve authentic Spotrac / R4 AAVs for Real NHL franchises.
        sync_team_cap_fields(team, league, season_year=season_year)
        return False

    trim_order = sorted(roster, key=lambda p: (_player_ovr(p), -_player_age(p)))
    for p in trim_order:
        if over <= 1e-6:
            break
        if id(p) in protected:
            continue
        if has_true_elc_contract(p) or is_real_nhl_contract(p):
            continue
        cur = player_cap_hit_millions(p)
        if cur <= LEAGUE_MINIMUM_AAV_M + 1e-6:
            continue
        cut = min(cur - LEAGUE_MINIMUM_AAV_M, over * rng.uniform(0.55, 0.95))
        new_aav = max(LEAGUE_MINIMUM_AAV_M, round(cur - cut, 3))
        c = normalize_contract_dict(_get(p, "contract", None) or {})
        c["aav_m"] = c["cap_hit_m"] = new_aav
        apply_contract_to_player(p, c, season_year)
        _record_bootstrap_trim(league, tid, _player_id(p), cur, new_aav, "over_cap_trim")
        changed = True
        over = payroll() - cap_m

    for p in roster:
        if id(p) in protected:
            continue
        if has_true_elc_contract(p) or is_real_nhl_contract(p):
            continue
        c = normalize_contract_dict(_get(p, "contract", None) or {})
        if c.get("bad_contract_type") and payroll() > cap_m:
            cur = player_cap_hit_millions(p)
            new_aav = max(LEAGUE_MINIMUM_AAV_M, round(cur * 0.92, 3))
            if new_aav < cur:
                c["aav_m"] = c["cap_hit_m"] = new_aav
                apply_contract_to_player(p, c, season_year)
                _record_bootstrap_trim(league, tid, _player_id(p), cur, new_aav, "bad_contract_trim")
                changed = True

    if payroll() > cap_m:
        non_core = [
            p for p in roster
            if id(p) not in protected
            and not has_true_elc_contract(p)
            and not is_real_nhl_contract(p)
        ]
        core_pay = sum(player_cap_hit_millions(p) for p in roster if id(p) in protected)
        budget = max(0.0, cap_m - core_pay)
        rest = sum(player_cap_hit_millions(p) for p in non_core)
        if non_core and rest > budget and rest > 0:
            factor = max(0.35, budget / rest)
            for p in non_core:
                if has_true_elc_contract(p) or is_real_nhl_contract(p):
                    continue
                cur = player_cap_hit_millions(p)
                new_aav = max(LEAGUE_MINIMUM_AAV_M, round(cur * factor, 3))
                c = normalize_contract_dict(_get(p, "contract", None) or {})
                c["aav_m"] = c["cap_hit_m"] = new_aav
                apply_contract_to_player(p, c, season_year)
                _record_bootstrap_trim(league, tid, _player_id(p), cur, new_aav, "proportional_trim")
                changed = True

    sync_team_cap_fields(team, league, season_year=season_year)
    return changed


def validate_franchise_cap_at_start(league: Any, season_year: int) -> List[str]:
    issues = []
    for team in _get(league, "teams", None) or []:
        snap = get_team_cap_snapshot_full(team, league, season_year=season_year)
        if snap["usable_cap_space_m"] < -0.01:
            issues.append(f"Team {_get(team, 'team_id', '?')} over cap: {snap['usable_cap_space_m']}")
    return issues


# ---------------------------------------------------------------------------
# CPU free agency
# ---------------------------------------------------------------------------

def _cpu_team_revenue_m(team: Any, session: Any = None) -> float:
    try:
        rev = float(getattr(team, "revenue_m", None) or getattr(team, "annual_revenue_m", None) or 0.0)
        if rev > 0:
            return rev
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    if session is not None:
        try:
            from services.league_operations import calculate_team_revenue

            tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
            row = calculate_team_revenue(session, team, tid, is_user=False, annual=True)
            rev = float(row.get("revenue") or row.get("revenue_m") or 0.0)
            if rev > 0:
                return rev
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    # No session context (league-only callers): a stable mid-market estimate per club.
    # Returning 0 silently barred every CPU club from paying signing bonuses, so any
    # bonus-demanding free agent could never sign anywhere but the user's team.
    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or _get(team, "name", ""))
    seed = int(hashlib.md5(tid.encode("utf-8")).hexdigest()[:6], 16) / float(0xFFFFFF)
    return round(165.0 + seed * 60.0, 1)


def _cpu_bonus_usage_rate(revenue_m: float) -> float:
    """Probability CPU proposes signing bonus on high-revenue clubs."""
    rev = float(revenue_m or 0.0)
    if rev >= 230:
        return 0.25
    if rev >= 210:
        return 0.12
    if rev >= 190:
        return 0.02
    return 0.0


def _cpu_negotiate_offer(
    team: Any,
    player: Any,
    league: Any,
    start_aav: float,
    years: int,
    ctx: Dict[str, Any],
    *,
    context: str = "ufa",
    max_rounds: int = 3,
    ceiling: Optional[float] = None,
    session: Any = None,
) -> Tuple[bool, float, int]:
    """Negotiate a CPU offer through the SAME acceptance system the user faces
    (item 1). Players can refuse; the team responds with limited counter rounds,
    chasing the player's counter only within a sane budget ceiling. Returns
    (agreed, final_aav, final_years). Ceiling is compared against prorated cap hit."""
    # A career year: careful clubs pay less and for fewer years, others pay for the goals he just scored.
    from app.sim_engine.progression.career_year import club_term, club_worth

    worth = club_worth(team, player)
    years = club_term(team, player, years)
    aav = max(LEAGUE_MINIMUM_AAV_M, float(start_aav) * worth)
    if ceiling is not None and worth < 1.0:
        ceiling = max(aav, float(ceiling) * worth)
    elif ceiling is not None and worth > 1.0:
        aav = min(aav, max(float(start_aav), float(ceiling)))
    ntc_mode = "NONE"
    nmc = False
    signing_bonus_m = 0.0
    rng = random.Random(_stable_seed(("cpu_nego", _player_id(player), _get(team, "team_id", ""))) & 0xFFFFFFFF)

    if ceiling is None:
        space = max(
            0.0,
            float(ctx.get("spendable_cap_space_m", ctx.get("cap_space_m", 0)) or 0),
        )
        if str(context or "").lower() in ("re_sign", "rfa", "extension"):
            space = max(space, float(ctx.get("cap_space_m", 0) or 0))
        market = float(compute_market_value(player, league) or LEAGUE_MINIMUM_AAV_M)
        ovr = float(_player_ovr(player))
        space_frac = 0.98 if ovr >= 88 else (0.90 if ovr >= 82 else 0.75)
        ceiling = min(space * space_frac, max(market * 1.22, float(start_aav) * 1.12))
        ceiling = max(ceiling, min(space * 0.99, LEAGUE_MINIMUM_AAV_M))
        ceiling = max(aav, ceiling * worth) if worth < 1.0 else ceiling
        ceiling = min(ceiling, top_salary_m(player, league))  # nobody chases a star past what the biggest real deals pay

    def _cap_hit(a: float, y: int, b: float) -> float:
        return compute_prorated_cap_hit_m(a, y, b)

    revenue_m = _cpu_team_revenue_m(team, session)
    bonus_rate = _cpu_bonus_usage_rate(revenue_m)
    if bonus_rate > 0 and rng.random() < bonus_rate:
        try:
            from services.franchise_offseason import signing_bonus_max_pct_for_revenue

            max_pct = signing_bonus_max_pct_for_revenue(revenue_m, league)
            total = max(aav * years, 0.25)
            signing_bonus_m = round(min(total * max_pct * 0.45, total * max_pct), 3)
            if _cap_hit(aav, years, signing_bonus_m) > ceiling + 1e-6:
                signing_bonus_m = 0.0
        except Exception:
            signing_bonus_m = 0.0

    # Bonus-demanding free agents only sign where the club can pay cash up front.
    if str(context or "").lower() in ("ufa", "free_agent", "fa"):
        try:
            from services.franchise_offseason import signing_bonus_max_pct_for_revenue, signing_bonus_revenue_floor
            from services.league_governance import fa_bonus_demand_pct

            want_pct = float(fa_bonus_demand_pct(player, league) or 0.0)
            if want_pct > 0:
                if revenue_m < signing_bonus_revenue_floor(league):
                    return False, round(aav, 3), years
                cap_pct = signing_bonus_max_pct_for_revenue(revenue_m, league)
                if cap_pct + 1e-6 < want_pct:
                    return False, round(aav, 3), years
                signing_bonus_m = max(signing_bonus_m, round(max(aav * years, 0.25) * want_pct, 3))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    rounds = max(1, int(max_rounds))
    if float(_player_ovr(player)) >= 88:
        rounds = max(rounds, 5)
    days_on_market = int(ctx.get("days_on_market") or getattr(player, "days_on_market", 0) or 0)
    offer_count = int(ctx.get("offer_count") or getattr(player, "fa_offer_count", 0) or 0)

    for _ in range(rounds):
        offer_payload = {
            "aav_m": aav,
            "years": years,
            "context": context,
            "ntc_mode": ntc_mode,
            "ntc": ntc_mode in ("FULL", "MODIFIED"),
            "nmc": nmc,
            "signing_bonus_m": signing_bonus_m,
            "days_on_market": days_on_market,
            "offer_count": offer_count,
        }
        ev = evaluate_contract_offer(player, team, offer_payload, league, context=context)
        if ev.get("accepted"):
            return True, round(aav, 3), years
        co = ev.get("counter_offer") or {}
        nxt_aav = float(co.get("aav_m") or aav)
        nxt_years = int(co.get("years") or years)
        co_mode = str(co.get("ntc_mode") or "").upper()
        if co_mode in ("FULL", "MODIFIED", "MNTC", "M-NTC"):
            ntc_mode = "MODIFIED" if co_mode in ("MODIFIED", "MNTC", "M-NTC") else "FULL"
        elif co.get("ntc") or co.get("no_trade_clause"):
            ntc_mode = "FULL"
        if co.get("nmc") or co.get("no_move_clause"):
            nmc = True
            ntc_mode = "NONE"
        try:
            signing_bonus_m = max(signing_bonus_m, float(co.get("signing_bonus_m") or 0))
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        nxt_cap = _cap_hit(nxt_aav, nxt_years, signing_bonus_m)
        space = max(0.0, float(ctx.get("cap_space_m", 0) or 0))
        if nxt_cap > ceiling + 1e-6:
            if nxt_years > years:
                years = min(nxt_years, years + 1)
            if _cap_hit(aav, years, signing_bonus_m) < ceiling:
                aav = min(ceiling, max(aav, nxt_aav * 0.98))
                if _cap_hit(aav, years, signing_bonus_m) <= ceiling:
                    continue
            if nxt_cap <= space * 0.99:
                aav = nxt_aav
                years = max(years, nxt_years)
                ceiling = max(ceiling, nxt_cap)
                continue
            return False, round(aav, 3), years
        aav = nxt_aav
        years = max(years, min(nxt_years, years + 1))

    offer_payload = {
        "aav_m": aav,
        "years": years,
        "context": context,
        "ntc_mode": ntc_mode,
        "ntc": ntc_mode in ("FULL", "MODIFIED"),
        "nmc": nmc,
        "signing_bonus_m": signing_bonus_m,
        "days_on_market": days_on_market,
        "offer_count": offer_count,
    }
    ev = evaluate_contract_offer(player, team, offer_payload, league, context=context)
    return bool(ev.get("accepted")), round(aav, 3), years


def run_cpu_prospect_rights_pass(session: Any) -> Dict[str, Any]:
    """CPU teams decide ELC vs keep-unsigned for high-priority prospects (idempotent)."""
    sim = session.sim
    league = getattr(sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    actions: List[Dict[str, Any]] = []
    if league is None:
        return {"actions": [], "count": 0}

    profiles = getattr(session, "cpu_franchise_profiles", None)
    if not isinstance(profiles, dict):
        session.cpu_franchise_profiles = {}
        profiles = session.cpu_franchise_profiles

    for team in list(getattr(league, "teams", None) or []):
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
        if not tid or tid == user_tid:
            continue
        prof = profiles.get(tid) if isinstance(profiles.get(tid), dict) else {}
        # Once per season (the flag used to be permanent, so CPU clubs stopped signing
        # their draft picks after the first offseason).
        done_key = f"prospect_rights_complete_{season_year}"
        if prof.get(done_key):
            continue
        slots = validate_contract_slots(team, league, additional=0)
        # Keep one contract slot free for in-season moves. In the offseason, deals that
        # are running out free their slots on July 1 — real clubs sign their picks
        # knowing that (they used to sit at 48/50 and never sign anyone).
        used = int(slots.get("contract_slots_used") or 0)
        expiring = 0
        if str(getattr(session, "phase", "") or "").lower() not in ("regular", "playoffs", "preseason"):
            for p_ in list(getattr(team, "roster", None) or []) + list(getattr(team, "ahl_roster", None) or []):
                try:
                    if _contract_years_remaining(p_) <= 1 and _player_age(p_) >= 24:
                        expiring += 1
                except Exception:
                    continue
        open_slots = max(0, CONTRACT_SLOTS_LIMIT - 1 - used + int(expiring * 0.6))
        signed_here = 0
        pool_ids = {str(_player_id(p)) for p in list(getattr(team, "prospect_pool", None) or [])}
        rights_kids = list(getattr(team, "prospect_pool", None) or [])
        # Drafted kids still on junior / NCAA / European clubs hold this club's rights too.
        for block in list(getattr(league, "development_leagues", None) or []):
            for jt in (block.get("teams") or []) if isinstance(block, dict) else []:
                for kid in (jt.get("players") or []) if isinstance(jt, dict) else []:
                    if kid is None or getattr(kid, "retired", False):
                        continue
                    if str(getattr(kid, "nhl_rights_team_id", None) or getattr(kid, "rights_team_id", None) or "") != tid:
                        continue
                    if str(_player_id(kid)) not in pool_ids:
                        rights_kids.append(kid)
                        pool_ids.add(str(_player_id(kid)))

        def _pot(pl: Any) -> float:
            try:
                from app.sim_engine.progression.potential import read_player_potential99  # noqa: WPS433

                return float(read_player_potential99(pl) or 0.0)
            except Exception:
                return 0.0

        # Rights about to lapse first (use them or lose them), then best prospects,
        # so limited slots go to the ones who matter.
        def _lapsing(pl: Any) -> int:
            try:
                return 0 if int(getattr(pl, "rights_expiry_year", None) or 9999) <= season_year + 1 else 1
            except (TypeError, ValueError):
                return 1

        rights_kids.sort(key=lambda pl: (_lapsing(pl), -_pot(pl), -_player_ovr(pl)))
        for p in rights_kids:
            if str(getattr(p, "signed_status", "unsigned") or "").lower() == "signed":
                continue
            if not bool(getattr(p, "entry_level_contract_eligible", True)):
                continue
            age = _player_age(p)
            ovr = _player_ovr(p)
            pot = _pot(p)
            expiry = getattr(p, "rights_expiry_year", None)
            urgent = expiry is not None and int(expiry or 9999) <= season_year + 1
            # Sign the kids who are ready or who'd otherwise walk; leave 18-year-olds
            # in junior unless they're special.
            should_sign = False
            # Real clubs sign 4-6 of their picks a summer; three a year left
            # hundreds of drafted 20-year-olds unsigned until their rights lapsed.
            if open_slots <= 0 or signed_here >= 6:
                should_sign = False
            elif urgent and (ovr >= 58 or pot >= 68):
                should_sign = True  # use it or lose it
            elif age >= 20 and (ovr >= 62 or pot >= 72):
                should_sign = True
            elif age == 19 and (ovr >= 66 or pot >= 80):
                should_sign = True
            elif age <= 18 and ovr >= 72:
                should_sign = True  # NHL-ready teenager
            if should_sign:
                try:
                    from services.elc_offer_engine import submit_elc_offer

                    res = submit_elc_offer(
                        session,
                        p,
                        team,
                        season_year=season_year,
                        template_id="standard_elc" if ovr < 68 else "maximum_bonus_elc",
                        assignment_plan="return_junior" if age < 20 else "assign_ahl",
                    )
                except Exception:
                    res = sign_elc(p, team, league, season_year, promote_to_nhl=False)
                if res.get("ok") and res.get("signed") and not res.get("already_signed"):
                    signed_here += 1
                    open_slots = max(0, open_slots - 1)
                    actions.append({
                        "team_id": tid,
                        "player_id": _player_id(p),
                        "action": "sign_elc",
                        "template": "standard_elc" if ovr < 68 else "maximum_bonus_elc",
                    })
                elif res.get("reason") == "prospect_declined":
                    actions.append({
                        "team_id": tid,
                        "player_id": _player_id(p),
                        "action": "elc_declined",
                    })
        prof = dict(prof)
        prof[done_key] = True
        prof["prospect_rights_complete"] = True
        profiles[tid] = prof

    session.cpu_franchise_profiles = profiles
    return {"actions": actions, "count": len(actions)}


def run_cpu_free_agency(session: Any, max_signings: int = 40) -> Dict[str, Any]:
    sim = session.sim
    league = getattr(sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    rng = sim.rng
    fa_pool = list(_get(league, "free_agents", None) or [])
    signings: List[Dict[str, Any]] = []
    post_fa_issues: List[Dict[str, Any]] = []

    teams = list(_get(league, "teams", None) or [])
    user_tid = str(getattr(session, "user_team_id", "") or "")
    cpu_teams = [
        t for t in teams
        if str(_get(t, "team_id", "") or _get(t, "id", "")) != user_tid
    ]
    rng.shuffle(cpu_teams)

    per_team_cap = max(1, min(4, max_signings // max(1, len(cpu_teams))))
    team_sign_counts: Dict[str, int] = {}
    team_goalie_signed: Dict[str, bool] = {}

    while len(signings) < max_signings and fa_pool:
        made_signing = False
        for team in cpu_teams:
            if len(signings) >= max_signings:
                break
            tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
            if team_sign_counts.get(tid, 0) >= per_team_cap:
                continue

            ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
            if ctx["cap_space_m"] < LEAGUE_MINIMUM_AAV_M * 2:
                continue
            if ctx["slots_remaining"] <= 0:
                continue

            window = ctx["window"]
            scored: List[Tuple[float, Any, float, int, List[str]]] = []

            for player in fa_pool:
                if player not in fa_pool:
                    continue
                pos = _position_bucket(player)
                if pos == "G" and team_goalie_signed.get(tid):
                    continue

                fair = compute_fair_aav(player, team, league)
                need = float(ctx["need_score"].get(pos, 0))

                discount = 0.90 if window == "rebuilder" else (1.02 if need >= 0.55 else 0.96)
                if window == "cap_strapped":
                    discount = 0.88
                # Empty net: pay fair value — do not lowball the only available goalie.
                if pos == "G" and int(ctx["counts"].get("G", 0) or 0) == 0:
                    discount = max(discount, 1.06)
                offer_aav = round(
                    min(fair * rng.uniform(0.90, 1.06) * discount, ctx["cap_space_m"] * 0.35),
                    3,
                )
                if pos == "G" and int(ctx["counts"].get("G", 0) or 0) == 0:
                    offer_aav = round(
                        min(max(offer_aav, fair * 0.98), max(0.0, float(ctx["cap_space_m"])) * 0.95),
                        3,
                    )
                if offer_aav < LEAGUE_MINIMUM_AAV_M:
                    continue

                blocked = cpu_signing_blocked(team, player, ctx, offer_aav)
                if blocked:
                    continue

                _, years, _ = generate_contract_terms(player, team, league, rng, context="ufa")
                if window == "rebuilder":
                    years = min(years, 3)
                elif window == "cap_strapped":
                    years = min(years, 2)
                if window == "contender" and _player_age(player) > 34:
                    years = min(years, 2)

                fit, reasons = score_free_agent_fit(team, player, ctx, offer_aav, years, league)
                if fit < CPU_SIGN_MIN_FIT_SCORE:
                    continue
                scored.append((fit, player, offer_aav, years, reasons))

            if not scored:
                continue

            scored.sort(key=lambda row: -row[0])
            # Emergency: never let a 0-goalie club skip the goalie because a winger
            # happened to clear negotiation first.
            if int(ctx["counts"].get("G", 0) or 0) == 0:
                scored.sort(
                    key=lambda row: (
                        0 if _position_bucket(row[1]) == "G" else 1,
                        -row[0],
                    )
                )

            # Work down the best-fit targets: the player must actually ACCEPT
            # (through negotiation), so a team can be turned down and move on to
            # the next-best fit instead of force-signing its favourite (item 1).
            signed_player = None
            for fit, player, offer_aav, years, reasons in scored[:5]:
                rounds = 5 if _position_bucket(player) == "G" and int(ctx["counts"].get("G", 0) or 0) == 0 else 3
                agreed, final_aav, final_years = _cpu_negotiate_offer(
                    team, player, league, offer_aav, years, ctx, context="ufa",
                    max_rounds=rounds,
                )
                if not agreed:
                    continue
                result = sign_player_to_team(
                    player,
                    team,
                    league,
                    season_year,
                    {
                        "aav_m": final_aav,
                        "years": final_years,
                        "context": "ufa",
                        "force": True,
                    },
                )
                if not result.get("ok"):
                    continue
                signed_player = (fit, player, final_aav, final_years, reasons)
                break

            if signed_player is None:
                continue
            fit, player, offer_aav, years, reasons = signed_player

            if player in fa_pool:
                fa_pool.remove(player)

            ovr = _player_ovr(player)
            pos = _position_bucket(player)
            signings.append({
                "team_id": tid,
                "player_id": _player_id(player),
                "aav_m": offer_aav,
                "years": years,
                "position": pos,
                "overall": round(ovr),
                "ovr_band": ovr_band(ovr),
                "fit_score": round(fit, 3),
                "window": window,
                "fit_reasons": reasons[:4],
            })
            team_sign_counts[tid] = team_sign_counts.get(tid, 0) + 1
            if pos == "G":
                team_goalie_signed[tid] = True
            made_signing = True

        if not made_signing:
            break

    league.free_agents = fa_pool

    for team in cpu_teams:
        post_fa_issues.extend(validate_post_fa_roster_shape(team, league, sim))

    return {
        "signings": signings,
        "count": len(signings),
        "post_fa_issues": post_fa_issues,
    }


LEFTOVER_FA_MIN_OVR = 78.0


def open_contract_slots(session: Any, *, want: int = 3) -> int:
    """CPU clubs with cap room but no contract spots move fringe farmhands to AHL deals.

    At 50 contracts a club can neither sign a free agent nor take on a contract by trade,
    so the clubs with the most room were the ones that could not use it.
    """
    league = getattr(session.sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    opened = 0
    for team in list(_get(league, "teams", None) or []):
        if _team_id(team) == user_tid:
            continue
        snap = get_team_cap_snapshot_full(team, league, session.sim, season_year=season_year)
        used = int(snap.get("nhl_spcs_used") or 0)
        limit = int(snap.get("contract_slots_limit") or CONTRACT_SLOTS_LIMIT)
        if float(snap.get("usable_cap_space_m") or 0.0) < 8.0:
            short = used - limit  # no room to use a spot, but nobody carries 51
        else:
            short = min(16, want - (limit - used))
        for _ in range(max(0, short)):
            if not _cpu_free_contract_slot(team, 82.0):
                break
            opened += 1
    return opened


_LINEUP_NEED = {"F": 12, "D": 6, "G": 2}


def _lineup_bucket(p: Any) -> str:
    pos = str(_position_bucket(p) or "").upper()
    return pos if pos in ("D", "G") else "F"


def _can_spare(team: Any, player: Any) -> bool:
    """Can the club still dress a full side (a farmhand counts) without this man?"""
    from services.lineup_integrity import is_injured  # noqa: WPS433

    b = _lineup_bucket(player)
    left = [p for p in _active_roster(team) if p is not player and _lineup_bucket(p) == b and not is_injured(p)]
    if len(left) >= _LINEUP_NEED[b]:
        return True
    farm = [p for p in (_get(team, "ahl_roster", None) or [])
            if _lineup_bucket(p) == b and not is_injured(p) and uses_nhl_contract_slot(p) and _player_ovr(p) >= 72.0]
    return len(left) + len(farm) >= _LINEUP_NEED[b] and len(left) >= _LINEUP_NEED[b] - 1


def _fair_pick_price(buyer: Any, seller: Any, league: Any, ctx: Dict[str, Any], worth: float, *, min_round: int = 1, at_least: float = 0.78,
) -> Optional[List[Dict[str, Any]]]:
    """One or two of the buyer's picks worth roughly the player, or None when it has nothing close."""
    from app.sim_engine.trades.trade_value import evaluate_pick_asset_value

    registry = getattr(league, "draft_pick_registry", None) or {}
    owned = []
    for rnd in range(min_round, 7):
        for latest in (True, False):
            pick = _select_team_trade_pick(buyer, league, min_round=rnd, max_round=rnd, prefer_latest_year=latest)
            row = registry.get(str((pick or {}).get("pick_id") or ""))
            if isinstance(row, dict) and not any(o[1]["pick_id"] == pick["pick_id"] for o in owned):
                owned.append((float(evaluate_pick_asset_value(row, buyer, seller, league, context=ctx).get("total") or 0.0), pick))
    offers = [(v, [p]) for v, p in owned] + [
        (a[0] + b[0], [a[1], b[1]]) for i, a in enumerate(owned) for b in owned[i + 1:]
    ]
    fair = [o for o in offers if worth * at_least <= o[0] <= worth * 1.12]
    if not fair:
        return None
    return min(fair, key=lambda o: (len(o[1]), abs(o[0] - worth)))[1]


def _sell_one_contract(session: Any, seller: Any, season_year: int) -> bool:
    """Over the cap in season: trade the one contract that fixes it at the least hockey cost, for fair value.

    Burying regulars saves about $1.2M a man, so clubs stripped a whole defence off the
    roster and were still over. Real clubs move one salary.
    """
    league, sim = session.sim.league, session.sim
    over = -float(get_team_cap_snapshot_full(seller, league, sim, season_year=season_year).get("usable_cap_space_m") or 0.0)
    if over <= 0.01:
        return False
    team_by_id = dict(getattr(session, "team_by_id", None) or _team_by_id_from_league(league))
    room = _clubs_with_room(session, seller, season_year)
    from services.lineup_integrity import is_injured  # noqa: WPS433

    def cost(p: Any) -> float:
        hit = player_cap_hit_millions(p)
        return (
            max(0.0, _player_ovr(p) - 79.0) ** 1.5
            + (14.0 if is_core_player_protected(p, seller, league) else 0.0)
            + (10.0 if _player_age(p) <= 23 else 0.0)
            + 10.0 * max(0.0, over - hit)
            + 1.5 * max(0.0, hit - over - 2.0)
        )

    cands = [
        p for p in _active_roster(seller)
        if player_cap_hit_millions(p) >= 1.0 and not has_nmc(p) and not is_injured(p) and _can_spare(seller, p)
    ]
    cands.sort(key=cost)
    return any(_sell_player(session, seller, p, room, team_by_id, season_year) for p in cands[:7])


def _sell_player(
    session: Any, seller: Any, p: Any, room: List[Tuple[float, Any]], team_by_id: Dict[str, Any], season_year: int,
    *, reason: str = "cap_compliance_sale", at_least: float = 0.78, must_play: bool = False,
) -> bool:
    """Trade one player to a club with cap room and a use for him, at a fair price in picks."""
    from app.sim_engine.trades.cpu_trade_proposer import cpu_trade_veto
    from app.sim_engine.trades.trade_value import evaluate_player_asset_value

    league, sim = session.sim.league, session.sim
    user_tid = str(getattr(session, "user_team_id", "") or "")
    ctx = {
        "season_year": season_year, "league": league, "season_is_calendar": True,
        "calendar_cursor": int(getattr(session, "calendar_cursor", 0) or 0),
    }
    sid = _team_id(seller)
    hit, tried = player_cap_hit_millions(p), 0
    # Clubs with a use for him first: contenders for a veteran, then whoever has most room.
    fits = sorted((r for r in room if r[0] >= hit + 0.25),
                  key=lambda r: (_player_age(p) >= 30 and _player_ovr(p) >= 80 and str(_get(r[1], "gm_window", "")) == "rebuild", -r[0]))
    for _space, buyer in fits:
        if tried >= 6:
            break
        if must_play and not _has_a_job_for(buyer, p):
            continue
        tried += 1
        bid = _team_id(buyer)
        worth = float(evaluate_player_asset_value(p, seller, buyer, league, context=ctx).get("total") or 0.0)
        back: List[Dict[str, Any]] = []
        sent = [{"type": "player", "id": _player_id(p), "team": sid}]
        if worth >= 12.0:
            early = 2 if str(_get(buyer, "gm_window", "")) == "rebuild" and _player_age(p) >= 27 else 1
            picks = _fair_pick_price(buyer, seller, league, ctx, worth, min_round=early, at_least=at_least)
            if picks is None:
                continue
            back = [{"type": "pick", "id": k["pick_id"], "team": bid, "year": k.get("year"), "round": k.get("round")} for k in picks]
        elif worth < -5.0:
            k = _select_team_trade_pick(seller, league, min_round=2, max_round=7)  # _fair_dump_price trims it
            if k:
                sent.append({"type": "pick", "id": k["pick_id"], "team": sid, "year": k.get("year"), "round": k.get("round")})
        package = {bid: sent, sid: back}
        if cpu_trade_veto(package, team_by_id, motive="locker_room"):
            continue
        try:
            res = execute_cap_casualty_trade(
                league, seller, buyer, package, reason=reason, sim=sim, season_year=season_year,
                team_by_id=team_by_id, user_team_id=user_tid, session=session,
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
            continue
        if res.get("ok"):
            try:
                p.surplus_sold_mark = [season_year, ctx["calendar_cursor"]]
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            return True
    return False


def _has_a_job_for(team: Any, p: Any) -> bool:
    """Would he dress for this club? Without the check spare goalies were passed round
    the league, one of them 33 times in a season."""
    pos, ovr = _position_bucket(p), _player_ovr(p)
    if pos == "G":
        crease = [g for g in _active_roster(team) if _position_bucket(g) == "G" and g is not p]
        return sum(1 for g in crease if _player_ovr(g) >= ovr - 1.0) < 2
    repl = float(_replacement_levels(team).get(_group_of(pos)) or 60.0)
    return ovr >= repl + 1.0 or (_player_age(p) <= 24 and _player_potential(p) >= 84.0 and ovr >= repl - 1.0)


def _clubs_with_room(session: Any, seller: Any, season_year: int) -> List[Tuple[float, Any]]:
    user_tid = str(getattr(session, "user_team_id", "") or "")
    out = []
    for t in _get(session.sim.league, "teams", None) or []:
        if t is seller or _team_id(t) == user_tid:
            continue
        space = float(get_team_cap_snapshot_full(t, session.sim.league, session.sim, season_year=season_year).get("usable_cap_space_m") or 0.0)
        if space >= 1.0:
            out.append((space, t))
    return out


def sell_before_waiving(session: Any, team: Any, player: Any) -> str:
    """A CPU club about to waive a man other clubs would pay for: "sold", "keep" or "" (go ahead).

    Waiving him gave a useful regular away for nothing, usually to whoever was watching the wire.
    """
    from app.sim_engine.trades.trade_value import evaluate_player_asset_value

    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None or _team_id(team) == str(getattr(session, "user_team_id", "") or "") or has_nmc(player):
        return ""
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    other = next((t for t in (_get(league, "teams", None) or []) if t is not team), None)
    ctx = {"season_year": season_year, "league": league, "season_is_calendar": True,
           "calendar_cursor": int(getattr(session, "calendar_cursor", 0) or 0)}
    try:
        worth = float(evaluate_player_asset_value(player, team, other, league, context=ctx).get("total") or 0.0)
    except Exception:
        return ""
    if worth < 24.0:
        return ""
    mark = getattr(player, "surplus_sold_mark", None)
    just_moved = bool(mark) and int(mark[0]) == season_year and ctx["calendar_cursor"] - int(mark[1]) < 60
    if _trades_open(session) and not just_moved:
        team_by_id = dict(getattr(session, "team_by_id", None) or _team_by_id_from_league(league))
        if _sell_player(session, team, player, _clubs_with_room(session, team, season_year), team_by_id, season_year,
                        reason="roster_surplus_sale", at_least=0.80 if worth >= 45.0 else 0.6, must_play=True):
            return "sold"
    return "keep" if worth >= 45.0 else ""


def _trades_open(session: Any) -> bool:
    if str(getattr(session, "phase", "") or "") in ("offseason", "preseason"):
        return True
    try:
        from services.franchise_sim import _calendar_trade_deadline_index  # noqa: WPS433

        last = _calendar_trade_deadline_index(session)
        return last is None or int(getattr(session, "calendar_cursor", 0) or 0) <= int(last)
    except Exception:
        return True


def usable_cap_space_m(team: Any, league: Any, sim: Any, season_year: int) -> float:
    """``usable_cap_space_m`` of the full snapshot, without the contract count and next-season
    books. For daily checks that only ask "is this club over?"."""
    books = _get(league, "_session_cap_books", None)
    if isinstance(books, dict) and books.get("opening_day") and not books.get("in_season"):
        return float(get_team_cap_snapshot_full(team, league, sim, season_year=season_year).get("usable_cap_space_m") or 0.0)
    raw = calculate_team_cap_snapshot(
        team, league=league, sim=sim,
        season_label=f"{int(season_year)}-{(int(season_year) + 1) % 100:02d}",
        calendar_cursor=0, regular_season_last_index=192, include_expiring=False, opening_day=False,
    )
    return float(raw.get("usableCapSpace") or raw.get("capSpace") or 0.0)


def fix_clubs_over_cap(session: Any) -> Dict[str, Any]:
    """In season: a CPU club that drifted over the cap (a return from injury, a claim) gets legal."""
    league = getattr(session.sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    over = []
    for team in list(_get(league, "teams", None) or []):
        if _team_id(team) == user_tid:
            continue
        if usable_cap_space_m(team, league, session.sim, season_year) < -0.01:
            over.append(team)
    if not over:
        return {"count": 0}

    def short(team: Any) -> float:
        return -float(get_team_cap_snapshot_full(team, league, session.sim, season_year=season_year).get("usable_cap_space_m") or 0.0)

    trades = _trades_open(session)
    if trades:
        for team in over:
            for _ in range(2):
                # Up to about $1.2M over, sending one spare part down is enough.
                if short(team) <= 1.2 or not _sell_one_contract(session, team, season_year):
                    break
    left = [t for t in over if short(t) > 0.01]
    if left:
        run_cap_compliance_pipeline(
            session, include_buyouts=False, teams=left, cap_casualty_trades=trades, keep_lineup=True,
        )
    return {"count": len(over), "team_ids": [_team_id(t) for t in over]}


def sign_leftover_free_agents(session: Any) -> Dict[str, Any]:
    """Clubs with real cap room take the good players nobody signed in the summer.

    A club at 50 contracts could not sign anyone however much room it had, so a 93 sat
    unsigned all season beside a club with $79M free. First pass of the season is bigger.
    """
    sim = session.sim
    league = getattr(sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    first = int(getattr(session, "_leftover_fa_season", 0) or 0) != season_year
    limit = 8 if first else 2
    session._leftover_fa_season = season_year
    pool = [p for p in list(_get(league, "free_agents", None) or []) if _player_ovr(p) >= LEFTOVER_FA_MIN_OVR]
    pool.sort(key=_player_ovr, reverse=True)
    if not pool:
        return {"signings": [], "count": 0}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    clubs: List[Dict[str, Any]] = []
    for team in list(_get(league, "teams", None) or []):
        if _team_id(team) == user_tid:
            continue
        snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
        room = float(snap.get("usable_cap_space_m") or 0.0)
        if room >= 5.0:
            short = float(snap.get("lower_limit_m") or 0.0) - float(snap.get("floor_payroll_m") or snap.get("total_cap_hit_m") or 0.0)
            clubs.append({"team": team, "room": room, "signed": 0, "under_floor": short > 0.5})
    signings: List[Dict[str, Any]] = []
    for player in pool[:20]:
        if len(signings) >= limit:
            break
        ovr = _player_ovr(player)
        group = _group_of(_position_bucket(player))
        spots = {"D": 6, "G": 2}.get(group, 12)
        options = []
        for club in clubs:
            if club["signed"] >= (4 if club["under_floor"] else 2):
                continue
            regulars = sorted(
                (_player_ovr(p) for p in _active_roster(club["team"]) if _group_of(_position_bucket(p)) == group), reverse=True,
            )
            weakest = regulars[spots - 1] if len(regulars) >= spots else 0.0
            fair = compute_fair_aav(player, club["team"], league)
            if ovr < weakest + 3.0 or fair > club["room"] - 1.5:
                continue
            pull = 25.0 if club["under_floor"] else 0.0  # money they have to spend anyway
            options.append((min(club["room"], 40.0) + pull + 1.5 * (ovr - max(70.0, weakest)), club, fair))
        options.sort(key=lambda row: -row[0])
        for _score, club, fair in options[:4]:
            team = club["team"]
            ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
            if cpu_signing_blocked(team, player, ctx, fair) == "locker_room_cancer":
                continue
            _, years, _ = generate_contract_terms(player, team, league, sim.rng, context="ufa")
            if _player_age(player) >= 33:
                years = min(int(years), 2)
            # A club under the floor overpays to get him; a good player still says no to some.
            for boost in ((1.0, 1.15, 1.3) if club["under_floor"] else (1.0,)):
                agreed, aav, final_years = _cpu_negotiate_offer(
                    team, player, league, round(fair * boost, 3), years, ctx, context="ufa", session=session,
                )
                if agreed:
                    break
            if not agreed or float(aav) > club["room"] - 0.5:
                continue
            if int(ctx.get("slots_remaining") or 0) <= 0 and not _cpu_free_contract_slot(team, ovr):
                continue
            result = sign_player_to_team(
                player, team, league, season_year, {"aav_m": aav, "years": final_years, "context": "ufa", "force": True},
            )
            if not result.get("ok"):
                continue
            league.free_agents = [p for p in list(_get(league, "free_agents", None) or []) if p is not player]
            club["signed"] += 1
            club["room"] -= float(aav)
            signings.append({"team_id": _team_id(team), "player_id": _player_id(player), "aav_m": aav, "years": final_years, "overall": round(ovr)})
            break
    return {"signings": signings, "count": len(signings)}


def _next_season_committed_m(team: Any) -> float:
    """Cap already promised for next season: deals running past this one plus extensions."""
    try:
        from app.sim_engine.economy.cap_engine import pending_extension_cap_hit_millions
    except Exception:
        pending_extension_cap_hit_millions = None  # type: ignore[assignment]
    total = 0.0
    for p in _all_rostered(team):
        if _contract_years_remaining(p) >= 2:
            total += _contract_cap_hit_m(p)
        elif pending_extension_cap_hit_millions is not None:
            try:
                total += float(pending_extension_cap_hit_millions(p) or 0.0)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
    return total


def _career_club_worth(team: Any, player: Any) -> float:
    from app.sim_engine.progression.career_year import club_worth

    return club_worth(team, player)


def run_cpu_in_season_extensions(session: Any, calendar_idx: int) -> Dict[str, Any]:
    """CPU clubs extend players in the final year of their deals during the season.

    Without this, every CPU contract ran to July 1 and only the off-season
    re-sign pass could keep anyone. Runs weekly; each week a share of the
    eligible players gets talks, so extensions land across the season.
    """
    out: Dict[str, Any] = {"extended": [], "count": 0}
    if str(getattr(session, "phase", "") or "").lower() != "regular":
        return out
    last = getattr(session, "_cpu_ext_last_idx", None)
    _sy_now = int(getattr(session, "season_calendar_year", 2025) or 2025)
    if getattr(session, "_cpu_ext_last_season", None) != _sy_now:
        # Year 2+: the stamp was last season's index (~210) and the cursor restarts
        # at 0, so the weekly gate stayed shut all season and no CPU club extended
        # anyone after year 1. A stamp from another season (or ahead of today) is stale.
        last = None
    elif last is not None and int(calendar_idx) < int(last):
        last = None
    if last is not None and 0 <= int(calendar_idx) - int(last) < 7:
        return out
    session._cpu_ext_last_idx = int(calendar_idx)
    session._cpu_ext_last_season = _sy_now
    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None)
    if league is None:
        return out
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    schedule = _get(league, "cap_schedule_m", None) or {}
    next_cap = float(
        (schedule.get(season_year + 1) if isinstance(schedule, dict) else None)
        or _get(league, "salary_cap_m", 0) or 0
    )
    if next_cap <= 0:
        return out
    try:
        from app.sim_engine.economy.cap_engine import pending_extension_cap_hit_millions
    except Exception:
        pending_extension_cap_hit_millions = None  # type: ignore[assignment]

    sellers_open = _trades_open(session)
    for team in list(_get(league, "teams", None) or []):
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
        if not tid or tid == user_tid:
            continue
        eligible = []
        for p in _all_rostered(team):
            if _get(p, "retired", False) or _contract_years_remaining(p) != 1:
                continue
            c = _get(p, "contract", None)
            if isinstance(c, dict) and (
                c.get("pending_extension") or c.get("pending_july1_expiry") or c.get("extension_aav_m")
            ):
                continue
            if getattr(p, "pending_july1_expiry", False):
                continue
            if pending_extension_cap_hit_millions is not None:
                try:
                    if float(pending_extension_cap_hit_millions(p) or 0) > 0:
                        continue
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            eligible.append(p)
        if not eligible:
            continue
        ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
        window = str(ctx.get("window") or getattr(team, "gm_window", "") or "").lower()
        rebuilding = window in ("rebuilder", "rebuild", "tank", "retool")
        contending = window in ("contender", "contend", "win_now", "win-now", "cup_contender")
        # Where each player sits on his club: top-6 is core, beyond ~14 is depth.
        team_rank = {
            _player_id(p): i
            for i, p in enumerate(sorted(_all_rostered(team), key=lambda q: -float(_player_ovr(q))))
        }
        going_nowhere = False
        if int(calendar_idx) >= 60:
            try:
                from app.sim_engine.trades.cpu_trade_proposer import _playoff_odds

                going_nowhere = float(_playoff_odds(team)) < 0.12
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        eligible.sort(key=lambda p: -float(_player_ovr(p)))
        for player in eligible:
            pid = _player_id(player)
            ovr = _player_ovr(player)
            age = _player_age(player)
            pos = _position_bucket(player)
            if ovr < 70:
                continue
            rank = team_rank.get(pid, 99)
            best_at_pos = float(ctx["best_ovr"].get(pos, 0.0) or 0.0)
            need = float((ctx.get("need_score") or {}).get(pos, 0.3) or 0.3)
            overload = bool(ctx["overload"].get(pos)) and ovr < best_at_pos + 2.0
            cur_aav = _contract_cap_hit_m(player)
            c_now = _get(player, "contract", None) or {}
            rfa = resolved_rights_status(player, c_now) == "RFA"
            if (rebuilding or going_nowhere) and age >= 30 and not rfa and sellers_open and not has_nmc(player):
                continue  # a losing club sells him at the deadline; it can still talk to him after

            # Priority: how much the club stands to lose by letting him reach July.
            score = (ovr - 72.0) / 14.0                      # talent
            score += 0.45 if rank < 6 else (0.2 if rank < 12 else -0.15)
            score += (need - 0.3) * 0.8                      # thin position
            if age <= 26:
                score += 0.25                                # entering his prime
            elif age >= 33:
                score -= 0.15 * (age - 32)                   # decline risk on a new term
            if contending:
                score += 0.15 if age >= 28 else 0.05         # keep the window together
            elif rebuilding:
                score += 0.2 if age <= 25 else -0.35 * max(0, age - 28) / 3.0
            if overload:
                score -= 0.4
            if rfa:
                score -= 0.2                                 # club keeps his rights anyway
            # A career year: a careful club waits to see if it is real, an easily impressed one hurries.
            _worth = _career_club_worth(team, player)
            score += 1.5 * (_worth - 1.0) if _worth > 1.0 else 2.5 * (_worth - 1.0)
            if score < 0.2:
                continue                                     # decide in the summer

            demand = compute_player_demand(player, team, league, context="extension")
            want = float(demand["want_aav_m"])
            # A big raise is a harder call mid-season; a cheap ask gets done quickly.
            raise_ratio = want / cur_aav if cur_aav > 0 else 1.5
            if raise_ratio > 2.5 and ovr < 84:
                score -= 0.25
            elif raise_ratio <= 1.15:
                score += 0.15

            # Weekly chance of talks, from the priority: core gets done early.
            weekly_p = max(0.04, min(0.5, 0.09 + 0.26 * score))
            rng = random.Random(_stable_seed("cpu_in_season_ext", pid, season_year, int(calendar_idx)) & 0xFFFFFFFF)
            if rng.random() >= weekly_p:
                continue
            # Same mid-season reluctance the user meets, eased for RFAs with little leverage.
            reluct = in_season_talks_reluctance(player, season_year) * (0.6 if rfa else 1.0)
            reluct = max(0.0, reluct + _mind_extension_reluctance(session, pid))
            if random.Random(_stable_seed("in_season_talks", pid, season_year)).random() < reluct:
                continue

            # Term by age and role: lock up young core long, keep vets short.
            if age >= 35:
                max_years = 1
            elif age >= 32:
                max_years = 2 if ovr < 88 else 3
            elif age <= 26 and ovr >= 82:
                max_years = 8
            else:
                max_years = 5 if ovr >= 80 else 3
            years = max(1, min(int(demand["want_years"]) or max_years, max_years))

            # Cap: next season's room, and no single deal past ~16% of the cap.
            committed = _next_season_committed_m(team)
            room = next_cap * 0.97 - committed
            open_core = sum(
                1 for p in eligible
                if p is not player and team_rank.get(_player_id(p), 99) < 8
            )
            # Leave space for other core players still needing deals.
            room_for_him = room - 0.35 * open_core * max(1.0, cur_aav)
            if room_for_him < max(LEAGUE_MINIMUM_AAV_M, want * 0.9):
                continue
            pay_cap = next_cap * 0.16
            ceiling = min(room_for_him, pay_cap, want * (1.10 if rank < 6 else 1.03))
            start_aav = round(max(LEAGUE_MINIMUM_AAV_M, min(want * 0.95, ceiling)), 3)
            room = room_for_him
            agreed, final_aav, final_years = _cpu_negotiate_offer(
                team, player, league, start_aav, years, ctx, context="extension",
                ceiling=max(start_aav, ceiling), max_rounds=3 if ovr >= 84 else 2,
                session=session,
            )
            if not agreed or final_aav > room:
                continue
            final_years = max(1, min(int(final_years), max_years))
            result = sign_player_to_team(
                player, team, league, season_year,
                {"aav_m": final_aav, "years": final_years, "context": "extension", "force": True},
            )
            if not result.get("ok"):
                continue
            ext = result.get("extension")
            if isinstance(ext, dict):
                ext["user_signed"] = False
            out["extended"].append({
                "team_id": tid, "player_id": pid, "name": _player_name(player),
                "overall": round(ovr), "position": pos, "age": age,
                "aav_m": final_aav, "years": final_years,
                "prev_aav_m": round(cur_aav, 3), "rfa": rfa,
                "priority": round(score, 2), "team_rank": rank + 1,
            })
        try:
            _books = cap_books_for_session(session)
            sync_team_cap_fields(
                team, league, sim,
                season_year=_books["season_year"],
                calendar_cursor=_books["calendar_cursor"],
                regular_season_last_index=_books["regular_season_last_index"],
                count_expiring=_books["count_expiring"],
                opening_day=_books["opening_day"],
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    out["count"] = len(out["extended"])
    if out["extended"]:
        log = getattr(session, "cpu_in_season_extensions", None)
        if not isinstance(log, list):
            log = []
        log.extend(out["extended"])
        session.cpu_in_season_extensions = log[-400:]
    return out


def run_cpu_in_season_free_agency(
    session: Any,
    *,
    max_signings: int = 2,
    min_fit: float = 0.55,
    cooldown_days: int = 20,
) -> Dict[str, Any]:
    """Controlled in-season CPU free-agent activity at a transaction checkpoint.

    Reuses the same need/fit/negotiation path as the offseason market but with tight
    guardrails so the CPU reacts to genuine holes without flooding the league:
      * at most `max_signings` league-wide per checkpoint,
      * a per-team cooldown so a team cannot sign repeatedly on consecutive checkpoints,
      * only when a team has a real positional need (high need score or an unfilled hole),
      * players must ACCEPT through negotiation — no force-sign of a rejected offer.
    """
    try:
        from services.contract_economy import sync_live_production_lines as _sync_lpl
    
        _sync_lpl(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    sim = session.sim
    league = getattr(sim, "league", None)
    if league is None:
        return {"signings": [], "count": 0}
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    rng = sim.rng
    day = int(getattr(session, "calendar_days_finished", 0) or 0)

    # Idempotency: never run the same season/day checkpoint twice (guards double-finalize
    # of a calendar day and save/reload re-advancing an already-processed day).
    marker = [int(season_year), int(day)]
    if list(getattr(session, "_last_cpu_fa_checkpoint", []) or []) == marker:
        return {"signings": [], "count": 0, "skipped": "already_processed"}

    cooldowns: Dict[str, int] = getattr(session, "_cpu_fa_cooldowns", None) or {}
    fa_pool = list(_get(league, "free_agents", None) or [])
    if not fa_pool:
        session._last_cpu_fa_checkpoint = marker
        return {"signings": [], "count": 0}

    user_tid = str(getattr(session, "user_team_id", "") or "")
    cpu_teams = [
        t for t in (_get(league, "teams", None) or [])
        if str(_get(t, "team_id", "") or _get(t, "id", "")) != user_tid
    ]
    rng.shuffle(cpu_teams)

    signings: List[Dict[str, Any]] = []
    for team in cpu_teams:
        if len(signings) >= max_signings:
            break
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
        if day - int(cooldowns.get(tid, -9999)) < cooldown_days:
            continue

        ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
        top_need = max(ctx["need_score"].values()) if ctx.get("need_score") else 0.0
        counts = ctx.get("counts") or {}
        emergency_pos: Optional[str] = None
        for pos in CPU_POSITIONS:
            n = int(counts.get(pos, 0) or 0)
            if n == 0:
                emergency_pos = pos
                break
            if pos == "G" and n == 1:
                emergency_pos = "G"
                break

        if ctx["cap_space_m"] < LEAGUE_MINIMUM_AAV_M * 2 or ctx["slots_remaining"] <= 0:
            continue
        if emergency_pos is None and top_need < 0.6:
            continue

        window = ctx["window"]
        scored: List[Tuple[float, Any, float, int, List[str]]] = []
        for player in fa_pool:
            pos = _position_bucket(player)
            if emergency_pos is None:
                if float(ctx["need_score"].get(pos, 0)) < 0.55:
                    continue
            elif pos != emergency_pos:
                continue
            fair = compute_fair_aav(player, team, league)
            offer_aav = round(min(fair * rng.uniform(0.92, 1.03), ctx["cap_space_m"] * 0.30), 3)
            if offer_aav < LEAGUE_MINIMUM_AAV_M:
                continue
            if cpu_signing_blocked(team, player, ctx, offer_aav) and emergency_pos is None:
                continue
            _, years, _ = generate_contract_terms(player, team, league, rng, context="ufa")
            fit, reasons = score_free_agent_fit(team, player, ctx, offer_aav, years, league)
            if fit < min_fit and emergency_pos is None:
                continue
            scored.append((fit, player, offer_aav, years, reasons))

        if not scored:
            continue
        scored.sort(key=lambda row: -row[0])

        for fit, player, offer_aav, years, reasons in scored[:4]:
            agreed, final_aav, final_years = _cpu_negotiate_offer(
                team, player, league, offer_aav, years, ctx, context="ufa", session=session,
            )
            if not agreed:
                continue
            result = sign_player_to_team(
                player, team, league, season_year,
                {"aav_m": final_aav, "years": final_years, "context": "ufa", "force": True},
            )
            if not result.get("ok"):
                continue
            if player in fa_pool:
                fa_pool.remove(player)
            cooldowns[tid] = day
            if emergency_pos is not None:
                team_label = str(_get(team, "name", "") or _get(team, "city", "") or tid)
                _emit_contract_storyline(
                    session,
                    f"Emergency signing: {team_label} adds {_player_name(player)} at {emergency_pos}",
                    kind="emergency_fa",
                    severity="high",
                )
            signings.append({
                "team_id": tid,
                "player_id": _player_id(player),
                "aav_m": final_aav,
                "years": final_years,
                "position": _position_bucket(player),
                "fit_score": round(fit, 3),
                "window": window,
                "fit_reasons": reasons[:3],
            })
            break

    session._cpu_fa_cooldowns = cooldowns
    session._last_cpu_fa_checkpoint = marker
    if signings:
        league.free_agents = fa_pool
    return {"signings": signings, "count": len(signings)}



#: CPU RFAs at or above this OVR stay qualified-but-unsigned for the first days of
#: free agency, so they can be offer-sheeted (by the user or another club).
RFA_OFFER_SHEET_WINDOW_MIN_OVR = 84.0


def _worth_clearing_cap(team: Any, player: Any, league: Any = None) -> bool:
    """Stars, the top of the roster, and young core pieces are worth making room for.

    A rebuilding club only does this for players 26 or under.
    """
    ovr = _player_ovr(player)
    age = _player_age(player)
    roster = [p for p in list(_get(team, "roster", None) or []) if p is not player]
    better = sum(1 for p in roster if _player_ovr(p) > ovr + 0.01)
    core = ovr >= 86 or better < 3 or (age <= 26 and ovr >= 84)
    if not core:
        return False
    window = str(_get(team, "gm_window", "") or getattr(team, "window", "") or "").lower()
    if window in ("rebuilder", "rebuild", "tank", "retool") and age > 26:
        return False
    return True


def clear_cap_to_keep(
    session: Any,
    team: Any,
    player: Any,
    market_aav: float,
    league: Any,
    sim: Any,
    season_year: int,
) -> Dict[str, Any]:
    """Make room for one core player. Stops once the club has given up about 60% of his value."""
    if not _worth_clearing_cap(team, player, league):
        return {"ok": False, "moves": [], "cleared_m": 0.0, "reason": "not_core"}
    snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
    space = float(snap.get("usable_cap_space_m") or 0)
    shortfall = float(market_aav) - space + 0.5
    if shortfall <= 0.05:
        return {"ok": True, "moves": [], "cleared_m": 0.0, "shortfall_m": 0.0}
    ovr = _player_ovr(player)
    star_value = max(8.0, (ovr - 75.0) * 2.0)
    lost = 0.0
    cleared = 0.0
    moves: List[str] = []
    keep_id = _player_id(player)
    keep_name = _player_name(player)
    club = str(_get(team, "name", "") or _get(team, "abbreviation", "") or _team_id(team))
    notes = getattr(session, "notifications", None)

    def _log(text: str) -> None:
        moves.append(text)
        if isinstance(notes, list):
            notes.append(text)

    def _stopped() -> bool:
        return shortfall <= 0.05 or lost > star_value * 0.60

    roster = [p for p in list(_get(team, "roster", None) or []) if _player_id(p) != keep_id]
    roster.sort(key=lambda p: (0 if is_waiver_exempt(p, team, league) else 1, player_cap_hit_millions(p)))
    for other in roster:
        if _stopped():
            break
        if getattr(other, "is_buried", False) or getattr(other, "in_minors", False):
            continue
        hit = player_cap_hit_millions(other)
        if hit <= 0 or hit > float(BURY_RELIEF_CAP_M) + 1e-9:
            continue
        exempt = is_waiver_exempt(other, team, league)
        res = bury_player_contract(team, other, league, skip_waiver_check=exempt)
        if not res.get("ok"):
            continue
        saved = float(res.get("bury_savings_m") or hit)
        shortfall -= saved
        cleared += saved
        _log(f"{club} clears space for {keep_name}: assigned {_player_name(other)} to the AHL (${saved:.2f}M).")

    if not _stopped():
        try:
            cands = identify_cap_casualty_candidates(team, league, sim, season_year=season_year, include_protected=False)
        except Exception:
            cands = []
        cands = [
            c for c in cands
            if str(c.get("player_id") or "") != keep_id
            and c.get("tradeable") and not c.get("has_nmc")
            and float(c.get("overall") or 0) < 86
        ]
        cands.sort(key=lambda c: -float(c.get("bad_score") or 0))
        team_by_id = dict(getattr(session, "team_by_id", None) or _team_by_id_from_league(league))
        user_tid = str(getattr(session, "user_team_id", "") or "")
        pick_cost = {1: 12.0, 2: 7.0, 3: 4.0, 4: 2.0, 5: 1.0}
        for cand in cands[:5]:
            if _stopped():
                break
            hit = float(cand.get("cap_hit_m") or 0)
            if hit < 1.0:
                continue
            cost = sum(pick_cost.get(int(r), 2.0) for r in cap_relief_price(cand))
            if lost + cost > star_value * 0.60:
                continue
            partners = find_cap_casualty_trade_partners(
                league, team, cand, sim, season_year=season_year, user_team_id=user_tid,
            )
            if not partners:
                continue
            buyer = team_by_id.get(str(partners[0].get("team_id") or ""))
            if buyer is None:
                continue
            try:
                package = build_cap_casualty_trade_package(team, buyer, cand, league, sim, season_year=season_year)
                res = execute_cap_casualty_trade(
                    league, team, buyer, package, reason="clear_for_core",
                    sim=sim, season_year=season_year, team_by_id=team_by_id,
                    user_team_id=user_tid, session=session,
                )
            except Exception:
                _swallowed_log.debug("clear-for-core trade failed", exc_info=True)
                continue
            if not res.get("ok"):
                continue
            lost += cost
            shortfall -= hit
            cleared += hit
            _log(f"{club} clears space for {keep_name}: moved {cand.get('name')} (${hit:.2f}M) for futures.")
            break

    if not _stopped():
        for other in list(_get(team, "roster", None) or []):
            if _stopped():
                break
            if _player_id(other) == keep_id or _player_ovr(other) >= 84:
                continue
            if _player_age(other) <= 30 or _contract_years_remaining(other) < 2:
                continue
            est = estimate_buyout(other, team=team, league=league, season_year=season_year)
            savings = float(est.get("cap_savings_m") or 0)
            if savings < min(shortfall, 1.0):
                continue
            cost = savings * 0.35
            if lost + cost > star_value * 0.60:
                continue
            res = execute_buyout(team, other, league, season_year)
            if not res.get("ok"):
                continue
            lost += cost
            shortfall -= savings
            cleared += savings
            _log(f"{club} clears space for {keep_name}: bought out {_player_name(other)} (${savings:.2f}M this year).")
            break

    return {
        "ok": shortfall <= 0.05,
        "moves": moves,
        "cleared_m": round(cleared, 3),
        "value_lost": round(lost, 2),
        "shortfall_m": round(max(0.0, shortfall), 3),
    }


def _rfa_release_or_qualify(
    team: Any,
    pid: str,
    league: Any,
    season_year: int,
    *,
    ovr: float,
    qo: float,
    market: float,
    fa_day: Optional[int],
    final: bool,
    reason: str,
    budget_snap: Optional[Dict[str, Any]] = None,
) -> str:
    """After FA day 6 a deferred RFA gets his qualifying offer instead of a release.

    A genuine non-tender (low overall, and the qualifying offer is more than he is worth) still walks.
    """
    settle = bool(final) or (fa_day is not None and int(fa_day) >= 6)
    non_tender = ovr < 78 and float(qo) > max(float(market), LEAGUE_MINIMUM_AAV_M) * 1.05
    if not settle and not non_tender:
        # Before the window closes a club never lets a real RFA walk: it keeps his rights
        # and tries again (released early, a 91-overall 22-year-old hit the open market as a UFA).
        return "deferred"
    if settle and not non_tender:
        qo_result = qualify_rfa(team, pid, league, season_year, budget_snap=budget_snap)
        if qo_result.get("ok"):
            return "qualified"
        if ovr >= 82 or (ovr >= 78 and (p := next((e.get("player_ref") for e in _ensure_rfa_rights_list(team) if str(e.get("player_id")) == str(pid)), None)) is not None and _player_age(p) <= 25):
            # A club never lets a good young player walk over a cap or slot squeeze; the
            # offseason allows a 10% overage and the QO is tendered anyway.
            qo_result = qualify_rfa(team, pid, league, season_year, force=True, budget_snap=budget_snap)
            if qo_result.get("ok"):
                return "qualified"
    release_rfa_rights(team, pid, league, session=None, sync=budget_snap is None)
    return "released"


def _rfa_entry_has_live_sheet(entry: Dict[str, Any]) -> bool:
    sheet = entry.get("offer_sheet_pending")
    return isinstance(sheet, dict) and str(sheet.get("status") or "pending") == "pending"


def run_cpu_rfa_decisions(
    session: Any,
    *,
    fa_day: Optional[int] = None,
    final: bool = False,
    schedule_only: bool = False,
) -> Dict[str, Any]:
    """Resolve every CPU team's restricted free agents each offseason.

    Without this pass, expiring RFAs are stripped off CPU rosters into `rfa_rights`
    limbo and never come back — young, cost-controlled talent silently disappears
    season after season. Here each CPU team decides, through the SAME acceptance
    system the user faces, whether to re-sign each RFA (a bridge/qualifying-style
    deal) or walk away and let him reach unrestricted free agency. The user team is
    intentionally skipped so the human still manages his own RFAs in the contract
    office.
    """
    sim = session.sim
    league = getattr(sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")

    re_signed: List[Dict[str, Any]] = []
    walked: List[Dict[str, Any]] = []
    deferred: List[Dict[str, Any]] = []

    if schedule_only:
        # Spread CPU decisions across the 7-day exclusive window. Signing the
        # whole league the moment the desk opens left no negotiation time.
        for team in _get(league, "teams", None) or []:
            tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
            if tid == user_tid:
                continue
            for entry in list(_ensure_rfa_rights_list(team)):
                if entry.get("cpu_resolve_day"):
                    continue
                player = entry.get("player_ref")
                age_now = _player_age(player) if player is not None else 26
                ovr_now = _player_ovr(player) if player is not None else 70.0
                seed = _stable_seed("rfa-window", entry.get("player_id"), season_year)
                if age_now <= 22 or ovr_now >= 82:
                    entry["cpu_resolve_day"] = 1 + (seed % 3)
                else:
                    entry["cpu_resolve_day"] = 3 + (seed % 5)
                deferred.append({
                    "team_id": tid,
                    "player_id": str(entry.get("player_id") or ""),
                    "resolve_day": entry["cpu_resolve_day"],
                })
        return {
            "re_signed": re_signed,
            "walked": walked,
            "deferred": deferred,
            "re_signed_count": 0,
            "walked_count": 0,
            "scheduled": True,
        }

    for team in _get(league, "teams", None) or []:
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
        if tid == user_tid:
            continue
        rights = list(_ensure_rfa_rights_list(team))
        if not rights:
            continue
        # Offer-sheet window. Signing every RFA the moment the market opened left
        # nobody to offer-sheet. Notable RFAs are qualified and stay unsigned for a
        # few market days; a pending sheet is the rights team's match decision.
        if not final:
            due: List[Dict[str, Any]] = []
            # One cap read per club: nothing is signed in this pre-check, so the books don't
            # move (a snapshot per RFA was ~650 full cap rebuilds per market day).
            try:
                _team_space_now = float(
                    get_team_cap_snapshot_full(team, league, sim, season_year=season_year).get("usable_cap_space_m") or 0
                )
            except Exception:
                _team_space_now = None
            for entry in rights:
                if _rfa_entry_has_live_sheet(entry):
                    continue
                player = entry.get("player_ref")
                ovr_now = _player_ovr(player) if player is not None else 0.0
                if _team_space_now is not None:
                    space_now = _team_space_now
                else:
                    # No readable cap book: don't assume a star fits.
                    space_now = 0.0 if ovr_now >= RFA_OFFER_SHEET_WINDOW_MIN_OVR else 99.0
                # Only a real offer-sheet target waits. Everyone else is signed or qualified now.
                notable = player is not None and ovr_now >= RFA_OFFER_SHEET_WINDOW_MIN_OVR and space_now < 3.0
                if fa_day is None:
                    if notable:
                        entry["qualified"] = True
                        entry["cpu_resolve_day"] = 3 + (
                            _stable_seed("rfa-window", entry.get("player_id"), season_year) % 4
                        )
                        deferred.append({
                            "team_id": tid,
                            "player_id": str(entry.get("player_id") or ""),
                            "resolve_day": entry["cpu_resolve_day"],
                        })
                        continue
                elif int(entry.get("cpu_resolve_day") or 0) > int(fa_day):
                    continue
                due.append(entry)
            rights = due
            if not rights:
                continue
        else:
            rights = [e for e in rights if not _rfa_entry_has_live_sheet(e)]

        # Re-evaluate need/cap once per team; the snapshot inside sign_player_to_team
        # keeps the hard cap/slot gates authoritative between individual signings.
        ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
        # Best RFAs first so scarce cap/slots go to the players worth keeping.
        rights.sort(key=lambda r: -float(r.get("overall") or 0))

        _snap_cached: Optional[Dict[str, Any]] = None
        _team_touched = False
        for entry in rights:
            player = entry.get("player_ref")
            pid = str(entry.get("player_id", "") or "")
            if player is None:
                # Orphaned rights row (player object lost) — drop it so it can't
                # accumulate forever.
                _snap_cached = None
                remove_rfa_rights(team, pid)
                continue

            ovr = _player_ovr(player)
            pos = _position_bucket(player)
            qo = float(entry.get("qualifying_offer_aav_m") or LEAGUE_MINIMUM_AAV_M)
            # Non-tender: no club qualifies a player who isn't even AHL calibre. Every
            # 51-62 overall RFA was getting a QO (7-8 per club), landing on the NHL list
            # at ~$0.94M each and filling the 50-contract list, so real UFAs and RFAs
            # walked for "no room".
            _pot_now = _player_potential(player)
            if _pot_now and _pot_now <= 1.5:
                _pot_now *= 99.0
            _age_tender = _player_age(player)
            if ovr < 68 and not (_age_tender <= 23 and _pot_now >= 74 and ovr >= 58):
                release_rfa_rights(team, pid, league, session=None, sync=False)
                _team_touched = True
                walked.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "reason": "non_tender",
                })
                continue
            demand = compute_player_demand(player, team, league, context="rfa")
            market = float(demand["market_value_m"])

            # Re-read the books only after something changed them (a signing or a QO);
            # the hard cap/slot gate inside sign_player_to_team stays authoritative.
            if _snap_cached is None:
                _snap_cached = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
            snap = _snap_cached
            cap_space = float(snap.get("usable_cap_space_m", 0) or 0)
            slots_left = int(snap.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)) - int(
                snap.get("contract_slots_used", 0)
            )

            # A team pays the retention premium for its own RFA (the leverage flows to
            # the club, but a valuable young player still commands a real deal). Meet a
            # reasonable term and open near his demand, bounded by cap space; the hard
            # cap/slot check inside sign_player_to_team stays authoritative.
            if slots_left <= 0 and (ovr >= 72 or _player_age(player) <= 22) and _cpu_free_contract_slot(team, max(ovr, 70.0)):
                # Full list: move a minors veteran to an AHL deal before letting an RFA walk.
                _snap_cached = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
                snap = _snap_cached
                cap_space = float(snap.get("usable_cap_space_m", 0) or 0)
                slots_left = int(snap.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)) - int(
                    snap.get("contract_slots_used", 0)
                )
            want = float(demand["want_aav_m"])
            want_years = int(demand["want_years"])
            years = max(2, min(want_years, 6))
            retain_ceiling = min(cap_space * 0.9, want * 1.08)
            start_aav = round(max(qo, min(want, retain_ceiling)), 3)

            overload = bool(ctx["overload"].get(pos)) and ovr < ctx["best_ovr"].get(pos, 0.0) + 2.0
            unaffordable = cap_space < start_aav or slots_left <= 0
            if unaffordable and _worth_clearing_cap(team, player, league):
                clear_cap_to_keep(session, team, player, market, league, sim, season_year)
                snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
                cap_space = float(snap.get("usable_cap_space_m", 0) or 0)
                slots_left = int(snap.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)) - int(
                    snap.get("contract_slots_used", 0)
                )
                retain_ceiling = min(cap_space * 0.9, want * 1.08)
                start_aav = round(max(qo, min(want, retain_ceiling)), 3)
                unaffordable = cap_space < start_aav or slots_left <= 0

            # 18- and 19-year-olds were walking because their overall was still
            # in the 70s. A qualifying offer that fits keeps the asset.
            age_now = _player_age(player)
            young_asset = age_now <= 22 and slots_left > 0 and cap_space >= float(qo)
            if young_asset:
                overload = False
                unaffordable = False
            # Walk away from cheap depth pieces the team has no room/need for; keep
            # anyone with real value if it can be afforded.
            if slots_left <= 0 or (overload and ovr < 78) or (unaffordable and ovr < 80):
                _snap_cached = snap
                _team_touched = True
                outcome = _rfa_release_or_qualify(
                    team, pid, league, season_year, ovr=ovr, qo=qo, market=market,
                    fa_day=fa_day, final=final, reason="no_room" if unaffordable else "surplus",
                    budget_snap=_snap_cached,
                )
                if outcome == "qualified":
                    re_signed.append({
                        "team_id": tid, "player_id": pid, "overall": round(ovr),
                        "position": pos, "aav_m": qo, "years": 1, "method": "qualifying_offer",
                    })
                else:
                    walked.append({
                        "team_id": tid, "player_id": pid, "overall": round(ovr),
                        "position": pos, "reason": "no_room" if unaffordable else "surplus",
                    })
                continue

            spendable = float(ctx.get("spendable_cap_space_m", cap_space) or cap_space)
            two_year_cost = start_aav * min(2, years)

            # Depth RFAs: 1-year qualifying offer instead of a multi-year chase.
            if ovr < 80 or (ovr < 82 and two_year_cost > spendable * 0.85):
                _snap_cached = snap
                _team_touched = True
                qo_result = qualify_rfa(team, pid, league, season_year, budget_snap=_snap_cached)
                if qo_result.get("ok"):
                    re_signed.append({
                        "team_id": tid, "player_id": pid, "overall": round(ovr),
                        "position": pos, "aav_m": qo, "years": 1, "method": "qualifying_offer",
                    })
                else:
                    outcome = _rfa_release_or_qualify(
                        team, pid, league, season_year, ovr=ovr, qo=qo, market=market,
                        fa_day=fa_day, final=final, reason=str(qo_result.get("reason") or "qo_failed"),
                        budget_snap=_snap_cached,
                    )
                    if outcome == "qualified":
                        re_signed.append({
                            "team_id": tid, "player_id": pid, "overall": round(ovr),
                            "position": pos, "aav_m": qo, "years": 1, "method": "qualifying_offer",
                        })
                    else:
                        walked.append({
                            "team_id": tid, "player_id": pid, "overall": round(ovr),
                            "position": pos, "reason": str(qo_result.get("reason") or "qo_failed"),
                        })
                continue

            neg_rounds = 5 if ovr >= 88 else (3 if ovr >= 82 else 2)
            agreed, final_aav, final_years = _cpu_negotiate_offer(
                team, player, league, start_aav, years, ctx, context="rfa",
                ceiling=retain_ceiling, max_rounds=neg_rounds, session=session,
            )
            if agreed:
                _snap_cached = None
                result = sign_player_to_team(
                    player, team, league, season_year,
                    {
                        "aav_m": final_aav,
                        "years": final_years,
                        "context": "rfa",
                        "rights": "RFA",
                        "force": True,
                    },
                )
                if result.get("ok"):
                    _snap_cached = None
                    remove_rfa_rights(team, pid)
                    re_signed.append({
                        "team_id": tid, "player_id": pid, "overall": round(ovr),
                        "position": pos, "aav_m": final_aav, "years": final_years,
                        "method": "negotiated",
                    })
                else:
                    _snap_cached = None
                    outcome = _rfa_release_or_qualify(
                        team, pid, league, season_year, ovr=ovr, qo=qo, market=market,
                        fa_day=fa_day, final=final, reason="sign_failed",
                    )
                    if outcome == "qualified":
                        re_signed.append({
                            "team_id": tid, "player_id": pid, "overall": round(ovr),
                            "position": pos, "aav_m": qo, "years": 1, "method": "qualifying_offer",
                        })
                    else:
                        walked.append({
                            "team_id": tid, "player_id": pid, "overall": round(ovr),
                            "position": pos, "reason": str(result.get("reason") or "sign_failed"),
                        })
                continue

            # Failed negotiation → salary arbitration for valuable RFAs.
            if _player_age(player) >= 20 and ovr >= 82:
                team_ask = round(market * 0.90, 3)
                player_ask = round(want, 3)
                award, award_years = compute_arbitration_award(
                    player, team, league,
                    team_offer_m=team_ask,
                    player_ask_m=player_ask,
                    season_year=season_year,
                )
                _snap_cached = None
                result = sign_player_to_team(
                    player, team, league, season_year,
                    {
                        "aav_m": award,
                        "years": award_years,
                        "context": "rfa",
                        "rights": "RFA",
                        "force": True,
                    },
                )
                if result.get("ok"):
                    _snap_cached = None
                    remove_rfa_rights(team, pid)
                    re_signed.append({
                        "team_id": tid, "player_id": pid, "overall": round(ovr),
                        "position": pos, "aav_m": award, "years": award_years,
                        "method": "arbitration",
                    })
                    continue

            _snap_cached = None
            outcome = _rfa_release_or_qualify(
                team, pid, league, season_year, ovr=ovr, qo=qo, market=market,
                fa_day=fa_day, final=final, reason="no_agreement",
            )
            if outcome == "qualified":
                re_signed.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "aav_m": qo, "years": 1, "method": "qualifying_offer",
                })
            else:
                walked.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "reason": "no_agreement",
                })
        if _team_touched:
            # Tenders and releases above skip the per-player mirror refresh; one per club.
            try:
                sync_team_cap_fields(team, league, sim)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

    return {
        "re_signed": re_signed,
        "walked": walked,
        "deferred": deferred,
        "re_signed_count": len(re_signed),
        "walked_count": len(walked),
        "deferred_count": len(deferred),
    }


def run_cpu_own_ufa_resign(session: Any) -> Dict[str, Any]:
    """CPU clubs re-sign their own exclusive UFAs before Opening Day opens the market.

    Without this, every expired UFA (including 90+ OVR stars) dumps into the open
    FA pool the moment exclusivity clears — Kucherov/Makar/Crosby style free agents
    on day 1.
    """
    sim = session.sim
    league = getattr(sim, "league", None)
    if league is None:
        return {"re_signed": [], "walked": [], "re_signed_count": 0, "walked_count": 0}
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    team_by_id = getattr(session, "team_by_id", None) or {}

    def _resolve_team(tid: str) -> Any:
        t = team_by_id.get(str(tid)) if isinstance(team_by_id, dict) else None
        if t is not None:
            return t
        for cand in _get(league, "teams", None) or []:
            cid = str(_get(cand, "team_id", "") or _get(cand, "id", ""))
            if cid == str(tid):
                return cand
        return None

    # Group exclusive UFAs by former club.
    by_team: Dict[str, List[Any]] = {}
    for p in list(_get(league, "free_agents", None) or []):
        if _get(p, "retired", False):
            continue
        from_tid = str(
            getattr(p, "ufa_from_team_id", None)
            or getattr(p, "previous_nhl_team_id", None)
            or ""
        )
        if not from_tid or from_tid == user_tid:
            continue
        exclusive = bool(getattr(p, "ufa_exclusive", False))
        # Only this summer's class. Old free agents still carried a former-club tag and
        # were re-flagged exclusive every July (~170 stale names a summer on the 4y save).
        _ex_season = getattr(p, "ufa_exclusive_season", None)
        _stale = False
        try:
            _stale = _ex_season is not None and int(_ex_season) != season_year
        except (TypeError, ValueError):
            _stale = False
        if _stale or (_ex_season is None and not exclusive):
            if exclusive:
                # Old exclusivity never cleared: he'd be hidden from every CPU bid.
                try:
                    setattr(p, "ufa_exclusive", False)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            continue
        if not exclusive and bool(getattr(session, "free_agency_open", False)):
            continue
        if not exclusive:
            # Pre-open: treat tagged former club as exclusive home rights.
            try:
                setattr(p, "ufa_exclusive", True)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        by_team.setdefault(from_tid, []).append(p)

    re_signed: List[Dict[str, Any]] = []
    walked: List[Dict[str, Any]] = []
    fa_pool = list(_get(league, "free_agents", None) or [])

    for tid, players in by_team.items():
        team = _resolve_team(tid)
        if team is None:
            continue
        ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
        players.sort(key=lambda p: -float(_player_ovr(p)))

        for player in players:
            pid = _player_id(player)
            ovr = _player_ovr(player)
            pos = _position_bucket(player)
            if ovr < 66:
                # Not NHL or AHL calibre: no offer (and no cap read per scrub).
                try:
                    setattr(player, "ufa_exclusive", False)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                walked.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "reason": "surplus",
                })
                continue
            demand = compute_player_demand(player, team, league, context="re_sign")
            want = float(demand["want_aav_m"])
            want_years = int(demand["want_years"])
            years = max(1, min(want_years, 7 if ovr >= 88 else 5))

            snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
            cap_space = float(snap.get("usable_cap_space_m", 0) or 0)
            slots_left = int(snap.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)) - int(
                snap.get("contract_slots_used", 0)
            )
            # Franchise priorities get nearly all remaining room; depth does not.
            retain_frac = 0.98 if ovr >= 88 else (0.92 if ovr >= 84 else 0.85)
            retain_ceiling = min(cap_space * retain_frac, want * 1.12)
            start_aav = round(max(LEAGUE_MINIMUM_AAV_M, min(want, retain_ceiling)), 3)

            overload = bool(ctx["overload"].get(pos)) and ovr < ctx["best_ovr"].get(pos, 0.0) + 2.0
            if overload:
                # "Overloaded" was a head count: five centres on the list (a 60-overall
                # call-up included) sent an 82 home. He's surplus only if he wouldn't
                # crack the club's top group at his position.
                _same = sorted(
                    (float(_player_ovr(q)) for q in _active_roster(team)
                     if q is not player and _position_bucket(q) == pos),
                    reverse=True,
                )
                _keep_n = max(1, int(CPU_POSITION_OVERLOAD.get(pos, 5)) - 1)
                if len(_same) < _keep_n or ovr > _same[_keep_n - 1]:
                    overload = False
            if slots_left <= 0 and ovr >= 72 and not overload and _cpu_free_contract_slot(team, ovr):
                snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
                slots_left = int(snap.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)) - int(
                    snap.get("contract_slots_used", 0)
                )
            unaffordable = cap_space < start_aav or slots_left <= 0
            if unaffordable and _worth_clearing_cap(team, player, league):
                clear_cap_to_keep(session, team, player, want, league, sim, season_year)
                snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
                cap_space = float(snap.get("usable_cap_space_m", 0) or 0)
                slots_left = int(snap.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)) - int(
                    snap.get("contract_slots_used", 0)
                )
                retain_ceiling = min(cap_space * retain_frac, want * 1.12)
                start_aav = round(max(LEAGUE_MINIMUM_AAV_M, min(want, retain_ceiling)), 3)
                unaffordable = cap_space < start_aav or slots_left <= 0

            # Good players reach the open market when the club is full at the position
            # or cannot pay. 88+ still get a real offer instead of a straight release.
            if slots_left <= 0 or (overload and ovr < 86) or (unaffordable and ovr < 87):
                try:
                    setattr(player, "ufa_exclusive", False)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                walked.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "reason": "no_room" if unaffordable else "surplus",
                })
                continue

            if unaffordable and cap_space < LEAGUE_MINIMUM_AAV_M * 1.5:
                # Capped out: an opening offer at the league minimum can't land a star.
                try:
                    setattr(player, "ufa_exclusive", False)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                walked.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "reason": "no_room",
                })
                continue
            if unaffordable:
                # Offer what space allows; player may still reject via negotiation.
                years = min(years, 2 if ovr < 90 else 3)
                affordable = max(LEAGUE_MINIMUM_AAV_M, max(0.0, cap_space) * 0.98)
                start_aav = round(max(LEAGUE_MINIMUM_AAV_M, min(want * 0.92, affordable or want * 0.85)), 3)

            # Losing / tiny-market clubs: elite UFAs often prefer testing free agency.
            # Contenders and bubbles always attempt a serious offer first.
            window = str(ctx.get("window") or getattr(team, "gm_window", "") or "").lower()
            prof = demand.get("profile") or _player_negotiation_profile(player)
            loyalty = float(prof.get("loyalty") or 0.5)
            competitiveness = float(prof.get("competitiveness") or 0.5)
            if ovr >= 86 and window in ("rebuilder", "rebuild", "tank", "retool"):
                rebuilder_rounds = 3 if (loyalty >= 0.6 or competitiveness >= 0.7) else 1
                if cap_space >= max(LEAGUE_MINIMUM_AAV_M * 2, want * 0.55) and slots_left > 0:
                    years = min(years, 3)
                    start_aav = round(min(want * 0.90, cap_space * 0.90), 3)
                    agreed, final_aav, final_years = _cpu_negotiate_offer(
                        team, player, league, start_aav, years, ctx, context="re_sign",
                        ceiling=max(start_aav, min(cap_space * 0.95, want)),
                        max_rounds=rebuilder_rounds,
                        session=session,
                    )
                    if agreed:
                        result = sign_player_to_team(
                            player, team, league, season_year,
                            {
                                "aav_m": final_aav,
                                "years": final_years,
                                "context": "re_sign",
                                "rights": "UFA",
                                "force": True,
                            },
                        )
                        if result.get("ok"):
                            fa_pool = [p for p in fa_pool if _player_id(p) != pid]
                            try:
                                setattr(player, "ufa_exclusive", False)
                            except Exception:
                                _swallowed_log.debug("suppressed exception", exc_info=True)
                            re_signed.append({
                                "team_id": tid, "player_id": pid, "name": _player_name(player),
                                "overall": round(ovr), "position": pos,
                                "aav_m": final_aav, "years": final_years,
                                "note": "rebuilder_retention_attempt",
                            })
                            continue
                try:
                    setattr(player, "ufa_exclusive", False)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                walked.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "reason": "wants_contender",
                })
                continue

            # July needs a real class of good UFAs. Most 90+ stay. A large share of
            # the 80-86 group tests the market, more so when the club is already deep.
            if ovr >= 80:
                if ovr >= 90:
                    walk_p = 0.06
                elif ovr >= 87:
                    walk_p = 0.14
                elif ovr >= 84:
                    walk_p = 0.22
                else:
                    walk_p = 0.30
                walk_p -= (loyalty - 0.5) * 0.16
                # His own mood and stage of career, not just a coin: unhappy players
                # test the market, veterans near the end stay put.
                try:
                    _morale = float(getattr(player, "morale", None) or getattr(player, "happiness", 65) or 65)
                except (TypeError, ValueError):
                    _morale = 65.0
                if _morale < 45:
                    walk_p += 0.15
                elif _morale > 75:
                    walk_p -= 0.08
                if _player_age(player) >= 33:
                    walk_p -= 0.10
                elif _player_age(player) <= 26:
                    walk_p += 0.05
                if window in ("contender", "contend", "win_now", "win-now", "cup_contender"):
                    walk_p *= 0.75
                if overload:
                    walk_p += 0.12
                walk_p = max(0.04, min(0.50, walk_p))
                roll = random.Random(_stable_seed("own_ufa_walk", pid, tid, season_year) & 0xFFFFFFFF).random()
                if roll < walk_p:
                    try:
                        setattr(player, "ufa_exclusive", False)
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
                    walked.append({
                        "team_id": tid, "player_id": pid, "overall": round(ovr),
                        "position": pos, "reason": "tests_market",
                    })
                    continue

            agreed, final_aav, final_years = _cpu_negotiate_offer(
                team, player, league, start_aav, years, ctx, context="re_sign",
                ceiling=max(retain_ceiling, start_aav),
                max_rounds=5 if ovr >= 88 else 3,
                session=session,
            )
            if not agreed:
                try:
                    setattr(player, "ufa_exclusive", False)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                walked.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "reason": "no_agreement",
                })
                continue

            if float(final_aav) > cap_space + 0.01:
                # Forced signings skip cap validation; check the agreed number here.
                try:
                    setattr(player, "ufa_exclusive", False)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                walked.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "reason": "no_room",
                })
                continue
            # Honour the negotiated outcome — do not force-sign a rejected deal.
            result = sign_player_to_team(
                player, team, league, season_year,
                {
                    "aav_m": final_aav,
                    "years": final_years,
                    "context": "re_sign",
                    "rights": "UFA",
                    "force": True,  # execute terms already accepted in negotiate
                },
            )
            if not result.get("ok"):
                try:
                    setattr(player, "ufa_exclusive", False)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                walked.append({
                    "team_id": tid, "player_id": pid, "overall": round(ovr),
                    "position": pos, "reason": str(result.get("reason") or "sign_failed"),
                })
                continue

            # Remove from FA pool if still listed.
            fa_pool = [p for p in fa_pool if _player_id(p) != pid]
            try:
                setattr(player, "ufa_exclusive", False)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            re_signed.append({
                "team_id": tid, "player_id": pid, "name": _player_name(player),
                "overall": round(ovr), "position": pos,
                "aav_m": final_aav, "years": final_years,
            })
            try:
                # Needs change after every signing: two re-signed centres fill the hole.
                ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

    try:
        league.free_agents = fa_pool
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    # League news when a CPU star leaves his club for the open market.
    walk_reason_text = {
        "tests_market": "chose to test free agency",
        "wants_contender": "wants to join a contender rather than rebuild",
        "no_room": "could not fit under the cap",
        "no_agreement": "could not agree on terms",
        "surplus": "was not part of the club's plans",
    }
    try:
        from services.franchise_sim import _record_storyline

        for row in walked:
            if int(row.get("overall") or 0) < 84:
                continue
            team = _resolve_team(row.get("team_id"))
            p_obj = next((p for p in fa_pool if _player_id(p) == row.get("player_id")), None)
            name = _player_name(p_obj) if p_obj is not None else str(row.get("player_id"))
            row["name"] = name
            club = str(_get(team, "name", "") or _team_abbrev(team) or "his club") if team is not None else "his club"
            why = walk_reason_text.get(str(row.get("reason")), "did not re-sign")
            _record_storyline(session, {
                "id": f"story:own_ufa_walk:{season_year}:{row.get('player_id')}",
                "type": "free_agency",
                "kind": "star_walks",
                "headline": f"{name} will hit free agency",
                "details": f"{name} ({row.get('overall')} OVR, {row.get('position')}) is leaving the {club}: he {why}.",
                "team": row.get("team_id"),
                "team_id": row.get("team_id"),
                "player_id": row.get("player_id"),
                "priority": 4 if int(row.get("overall") or 0) >= 88 else 3,
                "date": str(season_year),
            })
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    return {
        "re_signed": re_signed,
        "walked": walked,
        "re_signed_count": len(re_signed),
        "walked_count": len(walked),
    }


def _apply_offer_sheet_decision(
    session: Any,
    sheet: Dict[str, Any],
    *,
    rights_team: Any,
    offering_team: Any,
    player: Any,
    decision: str,
    season_year: int,
    league: Any,
) -> Dict[str, Any]:
    """Match or decline a pending offer sheet (any rights-holding team)."""
    pid = str(sheet.get("player_id", "") or "")
    aav_m = float(sheet.get("aav_m") or 0)
    years = max(1, int(sheet.get("years") or 1))
    cap_hit = compute_prorated_cap_hit_m(aav_m, years, float(sheet.get("signing_bonus_m") or 0))
    contract = normalize_contract_dict({
        "type": "STANDARD",
        "years": years,
        "years_remaining": years,
        "aav_m": aav_m,
        "cap_hit_m": cap_hit,
        "rights_status": "RFA",
        "expiry_year": int(season_year) + years,
        "source": "offer_sheet",
        "is_offer_sheet": True,
    })
    decision_l = str(decision or "").lower()
    if decision_l in ("match", "matched"):
        slot_ok = validate_contract_slots(rights_team, league, additional=1)
        if not slot_ok.get("ok"):
            return {"ok": False, "reason": slot_ok.get("reason")}
        check = _validate_sign_cap(rights_team, cap_hit, league, player=player)
        rtid = str(_get(rights_team, "team_id", "") or _get(rights_team, "id", ""))
        if not check.get("ok") and rtid != str(getattr(session, "user_team_id", "") or ""):
            # CPU clubs clear room to keep a core RFA: bury up to two depth contracts.
            depth = sorted(
                [
                    p for p in list(_get(rights_team, "roster", None) or [])
                    if p is not player
                    and not getattr(p, "in_minors", False)
                    and not getattr(p, "is_buried", False)
                    and _player_ovr(p) < _player_ovr(player) - 6
                    and player_cap_hit_millions(p) > LEAGUE_MINIMUM_AAV_M + 0.4
                ],
                key=lambda p: (_player_ovr(p), -player_cap_hit_millions(p)),
            )
            for victim in depth[:2]:
                try:
                    bury_player_contract(rights_team, victim, league, skip_waiver_check=True)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                    continue
                check = _validate_sign_cap(rights_team, cap_hit, league, player=player)
                if check.get("ok"):
                    break
        if not check.get("ok"):
            return {"ok": False, "reason": check.get("reason")}
        apply_contract_to_player(player, contract, season_year)
        remove_rfa_rights(rights_team, pid)
        roster = list(_get(rights_team, "roster", None) or [])
        if player not in roster:
            roster.append(player)
            rights_team.roster = roster
        sync_team_cap_fields(rights_team, league)
        sheet["status"] = "matched"
        return {"ok": True, "outcome": "matched", "contract": contract}

    apply_contract_to_player(player, contract, season_year)
    remove_rfa_rights(rights_team, pid)
    for cand in _get(league, "teams", None) or []:
        r = list(_get(cand, "roster", None) or [])
        if player in r:
            r.remove(player)
            cand.roster = r
    offering_roster = list(_get(offering_team, "roster", None) or [])
    if player not in offering_roster:
        offering_roster.append(player)
        offering_team.roster = offering_roster
    try:
        player.team_id = str(_get(offering_team, "team_id", "") or _get(offering_team, "id", ""))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    comp = _record_offer_sheet_compensation(
        league,
        offering_team,
        rights_team,
        {"tier": sheet.get("compensation_tier"), "rounds": sheet.get("compensation_rounds")},
        season_year,
    )
    sync_team_cap_fields(offering_team, league)
    sync_team_cap_fields(rights_team, league)
    sheet["status"] = "signed_away"
    return {"ok": True, "outcome": "signed_away", "compensation": comp}


def _last_season_line_fields(session: Any, player: Any) -> Dict[str, Any]:
    """Last season's NHL line for a board row (same shape the FA list rows carry)."""
    try:
        from services.franchise_sim import _fa_list_stat, _fa_nhl_season_line

        nhl = _fa_nhl_season_line(player, session)
        if nhl is None:
            return {}
        return {
            "season_stats": _fa_list_stat(nhl["line"]),
            "games_played": nhl["line"].get("gp", 0),
            "stat_projected": False,
            "stat_league": "NHL",
            "previous_team_abbrev": nhl.get("team_abbrev"),
        }
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return {}


def offer_sheet_window_open(session: Any) -> bool:
    """Offer sheets exist only in summer, once free agency has opened."""
    return (
        str(getattr(session, "phase", "") or "").lower() == "offseason"
        and str(getattr(session, "offseason_stage", "") or "").lower() == "free_agency"
    )


def rfa_row_is_stale(player: Any) -> bool:
    """He has a live deal, so the restricted-rights row left behind means nothing."""
    try:
        return has_active_contract(player) and _contract_years_remaining(player) > 0
    except Exception:
        return False


def clear_stale_rfa_rows(league: Any) -> int:
    """Drop rights rows of players who signed. Returns how many were removed."""
    gone = 0
    for team in list(_get(league, "teams", None) or []):
        rows = _ensure_rfa_rights_list(team)
        keep = [r for r in rows if r.get("player_ref") is None or not rfa_row_is_stale(r["player_ref"])]
        if len(keep) != len(rows):
            gone += len(rows) - len(keep)
            team.rfa_rights = keep
    return gone


def list_offer_sheet_targets(session: Any) -> Dict[str, Any]:
    """Other clubs' unsigned RFAs the user can tender an offer sheet to."""
    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    targets: List[Dict[str, Any]] = []
    if league is None:
        return {"targets": targets, "tiers": [], "max_term": 0}
    sheets_by_pid = {
        str(sh.get("player_id") or ""): sh
        for sh in list(_get(league, "pending_offer_sheets", None) or [])
        if str(sh.get("status") or "pending") == "pending"
    }
    for team in _get(league, "teams", None) or []:
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
        if not tid or tid == user_tid:
            continue
        for entry in list(_ensure_rfa_rights_list(team)):
            player = entry.get("player_ref")
            if player is None or not rfa_offer_sheet_eligible(player, entry) or rfa_row_is_stale(player):
                continue
            pid = _player_id(player)
            sheet = sheets_by_pid.get(pid)
            try:
                demand = compute_player_demand(player, team, league, context="ufa")
            except Exception:
                demand = {}
            market = float(demand.get("market_value_m") or compute_market_value(player, league) or 0.0)
            targets.append({
                "id": pid,
                "player_id": pid,
                "name": _player_name(player),
                "position": _player_pos(player),
                "age": _player_age(player),
                "overall": round(_player_ovr(player)),
                "potential": int(float((_get(player, "ratings", None) or {}).get("dev_potential", 0) or 0)) or None,
                "status": "RFA",
                "ufaOrRfa": "RFA",
                "rights_team_id": tid,
                "rights_team_name": str(_get(team, "name", "") or ""),
                "rights_team_abbrev": _team_abbrev(team),
                "previous_aav_m": round(float(entry.get("previous_aav_m") or 0.0), 3),
                "qualifying_offer_aav_m": round(float(entry.get("qualifying_offer_aav_m") or 0.0), 3),
                "market_value_m": round(market, 3),
                "want_aav_m": round(float(demand.get("want_aav_m") or market), 3),
                "want_years": int(demand.get("want_years") or 0) or None,
                "offer_sheet_pending": bool(sheet),
                "offer_sheet_by_user": bool(sheet and str(sheet.get("offering_team_id")) == user_tid),
                "rights_team_decides_day": int(entry.get("cpu_resolve_day") or 0) or None,
                **_last_season_line_fields(session, player),
            })
    targets.sort(key=lambda r: -float(r.get("overall") or 0))
    return {
        "targets": targets,
        "tiers": _active_offer_sheet_tiers(league),
        "max_term": cba_max_term(league, own_team=False),
    }


def run_cpu_offer_sheet_pass(session: Any, *, max_sheets: int = 4) -> Dict[str, Any]:
    """CPU teams occasionally file offer sheets on eligible RFAs held by other clubs."""
    sim = session.sim
    league = getattr(sim, "league", None)
    if league is None:
        return {"filed": [], "count": 0}
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    rng = getattr(sim, "rng", None) or random.Random(0)
    filed: List[Dict[str, Any]] = []
    team_sheet_counts: Dict[str, int] = {}
    rights_space: Dict[str, float] = {}
    try:
        from app.sim_engine.trades.trade_market_adaptive import league_heat

        heat = float(league_heat(league, day=int(getattr(session, "calendar_cursor", 0) or 0)))
    except Exception:
        heat = 0.0
    user_sheets = 0

    for offering_team in _get(league, "teams", None) or []:
        if len(filed) >= max_sheets:
            break
        off_tid = str(_get(offering_team, "team_id", "") or _get(offering_team, "id", ""))
        if not off_tid or off_tid == user_tid:
            continue
        if team_sheet_counts.get(off_tid, 0) >= 2:
            continue
        ctx = evaluate_team_position_needs(offering_team, league, sim, season_year=season_year)
        window = str(ctx.get("window") or "").lower()
        if window in ("rebuilder", "rebuild", "tank"):
            file_chance = 0.02
        elif window == "contender":
            file_chance = 0.12
        else:
            file_chance = 0.08
        if window not in ("rebuilder", "rebuild", "tank"):
            file_chance += 0.10 * heat
        if rng.random() > file_chance:
            continue

        candidates: List[Tuple[float, Any, Any, Dict[str, Any]]] = []
        for rights_team in _get(league, "teams", None) or []:
            rtid = str(_get(rights_team, "team_id", "") or _get(rights_team, "id", ""))
            if not rtid or rtid == off_tid:
                continue
            on_user = rtid == user_tid and heat >= 0.15 and user_sheets < 1
            for entry in list(_ensure_rfa_rights_list(rights_team)):
                player = entry.get("player_ref")
                if player is None:
                    continue
                ovr = _player_ovr(player)
                if ovr < (78 if on_user else 80) or ovr > 92:
                    continue
                if not rfa_offer_sheet_eligible(player, entry):
                    continue
                pos = _position_bucket(player)
                need = float(ctx["need_score"].get(pos, 0))
                if need < (0.35 - 0.20 * heat if on_user else 0.35):
                    continue
                score = need + ovr * 0.01 + (0.40 * heat if on_user else 0.0)
                # The best target is a good player whose club can't afford to match.
                if rtid not in rights_space:
                    rights_space[rtid] = float(get_team_cap_snapshot_full(rights_team, league, sim, season_year=season_year).get("usable_cap_space_m") or 0.0)
                if rights_space[rtid] < float(compute_market_value(player, league) or 0.0) * 1.05:
                    score += 0.35
                candidates.append((score, player, rights_team, entry))

        if not candidates:
            continue
        candidates.sort(key=lambda row: -row[0])
        chosen = None
        for row in candidates[:4]:
            # Would a smart GM swap those picks for him at that price?
            price = float(compute_market_value(row[1], league) or 0.0) * 1.1
            tier = offer_sheet_compensation_tier(price, league)
            try:
                worth, picks = offer_sheet_trade_off(
                    offering_team, row[1],
                    {"aav_m": price, "years": 4, "offering_team_id": off_tid, "compensation_rounds": tier.get("rounds")},
                    league, season_year,
                )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
                continue
            if worth >= picks * 0.95:
                chosen = row
                break
        if chosen is None:
            continue
        _, player, rights_team, entry = chosen
        market = compute_market_value(player, league)
        years = 4 if _player_ovr(player) >= 84 else 3
        rights_is_user = str(_get(rights_team, "team_id", "") or _get(rights_team, "id", "")) == user_tid
        # Sheets aimed at you are priced to hurt: rich enough that matching squeezes your cap.
        lo, hi = (1.08, 1.20) if rights_is_user else (1.02, 1.12)
        aav_m = round(min(market * rng.uniform(lo, hi), float(ctx.get("cap_space_m", 0) or 0) * 0.92), 3)
        if aav_m < LEAGUE_MINIMUM_AAV_M:
            continue
        res = execute_offer_sheet(
            offering_team, rights_team, player, league, season_year,
            {"aav_m": aav_m, "years": years},
            session=session,
        )
        if res.get("ok"):
            team_sheet_counts[off_tid] = team_sheet_counts.get(off_tid, 0) + 1
            if rights_is_user:
                user_sheets += 1
            filed.append({"team_id": off_tid, "player_id": _player_id(player), "aav_m": aav_m, "years": years})

    return {"filed": filed, "count": len(filed)}


def tick_offer_sheets(
    session: Any,
    *,
    current_day: Optional[int] = None,
    force_finalize: bool = False,
) -> Dict[str, Any]:
    """Advance offer-sheet match clocks; auto-resolve CPU holders and expired user windows."""
    sim = session.sim
    league = getattr(sim, "league", None)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    team_by_id = getattr(session, "team_by_id", None) or {}
    day = int(
        current_day
        if current_day is not None
        else getattr(session, "fa_market_day", None)
        or getattr(session, "calendar_days_finished", 0)
        or 0
    )

    def _team(tid: str) -> Any:
        t = team_by_id.get(str(tid)) if isinstance(team_by_id, dict) else None
        if t is not None:
            return t
        for cand in _get(league, "teams", None) or []:
            if str(_get(cand, "team_id", "") or _get(cand, "id", "")) == str(tid):
                return cand
        return None

    sheets = list(_get(league, "pending_offer_sheets", None) or [])
    resolved: List[Dict[str, Any]] = []
    still_pending: List[Dict[str, Any]] = []

    for sheet in sheets:
        if str(sheet.get("status") or "pending") != "pending":
            still_pending.append(sheet)
            continue
        pid = str(sheet.get("player_id", "") or "")
        rights_team = _team(sheet.get("rights_team_id", ""))
        offering_team = _team(sheet.get("offering_team_id", ""))
        aav_m = round(normalize_money_m(sheet.get("aav_m") or 0), 3)
        max(1, int(sheet.get("years") or 1))
        filed_day = int(sheet.get("filed_day") or 0)
        expires_day = int(sheet.get("expires_day") or (filed_day + OFFER_SHEET_MATCH_WINDOW_DAYS))
        days_elapsed = max(0, day - filed_day)

        if rights_team is None or offering_team is None:
            sheet["status"] = "void"
            resolved.append({**sheet, "outcome": "void"})
            continue

        entry = find_rfa_rights(rights_team, pid)
        player = entry.get("player_ref") if entry else None
        if entry is None or player is None:
            sheet["status"] = "void"
            resolved.append({**sheet, "outcome": "void_no_rights"})
            continue

        rights_tid = str(_get(rights_team, "team_id", "") or _get(rights_team, "id", ""))
        is_user_rights = rights_tid == user_tid

        if is_user_rights and not force_finalize:
            sheet["days_remaining"] = max(0, expires_day - day)
            if days_elapsed >= 4 and not sheet.get("pressure_emitted"):
                _emit_contract_storyline(
                    session,
                    f"Offer sheet decision due soon: match or decline {_player_name(player)} "
                    f"({sheet.get('compensation_label', 'compensation owed')})",
                    kind="offer_sheet",
                    severity="high",
                )
                sheet["pressure_emitted"] = True
            if day < expires_day:
                still_pending.append(sheet)
                continue
            # Day 7+: auto-decline if user has not acted.
            decision = "decline"
        elif is_user_rights and force_finalize:
            # Roster-check finalize settles CPU sheets. The user's match window
            # stays his until it actually expires.
            if day < expires_day:
                sheet["days_remaining"] = max(0, expires_day - day)
                still_pending.append(sheet)
                continue
            decision = "decline"
        else:
            if not force_finalize and days_elapsed < 4:
                sheet["days_remaining"] = max(0, expires_day - day)
                still_pending.append(sheet)
                continue
            if days_elapsed >= 4 and not sheet.get("pressure_emitted"):
                _emit_contract_storyline(
                    session,
                    f"{_get(rights_team, 'name', 'Rights holder')} weighing offer sheet on {_player_name(player)}",
                    kind="offer_sheet",
                )
                sheet["pressure_emitted"] = True
            _match, _why = cpu_should_match_offer_sheet(rights_team, player, sheet, league, session)
            sheet["cpu_match_reason"] = _why
            decision = "match" if _match else "decline"

        if decision == "match":
            if is_user_rights:
                outcome = resolve_user_offer_sheet(session, player_id=pid, decision="match")
            else:
                outcome = _apply_offer_sheet_decision(
                    session, sheet,
                    rights_team=rights_team, offering_team=offering_team, player=player,
                    decision="match", season_year=season_year, league=league,
                )
                sheets_list = list(_get(league, "pending_offer_sheets", None) or [])
                league.pending_offer_sheets = [s for s in sheets_list if s is not sheet]
            if outcome.get("ok"):
                sheet["status"] = "matched"
                resolved.append({**sheet, "outcome": "matched"})
                continue
            if is_user_rights:
                still_pending.append(sheet)
                continue
            # He couldn't be fitted in: the sheet stands and the picks come over.
            sheet["cpu_match_reason"] = "cap"

        if is_user_rights:
            outcome = resolve_user_offer_sheet(session, player_id=pid, decision="decline")
        else:
            outcome = _apply_offer_sheet_decision(
                session, sheet,
                rights_team=rights_team, offering_team=offering_team, player=player,
                decision="decline", season_year=season_year, league=league,
            )
            sheets_list = list(_get(league, "pending_offer_sheets", None) or [])
            league.pending_offer_sheets = [s for s in sheets_list if s is not sheet]
        sheet["status"] = "signed_away" if outcome.get("ok") else "void"
        resolved.append({**sheet, "outcome": sheet["status"], "auto": not is_user_rights or day >= expires_day})

    league.pending_offer_sheets = still_pending
    return {"resolved": resolved, "count": len(resolved), "pending": len(still_pending), "day": day}


def resolve_offer_sheets(session: Any) -> Dict[str, Any]:
    """Finalize all pending offer sheets (roster-check stage)."""
    return tick_offer_sheets(session, force_finalize=True)


def resolve_user_offer_sheet(
    session: Any,
    *,
    player_id: str,
    decision: str,
) -> Dict[str, Any]:
    """User match or decline of a pending offer sheet against their RFA."""
    league = getattr(getattr(session, "sim", None), "league", None)
    user_team = session.team_by_id.get(str(session.user_team_id))
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    if league is None or user_team is None:
        return {"ok": False, "reason": "League/team missing"}
    sheets = list(_get(league, "pending_offer_sheets", None) or [])
    pid = str(player_id)
    user_tid = str(_get(user_team, "team_id", "") or _get(user_team, "id", ""))
    idx = next(
        (
            i
            for i, s in enumerate(sheets)
            if str(s.get("player_id")) == pid and str(s.get("rights_team_id")) == user_tid
        ),
        None,
    )
    if idx is None:
        return {"ok": False, "reason": "No pending offer sheet for this player"}
    sheet = sheets[idx]
    offering_team = session.team_by_id.get(str(sheet.get("offering_team_id") or ""))
    player, _ = _find_player_in_league(league, pid)
    if player is None:
        player = (find_rfa_rights(user_team, pid) or {}).get("player_ref")
    if player is None or offering_team is None:
        return {"ok": False, "reason": "Offer sheet parties missing"}

    aav_m = float(sheet.get("aav_m") or 0)
    years = max(1, int(sheet.get("years") or 1))
    contract = normalize_contract_dict({
        "type": "STANDARD",
        "years": years,
        "years_remaining": years,
        "aav_m": aav_m,
        "cap_hit_m": aav_m,
        "rights_status": "RFA",
        "expiry_year": int(season_year) + years,
        "source": "offer_sheet",
        "is_offer_sheet": True,
    })
    decision_l = str(decision or "").lower()
    if decision_l in ("match", "matched"):
        slot_ok = validate_contract_slots(user_team, league, additional=1)
        if not slot_ok.get("ok"):
            return {"ok": False, "reason": slot_ok.get("reason"), "contract_slots": slot_ok}
        check = _validate_sign_cap(user_team, aav_m, league, player=player)
        if not check.get("ok"):
            return {"ok": False, "reason": check.get("reason")}
        apply_contract_to_player(player, contract, season_year)
        remove_rfa_rights(user_team, pid)
        roster = list(_get(user_team, "roster", None) or [])
        if player not in roster:
            roster.append(player)
            user_team.roster = roster
        sync_team_cap_fields(user_team, league)
        sheet["status"] = "matched"
        sheets.pop(idx)
        league.pending_offer_sheets = sheets
        return {"ok": True, "outcome": "matched", "contract": contract, "offer_sheet": sheet}

    # Decline → player to offering team + compensation
    apply_contract_to_player(player, contract, season_year)
    remove_rfa_rights(user_team, pid)
    for cand in _get(league, "teams", None) or []:
        r = list(_get(cand, "roster", None) or [])
        if player in r:
            r.remove(player)
            cand.roster = r
    offering_roster = list(_get(offering_team, "roster", None) or [])
    if player not in offering_roster:
        offering_roster.append(player)
        offering_team.roster = offering_roster
    comp = _record_offer_sheet_compensation(
        league,
        offering_team,
        user_team,
        {"tier": sheet.get("compensation_tier"), "rounds": sheet.get("compensation_rounds")},
        season_year,
    )
    sync_team_cap_fields(offering_team, league)
    sheet["status"] = "declined"
    sheets.pop(idx)
    league.pending_offer_sheets = sheets
    return {
        "ok": True,
        "outcome": "declined",
        "contract": contract,
        "offer_sheet": sheet,
        "compensation": comp,
    }


def _record_offer_sheet_compensation(
    league: Any,
    offering_team: Any,
    rights_team: Any,
    tier: str,
    season_year: int,
) -> Dict[str, Any]:
    """Charge offer-sheet draft-pick compensation from the offering team to the
    original team. Transfers picks via the pick registry when available; always
    records the compensation on the league for auditing / the draft engine."""
    # Support both legacy tier labels and the expanded CBA-style grid.
    tier_id = "none"
    rounds: List[Any] = []
    if isinstance(tier, dict):
        tier_id = str(tier.get("tier") or "none")
        rounds = list(tier.get("rounds") or [])
    else:
        tier_id = str(tier or "none")

    if not rounds:
        legacy = {"1st+3rd": [1, 3], "2nd": [2], "none": [], "1st_3rd": [1, 3]}
        if tier_id in legacy:
            rounds = list(legacy[tier_id])
        else:
            for probe_aav in (14.1, 10.7, 8.6, 6.4, 4.8, 3.7, 2.8, 2.1, 1.5, 1.2, 0.0):
                info = offer_sheet_compensation_tier(probe_aav)
                if info.get("tier") == tier_id:
                    rounds = list(info.get("rounds") or [])
                    break
    tier = tier_id
    off_tid = str(_get(offering_team, "team_id", "") or _get(offering_team, "id", ""))
    rights_tid = str(_get(rights_team, "team_id", "") or _get(rights_team, "id", ""))
    comp = {
        "offering_team_id": off_tid,
        "rights_team_id": rights_tid,
        "rounds": rounds,
        "season_year": int(season_year) + 1,
        "transferred": [],
    }
    if rounds:
        try:
            from app.sim_engine.trades.trade_pick_registry import (
                get_team_owned_picks,
                transfer_pick,
            )

            owned = get_team_owned_picks(league, off_tid)
            for rnd in rounds:
                # Prefer the offering team's own earliest future pick in that round.
                match = next(
                    (
                        p for p in sorted(owned, key=lambda r: str(r.get("original_team_id") or "") != off_tid)
                        if int(p.get("round", 0)) == rnd
                        and int(p.get("year", 0)) >= int(season_year)
                        and str(p.get("pick_id", "")) not in {t["pick_id"] for t in comp["transferred"]}
                    ),
                    None,
                )
                if match is None:
                    continue
                transfer_pick(league, str(match["pick_id"]), rights_tid)
                comp["transferred"].append({
                    "round": rnd,
                    "year": int(match.get("year", 0)),
                    "pick_id": str(match["pick_id"]),
                })
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    log = _get(league, "offer_sheet_compensation_log", None)
    if not isinstance(log, list):
        try:
            league.offer_sheet_compensation_log = []
            log = league.offer_sheet_compensation_log
        except Exception:
            log = None
    if isinstance(log, list):
        log.append(comp)
    return comp


# ---------------------------------------------------------------------------
# Cap casualty trades (Phase 3c) — last-resort cap relief via realistic trades
# ---------------------------------------------------------------------------

CAP_CASUALTY_MIN_OVERAGE_M = 0.35
CAP_CASUALTY_MIN_CLEAR_M = 0.75


def _team_id(team: Any) -> str:
    return str(_get(team, "team_id", "") or _get(team, "id", "") or "")


def _team_by_id_from_league(league: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for t in _get(league, "teams", None) or []:
        tid = _team_id(t)
        if tid:
            out[tid] = t
    return out


def _append_cap_casualty_log(league: Any, record: Dict[str, Any]) -> None:
    log = _get(league, "cap_casualty_trades", None)
    if not isinstance(log, list):
        try:
            league.cap_casualty_trades = []
        except Exception:
            return
        log = getattr(league, "cap_casualty_trades", [])
    log.append(dict(record))


def get_team_cap_pressure_context(
    team: Any,
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
) -> Dict[str, Any]:
    """Full cap-pressure snapshot for cap-casualty decisioning."""
    needs = evaluate_team_position_needs(team, league, sim, season_year=season_year)
    snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
    overage = max(0.0, -float(snap.get("usable_cap_space_m", 0)))
    tid = _team_id(team)
    protected_ids = [
        _player_id(p) for p in _active_roster(team)
        if is_cap_casualty_trade_protected(p, team, league, season_year=season_year)
    ]
    movable = identify_cap_casualty_candidates(
        team, league, sim, season_year=season_year, include_protected=False,
    )
    return {
        "team_id": tid,
        "cap_overage_m": round(overage, 3),
        "usable_cap_space_m": round(float(snap.get("usable_cap_space_m", 0)), 3),
        "total_cap_hit_m": round(float(snap.get("total_cap_hit_m", 0)), 3),
        "active_cap_hit_m": round(float(snap.get("active_roster_cap_hit_m", 0)), 3),
        "buried_cap_hit_m": round(float(snap.get("buried_cap_hit_m", 0)), 3),
        "contract_slots_used": int(snap.get("contract_slots_used", 0)),
        "contract_slots_limit": int(snap.get("contract_slots_limit", CONTRACT_SLOTS_LIMIT)),
        "roster_count": int(needs.get("roster_count", 0)),
        "window": needs.get("window"),
        "need_score": dict(needs.get("need_score") or {}),
        "counts": dict(needs.get("counts") or {}),
        "overload": dict(needs.get("overload") or {}),
        "protected_player_ids": protected_ids,
        "movable_candidates": len(movable),
        "internal_relief_remaining": _team_has_internal_cap_relief(team, league, sim, season_year),
    }


def _team_has_internal_cap_relief(
    team: Any,
    league: Any,
    sim: Any = None,
    season_year: Optional[int] = None,
    *,
    include_buyout: bool = True,
) -> bool:
    """True if a safe bury/waiver/buyout move could still relieve cap pressure."""
    snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
    overage = max(0.0, -float(snap.get("usable_cap_space_m", 0)))
    if overage < 0.01:
        return False
    min_relief = min(overage, max(0.35, overage * 0.25))

    for p in _active_roster(team):
        if is_compliance_protected(p, team):
            continue
        if has_nmc(p) or has_true_elc_contract(p):
            continue
        hit = player_cap_hit_millions(p)
        if is_waiver_exempt(p, team, league):
            savings = estimate_bury_savings(p)
            if savings >= min_relief:
                return True
        elif _player_ovr(p) < 82 and hit >= min_relief * 0.5:
            return True

    if include_buyout:
        for cand in identify_buyout_candidates(team, league, sim, season_year=season_year):
            if float(cand.get("cap_savings_m", 0) or 0) >= min_relief:
                return True
    return False


def needs_cap_casualty_trade(
    team: Any,
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
    after_compliance: bool = True,
) -> bool:
    # Most clubs are under the cap: read that first, the full context prices every player.
    snap = get_team_cap_snapshot_full(team, league, sim, season_year=season_year)
    if round(max(0.0, -float(snap.get("usable_cap_space_m", 0))), 3) < CAP_CASUALTY_MIN_OVERAGE_M:
        return False
    ctx = get_team_cap_pressure_context(team, league, sim, season_year=season_year)
    if ctx["cap_overage_m"] < CAP_CASUALTY_MIN_OVERAGE_M:
        return False
    if _team_has_internal_cap_relief(
        team, league, sim, season_year, include_buyout=not after_compliance,
    ):
        return False
    if ctx["movable_candidates"] <= 0:
        return False
    best = identify_cap_casualty_candidates(team, league, sim, season_year=season_year)
    if not best:
        return False
    top_hit = float(best[0].get("cap_hit_m", 0) or 0)
    if top_hit < min(CAP_CASUALTY_MIN_CLEAR_M, ctx["cap_overage_m"] * 0.5):
        return False
    return True


def is_cap_casualty_trade_protected(
    player: Any,
    team: Any,
    league: Any = None,
    *,
    season_year: Optional[int] = None,
) -> bool:
    _ = season_year
    if has_nmc(player) or has_ntc(player):
        return True
    if has_true_elc_contract(player):
        return True
    if is_core_player_protected(player, team, league):
        return True
    ovr = _player_ovr(player)
    age = _player_age(player)
    pot = _player_potential(player)
    if age <= 23 and pot >= 76 and ovr >= 74:
        return True
    draft_year = int(_get(player, "draft_year", 0) or _get(player, "draftYear", 0) or 0)
    if draft_year and season_year and (int(season_year) - draft_year) <= 2 and ovr >= 72:
        return True
    if team is not None:
        pos = _position_bucket(player)
        counts = evaluate_team_position_needs(team, league, season_year=season_year)["counts"]
        if counts.get(pos, 0) <= CPU_POSITION_MIN.get(pos, 1):
            return True
    signed_year = int(_get(player, "signed_year", 0) or _get(_get(player, "contract", None), "signed_year", 0) or 0)
    if signed_year and season_year and int(season_year) - signed_year <= 0:
        bad = compute_bad_contract_score(player, team)
        if bad < 0.35:
            return True
    return False


def _score_cap_casualty_candidate(
    player: Any,
    team: Any,
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
) -> float:
    if is_cap_casualty_trade_protected(player, team, league, season_year=season_year):
        return -999.0
    ok, _ = can_trade_player(player)
    if not ok:
        return -999.0
    if not has_active_contract(player):
        return -999.0

    pos = _position_bucket(player)
    ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
    counts = ctx["counts"]
    best = ctx["best_ovr"].get(pos, 0.0)
    ovr = _player_ovr(player)
    hit = player_cap_hit_millions(player)
    bad = compute_bad_contract_score(player, team)
    fair = compute_fair_aav(player, team, league)
    age = _player_age(player)
    yrs = _contract_years_remaining(player)

    score = bad * 2.2 + hit * 0.12
    if hit > fair * 1.12:
        score += (hit - fair) * 0.18
    if age >= 32:
        score += 0.18
    if yrs >= 4 and bad >= 0.2:
        score += 0.12
    if counts.get(pos, 0) > CPU_POSITION_MIN.get(pos, 1) + 1:
        score += 0.22
    if ovr < best - 4 and counts.get(pos, 0) >= CPU_POSITION_MIN.get(pos, 1) + 1:
        score += 0.25
    if pos == "G" and counts.get("G", 0) >= 2 and ovr < best:
        score += 0.30
    if counts.get(pos, 0) <= CPU_POSITION_MIN.get(pos, 1):
        score -= 1.5
    if ovr >= 84:
        score -= 0.8
    if hit < 2.5:
        score *= 0.35
    return round(score, 4)


def identify_cap_casualty_candidates(
    team: Any,
    league: Any = None,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
    include_protected: bool = True,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in _active_roster(team):
        if not include_protected and is_cap_casualty_trade_protected(p, team, league, season_year=season_year):
            continue
        score = _score_cap_casualty_candidate(p, team, league, sim, season_year=season_year)
        if score < 0.05:
            continue
        ok, reason = can_trade_player(p)
        pos = _position_bucket(p)
        ovr = _player_ovr(p)
        hit = player_cap_hit_millions(p)
        out.append({
            "player_id": _player_id(p),
            "name": _player_name(p),
            "position": pos,
            "overall": round(ovr),
            "ovr_band": ovr_band(ovr),
            "cap_hit_m": round(hit, 3),
            "aav_m": round(hit, 3),
            "bad_score": round(compute_bad_contract_score(p, team), 3),
            "fair_aav_m": round(compute_fair_aav(p, team, league), 3),
            "candidate_score": score,
            "tradeable": ok,
            "trade_block_reason": reason if not ok else "",
            "has_ntc": has_ntc(p),
            "has_nmc": has_nmc(p),
            "years_remaining": _contract_years_remaining(p),
            "player_ref": p,
        })
    out.sort(key=lambda r: (-float(r.get("candidate_score", 0)), -float(r.get("cap_hit_m", 0))))
    return out[:8]


def identify_cap_casualty_teams(
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
    user_team_id: str = "",
) -> List[Dict[str, Any]]:
    teams_out: List[Dict[str, Any]] = []
    for team in _get(league, "teams", None) or []:
        tid = _team_id(team)
        if user_team_id and tid == str(user_team_id):
            continue
        if not needs_cap_casualty_trade(team, league, sim, season_year=season_year):
            continue
        ctx = get_team_cap_pressure_context(team, league, sim, season_year=season_year)
        teams_out.append(ctx)
    teams_out.sort(key=lambda r: -float(r.get("cap_overage_m", 0)))
    return teams_out


def score_cap_casualty_trade_partner(
    buyer: Any,
    candidate: Dict[str, Any],
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
) -> float:
    player = candidate.get("player_ref")
    if player is None:
        return 0.0
    pos = str(candidate.get("position") or _position_bucket(player))
    ovr = float(candidate.get("overall", 0) or _player_ovr(player))
    hit = float(candidate.get("cap_hit_m", 0) or player_cap_hit_millions(player))
    bad = float(candidate.get("bad_score", 0) or compute_bad_contract_score(player, buyer))
    ctx = evaluate_team_position_needs(buyer, league, sim, season_year=season_year)
    cap = float(ctx.get("cap_space_m", 0))
    window = str(ctx.get("window") or "bubble")

    if cap < hit + 0.05:
        return 0.0
    if ctx["slots_remaining"] <= 0:
        return 0.0
    if ctx["overload"].get(pos) and ovr < ctx["best_ovr"].get(pos, 0) + 2:
        return 0.0
    if window == "cap_strapped" and hit > LEAGUE_MINIMUM_AAV_M + 0.2:
        return 0.0

    need = float(ctx["need_score"].get(pos, 0))
    score = 0.08 + need * 0.45 + (ovr / 99.0) * 0.22
    if ovr >= ctx["best_ovr"].get(pos, 0) + 1:
        score += 0.12
    if pos == "G" and ctx["counts"].get("G", 0) <= 1:
        score += 0.25

    if window == "contender":
        if need >= 0.35 and ovr >= 78 and bad < 0.35:
            score += 0.18
        elif bad >= 0.35:
            score -= 0.35
    elif window == "rebuilder":
        if bad >= 0.25 and cap >= hit + 2.0:
            score += 0.20
        elif bad < 0.2 and ovr >= 80:
            score -= 0.15
    else:
        if need >= 0.40 and bad < 0.30:
            score += 0.10
        elif bad >= 0.40:
            score -= 0.20

    if bad >= 0.35 and window != "rebuilder":
        score -= 0.25
    return max(0.0, min(1.35, round(score, 4)))


def find_cap_casualty_trade_partners(
    league: Any,
    seller: Any,
    candidate: Dict[str, Any],
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
    user_team_id: str = "",
) -> List[Dict[str, Any]]:
    seller_tid = _team_id(seller)
    scored: List[Dict[str, Any]] = []
    for team in _get(league, "teams", None) or []:
        tid = _team_id(team)
        if tid == seller_tid:
            continue
        if user_team_id and tid == str(user_team_id):
            continue
        fit = score_cap_casualty_trade_partner(
            team, candidate, league, sim, season_year=season_year,
        )
        if fit >= 0.42:
            scored.append({
                "team_id": tid,
                "partner_score": fit,
                "window": evaluate_team_position_needs(team, league, sim, season_year=season_year).get("window"),
                "cap_space_m": evaluate_team_position_needs(team, league, sim, season_year=season_year).get("cap_space_m"),
            })
    scored.sort(key=lambda r: -float(r.get("partner_score", 0)))
    return scored[:6]


def _select_team_trade_pick(
    team: Any,
    league: Any,
    *,
    min_round: int = 3,
    max_round: int = 7,
    prefer_latest_year: bool = True,
    exclude_ids: Optional[set] = None,
) -> Optional[Dict[str, Any]]:
    from services.franchise_paths import ensure_simengine_path

    ensure_simengine_path()
    from app.sim_engine.trades.trade_pick_registry import ensure_draft_pick_registry, get_team_owned_picks

    ensure_draft_pick_registry(league)
    picks = get_team_owned_picks(league, _team_id(team))
    # Only the next three drafts are tradeable (trade_rules blocks the rest), so the
    # cap-dump sweetener used to pick an untradeable 2030 pick and the deal failed.
    try:
        from app.sim_engine.trades.trade_pick_registry import upcoming_draft_year  # noqa: WPS433

        season = int(getattr(league, "season_year", None) or getattr(league, "current_season", None) or 0)
        first_year = upcoming_draft_year(season) if season else None
    except Exception:
        first_year = None
    eligible = [
        p for p in picks
        if min_round <= int(p.get("round", 0) or 0) <= max_round and not p.get("resolved")
        and str(p.get("pick_id") or "") not in (exclude_ids or ())
        and (first_year is None or first_year <= int(p.get("year", 0) or 0) <= first_year + 2)
    ]
    if not eligible:
        return None
    # The round asked for comes first (min_round is the price), then the latest year.
    # Sorting worst-round-first made every cap-dump sweetener a 7th whatever round
    # the dump was priced at, and every "buyer pays a 2nd" a 6th.
    eligible.sort(
        key=lambda r: (
            int(r.get("round", 0)),
            -int(r.get("year", 0)) if prefer_latest_year else int(r.get("year", 0)),
        )
    )
    return dict(eligible[0])


def build_cap_casualty_trade_package(
    seller: Any,
    buyer: Any,
    candidate: Dict[str, Any],
    league: Any,
    sim: Any = None,
    *,
    season_year: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    player = candidate.get("player_ref")
    if player is None:
        raise ValueError("Cap casualty candidate missing player_ref")
    pid = str(candidate.get("player_id") or _player_id(player))
    seller_tid = _team_id(seller)
    buyer_tid = _team_id(buyer)
    bad = float(candidate.get("bad_score", 0) or compute_bad_contract_score(player, seller))
    ovr = float(candidate.get("overall", 0) or _player_ovr(player))
    hit = float(candidate.get("cap_hit_m", 0) or player_cap_hit_millions(player))
    fair = float(candidate.get("fair_aav_m", 0) or compute_fair_aav(player, seller, league))
    buyer_window = evaluate_team_position_needs(
        buyer, league, sim, season_year=season_year,
    ).get("window")

    assets: Dict[str, List[Dict[str, Any]]] = {
        buyer_tid: [{"type": "player", "id": pid, "team": seller_tid}],
        seller_tid: [],
    }

    overpaid = bad >= 0.30 or hit > fair * 1.15
    useful = ovr >= 80 and bad < 0.25
    # Mild AAV overpays on still-useful NHL players are "buyer pays" deals, not
    # sweetened dumps. Only treat as overpaid dump when the contract is actually bad.
    if useful and bad < 0.25:
        overpaid = bad >= 0.30

    if overpaid:
        rnd = 3 if bad >= 0.45 else 4 if bad >= 0.35 else 5
        if buyer_window == "rebuilder":
            rnd = min(rnd, 3)
        pick = _select_team_trade_pick(seller, league, min_round=rnd, max_round=7)
        if pick:
            assets[buyer_tid].append({
                "type": "pick",
                "id": pick["pick_id"],
                "team": seller_tid,
                "year": pick.get("year"),
                "round": pick.get("round"),
            })
    elif useful:
        rnd = 2 if ovr >= 84 else 3 if ovr >= 81 else 4
        pick = _select_team_trade_pick(buyer, league, min_round=rnd, max_round=6)
        if pick:
            assets[seller_tid].append({
                "type": "pick",
                "id": pick["pick_id"],
                "team": buyer_tid,
                "year": pick.get("year"),
                "round": pick.get("round"),
            })

    return assets


def _fair_dump_price(seller: Any, buyer: Any, league: Any, ctx: Dict[str, Any], assets_by_team: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Picks attached to a salary dump can't be worth far more than the headache they remove.

    The price used to come from the contract alone, so clubs sent a 1st to lose an $4.5M
    depth defenceman, or a 1st along with an 82 other clubs would have paid for.
    """
    from app.sim_engine.trades.trade_asset import find_player_in_organization
    from app.sim_engine.trades.trade_value import evaluate_pick_asset_value, evaluate_player_asset_value

    out = {str(k): [dict(a) for a in (v or [])] for k, v in dict(assets_by_team or {}).items()}
    sid, bid = _team_id(seller), _team_id(buyer)
    sent = out.get(bid) or []
    if out.get(sid) or not any(str(a.get("type") or "") == "pick" for a in sent):
        return out
    value = 0.0
    for a in sent:
        if str(a.get("type") or "") == "player":
            p = find_player_in_organization(seller, str(a.get("id") or ""))[0]
            if p is not None:
                value += float(evaluate_player_asset_value(p, seller, buyer, league, context=ctx).get("total") or 0.0)
    budget = 20.0 if value >= 0.0 else 20.0 - 1.25 * value
    registry = getattr(league, "draft_pick_registry", None) or {}

    def _worth(pick_id: str) -> float:
        row = registry.get(pick_id)
        if not isinstance(row, dict):
            return 0.0
        return float(evaluate_pick_asset_value(row, seller, buyer, league, context=ctx).get("total") or 0.0)

    kept: List[Dict[str, Any]] = [a for a in sent if str(a.get("type") or "") != "pick"]
    used: set = set()
    for a in [x for x in sent if str(x.get("type") or "") == "pick"]:
        rnd = int(a.get("round") or (registry.get(str(a.get("id"))) or {}).get("round") or 7)
        pick: Optional[Dict[str, Any]] = {"pick_id": a.get("id"), "year": a.get("year"), "round": rnd}
        while pick is not None:
            pid = str(pick.get("pick_id") or "")
            cost = _worth(pid)
            if pid not in used and cost <= budget:
                kept.append({**a, "id": pid, "year": pick.get("year"), "round": pick.get("round")})
                used.add(pid)
                budget -= cost
                break
            rnd += 1
            pick = _select_team_trade_pick(seller, league, min_round=rnd, max_round=rnd) if rnd <= 7 else None
    out[bid] = kept
    return out


def _fair_dump_return(seller: Any, buyer: Any, league: Any, ctx: Dict[str, Any], assets_by_team: Any, share: float) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """A good player is never given away: the buyer sends one or two picks worth ``share`` of him, and no sweetener goes along.

    None when he is not worth asking for (a real salary dump), something already comes back, or the buyer has nothing that fits."""
    from app.sim_engine.trades.trade_asset import find_player_in_organization
    from app.sim_engine.trades.trade_value import evaluate_pick_asset_value, evaluate_player_asset_value

    sid, bid = _team_id(seller), _team_id(buyer)
    given = dict(assets_by_team or {})
    sent = [dict(a) for a in given.get(bid) or [] if str(a.get("type") or "") == "player"]
    if given.get(sid) or not sent:
        return None
    value = 0.0
    for a in sent:
        p = find_player_in_organization(seller, str(a.get("id") or ""))[0]
        if p is not None:
            value += float(evaluate_player_asset_value(p, seller, buyer, league, context=ctx).get("total") or 0.0)
    if value < 30.0:
        return None
    ask, registry = value * share, getattr(league, "draft_pick_registry", None) or {}
    rows = []
    for rnd in range(1, 6):
        pick = _select_team_trade_pick(buyer, league, min_round=rnd, max_round=rnd)
        row = registry.get(str((pick or {}).get("pick_id") or ""))
        if isinstance(row, dict):
            worth = float(evaluate_pick_asset_value(row, buyer, seller, league, context=ctx).get("total") or 0.0)
            if 0.0 < worth <= ask * 1.1:
                rows.append((worth, pick))
    if not rows:
        return None
    rows.sort(key=lambda r: -r[0])
    take = [rows[0]]
    if rows[0][0] < ask * 0.7:
        take += next(([r] for r in rows[1:] if r[0] <= ask * 1.1 - rows[0][0]), [])
    return {**given, bid: sent, sid: [{"type": "pick", "id": str(k["pick_id"]), "year": k.get("year"), "round": k.get("round"), "team": bid} for _w, k in take]}


def _pays_to_lose_a_useful_player(
    evaluation: Any, seller: Any, buyer: Any, league: Any, ctx: Dict[str, Any], assets_by_team: Any, seller_before: Dict[str, Any],
) -> bool:
    """A club that is legal against the cap doesn't pay someone to take a player other clubs would trade for."""
    if float(seller_before.get("usable_cap_space_m") or 0.0) < 0.0:
        return False  # over the cap: it has to move money now
    from app.sim_engine.trades.trade_asset import find_player_in_organization
    from app.sim_engine.trades.trade_value import evaluate_player_asset_value

    if (assets_by_team or {}).get(_team_id(seller)):
        return False  # something real comes back
    for a in (assets_by_team or {}).get(_team_id(buyer)) or []:
        if str(a.get("type") or "") != "player":
            continue
        p = find_player_in_organization(seller, str(a.get("id") or ""))[0]
        if p is None:
            continue
        if float(evaluate_player_asset_value(p, seller, buyer, league, context=ctx).get("total") or 0.0) >= 8.0:
            return True
    return False


def execute_cap_casualty_trade(
    league: Any,
    seller: Any,
    buyer: Any,
    assets_by_team: Dict[str, List[Dict[str, Any]]],
    reason: str,
    *,
    sim: Any = None,
    season_year: Optional[int] = None,
    team_by_id: Optional[Dict[str, Any]] = None,
    user_team_id: str = "",
    session: Any = None,
) -> Dict[str, Any]:
    from services.franchise_paths import ensure_simengine_path

    ensure_simengine_path()
    from app.sim_engine.trades.trade_evaluator import evaluate_trade_package
    from app.sim_engine.trades.trade_executor import execute_validated_trade
    from app.sim_engine.trades.trade_pick_registry import (
        audit_pick_registry_integrity,
        ensure_draft_pick_registry,
        reconcile_pick_registry_consistency,
    )

    seller_tid = _team_id(seller)
    buyer_tid = _team_id(buyer)
    team_by_id = dict(team_by_id or _team_by_id_from_league(league))
    season_year = int(season_year or getattr(league, "current_season", 0) or 2025)
    from app.sim_engine.trades.trade_pick_registry import upcoming_draft_year

    draft_year = upcoming_draft_year(season_year)
    ensure_draft_pick_registry(league, start_year=draft_year, years_ahead=4)

    seller_before = get_team_cap_snapshot_full(seller, league, sim, season_year=season_year)
    buyer_before = get_team_cap_snapshot_full(buyer, league, sim, season_year=season_year)

    clause_window_key = None
    waivers: Dict[str, Any] = {}
    try:
        from app.sim_engine.trades.clause_consent import waiver_window

        host = session if session is not None else getattr(sim, "franchise_session", None)
        if host is not None:
            clause_window_key = (waiver_window(host) or {}).get("key")
            waivers = dict(getattr(host, "ntc_waivers", None) or {})
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    ctx = {
        "sim": sim,
        "league": league,
        "team_by_id": team_by_id,
        "season_year": season_year,
        "draft_year": draft_year,
        "season_is_calendar": True,
        "use_upcoming_draft_year": True,
        "cap_casualty_trade": True,
        "offseason_trade": True,
        "ntc_waivers": waivers,
        "clause_consent_authoritative": True,
        "clause_window_key": clause_window_key,
    }

    assets_by_team = _fair_dump_price(seller, buyer, league, ctx, assets_by_team)
    evaluation: Dict[str, Any] = {}
    for share in (0.6, 0.35, None):                       # what the buyer gives for him; nothing only when nobody can pay
        offer = assets_by_team if share is None else _fair_dump_return(seller, buyer, league, ctx, assets_by_team, share)
        if offer is None:
            continue
        evaluation = evaluate_trade_package(
            dict(offer or {}),
            league=league,
            team_by_id=team_by_id,
            context=ctx,
            user_team_id=user_team_id or None,
        )
        if evaluation.get("can_execute"):
            assets_by_team = offer
            break
    if not evaluation.get("can_execute"):
        return {
            "ok": False,
            "reason": "; ".join(str(r) for r in (evaluation.get("rejection_reasons") or ["validation_failed"])),
        }
    if _pays_to_lose_a_useful_player(evaluation, seller, buyer, league, ctx, assets_by_team, seller_before):
        return {"ok": False, "reason": "useful_player_not_a_dump"}

    try:
        exec_result = execute_validated_trade(
            evaluation,
            league=league,
            team_by_id=team_by_id,
            context=ctx,
            user_team_id=user_team_id or None,
        )
    except ValueError as exc:
        return {"ok": False, "reason": str(exc)}

    reconcile_pick_registry_consistency(league)
    audit = audit_pick_registry_integrity(league, start_year=draft_year, years_ahead=4)
    critical = [
        e for e in (audit.get("errors") or [])
        if any(
            token in str(e)
            for token in (
                "owned_pick_ids mismatch",
                "Duplicate pick IDs",
                "Missing current_owner_team_id",
                "Registry/list desync",
            )
        )
    ]
    if critical:
        return {"ok": False, "reason": f"pick_registry_mismatch: {critical[0]}"}

    sync_team_cap_fields(seller, league, sim, season_year=season_year)
    sync_team_cap_fields(buyer, league, sim, season_year=season_year)
    seller_after = get_team_cap_snapshot_full(seller, league, sim, season_year=season_year)
    buyer_after = get_team_cap_snapshot_full(buyer, league, sim, season_year=season_year)

    moved_players = list((exec_result.get("history_record") or {}).get("moved_players") or [])
    moved_picks = list((exec_result.get("history_record") or {}).get("moved_picks") or [])
    cap_cleared = round(
        max(0.0, float(seller_after["usable_cap_space_m"]) - float(seller_before["usable_cap_space_m"])),
        3,
    )

    record = {
        "trade_type": "cap_casualty",
        "trade_id": exec_result.get("trade_id"),
        "seller_team_id": seller_tid,
        "buyer_team_id": buyer_tid,
        "players_moved": moved_players,
        "picks_moved": moved_picks,
        "assets_by_team": assets_by_team,
        "cap_cleared_m": cap_cleared,
        "seller_cap_before_m": round(float(seller_before["usable_cap_space_m"]), 3),
        "seller_cap_after_m": round(float(seller_after["usable_cap_space_m"]), 3),
        "buyer_cap_before_m": round(float(buyer_before["usable_cap_space_m"]), 3),
        "buyer_cap_after_m": round(float(buyer_after["usable_cap_space_m"]), 3),
        "reason": reason,
        "season_year": season_year,
        "solved_cap": seller_after["usable_cap_space_m"] >= -0.01,
    }
    _append_cap_casualty_log(league, record)
    return {"ok": True, "record": record, "execution": exec_result}


def _weighted_order(items: List[Any], rng: Any, *, decay: float = 0.55, head: int = 5) -> List[Any]:
    """Re-order a best-first list so the best option is still most likely first, but the
    next few get real chances. The top ``head`` are shuffled by weight; the rest keep order."""
    top = list(items[:head])
    rest = list(items[head:])
    out: List[Any] = []
    weights = [decay ** i for i in range(len(top))]
    while top:
        idx = rng.choices(range(len(top)), weights=weights, k=1)[0]
        out.append(top.pop(idx))
        weights.pop(idx)
    return out + rest


def _floor_club_buys(seller: Any, buyer: Any, cand: Dict[str, Any], league: Any, season_year: int) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """A useful player isn't dumped on a club under the floor: that club pays a fair pick for him."""
    from app.sim_engine.trades.trade_value import evaluate_pick_asset_value, evaluate_player_asset_value

    player = cand.get("player_ref")
    ctx = {"season_year": season_year, "league": league, "season_is_calendar": True}
    worth = float(evaluate_player_asset_value(player, seller, buyer, league, context=ctx).get("total") or 0.0)
    if worth < 8.0:
        return None
    registry = getattr(league, "draft_pick_registry", None) or {}
    for rnd in range(2, 8):
        pick = _select_team_trade_pick(buyer, league, min_round=rnd, max_round=rnd)
        row = registry.get(str((pick or {}).get("pick_id") or ""))
        if not isinstance(row, dict):
            continue
        price = float(evaluate_pick_asset_value(row, buyer, seller, league, context=ctx).get("total") or 0.0)
        if price <= worth * 1.15:
            paid = [pick]
            if price < worth * 0.72:
                # One pick is light: a second, later one makes up the difference.
                for extra_rnd in range(rnd, 8):
                    extra = _select_team_trade_pick(buyer, league, min_round=extra_rnd, max_round=extra_rnd, exclude_ids={str(pick["pick_id"])})
                    extra_row = registry.get(str((extra or {}).get("pick_id") or ""))
                    if not isinstance(extra_row, dict):
                        continue
                    both = price + float(evaluate_pick_asset_value(extra_row, buyer, seller, league, context=ctx).get("total") or 0.0)
                    if both <= worth * 1.15:
                        if both >= worth * 0.72:
                            paid.append(extra)
                        break
                if len(paid) < 2:
                    raise ValueError("no pick close to what he is worth")
            return {
                _team_id(buyer): [{"type": "player", "id": _player_id(player), "team": _team_id(seller)}],
                _team_id(seller): [
                    {"type": "pick", "id": pk["pick_id"], "team": _team_id(buyer), "year": pk.get("year"), "round": pk.get("round")} for pk in paid
                ],
            }
    return None


def _player_potential99(player: Any) -> float:
    val = float(_player_potential(player) or 0.0)
    return val * 99.0 if val <= 1.5 else val


def _clause_blocks(player: Any, dest_tid: str) -> bool:
    """True when the player's no-trade list plainly rules this club out."""
    from app.sim_engine.trades.trade_rules import _approved_trade_destinations, _clause_summary, _dest_on_list

    clause = _clause_summary(player)
    if not (clause.get("nmc") or clause.get("ntc") or int(clause.get("mntc") or 0) > 0):
        return False
    listed = clause.get("approved_destinations") or _approved_trade_destinations(player)
    return bool(listed) and not _dest_on_list(str(dest_tid), listed)


def _fair_priced_veterans(seller: Any, league: Any, season_year: int) -> List[Dict[str, Any]]:
    """Useful veterans a club well short of the floor can buy at a fair price.

    Overpaid players dry up after a season or two and most of them can say no. Only spare
    bodies: the seller keeps 12 forwards, 6 defencemen and both goalies.
    """
    roster = [p for p in list(_get(seller, "roster", None) or []) if not _get(p, "retired", False)]

    def _group(p: Any) -> str:
        b = _position_bucket(p)
        return "D" if b in ("D", "LD", "RD") else ("G" if b == "G" else "F")

    defence = sum(1 for p in roster if _group(p) == "D")
    goalies = sum(1 for p in roster if _group(p) == "G")
    spare = {"D": defence > 6, "G": False, "F": len(roster) - defence - goalies > 12}
    out: List[Dict[str, Any]] = []
    for p in roster:
        hit = float(player_cap_hit_millions(p) or 0.0)
        if not spare[_group(p)] or _player_age(p) < 28 or _player_ovr(p) >= 84 or hit < 1.5:
            continue
        if has_nmc(p) or has_ntc(p) or not can_trade_player(p)[0]:
            continue
        if is_cap_casualty_trade_protected(p, seller, league, season_year=season_year):
            continue
        out.append({"player_id": _player_id(p), "name": _player_name(p), "cap_hit_m": round(hit, 3), "player_ref": p, "fair": True})
    return out


def run_cpu_cap_floor_pass(session: Any, *, max_trades: int = 3) -> Dict[str, Any]:
    """CPU clubs below the salary floor sell their cap space: they absorb a contract a
    capped-out CPU club wants gone and get paid a pick for it (it used to leave a third
    of the league $10–20M under the floor all season with nothing done about it)."""
    league = getattr(session.sim, "league", None)
    if league is None:
        return {"cap_floor_trades": [], "count": 0}
    if str(getattr(session, "phase", "") or "") in ("regular", "playoffs") and not _trades_open(session):
        return {"cap_floor_trades": [], "count": 0}  # the deadline has passed for everyone
    sim = session.sim
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    team_by_id = dict(getattr(session, "team_by_id", None) or _team_by_id_from_league(league))
    snaps = {}
    for t in _get(league, "teams", None) or []:
        tid = _team_id(t)
        if tid == user_tid:
            continue
        try:
            snaps[tid] = get_team_cap_snapshot_full(t, league, sim, season_year=season_year)
        except Exception:
            continue
    under = []
    for tid, sn in snaps.items():
        gap = float(sn.get("lower_limit_m") or 0.0) - float(sn.get("floor_payroll_m") or sn.get("total_cap_hit_m") or 0.0)
        if gap > 0.5:
            under.append((gap, tid))
    under.sort(reverse=True)
    tight = sorted((float(sn.get("usable_cap_space_m") or 0.0), tid) for tid, sn in snaps.items() if float(sn.get("usable_cap_space_m") or 0.0) < 9.0)
    # A club well short asks everyone, not only clubs in cap trouble: one sat $10M under all season.
    anyone = sorted(
        (float(sn.get("usable_cap_space_m") or 0.0), tid) for tid, sn in snaps.items()
        if float(sn.get("floor_payroll_m") or sn.get("total_cap_hit_m") or 0.0) - float(sn.get("lower_limit_m") or 0.0) > 6.0
    )
    executed: List[Dict[str, Any]] = []
    used_sellers: set = set()
    cand_cache: Dict[str, List[Dict[str, Any]]] = {}
    fair_cache: Dict[str, List[Dict[str, Any]]] = {}
    for gap, btid in under:
        if len(executed) >= max_trades:
            break
        buyer = team_by_id.get(btid)
        if buyer is None:
            continue
        buyer_space = float(snaps[btid].get("usable_cap_space_m") or 0.0)
        options: List[Tuple[float, Any, Dict[str, Any]]] = []
        for _space, stid in (anyone if gap > 3.0 else tight):
            if stid == btid or stid in used_sellers:
                continue
            seller = team_by_id.get(stid)
            if seller is None:
                continue
            if stid not in cand_cache:
                cand_cache[stid] = identify_cap_casualty_candidates(seller, league, sim, season_year=season_year, include_protected=False)
            goalies = sum(1 for p in list(_get(seller, "roster", None) or []) if _position_bucket(p) == "G")
            for cand in cand_cache[stid]:
                if not cand.get("tradeable") or cand.get("has_nmc"):
                    continue
                if goalies <= 2 and _position_bucket(cand.get("player_ref")) == "G":
                    continue  # nobody sells his backup to help another club's books
                # Only genuinely overpaid deals: the seller isn't over the cap, so it
                # shouldn't hand a useful player away for a late pick.
                if float(cand.get("bad_score") or 0.0) < 0.30 or float(cand.get("overall") or 0.0) >= 82:
                    continue
                hit = float(cand.get("cap_hit_m") or 0.0)
                if hit < 1.0 or hit > buyer_space - 0.25:
                    continue
                if _clause_blocks(cand.get("player_ref"), btid):
                    continue  # the same few men with no-trade lists used up every try
                fit = min(hit, gap) - max(0.0, hit - gap - 6.0)  # fill the hole without bloating
                options.append((fit, seller, cand))
        # The best fit can fall through (no pick close enough, a clause): ask about the next ones.
        options.sort(key=lambda o: -o[0])
        fair_deals: List[Tuple[float, Any, Dict[str, Any]]] = []
        if gap > 1.0:
            for _space, stid in anyone:
                if stid == btid or stid in used_sellers or team_by_id.get(stid) is None:
                    continue
                if stid not in fair_cache:
                    fair_cache[stid] = _fair_priced_veterans(team_by_id[stid], league, season_year)
                for cand in fair_cache[stid]:
                    hit = float(cand["cap_hit_m"])
                    if hit <= buyer_space - 0.25:
                        fair_deals.append((min(hit, gap) - max(0.0, hit - gap - 6.0), team_by_id[stid], cand))
            fair_deals.sort(key=lambda o: -o[0])
        _slots = int(snaps[btid].get("contract_slots_limit") or CONTRACT_SLOTS_LIMIT) - int(snaps[btid].get("contract_slots_used") or 0)
        back = None
        if (options or fair_deals) and _slots <= 0 and not _cpu_free_contract_slot(buyer, 78.0):
            # 50 of 50 contracts and every deal bounced: his weakest farmhand goes the other way.
            farm = [p for p in list(_get(buyer, "ahl_roster", None) or []) if uses_nhl_contract_slot(p) and _player_age(p) >= 22
                    and player_cap_hit_millions(p) <= 1.25 and _contract_years_remaining(p) <= 2]  # never his own bad deal
            back = min(farm, key=lambda p: max(_player_ovr(p), _player_potential99(p) - 6.0), default=None)
        for _fit, seller, cand in options[:25] + fair_deals[:15]:
            try:
                package = _floor_club_buys(seller, buyer, cand, league, season_year)
                if package is None and cand.get("fair"):
                    continue  # nobody gives a fairly paid player away
                package = package or build_cap_casualty_trade_package(
                    seller, buyer, cand, league, sim, season_year=season_year,
                )
            except ValueError:
                continue
            if float(snaps[_team_id(seller)].get("usable_cap_space_m") or 0.0) > 4.0 and not package.get(_team_id(seller)):
                # The seller has cap room and the other club needs the payroll: no pick to sweeten it.
                package[btid] = [a for a in package.get(btid) or [] if str(a.get("type") or "") != "pick"]
            if back is not None:
                package.setdefault(_team_id(seller), []).append({"type": "player", "id": _player_id(back), "team": btid})
            try:
                res = execute_cap_casualty_trade(
                    league, seller, buyer, package, reason="cap_floor_absorb", sim=sim, season_year=season_year,
                    team_by_id=team_by_id, user_team_id=user_tid, session=session,
                )
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
                continue
            if res.get("ok"):
                executed.append(res.get("record") or {})
                used_sellers.add(_team_id(seller))
                break
    return {"cap_floor_trades": executed, "count": len(executed)}


def cap_relief_price(candidate: Dict[str, Any]) -> List[int]:
    """Pick rounds a club pays to have this contract taken off its hands.

    Priced on the dead money (cap hit over fair value, times years left), like the
    NHL: a buried multi-year overpay costs a 1st; a one-year mistake a mid-rounder.
    """
    hit = float(candidate.get("cap_hit_m") or 0.0)
    fair = float(candidate.get("fair_aav_m") or 0.0)
    years = max(1, int(candidate.get("years_remaining") or 1))
    overpay = max(0.0, hit - fair) * years
    if overpay >= 25.0:
        return [1, 3]
    if overpay >= 14.0:
        return [1]
    if overpay >= 7.0:
        return [2]
    if overpay >= 3.5:
        return [3]
    if overpay >= 1.5:
        return [4]
    return [5]


def run_cpu_cap_space_broker_pass(session: Any, *, max_trades: int = 2) -> Dict[str, Any]:
    """CPU clubs with real cap room sell it: they take a contender's bad contract
    and get paid in picks, priced on the dead money (cap_relief_price).

    Before this, only clubs under the floor or over the cap ever moved a bad deal,
    so a rebuilder with $15M of room never used it and contenders were stuck.
    """
    league = getattr(session.sim, "league", None)
    if league is None:
        return {"broker_trades": [], "count": 0}
    sim = session.sim
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    phase = str(getattr(session, "phase", "") or "").lower()
    offseason = phase in ("offseason", "post_cup")
    team_by_id = dict(getattr(session, "team_by_id", None) or _team_by_id_from_league(league))
    teams = [t for t in (_get(league, "teams", None) or []) if _team_id(t) != user_tid]
    ctx: Dict[str, Dict[str, Any]] = {}
    for t in teams:
        try:
            snap = get_team_cap_snapshot_full(t, league, sim, season_year=season_year)
            window = evaluate_team_position_needs(t, league, sim, season_year=season_year).get("window")
        except Exception:
            continue
        ctx[_team_id(t)] = {"snap": snap, "window": str(window or "")}

    def _next_space(snap: Dict[str, Any]) -> float:
        upper = float(snap.get("projected_next_year_upper_limit_m") or snap.get("upper_limit_m") or 0.0)
        return upper - float(snap.get("following_season_active_cap_hit_m") or 0.0)

    buyers = sorted(
        (
            (float(c["snap"].get("usable_cap_space_m") or 0.0), tid)
            for tid, c in ctx.items()
            if c["window"] in ("rebuilder", "bubble")
            and float(c["snap"].get("usable_cap_space_m") or 0.0) >= 8.0
            and _next_space(c["snap"]) >= 6.0
        ),
        reverse=True,
    )
    # "cap_strapped" is what get_team_competitive_window calls any club under $1M
    # of room, so those are sellers whatever their real window is.
    sellers = sorted(
        (
            (float(c["snap"].get("usable_cap_space_m") or 0.0), tid)
            for tid, c in ctx.items()
            if c["window"] == "cap_strapped"
            or (c["window"] == "contender" and float(c["snap"].get("usable_cap_space_m") or 0.0) < 3.0)
            or (offseason and float(c["snap"].get("usable_cap_space_m") or 0.0) < 5.0)
        )
    )

    def _dump_candidates(team: Any) -> List[Dict[str, Any]]:
        """Overpaid deals on the NHL and AHL lists, judged by dead money (cap hit over
        fair value x years). The casualty scanner only saw the active roster and its
        'bad score' flagged cheap depth players, so real overpays never qualified."""
        rows: List[Dict[str, Any]] = []
        seen: set = set()
        for attr in ("roster", "ahl_roster"):
            for pl in list(_get(team, attr, None) or []):
                pid = _player_id(pl)
                if not pid or pid in seen or _get(pl, "retired", False):
                    continue
                seen.add(pid)
                # Cheap money checks first; the protection check is the slow one.
                hit = float(player_cap_hit_millions(pl) or 0.0)
                if hit < 1.5:
                    continue
                fair = float(compute_fair_aav(pl, team, league) or 0.0)
                yrs = max(1, int(_contract_years_remaining(pl) or 1))
                # A bad contract, not a good player who is paid a little too much: those are worth keeping.
                if (hit - fair) * yrs < 2.0 or hit - fair < 0.2 * hit:
                    continue
                if _player_age(pl) <= 25 and _player_ovr(pl) >= 80 and hit - fair < 0.4 * hit:
                    continue
                if has_nmc(pl):
                    continue
                ok, _why = can_trade_player(pl)
                if not ok:
                    continue
                try:
                    if is_cap_casualty_trade_protected(pl, team, league, season_year=season_year):
                        continue
                except Exception:
                    continue
                rows.append({
                    "player_id": pid, "name": _player_name(pl), "cap_hit_m": round(hit, 3),
                    "fair_aav_m": round(fair, 3), "years_remaining": yrs, "player_ref": pl,
                })
        return rows
    executed: List[Dict[str, Any]] = []
    used: set = set()
    for _space, stid in sellers:
        if len(executed) >= max_trades:
            break
        seller = team_by_id.get(stid)
        if seller is None or stid in used:
            continue
        cands = _dump_candidates(seller)
        cands.sort(key=lambda c: -(max(0.0, float(c.get("cap_hit_m") or 0) - float(c.get("fair_aav_m") or 0)) * max(1, int(c.get("years_remaining") or 1))))
        done = False
        for cand in cands[:3]:
            hit = float(cand.get("cap_hit_m") or 0.0)
            rounds = cap_relief_price(cand)
            for _bspace, btid in buyers:
                if btid in used or btid == stid:
                    continue
                buyer = team_by_id.get(btid)
                if buyer is None or hit > _bspace - 2.0:
                    continue
                assets: Dict[str, List[Dict[str, Any]]] = {
                    btid: [{"type": "player", "id": str(cand.get("player_id")), "team": stid}],
                    stid: [],
                }
                paid: List[int] = []
                for rnd in rounds:
                    pick = _select_team_trade_pick(seller, league, min_round=rnd, max_round=min(7, rnd + 1))
                    if pick and all(a.get("id") != pick["pick_id"] for a in assets[btid]):
                        assets[btid].append({
                            "type": "pick", "id": pick["pick_id"], "team": stid,
                            "year": pick.get("year"), "round": pick.get("round"),
                        })
                        paid.append(int(pick.get("round") or rnd))
                if not paid:
                    continue  # nothing to pay with; a free dump is not a deal
                try:
                    res = execute_cap_casualty_trade(
                        league, seller, buyer, assets, reason="cap_space_for_assets", sim=sim,
                        season_year=season_year, team_by_id=team_by_id, user_team_id=user_tid, session=session,
                    )
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
                    continue
                if res.get("ok"):
                    rec = dict(res.get("record") or {})
                    rec["price_rounds"] = paid
                    rec["player_name"] = cand.get("name")
                    rec["dead_money_m"] = round(
                        max(0.0, hit - float(cand.get("fair_aav_m") or 0)) * max(1, int(cand.get("years_remaining") or 1)), 2
                    )
                    executed.append(rec)
                    used.update({stid, btid})
                    done = True
                    break
            if done:
                break
    return {"broker_trades": executed, "count": len(executed)}


def run_cpu_cap_casualty_trade_pass(session: Any, *, max_trades: int = 12) -> Dict[str, Any]:
    league = getattr(session.sim, "league", None)
    if league is None:
        return {"cap_casualty_trades": [], "count": 0}
    sim = session.sim
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    team_by_id = dict(getattr(session, "team_by_id", None) or _team_by_id_from_league(league))
    executed: List[Dict[str, Any]] = []

    # Real NHL saves start from identical rosters and contracts, so a best-first pick of
    # "which player to dump" and "who takes him" produced the exact same preseason trades in
    # every save. Pick among the sensible options with per-save randomness instead.
    import random as _random

    try:
        from app.sim_engine.trades.needs_matcher import save_entropy_salt

        salt = int(save_entropy_salt(league))
    except Exception:
        import secrets as _secrets

        salt = _secrets.randbelow(2_000_000_000) + 1
    rng = _random.Random(salt ^ (int(season_year) * 7919))

    pressured = identify_cap_casualty_teams(
        league, sim, season_year=season_year, user_team_id=user_tid,
    )
    for team_ctx in pressured:
        if len(executed) >= max_trades:
            break
        seller = team_by_id.get(str(team_ctx.get("team_id", "")))
        if seller is None:
            continue
        cands = [
            c for c in identify_cap_casualty_candidates(seller, league, sim, season_year=season_year)
            if c.get("tradeable")
        ]
        for cand in _weighted_order(cands, rng, decay=0.6, head=4):
            partners = _weighted_order(
                list(find_cap_casualty_trade_partners(
                    league, seller, cand, sim, season_year=season_year, user_team_id=user_tid,
                ) or []),
                rng,
                decay=0.7,
                head=6,
            )
            traded = False
            for partner in partners:
                buyer = team_by_id.get(str(partner.get("team_id", "")))
                if buyer is None:
                    continue
                try:
                    package = build_cap_casualty_trade_package(
                        seller, buyer, cand, league, sim, season_year=season_year,
                    )
                except ValueError:
                    continue
                res = execute_cap_casualty_trade(
                    league,
                    seller,
                    buyer,
                    package,
                    reason="cap_compliance_last_resort",
                    sim=sim,
                    season_year=season_year,
                    team_by_id=team_by_id,
                    user_team_id=user_tid,
                    session=session,
                )
                if res.get("ok"):
                    executed.append(res.get("record") or {})
                    traded = True
                    break
            if traded:
                snap = get_team_cap_snapshot_full(seller, league, sim, season_year=season_year)
                if snap["usable_cap_space_m"] >= -0.01:
                    break

    return {"cap_casualty_trades": executed, "count": len(executed)}


# ---------------------------------------------------------------------------
# Contract office payload
# ---------------------------------------------------------------------------

def build_own_ufa_resign_row(player: Any, team: Any, season_year: int, league: Any = None) -> Dict[str, Any]:
    """Serialize a just-expired UFA for the re-sign desk (off-roster, exclusive to former club)."""
    c_pre = normalize_contract_dict(_get(player, "contract", None) or {})
    if isinstance(c_pre, dict):
        _repair_pending_extension_fields(c_pre)
        try:
            yrs_live = int(_contract_years_remaining(player) or c_pre.get("years_remaining") or 0)
        except (TypeError, ValueError):
            yrs_live = 0
        pe = c_pre.get("pending_extension") if isinstance(c_pre.get("pending_extension"), dict) else {}
        ext_aav = float(pe.get("aav_m") or pe.get("cap_hit_m") or c_pre.get("extension_aav_m") or 0)
        ext_yrs = int(pe.get("years") or pe.get("years_remaining") or c_pre.get("extension_years_remaining") or 0)
        if (ext_aav > 0 and ext_yrs > 0) or yrs_live > 0:
            return build_contract_row(player, team, season_year, league)
    age = _player_age(player)
    ovr = round(_player_ovr(player))
    pot = max(ovr, round(_player_potential(player)))
    fair = compute_fair_aav(player, team, league)
    pid = _player_id(player)
    ask = round(max(LEAGUE_MINIMUM_AAV_M, fair * 1.04), 3)
    years = 3 if ovr >= 86 else (2 if ovr >= 78 else 1)
    if age >= 34:
        years = min(years, 2)
    try:
        # Same number the negotiation evaluator holds him to.
        _dem = compute_player_demand(player, team, league, context="re_sign")
        if float(_dem.get("want_aav_m") or 0) > 0:
            ask = round(max(LEAGUE_MINIMUM_AAV_M, float(_dem["want_aav_m"])), 3)
            years = max(1, int(_dem.get("want_years") or years))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    row = {
        "player_id": pid,
        "playerId": pid,
        "id": pid,
        "name": _player_name(player),
        "position": _player_pos(player),
        "age": age,
        "overall": ovr,
        "ovr": ovr,
        "potential": pot,
        "role": _player_pos(player),
        "aav_m": ask,
        "cap_hit_m": ask,
        "current_cap_hit": ask,
        "years_remaining": 0,
        "years": 0,
        "expiry_status": "UFA",
        "rights": "UFA",
        "rights_status": "UFA",
        "contract_status": "own_ufa",
        "own_ufa": True,
        "ufa_exclusive": True,
        "can_negotiate": True,
        "can_qualify": False,
        "can_release_rights": True,
        "can_buyout": False,
        "can_waive": False,
        "can_bury": False,
        "player_ask_aav_m": ask,
        "requested_cap_hit": ask,
        "requested_term": years,
        "fair_aav_m": round(fair, 3),
        "interest_label": "High",
        "interest_level": "High",
        "tags": ["Own UFA", "Exclusive"],
        "extension_eligible": True,
        "negotiation_state": "open",
        "previous_team_id": str(
            getattr(player, "ufa_from_team_id", None)
            or getattr(player, "previous_nhl_team_id", None)
            or _get(team, "team_id", "")
            or ""
        ),
    }
    try:
        from app.sim_engine.generation.player_headshots import merge_headshot_into_row

        row = merge_headshot_into_row(row, player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    row["available_actions"] = contract_row_available_actions(row)
    # Own UFAs negotiate a new deal (not a mid-contract extension).
    for act in row["available_actions"]:
        if act.get("id") == "negotiate_extension":
            act["id"] = "negotiate"
            act["label"] = "Negotiate Contract"
    if not any(a.get("id") == "walk_away" for a in row["available_actions"]):
        row["available_actions"].insert(
            1, {"id": "walk_away", "label": "Walk Away", "enabled": True}
        )
    return row


def _clause_label(c: Dict[str, Any]) -> str:
    if c.get("nmc"):
        return "NMC"
    if c.get("ntc"):
        return "NTC"
    return "None"


def _clear_stale_july1_flag(player: Any) -> None:
    """Drop a July-1 expiry flag when the contract still has years left."""
    live = _get(player, "contract", None)
    if isinstance(live, dict):
        live.pop("pending_july1_expiry", None)
    elif live is not None:
        try:
            setattr(live, "pending_july1_expiry", False)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        setattr(player, "pending_july1_expiry", False)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def contract_years_left(player: Any, team: Any = None, league: Any = None, *,
                        years_remaining: Optional[int] = None) -> Tuple[int, Optional[int]]:
    """Seasons left on the deal as every screen shows it, plus the matching expiry year.

    In season (and once the new league year rolls) ``years_remaining`` counts the
    season being played. In the offseason it is read against the coming season:
    deals already burned at the salary-cap stage lose nothing more, except this
    July's free agents (kept at 1 year until July 1), who have 0 left; before the
    burn every deal still counts the season that just ended. The roster board read
    the deal's full length and the Cap Ledger read ``years_remaining``, and the
    offseason showed a July-1 free agent and a player with a season left the same.
    """
    if years_remaining is None:
        yrs = _contract_years_remaining(player)
    else:
        try:
            yrs = max(0, int(years_remaining))
        except (TypeError, ValueError):
            yrs = 0
    books = _get(league, "_session_cap_books", None) if league is not None else None
    if not isinstance(books, dict):
        return yrs, None
    try:
        cover = int(books.get("season_year") or 0)
    except (TypeError, ValueError):
        cover = 0
    left = yrs
    if not books.get("in_season") and books.get("opening_day") and yrs > 0:
        c = _get(player, "contract", None)
        pending = bool(_get(player, "pending_july1_expiry", False)) or bool(
            isinstance(c, dict) and c.get("pending_july1_expiry")
        )
        if team is None:
            # Every club burns its year on the same tick: any club tells us which side we're on.
            team = next(iter(_get(league, "teams", None) or []), None)
        if bool(_get(team, "_contract_year_burned", False)):
            left = max(0, yrs - (1 if pending else 0))
        else:
            left = max(0, yrs - 1)
    if cover <= 0:
        return left, None
    return left, cover + left


def build_contract_row(player: Any, team: Any, season_year: int, league: Any = None) -> Dict[str, Any]:
    hydrate_player_contract(player, season_year)
    c = normalize_contract_dict(_get(player, "contract", None) or {})
    if isinstance(c, dict):
        _repair_pending_extension_fields(c)
        live_c = _get(player, "contract", None)
        if isinstance(live_c, dict):
            for key in ("pending_extension", "extension_aav_m", "extension_years_remaining"):
                if key in c:
                    live_c[key] = c[key]
    aav = c.get("aav_m") or player_cap_hit_millions(player)
    yrs = _contract_years_remaining(player)
    age = _player_age(player)
    ovr = round(_player_ovr(player))
    pot = max(ovr, round(_player_potential(player)))
    tags = compute_contract_tags(player, team)
    fair = compute_fair_aav(player, team, league)
    bad_score = compute_bad_contract_score(player, team)
    importance = compute_team_importance_score(player, team)
    gap = compute_peer_gap_score(player, team)
    buyout = estimate_buyout(player, team=team, league=league, season_year=season_year)
    waive_ok, _ = can_waive_or_bury(player)
    trade_ok, _ = can_trade_player(player)
    buyout_ok, _ = can_buyout_player(player)

    value_label = "Fair"
    if "Bargain" in tags:
        value_label = "Bargain"
    elif "Bad Deal" in tags or bad_score >= 0.35:
        value_label = "Bad"

    ext_aav = round(fair * 1.02, 3)
    ext_years = max(3, min(cba_max_term(league, own_team=True), 34 - int(age or 27)))
    # What he actually wants on an extension: the same demand the negotiation judges
    # every offer against. The room opens on this number. Opening on the fair-value
    # estimate (often $1M under) read as a lowball the moment the room loaded.
    player_ask = None
    player_ask_years = None
    player_ask_clause = None
    if yrs <= 1 and league is not None:
        try:
            _dem = compute_player_demand(player, team, league, context="re_sign")
            if float(_dem.get("want_aav_m") or 0) > 0:
                player_ask = round(max(LEAGUE_MINIMUM_AAV_M, float(_dem["want_aav_m"])), 3)
                player_ask_years = max(1, int(_dem.get("want_years") or ext_years))
                player_ask_clause = fa_preferred_clause(
                    _player_ovr(player), player_ask_years,
                    float((_dem.get("profile") or {}).get("security_pref") or 0.5),
                )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    pending_july1 = bool(
        c.get("pending_july1_expiry") or getattr(player, "pending_july1_expiry", False)
    )
    # Prefer stored expiry; fall back to season + remaining years.
    try:
        expiry_year = int(c.get("expiry_year") or 0)
    except (TypeError, ValueError):
        expiry_year = 0
    if expiry_year <= 0:
        expiry_year = int(season_year) + max(int(yrs), 0)
    # Re-sign desk is this July's free agents only. A year that covers the
    # upcoming season (expiry after this July) is a signed deal.
    fa_class_year = int(season_year) + 1
    if int(yrs) > 1 and expiry_year <= fa_class_year:
        expiry_year = int(season_year) + int(yrs)
    if pending_july1 and (int(yrs) > 1 or expiry_year > fa_class_year):
        pending_july1 = False
        _clear_stale_july1_flag(player)
        if isinstance(c, dict):
            c.pop("pending_july1_expiry", None)
    in_re_sign_class = is_current_ufa_class(
        years_remaining=int(yrs),
        expiry_year=int(expiry_year),
        season_year=int(season_year),
        pending_july1=bool(pending_july1),
        extension_signed=False,
    )
    signed_ext = c.get("pending_extension") if isinstance(c, dict) else None
    signed_ext_aav = 0.0
    signed_ext_years = 0
    if isinstance(signed_ext, dict):
        try:
            signed_ext_aav = float(signed_ext.get("cap_hit_m") or signed_ext.get("aav_m") or 0)
        except (TypeError, ValueError):
            signed_ext_aav = 0.0
        try:
            signed_ext_years = int(signed_ext.get("years") or signed_ext.get("years_remaining") or 0)
        except (TypeError, ValueError):
            signed_ext_years = 0
    extension_signed = signed_ext_aav > 0
    if not extension_signed:
        try:
            stamp_aav = float(c.get("extension_aav_m") or 0)
            stamp_yrs = int(c.get("extension_years_remaining") or c.get("extension_years") or 0)
        except (TypeError, ValueError):
            stamp_aav, stamp_yrs = 0.0, 0
        if stamp_aav > 0 and stamp_yrs > 0:
            signed_ext_aav = stamp_aav
            signed_ext_years = stamp_yrs
            extension_signed = True
            if not isinstance(c.get("pending_extension"), dict):
                c["pending_extension"] = {
                    "aav_m": round(stamp_aav, 3),
                    "cap_hit_m": round(stamp_aav, 3),
                    "years": stamp_yrs,
                    "years_remaining": stamp_yrs,
                }
    if extension_signed:
        in_re_sign_class = False
    _yl, _yl_exp = contract_years_left(player, team, league, years_remaining=yrs)
    if _yl_exp and yrs > 0:
        expiry_year = _yl_exp

    pid = _player_id(player)
    row = {
        "player_id": pid,
        "playerId": pid,
        "id": pid,
        "name": _player_name(player),
        "position": _player_pos(player),
        "age": age,
        "overall": ovr,
        "ovr": ovr,
        "potential": pot,
        "role": _player_pos(player),
        "aav_m": round(aav, 3),
        "aav": round(aav, 3),
        "cap_hit_m": round(aav, 3),
        # What he costs against this year's cap: 0 for entry-level, minimum and minor-league deals.
        "cap_charge_m": round(float(player_cap_hit_millions(player) or 0.0), 3),
        "on_ir": bool(_get(player, "on_ir", False) or _get(player, "is_ir", False)),
        "capHit": round(aav, 3),
        "cap_hit": round(aav, 3),
        "years_remaining": yrs,
        "yearsRemaining": yrs,
        # Display term, same number the roster board shows (see contract_years_left).
        "years_left": _yl,
        "expiry_year": expiry_year,
        "expiryYear": expiry_year,
        "expiry_status": resolved_rights_status(player, c),
        "expiryStatus": resolved_rights_status(player, c),
        "expiry_type": resolved_rights_status(player, c),
        "rights_status": resolved_rights_status(player, c),
        "contractType": c.get("contract_type", "STANDARD"),
        "clause_label": _clause_label(c),
        "clauseLabel": _clause_label(c),
        "ntc": c.get("ntc", False),
        "nmc": c.get("nmc", False),
        "tags": tags,
        "contract_value_score": value_label,
        "team_importance_score": importance,
        "peer_gap_score": gap,
        "bad_contract_score": bad_score,
        "trade_value_impact": round(-bad_score * 2.0, 2),
        "extension_estimate": {"likelyAav": ext_aav, "likelyTerm": ext_years, "risk": "Medium" if bad_score > 0.3 else "Low"},
        **({"player_ask_aav_m": player_ask, "requested_cap_hit": player_ask, "requested_term": player_ask_years,
            "clause_ask": player_ask_clause or "None"} if player_ask else {}),
        "buyout_estimate": {
            "totalCost": buyout["total_cost_m"],
            "years": buyout["years"],
            "annualPenalty": buyout["annual_penalty_m"],
            "capSavings": buyout["cap_savings_m"],
            "warning": buyout.get("warning", ""),
            "recapture": buyout.get("recapture_m", 0.0),
            "share": buyout.get("share"),
            "schedule": buyout.get("schedule") or [],
        },
        "waiver_eligible": waive_ok,
        "bury_savings_m": estimate_bury_savings(player) if not _get(player, "is_buried", False) else 0,
        "two_way": bool(c.get("two_way")),
        "entry_level": str(c.get("contract_type") or c.get("type") or "").upper() in ("ELC", "ENTRY_LEVEL"),
        "no_trade_clause": bool(c.get("ntc")),
        "no_move_clause": bool(c.get("nmc")),
        "extension_eligible": in_re_sign_class,
        "extension_signed": extension_signed,
        "extension_aav_m": round(signed_ext_aav, 3) if extension_signed else None,
        "extension_years": signed_ext_years if extension_signed else None,
        "ineligible_reason": (
            f"Extension signed: ${signed_ext_aav:.2f}M × {signed_ext_years}y starts next season"
            if extension_signed else ""
        ),
        "pending_july1_expiry": pending_july1,
        "contract_status": (
            "extended" if extension_signed else ("expiring" if in_re_sign_class else ("signed" if yrs > 0 else "expiring"))
        ),
        "can_negotiate": in_re_sign_class or _ahl_only_offer_open(player, c, ovr, team),
        "ahl_only_offer": _ahl_only_offer_open(player, c, ovr, team),
        "can_buyout": buyout_ok and int(buyout.get("years") or 0) > 0,
        "can_waive": waive_ok,
        "can_trade": trade_ok,
        "can_qualify": False,
        "can_release_rights": False,
        "contract": c,
    }
    try:
        from app.sim_engine.generation.player_headshots import merge_headshot_into_row

        row = merge_headshot_into_row(row, player)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    row["available_actions"] = contract_row_available_actions(row)
    return row


def contract_row_available_actions(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Explicit UI actions from backend flags — frontend must not invent eligibility."""
    actions: List[Dict[str, Any]] = []
    if row.get("can_negotiate"):
        actions.append({
            "id": "negotiate_extension",
            "label": "Offer AHL only" if row.get("ahl_only_offer") else "Negotiate Extension",
            "enabled": True,
        })
    if row.get("can_qualify"):
        actions.append({
            "id": "qualify_rfa",
            "label": "Submit Qualifying Offer",
            "enabled": True,
            "qualifying_offer_aav_m": row.get("qualifying_offer_aav_m"),
        })
    if row.get("can_release_rights"):
        actions.append({"id": "walk_away", "label": "Walk Away", "enabled": True})
    if row.get("can_buyout"):
        actions.append({"id": "buyout", "label": "Buyout", "enabled": True})
    if row.get("can_waive"):
        actions.append({"id": "waive", "label": "Waive", "enabled": True})
    if row.get("arbitration_eligible") and not row.get("arbitration_filed"):
        actions.append({"id": "arbitration_file", "label": "File Arbitration", "enabled": True})
    if row.get("arbitration_filed"):
        actions.append({"id": "arbitration_settle", "label": "See the ruling" if row.get("award_aav_m") else "Go to the hearing", "enabled": True})
    if row.get("offer_sheet_pending"):
        actions.append({"id": "match_offer_sheet", "label": "Match Offer Sheet", "enabled": True})
        actions.append({"id": "decline_offer_sheet", "label": "Decline Offer Sheet", "enabled": True})
    actions.append({"id": "view_dossier", "label": "View Player Dossier", "enabled": True})
    if not any(a["id"] in ("negotiate_extension", "qualify_rfa", "walk_away") for a in actions):
        reason = row.get("ineligible_reason") or (
            "Under contract" if int(row.get("years_remaining") or 0) > 1 else "No contract actions available"
        )
        row["ineligible_reason"] = reason
    return actions


def build_rfa_rights_row(entry: Dict[str, Any], season_year: int, league: Any = None) -> Dict[str, Any]:
    player = resolve_rfa_player(entry, league)
    prev = entry.get("previous_aav_m")
    qo = entry.get("qualifying_offer_aav_m")
    if qo is None and prev is not None:
        qo = qualifying_offer_aav(prev)
    row = {
        "player_id": entry.get("player_id"),
        "name": entry.get("name"),
        "position": entry.get("position"),
        "age": entry.get("age"),
        "overall": entry.get("overall"),
        "status": entry.get("status"),
        "contract_status": "rfa_rights",
        "rights_status": "RFA",
        "expiry_status": "RFA",
        "expiry_type": "RFA",
        "qualifying_offer_aav_m": qo,
        "previous_aav_m": prev,
        "aav_m": prev if prev is not None else qo,
        "cap_hit_m": prev if prev is not None else qo,
        "years_remaining": 0,
        "arbitration_eligible": entry.get("arbitration_eligible"),
        "offer_sheet_eligible": entry.get("offer_sheet_eligible"),
        "arbitration_filed": entry.get("arbitration_filed"),
        "player_ask_m": entry.get("player_ask_m"),
        "team_offer_m": entry.get("team_offer_m"),
        "award_aav_m": entry.get("award_aav_m"),
        "award_years": entry.get("award_years"),
        "arbitration_elected_by": entry.get("arbitration_elected_by"),
        "arbitration_term_years": entry.get("arbitration_term_years"),
        "arbitration_hearing": entry.get("arbitration_hearing"),
        "arbitration_walk_away_threshold_m": arbitration_walk_away_threshold_m(league),
        "can_qualify": not entry.get("qualified") and not entry.get("arbitration_filed"),
        "can_file_arbitration": bool(entry.get("arbitration_eligible")) and not entry.get("arbitration_filed"),
        "can_release_rights": True,
        "can_negotiate": True,
        "extension_eligible": True,
        "qualifying_offer_eligible": not entry.get("qualified"),
        "tags": ["RFA Rights"],
    }
    if player is not None:
        live = build_contract_row(player, None, season_year, league)
        # Keep identity / ratings from the live player, but do not let a cleared
        # expired contract wipe QO / rights status / action flags.
        for key in (
            "name", "position", "age", "overall", "ovr", "potential", "role",
            "morale", "playerId", "id",
        ):
            if live.get(key) is not None:
                row[key] = live[key]
        from services.trade_trees import _face

        row.update(_face(player))  # without it a real player got a drawn stranger's face
        row["can_qualify"] = not entry.get("qualified") and not entry.get("arbitration_filed")
        row["can_release_rights"] = True
        row["can_negotiate"] = True
        row["extension_eligible"] = True
        row["contract_status"] = "rfa_rights"
        row["rights_status"] = "RFA"
        row["expiry_status"] = "RFA"
        row["expiry_type"] = "RFA"
        row["qualifying_offer_eligible"] = not entry.get("qualified")
        row["qualifying_offer_aav_m"] = qo
        row["previous_aav_m"] = prev
        if prev is not None:
            row["aav_m"] = prev
            row["cap_hit_m"] = prev
            row["current_cap_hit"] = prev
        elif qo is not None:
            row["aav_m"] = qo
            row["cap_hit_m"] = qo
            row["current_cap_hit"] = qo
        row["years_remaining"] = 0
        tags = list(live.get("tags") or [])
        if "RFA Rights" not in tags:
            tags = ["RFA Rights"] + tags
        row["tags"] = tags
    if entry.get("qualified_unsigned"):
        row["qualified_unsigned"] = True
        row["tender_aav_m"] = entry.get("tender_aav_m")
        row["tags"] = ["QO tendered"] + [t for t in list(row.get("tags") or []) if t != "QO tendered"]
        row["status_note"] = "Qualified, unsigned: negotiate or he settles at his ask before the season"
    row["available_actions"] = contract_row_available_actions(row)
    return row


def _resolve_session_user_team(session: Any) -> Any:
    """Resolve the user's team from session maps with id-type / case fallbacks."""
    raw_uid = getattr(session, "user_team_id", None)
    tid = str(raw_uid or "")
    by_id = getattr(session, "team_by_id", None) or {}
    team = by_id.get(tid)
    if team is None and raw_uid is not None:
        team = by_id.get(raw_uid)
    if team is None and tid:
        tid_l = tid.lower()
        for key, tm in by_id.items():
            if str(key).lower() == tid_l:
                return tm
        league = getattr(getattr(session, "sim", None), "league", None)
        for tm in list(getattr(league, "teams", None) or []):
            cand = str(_get(tm, "team_id", None) or _get(tm, "id", "") or "")
            if cand and cand.lower() == tid_l:
                return tm
    return team


def _repair_user_stub_terms(session: Any, user_team: Any, league: Any, season_year: int) -> int:
    """One CapWages pass per session for the user's 1-year cap-sheet stubs."""
    if user_team is None or league is None:
        return 0
    if bool(getattr(league, "_capwages_term_pass_done", False)):
        return 0
    try:
        setattr(league, "_capwages_term_pass_done", True)
    except Exception:
        return 0
    phase = str(getattr(session, "phase", "") or "").lower()
    played = phase in ("offseason", "post_cup") and bool(getattr(session, "contracts_ticked", False))
    players = []
    for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
        players.extend(list(getattr(user_team, attr, None) or []))
    cache = getattr(league, "_capwages_years", None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            setattr(league, "_capwages_years", cache)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.capwages_contracts import repair_stub_terms_from_capwages

        return repair_stub_terms_from_capwages(
            players,
            int(season_year),
            season_already_played=played,
            cache=cache,
        )
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
        return 0


def reclaim_mislabeled_rfas(league: Any, season_year: int, session: Any = None) -> int:
    """Young free agents stamped UFA by the cap sheet go back to their club's RFA list."""
    if league is None:
        return 0
    teams: Dict[str, Any] = {}
    for t in list(_get(league, "teams", None) or []):
        tid = str(_get(t, "team_id", "") or _get(t, "id", "") or "")
        if tid:
            teams[tid] = t
    kept: List[Any] = []
    moved = 0
    for p in list(_get(league, "free_agents", None) or []):
        if _get(p, "retired", False):
            continue
        if resolved_rights_status(p) != "RFA":
            kept.append(p)
            continue
        try:
            p.rights_status = "RFA"
            c = _get(p, "contract", None)
            if isinstance(c, dict):
                c["rights_status"] = "RFA"
                c["rights"] = "RFA"
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        tid = str(
            getattr(p, "ufa_from_team_id", None)
            or getattr(p, "previous_nhl_team_id", None)
            or getattr(p, "team_id", None)
            or ""
        )
        if not tid and session is not None:
            # Dumped without a club stamp: the team he just played for holds his rights.
            row = (getattr(session, "player_season_stats", None) or {}).get(_player_id(p))
            if isinstance(row, dict) and int(row.get("gp") or 0) > 0:
                tid = str(row.get("team_id") or "")
        team = teams.get(tid)
        if team is None:
            kept.append(p)
            continue
        add_rfa_rights(team, p, int(season_year), league)
        moved += 1
    try:
        league.free_agents = kept
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return moved


def build_contract_office(session: Any) -> Dict[str, Any]:
    """Contract office payload. Read-only: team cap snapshots are shared for the build
    (each club's books were recomputed per expiring player, ~2 s a re-sign day)."""
    with cap_snapshot_scope():
        return _build_contract_office_impl(session)


def _build_contract_office_impl(session: Any) -> Dict[str, Any]:
    """Read-only contract ledger + live cap snapshot for Cap Ledger / FA / Re-Sign.

    Does NOT rewrite roster AAVs. Bootstrap headroom healing belongs only in
    franchise-start / league contract generation — never after a user signing.
    """
    from services.franchise_sim import _display_team, _build_free_agent_row

    sim = session.sim
    league = getattr(sim, "league", None)
    user_team = _resolve_session_user_team(session)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    cal_cursor = int(getattr(session, "calendar_cursor", 0) or 0)
    last_idx = int(getattr(session, "nhl_regular_season_last_index", 192) or 192)

    if league is not None:
        try:
            repair_league_contract_terms(league, season_year)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            reclaim_mislabeled_rfas(league, season_year, session)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            _repair_user_stub_terms(session, user_team, league, season_year)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    # Keep team.cap_space / cap_hit mirrors in sync with the live roster, but do
    # not mutate any player contracts here (except one-time affiliate SPC backfill
    # for saves that predate org-wide 50-contract filling).
    if user_team is not None:
        try:
            from services.franchise_sim import _ensure_team_affiliate_nhl_spcs

            if not bool(getattr(user_team, "_affiliate_spcs_ensured", False)):
                seed = _stable_seed(f"aff_backfill|{session.user_team_id}|{season_year}") & 0xFFFFFFFF
                _ensure_team_affiliate_nhl_spcs(user_team, season_year, __import__("random").Random(seed))
                try:
                    user_team._affiliate_spcs_ensured = True
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            # Also backfill other orgs once per session so CPU trades/slots stay consistent
            if not bool(getattr(session, "_league_affiliate_spcs_ensured", False)):
                for tm in list(getattr(league, "teams", None) or []):
                    if tm is user_team:
                        continue
                    tid = str(getattr(tm, "team_id", None) or getattr(tm, "id", "") or "")
                    tseed = _stable_seed(f"aff_backfill|{tid}|{season_year}") & 0xFFFFFFFF
                    _ensure_team_affiliate_nhl_spcs(tm, season_year, __import__("random").Random(tseed))
                session._league_affiliate_spcs_ensured = True
            # League-wide usable space — FA Wire / CPU bids must not use stale mirrors.
            books = cap_books_for_session(session)
            sync_all_team_cap_fields(
                league,
                sim,
                contract_season_year=season_year,
                season_year=books["season_year"],
                calendar_cursor=books["calendar_cursor"],
                regular_season_last_index=books["regular_season_last_index"],
                count_expiring=books["count_expiring"],
                opening_day=books["opening_day"],
            )
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)

    in_season_cap = _phase_is_in_season(session)
    books = cap_books_for_session(session)
    cap_snapshot = get_team_cap_snapshot_full(
        user_team, league, sim,
        season_year=books["season_year"],
        calendar_cursor=books["calendar_cursor"],
        regular_season_last_index=books["regular_season_last_index"],
        count_expiring=books["count_expiring"],
        opening_day=books["opening_day"],
    ) if user_team else {}
    if isinstance(cap_snapshot, dict):
        cap_snapshot["in_season_cap"] = bool(in_season_cap)

    contracts: List[Dict[str, Any]] = []
    if user_team:
        for level, p in _org_contract_players(user_team):
            row = build_contract_row(p, user_team, season_year, league)
            row["roster_level"] = level
            ovr_here = float(row.get("overall") or 0)
            age_here = int(row.get("age") or 25)
            ctype = str((row.get("contract") or {}).get("contract_type") or (row.get("contract") or {}).get("type") or "").upper()
            if level == "ECHL":
                row["default_contract_type"] = "ahl"
            elif level == "AHL":
                if ctype in ("AHL", "ECHL") or ovr_here < 75:
                    row["default_contract_type"] = "ahl"
                elif ovr_here < 82 or age_here <= 24:
                    row["default_contract_type"] = "nhl_two_way"
                else:
                    row["default_contract_type"] = "nhl_one_way"
            else:
                row["default_contract_type"] = "nhl_one_way"
            try:
                from app.sim_engine.franchise.player_agent_engine import agent_public_view

                row["agent"] = agent_public_view(p, session)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            contracts.append(row)

    contracts.sort(key=lambda r: (
        -(r.get("bad_contract_score") or 0),
        0 if (r.get("years_remaining") or 0) <= 1 else 1,
        -(r.get("overall") or 0),
        -(r.get("aav_m") or 0),
    ))

    expiring = [
        r for r in contracts
        if r.get("can_negotiate") or r.get("contract_status") in ("expiring", "own_ufa")
    ]
    # Just-expired UFAs from this club live in the FA pool but belong on the re-sign desk
    # until open free agency (home-team exclusive window).
    own_expired_ufas: List[Dict[str, Any]] = []
    user_tid = str(getattr(session, "user_team_id", "") or "")
    fa_open = bool(getattr(session, "free_agency_open", False))
    if user_team and league is not None and user_tid:
        for p in list(_get(league, "free_agents", None) or []):
            if _get(p, "retired", False):
                continue
            from_tid = str(
                getattr(p, "ufa_from_team_id", None)
                or getattr(p, "previous_nhl_team_id", None)
                or ""
            )
            exclusive = bool(getattr(p, "ufa_exclusive", False))
            try:
                exclusive_season = int(getattr(p, "ufa_exclusive_season", 0) or 0)
            except (TypeError, ValueError):
                exclusive_season = 0
            # A missing stamp is this summer only. Re-arming the flag every
            # offseason put year-1 unsigned players back on the desk in year 4.
            if from_tid == user_tid and exclusive and (
                exclusive_season == season_year or exclusive_season == 0
            ):
                if exclusive_season == 0:
                    try:
                        setattr(p, "ufa_exclusive_season", season_year)
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
                try:
                    own_expired_ufas.append(
                        build_own_ufa_resign_row(p, user_team, season_year, league)
                    )
                except Exception:
                    continue
        # Seed desk list so pending_ufa includes Batherson-type home UFAs.
        # Also merge into `contracts` so the left table / selection can open them
        # (expiring-only left the queue counting them with an empty right panel).
        seen_exp = {str(r.get("player_id") or "") for r in expiring}
        seen_c = {str(r.get("player_id") or "") for r in contracts}
        for row in own_expired_ufas:
            pid = str(row.get("player_id") or "")
            if not pid:
                continue
            if pid not in seen_exp:
                expiring.append(row)
                seen_exp.add(pid)
            if pid not in seen_c:
                contracts.append(row)
                seen_c.add(pid)

    rfa_rows = [
        build_rfa_rights_row(r, season_year, league)
        for r in _ensure_rfa_rights_list(user_team)
    ] if user_team else []
    try:
        user_tid = str(session.user_team_id)
        pending_by_pid = {
            str(s.get("player_id")): s
            for s in list(_get(league, "pending_offer_sheets", None) or [])
            if str(s.get("status") or "pending") == "pending"
            and str(s.get("rights_team_id")) == user_tid
        }
        for row in rfa_rows:
            hit = pending_by_pid.get(str(row.get("player_id")))
            if hit:
                row["offer_sheet_pending"] = True
                row["pending_offer_sheet"] = hit
                row["offer_sheet_aav_m"] = hit.get("aav_m")
                row["offer_sheet_compensation"] = hit.get("compensation_label") or hit.get("compensation_tier")
                filed = int(hit.get("filed_day") or 0)
                expires = int(hit.get("expires_day") or (filed + OFFER_SHEET_MATCH_WINDOW_DAYS))
                day_now = int(getattr(session, "fa_market_day", 0) or getattr(session, "calendar_days_finished", 0) or 0)
                row["offer_sheet_days_remaining"] = max(0, expires - day_now)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    buyout_candidates = []
    cap_casualty = []
    if user_team:
        for p in _active_roster(user_team):
            est = estimate_buyout(p)
            if est["total_cost_m"] > 0 and _contract_years_remaining(p) > 0:
                ok, _ = can_buyout_player(p)
                if ok:
                    buyout_candidates.append({"player_id": _player_id(p), "name": _player_name(p), **est})
        cap_casualty = [
            {k: v for k, v in row.items() if k != "player_ref"}
            for row in identify_cap_casualty_candidates(
                user_team, league, sim, season_year=season_year,
            )
        ]

    # Free-agent pool — available for in-season signing (not gated by the offseason stage).
    free_agents: List[Dict[str, Any]] = []
    overseas_free_agents: List[Dict[str, Any]] = []
    slot_info: Dict[str, Any] = {}
    stage = str(getattr(session, "offseason_stage", "") or "")
    awaiting_july1 = (
        not fa_open
        and str(getattr(session, "phase", "") or "").lower() == "offseason"
        and stage in ("re_sign", "salary_cap", "draft", "draft_combine", "awards", "retirements", "board_of_governors")
    )
    if user_team is not None and league is not None:
        try:
            from app.sim_engine.league_hierarchy_bootstrap import (
                ensure_domestic_fa_pool,
                ensure_overseas_fa_pool,
            )

            rng = getattr(sim, "rng", None)
            if rng is not None:
                # In-season Wire needs depth (juniors / AHL / ECHL), not only residual UFAs.
                if not awaiting_july1:
                    ensure_domestic_fa_pool(league, rng, min_count=180, min_junior=36, min_ahl=64, min_echl=48)
                ensure_overseas_fa_pool(league, rng, min_count=120, min_goalies=12)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        try:
            prune_owned_from_fa_pools(league)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        seen_fa: set = set()
        kids = (getattr(league, "_summer_kids", None) or {}).get("men") or {}
        fa_market_day = int(getattr(session, "fa_market_day", 0) or 0)
        # Keep European signables visible year-round except during the July exclusivity window.
        overseas_wire_open = fa_open or (not awaiting_july1) or fa_market_day >= 10
        for pool_attr in ("free_agents", "overseas_free_agents"):
            for p in _get(league, pool_attr, None) or []:
                if _get(p, "retired", False):
                    continue
                pid = _player_id(p)
                if pid in seen_fa:
                    continue
                is_overseas = pool_attr == "overseas_free_agents" or bool(
                    (getattr(p, "_franchise_assignment", None) or {}).get("overseas")
                )
                if is_overseas:
                    # European club contracts decide it: expired deals and open out-clauses
                    # are on the board any day; players under contract are not.
                    if getattr(p, "_euro_club", None):
                        if getattr(p, "_euro_signable_flag", True) is False:
                            continue
                    elif not overseas_wire_open:
                        continue
                # Exclusive home-team UFAs stay off the open board only while waiting
                # for July 1. During the regular season / playoffs the Wire stays open
                # for depth, aged-out juniors, and AHL/ECHL deals.
                if (not is_overseas) and bool(getattr(p, "ufa_exclusive", False)):
                    if awaiting_july1:
                        continue
                from_tid = str(
                    getattr(p, "ufa_from_team_id", None)
                    or getattr(p, "previous_nhl_team_id", None)
                    or ""
                )
                if (
                    (not is_overseas)
                    and from_tid
                    and awaiting_july1
                    and not bool(getattr(p, "ufa_exclusive", False))
                ):
                    try:
                        setattr(p, "ufa_exclusive", True)
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
                    continue
                seen_fa.add(pid)
                try:
                    row = _build_free_agent_row(p, season_year, session)
                    row["fa_pool"] = "overseas" if is_overseas else "domestic"
                    if is_overseas:
                        row["fa_group"] = "europe"
                    elif pid in kids:
                        from services.summer_kids import answer as _kid_answer

                        row["fa_group"], row["school"] = kids[pid]["group"], kids[pid]["from"]
                        row["entry_level"] = _kid_answer(session, p)
                    elif (getattr(p, "_fa_wire_tags", None) or {}).get("origin") in ("junior_aged_out", "undrafted"):
                        row["fa_group"] = "undrafted"
                    tags = getattr(p, "_fa_wire_tags", None) or {}
                    if isinstance(tags, dict) and tags:
                        row["fa_origin"] = tags.get("origin") or row.get("fa_origin")
                        prefs = list(tags.get("preferred_deals") or [])
                        if prefs:
                            row["preferred_deals"] = prefs
                            row["ahl_only_available"] = "ahl" in prefs
                            row["echl_only_available"] = "echl" in prefs
                    elif not is_overseas:
                        ovr_f = float(row.get("ovr") or 0)
                        if ovr_f < 58:
                            row["preferred_deals"] = ["echl", "ahl"]
                            row["echl_only_available"] = True
                            row["ahl_only_available"] = True
                            row["fa_origin"] = row.get("fa_origin") or "echl_depth"
                        elif ovr_f < 68:
                            row["preferred_deals"] = ["ahl", "nhl_two_way"]
                            row["ahl_only_available"] = True
                            row["fa_origin"] = row.get("fa_origin") or "ahl_depth"
                    if is_overseas:
                        try:
                            from services.euro_leagues import clubs as _euro_clubs

                            _ec = _euro_clubs().get(str(getattr(p, "_euro_club", "") or ""))
                            row["overseas_league"] = (_ec or {}).get("league") or str(row.get("current_league") or "EUR")
                            row["overseas_club"] = (_ec or {}).get("name") or str(row.get("current_team") or row.get("previous_team") or "")
                        except Exception:
                            row["overseas_league"] = str(row.get("current_league") or "EUR")
                    if is_overseas and getattr(p, "_euro_club", None) is not None:
                        try:
                            from services.euro_leagues import signability as _euro_sig

                            _ok_e, _why_e = _euro_sig(session, p)
                            row["euro_status"] = _why_e
                        except Exception:
                            _swallowed_log.debug("suppressed exception", exc_info=True)
                    if is_overseas:
                        overseas_free_agents.append(row)
                    else:
                        free_agents.append(row)
                except Exception:
                    continue
        free_agents.sort(key=lambda r: -float(r.get("ovr") or 0))
        overseas_free_agents.sort(key=lambda r: -float(r.get("ovr") or 0))
        # Full open market — every unsigned FA, not a high-OVR sample.
        slot_check = validate_contract_slots(user_team, league, additional=0)
        used_slots = int(slot_check.get("contract_slots_used") or 0)
        slot_info = {
            "used": used_slots,
            "limit": CONTRACT_SLOTS_LIMIT,
            "open": max(0, CONTRACT_SLOTS_LIMIT - used_slots),
        }

    cap_history = list(_get(league, "cap_history", None) or [])
    projection = dict(cap_history[-1]) if cap_history else {}
    if projection:
        projection["projectionSource"] = "league"
    elif cap_snapshot.get("upper_limit_m"):
        projection = {
            "upperLimit": round(cap_snapshot["upper_limit_m"] * 1.03, 1),
            "projectionSource": "projected",
        }

    legacy_team = team_cap_snapshot_legacy_compat(cap_snapshot) if cap_snapshot else {}

    signing_bonus_meta: Dict[str, Any] = {}
    try:
        from services.franchise_offseason import team_signing_bonus_eligibility

        signing_bonus_meta = team_signing_bonus_eligibility(session)
    except Exception:
        signing_bonus_meta = {"eligible": False, "max_bonus_pct": 0.0}

    pending_sheets = []
    offer_sheet_targets: List[Dict[str, Any]] = []
    try:
        user_tid = str(session.user_team_id)
        for sheet in list(_get(league, "pending_offer_sheets", None) or []):
            if str(sheet.get("status") or "pending") != "pending":
                continue
            if str(sheet.get("rights_team_id")) == user_tid or str(sheet.get("offering_team_id")) == user_tid:
                pending_sheets.append(dict(sheet))
        # League RFAs eligible for user offer sheets (other clubs only), and only while the
        # signing window is open: a leftover rights row used to list a signed star in January.
        for t in list(_get(league, "teams", None) or []) if offer_sheet_window_open(session) else []:
            tid = str(_get(t, "team_id", "") or _get(t, "id", "") or "")
            if not tid or tid == user_tid:
                continue
            for entry in _ensure_rfa_rights_list(t):
                if not entry.get("offer_sheet_eligible"):
                    continue
                _target = entry.get("player_ref")
                if _target is None or rfa_row_is_stale(_target):
                    continue
                if entry.get("qualified") is False and entry.get("status") == "RELEASED":
                    continue
                qo = float(entry.get("qualifying_offer_aav_m") or LEAGUE_MINIMUM_AAV_M)
                # What it would really take: his market price, not a bump on the qualifying
                # offer (a 92 overall winger read "$0.94M, no compensation").
                try:
                    _market = float(compute_market_value(_target, league) or 0.0)
                except Exception:
                    _market = 0.0
                preview_aav = round(max(qo * 1.2, qo + 0.25, _market), 3)
                tier = offer_sheet_compensation_tier(preview_aav, league)
                offer_sheet_targets.append({
                    "player_id": entry.get("player_id"),
                    "name": entry.get("name"),
                    "position": entry.get("position"),
                    "age": entry.get("age"),
                    "overall": entry.get("overall"),
                    "rights_team_id": tid,
                    "rights_team_abbrev": _team_abbrev(t),
                    "rights_team_name": str(_get(t, "name", "") or ""),
                    "previous_aav_m": entry.get("previous_aav_m"),
                    "qualifying_offer_aav_m": qo,
                    "offer_sheet_eligible": True,
                    "suggested_aav_m": preview_aav,
                    "compensation_preview": tier,
                })
        offer_sheet_targets.sort(key=lambda r: -(float(r.get("overall") or 0)))
        offer_sheet_targets = offer_sheet_targets[:40]
    except Exception:
        pending_sheets = []
        offer_sheet_targets = []

    return {
        "ok": True,
        "team_id": str(session.user_team_id),
        "season": f"{season_year}-{(season_year + 1) % 100:02d}",
        "cap_snapshot": cap_snapshot,
        "team": {
            "id": str(session.user_team_id),
            "name": _display_team(user_team) if user_team else str(session.user_team_id),
            "salary_cap": legacy_team.get("salary_cap", 0),
            "cap_hit": legacy_team.get("cap_hit", 0),
            "cap_space": legacy_team.get("cap_space", 0),
            "cap_warnings": cap_snapshot.get("warnings", []),
            "needs": compute_team_needs(user_team) if user_team else {},
        },
        "cap": cap_snapshot.get("_raw", {}),
        "team_cap": cap_snapshot,
        "capHistory": cap_history,
        "nextYearProjection": projection,
        "contracts": contracts,
        "free_agents": free_agents,
        "overseas_free_agents": overseas_free_agents,
        "contract_slots": slot_info,
        "expiring": expiring,
        "own_expired_ufas": own_expired_ufas,
        "rfa_rights": rfa_rows,
        "buyout_candidates": buyout_candidates,
        "buyout_window": dict(zip(("open", "reason"), buyout_window_status(session, user_team))),
        "ltir": {},  # ltir_overview() was never implemented; nothing reads this key yet
        "cap_casualty_candidates": cap_casualty,
        "pending_offer_sheets": pending_sheets,
        "offer_sheet_targets": offer_sheet_targets,
        "offer_sheet_compensation_grid": [
            {k: v for k, v in row.items()} for row in _active_offer_sheet_tiers(league)
        ],
        "signing_bonus": signing_bonus_meta,
        "warnings": cap_snapshot.get("warnings", []),
        "summary": {
            "expiringDeals": len(expiring),
            "ufaCount": sum(1 for r in expiring if r.get("expiry_status") == "UFA"),
            "rfaCount": sum(1 for r in expiring if r.get("expiry_status") == "RFA") + len(rfa_rows),
            "clauseProtected": sum(1 for r in contracts if r.get("clause_label") != "None"),
            "badContracts": sum(1 for r in contracts if "Bad Deal" in (r.get("tags") or [])),
            "capWarnings": cap_snapshot.get("warnings", []),
            "capCommitted": cap_snapshot.get("total_cap_hit_m", 0),
            "pendingOfferSheets": len(pending_sheets),
            "offerSheetTargets": len(offer_sheet_targets),
        },
    }


def build_upcoming_free_agents(session: Any) -> Dict[str, Any]:
    """League-wide (and user's club) list of next July's free agents, and who has
    already been extended or re-signed, with the new terms.

    In season a player is in the class when his deal ends this coming July
    (years left 1, or 0 once the summer books open); a signed extension moves him to
    the "extended" list with its AAV and term. In the summer it also lists this
    July's re-signings (deals signed this offseason by the club he played for)."""
    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None) if sim is not None else None
    if league is None:
        return {"ok": False, "rows": []}
    try:
        cap_books_for_session(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    in_season = _phase_is_in_season(session)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    fa_year = season_year + 1  # the July these deals end
    rows: List[Dict[str, Any]] = []
    seen: set = set()

    def _row(p: Any, team: Any, status: str, **extra: Any) -> Dict[str, Any]:
        tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
        c = normalize_contract_payload(p)
        out = {
            "player_id": _player_id(p),
            "name": _player_name(p),
            "position": _player_pos(p),
            "age": _player_age(p),
            "overall": round(_player_ovr(p)),
            "potential": round(_player_potential(p)) or None,
            "team_id": tid,
            "team_abbrev": _team_abbrev(team),
            "is_user_team": bool(tid and tid == user_tid),
            "status": status,
            "rights": resolved_rights_status(p, c) if status == "expiring" else None,
            "cap_hit_m": round(float(_contract_cap_hit_m(p) or 0.0), 3),
            "fa_year": fa_year,
        }
        if status == "expiring":
            # Real photo, flag and portrait fields: without them the list drew stand-in faces.
            try:
                from app.sim_engine.generation.player_headshots import merge_headshot_into_row

                out = merge_headshot_into_row(out, p)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        out.update(extra)
        return out

    for team in list(_get(league, "teams", None) or []):
        for attr in ("roster", "ahl_roster", "echl_roster"):
            for p in list(_get(team, attr, None) or []):
                if _get(p, "retired", False):
                    continue
                pid = _player_id(p)
                if not pid or pid in seen or not uses_nhl_contract_slot(p):
                    continue
                c = _get(p, "contract", None)
                cd = c if isinstance(c, dict) else {}
                yrs = _contract_years_remaining(p)
                left, _exp = contract_years_left(p, team, league, years_remaining=yrs)
                ext = cd.get("pending_extension") if isinstance(cd.get("pending_extension"), dict) else None
                if ext and float(ext.get("aav_m") or ext.get("cap_hit_m") or 0) > 0:
                    seen.add(pid)
                    rows.append(_row(
                        p, team, "extended",
                        new_aav_m=round(float(ext.get("cap_hit_m") or ext.get("aav_m") or 0), 3),
                        new_years=int(ext.get("years") or ext.get("years_remaining") or 0) or None,
                        signed_how="extension",
                    ))
                    continue
                if left <= (1 if in_season else 0) and yrs >= 1:
                    seen.add(pid)
                    ovr = _player_ovr(p)
                    try:
                        proj = round(float(compute_market_value(p, league)), 3) if ovr >= 66 else None
                    except Exception:
                        proj = None
                    rows.append(_row(p, team, "expiring", projected_ask_m=proj))
                    continue
                if not in_season:
                    # Summer: deals his own club signed this offseason are re-signings.
                    src = str(cd.get("source") or "").lower()
                    try:
                        eff = int(cd.get("effective_season") or 0)
                    except (TypeError, ValueError):
                        eff = 0
                    prev = str(_get(p, "ufa_from_team_id", "") or _get(p, "previous_nhl_team_id", "") or "")
                    tid_now = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
                    resign_src = src in ("re_sign", "rfa", "rfa_bridge", "qualifying_offer", "arbitration",
                                         "rfa_holdout_settled", "extension")
                    if eff == season_year + 1 and (resign_src or (prev and prev == tid_now)):
                        seen.add(pid)
                        rows.append(_row(
                            p, team, "re_signed",
                            new_aav_m=round(float(_contract_cap_hit_m(p) or 0.0), 3),
                            new_years=int(cd.get("years") or yrs or 0) or None,
                            signed_how=src or "re_sign",
                        ))
        if not in_season:
            for entry in list(_get(team, "rfa_rights", None) or []):
                p = entry.get("player_ref") if isinstance(entry, dict) else None
                pid = _player_id(p) if p is not None else ""
                if not pid or pid in seen:
                    continue
                seen.add(pid)
                rows.append(_row(
                    p, team, "expiring", rights="RFA",
                    projected_ask_m=round(float(entry.get("qualifying_offer_aav_m") or 0.0), 3) or None,
                    unsigned_rights=True,
                ))
    rows.sort(key=lambda r: (-int(r.get("overall") or 0), r.get("name") or ""))

    def _summ(rs: List[Dict[str, Any]]) -> Dict[str, int]:
        return {
            "expiring": sum(1 for r in rs if r["status"] == "expiring"),
            "ufa": sum(1 for r in rs if r["status"] == "expiring" and str(r.get("rights") or "").upper() != "RFA"),
            "rfa": sum(1 for r in rs if r["status"] == "expiring" and str(r.get("rights") or "").upper() == "RFA"),
            "extended": sum(1 for r in rs if r["status"] in ("extended", "re_signed")),
        }

    mine = [r for r in rows if r["is_user_team"]]
    return {
        "ok": True,
        "season_year": season_year,
        "fa_year": fa_year,
        "in_season": bool(in_season),
        # Signed players are not free agents: they count in the summary, not in the list.
        "rows": [r for r in rows if r["status"] == "expiring"],
        "summary": {"league": _summ(rows), "team": _summ(mine)},
    }


def get_cached_contract_office(session: Any) -> Dict[str, Any]:
    rev = int(getattr(session, "_stats_revision", 0) or 0)
    # Production sync walks every NHL + FA body — only when stats revision moved.
    try:
        last_lpl = int(getattr(session, "_lpl_synced_rev", -1) or -1)
        if last_lpl != rev:
            sync_live_production_lines(session)
            session._lpl_synced_rev = rev
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    cached = getattr(session, "_cached_contract_office_payload", None)
    if isinstance(cached, dict) and int(cached.get("revision", -1)) == rev:
        payload = cached.get("payload")
        if isinstance(payload, dict):
            return dict(payload)
    payload = build_contract_office(session)
    session._cached_contract_office_payload = {"revision": rev, "payload": payload}
    return dict(payload) if isinstance(payload, dict) else {}


def _percentile_rank(values: List[float], value: float, *, higher_is_better: bool = True) -> Optional[int]:
    """Stats Central–style percentile: 100 = best in pool."""
    clean = [float(v) for v in values if v is not None]
    if not clean or value is None:
        return None
    try:
        target = float(value)
    except (TypeError, ValueError):
        return None
    if len(clean) == 1:
        return 100
    ordered = sorted(clean, reverse=higher_is_better)
    # Prefer exact match index; otherwise nearest
    try:
        idx = ordered.index(target)
    except ValueError:
        idx = min(range(len(ordered)), key=lambda i: abs(ordered[i] - target))
    return int(round((1.0 - (idx / (len(ordered) - 1))) * 100.0))


def _team_label_for_id(session: Any, team_id: Any) -> str:
    tid = str(team_id or "")
    if not tid:
        return ""
    team = (getattr(session, "team_by_id", None) or {}).get(tid)
    if team is None and tid.isdigit():
        try:
            team = (getattr(session, "team_by_id", None) or {}).get(int(tid))
        except Exception:
            team = None
    if team is None:
        return tid
    return str(
        _get(team, "name", None)
        or _get(team, "team_name", None)
        or _get(team, "abbreviation", None)
        or tid
    )


def _attach_free_agent_stats_central(session: Any, player: Any, detail: Dict[str, Any]) -> Dict[str, Any]:
    """Attach NHL ledger WAR / percentiles / prior clubs for the FA signing desk."""
    pid = str(detail.get("player_id") or detail.get("id") or _player_id(player) or "")
    age = detail.get("age")
    if age is None:
        age = _player_age(player)
        detail["age"] = age
    if detail.get("potential") is None:
        pot = getattr(player, "ratings", None) or {}
        try:
            detail["potential"] = int(float(pot.get("dev_potential", 0) or 0)) or None
        except Exception:
            detail["potential"] = None

    previous_teams: List[Dict[str, Any]] = []
    cur_team = detail.get("current_team") or detail.get("previous_team")
    cur_league = detail.get("current_league") or detail.get("previous_season_league")
    if cur_team or cur_league:
        previous_teams.append({
            "team": cur_team or "Unsigned",
            "league": cur_league,
            "season": detail.get("season"),
            "label": "Most recent",
            "stats": detail.get("season_stats") or {},
        })
    prev_stats = detail.get("previous_season_stats")
    if isinstance(prev_stats, dict) and prev_stats:
        previous_teams.append({
            "team": detail.get("previous_season_league") or "Prior club",
            "league": detail.get("previous_season_league"),
            "season": (detail.get("season") or 0) - 1 if detail.get("season") else None,
            "label": "Prior season",
            "stats": prev_stats,
        })

    meta = getattr(player, "_franchise_assignment", None) or {}
    for key in ("club", "previous_club", "nhl_team", "last_nhl_team"):
        club = meta.get(key)
        if club and not any(str(t.get("team") or "") == str(club) for t in previous_teams):
            previous_teams.append({"team": str(club), "league": meta.get("league"), "label": "Former"})

    career = getattr(player, "career_stats", None) or {}
    if isinstance(career, dict):
        seasons = career.get("seasons") or career.get("by_season") or career.get("history")
        if isinstance(seasons, list):
            for row in seasons[-4:]:
                if not isinstance(row, dict):
                    continue
                previous_teams.append({
                    "team": row.get("team") or row.get("team_name") or row.get("club"),
                    "league": row.get("league"),
                    "season": row.get("season") or row.get("year"),
                    "label": "Career",
                    "stats": {
                        "gp": row.get("gp"),
                        "g": row.get("g") or row.get("goals"),
                        "a": row.get("a") or row.get("assists"),
                        "pts": row.get("pts") or row.get("points"),
                        "save_pct": row.get("save_pct"),
                        "gaa": row.get("gaa"),
                    },
                })

    detail["previous_teams"] = previous_teams[:6]

    raw_ledger = dict((getattr(session, "player_season_stats", None) or {}).get(pid) or {})
    if not raw_ledger:
        # Offseason may still hold completed-season snapshot under alternate keys
        for alt in (getattr(session, "preseason_player_stats_snapshot", None) or {},):
            if isinstance(alt, dict) and pid in alt:
                raw_ledger = dict(alt.get(pid) or {})
                break

    try:
        from app.sim_engine.generation.player_analytics import (  # noqa: WPS433
            enrich_player_row,
            enrich_player_rows,
            is_goalie_row,
        )

        pool_raw = [
            dict(r)
            for r in list((getattr(session, "player_season_stats", None) or {}).values())
            if isinstance(r, dict) and str(r.get("stat_scope") or "regular_season") == "regular_season"
        ]
        if not pool_raw and raw_ledger:
            pool_raw = [raw_ledger]

        enriched_pool = enrich_player_rows(pool_raw) if pool_raw else []
        mine = next(
            (r for r in enriched_pool if str(r.get("player_id") or r.get("id") or "") == pid),
            None,
        )
        if mine is None and raw_ledger:
            mine = enrich_player_row(raw_ledger)

        if mine:
            is_g = is_goalie_row(mine)
            peer_pool = [r for r in enriched_pool if is_goalie_row(r) == is_g] or [mine]
            metric_defs = (
                [("WAR", "war", True), ("SV%", "sv_pct", True), ("GAA", "gaa", False), ("GSAx", "gsax", True)]
                if is_g
                else [
                    ("WAR", "war", True),
                    ("G", "g", True),
                    ("A", "a", True),
                    ("PTS", "pts", True),
                    ("xGF%", "xgf_pct", True),
                    ("CF%", "cf_pct", True),
                ]
            )
            percentiles: List[Dict[str, Any]] = []
            for label, key, hib in metric_defs:
                vals = []
                for row in peer_pool:
                    try:
                        if row.get(key) is not None:
                            vals.append(float(row.get(key)))
                    except (TypeError, ValueError):
                        continue
                pct = _percentile_rank(vals, mine.get(key), higher_is_better=hib)
                percentiles.append({
                    "label": label,
                    "key": key,
                    "value": mine.get(key),
                    "percentile": pct,
                })

            nhl_line = {
                "gp": mine.get("gp"),
                "g": mine.get("g") or mine.get("goals"),
                "a": mine.get("a") or mine.get("assists"),
                "pts": mine.get("pts") or mine.get("points"),
                "points": mine.get("pts") or mine.get("points"),
                "plus_minus": mine.get("plus_minus"),
                "toi": mine.get("toi_per_game") or mine.get("avg_toi") or mine.get("toi"),
                "xgf_pct": mine.get("xgf_pct"),
                "cf_pct": mine.get("cf_pct"),
                "war": mine.get("war"),
                "sv_pct": mine.get("sv_pct") or mine.get("save_pct"),
                "save_pct": mine.get("sv_pct") or mine.get("save_pct"),
                "gaa": mine.get("gaa"),
                "gsax": mine.get("gsax"),
                "wins": mine.get("wins"),
                "shutouts": mine.get("shutouts"),
                "is_goalie": is_g,
            }
            detail["stats_central"] = {
                "source": "nhl_ledger",
                "war": mine.get("war"),
                "war_valid": mine.get("war_valid"),
                "xgf_pct": mine.get("xgf_pct"),
                "cf_pct": mine.get("cf_pct"),
                "league_rank_war": mine.get("league_rank_war") or mine.get("league_rank_goalie_watr"),
                "league_rank_pts": mine.get("league_rank_pts"),
                "percentiles": percentiles,
                "pool_size": len(peer_pool),
                "season_stats": nhl_line,
            }
            # Prefer real NHL ledger over overseas projection when the player logged NHL games
            if int(mine.get("gp") or 0) > 0:
                detail["season_stats"] = {**(detail.get("season_stats") or {}), **nhl_line}
                detail["stat_source"] = "nhl_ledger"
                detail["stat_projected"] = False
                detail["war"] = mine.get("war")
                tid = mine.get("team_id")
                if tid:
                    label = _team_label_for_id(session, tid)
                    detail["nhl_team"] = label
                    if label and not any(str(t.get("team") or "") == label for t in previous_teams):
                        previous_teams.insert(0, {
                            "team": label,
                            "league": "NHL",
                            "season": detail.get("season"),
                            "label": "NHL season",
                            "stats": nhl_line,
                        })
                        detail["previous_teams"] = previous_teams[:6]
    except Exception:
        logging.getLogger(__name__).exception("FA stats-central attach failed for %s", pid)

    return detail


def build_free_agent_detail(session: Any, player_id: str) -> Dict[str, Any]:
    """Full detail for a single free agent (loaded on demand so the office list stays light)."""
    try:
        from services.contract_economy import sync_live_production_lines as _sync_lpl
    
        _sync_lpl(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    from services.franchise_sim import _build_free_agent_row

    sim = session.sim
    league = getattr(sim, "league", None)
    user_team = session.team_by_id.get(str(session.user_team_id))
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    pid = str(player_id)

    player = None
    for pool_attr in ("free_agents", "overseas_free_agents"):
        for p in _get(league, pool_attr, None) or []:
            if _player_id(p) == pid:
                player = p
                break
        if player is not None:
            break
    if player is None:
        return {"ok": False, "reason": "Player not found"}

    detail = _build_free_agent_row(player, season_year, session, detail=True)
    detail = _attach_free_agent_stats_central(session, player, detail)
    try:
        from services.fa_player_analytics import attach_fa_analytics  # D7: stats + analytics panel

        detail = attach_fa_analytics(session, player, detail)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    cap_space = None
    open_slots = None
    if user_team is not None:
        snap = get_team_cap_snapshot_full(user_team, league, sim, season_year=season_year)
        cap_space = snap.get("usable_cap_space_m")
        slot_check = validate_contract_slots(user_team, league, additional=0)
        open_slots = max(0, CONTRACT_SLOTS_LIMIT - int(slot_check.get("contract_slots_used") or 0))
    return {"ok": True, "free_agent": detail, "cap_space_m": cap_space, "open_contract_slots": open_slots}


# ---------------------------------------------------------------------------
# Route handlers (called from main.py)
# ---------------------------------------------------------------------------

#: Offer keys the client may send. Everything else (force, resolve_pending, rights,
#: type, internal "_" keys, a "bootstrap" context...) is server-only. Before, a POST
#: with {"force": true} skipped the player's yes/no, the cap check and the bonus rules,
#: {"context": "bootstrap"} skipped the negotiation gate and CBA bounds, and
#: {"rights": "RFA"} stamped a deal so the player stayed an RFA at any age.
_CLIENT_OFFER_KEYS = frozenset({
    "player_id", "playerId", "aav_m", "aav", "years", "term", "signing_bonus_m", "signing_bonus",
    "ntc", "nmc", "ntc_mode", "m_ntc", "mntc", "modified_ntc", "no_trade_clause", "no_move_clause",
    "modified_no_trade_teams", "ntc_teams", "approved_trade_teams",
    "two_way", "assign_ahl", "nhl_only", "nhl_roster", "contract_category", "contract_type",
    "evaluate_only", "preview", "days_on_market", "offer_count", "context",
    "rights_team_id", "player_ask_m", "elected_by", "term_years", "walk_away", "hearing_only",
    "schedule_a_bonus_m", "schedule_b_bonus_m", "signing_bonus_total_m", "promote_to_nhl",
    "tactic", "tactics", "pitch", "meeting",
})
_USER_RESIGN_CONTEXTS = ("re_sign", "extension", "rfa", "offer")
_ELC_CATEGORIES = ("elc", "entry_level")


_SIGNING_ACTIONS = ("re-sign", "offer", "sign-free-agent", "offer-sheet", "arbitration-file", "arbitration-settle")
_SERVER_ONLY_KEYS = ("force", "resolve_pending", "rights", "type", "filed_day", "offer_sheet_id", "playoff_eligible", "signed_day")


def _sanitize_client_offer(body: Dict[str, Any], *, action: str) -> Dict[str, Any]:
    raw = dict(body or {})
    if action not in _SIGNING_ACTIONS:
        # Roster / ELC / rights actions keep their own keys; only server-only ones go.
        clean = {k: v for k, v in raw.items() if not str(k).startswith("_") and k not in _SERVER_ONLY_KEYS}
        if str(clean.get("context") or "").lower() == "bootstrap":
            clean.pop("context", None)
        return clean
    clean = {k: v for k, v in raw.items() if k in _CLIENT_OFFER_KEYS}
    ctx = str(clean.get("context") or "").lower()
    if action == "sign-free-agent":
        clean["context"] = "ufa"
    elif action in ("re-sign", "offer"):
        clean["context"] = ctx if ctx in _USER_RESIGN_CONTEXTS else "re_sign"
    else:
        clean.pop("context", None)
    return clean


def _offer_matches_last_counter(session: Any, player_id: str, body: Dict[str, Any]) -> bool:
    """"Accept his counter" used to be a client-side force flag the server trusted.
    Now the terms must meet the counter the player actually made in the latest round."""
    neg = (getattr(session, "resign_negotiations", None) or {}).get(str(player_id))
    if not isinstance(neg, dict) or str(neg.get("status") or "") != "countered":
        return False
    counters = list(neg.get("player_counters") or [])
    if not counters:
        return False
    last = counters[-1]
    if int(last.get("round") or -1) != int(neg.get("current_round") or -2):
        return False
    try:
        c_aav = float(last.get("aav_m") or 0)
        c_years = int(last.get("years") or 0)
        aav = normalize_money_m(body.get("aav_m") or body.get("aav") or 0)
        years = int(body.get("years") or body.get("term") or 0)
        bonus = normalize_money_m(body.get("signing_bonus_m") or 0)
        c_bonus = float(last.get("signing_bonus_m") or 0)
    except (TypeError, ValueError):
        return False
    if c_aav <= 0 or years != c_years or aav + 1e-6 < c_aav or bonus + 1e-6 < c_bonus:
        return False
    if bool(last.get("nmc")) and not bool(body.get("nmc")):
        return False
    if bool(last.get("ntc")) and not (bool(body.get("ntc")) or bool(body.get("nmc"))):
        return False
    return True


def _user_controls_player(session: Any, league: Any, user_team: Any, player: Any, owner_team: Any) -> bool:
    """The user may only negotiate with his own players: anyone in the organization,
    RFAs he holds rights to, and his own expiring/expired UFAs nobody else has signed.
    Before, the re-sign route took any player id: a CPU club's player could be
    extended from your desk (tampering) and a July-expiring one landed on both rosters."""
    pid = _player_id(player)
    if not pid:
        return False
    if owner_team is not None and owner_team is not user_team:
        return False
    for attr in _ORG_POOL_ATTRS:
        if any(_player_id(p) == pid for p in list(_get(user_team, attr, None) or [])):
            return True
    if find_rfa_rights(user_team, pid):
        return True
    utid = str(_get(user_team, "team_id", "") or _get(user_team, "id", "") or "")
    prev = str(_get(player, "ufa_from_team_id", "") or _get(player, "previous_nhl_team_id", "") or "")
    return bool(utid) and prev == utid


def handle_contract_action(session: Any, action: str, body: Dict[str, Any]) -> Dict[str, Any]:
    pid = str((body or {}).get("player_id") or (body or {}).get("playerId") or "")
    player = _find_player_in_league(getattr(getattr(session, "sim", None), "league", None), pid)[0] if pid else None
    result = _handle_contract_action(session, action, body)
    try:
        from services.agent_desk import after_contract

        after_contract(session, action, body or {}, result, player)
    except Exception:
        _swallowed_log.exception("agent reaction failed")
    return result


def _handle_contract_action(session: Any, action: str, body: Dict[str, Any]) -> Dict[str, Any]:
    try:
        sync_live_production_lines(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    sim = session.sim
    league = getattr(sim, "league", None)
    user_team = session.team_by_id.get(str(session.user_team_id))
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    player_id = str(body.get("player_id") or body.get("playerId") or "")
    _wants_counter = bool((body or {}).get("force")) and action in ("re-sign", "offer")
    body = _sanitize_client_offer(body, action=action)
    if _wants_counter and _offer_matches_last_counter(session, player_id, body):
        body["_counter_accept"] = True
    body["_session"] = session
    body["_franchise_session"] = session

    if user_team is None:
        return {"ok": False, "reason": "User team not found"}

    player, owner_team = _find_player_in_league(league, player_id)

    result: Dict[str, Any]
    if action == "qualify-rfa":
        result = qualify_rfa(user_team, player_id, league, season_year, user=True)
        if result.get("ok") and result.get("status") == "signed":
            _notify_contract_result(session, str(result.get("message") or "Qualifying offer accepted."))
    elif action == "release-rights":
        result = release_rfa_rights(user_team, player_id, league, session=session)
    elif action == "sign-free-agent":
        if player is None:
            result = {"ok": False, "reason": "Player not found"}
        elif owner_team is not None:
            result = {"ok": False, "reason": "Player already signed"}
        elif any(q is player for q in (_get(league, "overseas_free_agents", None) or [])) and getattr(player, "_euro_signable_flag", True) is False:
            result = {"ok": False, "reason": str(getattr(player, "_euro_block_reason", "") or "Under contract in Europe")}
        else:
            phase = str(getattr(session, "phase", "") or "").lower()
            # Signed after the trade deadline (or during the playoffs) = not playoff-eligible.
            _past_tdl = False
            if phase in ("regular", "regular_season", "in_season"):
                try:
                    from services.franchise_sim import _calendar_trade_deadline_index

                    _tdl_idx = _calendar_trade_deadline_index(session)
                    _past_tdl = _tdl_idx is not None and int(getattr(session, "calendar_cursor", 0) or 0) > int(_tdl_idx)
                except Exception:
                    _past_tdl = False
            body["playoff_eligible"] = phase not in ("playoffs", "playoff_ready", "post_cup") and not _past_tdl
            body["signed_day"] = int(getattr(session, "calendar_cursor", 0) or 0)
            result = sign_player_to_team(player, user_team, league, season_year, body)
            try:
                from services.fa_market_engine import mark_fa_player_signed, record_user_fa_offer

                status = str(result.get("status") or "")
                if status in ("accepted", "pending"):
                    record_user_fa_offer(
                        session,
                        player_id=player_id,
                        aav_m=float(body.get("aav_m") or 0),
                        years=int(body.get("years") or 1),
                        ntc=bool(body.get("ntc")),
                        nmc=bool(body.get("nmc")),
                        status="accepted" if status == "accepted" else "pending",
                    )
                if status == "accepted":
                    mark_fa_player_signed(session, player_id)
                    cpu_log = getattr(session, "cpu_fa_signings", None)
                    if not isinstance(cpu_log, dict):
                        cpu_log = {"signings": []}
                        session.cpu_fa_signings = cpu_log
                    cpu_log.setdefault("signings", []).append({
                        "team_id": str(_get(user_team, "team_id", "") or _get(user_team, "id", "")),
                        "team_name": str(_get(user_team, "name", "") or "Your club"),
                        "team_abbrev": _team_abbrev(user_team),
                        "player_id": str(player_id),
                        "name": _player_name(player),
                        "aav_m": round(float(body.get("aav_m") or 0), 3),
                        "years": int(body.get("years") or 1),
                        "position": _player_pos(player),
                        "overall": round(_player_ovr(player)),
                        "day": int(getattr(session, "fa_market_day", 0) or 0),
                        "source": "user",
                    })
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            # Always refresh FA board after a user offer so signed players leave the list.
            try:
                from services.franchise_offseason import _open_free_agency

                if result.get("ok") and str(result.get("status") or "") != "evaluated":
                    refreshed_fa = _open_free_agency(session, force=False)
                    market = refreshed_fa.get("free_agency_market") or {}
                    if str(result.get("status") or "") == "accepted":
                        wire = list(market.get("market_news") or [])
                        wire.append({
                            "kind": "signing",
                            "text": (
                                f"Your club signs "
                                f"{getattr(player, 'name', None) or player_id} · "
                                f"{body.get('aav_m')}M × {body.get('years')}y"
                            ),
                        })
                        market["market_news"] = wire[-24:]
                        session.free_agency_market_payload = market
                    elif str(result.get("status") or "") == "pending":
                        wire = list(market.get("market_news") or [])
                        wire.append({
                            "kind": "offer",
                            "text": (
                                f"Your offer is on the table for "
                                f"{getattr(player, 'name', None) or player_id} — Sim Day to hear back"
                            ),
                        })
                        market["market_news"] = wire[-24:]
                        session.free_agency_market_payload = market
                    result["free_agency_market"] = market
                    result["free_agents"] = refreshed_fa.get("free_agents") or market.get("free_agents")
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            if str(result.get("status") or "") == "accepted":
                try:
                    from services.franchise_offseason import invalidate_offseason_decision_payloads

                    invalidate_offseason_decision_payloads(session, reason="fa_sign")
                    result["roster_cleanup"] = getattr(session, "roster_cleanup_payload", None) or {}
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
    elif action in ("re-sign", "offer"):
        if player is None:
            player = _find_player_in_league(league, player_id)[0]
        if player is None:
            result = {"ok": False, "status": "invalid", "reason": "Player not found"}
        elif not _user_controls_player(session, league, user_team, player, owner_team):
            result = {
                "ok": False,
                "status": "invalid",
                "reason": f"{_player_name(player)} isn't yours to re-sign. Talking contract with another club's player is tampering.",
            }
        else:
            result = sign_player_to_team(player, user_team, league, season_year, body)
    else:
        # Preserve remaining action branches via original flow below.
        result = None

    if result is None:
        # Fall through to the rest of the original handler by re-entering specific branches.
        pass
    elif result.get("ok"):
        if result.get("status") != "evaluated":
            try:
                from services.franchise_offseason import (
                    invalidate_offseason_decision_payloads,
                    _prepare_resign_payload,
                )
                invalidate_offseason_decision_payloads(session, reason=action)
                refreshed = _prepare_resign_payload(session, force=True)
                result["re_sign"] = refreshed.get("re_sign") or refreshed.get("contracts")
                result["contracts"] = refreshed.get("contracts") or refreshed.get("re_sign")
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        return result
    elif result is not None:
        # Countered / rejected — still return negotiation state + refreshed board.
        try:
            from services.franchise_offseason import _prepare_resign_payload
            refreshed = _prepare_resign_payload(session, force=True)
            result["re_sign"] = refreshed.get("re_sign") or refreshed.get("contracts")
            result["contracts"] = refreshed.get("contracts") or refreshed.get("re_sign")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        return result

    # --- Remaining actions (buyout / waive / bury / elc / offer-sheet / arbitration) ---
    if action == "buyout":
        if player is None or owner_team != user_team:
            p = next(
                (
                    p for attr in ("roster", "ahl_roster", "echl_roster")
                    for p in list(_get(user_team, attr, None) or [])
                    if _player_id(p) == player_id and not _get(p, "retired", False)
                ),
                None,
            )
            if p is None:
                return {"ok": False, "reason": "Player not found on roster"}
            player = p
        win_ok, win_reason = buyout_window_status(session, user_team)
        if bool(body.get("preview") or body.get("evaluate_only")):
            est = estimate_buyout(player, team=user_team, league=league, season_year=season_year)
            ok_b, why_b = can_buyout_player(player)
            return {
                "ok": True,
                "status": "evaluated",
                "preview": est,
                "window_open": win_ok,
                "allowed": bool(win_ok and ok_b and int(est.get("years") or 0) > 0),
                "reason": "" if (win_ok and ok_b) else (why_b if not ok_b else win_reason),
            }
        if not win_ok:
            return {"ok": False, "reason": win_reason}
        result = execute_buyout(user_team, player, league, season_year)
    elif action in ("waive", "bury") and _offseason_move_lock_reason(session):
        return {"ok": False, "reason": _offseason_move_lock_reason(session), "offseason_locked": True}
    elif action == "waive":
        p = player if owner_team == user_team else next(
            (p for p in _active_roster(user_team) if _player_id(p) == player_id), None
        )
        if p is None:
            return {"ok": False, "reason": "Player not found"}
        result = None
        try:
            from services.waivers import _in_season as _wv_in_season

            if _wv_in_season(session):
                # In season the live wire resolves a user waive on the spot (claimed or
                # cleared) and posts the result alert right away, not on the next sim day.
                from services.roster_moves import _waive_live

                result = _waive_live(session, user_team, p, "manual_waive")
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
            result = None
        if result is None:
            result = execute_waive(user_team, p, league)
    elif action == "bury":
        p = player if owner_team == user_team else next(
            (p for p in _active_roster(user_team) if _player_id(p) == player_id), None
        )
        if p is None:
            return {"ok": False, "reason": "Player not found"}
        result = execute_bury(user_team, p, league)
    elif action == "sign-elc":
        p = find_prospect_on_team(user_team, player_id)
        if p is None:
            return {"ok": False, "reason": "Prospect not found"}
        # Prefer structured offer submit path
        from services.elc_offer_engine import submit_elc_offer, build_offer_from_template

        template_id = str(body.get("template_id") or body.get("offer_template") or "standard_elc")
        offer_body = body.get("offer") if isinstance(body.get("offer"), dict) else None
        if offer_body is None and body.get("development_promise"):
            offer_body = build_offer_from_template(
                p,
                season_year=season_year,
                template_id=template_id,
                development_promise=body.get("development_promise"),
                assignment_plan=body.get("assignment_plan"),
                term_years=body.get("term_years"),
            )
        result = submit_elc_offer(
            session,
            p,
            user_team,
            season_year=season_year,
            template_id=template_id,
            offer=offer_body,
            assignment_plan=body.get("assignment_plan"),
            development_promise=body.get("development_promise"),
            term_years=body.get("term_years"),
            idempotency_key=body.get("idempotency_key") or body.get("offer_id"),
        )
    elif action == "preview-elc-offer":
        p = find_prospect_on_team(user_team, player_id)
        if p is None:
            return {"ok": False, "reason": "Prospect not found"}
        from services.elc_offer_engine import preview_elc_offer

        return preview_elc_offer(
            session,
            p,
            user_team,
            season_year=season_year,
            template_id=str(body.get("template_id") or "standard_elc"),
            offer=_elc_offer_from_body(p, body, season_year),
            assignment_plan=body.get("assignment_plan"),
            development_promise=body.get("development_promise"),
            term_years=body.get("term_years"),
        )
    elif action == "submit-elc-offer":
        p = find_prospect_on_team(user_team, player_id)
        if p is None:
            return {"ok": False, "reason": "Prospect not found"}
        from services.elc_offer_engine import submit_elc_offer

        result = submit_elc_offer(
            session,
            p,
            user_team,
            season_year=season_year,
            template_id=str(body.get("template_id") or "standard_elc"),
            offer=_elc_offer_from_body(p, body, season_year),
            assignment_plan=body.get("assignment_plan"),
            development_promise=body.get("development_promise"),
            term_years=body.get("term_years"),
            idempotency_key=body.get("idempotency_key") or body.get("offer_id"),
        )
    elif action == "prospect-rights":
        p = find_prospect_on_team(user_team, player_id)
        if p is None:
            return {"ok": False, "reason": "Prospect not found"}
        from services.draft_rights_engine import apply_prospect_rights_decision

        action_id = str(
            body.get("action_id") or body.get("decision") or body.get("rights_action") or ""
        ).strip()
        # Signing via prospect-rights with template routes through offer engine
        if action_id == "sign_elc":
            from services.elc_offer_engine import submit_elc_offer

            result = submit_elc_offer(
                session,
                p,
                user_team,
                season_year=season_year,
                template_id=str(body.get("template_id") or "standard_elc"),
                offer=body.get("offer") if isinstance(body.get("offer"), dict) else None,
                assignment_plan=body.get("assignment_plan"),
                development_promise=body.get("development_promise"),
                term_years=body.get("term_years"),
                idempotency_key=body.get("idempotency_key"),
            )
        else:
            result = apply_prospect_rights_decision(
                session,
                p,
                user_team,
                action_id,
                season_year=season_year,
            )
    elif action == "evaluate-elc":
        p = find_prospect_on_team(user_team, player_id)
        if p is None:
            return {"ok": False, "reason": "Prospect not found"}
        from services.elc_offer_engine import preview_elc_offer

        return preview_elc_offer(
            session,
            p,
            user_team,
            season_year=season_year,
            template_id=str(body.get("template_id") or "standard_elc"),
            offer=_elc_offer_from_body(p, body, season_year),
            assignment_plan=body.get("assignment_plan"),
            development_promise=body.get("development_promise"),
            term_years=body.get("term_years"),
        )
    elif action == "offer-sheet":
        rights_team = session.team_by_id.get(str(body.get("rights_team_id", "")))
        if rights_team is None:
            return {"ok": False, "reason": "Offer sheet targets missing"}
        if player is None:
            entry = find_rfa_rights(rights_team, player_id)
            player = resolve_rfa_player(entry, league)
        if player is None:
            return {"ok": False, "reason": "Offer sheet targets missing"}
        result = execute_offer_sheet(user_team, rights_team, player, league, season_year, body, session=session)
    elif action in ("match-offer-sheet", "decline-offer-sheet"):
        result = resolve_user_offer_sheet(
            session,
            player_id=player_id,
            decision="match" if action == "match-offer-sheet" else "decline",
        )
    elif action == "arbitration-file":
        # The player's submission is his, not the club's: the client-sent ask let the
        # user file "player-elected" arbitration asking $0.8M for a $4M player, and the
        # award is clamped between the two numbers. The server sets the ask.
        result = execute_arbitration_file(
            user_team, player_id, 0.0,
            elected_by=str(body.get("elected_by") or "player"),
            term_years=body.get("term_years"),
            league=league,
        )
    elif action == "arbitration-room":
        from services.arbitration_room import act as _arb_act

        try:
            result = {"ok": True, "room": _arb_act(session, body)}
        except ValueError as exc:
            result = {"ok": False, "reason": str(exc)}
    elif action == "arbitration-settle":
        if body.get("hearing_only"):
            result = execute_arbitration_hearing(user_team, player_id, league, season_year)
        else:
            result = execute_arbitration_settle(
                user_team, player_id, league, season_year,
                walk_away=bool(body.get("walk_away")), session=session,
            )
    else:
        return {"ok": False, "reason": f"Unknown contract action: {action}"}

    if result.get("ok"):
        try:
            from services.franchise_offseason import invalidate_offseason_decision_payloads
            invalidate_offseason_decision_payloads(session, reason=action)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return result


def _fill_candidate_sort_key(player: Any) -> float:
    return -_player_ovr(player)


def _fill_candidate_key_for_cap(team: Any, league: Any):
    """Best recall that fits under the cap; if none fits, the cheapest one.

    Sorting by OVR alone recalled the expensive veteran the cap pass had just
    buried (his relief undone), so clubs looped over the cap at opening night.
    """
    try:
        space = float(get_team_cap_snapshot_full(team, league)["usable_cap_space_m"])
    except Exception:
        space = None

    def _added(p: Any) -> float:
        full = float(player_cap_hit_millions(p) or 0.0)
        try:
            from app.sim_engine.economy.cap_engine import buried_cap_hit_millions

            return max(0.0, full - float(buried_cap_hit_millions(p) or 0.0))
        except Exception:
            return full

    def _key(p: Any):
        if space is None:
            return (0, -_player_ovr(p))
        cost = _added(p)
        if cost <= space + 1e-6:
            return (0, -_player_ovr(p))
        return (1, cost)

    return _key


def _strip_player_from_all_org_lists(league: Any, player: Any) -> None:
    """Remove a player from every NHL/AHL/ECHL/prospect list before reassignment."""
    pid = _player_id(player)
    if not pid:
        return
    for tm in list(_get(league, "teams", None) or []):
        for attr in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
            lst = list(_get(tm, attr, None) or [])
            cleaned = [p for p in lst if _player_id(p) != pid]
            if len(cleaned) != len(lst):
                setattr(tm, attr, cleaned)


def _demote_surplus_for_roster_fill(team: Any, need: str, league: Any) -> bool:
    """Free an NHL roster slot by demoting surplus non-needed depth to AHL.

    Clubs can sit at 23 with illegal composition (e.g. 11F/9D/3G). Position
    floors must win: demote the weakest surplus D/G/F above its minimum, then
    the fill pass can recall the missing bucket.
    """
    from services.roster_compliance import (
        MIN_DEFENSE,
        MIN_FORWARDS,
        MIN_GOALIES,
        is_active_nhl_roster_player,
        position_bucket,
    )

    mins = {"F": MIN_FORWARDS, "D": MIN_DEFENSE, "G": MIN_GOALIES}
    roster = list(_get(team, "roster", None) or [])
    active = [p for p in roster if is_active_nhl_roster_player(p)]
    counts = {"F": 0, "D": 0, "G": 0}
    for p in active:
        b = position_bucket(p)
        if b in counts:
            counts[b] += 1

    surplus_buckets = [
        b for b in ("F", "D", "G")
        if b != need and counts[b] > mins[b]
    ]
    if not surplus_buckets:
        return False

    # Prefer demoting from the bucket with the largest surplus, lowest OVR.
    surplus_buckets.sort(key=lambda b: (-(counts[b] - mins[b]), b))
    target_bucket = surplus_buckets[0]
    candidates = [p for p in active if position_bucket(p) == target_bucket]
    if not candidates:
        return False
    pick = min(candidates, key=_player_ovr)
    pid = _player_id(pick)
    remaining = [p for p in roster if not (p is pick or _player_id(p) == pid)]
    if len(remaining) == len(roster):
        return False
    try:
        pick.in_minors = True
        pick.is_buried = False
        pick.buried = False
        pick.roster_location = "ahl"
        ahl = list(_get(team, "ahl_roster", None) or [])
        ahl.append(pick)
        setattr(team, "roster", remaining)
        setattr(team, "ahl_roster", ahl)
    except Exception:
        return False
    sync_team_cap_fields(team, league)
    return True


def _recall_affiliate_player(team: Any, player: Any, league: Any, source_attr: str) -> bool:
    """Move an affiliate SPC onto the NHL roster. Returns False if the lists reject it."""
    source = list(_get(team, source_attr, None) or [])
    pid = _player_id(player)
    remaining = [p for p in source if _player_id(p) != pid or p is not player]
    if len(remaining) == len(source):
        return False
    roster = list(_get(team, "roster", None) or [])
    try:
        player.in_minors = False
        player.is_buried = False
        player.buried = False
        player.waiver_status = None
        player.roster_location = "nhl"
        roster.append(player)
        setattr(team, "roster", roster)
        setattr(team, source_attr, remaining)
        upgrade_minor_league_deal(player)
    except Exception:
        return False
    sync_team_cap_fields(team, league)
    return True


def run_roster_fill_pass(session: Any, *, teams: Optional[List[Any]] = None) -> Dict[str, Any]:
    """Recall affiliate SPCs until every club meets the active-roster floor.

    The compliance pipeline can only shed salary, so a club that lost players to
    expiry, waivers or buyouts enters the new season below 20 men while its AHL
    affiliate sits full. Roster legality outranks cap comfort here: the cap
    pipeline runs on either side of this pass and takes relief where it can.

    Also repairs illegal composition at the 23-man ceiling (e.g. 11F/9D/3G) by
    demoting surplus depth before recalling the missing position.
    """
    from services.roster_compliance import (
        ACTIVE_ROSTER_MAX,
        ACTIVE_ROSTER_MIN,
        MIN_DEFENSE,
        MIN_FORWARDS,
        MIN_GOALIES,
        is_retired,
        position_bucket,
        summarize_team_roster_capacity,
    )

    league = _get(getattr(session, "sim", None), "league", None)
    team_list = list(teams if teams is not None else (_get(league, "teams", None) or []))
    recalls: List[Dict[str, Any]] = []
    unresolved: List[Dict[str, Any]] = []

    for team in team_list:
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
        for _ in range(ACTIVE_ROSTER_MAX * 3):
            cap = summarize_team_roster_capacity(team)
            # Position floors first — a club without two goalies cannot ice a game.
            if int(cap["goalies"]) < MIN_GOALIES:
                need = "G"
            elif int(cap["defense"]) < MIN_DEFENSE:
                need = "D"
            elif int(cap["forwards"]) < MIN_FORWARDS:
                need = "F"
            elif int(cap["nhl_count"]) < ACTIVE_ROSTER_MIN:
                need = "ANY"
            else:
                break

            # At the 23-man ceiling with illegal composition: demote surplus, then recall.
            if int(cap["nhl_count"]) >= ACTIVE_ROSTER_MAX:
                if need == "ANY":
                    break
                if _demote_surplus_for_roster_fill(team, need, league):
                    recalls.append({
                        "team_id": tid,
                        "player_id": None,
                        "source": "demote_surplus",
                        "need": need,
                    })
                    continue
                unresolved.append({
                    "team_id": tid,
                    "need": need,
                    "active": int(cap["nhl_count"]),
                    "composition": cap["composition"],
                    "reason": "full_roster_no_surplus",
                })
                break

            def _matches(p: Any) -> bool:
                if p is None or is_retired(p):
                    return False
                return need == "ANY" or position_bucket(p) == need

            # Cheapest legal source first: players already on the NHL list who
            # were buried for cap relief, then affiliate SPCs.
            buried = [
                p for p in (_get(team, "roster", None) or [])
                if _matches(p) and (_get(p, "is_buried", False) or _get(p, "in_minors", False))
            ]
            moved = False
            # One cap-aware ranking across buried NHL-list players and affiliates.
            # Trying buried players first re-recalled the veteran the cap pass had
            # just buried, undoing the relief every time.
            cap_key = _fill_candidate_key_for_cap(team, league)
            affiliate_best = None
            for attr in ("ahl_roster", "echl_roster"):
                aff = [
                    p for p in (_get(team, attr, None) or [])
                    if _matches(p) and uses_nhl_contract_slot(p)
                ] or [p for p in (_get(team, attr, None) or []) if _matches(p)]
                for p in aff:
                    if affiliate_best is None or cap_key(p) < cap_key(affiliate_best[0]):
                        affiliate_best = (p, attr)
            if buried:
                buried.sort(key=cap_key)
                if affiliate_best is not None and cap_key(affiliate_best[0]) < cap_key(buried[0]):
                    buried = []
            if buried:
                pick = buried[0]
                try:
                    pick.is_buried = False
                    pick.buried = False
                    pick.in_minors = False
                    pick.waiver_status = None
                    pick.roster_location = "nhl"
                    sync_team_cap_fields(team, league)
                    moved = True
                    recalls.append({
                        "team_id": tid,
                        "player_id": _player_id(pick),
                        "source": "buried",
                        "need": need,
                    })
                except Exception:
                    moved = False

            if not moved and affiliate_best is not None:
                pick, attr = affiliate_best
                if _recall_affiliate_player(team, pick, league, attr):
                    moved = True
                    recalls.append({
                        "team_id": tid,
                        "player_id": _player_id(pick),
                        "source": attr,
                        "need": need,
                    })

            if not moved:
                # Last resort: sign a cheap free agent so clubs can ice a legal roster.
                try:
                    fas = list(_get(league, "free_agents", None) or [])
                    fa_pool = [p for p in fas if _matches(p)]
                    fa_pool.sort(key=_fill_candidate_sort_key)
                    sy = int(_get(session, "season_calendar_year", 2025) or 2025)
                    for pick in fa_pool[:8]:
                        contract = {
                            "type": "STANDARD",
                            "contract_type": "STANDARD",
                            "years": 1,
                            "years_remaining": 1,
                            "aav_m": float(LEAGUE_MINIMUM_AAV_M),
                            "cap_hit_m": float(LEAGUE_MINIMUM_AAV_M),
                            "base_salary_m": float(LEAGUE_MINIMUM_AAV_M),
                            "salary_m": float(LEAGUE_MINIMUM_AAV_M),
                            "start_year": sy,
                            "expiry_year": sy + 1,
                            "rights_status": "UFA",
                            "rights": "UFA",
                        }
                        apply_contract_to_player(pick, contract, sy)
                        pick.roster_location = "nhl"
                        pick.in_minors = False
                        pick.is_buried = False
                        # FA pool can retain stale refs still listed on another club.
                        _strip_player_from_all_org_lists(league, pick)
                        roster = list(_get(team, "roster", None) or [])
                        if not any(_player_id(p) == _player_id(pick) for p in roster):
                            roster.append(pick)
                        setattr(team, "roster", roster)
                        try:
                            fas.remove(pick)
                        except ValueError:
                            fas = [p for p in fas if _player_id(p) != _player_id(pick)]
                        setattr(league, "free_agents", fas)
                        _remove_from_unsigned_pools(league, pick)
                        sync_team_cap_fields(team, league)
                        moved = True
                        recalls.append({
                            "team_id": tid,
                            "player_id": _player_id(pick),
                            "source": "free_agent",
                            "need": need,
                        })
                        break
                except Exception:
                    moved = False

            if not moved:
                cap = summarize_team_roster_capacity(team)
                unresolved.append({
                    "team_id": tid,
                    "need": need,
                    "active": int(cap["nhl_count"]),
                    "composition": cap["composition"],
                })
                break

    # Safety: one NHL roster seat per player id across the league.
    seen: Dict[str, Any] = {}
    for team in team_list:
        roster = list(_get(team, "roster", None) or [])
        kept: List[Any] = []
        changed = False
        for p in roster:
            pid = _player_id(p)
            if pid and pid in seen:
                changed = True
                continue
            if pid:
                seen[pid] = team
            kept.append(p)
        if changed:
            setattr(team, "roster", kept)
            sync_team_cap_fields(team, league)

    return {
        "recalls": recalls,
        "recall_count": len(recalls),
        "unresolved": unresolved,
        "teams_filled": len({r["team_id"] for r in recalls if r.get("team_id")}),
    }


def _league_compliance_violations(session: Any) -> List[str]:
    """Clubs that would open the season illegal: over the cap, over 23, or short."""
    from services.roster_compliance import (
        ACTIVE_ROSTER_MIN,
        MIN_DEFENSE,
        MIN_FORWARDS,
        MIN_GOALIES,
        summarize_team_roster_capacity,
    )

    league = getattr(getattr(session, "sim", None), "league", None)
    out: List[str] = []
    for team in _get(league, "teams", None) or []:
        try:
            snap = get_team_cap_snapshot_full(team, league, session.sim)
            cap = summarize_team_roster_capacity(team)
            if (
                float(snap["usable_cap_space_m"]) < -0.01
                or len(_active_roster(team)) > 23
                or int(cap["nhl_count"]) < ACTIVE_ROSTER_MIN
                or int(cap["goalies"]) < MIN_GOALIES
                or int(cap["defense"]) < MIN_DEFENSE
                or int(cap["forwards"]) < MIN_FORWARDS
            ):
                out.append(str(_get(team, "team_id", "") or _get(team, "id", "")))
        except Exception:
            continue
    return out


def reach_cap_floor(session: Any, passes: int = 9) -> int:
    """Floor deals until no CPU club finds another one."""
    total = 0
    for _ in range(passes):
        try:
            n = int(run_cpu_cap_floor_pass(session, max_trades=6).get("count") or 0)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
            break
        total += n
        if not n:
            break
    return total


def run_cap_compliance_before_season(session: Any, *, allow_rebalance: bool = False) -> Dict[str, Any]:
    pipeline = run_cap_compliance_pipeline(session, include_buyouts=True)
    actions = []
    for key in ("exempt_sent_down", "buried", "waived", "claims", "cleared", "buyouts"):
        rows = pipeline.get(key) or []
        if rows:
            actions.append({"action": key, "count": len(rows)})
    fill = run_roster_fill_pass(session)
    if fill.get("recall_count"):
        actions.append({"action": "affiliate_recalls", "count": fill["recall_count"]})
    # Recalls add full cap hits after the cap pass ran, and waiver claims / cap
    # trades land players on clubs that were already trimmed. Repeat cap pass +
    # fill until every club is legal (23-man max, cap, position floors). A buried
    # contract only frees the bury relief (~$1.3M), so a club well over the cap
    # needs several passes.
    league = getattr(session.sim, "league", None)
    for _ in range(6):
        bad_ids = set(_league_compliance_violations(session))
        if not bad_ids:
            break
        bad = [
            t for t in (_get(league, "teams", None) or [])
            if str(_get(t, "team_id", "") or _get(t, "id", "")) in bad_ids
        ]
        run_cap_compliance_pipeline(session, include_buyouts=True, teams=bad, cap_casualty_trades=False)
        run_roster_fill_pass(session, teams=bad)
    try:
        opened = open_contract_slots(session)  # clubs opened the season with 51-52 contracts
        if opened:
            actions.append({"action": "contract_slots_opened", "count": opened})
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # The salary floor is part of being compliant on opening night. Only the weekly
    # in-season pass checked it, so a club could open $5M+ under.
    # One deal per club per pass; repeat while it still finds deals (three passes left
    # clubs that began $15M+ short opening the season under the floor).
    floor_total = reach_cap_floor(session)
    if floor_total:
        actions.append({"action": "cap_floor_absorb", "count": floor_total})
    if allow_rebalance:
        league = getattr(session.sim, "league", None)
        season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
        for team in _get(league, "teams", None) or []:
            snap = get_team_cap_snapshot_full(team, league, session.sim, season_year=season_year)
            if snap["usable_cap_space_m"] < -0.01:
                rebalance_team_cap_at_bootstrap(team, league, season_year, session.sim.rng)
                actions.append({"team_id": _get(team, "team_id", ""), "action": "bootstrap_trim"})
    return {"actions": actions, "pipeline": pipeline, "roster_fill": fill}



# ---------------------------------------------------------------------------
# Max contract + realistic fallback pricing when real (Spotrac) contracts can't be fetched

def _max_contract_m(league: Any, season_year: Optional[int] = None) -> float:
    """CBA max: 20% of the upper limit. Generated deals were reaching $21-25M."""
    try:
        from app.sim_engine.economy.cap_engine import nhl_upper_limit_millions

        sy = season_year if season_year is not None else _get(league, "season_year", None)
        return round(0.20 * float(nhl_upper_limit_millions(int(sy) if sy else None, league)), 3)
    except Exception:
        return 19.1


# OVR league percentile (0 = best) -> cap hit, shaped on the real 2025-26 NHL pay scale.
_REAL_PAY_CURVE = [(0.0, 13.5), (0.01, 12.0), (0.03, 10.5), (0.06, 9.0), (0.10, 7.75), (0.15, 6.6),
                   (0.22, 5.5), (0.30, 4.5), (0.40, 3.5), (0.50, 2.6), (0.60, 1.9), (0.70, 1.4),
                   (0.80, 1.05), (1.0, 0.8)]  # at a $95.5M cap; scaled with the cap


def _pay_from_percentile(pct: float) -> float:
    pct = max(0.0, min(1.0, float(pct)))
    for (p0, v0), (p1, v1) in zip(_REAL_PAY_CURVE, _REAL_PAY_CURVE[1:]):
        if pct <= p1:
            t = (pct - p0) / max(1e-9, p1 - p0)
            return v0 + (v1 - v0) * t
    return _REAL_PAY_CURVE[-1][1]


def _contract_source(player: Any) -> str:
    c = _get(player, "contract", None)
    return str((c.get("source") if isinstance(c, dict) else getattr(c, "source", "")) or getattr(player, "contract_source", "") or "").lower()


def _set_contract_aav(player: Any, aav: float) -> None:
    aav = round(float(aav), 3)
    c = _get(player, "contract", None)
    keys = ("aav_m", "cap_hit_m", "salary_m", "base_salary_m")
    if isinstance(c, dict):
        for k in keys:
            c[k] = aav
        hits = c.get("season_cap_hits")
        if isinstance(hits, list) and hits:
            c["season_cap_hits"] = [aav for _ in hits]
    elif c is not None:
        for k in keys:
            try:
                setattr(c, k, aav)
            except Exception:
                pass
    try:
        player.cap_hit_m = aav
        player.aav_m = aav
    except Exception:
        pass


def calibrate_estimated_contracts(league: Any, season_year: int, *, rng: Optional[random.Random] = None) -> Dict[str, Any]:
    """Re-price contracts that were estimated because the real contract couldn't be matched.

    The old estimate priced straight off OVR, capped at $13M: every star landed on $13.00M
    and whole rosters were jammed against the cap. This prices each estimated deal from the
    player's league OVR rank on the real NHL pay scale (age-adjusted), then trims any club
    that is still over the cap so it opens with a little room. Real, signed and ELC deals
    are never touched.
    """
    rng = rng or random.Random(f"calibrate|{season_year}")
    teams = list(_get(league, "teams", None) or [])
    skaters: List[Tuple[float, Any]] = []
    goalies: List[Tuple[float, Any]] = []
    for t in teams:
        for p in list(_get(t, "roster", None) or []):
            (goalies if _player_pos(p) == "G" else skaters).append((_player_ovr(p), p))
    if not skaters:
        return {"repriced": 0}
    max_m = _max_contract_m(league, season_year)
    cap_scale = max(0.8, min(1.6, (max_m / 0.20) / 95.5))
    repriced = 0
    for pool, scale in ((skaters, 1.0), (goalies, 0.92)):
        pool.sort(key=lambda x: -x[0])
        n = max(1, len(pool) - 1)
        for i, (ovr, p) in enumerate(pool):
            if _contract_source(p) != "estimated":
                continue
            c = _get(p, "contract", None)
            ctype = str((c.get("contract_type") if isinstance(c, dict) else getattr(c, "contract_type", "")) or "").upper()
            if ctype == "ELC":
                continue
            age = _player_age(p)
            aav = _pay_from_percentile(i / n) * scale * cap_scale
            if age <= 24 and i / n > 0.06:
                aav *= 0.82  # RFA / bridge years
            elif age >= 35:
                aav *= 0.72
            elif age >= 32:
                aav *= 0.9
            aav *= rng.uniform(0.92, 1.08)
            _set_contract_aav(p, max(LEAGUE_MINIMUM_AAV_M, min(max_m, aav)))
            repriced += 1
    trimmed = 0
    for t in teams:
        try:
            snap = get_team_cap_snapshot_full(t, league, None, season_year=season_year)
            upper = float(snap.get("upper_limit_m") or 0)
            total = float(snap.get("total_cap_hit_m") or 0)
        except Exception:
            continue
        room_target = rng.uniform(0.75, 5.5)
        excess = total - (upper - room_target)
        if upper <= 0 or excess <= 0:
            continue
        est = [p for p in list(_get(t, "roster", None) or []) + list(_get(t, "ahl_roster", None) or [])
               if _contract_source(p) == "estimated"]
        pool_m = sum(max(0.0, float(_get(p, "cap_hit_m", 0) or 0) - LEAGUE_MINIMUM_AAV_M) for p in est)
        if pool_m <= 0:
            continue
        k = max(0.0, 1.0 - excess / pool_m)
        for p in est:
            cur = float(_get(p, "cap_hit_m", 0) or 0)
            _set_contract_aav(p, LEAGUE_MINIMUM_AAV_M + max(0.0, cur - LEAGUE_MINIMUM_AAV_M) * k)
        trimmed += 1
        try:
            sync_team_cap_fields(t, league)
        except Exception:
            pass
    return {"repriced": repriced, "teams_trimmed": trimmed}
