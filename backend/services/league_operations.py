"""
League Operations — league-wide revenue, CBA, cap forecast, relocation risk.
Backend-driven payload for the League Operations screen and Franchise Pulse.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from services.franchise_session import FranchiseSession
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)

# Tunable revenue bases (millions USD, annual)
_MARKET_BASE_REVENUE_M = {
    "large": 248.0,
    "medium": 168.0,
    "small": 118.0,
}

_MARKET_EXPENSE_RATIO = {
    "large": 0.78,
    "medium": 0.82,
    "small": 0.86,
}

# NHL/NHLPA CBA extension (ratified July 2025): Sept 16 2026 – Sept 15 2030.
_CBA_KEY_RULES = [
    "50/50 Revenue",
    "Hard Cap",
    "Escrow",
    "7-Year Re-Sign",
    "6-Year UFA",
    "84 Games",
    "Playoff Cap",
    "20% Max Salary",
]
_CBA_REAL_START = 2026  # season the current extension began (Sept 16 2026)
_CBA_REAL_END = 2030  # expires Sept 15 2030
_CBA_FUTURE_TERM_YEARS = 4  # simulated successor agreements

# Franchise valuations (Sportico, Sept 2026, $B). Drives market tier + revenue base for
# real NHL clubs; the old tiers came from a "very rough" city list that rated Edmonton
# and Calgary as small markets.
_TEAM_VALUE_B = {
    "TOR": 4.8, "NYR": 4.15, "MTL": 3.8, "BOS": 3.31, "LAK": 3.3, "CHI": 3.24, "PHI": 3.15,
    "EDM": 3.11, "NJD": 2.72, "NYI": 2.7, "WSH": 2.67, "VGK": 2.41, "DET": 2.4, "CGY": 2.24,
    "CAR": 2.22, "TBL": 2.2, "COL": 2.18, "DAL": 2.17, "FLA": 2.15, "VAN": 2.05, "MIN": 1.97,
    "ANA": 1.92, "SEA": 1.9, "NSH": 1.85, "SJS": 1.78, "PIT": 1.75, "UTA": 1.71, "STL": 1.7,
    "OTT": 1.55, "BUF": 1.53, "WPG": 1.52, "CBJ": 1.5,
}
_TEAM_VALUE_AVG_B = sum(_TEAM_VALUE_B.values()) / len(_TEAM_VALUE_B)
#: League-average in-season revenue base at the 2026-27 cap; scales with the cap.
_REVENUE_BASE_AVG_M = 185.0
_REVENUE_CAP_ANCHOR_M = 104.0
#: Non-player operating costs as a share of revenue (arena, travel, staff, debt, ...).
_OTHER_COST_RATIO = {"large": 0.36, "medium": 0.38, "small": 0.40}
_FIXED_OPS_M = {"large": 50.0, "medium": 40.0, "small": 34.0}

_RULE_CHANGE_TEMPLATES = [
    ("Cap Smoothing", "owners", 0.58),
    ("Escrow Cut", "players", 0.64),
    ("Play-In Round", "fans", 0.52),
    ("Lottery Reform", "fans", 0.48),
    ("Contract Limits", "owners", 0.55),
    ("NTC Rules", "players", 0.44),
    ("LTIR Audit", "owners", 0.61),
    ("Tax Adjustment", "owners", 0.38),
    ("Revenue Sharing", "small_markets", 0.72),
    ("Buyout Rules", "players", 0.41),
]

_CAP_GAUGE_POSITION = {
    "Rare Drop": 8,
    "Cap Freeze": 26,
    "Flat Cap": 48,
    "Small Rise": 72,
    "Big Jump": 92,
}

_CAP_TAGS = {
    "Big Jump": ["Escrow Hit", "Markets Strong", "Small Teams Okay"],
    "Small Rise": ["Escrow Hit", "Markets Strong", "Small Teams Okay"],
    "Flat Cap": ["Small Teams Weak", "Flat Risk"],
    "Cap Freeze": ["Escrow Miss", "Flat Risk"],
    "Rare Drop": ["Cap Drop Risk", "Fan Freeze"],
}


def _revenue_status_label(profit: float, revenue: float, win_pct: float, relocation_risk: float) -> str:
    if profit >= 18:
        return "Surge"
    if profit >= 8:
        return "Profit"
    if profit >= 2:
        return "Thin"
    if profit >= -2:
        return "Flat"
    if relocation_risk >= 0.55 or profit < -10:
        return "Risk"
    if profit < -2:
        return "Loss"
    return "Flat"


def _revenue_yoy_delta(
    session: FranchiseSession,
    team_id: str,
    season_year: int,
    revenue: float,
    *,
    summer: bool = False,
) -> Dict[str, Any]:
    """Compare annual numbers against the last Board's recorded season."""
    governance = getattr(session, "league_governance", None) or {}
    history = governance.get("annual_revenue_history") or {}
    prior = None if summer else (history.get(str(season_year - 1)) or {}).get(str(team_id))
    if prior is None:
        return {"revenue_yoy_delta": None, "revenue_yoy_direction": None, "revenue_prior_m": None}
    delta = round(float(revenue) - float(prior), 1)
    return {
        "revenue_yoy_delta": delta,
        "revenue_yoy_direction": "up" if delta > 0 else "down" if delta < 0 else "flat",
        "revenue_prior_m": round(float(prior), 1),
    }


def _market_pressure_reason(team_row: Dict[str, Any], team: Any) -> str:
    att = _safe_float(team_row.get("attendance_rate", 0.7), 0.7)
    profit = _safe_float(team_row.get("profit", 0), 0)
    tier = str(team_row.get("market_tier", ""))
    arena = _team_arena_quality(team)
    fan = _safe_float(team_row.get("fan_sentiment", 55), 55)
    ownership = getattr(team, "ownership", None)
    patience = _safe_float(getattr(ownership, "patience", 0.55), 0.55) if ownership else 0.55

    if att < 0.52:
        return "Gate"
    if arena < 0.42:
        return "Arena"
    if profit < -4:
        return "Revenue"
    if tier == "Small":
        return "Small Market"
    if patience < 0.38:
        return "Owner"
    if fan < 42:
        return "Attendance"
    return "Stable"


def _relocation_reason_tag(team_row: Dict[str, Any], team: Any) -> str:
    pressure = _market_pressure_reason(team_row, team)
    mapping = {
        "Gate": "Gate",
        "Arena": "Arena",
        "Revenue": "Revenue",
        "Small Market": "Market",
        "Owner": "Owner",
        "Attendance": "Gate",
        "Lease": "Lease",
    }
    return mapping.get(pressure, "Stable")


def _build_cap_drivers(league_state: Dict[str, Any], cap: Dict[str, Any]) -> List[Dict[str, str]]:
    escrow = _safe_float(league_state.get("escrow_progress", 1.0), 1.0)
    health = _safe_float(league_state.get("revenue_health", 0.55), 0.55)
    small_be = _safe_float(league_state.get("small_market_break_even", 0.5), 0.5)
    losing = _safe_int(league_state.get("losing_teams_count", 0), 0)
    cba_p = _safe_float(league_state.get("cba_pressure", 0.3), 0.3)

    return [
        {"label": "Escrow", "sign": "+" if escrow >= 1.0 else "-"},
        {"label": "Revenue", "sign": "+" if health >= 0.55 else "-"},
        {"label": "Small Markets", "sign": "+" if small_be >= 0.65 else "-"},
        {"label": "Loss Teams", "sign": "+" if losing <= 10 else "-"},
        {"label": "CBA", "sign": "-" if cba_p >= 0.55 else "+"},
    ]


def _build_owner_mood(league_state: Dict[str, Any], cap: Dict[str, Any]) -> Dict[str, str]:
    pressure = _safe_float(league_state.get("cba_pressure", 0.3), 0.3)
    health = _safe_float(league_state.get("revenue_health", 0.55), 0.55)
    cap_type = str(cap.get("cap_change_type", ""))
    losing = _safe_int(league_state.get("losing_teams_count", 0), 0)

    if pressure >= 0.65:
        owners = "Hostile"
    elif pressure >= 0.45:
        owners = "Cautious"
    else:
        owners = "Calm"

    if "Drop" in cap_type or "Freeze" in cap_type:
        players = "Angry"
    elif "Jump" in cap_type:
        players = "Hungry"
    elif pressure >= 0.5:
        players = "Restless"
    else:
        players = "Stable"

    if health >= 0.65 and losing <= 8:
        fans = "Strong"
    elif health >= 0.5:
        fans = "Stable"
    elif health >= 0.4:
        fans = "Cool"
    else:
        fans = "Cold"

    if pressure >= 0.6 or losing >= 18:
        media = "Loud"
    elif pressure >= 0.4:
        media = "Watching"
    else:
        media = "Quiet"

    return {"owners": owners, "players": players, "fans": fans, "media": media}


def _build_league_pulse(league_state: Dict[str, Any], cap: Dict[str, Any], relocation: Dict[str, Any]) -> List[str]:
    pills: List[str] = []
    cap_type = str(cap.get("cap_change_type", ""))
    if "Jump" in cap_type or "Rise" in cap_type:
        pills.append("Cap Rising")
    elif "Drop" in cap_type:
        pills.append("Cap Falling")
    elif "Freeze" in cap_type or "Flat" in cap_type:
        pills.append("Cap Flat")

    pressure = _safe_float(league_state.get("cba_pressure", 0.3), 0.3)
    if pressure >= 0.55:
        pills.append("CBA Hot")
    else:
        pills.append("CBA Quiet")

    health = _safe_float(league_state.get("revenue_health", 0.55), 0.55)
    if health >= 0.6:
        pills.append("Revenue Strong")
    elif health >= 0.45:
        pills.append("Revenue Mixed")
    else:
        pills.append("Revenue Weak")

    losing = _safe_int(league_state.get("losing_teams_count", 0), 0)
    if losing >= 15:
        pills.append("Crisis Watch")
    else:
        pills.append("No Crisis")

    stability = str(relocation.get("league_stability", ""))
    if stability != "Stable":
        pills.append("Relocation Watch")
    else:
        pills.append("Markets Stable")

    return pills[:5]


def _league_health_label(revenue_health: float, losing_teams: int) -> str:
    if revenue_health >= 0.62 and losing_teams <= 6:
        return "Healthy League"
    if revenue_health >= 0.5 and losing_teams <= 12:
        return "Stable League"
    if revenue_health >= 0.4:
        return "Mixed League"
    return "Stressed League"


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return int(default)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _team_abbr_for_value(team: Any) -> str:
    try:
        from services.franchise_sim import _franchise_team_abbrev  # noqa: WPS433

        v = str(_franchise_team_abbrev(team) or "").upper()
        if v:
            return v
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    for key in ("abbreviation", "abbr", "abbrev"):
        v = str(getattr(team, key, "") or "").upper()
        if v:
            return v
    return ""


def _team_value_b(team: Any) -> Optional[float]:
    return _TEAM_VALUE_B.get(_team_abbr_for_value(team))


def _gov(session: FranchiseSession, key: str, default: float = 0.0) -> float:
    """Board of Governors modifier (league_governance) — 0 when no rule touches it."""
    try:
        from services.league_governance import gov_mod  # noqa: WPS433

        return float(gov_mod(session, key, default))
    except Exception:
        return float(default)


def _governance_value_b(session: FranchiseSession, team_id: str) -> Optional[float]:
    try:
        from services.league_governance import team_value_b  # noqa: WPS433

        return team_value_b(session, team_id)
    except Exception:
        return None


def _value_and_avg(session: FranchiseSession, team: Any, team_id: str) -> Tuple[Optional[float], float]:
    """Franchise value ($B) and league average. Live values (they move every offseason
    and with relocation/expansion) win over the Sept 2026 Sportico snapshot."""
    gv = _governance_value_b(session, team_id)
    if gv is not None:
        try:
            from services.league_governance import league_average_value  # noqa: WPS433

            return gv, float(league_average_value(session))
        except Exception:
            return gv, _TEAM_VALUE_AVG_B
    return _team_value_b(team), _TEAM_VALUE_AVG_B


def _team_market_tier_live(session: FranchiseSession, team: Any, team_id: str) -> Tuple[str, str]:
    val, avg = _value_and_avg(session, team, team_id)
    if val is None:
        return _team_market_tier(team)
    if val >= avg * 1.18:
        tier = ("large", "Large")
    elif val <= avg * 0.72:
        tier = ("small", "Small")
    else:
        tier = ("medium", "Mid")
    _sync_team_market_size(team, tier[0])
    return tier


def _sync_team_market_size(team: Any, tier_key: str) -> None:
    """One market size everywhere. The team's own profile came from a hard-coded city
    list (Edmonton "small", the Islanders "large") while revenue used this value-based
    tier, so free agency, trades and the board disagreed for six clubs."""
    market = getattr(team, "market", None)
    if market is not None and getattr(market, "market_size", None) != tier_key:
        try:
            market.market_size = tier_key
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)


def _cap_index(session: FranchiseSession) -> float:
    """Revenue scales with the cap (the cap is set from revenue under the 50/50 split)."""
    try:
        from services.franchise_sim import ensure_session_nhl_salary_cap  # noqa: WPS433

        return max(0.5, float(ensure_session_nhl_salary_cap(session)) / _REVENUE_CAP_ANCHOR_M)
    except Exception:
        return 1.0


def _team_market_tier(team: Any) -> Tuple[str, str]:
    val = _team_value_b(team)
    if val is not None:
        if val >= 3.0:
            return "large", "Large"
        if val <= 1.8:
            return "small", "Small"
        return "medium", "Mid"
    market = getattr(team, "market", None)
    raw = str(getattr(market, "market_size", "") or getattr(team, "market_size", "") or "medium").lower()
    if raw in ("large", "big", "major"):
        return "large", "Large"
    if raw in ("small", "minor"):
        return "small", "Small"
    return "medium", "Mid"


def _team_player_ovr(player: Any) -> float:
    for key in ("overall", "ovr", "rating"):
        v = getattr(player, key, None)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    try:
        from app.sim_engine.engine import _franchise_player_ovr99  # noqa: WPS433

        return float(_franchise_player_ovr99(player))
    except Exception:
        return 75.0


def _player_display_name(player: Any) -> str:
    for key in ("name", "full_name", "player_name"):
        v = getattr(player, key, None)
        if v:
            return str(v)
    first = str(getattr(player, "first_name", "") or getattr(player, "firstName", "") or "")
    last = str(getattr(player, "last_name", "") or getattr(player, "lastName", "") or "")
    combined = f"{first} {last}".strip()
    return combined or "Unknown"


# Nations whose diaspora / national pride creates outsized NHL market interest
# ("Yao Ming effect") when a player from that country joins a club.
_GLOBAL_DRAW_NATIONS = frozenset(
    {
        "china",
        "chinese",
        "chn",
        "japan",
        "japanese",
        "jpn",
        "south korea",
        "korea",
        "republic of korea",
        "korean",
        "kor",
        "india",
        "indian",
        "ind",
        "nigeria",
        "nigerian",
        "nga",
        "kenya",
        "kenyan",
        "ken",
        "philippines",
        "filipino",
        "phl",
        "mexico",
        "mexican",
        "mex",
        "brazil",
        "brazilian",
        "bra",
        "argentina",
        "argentinian",
        "arg",
        "south africa",
        "zaf",
        "rsa",
        "ghana",
        "gha",
        "jamaica",
        "jam",
        "vietnam",
        "vnm",
        "indonesia",
        "idn",
        "pakistan",
        "pak",
        "egypt",
        "egy",
        "morocco",
        "mar",
        "colombia",
        "col",
        "peru",
        "per",
        "chile",
        "chl",
        "thailand",
        "tha",
        "taiwan",
        "twn",
        "hong kong",
        "hkg",
    }
)


def _player_birth_country(player: Any) -> str:
    ident = getattr(player, "identity", None)
    for src in (
        getattr(ident, "birth_country", None) if ident is not None else None,
        getattr(ident, "nationality", None) if ident is not None else None,
        getattr(player, "nationality", None),
        getattr(player, "birth_country", None),
        getattr(player, "birthCountry", None),
        getattr(player, "country", None),
    ):
        if src:
            return str(src).strip()
    return ""


def _is_global_draw_nation(country: str) -> bool:
    raw = str(country or "").strip().lower()
    if not raw:
        return False
    if raw in _GLOBAL_DRAW_NATIONS:
        return True
    # Match compound labels ("China / Hong Kong", "South Korea")
    return any(token in raw for token in ("china", "japan", "korea", "nigeria", "india", "philippines", "mexico", "brazil"))


def calculate_global_draw_revenue_boost(team: Any) -> Dict[str, Any]:
    """Yao Ming effect — rare-nation pride markets explode jersey / TV / gate demand.

    Even a mid-tier NHL regular from China, Japan, Korea, Nigeria, etc. moves the
    needle; stars create franchise-altering revenue spikes.
    """
    draws: List[Dict[str, Any]] = []
    for p in list(getattr(team, "roster", None) or []):
        if getattr(p, "retired", False):
            continue
        country = _player_birth_country(p)
        if not _is_global_draw_nation(country):
            continue
        ovr = _team_player_ovr(p)
        if ovr < 68.0:
            continue
        # Base: growing hockey markets pay up once a countryman reaches the NHL.
        raw = max(0.0, (ovr - 66.0) * 1.65)
        if ovr >= 88:
            raw *= 1.55
        elif ovr >= 82:
            raw *= 1.28
        elif ovr >= 76:
            raw *= 1.12
        # A regular from a huge non-hockey country pulls a national audience
        # (China, India, the Philippines, Mexico, Brazil, Nigeria).
        nation = str(country or "").strip().lower()
        pop = 1.0
        for token, mult in (
            ("china", 1.55),
            ("india", 1.50),
            ("philipp", 1.42),
            ("filipino", 1.42),
            ("mexico", 1.38),
            ("brazil", 1.32),
            ("nigeria", 1.35),
            ("indonesia", 1.28),
            ("pakistan", 1.24),
        ):
            if token in nation:
                pop = mult
                break
        raw *= pop
        draws.append(
            {
                "name": _player_display_name(p),
                "country": country,
                "ovr": round(ovr, 1),
                "raw": raw,
            }
        )

    if not draws:
        return {
            "global_draw_revenue_boost": 0.0,
            "global_draw_players": [],
            "global_draw_tags": [],
            "global_draw_channels": {},
        }

    draws.sort(key=lambda d: d["raw"], reverse=True)
    decay = (1.0, 0.55, 0.32, 0.2)
    total_raw = 0.0
    for i, row in enumerate(draws):
        total_raw += row["raw"] * (decay[i] if i < len(decay) else decay[-1])

    # Channel mix leans jersey + international TV — classic Yao profile.
    jersey = total_raw * 0.38
    national_tv = total_raw * 0.28
    sponsors = total_raw * 0.18
    tickets = total_raw * 0.10
    marketability = total_raw * 0.06
    total = round(jersey + national_tv + sponsors + tickets + marketability, 1)

    tags = ["Global Draw"]
    if draws[0]["ovr"] >= 88 or total >= 28.0:
        tags.append("Yao Effect")

    return {
        "global_draw_revenue_boost": total,
        "global_draw_players": [
            {"name": d["name"], "country": d["country"], "ovr": d["ovr"]} for d in draws[:4]
        ],
        "global_draw_tags": tags[:2],
        "global_draw_channels": {
            "jersey_sales": round(jersey, 1),
            "national_games": round(national_tv, 1),
            "sponsorships": round(sponsors, 1),
            "ticket_demand": round(tickets, 1),
            "marketability": round(marketability, 1),
        },
    }


def _team_star_metrics(team: Any) -> Dict[str, Any]:
    roster = list(getattr(team, "roster", None) or [])
    elite_95: List[float] = []
    strong_92: List[float] = []
    mild_88: List[float] = []
    top_ovr = 0.0
    top_name = ""
    for p in roster:
        if getattr(p, "retired", False):
            continue
        ovr = _team_player_ovr(p)
        if ovr > top_ovr:
            top_ovr = ovr
            top_name = _player_display_name(p)
        if ovr >= 95:
            elite_95.append(ovr)
        elif ovr >= 92:
            strong_92.append(ovr)
        elif ovr >= 88:
            mild_88.append(ovr)
    star_power = round(
        len(elite_95) * 1.0
        + len(strong_92) * 0.55
        + len(mild_88) * 0.22
        + max(0.0, (top_ovr - 88) * 0.04),
        2,
    )
    return {
        "elite_95": elite_95,
        "strong_92": strong_92,
        "mild_88": mild_88,
        "superstar_count": len(elite_95),
        "stars_95": len(elite_95),
        "stars_90": len(strong_92) + len(elite_95),
        "star_power": star_power,
        "top_ovr": top_ovr,
        "top_player_overall": round(top_ovr, 1),
        "top_player_name": top_name,
    }


def _diminishing_stack(values: List[float], base_per: float, decay: Tuple[float, ...]) -> float:
    total = 0.0
    for i, ovr in enumerate(sorted(values, reverse=True)):
        tier_mult = decay[i] if i < len(decay) else decay[-1]
        ovr_bonus = max(0.0, (ovr - 88) * 0.08)
        total += (base_per + ovr_bonus) * tier_mult
    return total


def _fan_star_multiplier(fan_sentiment: float) -> float:
    if fan_sentiment >= 68:
        return 1.18
    if fan_sentiment >= 55:
        return 1.0
    if fan_sentiment >= 42:
        return 0.72
    if fan_sentiment >= 35:
        return 0.48
    return 0.32


def _market_star_multiplier(tier_key: str) -> float:
    return {"small": 1.48, "medium": 1.0, "large": 0.68}.get(tier_key, 1.0)


def calculate_superstar_revenue_boost(
    stars: Dict[str, Any],
    tier_key: str,
    fan_sentiment: float,
    win_pct: float,
    *,
    in_playoffs: bool = False,
) -> Dict[str, Any]:
    """Jersey / gate / TV / sponsor / fan / marketability / playoff hype — backend only."""
    elite = list(stars.get("elite_95") or [])
    strong = list(stars.get("strong_92") or [])
    mild = list(stars.get("mild_88") or [])

    raw = 0.0
    raw += _diminishing_stack(elite, 22.0, (1.0, 0.62, 0.38, 0.25))
    raw += _diminishing_stack(strong, 10.5, (1.0, 0.58, 0.35))
    raw += _diminishing_stack(mild, 4.2, (1.0, 0.5, 0.3))

    if raw <= 0:
        return {
            "superstar_revenue_boost": 0.0,
            "superstar_tags": [],
            "superstar_channels": {},
        }

    market_mult = _market_star_multiplier(tier_key)
    fan_mult = _fan_star_multiplier(fan_sentiment)
    perf_mult = 0.92 + win_pct * 0.16
    playoff_mult = 1.12 if in_playoffs else 1.0

    jersey = raw * 0.28 * market_mult * fan_mult
    tickets = raw * 0.24 * market_mult * (0.85 + win_pct * 0.3) * fan_mult
    national_tv = raw * 0.16 * (1.1 if stars.get("superstar_count", 0) >= 1 else 0.6)
    sponsors = raw * 0.18 * market_mult * fan_mult * perf_mult
    fan_interest = raw * 0.08 * fan_mult
    marketability = raw * 0.04 * market_mult
    playoff_hype = raw * 0.02 * playoff_mult * (1.0 + win_pct * 0.5)

    total = round(
        (jersey + tickets + national_tv + sponsors + fan_interest + marketability + playoff_hype)
        * perf_mult,
        1,
    )

    tags: List[str] = []
    if stars.get("superstar_count", 0) >= 2:
        tags.append("Superstar")
    elif stars.get("superstar_count", 0) >= 1 or stars.get("top_ovr", 0) >= 95:
        tags.append("Star Boost")
    if jersey >= tickets and jersey >= sponsors:
        tags.append("Jersey Spike")
    elif national_tv >= tickets:
        tags.append("TV Draw")
    elif tickets >= sponsors:
        tags.append("Star Boost")
    else:
        tags.append("Jersey Spike")

    # Dedupe while preserving order, max 2 for UI
    seen: set = set()
    unique_tags: List[str] = []
    for tag in tags:
        if tag not in seen:
            seen.add(tag)
            unique_tags.append(tag)

    return {
        "superstar_revenue_boost": total,
        "superstar_tags": unique_tags[:2],
        "superstar_channels": {
            "jersey_sales": round(jersey, 1),
            "ticket_demand": round(tickets, 1),
            "national_games": round(national_tv, 1),
            "sponsorships": round(sponsors, 1),
            "fan_interest": round(fan_interest, 1),
            "marketability": round(marketability, 1),
            "playoff_hype": round(playoff_hype, 1),
        },
    }


def _team_win_pct(session: FranchiseSession, team_id: str) -> float:
    rec = None
    if session.standings:
        rec = session.standings.records.get(team_id)
    if rec is not None:
        gp = int(getattr(rec, "gp", 0) or 0)
        # Neutral sample when the season hasn't started — using max(1, gp) made
        # 0-0 clubs read as 0% and 3-0 clubs as 100%, which inflated camp revenue.
        if gp <= 0:
            return 0.5
        w = int(getattr(rec, "wins", 0) or getattr(rec, "w", 0) or 0)
        return _clamp(w / gp, 0.0, 1.0)
    return 0.5


def _season_ticket_summer_revenue_m(tier_key: str) -> float:
    """Camp / summer baseline from season tickets — ~$80–110M before the gate opens."""
    return {
        "large": 108.0,
        "medium": 94.0,
        "small": 82.0,
    }.get(tier_key, 94.0)


def _team_fan_sentiment(session: FranchiseSession, team_id: str) -> float:
    try:
        from services.franchise_sim import _ensure_team_fan_profile  # noqa: WPS433

        profile = _ensure_team_fan_profile(session, team_id)
        return _clamp(_safe_float(profile.get("fan_confidence", 55.0), 55.0), 0.0, 100.0)
    except Exception:
        return 55.0


def _team_trade_heat(session: FranchiseSession, team_id: str) -> float:
    try:
        from services.franchise_sim import _ensure_team_fan_profile  # noqa: WPS433

        profile = _ensure_team_fan_profile(session, team_id)
        return _clamp(_safe_float(profile.get("recent_trade_heat", 0.0), 0.0), 0.0, 100.0)
    except Exception:
        return 0.0


def _team_arena_quality(team: Any) -> float:
    state = getattr(team, "state", None)
    if state is not None:
        fh = getattr(state, "financial_health", None)
        if fh is not None:
            return _clamp(_safe_float(fh, 0.5), 0.2, 1.0)
    rep = getattr(team, "reputation", None)
    if rep is not None:
        lr = getattr(rep, "league_reputation", 0.5)
        return _clamp(0.45 + _safe_float(lr, 0.5) * 0.35, 0.35, 0.95)
    return 0.55


def _playoff_revenue_bonus(session: FranchiseSession, team_id: str) -> float:
    uid = str(session.user_team_id or "")
    phase = str(getattr(session, "phase", "") or "").lower()
    bonus = 0.0
    if phase in ("playoffs", "postseason", "post_cup"):
        bonus += 6.0
    champ = str(getattr(session, "champion_id", "") or getattr(session, "stanley_cup_winner", "") or "")
    if champ and champ == team_id:
        bonus += 22.0
    elif phase == "post_cup" and team_id == uid:
        bonus += 4.0
    return bonus


def calculate_team_revenue(
    session: FranchiseSession,
    team: Any,
    team_id: str,
    *,
    is_user: bool = False,
    annual: bool = False,
) -> Dict[str, Any]:
    """Club revenue/profit row. ``annual=True`` always returns the full-season model
    (the summer "season tickets only" book is a partial-year number; using it for
    decisions — bonus eligibility, budgets, votes — made every club look poor)."""
    from services.franchise_sim import _display_team, _franchise_team_abbrev  # noqa: WPS433

    tier_key, tier_label = _team_market_tier_live(session, team, team_id)
    val_b, val_avg = _value_and_avg(session, team, team_id)
    if val_b is not None:
        base = _REVENUE_BASE_AVG_M * (val_b / max(0.1, val_avg)) ** 0.65
    else:
        base = _MARKET_BASE_REVENUE_M[tier_key]
    base *= _cap_index(session)
    win_pct = _team_win_pct(session, team_id)
    fan_sent = _clamp(_team_fan_sentiment(session, team_id) + _gov(session, "fan"), 0.0, 100.0)
    trade_heat = _team_trade_heat(session, team_id)
    stars = _team_star_metrics(team)
    arena = _team_arena_quality(team)

    phase = str(getattr(session, "phase", "") or "").lower()
    global_draw = calculate_global_draw_revenue_boost(team)
    global_draw_m = _safe_float(global_draw.get("global_draw_revenue_boost", 0), 0.0)

    # Board of Governors revenue levers (all 0 until a rule passes).
    rev_mult = 1.0 + _gov(session, "rev_all") / 100.0
    if tier_key == "small":
        rev_mult += _gov(session, "rev_small") / 100.0
    elif tier_key == "large":
        rev_mult += _gov(session, "rev_large") / 100.0

    # Camp / summer: season-ticket book, not the full in-season gate.
    if phase in ("preseason", "offseason") and not annual:
        summer = _season_ticket_summer_revenue_m(tier_key) * _cap_index(session)
        fan_adj = 0.92 + (fan_sent / 100.0) * 0.14
        revenue = summer * fan_adj * rev_mult
        revenue += stars.get("star_power", 0) * 1.5
        # International interest still lifts summer merch / deposits.
        revenue += global_draw_m * 0.62
        if is_user and fan_sent < 40:
            revenue *= 0.94
        expense_ratio = _MARKET_EXPENSE_RATIO[tier_key]
        payroll_m = _safe_float(getattr(team, "payroll_m", 0) or 0)
        if payroll_m <= 0:
            try:
                from services.franchise_sim import _team_nhl_payroll_m  # noqa: WPS433

                payroll_m = _team_nhl_payroll_m(team)
            except Exception:
                payroll_m = summer * 0.55
        expenses = revenue * expense_ratio + payroll_m * 0.06
        summer_fines_m = 0.0
        try:
            from app.sim_engine.franchise.storyline_engine import team_league_fines_m  # noqa: WPS433

            summer_fines_m = float(team_league_fines_m(session, str(team_id), int(getattr(session, "season_calendar_year", 0) or 0)) or 0.0)
        except Exception:
            summer_fines_m = 0.0
        expenses += summer_fines_m
        profit = revenue - expenses
        summer_tags = ["Season Tickets", "Summer Books"]
        if summer_fines_m > 0:
            summer_tags.insert(0, "League Fine")
        for tag in list(global_draw.get("global_draw_tags") or []):
            if tag not in summer_tags:
                summer_tags.insert(0, tag)
        relocation_risk = calculate_relocation_risk(team, revenue, profit, fan_sent, win_pct, tier_key)
        revenue_status = _revenue_status_label(profit, revenue, win_pct, relocation_risk)
        sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
        yoy = _revenue_yoy_delta(session, team_id, sy, revenue, summer=True)
        abbr = _franchise_team_abbrev(team) if team is not None else ""
        name = _display_team(team) if team is not None else team_id
        row = {
            "id": str(team_id),
            "team_id": str(team_id),
            "name": name,
            "team_name": name,
            "abbreviation": abbr,
            "abbr": abbr,
            "logo": abbr,
            "market_size": tier_key,
            "market_tier": tier_label,
            "market_tier_key": tier_key,
            "revenue": round(revenue, 1),
            "revenue_m": round(revenue, 1),
            "expenses": round(expenses, 1),
            "league_fines_m": round(summer_fines_m, 2),
            "profit": round(profit, 1),
            "win_pct": round(win_pct, 3),
            "fan_sentiment": round(fan_sent, 1),
            "trade_heat": round(trade_heat, 1),
            "arena_quality": round(arena, 3),
            "attendance_rate": round(
                _clamp(0.70 + (fan_sent / 100.0) * 0.18 + min(0.08, global_draw_m * 0.002), 0.55, 0.98),
                3,
            ),
            "star_power": stars.get("star_power", 0),
            "superstar_count": stars.get("superstar_count", 0),
            "top_player_overall": stars.get("top_player_overall", 0),
            "top_player_name": stars.get("top_player_name", ""),
            "superstar_revenue_boost": 0.0,
            "superstar_tags": [],
            "global_draw_revenue_boost": round(global_draw_m * 0.62, 1),
            "global_draw_players": list(global_draw.get("global_draw_players") or []),
            "global_draw_tags": list(global_draw.get("global_draw_tags") or []),
            "playoff_revenue": 0.0,
            "relocation_risk": round(relocation_risk, 3),
            "relocation_risk_label": _relocation_label(relocation_risk),
            "revenue_status": revenue_status,
            "reason_tags": summer_tags[:2],
            "revenue_yoy_delta": yoy["revenue_yoy_delta"],
            "revenue_yoy_direction": yoy["revenue_yoy_direction"],
            "revenue_prior_m": yoy.get("revenue_prior_m"),
            "conduct_revenue_modifier": 1.0,
            "is_user": bool(is_user),
            "revenue_profile": "summer_season_tickets",
        }
        row["market_pressure"] = _market_pressure_reason(row, team)
        return row

    perf_mult = 0.82 + win_pct * 0.38
    fan_mult = 0.70 + (fan_sent / 100.0) * 0.45
    arena_mult = 0.92 + arena * 0.14

    in_playoffs = phase in ("playoffs", "postseason", "post_cup")
    star_boost = calculate_superstar_revenue_boost(
        stars,
        tier_key,
        fan_sent,
        win_pct,
        in_playoffs=in_playoffs,
    )
    superstar_m = _safe_float(star_boost.get("superstar_revenue_boost", 0), 0.0)
    superstar_m *= max(0.0, 1.0 + _gov(session, "star_rev") / 100.0)

    sy_rev = int(getattr(session, "season_calendar_year", 2025) or 2025)
    spike_m, spike_rows, honey_m, fee_m = 0.0, [], 0.0, 0.0
    try:
        from services.league_governance import fee_share_m, honeymoon_m, star_spike_m  # noqa: WPS433

        spike_m, spike_rows = star_spike_m(session, team_id, sy_rev)
        honey_m = honeymoon_m(session, team_id, sy_rev)
        fee_m = fee_share_m(session, sy_rev)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    playoff_m = _playoff_revenue_bonus(session, team_id) * max(0.0, 1.0 + _gov(session, "playoff_rev") / 100.0)
    revenue = base * perf_mult * fan_mult * arena_mult * rev_mult
    revenue += superstar_m
    revenue += global_draw_m
    revenue += playoff_m
    revenue += spike_m + honey_m + fee_m
    # Sponsor disputes, TV deals, fan protests, arena fights (drama_events market ledger).
    market_ev_m, market_ev_tag = 0.0, ""
    try:
        from services.drama_events import market_event_revenue_m  # noqa: WPS433

        market_ev_m, market_ev_tag = market_event_revenue_m(session, str(team_id), sy_rev)
        revenue += market_ev_m
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    conduct_rev_mult = 1.0
    try:
        from app.sim_engine.franchise.conduct_incidents import get_team_revenue_modifier  # noqa: WPS433

        conduct_rev_mult = float(get_team_revenue_modifier(session, team_id) or 1.0)
        revenue *= conduct_rev_mult
    except Exception:
        conduct_rev_mult = 1.0

    club_gate = 1.0
    try:
        look = getattr(team, "_club_look", None) or {}
        club_gate = float(look.get("gate_mult") or 1.0)
        if club_gate != 1.0:
            revenue *= club_gate
    except (TypeError, ValueError):
        club_gate = 1.0
    # Jersey and merch book (services.legacy_hall.jersey_sales): the look, the letters and
    # the stories. Revenue moves by what this club sells beyond an average club's merch.
    jersey: Dict[str, Any] = {}
    jersey_m = jersey_delta_m = 0.0
    try:
        from services.legacy_hall import jersey_sales  # noqa: WPS433

        jersey = jersey_sales(session, str(team_id))
        jersey_m = float(jersey.get("total_m") or 0.0)
        jersey_delta_m = float(jersey.get("revenue_delta_m") or 0.0)
        revenue += jersey_delta_m
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    # The building (services.legacy_hall.arena_report): sponsor boards, suites, plaza, events, upkeep.
    arena_rep: Dict[str, Any] = {}
    arena_delta_m = 0.0
    try:
        from services.legacy_hall import arena_report, current_identity  # noqa: WPS433

        arena_rep = arena_report(session, str(team_id), current_identity(session, str(team_id)))
        arena_delta_m = float(arena_rep.get("revenue_delta_m") or 0.0)
        revenue += arena_delta_m
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    transcendent_draw = False
    try:
        from app.sim_engine.progression.transcendent_gravity import GATE_MULT, roster_has_transcendent

        if roster_has_transcendent(getattr(team, "roster", None)):
            revenue *= GATE_MULT
            transcendent_draw = True
    except Exception:
        transcendent_draw = False

    if is_user and trade_heat >= 55:
        revenue *= 1.0 - _clamp((trade_heat - 50) / 120.0, 0.0, 0.22)
    if is_user and fan_sent < 35:
        revenue *= 0.88
    elif is_user and fan_sent < 45:
        revenue *= 0.94

    payroll_m = 0.0
    try:
        from services.franchise_sim import _team_nhl_payroll_m  # noqa: WPS433

        payroll_m = float(_team_nhl_payroll_m(team))
    except Exception:
        payroll_m = _safe_float(getattr(team, "payroll_m", 0) or 0)
    if payroll_m <= 0:
        payroll_m = base * 0.55
    # Player payroll is the largest cost (~half of revenue league-wide). It used to be
    # counted at 8%, so spending to the cap barely moved profit and every club made money.
    # Costs: payroll + fixed operations (arena, travel, staff) + variable costs, with the
    # league's revenue sharing taking from the richest clubs and topping up the poorest.
    # A flat 36-40% of revenue on top of payroll meant every club, even a small market
    # with a cap-level payroll, turned a profit.
    ci = _cap_index(session)
    variable_ratio = max(0.02, 0.24 + _gov(session, "opex") / 100.0)
    fixed_ops = _FIXED_OPS_M[tier_key] * ci
    share_out = max(0.0, revenue - 220.0 * ci) * 0.18
    share_in = max(0.0, 170.0 * ci - revenue) * 0.25
    expenses = payroll_m + fixed_ops + revenue * variable_ratio + share_out - share_in
    # Signing bonuses are paid in cash on top of cap-hit payroll (ELCs, UFA bonus deals).
    bonus_cash_m = 0.0
    try:
        _sb = (getattr(session, "signing_bonus_cash", None) or {}).get(str(int(getattr(session, "season_calendar_year", 0) or 0))) or {}
        bonus_cash_m = float((_sb.get(str(team_id)) or {}).get("total_m") or 0.0)
    except Exception:
        bonus_cash_m = 0.0
    expenses += bonus_cash_m
    # League fines from storyline sanctions are a cash cost for the season issued.
    league_fines_m = 0.0
    try:
        from app.sim_engine.franchise.storyline_engine import team_league_fines_m  # noqa: WPS433

        league_fines_m = float(team_league_fines_m(session, str(team_id), int(getattr(session, "season_calendar_year", 0) or 0)) or 0.0)
    except Exception:
        league_fines_m = 0.0
    expenses += league_fines_m
    if is_user:  # ticket prices and special nights the GM chose (services/box_office.py)
        _box = getattr(session, "box_office", None) or {}
        if str(_box.get("for")) == str(team_id) and _box.get("season") == int(getattr(session, "season_calendar_year", 0) or 0):
            revenue += float(_box.get("extra") or 0.0)
    profit = revenue - expenses
    attendance_rate = _clamp(
        0.55
        + win_pct * 0.25
        + (fan_sent / 100.0) * 0.22
        + stars["star_power"] * 0.03
        + min(0.10, global_draw_m * 0.0025),
        0.35,
        0.99,
    )
    if club_gate != 1.0:
        attendance_rate = _clamp(attendance_rate + (club_gate - 1.0) * 0.45, 0.35, 0.99)
    if transcendent_draw:
        attendance_rate = _clamp(attendance_rate + 0.06, 0.35, 0.99)
    if jersey.get("attendance_bump"):
        attendance_rate = _clamp(attendance_rate + float(jersey.get("attendance_bump") or 0.0), 0.35, 0.99)

    superstar_tags = list(star_boost.get("superstar_tags") or [])
    reason_tags: List[str] = list(global_draw.get("global_draw_tags") or []) + list(superstar_tags)
    if spike_m > 0:
        reason_tags.insert(0, "Star Spike")
    if honey_m > 0:
        reason_tags.insert(0, "New Market")
    if fee_m > 0:
        reason_tags.append("Expansion Fee")
    if tier_key == "large":
        reason_tags.append("Big Market")
    if win_pct >= 0.58:
        reason_tags.append("Playoff Cash")
    if win_pct < 0.42:
        reason_tags.append("Weak Gate")
    if fan_sent < 40:
        reason_tags.append("Fan Freeze")
    if transcendent_draw:
        reason_tags.append("The league shows up")
    if club_gate >= 1.02 or jersey_delta_m >= 2.0:
        reason_tags.append("Jersey sales")
    elif club_gate <= 0.97 or jersey_delta_m <= -1.5:
        reason_tags.append("Cold merch")
    if is_user and trade_heat >= 60:
        reason_tags.append("Boycott Risk")
    if profit < 0:
        reason_tags.append("Small Loss")
    elif profit > base * 0.15:
        reason_tags.append("Merch Spike")
    if arena < 0.45:
        reason_tags.append("Arena Drag")
    if conduct_rev_mult < 0.97:
        reason_tags.append("Conduct Fallout")
    if league_fines_m > 0:
        reason_tags.append("League Fine")
    if market_ev_tag and abs(market_ev_m) >= 0.5:
        reason_tags.insert(0, market_ev_tag)

    # Max 2 chips — superstar tags first, then strongest other signals
    deduped: List[str] = []
    seen_tags: set = set()
    for tag in reason_tags:
        if tag not in seen_tags:
            seen_tags.add(tag)
            deduped.append(tag)
    reason_tags = deduped[:2]

    market_reloc = 0.0
    try:
        from services.drama_events import market_event_relocation  # noqa: WPS433

        market_reloc = market_event_relocation(session, str(team_id), sy_rev)
    except Exception:
        market_reloc = 0.0
    relocation_risk = _clamp(
        calculate_relocation_risk(team, revenue, profit, fan_sent, win_pct, tier_key) + _gov(session, "relocation_ease") + market_reloc,
        0.05,
        0.95,
    )
    revenue_status = _revenue_status_label(profit, revenue, win_pct, relocation_risk)
    sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
    yoy = _revenue_yoy_delta(session, team_id, sy, revenue)

    abbr = _franchise_team_abbrev(team)
    name = _display_team(team)

    row: Dict[str, Any] = {
        "id": str(team_id),
        "team_id": str(team_id),
        "name": name,
        "team_name": name,
        "abbreviation": abbr,
        "abbr": abbr,
        "logo": abbr,
        "market_size": tier_key,
        "market_tier": tier_label,
        "market_tier_key": tier_key,
        "revenue": round(revenue, 1),
        "revenue_m": round(revenue, 1),
        "expenses": round(expenses, 1),
        "signing_bonus_cash_m": round(bonus_cash_m, 2),
        "league_fines_m": round(league_fines_m, 2),
        "profit": round(profit, 1),
        "attendance_rate": round(attendance_rate, 3),
        "fan_sentiment": round(fan_sent, 1),
        "star_power": stars["star_power"],
        "superstar_count": stars["superstar_count"],
        "top_player_overall": stars["top_player_overall"],
        "top_player_name": stars["top_player_name"],
        "superstar_revenue_boost": superstar_m,
        "superstar_tags": superstar_tags,
        "global_draw_revenue_boost": round(global_draw_m, 1),
        "global_draw_players": list(global_draw.get("global_draw_players") or []),
        "global_draw_tags": list(global_draw.get("global_draw_tags") or []),
        "playoff_revenue": round(_playoff_revenue_bonus(session, team_id), 1),
        "relocation_risk": round(relocation_risk, 3),
        "relocation_risk_label": _relocation_label(relocation_risk),
        "revenue_status": revenue_status,
        "reason_tags": reason_tags,
        "trade_heat": round(trade_heat, 1),
        "revenue_yoy_delta": yoy["revenue_yoy_delta"],
        "revenue_yoy_direction": yoy["revenue_yoy_direction"],
        "revenue_prior_m": yoy.get("revenue_prior_m"),
        "conduct_revenue_modifier": round(conduct_rev_mult, 3),
        "is_user": bool(is_user),
        "revenue_profile": "in_season",
        "payroll_m": round(payroll_m, 1),
        "franchise_value_b": round(val_b, 2) if val_b is not None else None,
        "star_spike_m": round(spike_m, 1),
        "star_spike_players": [r.get("player") for r in spike_rows][:3],
        "relocation_honeymoon_m": round(honey_m, 1),
        "expansion_fee_m": round(fee_m, 1),
        "win_pct": round(win_pct, 3),
        "arena_quality": round(arena, 3),
        "jersey_sales_m": round(jersey_m, 1),
        "jersey_brand_delta_m": round(jersey_delta_m, 2),
        "jersey_grade": ((jersey.get("rating") or {}).get("grade") if jersey else None),
        "jersey_score": ((jersey.get("rating") or {}).get("score") if jersey else None),
        "jersey_top_seller": (((jersey.get("top_sellers") or [{}])[0] or {}).get("name") if jersey.get("top_sellers") else None),
        "arena_business_delta_m": round(arena_delta_m, 2),
        "arena_scores": (arena_rep.get("scores") if arena_rep else None),
    }
    row["market_pressure"] = _market_pressure_reason(row, team)
    return row


def calculate_relocation_risk(
    team: Any,
    revenue: float,
    profit: float,
    fan_sentiment: float,
    win_pct: float,
    market_tier: str,
) -> float:
    risk = 0.12
    if market_tier == "small":
        risk += 0.18
    elif market_tier == "medium":
        risk += 0.08

    if profit < -8:
        risk += 0.22
    elif profit < 0:
        risk += 0.10

    if fan_sentiment < 40:
        risk += 0.12
    elif fan_sentiment < 50:
        risk += 0.05

    if win_pct < 0.38:
        risk += 0.10

    ownership = getattr(team, "ownership", None)
    if ownership is not None:
        patience = _safe_float(getattr(ownership, "patience", 0.55), 0.55)
        risk += (0.65 - patience) * 0.15

    arena = _team_arena_quality(team)
    if arena < 0.42:
        risk += 0.14

    return _clamp(risk, 0.05, 0.95)


def _relocation_label(risk: float) -> str:
    if risk >= 0.62:
        return "High"
    if risk >= 0.38:
        return "Med"
    return "Low"


def _apply_revenue_sharing(session: FranchiseSession, team_rows: List[Dict[str, Any]]) -> None:
    """Board-voted revenue sharing: ``revenue_share`` points of large-market revenue
    move to small markets (negative = the pool shrinks back toward large markets)."""
    pts = _gov(session, "revenue_share")
    if abs(pts) < 1e-6:
        return
    large = [r for r in team_rows if r.get("market_tier_key") == "large"]
    small = [r for r in team_rows if r.get("market_tier_key") == "small"]
    if not large or not small:
        return
    pool = sum(_safe_float(r.get("revenue")) for r in large) * pts / 100.0
    per_large = pool / len(large)
    per_small = pool / len(small)
    for r, delta in [(r, -per_large) for r in large] + [(r, per_small) for r in small]:
        r["revenue"] = round(_safe_float(r.get("revenue")) + delta, 1)
        r["revenue_m"] = r["revenue"]
        r["profit"] = round(_safe_float(r.get("profit")) + delta, 1)
        r["revenue_sharing_m"] = round(delta, 1)
        team = session.team_by_id.get(str(r["id"]))
        risk = _clamp(calculate_relocation_risk(
            team, r["revenue"], r["profit"], r["fan_sentiment"], r["win_pct"], r["market_tier_key"],
        ) + _gov(session, "relocation_ease"), 0.05, 0.95)
        r["relocation_risk"] = round(risk, 3)
        r["relocation_risk_label"] = _relocation_label(risk)
        r["revenue_status"] = _revenue_status_label(r["profit"], r["revenue"], r["win_pct"], risk)
        r["market_pressure"] = _market_pressure_reason(r, team)
        if delta > 0 and "Revenue Sharing" not in (r.get("reason_tags") or []):
            r["reason_tags"] = (["Revenue Sharing"] + list(r.get("reason_tags") or []))[:2]


def calculate_league_revenue(teams: List[Dict[str, Any]]) -> float:
    return round(sum(_safe_float(t.get("revenue", 0)) for t in teams), 1)


def calculate_escrow_progress(
    league_revenue: float,
    league_health: float,
    session: Optional[FranchiseSession] = None,
) -> Dict[str, float]:
    """Track a lightweight escrow ledger on the session; formula remains the target."""
    target = round(league_revenue * 0.115, 1)
    collected_formula = round(target * _clamp(0.82 + league_health * 0.28, 0.65, 1.12), 1)

    ledger: Dict[str, Any] = {}
    if session is not None:
        raw = getattr(session, "escrow_ledger", None)
        if isinstance(raw, dict):
            ledger = raw
        else:
            ledger = {}
            try:
                session.escrow_ledger = ledger
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        sy = str(int(getattr(session, "season_calendar_year", 2025) or 2025))
        season_row = ledger.get(sy)
        if not isinstance(season_row, dict):
            season_row = {
                "target_m": target,
                "collected_m": collected_formula,
                "entries": [],
            }
            ledger[sy] = season_row
        else:
            # Deterministic: the old 65/35 blend ran on every payload rebuild, so escrow
            # depended on how often the screen was opened, and the preseason→regular
            # revenue jump dragged it to ~72% for two months (a false "Cap Freeze").
            season_row["target_m"] = target
            season_row["collected_m"] = collected_formula
            entries = season_row.get("entries")
            if not isinstance(entries, list):
                entries = []
                season_row["entries"] = entries
            day = int(getattr(session, "calendar_cursor", 0) or 0)
            if len(entries) < 48 and (not entries or int(entries[-1].get("day", -1)) != day):
                entries.append(
                    {
                        "day": int(getattr(session, "calendar_cursor", 0) or 0),
                        "collected_m": season_row["collected_m"],
                        "target_m": target,
                    }
                )
        collected = round(_safe_float(season_row.get("collected_m"), collected_formula), 1)
    else:
        collected = collected_formula

    progress = collected / max(target, 1.0)
    return {
        "escrow_target": target,
        "escrow_collected": collected,
        "escrow_progress": round(progress, 3),
        "escrow_ledger_active": bool(session is not None),
    }


def _cap_type_for_pct(pct: float) -> str:
    if pct <= -0.003:
        return "Rare Drop"
    if pct < 0.003:
        return "Cap Freeze"
    if pct < 0.02:
        return "Flat Cap"
    if pct < 0.06:
        return "Small Rise"
    return "Big Jump"


def _model_cap_growth(league_state: Dict[str, Any]) -> float:
    """Revenue-model growth for seasons with no announced range (fraction per season)."""
    escrow = _safe_float(league_state.get("escrow_progress", 1.0), 1.0)
    losing = _safe_int(league_state.get("losing_teams_count", 0), 0)
    health = _safe_float(league_state.get("revenue_health", 0.6), 0.6)
    cba = _safe_float(league_state.get("cba_pressure", 0.3), 0.3)
    g = 0.04 + (health - 0.65) * 0.10 + _clamp(escrow - 1.0, -0.1, 0.1) * 0.15 - max(0, losing - 10) / 32.0 * 0.05
    if cba >= 0.72:
        g *= 0.65
    # Cap era: largest single-season jump is ~12% (2028-29 est.); declines are rare and small.
    return _clamp(g, -0.025, 0.08)


def _known_cap(session: FranchiseSession, year: int) -> Optional[float]:
    """Announced range or a cap already set for that season at rollover."""
    from app.sim_engine.economy.cap_engine import NHL_UPPER_LIMIT_BY_SEASON_START  # noqa: WPS433

    league = getattr(getattr(session, "sim", None), "league", None)
    sched = getattr(league, "cap_schedule_m", None) if league is not None else None
    if isinstance(sched, dict):
        for k, v in sched.items():
            try:
                if int(k) == int(year):
                    return float(v)
            except (TypeError, ValueError):
                continue
    if int(year) in NHL_UPPER_LIMIT_BY_SEASON_START:
        return float(NHL_UPPER_LIMIT_BY_SEASON_START[int(year)])
    return None


def calculate_salary_cap_projection(
    session: FranchiseSession,
    league_state: Dict[str, Any],
    team_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Next season's cap: the announced range when one exists (2027-28 $113.5M,
    2028-29 est. $127.5M), otherwise the revenue model. The old version ignored the
    announced ranges and keyed a "Cap Freeze" off a drifting escrow number."""
    from services.franchise_sim import ensure_session_nhl_salary_cap  # noqa: WPS433

    current_cap = float(ensure_session_nhl_salary_cap(session))
    sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
    known = _known_cap(session, sy + 1)
    growth = _model_cap_growth(league_state) + _gov(session, "cap_growth") / 100.0
    # F11: ~30-factor cap growth model (revenue, markets, TV deal, economy...) with
    # an explanation per factor. The old one-line formula is the fallback.
    growth_model: Dict[str, Any] = {}
    try:
        from services.cap_growth_model import compute_cap_growth  # noqa: WPS433

        growth_model = compute_cap_growth(
            session, league_state, team_rows, gov_growth_pts=_gov(session, "cap_growth"),
        )
        growth = float(growth_model.get("growth", growth))
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    board_adjust = 0.0
    try:
        from services.league_governance import pending_cap_adjust  # noqa: WPS433

        board_adjust = float(pending_cap_adjust(session))
    except Exception:
        board_adjust = 0.0
    if known is not None:
        projected = round(known, 2)
        from app.sim_engine.economy.cap_engine import NHL_UPPER_LIMIT_BY_SEASON_START  # noqa: WPS433

        league_obj = getattr(getattr(session, "sim", None), "league", None)
        sched = getattr(league_obj, "cap_schedule_m", None) if league_obj is not None else None
        already_set = isinstance(sched, dict) and any(str(k) == str(sy + 1) for k in sched)
        if already_set:
            source = "set"
        elif (sy + 1) in NHL_UPPER_LIMIT_BY_SEASON_START:
            source = "announced" if (sy + 1) <= 2027 else "league_estimate"
        else:
            source = "set"
        # Board cap-growth rules move an announced / estimated figure too (they were
        # ignored for every season that had a published number). A cap already set
        # at rollover stays fixed.
        gov_growth = _gov(session, "cap_growth") / 100.0
        if gov_growth and not already_set:
            projected = round(round(projected * (1.0 + gov_growth) * 2.0) / 2.0, 2)
    else:
        projected = round(round(current_cap * (1.0 + growth) * 2.0) / 2.0, 2)
        source = "model"
    if board_adjust:
        projected = round(round((projected + board_adjust) * 2.0) / 2.0, 2)
    if source in ("set", "announced") and projected != known:
        source = "board_adjusted"
    cap_change = round(projected - current_cap, 2)
    pct = cap_change / current_cap if current_cap > 0 else 0.0
    cap_change_type = _cap_type_for_pct(pct)

    return {
        "salary_cap": round(current_cap, 2),
        "projected_salary_cap": projected,
        "cap_change": cap_change,
        "cap_change_pct": round(pct * 100.0, 1),
        "cap_change_type": cap_change_type,
        "cap_projection_source": source,
        "board_cap_adjust_m": round(board_adjust, 2),
        "model_growth_pct": round(growth * 100.0, 1),
        "cap_growth_model": growth_model,
        "cap_tags": _CAP_TAGS.get(cap_change_type, ["Flat Risk"]),
        "cap_gauge_position": _CAP_GAUGE_POSITION.get(cap_change_type, 48),
    }


def build_cap_forecast_series(session: FranchiseSession, cap: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Use the same next-season cap as the headline, then extend the model."""
    sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
    growth = _safe_float(cap.get("model_growth_pct"), 4.5) / 100.0
    league = getattr(getattr(session, "sim", None), "league", None)
    schedule = getattr(league, "cap_schedule_m", None) or {}
    set_years = {str(year) for year in schedule}
    series: List[Dict[str, Any]] = []
    value = cap["salary_cap"]
    for i in range(5):
        year = sy + i
        if i == 0:
            source = "current"
        elif i == 1:
            value = cap["projected_salary_cap"]
            source = cap.get("cap_projection_source") or "model"
        else:
            known = _known_cap(session, year)
            if known is None:
                value = round(value * (1.0 + growth) * 2.0) / 2.0
                source = "extrapolated"
            else:
                value = known
                if str(year) in set_years:
                    source = "set"
                else:
                    source = "announced" if year <= 2027 else "league_estimate"
        series.append({
            "year": year,
            "season": f"{year}-{year + 1}",
            "label": f"{year}–{str(year + 1)[-2:]}",
            "cap": round(float(value), 2),
            "salary_cap": round(float(value), 2),
            "source": source,
        })
    return series


def calculate_cba_pressure(league_state: Dict[str, Any]) -> float:
    losing = _safe_int(league_state.get("losing_teams_count", 0), 0)
    health = _safe_float(league_state.get("revenue_health", 0.55), 0.55)
    escrow = _safe_float(league_state.get("escrow_progress", 1.0), 1.0)
    pressure = 0.25 + (losing / 32.0) * 0.35 + (1.0 - health) * 0.25
    if escrow < 0.95:
        pressure += 0.08
    return round(_clamp(pressure, 0.1, 0.95), 3)


def _cba_term(sy: int) -> Tuple[int, int]:
    """(start season, expiry year). Real extension 2026-2030, then simulated 4-year deals."""
    if sy < _CBA_REAL_END:
        return _CBA_REAL_START if sy >= _CBA_REAL_START else 2020, _CBA_REAL_END if sy >= _CBA_REAL_START else _CBA_REAL_START
    k = (sy - _CBA_REAL_END) // _CBA_FUTURE_TERM_YEARS
    start = _CBA_REAL_END + k * _CBA_FUTURE_TERM_YEARS
    return start, start + _CBA_FUTURE_TERM_YEARS


def _build_cba_block(session: FranchiseSession, pressure: float) -> Dict[str, Any]:
    sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
    start_year, end_year = _cba_term(sy)
    years_remaining = max(0, end_year - sy)
    bargaining_deadline = f"{end_year}-09-15"

    if pressure >= 0.72:
        pressure_level = "High"
    elif pressure >= 0.48:
        pressure_level = "Med"
    else:
        pressure_level = "Low"

    # Lockout risk only exists while the agreement is near expiry; labour peace is
    # locked in until then. Scaled by owner/player pressure.
    if years_remaining >= 3:
        lockout_risk = 0.0
    else:
        window = {2: 0.35, 1: 0.7, 0: 1.0}.get(years_remaining, 1.0)
        lockout_risk = round(_clamp((pressure - 0.30) * 1.6, 0.0, 0.9) * window, 3)
    lockout_label = "None" if lockout_risk < 0.05 else ("Low" if lockout_risk < 0.25 else ("Med" if lockout_risk < 0.5 else "High"))

    return {
        "current_agreement": f"CBA {start_year}-{end_year}",
        "start_year": start_year,
        "end_year": end_year,
        "bargaining_deadline": bargaining_deadline,
        "expiry_date": bargaining_deadline,
        "years_remaining": years_remaining,
        "pressure_level": pressure_level,
        "pressure": round(pressure, 3),
        "lockout_risk": lockout_risk,
        "lockout_risk_label": lockout_label,
        "key_rules": list(_CBA_KEY_RULES),
        "potential_changes": _build_rule_changes(pressure, session),
        "display_only": True,
        "interactive": False,
        "brief": (
            f"CBA runs through Sept 15 {end_year}. Lockout risk {lockout_label.lower()}. "
            "Negotiation items are pressure estimates. They do not change cap rules, LTIR, lottery, or contract limits in-sim."
        ),
    }


def _build_rule_changes(pressure: float, session: FranchiseSession) -> List[Dict[str, Any]]:
    int(getattr(session, "season_calendar_year", 2025) or 2025)
    out: List[Dict[str, Any]] = []
    for name, faction, base_support in _RULE_CHANGE_TEMPLATES:
        support = base_support + (pressure - 0.5) * 0.12
        if faction == "small_markets":
            support += 0.06
        support = _clamp(support, 0.18, 0.88)
        owner_support = _clamp(support + (0.08 if "Cap" in name or "Tax" in name else -0.04), 0.1, 0.95)
        player_support = _clamp(1.0 - owner_support + 0.15, 0.1, 0.95)
        fan_reaction = _clamp(0.42 + support * 0.35, 0.2, 0.9)
        likelihood = support * 0.85
        if likelihood >= 0.62:
            status = "Likely"
        elif likelihood >= 0.48:
            status = "Open"
        else:
            status = "Long"
        out.append(
            {
                "name": name,
                "support_pct": round(support * 100),
                "owner_support": round(owner_support * 100),
                "player_support": round(player_support * 100),
                "fan_reaction": round(fan_reaction * 100),
                "likelihood": round(likelihood * 100),
                "status": status,
                "label": f"{name} | {round(support * 100)}% | {status}",
            }
        )
    return out[:8]


def _fan_sentiment_label(score: float) -> str:
    if score >= 68:
        return "Hot"
    if score >= 55:
        return "Warm"
    if score >= 42:
        return "Cool"
    return "Cold"


def _build_user_impact(user_row: Dict[str, Any], cap_change: float, league_revenue: float) -> Dict[str, Any]:
    fan_sent = _safe_float(user_row.get("fan_sentiment", 55), 55)
    trade_heat = _safe_float(user_row.get("trade_heat", 0), 0)
    boycott_risk = "High" if fan_sent < 38 or trade_heat >= 65 else ("Med" if fan_sent < 48 or trade_heat >= 45 else "Low")
    cap_share = (_safe_float(user_row.get("revenue", 0)) / max(league_revenue, 1.0)) * cap_change
    backlash = "Heavy" if trade_heat >= 60 else ("Light" if trade_heat >= 35 else "None")

    superstar_m = _safe_float(user_row.get("superstar_revenue_boost", 0), 0)
    superstar_tags = list(user_row.get("superstar_tags") or [])
    impact_tags = list(superstar_tags) if superstar_tags else list(user_row.get("reason_tags") or [])
    superstar_impact_label = ""
    if superstar_m >= 1.0:
        if user_row.get("superstar_count", 0) >= 2:
            superstar_impact_label = "Superstar Boost"
        else:
            superstar_impact_label = f"Star Pull +${round(superstar_m):.0f}M"

    return {
        "revenue": user_row.get("revenue", 0),
        "fan_sentiment": fan_sent,
        "fan_label": _fan_sentiment_label(fan_sent),
        "boycott_risk": boycott_risk,
        "trade_backlash": backlash,
        "cap_contribution_m": round(cap_share, 2),
        "market_health": user_row.get("revenue_status", "Even"),
        "reason_tags": impact_tags[:2],
        "superstar_revenue_boost": superstar_m,
        "superstar_impact_label": superstar_impact_label,
        "top_player_name": user_row.get("top_player_name", ""),
        "top_player_overall": user_row.get("top_player_overall", 0),
    }


def build_franchise_pulse(session: FranchiseSession, ops: Dict[str, Any]) -> Dict[str, Any]:
    user = dict(ops.get("user_team") or {})
    cap = dict(ops.get("cap") or {})
    return {
        "revenue_m": user.get("revenue", 0),
        "revenue_label": f"${_safe_float(user.get('revenue', 0)):.0f}M",
        "fan_spending": user.get("fan_label") or _fan_sentiment_label(_safe_float(user.get("fan_sentiment", 55))),
        "fan_sentiment": user.get("fan_sentiment", 55),
        "fan_rating": user.get("fan_rating", user.get("fan_sentiment", 55)),
        "fan_rank": user.get("fan_rank"),
        "fan_rank_of": user.get("fan_rank_of"),
        "fan_label": user.get("fan_label") or _fan_sentiment_label(_safe_float(user.get("fan_sentiment", 55))),
        "boycott_risk": user.get("boycott_risk", "Low"),
        "cap_contribution_m": user.get("cap_contribution_m", 0),
        "cap_pull_label": f"{user.get('cap_contribution_m', 0):+.1f}M",
        "market_health": user.get("market_health", "Even"),
        "cap_change_type": cap.get("cap_change_type", "Flat Cap"),
    }


def _league_ops_cache_key(session: FranchiseSession) -> tuple:
    return (
        int(getattr(session, "_stats_revision", 0) or 0),
        int(getattr(session, "season_calendar_year", 0) or 0),
        int(getattr(session, "calendar_cursor", 0) or 0),
        str(getattr(session, "phase", "") or ""),
        str(session.user_team_id or ""),
    )


def invalidate_league_ops_cache(session: FranchiseSession) -> None:
    session._cached_league_operations = None
    session._cached_league_operations_key = None


def get_cached_league_operations_payload(session: FranchiseSession) -> Dict[str, Any]:
    """Reuse league-ops until stats/day/phase identity changes — identical math, less waste."""
    key = _league_ops_cache_key(session)
    cached = getattr(session, "_cached_league_operations", None)
    cached_key = getattr(session, "_cached_league_operations_key", None)
    if isinstance(cached, dict) and cached and cached_key == key:
        return cached
    payload = build_league_operations_payload(session)
    session._cached_league_operations = payload
    session._cached_league_operations_key = key
    return payload


def slim_league_operations_for_state(ops: Dict[str, Any]) -> Dict[str, Any]:
    """Lean /state only needs pulse scalars + user row — full 32-team table is on /league-operations."""
    if not isinstance(ops, dict):
        return {}
    out = {k: v for k, v in ops.items() if k != "teams"}
    # Keep a tiny user-only teams stub so older UI that indexes teams[0] still works.
    user = ops.get("user_team")
    if isinstance(user, dict):
        out["teams"] = [user]
    else:
        out["teams"] = []
    out["_slim"] = True
    return out


def build_league_operations_payload(session: FranchiseSession) -> Dict[str, Any]:
    from services.perf_profiler import span

    with span("league_ops.build"):
        return _build_league_operations_payload_impl(session)


def _build_league_operations_payload_impl(session: FranchiseSession) -> Dict[str, Any]:
    from services.league_governance import RELOCATION_MIN_RISK
    from services.franchise_sim import (  # noqa: WPS433
        _sync_session_phase_from_calendar,
        ensure_session_nhl_salary_cap,
    )

    try:
        _sync_session_phase_from_calendar(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    ensure_session_nhl_salary_cap(session)

    uid = str(session.user_team_id or "")
    sy = int(getattr(session, "season_calendar_year", 2025) or 2025)
    season_label = f"{sy}–{sy + 1}"

    team_rows: List[Dict[str, Any]] = []
    for tid, team in (session.team_by_id or {}).items():
        if team is None:
            continue
        # Full-season book + revenue sharing — same profit sign the Board uses for votes.
        row = calculate_team_revenue(session, team, str(tid), is_user=(str(tid) == uid), annual=True)
        team_rows.append(row)

    _apply_revenue_sharing(session, team_rows)
    team_rows.sort(key=lambda r: -_safe_float(r.get("revenue", 0)))

    max_rev = max((_safe_float(t.get("revenue", 0)) for t in team_rows), default=1.0)
    max_profit = max((abs(_safe_float(t.get("profit", 0))) for t in team_rows), default=1.0)
    for i, row in enumerate(team_rows):
        row.update(_revenue_yoy_delta(session, row["id"], sy, row["revenue"]))
        row["rank"] = i + 1
        row["revenue_bar_pct"] = round(_safe_float(row.get("revenue", 0)) / max(max_rev, 1.0) * 100, 1)
        prof = _safe_float(row.get("profit", 0))
        row["profit_bar_pct"] = round(abs(prof) / max(max_profit, 1.0) * 100, 1)
        row["profit_positive"] = prof >= 0
        row["losing_money"] = prof < 0
        row["fan_heat_pct"] = round(_safe_float(row.get("fan_sentiment", 55)), 1)
        row["relocation_bar_pct"] = round(_safe_float(row.get("relocation_risk", 0)) * 100, 1)
    # Fan rating (0-100 fan sentiment) and where it sits league-wide (1 = hottest base).
    fan_vals = sorted((round(_safe_float(r.get("fan_sentiment", 55), 55), 1) for r in team_rows), reverse=True)
    for row in team_rows:
        fan_val = _safe_float(row.get("fan_sentiment", 55), 55)
        row["fan_rating"] = round(fan_val, 1)
        # Competition ranking: tied ratings share a rank (1 + clubs strictly above).
        row["fan_rank"] = 1 + sum(1 for v in fan_vals if v > row["fan_rating"])
        row["fan_rank_of"] = len(team_rows)
        row["fan_label"] = _fan_sentiment_label(fan_val)

    league_revenue = calculate_league_revenue(team_rows)
    total_superstar_boost = round(sum(_safe_float(t.get("superstar_revenue_boost", 0)) for t in team_rows), 1)
    large_rev = sum(_safe_float(t["revenue"]) for t in team_rows if t.get("market_tier") == "Large")
    small_teams = [t for t in team_rows if t.get("market_tier") == "Small"]
    small_profitable = sum(1 for t in small_teams if _safe_float(t.get("profit", 0)) >= 0)
    small_market_break_even = small_profitable / max(len(small_teams), 1)
    # Keep the cap and CBA models calibrated against material losses.
    losing_teams = sum(1 for t in team_rows if _safe_float(t.get("profit", 0)) < -2)
    avg_fan = sum(_safe_float(t.get("fan_sentiment", 55)) for t in team_rows) / max(len(team_rows), 1)
    revenue_health = _clamp(
        # Per-team revenue benchmark scales with the cap so a rising cap (which lifts
        # revenue) doesn't read as ever-improving "health" and feed back into the cap.
        0.35 + (league_revenue / max(len(team_rows) * 175.0 * _cap_index(session), 1)) * 0.35 + (avg_fan / 100.0) * 0.2 - (losing_teams / 32.0) * 0.25,
        0.15,
        0.95,
    )
    superstar_share = total_superstar_boost / max(league_revenue, 1.0)
    if superstar_share >= 0.035:
        revenue_health = _clamp(revenue_health + min(0.06, superstar_share * 0.45), 0.15, 0.95)

    league_state = {
        "league_revenue": league_revenue,
        "total_superstar_revenue_boost": total_superstar_boost,
        "superstar_revenue_share": round(superstar_share, 4),
        "losing_teams_count": losing_teams,
        "small_market_break_even": round(small_market_break_even, 3),
        "revenue_health": round(revenue_health, 3),
    }
    escrow = calculate_escrow_progress(league_revenue, revenue_health, session=session)
    league_state.update(escrow)
    league_state["cba_pressure"] = calculate_cba_pressure(league_state)

    cap = calculate_salary_cap_projection(session, league_state, team_rows)
    cap_forecast = build_cap_forecast_series(session, cap)
    cba = _build_cba_block(session, league_state["cba_pressure"])

    def _team_id(t: Dict[str, Any]) -> str:
        return str(t.get("id") or t.get("team_id") or "")

    def _team_abbr(t: Dict[str, Any]) -> str:
        return str(t.get("abbreviation") or t.get("abbr") or "")

    watchlist = sorted(team_rows, key=lambda r: -_safe_float(r.get("relocation_risk", 0)))[:5]
    relocation = {
        "review_threshold": RELOCATION_MIN_RISK,
        "watchlist": [
            {
                "id": _team_id(t),
                "abbreviation": _team_abbr(t),
                "risk": t.get("relocation_risk_label", "Low"),
                "risk_score": t.get("relocation_risk", 0),
                "risk_bar_pct": t.get("relocation_bar_pct", 0),
                "reason": _relocation_reason_tag(t, session.team_by_id.get(_team_id(t))),
                "pressure": t.get("market_pressure", "Stable"),
                "label": f"{_team_abbr(t)} | {t.get('relocation_risk_label', 'Low')} | {t.get('market_pressure', 'Stable')}",
            }
            for t in watchlist
            if _team_id(t)
        ],
        "highest_risk_team": _team_abbr(watchlist[0]) if watchlist else "",
        "league_stability": "Stable" if revenue_health >= 0.55 and losing_teams <= 12 else ("Shaky" if losing_teams <= 20 else "Weak"),
    }

    cap_drivers = _build_cap_drivers(league_state, cap)
    owner_mood = _build_owner_mood(league_state, cap)
    league_pulse = _build_league_pulse(league_state, cap, relocation)
    health_label = _league_health_label(revenue_health, losing_teams)

    user_row = next((t for t in team_rows if str(t.get("id")) == uid), {})
    user_impact = _build_user_impact(user_row, _safe_float(cap.get("cap_change", 0)), league_revenue)
    user_team = {**user_row, **user_impact} if user_row else {}

    rule_changes = cba.get("potential_changes") or []

    suspension_list: List[Dict[str, Any]] = []
    try:
        from app.sim_engine.franchise.conduct_incidents import list_league_suspensions  # noqa: WPS433

        suspension_list = list_league_suspensions(session, team_by_id=session.team_by_id)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)

    return {
        "season": season_label,
        "current_year": sy,
        "salary_cap": cap["salary_cap"],
        "projected_salary_cap": cap["projected_salary_cap"],
        "cap_change": cap["cap_change"],
        "cap_change_type": cap["cap_change_type"],
        "cap_tags": cap.get("cap_tags", []),
        "cap_forecast": cap_forecast,
        "cap_forecast_note": "Estimates are point values based on the league schedule or simulated revenue growth.",
        "league_revenue": league_revenue,
        "league_average_revenue": round(league_revenue / len(team_rows), 1) if team_rows else None,
        "league_profit": round(sum(t["profit"] for t in team_rows), 1),
        "teams_count": len(team_rows),
        "financial_period": "Season-wide estimates after revenue sharing",
        "escrow_target": escrow["escrow_target"],
        "escrow_collected": escrow["escrow_collected"],
        "escrow_progress": escrow["escrow_progress"],
        "escrow_ledger_active": escrow.get("escrow_ledger_active", False),
        "large_market_revenue": round(large_rev, 1),
        "small_market_break_even": round(small_market_break_even, 3),
        "small_market_gap": round(max(0.0, 0.75 - small_market_break_even), 3),
        "losing_teams_count": sum(t["losing_money"] for t in team_rows),
        "revenue_health": round(revenue_health, 3),
        "cba": cba,
        "relocation": relocation,
        "teams": team_rows,
        "user_team": user_team,
        "rule_changes": rule_changes,
        "cap": cap,
        "cap_drivers": cap_drivers,
        "cap_gauge_position": cap.get("cap_gauge_position", 48),
        "owner_mood": owner_mood,
        "league_pulse": league_pulse,
        "league_health_label": health_label,
        "league_revenue_b": round(league_revenue / 1000.0, 2),
        "total_superstar_revenue_boost": total_superstar_boost,
        "phase": str(getattr(session, "phase", "") or ""),
        "suspension_list": suspension_list,
    }
