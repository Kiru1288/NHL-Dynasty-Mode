"""
Staggered free-agency decision market.

Players do not all sign on one wave. Each FA tracks offers, patience, urgency,
peer signings, and a decision state that evolves day-by-day as the user sims
calendar time or advances the FA market.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional

from services.contract_economy import LEAGUE_MINIMUM_AAV_M, active_roster_scope, _cpu_negotiate_offer, _player_age, _player_id, _player_name, _player_ovr, _position_bucket, compute_fair_aav, cpu_signing_blocked, evaluate_team_position_needs, generate_contract_terms, score_free_agent_fit, sign_player_to_team, sync_all_team_cap_fields
import logging as _logging_swallow
_swallowed_log = _logging_swallow.getLogger(__name__)


# Decision states shown in UI / storylines
STATE_AWAITING = "awaiting_offers"
STATE_EVALUATING = "evaluating_offers"
STATE_GAUGING = "gauging_market"
STATE_WAITING_PEERS = "waiting_on_peers"
STATE_HOLDING = "holding_out"
STATE_LEANING = "leaning_to_sign"
STATE_SIGNED = "signed"

# Parity: one club can't vacuum up the whole top of the market in one summer.
STAR_FA_OVR = 85.0
STAR_FA_CAP_PER_TEAM = 1
STAR_FA_CAP_RICH = 2  # clubs with a truly huge war chest may land a second


#: Roster size CPU clubs keep room to reach while they bid in free agency.
ROSTER_FILL_TARGET = 21


from app.sim_engine.progression.career_year import club_term, club_worth  # noqa: E402


def _live_entry_ovr(entry: Dict[str, Any]) -> float:
    """Overall at bid time, from the player, not the number stored on day one."""
    player = entry.get("player_ref") if isinstance(entry, dict) else None
    if player is not None:
        try:
            return float(_player_ovr(player))
        except (TypeError, ValueError):
            pass
    try:
        return float(entry.get("overall") or 0)
    except (TypeError, ValueError):
        return 0.0


def _team_star_fa_count(book: Dict[str, Any], tid: str) -> int:
    n = 0
    for e in (book.get("entries") or {}).values():
        if not isinstance(e, dict) or e.get("state") != STATE_SIGNED:
            continue
        if str(e.get("signed_team_id") or "") != str(tid):
            continue
        if float(e.get("overall") or 0) >= STAR_FA_OVR:
            n += 1
    return n


def _team_at_star_cap(book: Dict[str, Any], tid: str, spendable_m: float) -> bool:
    cap = STAR_FA_CAP_RICH if float(spendable_m or 0) >= 30.0 else STAR_FA_CAP_PER_TEAM
    return _team_star_fa_count(book, tid) >= cap


def _worst_regular_at(team: Any, pos: str) -> Optional[float]:
    """OVR of the weakest NHL-roster player at this position group (forwards pooled)."""
    fwd = {"C", "LW", "RW", "F"}
    group = fwd if pos in fwd else {pos}
    ovrs = [
        float(_player_ovr(p))
        for p in list(_get(team, "roster", None) or [])
        if _position_bucket(p) in group
    ]
    if not ovrs:
        return None
    return min(ovrs)


def _is_value_buy(team: Any, player: Any, *, days_on_market: int, ask_m: float, fair_m: float) -> bool:
    """A clearly better player than the club's weakest regular, sitting unsigned and
    asking below fair value — real GMs scoop these up and send the depth guy down."""
    if days_on_market < 2:
        return False
    pos = _position_bucket(player)
    ovr = float(_player_ovr(player))
    if ovr < 74:
        return False
    worst = _worst_regular_at(team, pos)
    # Goalies: only a clear upgrade on the current backup (he'd be swapped, not stacked).
    margin = 4.0 if pos == "G" else 2.5
    if worst is None or ovr < worst + margin:
        return False
    return float(ask_m or 0) <= float(fair_m or 0) * 1.02 + 0.05


def _rng_unit(seed: str) -> float:
    h = hashlib.md5(seed.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _tier_for_ovr(ovr: float) -> str:
    if ovr >= 88:
        return "star"
    if ovr >= 82:
        return "high"
    if ovr >= 76:
        return "mid"
    if ovr >= 70:
        return "depth"
    return "fringe"


def _base_patience(ovr: float, age: int) -> float:
    """0–1: higher = waits longer before accepting."""
    tier = _tier_for_ovr(ovr)
    base = {
        "star": 0.72,
        "high": 0.66,
        "mid": 0.50,
        "depth": 0.32,
        "fringe": 0.18,
    }[tier]
    if age >= 35:
        base -= 0.22
    elif age >= 32:
        base -= 0.12
    elif age <= 26:
        base += 0.06
    return max(0.08, min(0.95, base))


def _ask_for_player(player: Any, league: Any, *, days_on_market: int = 0, offer_count: int = 0) -> float:
    """Central open-market ask — fair value plus mild opener premium, then cold-market decay.

    Must stay coherent with ``compute_player_demand`` / ``compute_fair_aav`` so the UI
    ask and backend acceptance floor do not diverge.
    """
    from services.contract_economy import compute_player_demand, top_salary_m

    fair = float(compute_fair_aav(player, None, league) or LEAGUE_MINIMUM_AAV_M)
    ovr = float(_player_ovr(player))
    demand = compute_player_demand(player, None, league, context="ufa")
    want = float(demand.get("want_aav_m") or fair)
    stored = getattr(player, "asking_aav_m", None)
    if stored is None:
        stored = getattr(player, "ask_aav_m", None)

    # Depth / cheap board: ignore inflated stored asks from the old valuation curve.
    if ovr < 70:
        ask = max(LEAGUE_MINIMUM_AAV_M, min(want, fair * 1.02))
    elif ovr < 76:
        ask = max(LEAGUE_MINIMUM_AAV_M, min(want, fair * 1.04))
    elif stored is None:
        ask = want
    else:
        ask = min(float(stored), want * 1.05, fair * 1.12)
        ask = max(fair * 0.98, ask)

    # Time-on-market decay (bounded). Elite players soften modestly; fringe collapse
    # toward the league minimum when nobody is bidding.
    days = max(0, int(days_on_market or 0))
    offers = max(0, int(offer_count or 0))
    if days >= 5 and ovr >= 88 and offers <= 1:
        floor = max(LEAGUE_MINIMUM_AAV_M, fair * 0.84)
        ask = max(floor, ask * (0.988 if offers == 0 else 0.994))
    if days >= 3 and offers == 0:
        if ovr < 70:
            ask = max(LEAGUE_MINIMUM_AAV_M, ask * 0.96)
        elif ovr < 76:
            ask = max(LEAGUE_MINIMUM_AAV_M, ask * 0.975)
    if days >= 8:
        if ovr >= 88:
            floor = max(LEAGUE_MINIMUM_AAV_M, fair * 0.82)
            ask = max(floor, ask * (0.985 if offers == 0 else 0.992))
        elif ovr >= 82:
            floor = max(LEAGUE_MINIMUM_AAV_M, fair * 0.72)
            ask = max(floor, ask * (0.97 if offers == 0 else 0.985))
        elif ovr >= 76:
            floor = max(LEAGUE_MINIMUM_AAV_M, fair * 0.62)
            ask = max(floor, ask * (0.95 if offers == 0 else 0.975))
        else:
            floor = LEAGUE_MINIMUM_AAV_M
            ask = max(floor, ask * (0.92 if offers == 0 else 0.96))
    if days >= 20:
        if ovr >= 88:
            floor = max(LEAGUE_MINIMUM_AAV_M, fair * 0.78)
            ask = max(floor, min(ask, fair * 0.92 if offers == 0 else ask))
        elif ovr < 76:
            ask = max(LEAGUE_MINIMUM_AAV_M, min(ask, fair * 0.88 if offers <= 1 else ask))
    if days >= 28 and ovr < 82 and offers <= 1:
        # Late August / September: replacement and mid-tier accept prove-it money.
        ask = max(LEAGUE_MINIMUM_AAV_M, min(ask, fair * (0.85 if ovr >= 76 else 0.78)))

    if demand.get("market_steal"):
        # An overlooked player's bargain ask survives the stored-ask and decay floors.
        ask = min(ask, float(demand.get("want_aav_m") or ask))
    ask = round(max(LEAGUE_MINIMUM_AAV_M, min(float(ask), top_salary_m(player, league))), 3)
    try:
        setattr(player, "asking_aav_m", ask)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    return ask


def _iter_domestic_fa_pool(league: Any) -> List[Any]:
    if league is None:
        return []
    try:
        from services.contract_economy import prune_owned_from_fa_pools

        prune_owned_from_fa_pools(league)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    out: List[Any] = []
    seen: set = set()
    kids = (getattr(league, "_summer_kids", None) or {}).get("men") or {}
    for p in list(_get(league, "free_agents", None) or []):
        if getattr(p, "retired", False):
            continue
        if str(getattr(p, "id", "") or "") in kids:
            continue  # entry-level only: no bidding, services/summer_kids.py settles them
        pid = _player_id(p)
        key = pid or id(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def _iter_overseas_fa_pool(league: Any) -> List[Any]:
    if league is None:
        return []
    out: List[Any] = []
    seen: set = set()
    for p in list(_get(league, "overseas_free_agents", None) or []):
        if getattr(p, "retired", False):
            continue
        if getattr(p, "_euro_signable_flag", True) is False:
            continue  # under contract with a European club
        pid = _player_id(p)
        key = pid or id(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def _iter_fa_market_pool(league: Any, session: Any = None, *, include_overseas: Optional[bool] = None) -> List[Any]:
    """Domestic UFAs on the wire immediately; overseas imports join after day 10."""
    domestic = _iter_domestic_fa_pool(league)
    if include_overseas is None:
        day = 999
        if session is not None:
            day = int(getattr(session, "fa_market_day", 0) or 0)
            book = getattr(session, "fa_market_book", None) or {}
            day = max(day, int(book.get("day") or 0))
        include_overseas = day >= 10
    if not include_overseas:
        return domestic
    return domestic + _iter_overseas_fa_pool(league)


def ensure_fa_market_book(session: Any, *, refresh_pricing: bool = True) -> Dict[str, Any]:
    """Create / refresh the per-player FA decision book without signing anyone.

    Desk GETs pass ``refresh_pricing=False`` so opening the Wire does not recompute
    fair AAV / ask for every unsigned player (that cost belonged on market ticks).
    """
    book = getattr(session, "fa_market_book", None)
    if not isinstance(book, dict):
        book = {"version": 1, "entries": {}, "peer_signings": [], "day": 0, "log": []}
        session.fa_market_book = book

    league = getattr(getattr(session, "sim", None), "league", None)
    fa_pool = _iter_fa_market_pool(league, session, include_overseas=True)
    entries: Dict[str, Any] = dict(book.get("entries") or {})
    day = int(book.get("day") or 0)
    season = int(getattr(session, "season_calendar_year", 2025) or 2025)

    live_ids = set()
    for player in fa_pool:
        pid = _player_id(player)
        if not pid:
            continue
        live_ids.add(pid)
        if pid in entries and entries[pid].get("state") != STATE_SIGNED:
            entries[pid]["player_ref"] = player
            entries[pid]["overall"] = round(_player_ovr(player))
            if refresh_pricing:
                days_live = int(entries[pid].get("days_on_market") or 0)
                offers_live = int(entries[pid].get("offer_count") or 0)
                entries[pid]["ask_aav_m"] = _ask_for_player(
                    player, league, days_on_market=days_live, offer_count=offers_live
                )
                entries[pid]["fair_aav_m"] = round(compute_fair_aav(player, None, league), 3)
            continue
        ovr = float(_player_ovr(player))
        age = int(_player_age(player))
        patience = _base_patience(ovr, age)
        patience += (_rng_unit(f"pat|{pid}|{season}") - 0.5) * 0.12
        patience = max(0.08, min(0.96, patience))
        entries[pid] = {
            "player_id": pid,
            "name": _player_name(player),
            "position": _position_bucket(player),
            "overall": round(ovr),
            "age": age,
            "tier": _tier_for_ovr(ovr),
            "ask_aav_m": _ask_for_player(player, league, days_on_market=0, offer_count=0),
            "fair_aav_m": round(compute_fair_aav(player, None, league), 3),
            "days_on_market": 0,
            "patience": round(patience, 3),
            "urgency": 0.05,
            "state": STATE_AWAITING,
            "reason": "Waiting for opening offers",
            "offers": [],
            "best_offer_m": 0.0,
            "offer_count": 0,
            "evaluate_until_day": None,
            "peer_watch_threshold_m": None,
            "player_ref": player,
        }

    # Drop signed / gone
    for pid in list(entries.keys()):
        if pid not in live_ids and entries[pid].get("state") != STATE_SIGNED:
            entries.pop(pid, None)

    book["entries"] = entries
    book["day"] = day
    session.fa_market_book = book
    return book


def _is_exclusive_home_ufa(player: Any, session: Any = None) -> bool:
    """True only for home-club exclusivity ahead of July 1.

    During the regular season / playoffs the open Wire includes domestic UFAs
    with a previous team — exclusivity is an offseason-window concept.
    """
    if session is not None and bool(getattr(session, "free_agency_open", False)):
        return False
    phase = str(getattr(session, "phase", "") or "").lower() if session is not None else ""
    stage = str(getattr(session, "offseason_stage", "") or "") if session is not None else ""
    awaiting_july1 = (
        session is not None
        and phase == "offseason"
        and stage in ("re_sign", "salary_cap", "draft", "draft_combine", "awards", "retirements", "board_of_governors")
    )
    if not awaiting_july1:
        return False
    if bool(getattr(player, "ufa_exclusive", False)):
        return True
    meta = getattr(player, "_franchise_assignment", None) or {}
    if meta.get("overseas"):
        return False
    from_tid = str(
        getattr(player, "ufa_from_team_id", None)
        or getattr(player, "previous_nhl_team_id", None)
        or ""
    )
    return bool(from_tid)


def _serious_cpu_offer_aav(
    *,
    fair: float,
    ovr: float,
    cap_space_m: float,
    discount: float,
    rng: Any,
    days_on_market: int = 0,
) -> Optional[float]:
    """Build a market-credible offer. Cap-strapped clubs skip stars instead of insulting them."""
    space = float(cap_space_m or 0.0)
    # Bids bracket the player's number (caller passes max(fair, board ask)) instead of
    # sitting ~7% under it, which left every top UFA "comparing offers" for weeks.
    target = float(fair) * float(discount) * float(rng.uniform(0.95, 1.07))
    floor = LEAGUE_MINIMUM_AAV_M
    days = max(0, int(days_on_market or 0))
    if ovr >= 88:
        # Late market: allow shorter-money serious bids rather than total silence.
        floor_mult = 0.58 if days >= 18 else (0.64 if days >= 10 else 0.68)
        floor = max(floor, fair * floor_mult)
    elif ovr >= 82:
        floor_mult = 0.55 if days >= 18 else 0.62
        floor = max(floor, fair * floor_mult)
    elif ovr >= 76:
        floor = max(floor, fair * 0.52)

    if space < floor:
        # Can't make a serious bid — sit out rather than post a mirage $1M offer.
        return None

    # Spend up to ~98% of space for stars; depth stays near 95%.
    spend_frac = 0.98 if ovr >= 86 else 0.95
    offer = min(target, space * spend_frac)
    offer = max(offer, min(floor, space * spend_frac))
    if offer < floor * 0.98 and ovr >= 80:
        return None
    return round(max(LEAGUE_MINIMUM_AAV_M, offer), 3)


def _cpu_offer_vs_ask(
    *,
    ask: float,
    ovr: float,
    cap_space_m: float,
    need: float,
    window: str,
    roster_count: int,
    rng: Any,
) -> Optional[float]:
    """CPU bid anchored on the player's ask.

    Bids used to start from fair value with a discount, so most landed 5-10% under
    the ask and the user could win anyone by simply meeting it. Clubs now meet the
    ask; a desperate club (a real hole, a short roster, a contender with need) goes
    over it; rebuilders and cap-strapped clubs shade slightly under.
    """
    ask = max(LEAGUE_MINIMUM_AAV_M, float(ask or 0.0))
    space = float(cap_space_m or 0.0)
    desperate = need >= 0.6 or roster_count < 20 or (window == "contender" and need >= 0.45)
    if window == "cap_strapped":
        lo, hi = 0.95, 1.0
    elif window == "rebuilder":
        lo, hi = 0.97, 1.03
    elif desperate:
        lo, hi = 1.0, 1.15
    else:
        lo, hi = 0.99, 1.06
    target = ask * rng.uniform(lo, hi)
    offer = min(target, space * (0.98 if ovr >= 86 else 0.95))
    # A club that cannot get close to the ask stays out instead of posting a
    # number the player would laugh at.
    # Stars weigh term and fit, so a contender within ~12% of the ask is still in it.
    if offer < ask * (0.88 if ovr >= 84 else (0.9 if ovr >= 80 else 0.85)):
        return None
    return round(max(LEAGUE_MINIMUM_AAV_M, offer), 3)


def _user_pending_offer_aav(session: Any, pid: str) -> float:
    """AAV of the user's pending (not yet answered) free-agent offer for this player."""
    neg = (getattr(session, "resign_negotiations", None) or {}).get(str(pid))
    if not isinstance(neg, dict):
        return 0.0
    pending = neg.get("pending_offer")
    if not isinstance(pending, dict):
        return 0.0
    ctx = str(pending.get("context") or "").lower()
    if ctx and ctx not in ("ufa", "free_agency", "fa"):
        return 0.0
    try:
        return float(pending.get("aav_m") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _user_pending_offer_years(session: Any, pid: str) -> int:
    neg = (getattr(session, "resign_negotiations", None) or {}).get(str(pid))
    pending = neg.get("pending_offer") if isinstance(neg, dict) else None
    if not isinstance(pending, dict):
        return 1
    try:
        return max(1, int(pending.get("years") or 1))
    except (TypeError, ValueError):
        return 1


def _fa_preferred_years(player: Any) -> int:
    """Term he is after: young non-stars want a bridge, prime players want long
    money, veterans want whatever security they can still get."""
    age = _fa_age(player)
    try:
        ovr = float(_player_ovr(player) or 70)
    except (TypeError, ValueError):
        ovr = 70.0
    if age <= 23:
        return 6 if ovr >= 82 else 2
    if age <= 29:
        return 7 if ovr >= 84 else (5 if ovr >= 76 else 3)
    if age <= 32:
        return 4 if ovr >= 80 else 2
    return 2 if ovr >= 80 else 1


def _fa_term_value(player: Any, years: int) -> float:
    """Value multiplier for term: +2%/yr up to what he wants; past it, veterans
    still like security (+1%/yr) while young players dislike being locked in (-2%/yr)."""
    want = _fa_preferred_years(player)
    years = max(1, int(years or 1))
    base = 1.0 + 0.02 * (min(years, want) - 1)
    extra = max(0, years - want)
    if extra:
        base += (0.01 if _fa_age(player) >= 31 else -0.02) * extra
    return max(0.85, base)


def fa_offer_value(
    session: Any,
    player: Any,
    team_id: str,
    aav_m: float,
    years: int,
    *,
    league: Any = None,
    user_dom: Optional[float] = None,
) -> float:
    """What an offer is worth to the player: salary, term security and the fit.

    Each destination-fit point is worth about 1% of AAV (capped), and each extra
    year of term about 2%. A runaway user club loses close calls (rubber band).
    """
    if league is None:
        league = getattr(getattr(session, "sim", None), "league", None)
    tid = str(team_id or "")
    team = None
    team_by_id = getattr(session, "team_by_id", None) or {}
    if tid and tid in team_by_id:
        team = team_by_id.get(tid)
    if team is None and league is not None:
        for t in list(_get(league, "teams", None) or []):
            if str(_get(t, "team_id", "") or _get(t, "id", "")) == tid:
                team = t
                break
    pts = 0.0
    dest: Dict[str, Any] = {}
    if team is not None:
        try:
            from services.contract_economy import player_destination_factors

            dest = player_destination_factors(player, team, league) or {}
            pts = float(dest.get("score") or 0.0)
        except Exception:
            pts = 0.0
    val = float(aav_m or 0) * (1.0 + max(-0.20, min(0.20, pts * 0.01)))
    val *= _fa_term_value(player, int(years or 1))
    if dest.get("dealbreaker") and not dest.get("own_club"):
        # "Won't sign in Canada" is a no early on; late in a cold market it's a price.
        days = 0
        try:
            _e = ((getattr(session, "fa_market_book", None) or {}).get("entries") or {}).get(str(_player_id(player))) or {}
            days = int(_e.get("days_on_market") or 0)
        except Exception:
            days = 0
        val *= 0.0 if days < 20 else 0.85
    user_tid = str(getattr(session, "user_team_id", "") or "")
    # Hidden "you're winning too much" FA penalty only when the save opts in.
    if tid and tid == user_tid and bool(getattr(league, "_rubber_band_user", False)):
        if user_dom is None:
            try:
                from app.sim_engine.trades.trade_market_adaptive import user_dominance

                user_dom = float(user_dominance(league) or 0.0)
            except Exception:
                user_dom = 0.0
        if user_dom > 0.0:
            val *= 1.0 - 0.05 * user_dom
    return val


def cpu_fa_rival_offers(session: Any, player: Any, *, league: Any = None) -> List[Dict[str, Any]]:
    """CPU offers on the board for this free agent, best value (to him) first."""
    book = getattr(session, "fa_market_book", None)
    if not isinstance(book, dict):
        return []
    entry = (book.get("entries") or {}).get(str(_player_id(player)))
    if not isinstance(entry, dict) or entry.get("state") == STATE_SIGNED:
        return []
    user_tid = str(getattr(session, "user_team_id", "") or "")
    rows: List[Dict[str, Any]] = []
    for o in list(entry.get("offers") or []):
        if not isinstance(o, dict) or o.get("is_user") or str(o.get("team_id")) == user_tid:
            continue
        aav = float(o.get("aav_m") or 0.0)
        if aav <= 0:
            continue
        yrs = max(1, int(o.get("years") or 1))
        if entry.get("prefer_short_term"):
            yrs = min(yrs, 2 if _live_entry_ovr(entry) < 82 else 3)
        val = fa_offer_value(session, player, str(o.get("team_id")), aav, yrs, league=league)
        if _live_entry_ovr(entry) >= 84 and not (o.get("ntc") or o.get("nmc")):
            # Same clause expectation the user's offers are held to.
            val *= 0.94
        rows.append({**o, "years": yrs, "value": val})
    rows.sort(key=lambda r: -float(r["value"]))
    return rows


def user_fa_offer_standing(
    session: Any,
    player: Any,
    aav_m: float,
    years: int,
    *,
    league: Any = None,
) -> Dict[str, Any]:
    """How the user's offer stacks up against the best CPU bid (value to the player)."""
    user_tid = str(getattr(session, "user_team_id", "") or "")
    user_value = fa_offer_value(session, player, user_tid, aav_m, years, league=league)
    rivals = cpu_fa_rival_offers(session, player, league=league)
    if not rivals:
        return {"rival": None, "rivals": [], "user_value": user_value, "rival_value": 0.0, "ratio": None}
    best = rivals[0]
    rival_value = float(best["value"])
    ratio = user_value / max(0.01, rival_value)
    return {
        "rival": best,
        "rivals": rivals,
        "user_value": user_value,
        "rival_value": rival_value,
        "ratio": ratio,
        # AAV the user would need (same term) to match the best rival's value.
        "match_aav_m": round(float(aav_m or 0) / max(0.01, ratio), 3) if aav_m else None,
    }


def _fa_lineup_gain(team: Any, player: Any) -> Optional[float]:
    try:
        from app.sim_engine.trades.lineup_impact import roster_delta  # noqa: WPS433

        return float(roster_delta(team, add=[player]))
    except Exception:
        return None


def _fa_age(player: Any) -> int:
    ident = _get(player, "identity", None)
    try:
        return int(_get(ident, "age", None) or _get(player, "age", 27) or 27)
    except (TypeError, ValueError):
        return 27


def _min_fit_for_ovr(ovr: float) -> float:
    """Fringe players need a real fit; stars only need a non-broken roster fit."""
    if ovr < 70:
        return 0.42
    if ovr < 76:
        return 0.34
    if ovr < 82:
        return 0.26
    if ovr < 88:
        return 0.18
    return 0.12


def _team_bonus_room(session: Any, team: Any, tid: str, league: Any) -> float:
    """Max signing-bonus share this club can offer (0 below the revenue floor)."""
    try:
        from services.franchise_offseason import signing_bonus_max_pct_for_revenue
        from services.league_operations import calculate_team_revenue

        rev = float(calculate_team_revenue(session, team, str(tid), annual=True).get("revenue") or 0.0)
        return float(signing_bonus_max_pct_for_revenue(rev, league))
    except Exception:
        return 0.0


def live_event_hold(session: Any) -> set:
    """Players in (or waiting for) a live Frenzy fight. The daily market leaves them alone."""
    return getattr(session, "_fa_live_hold", None) or set()


def _collect_cpu_offers(
    session: Any,
    *,
    max_new_offers: int,
) -> List[Dict[str, Any]]:
    """CPU clubs pursue free agents by need and quality — not every name on the Wire.

    Critical ordering: evaluate higher-OVR players first so team daily offer budgets
    are not exhausted on 55-OVR fringe players before stars see the market.
    """
    sim = session.sim
    league = getattr(sim, "league", None)
    if league is None:
        return []
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    rng = sim.rng
    try:
        sync_all_team_cap_fields(league, sim, season_year=season_year)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    book = ensure_fa_market_book(session)
    day = int(book.get("day") or 0)
    entries = book["entries"]
    fa_pool = [
        p for p in _iter_fa_market_pool(league, session)
        if not _is_exclusive_home_ufa(p, session)
    ]
    held = live_event_hold(session)
    if held:
        fa_pool = [p for p in fa_pool if _player_id(p) not in held]
    if not fa_pool:
        return []

    # Stars / NHL-calibre first — prevents fringe UFAs from consuming every club's
    # daily offer quota (root cause of unsigned elites + 55-OVR bidding wars).
    fa_pool.sort(key=lambda p: (-float(_player_ovr(p)), _player_id(p)))

    user_tid = str(getattr(session, "user_team_id", "") or "")
    cpu_teams = [
        t for t in list(_get(league, "teams", None) or [])
        if str(_get(t, "team_id", "") or _get(t, "id", "")) != user_tid
    ]
    # Bound offer volume to the daily market cap — do not invent unlimited bids.
    offer_budget = max(1, int(max_new_offers or 0))

    # Precompute team contexts once.
    team_ctx: Dict[str, Dict[str, Any]] = {}
    for team in cpu_teams:
        tid = str(_get(team, "team_id", "") or _get(team, "id", ""))
        if not tid:
            continue
        try:
            team_ctx[tid] = {
                "team": team,
                "ctx": evaluate_team_position_needs(team, league, sim, season_year=season_year),
                "bonus_room": _team_bonus_room(session, team, tid, league),
            }
        except Exception:
            continue

    # League heat: when the user is running away with it (or fleecing clubs), GMs
    # gang up on his free-agent targets — more bidders, and bids that top his.
    try:
        from app.sim_engine.trades.trade_market_adaptive import is_user_rival, league_heat

        heat = float(league_heat(league, day=int(getattr(session, "calendar_cursor", 0) or 0)))
    except Exception:
        heat = 0.0

        def is_user_rival(_lg: Any, _tid: Any) -> bool:  # noqa: E306
            return False

    new_offers: List[Dict[str, Any]] = []
    team_offer_counts: Dict[str, int] = {}
    team_fringe_counts: Dict[str, int] = {}
    # Open offers are promises: a club can't have more AAV (or more contracts) out on
    # the table than it can actually fit if every player says yes.
    committed_m: Dict[str, float] = dict(getattr(session, "_fa_live_promised", None) or {})
    committed_n: Dict[str, int] = {}
    for _pid, _e in entries.items():
        if not isinstance(_e, dict) or _e.get("state") == STATE_SIGNED:
            continue
        for _o in _e.get("offers") or []:
            _t = str(_o.get("team_id") or "")
            if _t:
                committed_m[_t] = committed_m.get(_t, 0.0) + float(_o.get("aav_m") or 0.0)
                committed_n[_t] = committed_n.get(_t, 0) + 1

    for player in fa_pool:
        if len(new_offers) >= offer_budget:
            break
        pid = _player_id(player)
        entry = entries.get(pid)
        if not entry or entry.get("state") == STATE_SIGNED:
            continue
        ovr = float(_player_ovr(player))
        pos = _position_bucket(player)
        fair_base = compute_fair_aav(player, None, league)
        try:
            from services.league_governance import fa_bonus_demand_pct

            bonus_want = float(fa_bonus_demand_pct(player, league) or 0.0)
        except Exception:
            bonus_want = 0.0
        existing_offers = list(entry.get("offers") or [])
        # Word gets around that the user is interested in a player, but never the
        # number: rival clubs used to read his pending AAV and top it by 2-8%.
        user_target = _user_pending_offer_aav(session, pid) > 0 and heat >= 0.15 and ovr >= 74
        # Cap concurrent bidders on replaceable players — bidding wars require
        # genuine multi-team need, which fringe talent almost never creates.
        if ovr < 70 and len(existing_offers) >= 2:
            continue
        if ovr < 76 and len(existing_offers) >= 4:
            continue
        if ovr < 82 and len(existing_offers) >= 8:
            continue

        # Shuffle club order per player so the same teams aren't always first.
        order = list(team_ctx.items())
        rng.shuffle(order)

        for tid, pack in order:
            if len(new_offers) >= offer_budget:
                break
            # Re-check bidder caps inside the team loop — otherwise one day can
            # still attach every club before the outer gate sees the new count.
            existing_offers = list(entry.get("offers") or [])
            if ovr < 70 and len(existing_offers) >= 2:
                break
            if ovr < 76 and len(existing_offers) >= 4:
                break
            if ovr < 82 and len(existing_offers) >= 8:
                break
            # Soft per-team daily load. Fringe/depth share a tighter sub-cap so
            # clubs keep powder dry for real NHL targets.
            per_team_cap = 12 if day <= 2 else (10 if day <= 7 else 8)
            if team_offer_counts.get(tid, 0) >= per_team_cap:
                continue
            if ovr < 70 and team_fringe_counts.get(tid, 0) >= 2:
                continue
            if ovr < 76 and team_fringe_counts.get(tid, 0) >= 3:
                continue
            if any(o.get("team_id") == tid and int(o.get("day", -99)) >= day - 1 for o in existing_offers):
                continue

            team = pack["team"]
            ctx = pack["ctx"]
            prior_here = next((float(o.get("aav_m") or 0) for o in existing_offers if o.get("team_id") == tid), 0.0)
            if int(ctx["slots_remaining"]) - committed_n.get(tid, 0) + (1 if prior_here else 0) <= 0:
                continue
            if bonus_want > 0 and float(pack.get("bonus_room") or 0.0) + 1e-6 < bonus_want:
                continue  # can't put the cash up front this player insists on
            spendable = float(ctx.get("spendable_cap_space_m", ctx.get("cap_space_m", 0)) or 0)
            spendable -= max(0.0, committed_m.get(tid, 0.0) - prior_here)
            # Keep room to fill the roster. Clubs used to sink all their space into
            # one or two opening-day star bids and then sat at 13-17 players for
            # weeks while those stars decided.
            _on_roster = ctx.get("roster_count")
            if _on_roster is None:
                _on_roster = sum(int(v or 0) for v in (ctx.get("counts") or {}).values())
            bodies_needed = max(
                0,
                ROSTER_FILL_TARGET - int(_on_roster or 0) - committed_n.get(tid, 0) + (1 if prior_here else 0),
            )
            if ovr >= 82:
                # Real clubs clear room for a difference-maker: some of the money held
                # back for future extensions is in play, and the depth spots behind him
                # get filled from the farm. Without this only the user (who ignores the
                # reserve) could fit an expensive UFA, so every big deal was the user's.
                spendable += 0.5 * float(ctx.get("extension_reserve_m") or 0.0)
                bodies_needed = min(bodies_needed, 3)
            spendable -= max(0, bodies_needed - 1) * LEAGUE_MINIMUM_AAV_M * 1.1
            if spendable < LEAGUE_MINIMUM_AAV_M * 1.02:
                continue

            need = float(ctx["need_score"].get(pos, 0))
            # A full position is still a need when he is better than a man who plays every night.
            _repl = float((ctx.get("repl_ovr") or {}).get("G" if pos == "G" else "D" if pos in ("LD", "RD") else "F") or 0)
            if _repl and ovr >= _repl + 2.0:
                need = max(need, min(0.6, 0.18 + 0.045 * (ovr - _repl)))
            spoiler = bool(
                user_target
                and (is_user_rival(league, tid) or need >= 0.25 or rng.random() < heat * 0.5)
            )
            if spoiler:
                need = min(1.0, need + 0.25 * heat)
            if ovr >= STAR_FA_OVR and not prior_here and _team_at_star_cap(book, tid, spendable):
                continue
            # Same early exits as _is_value_buy, without re-reading the player per club.
            _dom = int(entry.get("days_on_market") or day)
            value_buy = (_dom >= 2 and ovr >= 74) and _is_value_buy(
                team,
                player,
                days_on_market=_dom,
                ask_m=float(entry.get("ask_aav_m") or 0) or fair_base,
                fair_m=fair_base,
            )
            # Pursuit gate: weak players only when the club has a real hole.
            if value_buy:
                pass
            elif ovr < 70:
                if need < 0.48:
                    continue
            elif ovr < 76:
                if need < 0.32:
                    continue
            elif ovr < 82:
                if need < 0.18 and float(ctx.get("best_ovr", {}).get(pos, 0) or 0) >= ovr + 2:
                    continue

            window = ctx["window"]
            discount = 0.94 if window == "rebuilder" else (1.04 if need >= 0.45 else 0.98)
            if window == "cap_strapped":
                discount = 0.90
            if ovr >= 88:
                discount = max(discount, 0.96)
            # Late market: clubs chase unsigned stars more aggressively.
            if day >= 15 and ovr >= 86 and int(entry.get("offer_count") or 0) <= 1:
                discount = max(discount, 1.0)

            fair = compute_fair_aav(player, team, league) or fair_base
            _ask_anchor = float(entry.get("ask_aav_m") or 0) or float(fair)
            _on_roster_now = ctx.get("roster_count")
            if _on_roster_now is None:
                _on_roster_now = sum(int(v or 0) for v in (ctx.get("counts") or {}).values())
            offer_aav = _cpu_offer_vs_ask(
                ask=_ask_anchor,
                ovr=ovr,
                cap_space_m=spendable,
                need=need,
                window=str(window or ""),
                roster_count=int(_on_roster_now or 0),
                rng=rng,
            )
            if offer_aav is None:
                continue
            # Coming off a career year: careful clubs bid low and short, or not at all. Others chase the goals.
            _worth = club_worth(team, player)
            if _worth != 1.0:
                if _worth < 0.90 and rng.random() < 3.0 * (0.90 - _worth) + 0.15:
                    continue
                offer_aav = round(max(LEAGUE_MINIMUM_AAV_M, min(float(offer_aav) * _worth, spendable * 0.98)), 3)
            try:
                from services.contract_economy import league_max_salary_m

                offer_aav = round(min(float(offer_aav), league_max_salary_m(league)), 3)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            if value_buy and not spoiler:
                # Bargain bin: pay roughly his (already-softened) ask, not a bidding-war price.
                ask_now = float(entry.get("ask_aav_m") or 0) or float(fair)
                offer_aav = round(max(LEAGUE_MINIMUM_AAV_M, min(offer_aav, ask_now * 1.02, spendable * 0.95)), 3)
            if spoiler:
                # A rival that knows he's in play bids a bit more firmly, off its own value.
                offer_aav = round(min(float(offer_aav) * (1.0 + 0.04 * heat), spendable * 0.95), 3)
            from services.contract_economy import top_salary_m
            offer_aav = min(float(offer_aav), top_salary_m(player, league))
            blocked = cpu_signing_blocked(team, player, ctx, offer_aav)
            if blocked and not (
                value_buy
                and blocked in (
                    "position_overload", "depth_no_upgrade", "extension_reserve",
                    "rebuilder_old_expensive", "goalie_overload",
                )
            ):
                continue

            _, years, _ = generate_contract_terms(player, team, league, rng, context="ufa")
            years = club_term(team, player, years)
            if window == "rebuilder":
                years = min(years, 4)
            elif window == "cap_strapped":
                years = min(years, 3)
            if ovr >= 88:
                years = max(years, 3)
            # Fringe / late depth: prefer short prove-it deals.
            if ovr < 76:
                years = min(years, 2 if ovr < 70 else 3)
            if day >= 20 and ovr < 82 and int(entry.get("offer_count") or 0) <= 1:
                years = min(years, 2)

            fit, _reasons = score_free_agent_fit(team, player, ctx, offer_aav, years, league)
            # Would he actually make the lineup better? A third goalie or a 13th forward
            # who doesn't beat anyone dressed is money for nothing.
            lineup_gain = _fa_lineup_gain(team, player)
            if lineup_gain is not None:
                young = _fa_age(player) <= 24
                if lineup_gain < 0.0015 and not value_buy and not (window == "rebuilder" and young):
                    continue
                fit += min(0.25, max(0.0, lineup_gain) * 20.0)
            min_fit = _min_fit_for_ovr(ovr)
            if ovr >= 86 and day >= 12:
                min_fit = max(0.08, min_fit - 0.06)
            if value_buy:
                years = min(years, 2)
                # Overload/need penalties assume he'd sit; he'd actually bump a weaker regular.
                fit += 0.40
            if fit < min_fit:
                continue

            team_name = str(_get(team, "name", "") or _get(team, "team_name", "") or tid)
            team_abbrev = str(
                _get(team, "abbreviation", None)
                or _get(team, "abbrev", None)
                or _get(team, "abbr", None)
                or tid[:3]
            ).upper()
            offer = {
                "team_id": tid,
                "team_name": team_name,
                "team_abbrev": team_abbrev,
                "aav_m": offer_aav,
                "years": years,
                "day": day,
                # Good players expect protection from every bidder, not just the user.
                "ntc": bool(ovr >= 84 and not (ovr >= 90 and years >= 5)),
                "nmc": bool(ovr >= 90 and years >= 5),
                "fit": round(fit, 3),
                "need": round(need, 3),
            }
            offers = [o for o in existing_offers if o.get("team_id") != tid] + [offer]
            entry["offers"] = offers[-32:]
            existing_offers = entry["offers"]
            entry["offer_count"] = len(entry["offers"])
            entry["best_offer_m"] = round(max(float(o.get("aav_m") or 0) for o in existing_offers), 3)
            # Refresh ask with live market pressure: lowballs don't make him pricier.
            _ask_now = float(entry.get("ask_aav_m") or 0) or float(fair)
            _serious = sum(1 for o in existing_offers if float(o.get("aav_m") or 0) >= _ask_now * 0.85)
            entry["ask_aav_m"] = _ask_for_player(
                player,
                league,
                days_on_market=int(entry.get("days_on_market") or 0),
                offer_count=_serious,
            )
            new_offers.append({"player_id": pid, **offer})
            committed_m[tid] = committed_m.get(tid, 0.0) - prior_here + float(offer_aav)
            if not prior_here:
                committed_n[tid] = committed_n.get(tid, 0) + 1
            team_offer_counts[tid] = team_offer_counts.get(tid, 0) + 1
            if ovr < 76:
                team_fringe_counts[tid] = team_fringe_counts.get(tid, 0) + 1

    return new_offers


def _update_player_decision(entry: Dict[str, Any], book: Dict[str, Any], *, day: int, league: Any = None) -> None:
    """Advance one FA's decision state from offers / patience / peers."""
    if entry.get("state") == STATE_SIGNED:
        return

    patience = float(entry.get("patience") or 0.5)
    days = int(entry.get("days_on_market") or 0)
    offers = list(entry.get("offers") or [])
    offer_count = len(offers)
    # Best offer is what's on the table now, not the highest number ever seen.
    entry["best_offer_m"] = round(max((float(o.get("aav_m") or 0) for o in offers), default=0.0), 3)
    best = float(entry.get("best_offer_m") or 0)
    # A great-fit club at 95% of his ask is a close offer; a bad fit at 100% isn't.
    if entry.get("best_offer_fit_m") is not None:
        best = float(entry.get("best_offer_fit_m") or 0)
    ask = float(entry.get("ask_aav_m") or LEAGUE_MINIMUM_AAV_M)
    fair = float(entry.get("fair_aav_m") or ask)
    tier = str(entry.get("tier") or "mid")
    age = int(entry.get("age") or 28)

    # Urgency rises with days without a close offer, and with age
    no_close = best < ask * 0.92
    star_tier = tier in ("star", "high")
    urgency = 0.08 + days * (0.055 if tier in ("depth", "fringe") else (0.048 if star_tier else 0.035))
    if no_close:
        urgency += 0.05 * max(0, days - 2)
    if star_tier and offer_count == 0 and days >= 8:
        urgency += 0.08 + min(0.12, (days - 7) * 0.015)
    if age >= 33:
        urgency += 0.10
    if offer_count == 0 and days >= 3:
        urgency += 0.12
    urgency = min(0.98, urgency)
    entry["urgency"] = round(urgency, 3)

    # Soften ask when market is cold — centralized decay keeps ask coherent with demand.
    player_ref = entry.get("player_ref")
    if player_ref is not None:
        try:
            entry["ask_aav_m"] = _ask_for_player(
                player_ref,
                league,
                days_on_market=days,
                offer_count=offer_count,
            )
            ask = float(entry["ask_aav_m"])
        except Exception:
            if days >= 5 and offer_count == 0:
                entry["ask_aav_m"] = round(max(fair * 0.92, ask * 0.97, LEAGUE_MINIMUM_AAV_M), 3)
                ask = float(entry["ask_aav_m"])
    elif days >= 5 and offer_count == 0:
        entry["ask_aav_m"] = round(max(fair * 0.92, ask * 0.97, LEAGUE_MINIMUM_AAV_M), 3)
        ask = float(entry["ask_aav_m"])
    elif days >= 8 and best < ask * 0.9:
        entry["ask_aav_m"] = round(
            max(best * 1.02 if best else fair * 0.9, ask * 0.96, LEAGUE_MINIMUM_AAV_M),
            3,
        )
        ask = float(entry["ask_aav_m"])

    # Late-market term flexibility for non-stars with weak boards.
    if days >= 18 and tier in ("depth", "fringe", "mid") and offer_count <= 2:
        entry["prefer_short_term"] = True
    if days >= 25 and tier in ("star", "high") and (offer_count == 0 or best < ask * 0.85):
        entry["prefer_short_term"] = True
        entry["late_market_flex"] = True

    # Peer pressure: similar-tier recent signings
    peer_hit = None
    pos = entry.get("position")
    for peer in list(book.get("peer_signings") or [])[-20:]:
        if peer.get("position") != pos:
            continue
        if abs(int(peer.get("overall") or 0) - int(_live_entry_ovr(entry))) > 4:
            continue
        if int(peer.get("day") or 0) >= day - 5:
            peer_hit = peer
            break

    # State machine
    if offer_count == 0:
        if days < 2:
            entry["state"] = STATE_AWAITING
            entry["reason"] = "Awaiting opening offers"
        elif days < (6 if tier in ("depth", "fringe") else (8 if tier == "mid" else 10)):
            # Staggered by tier: everyone flipping to "holding out" on day 6 froze the board.
            entry["state"] = STATE_GAUGING
            entry["reason"] = "Gauging the market — no firm offers yet"
        else:
            entry["state"] = STATE_HOLDING
            entry["reason"] = "Holding out; limited interest so far"
        return

    # Has offers
    ratio = best / max(ask, 0.01)
    if offer_count == 1 and days - int(offers[0].get("day") or 0) < 2 and ratio < 1.02:
        entry["state"] = STATE_EVALUATING
        entry["reason"] = "Evaluating first offer"
        entry["evaluate_until_day"] = day + (2 if patience > 0.55 else 1)
        return

    if offer_count >= 2 and ratio < 1.05 and patience > 0.45 and urgency < 0.55:
        entry["state"] = STATE_EVALUATING
        entry["reason"] = f"Comparing {offer_count} offers"
        entry["evaluate_until_day"] = day + 1
        return

    if peer_hit and ratio < 1.0 and patience > 0.5 and urgency < 0.6:
        entry["state"] = STATE_WAITING_PEERS
        entry["reason"] = (
            f"Waiting on peer market after {peer_hit.get('name', 'a peer')} signed "
            f"at ${float(peer_hit.get('aav_m') or 0):.2f}M"
        )
        entry["peer_watch_threshold_m"] = float(peer_hit.get("aav_m") or 0)
        return

    if ratio < 0.92 and urgency < patience and not entry.get("late_market_flex"):
        entry["state"] = STATE_HOLDING
        entry["reason"] = "Holding out for a better offer"
        return

    lean_ratio = 0.90 if entry.get("late_market_flex") or entry.get("prefer_short_term") else 0.94
    if (
        ratio >= lean_ratio
        or urgency >= patience * 0.92
        or (ratio >= 0.88 and days >= int(3 + patience * 6))
        or (entry.get("late_market_flex") and ratio >= 0.82 and days >= 25)
    ):
        entry["state"] = STATE_LEANING
        if ratio >= 1.0:
            entry["reason"] = "Ready to accept top offer"
        elif urgency >= patience * 0.92:
            entry["reason"] = "Urgency rising — leaning toward best available deal"
        elif entry.get("late_market_flex"):
            entry["reason"] = "Late market — accepting realistic terms"
        else:
            entry["reason"] = "Market timing favors signing now"
        return

    entry["state"] = STATE_GAUGING
    entry["reason"] = "Still gauging remaining suitors"


# ---------------------------------------------------------------------------
# Why he signed there (Dec 2026). The market already weighs money, term and fit;
# this names the deciding reason so the wire can say it ("HOMETOWN", "TOOK LESS
# TO PLAY THERE", "BIGGEST CHEQUE", "SEPT. PLACEMENT"...). Display only.
# ---------------------------------------------------------------------------
_WHY_STAMPS = {
    "hometown": ("HOMETOWN", "Signed with his hometown club"),
    "contender": ("RING CHASE", "Chose a contender"),
    "money": ("BIGGEST CHEQUE", "Took the most money"),
    "fit": ("TOOK LESS", "Took less money to play there"),
    "role": ("TOP ROLE", "Gets a top-of-lineup role"),
    "canada": ("COMING HOME", "Canadian, wanted to play in Canada"),
    "city": ("LIFESTYLE", "Taxes, climate and city life"),
    "market": ("BRIGHT LIGHTS", "Wanted the market that fits him"),
    "fans": ("THE BUILDING", "Loves that fan base"),
    "need": ("FILLS A HOLE", "Club had a hole at his position"),
    "only": ("ONLY OFFER", "Only club that came calling"),
    "bargain": ("BARGAIN BIN", "Market dried up: signed under his ask"),
    "late": ("LATE FLEX", "Late-market deal"),
    "placement": ("SEPT. PLACEMENT", "Placed late in the summer: not a July choice"),
    "outbid": ("OUTBID YOU", "Took a better offer than yours"),
}


def fa_signing_why(session: Any, player: Any, team: Any, *, final_aav: float, offers: Any = None,
                   ask_m: float = 0.0, path: str = "market") -> Dict[str, Any]:
    league = getattr(getattr(session, "sim", None), "league", None)
    tid = str(_get(team, "team_id", "") or _get(team, "id", "") or "")
    dest: Dict[str, Any] = {}
    try:
        from services.contract_economy import player_destination_factors

        dest = player_destination_factors(player, team, league) or {}
    except Exception:
        dest = {}
    factors = [f for f in list(dest.get("factors") or []) if isinstance(f, dict)]
    pos_f = sorted([f for f in factors if float(f.get("effect") or 0) > 0], key=lambda f: -float(f.get("effect") or 0))
    best_by_team: Dict[str, float] = {}
    for o in list(offers or []):
        if not isinstance(o, dict):
            continue
        t = str(o.get("team_id") or "")
        best_by_team[t] = max(best_by_team.get(t, 0.0), float(o.get("aav_m") or 0.0))
    ranked = sorted(best_by_team.items(), key=lambda kv: -kv[1])
    top_tid, top_aav = (ranked[0] if ranked else (tid, float(final_aav or 0)))
    runner = next((v for k, v in ranked if k != tid), 0.0)
    detail = ""
    tag = ""
    if path in ("placement", "outbid"):
        tag = path
    elif path == "late":
        tag = "bargain" if ask_m and float(final_aav or 0) < ask_m * 0.9 else "late"
    elif len(ranked) <= 1:
        tag = "only"
    elif top_tid != tid and top_aav > float(final_aav or 0) * 1.03:
        tag = "fit"
        gap = top_aav - float(final_aav or 0)
        detail = f"Left ${gap:.2f}M a year on the table" + (f" · {pos_f[0]['label']}" if pos_f else "")
    elif pos_f and float(pos_f[0].get("effect") or 0) >= 4.0:
        key = str(pos_f[0].get("key") or "")
        tag = {"roster": "contender"}.get(key, key) if key in ("hometown", "roster", "role", "canada", "city", "market", "fans") else "money"
        detail = str(pos_f[0].get("label") or "")
    elif runner and float(final_aav or 0) >= runner * 1.05:
        tag = "money"
        detail = f"${float(final_aav):.2f}M beat the next best ${runner:.2f}M"
    else:
        try:
            worst = _worst_regular_at(team, _position_bucket(player))
            tag = "need" if worst is not None and _player_ovr(player) > worst + 2 else "money"
        except Exception:
            tag = "money"
    stamp, label = _WHY_STAMPS.get(tag, _WHY_STAMPS["money"])
    if not detail:
        detail = label
    return {"tag": tag, "stamp": stamp, "label": label, "detail": detail, "offers": len(ranked),
            "fit_label": dest.get("label"), "fit_score": round(float(dest.get("score") or 0.0), 1)}


def _try_sign_leaning_players(
    session: Any,
    *,
    max_signings: int,
) -> List[Dict[str, Any]]:
    """Only players in LEANING state can sign today — and only if negotiation accepts."""
    sim = session.sim
    league = getattr(sim, "league", None)
    if league is None:
        return []
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    book = ensure_fa_market_book(session)
    day = int(book.get("day") or 0)
    entries = book["entries"]
    fa_pool = _iter_fa_market_pool(league, session)
    team_by_id = {
        str(_get(t, "team_id", "") or _get(t, "id", "")): t
        for t in list(_get(league, "teams", None) or [])
    }
    user_tid = str(getattr(session, "user_team_id", "") or "")

    leaning = [
        e for e in entries.values()
        if e.get("state") == STATE_LEANING and e.get("offers")
        and str(e.get("player_id") or "") not in live_event_hold(session)
    ]
    # Stars first on day 1–2 feel wrong — sort by urgency * inverse patience so depth clears,
    # but allow stars when urgency catches up.
    leaning.sort(
        key=lambda e: (
            -float(e.get("urgency") or 0) * (1.15 - float(e.get("patience") or 0.5)),
            -float(e.get("best_offer_m") or 0),
        )
    )

    signings: List[Dict[str, Any]] = []
    for entry in leaning:
        if len(signings) >= max_signings:
            break
        player = entry.get("player_ref")
        if player is None or player not in fa_pool:
            # Resolve from pool
            pid = entry.get("player_id")
            player = next((p for p in fa_pool if _player_id(p) == pid), None)
            if player is None:
                continue
            entry["player_ref"] = player

        # He weighs money and term against the fit (city, market, Canada, roster, role).
        offers = cpu_fa_rival_offers(session, player, league=league)
        if not offers:
            continue
        # The user's pending offer is on the table too. If it is the best one, he
        # waits for it to resolve instead of taking a lower CPU bid.
        _pid_e = str(entry.get("player_id") or "")
        user_bid = _user_pending_offer_aav(session, _pid_e)
        _uval = fa_offer_value(
            session, player, user_tid, user_bid, _user_pending_offer_years(session, _pid_e), league=league
        ) if user_bid > 0 else 0.0
        # He told the user yes and asked for a few days. He keeps his word for that long
        # unless a club comes in clearly higher (10%+ in value to him).
        if user_bid > 0 and _uval >= float(offers[0]["value"]) * 0.90:
            since = int(entry.setdefault("user_wait_since_day", day) or day)
            _pend = ((getattr(session, "resign_negotiations", None) or {}).get(_pid_e) or {}).get("pending_offer") or {}
            _wait = max(3, min(6, int(_pend.get("resolve_days") or 3) + 1))
            if day - since < _wait:
                entry["state"] = STATE_EVALUATING
                entry["reason"] = "Leaning toward your offer"
                continue
            # Three days without an answer: he stops waiting and takes the best firm deal.
            entry["reason"] = "Stopped waiting on your offer"
        else:
            entry.pop("user_wait_since_day", None)

        # (Removed: CPU clubs were barred from 82+ UFAs while few remained, a
        # protection the user never faced.)

        signed = False
        # Late-market stars: try a wider board — first suitor often can't clear clauses/cap.
        attempt_n = 6 if _live_entry_ovr(entry) >= 86 else 3
        for offer in offers[:attempt_n]:
            tid = str(offer.get("team_id"))
            team = team_by_id.get(tid)
            if team is None:
                continue
            ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
            offer_aav = float(offer.get("aav_m") or 0)
            # Stars may spend full usable room; reserve is for *other* extensions.
            space = float(ctx.get("cap_space_m", 0) or 0)
            spendable = float(ctx.get("spendable_cap_space_m", space) or 0)
            _held_m = float((getattr(session, "_fa_live_promised", None) or {}).get(tid) or 0.0)
            space, spendable = space - _held_m, spendable - _held_m
            if _live_entry_ovr(entry) >= 86:
                spendable = max(spendable, space)
            # Was "half the AAV in room" -> CPU clubs signed past the cap.
            if max(space, spendable) + 1e-6 < offer_aav:
                continue
            if _live_entry_ovr(entry) >= STAR_FA_OVR and _team_at_star_cap(book, tid, max(space, spendable)):
                continue
            years = int(offer.get("years") or 1)  # already the term he valued
            try:
                setattr(player, "days_on_market", int(entry.get("days_on_market") or 0))
                setattr(player, "fa_offer_count", int(entry.get("offer_count") or 0))
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            ctx_sign = dict(ctx)
            ctx_sign["spendable_cap_space_m"] = spendable
            ctx_sign["cap_space_m"] = max(space, spendable)
            ctx_sign["days_on_market"] = int(entry.get("days_on_market") or 0)
            ctx_sign["offer_count"] = int(entry.get("offer_count") or 0)
            agreed, final_aav, final_years = _cpu_negotiate_offer(
                team,
                player,
                league,
                offer_aav,
                years,
                ctx_sign,
                context="ufa",
                max_rounds=6 if _live_entry_ovr(entry) >= 88 else 3,
                session=session,
            )
            if not agreed:
                entry["state"] = STATE_EVALUATING
                entry["reason"] = "Rejected latest terms — still evaluating"
                continue
            if float(final_aav) > max(space, spendable) + 1e-6:
                # Forced signings skip cap validation; the agreed number must still fit.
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
                    "days_on_market": int(entry.get("days_on_market") or 0),
                    "offer_count": int(entry.get("offer_count") or 0),
                    "ntc": True if _live_entry_ovr(entry) >= 86 else False,
                    "nmc": False,
                },
            )
            if not result.get("ok"):
                continue
            if player in fa_pool:
                fa_pool.remove(player)
            team_name = str(
                _get(team, "name", "") or _get(team, "team_name", "") or _get(team, "city", "") or tid
            )
            team_abbrev = str(
                _get(team, "abbreviation", None) or _get(team, "abbrev", None) or ""
            ).upper()
            entry["state"] = STATE_SIGNED
            entry["reason"] = f"Signed with {team_name}"
            entry["signed_aav_m"] = final_aav
            entry["signed_years"] = final_years
            entry["signed_team_id"] = tid
            entry["signed_team_name"] = team_name
            row = {
                "team_id": tid,
                "team_name": team_name,
                "team_abbrev": team_abbrev,
                "player_id": _player_id(player),
                "name": _player_name(player),
                "aav_m": final_aav,
                "years": final_years,
                "position": _position_bucket(player),
                "overall": round(_player_ovr(player)),
                "day": day,
                "decision_path": entry.get("reason"),
                "why": fa_signing_why(session, player, team, final_aav=float(final_aav or 0), offers=entry.get("offers"),
                                      ask_m=float(entry.get("ask_aav_m") or 0)),
                "text": (
                    f"{team_name} signs {_player_name(player)} · "
                    f"{final_aav}M × {final_years}y"
                ),
            }
            signings.append(row)
            peers = list(book.get("peer_signings") or [])
            peers.append(row)
            book["peer_signings"] = peers[-40:]
            log = list(book.get("log") or [])
            log.append({"kind": "signing", "text": row["text"]})
            book["log"] = log[-48:]
            signed = True
            break

        if not signed and entry.get("state") == STATE_LEANING:
            # Could not close — drop back to holding/evaluating
            entry["state"] = STATE_HOLDING
            entry["reason"] = "Best suit couldn't close — holding for new offers"

    # Late-market elite closer: when money is on the table but clause/personality
    # deadlock keeps a star unsigned into September, execute the best affordable
    # serious offer. Does not invent terms or force the former team.
    if day >= 22:
        for entry in list(entries.values()):
            if len(signings) >= max_signings:
                break
            if entry.get("state") == STATE_SIGNED:
                continue
            ovr = _live_entry_ovr(entry)
            if ovr < 88 or str(entry.get("player_id") or "") in live_event_hold(session):
                continue
            days_m = int(entry.get("days_on_market") or 0)
            if days_m < 22:
                continue
            ask = float(entry.get("ask_aav_m") or 0)
            best = float(entry.get("best_offer_m") or 0)
            player = entry.get("player_ref")
            pid = entry.get("player_id")
            if player is None:
                player = next((p for p in fa_pool if _player_id(p) == pid), None)
            if player is None or player not in fa_pool:
                continue
            # No serious board after 4 weeks: decay ask and force a fair signing
            # onto a cap-solvent CPU need fit (soak ELITE_UNSIGNED / Sept stars).
            if best < max(ask * 0.88, LEAGUE_MINIMUM_AAV_M * 4):
                if not (days_m >= 28 and ovr >= 90):
                    continue
                fair = float(compute_fair_aav(player, None, league) or LEAGUE_MINIMUM_AAV_M)
                ask = round(max(LEAGUE_MINIMUM_AAV_M, min(ask, fair * 0.9)), 3)
                entry["ask_aav_m"] = ask
                candidates = []
                for tid, team in team_by_id.items():
                    if tid == user_tid:
                        continue
                    try:
                        ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
                    except Exception:
                        continue
                    space = float(ctx.get("cap_space_m", 0) or 0)
                    if space < ask * 0.95:
                        continue
                    need = float((ctx.get("need_score_by_pos") or {}).get(_position_bucket(player), 0) or 0)
                    candidates.append((space + need * 2.0, tid, team, space))
                candidates.sort(key=lambda row: -row[0])
                closed = False
                for _, tid, team, space in candidates[:6]:
                    aav = round(min(space * 0.95, max(ask, fair * 0.88)), 3)
                    years = 3 if ovr >= 92 else 2
                    result = sign_player_to_team(
                        player,
                        team,
                        league,
                        season_year,
                        {
                            "aav_m": aav,
                            "years": years,
                            "context": "ufa",
                            "force": True,
                            "ntc": True,
                            "nmc": False,
                            "days_on_market": days_m,
                            "offer_count": int(entry.get("offer_count") or 0),
                        },
                    )
                    if not result.get("ok"):
                        continue
                    if player in fa_pool:
                        fa_pool.remove(player)
                    team_name = str(_get(team, "name", "") or _get(team, "team_name", "") or tid)
                    entry["state"] = STATE_SIGNED
                    entry["reason"] = f"Late-market emergency signing with {team_name}"
                    entry["signed_team_id"] = tid
                    entry["best_offer_m"] = aav
                    signings.append({
                        "team_id": tid,
                        "team_name": team_name,
                        "team_abbrev": str(
                            _get(team, "abbreviation", None) or _get(team, "abbrev", None) or ""
                        ).upper(),
                        "player_id": _player_id(player),
                        "name": _player_name(player),
                        "aav_m": aav,
                        "years": years,
                        "position": _position_bucket(player),
                        "overall": round(ovr),
                        "day": day,
                        "decision_path": "late_market_elite_emergency",
                        "why": fa_signing_why(session, player, team, final_aav=float(aav or 0), offers=entry.get("offers"), path="placement"),
                        "text": f"{team_name} signs {_player_name(player)} · {aav}M × {years}y (late market)",
                    })
                    closed = True
                    break
                if closed:
                    continue
                continue
            offers = sorted(
                [o for o in entry.get("offers") or [] if str(o.get("team_id")) != user_tid],
                key=lambda o: -float(o.get("aav_m") or 0),
            )
            for offer in offers[:8]:
                tid = str(offer.get("team_id"))
                team = team_by_id.get(tid)
                if team is None:
                    continue
                ctx = evaluate_team_position_needs(team, league, sim, season_year=season_year)
                space = float(ctx.get("cap_space_m", 0) or 0)
                aav = float(offer.get("aav_m") or 0)
                if aav > space * 0.98 or aav < ask * 0.85:
                    continue
                years = min(int(offer.get("years") or 3), 4)
                result = sign_player_to_team(
                    player,
                    team,
                    league,
                    season_year,
                    {
                        "aav_m": aav,
                        "years": max(1, years),
                        "context": "ufa",
                        "force": True,
                        "ntc": True,
                        "nmc": False,
                        "days_on_market": days_m,
                        "offer_count": int(entry.get("offer_count") or 0),
                    },
                )
                if not result.get("ok"):
                    continue
                if player in fa_pool:
                    fa_pool.remove(player)
                team_name = str(
                    _get(team, "name", "") or _get(team, "team_name", "") or tid
                )
                entry["state"] = STATE_SIGNED
                entry["reason"] = f"Late-market signing with {team_name}"
                entry["signed_team_id"] = tid
                row = {
                    "team_id": tid,
                    "team_name": team_name,
                    "team_abbrev": str(
                        _get(team, "abbreviation", None) or _get(team, "abbrev", None) or ""
                    ).upper(),
                    "player_id": _player_id(player),
                    "name": _player_name(player),
                    "aav_m": aav,
                    "years": years,
                    "position": _position_bucket(player),
                    "overall": round(ovr),
                    "day": day,
                    "decision_path": "late_market_elite_close",
                    "why": fa_signing_why(session, player, team, final_aav=float(aav or 0), offers=entry.get("offers"),
                                          ask_m=float(entry.get("ask_aav_m") or 0), path="late"),
                    "text": (
                        f"{team_name} signs {_player_name(player)} · "
                        f"{aav}M × {years}y (late market)"
                    ),
                }
                signings.append(row)
                peers = list(book.get("peer_signings") or [])
                peers.append(row)
                book["peer_signings"] = peers[-40:]
                break

    # sign_player_to_team already pulls the player out of free_agents / overseas pools.
    return signings


def tick_free_agency_market(
    session: Any,
    *,
    days: int = 1,
    max_signings_per_day: Optional[int] = None,
    max_offers_per_day: Optional[int] = None,
    opening_day: bool = False,
) -> Dict[str, Any]:
    """
    Advance the FA market by N days. Safe to call from calendar sim or FA UI.

    Returns aggregated signings, offer activity, and decision snapshots.
    """
    try:
        from services.team_identity_service import refresh_team_identities as _rti

        _rti(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        from services.contract_economy import sync_live_production_lines as _sync_lpl
    
        _sync_lpl(session)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    days = max(1, int(days))
    book = ensure_fa_market_book(session)
    all_signings: List[Dict[str, Any]] = []
    all_offers: List[Dict[str, Any]] = []
    day_summaries: List[Dict[str, Any]] = []

    for _ in range(days):
        book["day"] = int(book.get("day") or 0) + 1
        day = int(book["day"])
        session.fa_market_day = day
        try:
            from services.contract_economy import set_transaction_clock

            set_transaction_clock(session)  # signings carry the day they happen
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        if day == 1:
            try:
                _maybe_seed_mystery_box_fa(session, book)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)

        # Age every entry
        for entry in book["entries"].values():
            if entry.get("state") == STATE_SIGNED:
                continue
            entry["days_on_market"] = int(entry.get("days_on_market") or 0) + 1
            # Clear expired evaluate window into re-check
            until = entry.get("evaluate_until_day")
            if until is not None and day > int(until) and entry.get("state") == STATE_EVALUATING:
                entry["evaluate_until_day"] = None

        # Opening day: market opens with broad offer volume; signings ramp after day 1.
        # Raised across the board (with the per_team_cap bump above) so all 31 CPU
        # clubs get real reps in the market instead of a handful dominating it.
        if opening_day and day <= 1:
            offers_cap = max_offers_per_day if max_offers_per_day is not None else 70
            signs_cap = max_signings_per_day if max_signings_per_day is not None else 8
        elif day <= 3:
            offers_cap = max_offers_per_day if max_offers_per_day is not None else 90
            signs_cap = max_signings_per_day if max_signings_per_day is not None else 16
        elif day <= 7:
            offers_cap = max_offers_per_day if max_offers_per_day is not None else 80
            signs_cap = max_signings_per_day if max_signings_per_day is not None else 14
        elif day <= 14:
            offers_cap = max_offers_per_day if max_offers_per_day is not None else 64
            signs_cap = max_signings_per_day if max_signings_per_day is not None else 12
        else:
            offers_cap = max_offers_per_day if max_offers_per_day is not None else 50
            signs_cap = max_signings_per_day if max_signings_per_day is not None else 10

        # Offers don't move players, so each club's active roster is read once here.
        with active_roster_scope():
            new_offers = _collect_cpu_offers(session, max_new_offers=offers_cap)
        all_offers.extend(new_offers)

        _lg = getattr(getattr(session, "sim", None), "league", None)
        for entry in book["entries"].values():
            # Fit-adjusted best offer (salary x fit, no term) for the hold/lean read.
            try:
                _pl = entry.get("player_ref")
                _offs = [o for o in list(entry.get("offers") or []) if isinstance(o, dict) and float(o.get("aav_m") or 0) > 0]
                if _pl is not None and _offs and entry.get("state") != STATE_SIGNED:
                    _bv = 0.0
                    for o in _offs:
                        _v = fa_offer_value(session, _pl, str(o.get("team_id")), float(o.get("aav_m") or 0), 1, league=_lg)
                        _bv = max(_bv, _v / max(0.85, _fa_term_value(_pl, 1)))
                    entry["best_offer_fit_m"] = round(_bv, 3)
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
            _update_player_decision(entry, book, day=day, league=_lg)

        signed = _try_sign_leaning_players(session, max_signings=signs_cap)
        all_signings.extend(signed)
        _mystery_box_reveal_check(session, book)

        # Decision counts for UI
        counts: Dict[str, int] = {}
        for e in book["entries"].values():
            st = str(e.get("state") or "")
            counts[st] = counts.get(st, 0) + 1
        day_summaries.append({
            "day": day,
            "offers": len(new_offers),
            "signings": len(signed),
            "states": counts,
        })

        log = list(book.get("log") or [])
        log.append({
            "day": day,
            "offers": len(new_offers),
            "signings": [
                {"player_id": s["player_id"], "team_id": s["team_id"], "aav_m": s["aav_m"]}
                for s in signed
            ],
        })
        book["log"] = log[-60:]

    session.fa_market_book = book
    session.fa_market_day = int(book.get("day") or 0)

    # High-severity economic anomaly: elite UFAs still unsigned late with no serious board.
    anomalies: List[Dict[str, Any]] = list(getattr(session, "economy_anomalies", None) or [])
    day_now = int(book.get("day") or 0)
    if day_now >= 28:
        for e in (book.get("entries") or {}).values():
            if e.get("state") == STATE_SIGNED:
                continue
            if float(e.get("overall") or 0) < 88:
                continue
            if int(e.get("offer_count") or 0) > 0 and float(e.get("best_offer_m") or 0) >= float(e.get("ask_aav_m") or 0) * 0.75:
                continue
            anomalies.append({
                "severity": "high",
                "code": "elite_ufa_unsigned_late",
                "day": day_now,
                "player_id": e.get("player_id"),
                "name": e.get("name"),
                "overall": e.get("overall"),
                "ask_aav_m": e.get("ask_aav_m"),
                "best_offer_m": e.get("best_offer_m"),
                "offer_count": e.get("offer_count"),
                "state": e.get("state"),
                "reason": e.get("reason"),
            })
        # Dedupe by player_id keeping latest
        by_pid = {str(a.get("player_id")): a for a in anomalies if a.get("code") == "elite_ufa_unsigned_late"}
        other = [a for a in anomalies if a.get("code") != "elite_ufa_unsigned_late"]
        session.economy_anomalies = (other + list(by_pid.values()))[-40:]

    # Merge into cpu_fa_signings history
    prev = dict(getattr(session, "cpu_fa_signings", None) or {})
    prev_list = list(prev.get("signings") or [])
    prev_list.extend(all_signings)
    prev["signings"] = prev_list
    prev["count"] = len(prev_list)
    session.cpu_fa_signings = prev
    session.cpu_fa_wave = int(getattr(session, "cpu_fa_wave", 0) or 0) + days

    return {
        "ok": True,
        "days_advanced": days,
        "day": int(book.get("day") or 0),
        "signings": all_signings,
        "offers": all_offers,
        "day_summaries": day_summaries,
        "decision_snapshot": _decision_snapshot(book),
        "economy_anomalies": list(getattr(session, "economy_anomalies", None) or [])[-8:],
    }


def _decision_snapshot(book: Dict[str, Any]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    samples: Dict[str, List[Dict[str, Any]]] = {}
    for e in (book.get("entries") or {}).values():
        st = str(e.get("state") or "")
        counts[st] = counts.get(st, 0) + 1
        if st == STATE_SIGNED:
            continue
        bucket = samples.setdefault(st, [])
        if len(bucket) < 4:
            bucket.append({
                "player_id": e.get("player_id"),
                "name": e.get("name"),
                "reason": e.get("reason"),
                "ask_aav_m": e.get("ask_aav_m"),
                "best_offer_m": e.get("best_offer_m"),
                "offer_count": e.get("offer_count"),
                "days_on_market": e.get("days_on_market"),
                "urgency": e.get("urgency"),
            })
    return {"counts": counts, "samples": samples}


def record_user_fa_offer(
    session: Any,
    *,
    player_id: str,
    aav_m: float,
    years: int,
    ntc: bool = False,
    nmc: bool = False,
    status: str = "pending",
) -> None:
    """Stamp the user's FA offer into the living market book (for board + wire)."""
    book = ensure_fa_market_book(session)
    entries = book.get("entries") or {}
    pid = str(player_id or "")
    entry = entries.get(pid)
    if not isinstance(entry, dict):
        return
    user_tid = str(getattr(session, "user_team_id", "") or "")
    user_team = (getattr(session, "team_by_id", None) or {}).get(user_tid)
    team_name = str(
        getattr(user_team, "name", None) or getattr(user_team, "city", None) or "Your club"
    )
    team_abbrev = str(
        getattr(user_team, "abbreviation", None)
        or getattr(user_team, "abbrev", None)
        or "YOU"
    ).upper()
    day = int(book.get("day") or getattr(session, "fa_market_day", 0) or 0)
    offer = {
        "team_id": user_tid,
        "team_name": team_name,
        "team_abbrev": team_abbrev,
        "aav_m": round(float(aav_m or 0), 3),
        "years": max(1, int(years or 1)),
        "day": day,
        "ntc": bool(ntc),
        "nmc": bool(nmc),
        "is_user": True,
    }
    offers = [o for o in list(entry.get("offers") or []) if str(o.get("team_id")) != user_tid]
    offers.append(offer)
    entry["offers"] = offers[-12:]
    entry["offer_count"] = len(entry["offers"])
    entry["best_offer_m"] = round(
        max(float(entry.get("best_offer_m") or 0), float(aav_m or 0)), 3
    )
    if status == "accepted":
        entry["state"] = STATE_SIGNED
        entry["reason"] = "Signed with your club"
    else:
        entry["state"] = STATE_EVALUATING
        entry["reason"] = "Evaluating your offer"
        entry["evaluate_until_day"] = day + max(1, int(entry.get("patience", 0.5) * 3) or 1)
    log = list(book.get("log") or [])
    if status == "accepted":
        log.append({
            "kind": "signing",
            "text": (
                f"{team_name} signs {entry.get('name') or pid} · "
                f"{offer['aav_m']}M × {offer['years']}y"
            ),
        })
    else:
        log.append({
            "kind": "offer",
            "text": (
                f"{team_name} tables {offer['aav_m']}M × {offer['years']}y "
                f"for {entry.get('name') or pid} — decision pending"
            ),
        })
    book["log"] = log[-40:]
    book["entries"] = entries
    session.fa_market_book = book


def sign_with_best_cpu_rival(
    session: Any,
    player: Any,
    rivals: List[Dict[str, Any]],
    *,
    path: str = "outbid",
) -> Optional[Dict[str, Any]]:
    """He took a better CPU offer over the user's: close it with that club.

    Walks the rival list (best value first) until a club can still fit the deal.
    Returns the signing row, or None when no rival can close.
    """
    sim = getattr(session, "sim", None)
    league = getattr(sim, "league", None)
    if league is None:
        return None
    season_year = int(getattr(session, "season_calendar_year", 2025) or 2025)
    team_by_id = {
        str(_get(t, "team_id", "") or _get(t, "id", "")): t
        for t in list(_get(league, "teams", None) or [])
    }
    user_tid = str(getattr(session, "user_team_id", "") or "")
    book = ensure_fa_market_book(session)
    pid = str(_player_id(player))
    entry = (book.get("entries") or {}).get(pid) or {}
    for offer in rivals[:4]:
        tid = str(offer.get("team_id") or "")
        team = team_by_id.get(tid)
        if team is None or tid == user_tid:
            continue
        aav = round(float(offer.get("aav_m") or 0.0), 3)
        years = max(1, int(offer.get("years") or 1))
        try:
            _ctx = evaluate_team_position_needs(team, league, getattr(session, "sim", None), season_year=season_year)
            _room = max(float(_ctx.get("cap_space_m", 0) or 0), float(_ctx.get("spendable_cap_space_m", 0) or 0))
            if _room + 1e-6 < aav:
                continue
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
        result = sign_player_to_team(
            player,
            team,
            league,
            season_year,
            {
                "aav_m": aav,
                "years": years,
                "context": "ufa",
                "force": True,
                "days_on_market": int(entry.get("days_on_market") or 0),
                "offer_count": int(entry.get("offer_count") or 0),
                "ntc": bool(offer.get("ntc")),
                "nmc": bool(offer.get("nmc")),
            },
        )
        if not result.get("ok"):
            continue
        team_name = str(_get(team, "name", "") or _get(team, "city", "") or tid)
        team_abbrev = str(_get(team, "abbreviation", None) or _get(team, "abbrev", None) or "").upper()
        day = int(book.get("day") or 0)
        if isinstance(entry, dict):
            entry["state"] = STATE_SIGNED
            entry["reason"] = f"Signed with {team_name}"
            entry["signed_aav_m"] = aav
            entry["signed_years"] = years
            entry["signed_team_id"] = tid
            entry["signed_team_name"] = team_name
        row = {
            "team_id": tid,
            "team_name": team_name,
            "team_abbrev": team_abbrev,
            "player_id": pid,
            "name": _player_name(player),
            "aav_m": aav,
            "years": years,
            "position": _position_bucket(player),
            "overall": round(_player_ovr(player)),
            "day": day,
            "decision_path": "Took a better offer than yours" if path == "outbid" else "Won the live bidding",
            "why": fa_signing_why(session, player, team, final_aav=float(aav or 0),
                                  offers=(entry.get("offers") if isinstance(entry, dict) else None), path=path),
            "text": f"{team_name} signs {_player_name(player)} · {aav}M × {years}y",
        }
        peers = list(book.get("peer_signings") or [])
        peers.append(row)
        book["peer_signings"] = peers[-40:]
        log = list(book.get("log") or [])
        log.append({"kind": "signing", "text": row["text"]})
        book["log"] = log[-48:]
        cpu = getattr(session, "cpu_fa_signings", None)
        if not isinstance(cpu, dict):
            cpu = {"signings": []}
            session.cpu_fa_signings = cpu
        cpu.setdefault("signings", []).append({**row, "source": "outbid_user" if path == "outbid" else "live_event"})
        session.fa_market_book = book
        _mystery_box_reveal_check(session, book)
        return row
    return None


def mark_fa_player_signed(session: Any, player_id: str) -> None:
    book = getattr(session, "fa_market_book", None)
    if not isinstance(book, dict):
        return
    entries = book.get("entries") or {}
    pid = str(player_id or "")
    entry = entries.get(pid)
    if isinstance(entry, dict):
        entry["state"] = STATE_SIGNED
        entry["reason"] = "Signed"
    # Drop from live book next ensure — keep signed marker until pool drops them
    book["entries"] = entries
    session.fa_market_book = book
    _mystery_box_reveal_check(session, book)


#: Chance a free-agency period opens with one "mystery box" UFA (hidden true ratings).
MYSTERY_BOX_FA_CHANCE = 0.35
_MYSTERY_OUTCOMES = (("gem", 0.30, 7), ("as_listed", 0.50, 0), ("dud", 0.20, -5))


def _maybe_seed_mystery_box_fa(session: Any, book: Dict[str, Any]) -> None:
    """Goofy: on FA opening day one unremarkable UFA becomes a mystery box.

    His listed OVR stays the pre-roll number; his real ratings shift (gem +7,
    dud -5 per rating) and are revealed in the news when someone signs him.
    """
    if not getattr(session, "goofy_events_enabled", True) or book.get("mystery_box"):
        return
    import random
    import zlib

    season = int(getattr(session, "season_calendar_year", 0) or 0)
    rng = random.Random(zlib.crc32(f"goofy_mystery_fa|{season}|{getattr(session, 'user_team_id', '')}".encode()))
    if rng.random() >= MYSTERY_BOX_FA_CHANCE:
        book["mystery_box"] = {"none": True}
        return
    league = getattr(getattr(session, "sim", None), "league", None)
    pool = []
    for p in _iter_domestic_fa_pool(league):
        ovr = _player_ovr(p)
        if 62 <= ovr <= 76 and 23 <= _fa_age(p) <= 31 and isinstance(getattr(p, "ratings", None), dict):
            pool.append(p)
    if not pool:
        book["mystery_box"] = {"none": True}
        return
    player = rng.choice(sorted(pool, key=_player_id))
    listed = int(round(_player_ovr(player)))
    u = rng.random()
    outcome, delta = "as_listed", 0
    acc = 0.0
    for name, w, d in _MYSTERY_OUTCOMES:
        acc += w
        if u < acc:
            outcome, delta = name, d
            break
    if delta:
        ratings = player.ratings
        for k in list(ratings.keys()):
            try:
                ratings[k] = int(max(25, min(95, int(float(ratings[k])) + delta)))
            except (TypeError, ValueError):
                continue
        try:
            from app.sim_engine.entities.player import persist_recomputed_ovr

            persist_recomputed_ovr(player)
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    try:
        setattr(player, "_mystery_box", outcome)
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)
    ident = getattr(player, "identity", None)
    name = str(getattr(ident, "name", "") or getattr(player, "name", "") or "Unknown")
    book["mystery_box"] = {
        "player_id": _player_id(player), "name": name, "listed_ovr": listed,
        "outcome": outcome, "delta": delta, "revealed": False,
    }
    _mystery_box_story(
        session, f"opening:{_player_id(player)}",
        f"Mystery box on the market: {name}",
        f"Nobody can agree on {name}. Scouts list him at {listed} OVR, his agent calls him 'a generational talent', "
        "and his former coach just laughed. His real ratings stay hidden until someone signs him.",
        _player_id(player),
    )


def _mystery_box_story(session: Any, key: str, headline: str, details: str, pid: str, team_id: str = "") -> None:
    try:
        from services.franchise_sim import _record_storyline

        _record_storyline(session, {
            "id": f"story:goofy:mystery_fa:{key}",
            "type": "league",
            "kind": "goofy",
            "category": "free_agency",
            "headline": headline,
            "details": details,
            "summary": details,
            "player_id": pid,
            "team_id": team_id,
            "team": team_id,
            "priority": "MEDIUM",
            "date": str(getattr(session, "season_calendar_year", "") or ""),
            "goofy": True,
        })
    except Exception:
        _swallowed_log.debug("suppressed exception", exc_info=True)


def _mystery_box_reveal_check(session: Any, book: Dict[str, Any]) -> None:
    mb = book.get("mystery_box") if isinstance(book, dict) else None
    if not isinstance(mb, dict) or mb.get("none") or mb.get("revealed"):
        return
    pid = str(mb.get("player_id") or "")
    entry = (book.get("entries") or {}).get(pid)
    if not isinstance(entry, dict) or entry.get("state") != STATE_SIGNED:
        return
    mb["revealed"] = True
    player = entry.get("player_ref")
    team_id = str(getattr(player, "team_id", "") or "") if player is not None else ""
    true_ovr = int(round(_player_ovr(player))) if player is not None else int(mb.get("listed_ovr") or 0)
    name = str(mb.get("name") or "The mystery free agent")
    if mb.get("outcome") == "gem":
        head, body = f"Mystery box opened: {name} is a GEM", f"Listed at {mb.get('listed_ovr')}, he is actually {true_ovr} OVR. Somebody just won free agency."
    elif mb.get("outcome") == "dud":
        head, body = f"Mystery box opened: {name} is... a dud", f"Listed at {mb.get('listed_ovr')}, he is actually {true_ovr} OVR. The receipt has been misplaced."
    else:
        head, body = f"Mystery box opened: {name} is exactly as advertised", f"{true_ovr} OVR, same as the label said. Anticlimactic."
    _mystery_box_story(session, f"reveal:{pid}", head, body, pid, team_id)


def annotate_fa_rows_with_decisions(
    session: Any,
    rows: List[Dict[str, Any]],
    *,
    light: bool = False,
) -> List[Dict[str, Any]]:
    """Stamp decision state onto FA board rows for the UI.

    ``light=True`` (Wire list): book asks, offers, decision chips — no per-row
    ``fa_board_terms`` / destination-fit / offer-value ranking. Detail GET still
    builds the full interest breakdown.
    """
    book = getattr(session, "fa_market_book", None) or {}
    entries = book.get("entries") or {}
    user_tid = str(getattr(session, "user_team_id", "") or "")
    # Overlay pending user negotiations so the board matches the signing desk.
    neg_map = getattr(session, "resign_negotiations", None) or {}
    if isinstance(neg_map, dict):
        for pid, neg in neg_map.items():
            if not isinstance(neg, dict):
                continue
            pending = neg.get("pending_offer")
            if not isinstance(pending, dict):
                continue
            ctx = str(pending.get("context") or "").lower()
            if ctx and ctx not in ("ufa", "free_agency", "fa"):
                continue
            entry = entries.get(str(pid))
            if not isinstance(entry, dict):
                continue
            if entry.get("state") == STATE_SIGNED:
                continue
            entry["state"] = STATE_EVALUATING
            entry["reason"] = "Evaluating your offer"
            # Ensure a user offer chip exists for logos / competing board.
            offers = list(entry.get("offers") or [])
            if not any(str(o.get("team_id")) == user_tid for o in offers):
                user_team = (getattr(session, "team_by_id", None) or {}).get(user_tid)
                offers.append({
                    "team_id": user_tid,
                    "team_name": str(getattr(user_team, "name", None) or "Your club"),
                    "team_abbrev": str(
                        getattr(user_team, "abbreviation", None)
                        or getattr(user_team, "abbrev", None)
                        or "YOU"
                    ).upper(),
                    "aav_m": pending.get("aav_m"),
                    "years": pending.get("years"),
                    "day": int(book.get("day") or 0),
                    "ntc": bool(pending.get("ntc")),
                    "nmc": bool(pending.get("nmc")),
                    "is_user": True,
                })
                entry["offers"] = offers
                entry["offer_count"] = len(offers)
            entries[str(pid)] = entry
        book["entries"] = entries
        session.fa_market_book = book
    team_by_id = getattr(session, "team_by_id", None) or {}
    user_team = team_by_id.get(user_tid)
    user_ctx = None
    if user_team is not None:
        try:
            user_ctx = evaluate_team_position_needs(
                user_team,
                getattr(getattr(session, "sim", None), "league", None),
                getattr(session, "sim", None),
                season_year=int(getattr(session, "season_calendar_year", 2025) or 2025),
            )
        except Exception:
            user_ctx = None
    out = []
    pot_by_id: Dict[str, Any] = {}
    # Full pool potential backfill is O(FA). Skip on the light Wire list — potential
    # is already on most rows from _build_free_agent_row.
    if (not light) and any(r.get("potential") in (None, "") for r in rows):
        try:
            from app.sim_engine.economy.player_value import player_ovr_display, player_potential_display

            _lg = getattr(getattr(session, "sim", None), "league", None)
            for _p in _iter_fa_market_pool(_lg, session, include_overseas=True):
                _o = player_ovr_display(_p)
                pot_by_id[str(getattr(_p, "id", "") or "")] = int(round(max(_o, player_potential_display(_p, ovr_display=_o))))
        except Exception:
            pot_by_id = {}
    for row in rows:
        r = dict(row)
        pid = str(r.get("player_id") or r.get("id") or r.get("playerId") or "")
        if pid and not r.get("player_id"):
            r["player_id"] = pid
        if r.get("potential") in (None, "") and pid in pot_by_id:
            r["potential"] = pot_by_id[pid]
        e = entries.get(pid)
        if e:
            offers_raw = list(e.get("offers") or [])
            # Latest offer per club, sorted by AAV desc.
            by_team: Dict[str, Dict[str, Any]] = {}
            for o in offers_raw:
                tid = str(o.get("team_id") or "")
                if not tid:
                    continue
                prev = by_team.get(tid)
                if prev is None or float(o.get("aav_m") or 0) >= float(prev.get("aav_m") or 0):
                    team_obj = team_by_id.get(tid)
                    abbrev = str(
                        o.get("team_abbrev")
                        or (getattr(team_obj, "abbreviation", None) if team_obj is not None else None)
                        or (getattr(team_obj, "abbrev", None) if team_obj is not None else None)
                        or tid[:3]
                    ).upper()
                    name = str(
                        o.get("team_name")
                        or (getattr(team_obj, "name", None) if team_obj is not None else None)
                        or tid
                    )
                    by_team[tid] = {
                        "team_id": tid,
                        "team_abbrev": abbrev,
                        "team_name": name,
                        "aav_m": o.get("aav_m"),
                        "years": o.get("years"),
                        "day": o.get("day"),
                        "ntc": bool(o.get("ntc")),
                        "nmc": bool(o.get("nmc")),
                        "is_user": tid == user_tid,
                    }
            competing = sorted(
                by_team.values(),
                key=lambda x: -float(x.get("aav_m") or 0),
            )
            # Rank by player value only on the full annotate path (detail / ticks).
            if (not light) and e.get("player_ref") is not None and competing:
                try:
                    for c in competing:
                        c["value"] = round(fa_offer_value(
                            session, e["player_ref"], str(c["team_id"]), float(c.get("aav_m") or 0), int(c.get("years") or 1)
                        ), 3)
                    competing.sort(key=lambda x: -float(x.get("value") or 0))
                    top_v = float(competing[0].get("value") or 0) or 1.0
                    for i, c in enumerate(competing):
                        c["value_pct"] = round(100.0 * float(c.get("value") or 0) / top_v, 1)
                        c["value_rank"] = i + 1
                    r["offer_leader"] = {
                        "team_id": competing[0]["team_id"], "team_abbrev": competing[0]["team_abbrev"],
                        "team_name": competing[0]["team_name"], "is_user": bool(competing[0].get("is_user")),
                        "aav_m": competing[0].get("aav_m"), "years": competing[0].get("years"),
                    }
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            elif competing:
                r["offer_leader"] = {
                    "team_id": competing[0]["team_id"], "team_abbrev": competing[0]["team_abbrev"],
                    "team_name": competing[0]["team_name"], "is_user": bool(competing[0].get("is_user")),
                    "aav_m": competing[0].get("aav_m"), "years": competing[0].get("years"),
                }
            # Decision meter: how close his urgency is to his patience (1.0 = ready to sign).
            _urg = float(e.get("urgency") or 0.0)
            _pat = float(e.get("patience") or 0.5)
            r["decision_meter"] = round(max(0.0, min(1.0, _urg / max(0.05, _pat))), 2)
            _st = str(e.get("state") or "")
            r["decision_mood"] = (
                "signing" if _st == STATE_LEANING
                else "you" if _st == STATE_EVALUATING and str(e.get("reason") or "").startswith("Evaluating your")
                else "holding" if _st == STATE_HOLDING
                else "weighing" if int(e.get("offer_count") or 0) > 0
                else "waiting"
            )
            if isinstance(neg_map, dict) and isinstance(neg_map.get(pid), dict):
                _po = neg_map[pid].get("pending_offer")
                if isinstance(_po, dict) and _po.get("resolve_days") is not None:
                    r["your_offer_answer_in"] = max(0, int(_po.get("resolve_days") or 0) - int(_po.get("days_held") or 0))
            r["decision_state"] = e.get("state")
            r["decision_reason"] = e.get("reason")
            r["market_offers"] = int(e.get("offer_count") or 0)
            r["best_offer_m"] = e.get("best_offer_m")
            r["ask_aav_m"] = e.get("ask_aav_m") or r.get("ask_aav_m") or r.get("asking_aav") or r.get("askingAav")
            _pl_terms = e.get("player_ref")
            if (not light) and _pl_terms is not None and "attr" not in r:
                try:
                    from services.franchise_sim import player_attr_summary

                    r["attr"] = player_attr_summary(_pl_terms)
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            if (not light) and _pl_terms is not None:
                try:
                    from services.contract_economy import fa_board_terms

                    terms = fa_board_terms(
                        _pl_terms,
                        user_team,
                        getattr(getattr(session, "sim", None), "league", None),
                        board_ask_m=float(e.get("ask_aav_m") or 0.0),
                        days_on_market=int(e.get("days_on_market") or 0),
                    )
                    r["ask_aav_m"] = terms["ask_aav_m"]
                    r["askingAav"] = r["asking_aav"] = terms["ask_aav_m"]
                    r["askingTerm"] = r["asking_term"] = terms["ask_years"]
                    r["wants_clause"] = terms["wants_clause"]
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            elif e.get("ask_aav_m") is not None:
                r["askingAav"] = r["asking_aav"] = e.get("ask_aav_m")
            r["asking_aav_m"] = r.get("ask_aav_m")
            r["min_acceptable_aav_m"] = e.get("fair_aav_m")
            r["ideal_aav_m"] = e.get("ask_aav_m")
            r["days_on_market"] = e.get("days_on_market")
            r["market_urgency"] = e.get("urgency")
            r["patience"] = e.get("patience")
            r["market_interest"] = (
                "high" if int(e.get("offer_count") or 0) >= 3
                else ("medium" if int(e.get("offer_count") or 0) >= 1 else "low")
            )
            r["competing_clubs"] = len(competing)
            r["competing_offers"] = competing[:8]
            r["interested_teams"] = [
                {"team_id": c["team_id"], "team_abbrev": c["team_abbrev"], "team_name": c["team_name"]}
                for c in competing[:6]
            ]
            ask = float(r.get("ask_aav_m") or r.get("askingAav") or 1)
            ovr = float(r.get("overall") or r.get("ovr") or 70)
            age = int(r.get("age") or 28)
            if ovr < 74:
                user_interest = 72.0 + min(20.0, (74.0 - ovr) * 1.2)
            else:
                user_interest = 58.0 - min(18.0, (ovr - 74.0) * 1.0)
            if age >= 33:
                user_interest += 8.0
            pref = str(r.get("position") or "").upper()
            if user_ctx and pref:
                need = float((user_ctx.get("need_score") or {}).get(pref, 0) or 0)
                user_interest += need * 18.0
            if (not light) and _pl_terms is not None and user_team is not None:
                try:
                    from services.contract_economy import player_destination_factors

                    fit = player_destination_factors(
                        _pl_terms, user_team, getattr(getattr(session, "sim", None), "league", None)
                    )
                    user_interest += float(fit.get("score") or 0.0)
                    r["interest_factors"] = list(fit.get("factors") or [])
                    r["destination_fit"] = fit
                except Exception:
                    _swallowed_log.debug("suppressed exception", exc_info=True)
            user_offer = next((c for c in competing if c.get("is_user")), None)
            if user_offer:
                ratio = float(user_offer.get("aav_m") or 0) / max(ask, 0.25)
                user_interest += max(-12.0, min(18.0, (ratio - 0.9) * 40.0))
                r["your_offer_rank"] = next(
                    (i + 1 for i, c in enumerate(competing) if c.get("is_user")), None
                )
                if (not light) and _pl_terms is not None:
                    try:
                        st = user_fa_offer_standing(
                            session,
                            _pl_terms,
                            float(user_offer.get("aav_m") or 0),
                            int(user_offer.get("years") or 1),
                        )
                        if st.get("rival") is not None:
                            m_ratio = float(st.get("ratio") or 0)
                            r["your_offer_leads"] = m_ratio >= 1.0
                            r["match_aav_m"] = st.get("match_aav_m")
                            if m_ratio < 1.0:
                                user_interest -= min(26.0, (1.0 - m_ratio) * 130.0)
                    except Exception:
                        _swallowed_log.debug("suppressed exception", exc_info=True)
            if user_interest > 70.0:
                user_interest = 70.0 + 30.0 * math.tanh((user_interest - 70.0) / 40.0)
            r["interest_to_user"] = round(max(5.0, min(97.0, user_interest)), 1)
            r["interest_to_user_label"] = (
                "High" if user_interest >= 70 else ("Low" if user_interest < 45 else "Medium")
            )
            r["sign_likelihood"] = round(
                max(0.05, min(0.95, float(e.get("urgency") or 0.1) * 0.55 + (user_interest / 100.0) * 0.45)),
                2,
            )
        # Former club identity for logos.
        prev = r.get("previous_team") or r.get("current_team") or r.get("last_team")
        if prev and not r.get("previous_team"):
            r["previous_team"] = prev
        if not r.get("previous_team_abbrev"):
            token = str(prev or "")
            if len(token) <= 4 and token.isalpha():
                r["previous_team_abbrev"] = token.upper()
            else:
                # Try match against session teams by name.
                matched = None
                for tid, tm in team_by_id.items():
                    name = str(getattr(tm, "name", "") or "")
                    if name and name.lower() == token.lower():
                        matched = tm
                        break
                if matched is not None:
                    r["previous_team_abbrev"] = str(
                        getattr(matched, "abbreviation", None)
                        or getattr(matched, "abbrev", None)
                        or ""
                    ).upper()
                    r["previous_team_id"] = str(
                        getattr(matched, "team_id", None) or getattr(matched, "id", "") or ""
                    )
        if not light:
            try:
                _pl = _fa_player_by_id(session, pid)
                if _pl is not None:
                    from services.league_governance import fa_bonus_demand_pct

                    _want = float(fa_bonus_demand_pct(_pl, getattr(getattr(session, "sim", None), "league", None)) or 0.0)
                    if _want > 0:
                        r["bonus_demand_pct"] = round(_want, 3)
                        r["bonus_demand_label"] = f"Wants {_want:.0%} as signing bonus"
            except Exception:
                _swallowed_log.debug("suppressed exception", exc_info=True)
        # Goofy mystery box: the board shows the listed (pre-roll) OVR, not the truth.
        _mb = book.get("mystery_box") if isinstance(book, dict) else None
        if isinstance(_mb, dict) and not _mb.get("revealed") and str(_mb.get("player_id") or "") == pid:
            listed = _mb.get("listed_ovr")
            for key in ("overall", "ovr"):
                if key in r:
                    r[key] = listed
            r["mystery_box"] = True
            r["mystery_label"] = "Mystery Box: true ratings hidden until he signs"
            if r.get("name"):
                r["name"] = f"{r['name']} (Mystery Box)"
        out.append(r)
    return out


def _fa_player_by_id(session: Any, pid: str) -> Any:
    cache = getattr(session, "_fa_player_lookup_cache", None)
    league = getattr(getattr(session, "sim", None), "league", None)
    # Validity from the raw pool lists (cheap). Checking it by rebuilding the pruned pool ran
    # a league-wide ownership scan per lookup: ~880 lookups = ~6 s per desk build.
    dom = _get(league, "free_agents", None) or [] if league is not None else []
    ovs = _get(league, "overseas_free_agents", None) or [] if league is not None else []
    day = int(getattr(session, "fa_market_day", 0) or 0)
    key = (id(dom), len(dom), id(ovs), len(ovs), day >= 10)
    if not isinstance(cache, dict) or cache.get("_key") != key:
        cache = {"_key": key}
        pool = list(_iter_fa_market_pool(league, session) or [])
        for p in pool:
            cache[str(_player_id(p))] = p
        try:
            session._fa_player_lookup_cache = cache
        except Exception:
            _swallowed_log.debug("suppressed exception", exc_info=True)
    return cache.get(str(pid))
