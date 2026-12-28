"""CPU clubs calling the user with trade offers (C7).

Every so often a CPU club with a need phones about one of the user's players. The
offer is built by the Trade Finder against that one partner, so it is a deal the
partner's GM really accepts today. Offers sit in ``session.cpu_inbound_trade_offers``
for a few days, show up as a popup and in the Trade Hub, and expire on their own.
"""

from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

OFFER_LIFETIME_DAYS = 5
MAX_ACTIVE_OFFERS = 10
BASE_DAILY_CHANCE = 0.55  # a call most days, not every day
DEADLINE_DAILY_CHANCE = 0.85  # deadline week: the phone is busy
SECOND_CALL_CHANCE = 0.25  # now and then a second call the same day
# A club that overpays ("offer you can't refuse") is rare: a few a season, never back to back.
DESPERATE_CALL_CHANCE = 0.04
DESPERATE_CALL_CHANCE_DEADLINE = 0.08
DESPERATE_COOLDOWN_DAYS = 25
# Spread the calls around the league: a club that just called waits, and repeat callers fade.
CALLER_COOLDOWN_DAYS = 10
CALLER_SEASON_SOFT_CAP = 4
LOWBALL_CALL_CHANCE = 0.22  # share of the rest where they ask you to give up far more (was 0.55: most calls were lowballs)
LOWBALL_FLOOR_RATIO = 2.0  # never worse than 50 cents on the dollar
LOWBALL_UNTOUCHABLE_VALUE = 280.0  # "Franchise" tier: nobody lowballs for these
FAIR_CALL_CHANCE = 0.35
WANTS_PLAYER_MAX_BUILDS = 3
SHOP_MAX_VALUE = 280.0  # clubs don't phone around shopping franchise-tier players  # finder calls per "wants your player" attempt  # normal calls where the club pays full value, not a lowball


def _cursor(session: Any) -> int:
    return int(getattr(session, "calendar_cursor", 0) or getattr(session, "calendar_idx", 0) or 0)


_REGULAR_PHASES = ("regular", "regular_season", "in_season")
_CLOSED_PHASES = ("playoff_ready", "playoffs", "postseason")


def _deadline_idx(session: Any) -> Optional[int]:
    """Calendar index of deadline day (trades still allowed while the cursor is on it)."""
    try:
        from services.franchise_sim import _calendar_trade_deadline_index

        idx = _calendar_trade_deadline_index(session)
        if idx is not None:
            return int(idx)
    except Exception:
        _log.debug("deadline index lookup failed", exc_info=True)
    league = getattr(getattr(session, "sim", None), "league", None)
    pub = getattr(league, "_trade_deadline_day_idx", None)
    try:
        return int(pub) if pub is not None else None
    except (TypeError, ValueError):
        return None


def trading_closed_for_calls(session: Any, cursor: Optional[int] = None) -> bool:
    """True from the day after the trade deadline until trading reopens in the offseason
    (draft / summer). No club phones with an NHL deal then, and open calls are dead."""
    phase = str(getattr(session, "phase", "") or "").lower()
    if phase in _CLOSED_PHASES:
        return True
    if phase in _REGULAR_PHASES:
        dl = _deadline_idx(session)
        cur = _cursor(session) if cursor is None else int(cursor)
        if dl is not None and cur > dl:
            return True
    return False


def prune_dead_trade_call_popups(session: Any, live_ids: Optional[set] = None) -> int:
    """Drop queued trade-call popups whose offer can no longer be taken (expired at the
    deadline, declined, accepted, or its players moved). A call made on deadline day used
    to pop up the morning after the deadline, when no deal could be made."""
    pending = list(getattr(session, "pending_ui_popups", None) or [])
    if not pending:
        return 0
    if live_ids is None:
        live_ids = {str(o.get("offer_id")) for o in active_inbound_offers(session, _prune_popups=False)}
    keep = []
    dropped = 0
    for p in pending:
        offer = p.get("trade_offer") if isinstance(p, dict) else None
        oid = str((offer or {}).get("offer_id") or "") if isinstance(offer, dict) else ""
        if oid and oid not in live_ids:
            dropped += 1
            continue
        keep.append(p)
    if dropped:
        session.pending_ui_popups = keep
    return dropped


def _ovr(p: Any) -> float:
    """Shown overall. Player.ovr is a method, so a plain attribute read is always 0
    and no club ever looks like it needs the user."""
    try:
        from services.lineup_integrity import player_ovr

        return float(player_ovr(p) or 0.0)
    except Exception:
        return 0.0


def _pos(p: Any) -> str:
    raw = getattr(p, "position", None)
    if raw is None:
        raw = getattr(getattr(p, "identity", None), "position", "")
    return str(getattr(raw, "value", raw) or "")


def active_inbound_offers(session: Any, *, _prune_popups: bool = True) -> List[Dict[str, Any]]:
    """Live offers, pruned of expired ones and ones whose assets have moved."""
    now = _cursor(session)
    rows = list(getattr(session, "cpu_inbound_trade_offers", None) or [])
    if rows and trading_closed_for_calls(session, now):
        # Past the deadline (or in the playoffs): every open call is dead.
        for o in rows:
            if isinstance(o, dict) and str(o.get("status") or "open") == "open":
                o["status"] = "expired"
        session.cpu_inbound_trade_offers = []
        if _prune_popups:
            prune_dead_trade_call_popups(session, set())
        return []
    league = getattr(getattr(session, "sim", None), "league", None)
    owners: Dict[str, str] = {}
    for t in list(getattr(league, "teams", None) or []):
        tid = str(getattr(t, "team_id", ""))
        for attr in ("roster", "ahl_roster", "prospect_pool"):
            for p in list(getattr(t, attr, None) or []):
                owners[str(getattr(p, "id", ""))] = tid
    keep: List[Dict[str, Any]] = []
    user_tid = str(getattr(session, "user_team_id", "") or "")
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    pick_cache: Dict[str, set] = {}

    def _owns_pick(tid: str, pick_id: str) -> bool:
        # A pick the user (or the caller) has since traded away left the call open, and
        # accepting it failed on the desk. Picks were never checked, only players.
        if tid not in pick_cache:
            try:
                from app.sim_engine.trades.trade_pick_registry import serialize_team_picks

                pick_cache[tid] = {str(r.get("pick_id")) for r in serialize_team_picks(league, tid) or []}
            except Exception:
                pick_cache[tid] = set()
        return not pick_cache[tid] or str(pick_id) in pick_cache[tid]

    for o in rows:
        if int(o.get("expires_day", -1)) < now or o.get("status") in ("declined", "accepted"):
            continue
        # The calendar cursor resets each season, so last year's offers looked "unexpired"
        # forever and filled every slot — no new calls came in year 2.
        if int(o.get("season_year", season) or season) != season:
            continue
        ok = True
        for a in list(o.get("user_gives") or []):
            if a.get("type") == "player" and owners.get(str(a.get("id"))) != user_tid:
                ok = False
        for a in list(o.get("user_gets") or []):
            if a.get("type") == "player" and owners.get(str(a.get("id"))) != str(o.get("partner_team_id")):
                ok = False
        if ok and league is not None:
            for side, tid in (("user_gives", user_tid), ("user_gets", str(o.get("partner_team_id")))):
                for a in list(o.get(side) or []):
                    if a.get("type") == "pick" and not _owns_pick(tid, str(a.get("pick_id") or a.get("id") or "")):
                        ok = False
        if ok:
            keep.append(o)
    session.cpu_inbound_trade_offers = keep
    if _prune_popups:
        prune_dead_trade_call_popups(session, {str(o.get("offer_id")) for o in keep})
    return keep


def inbound_offers_for_ui(session: Any) -> List[Dict[str, Any]]:
    """Open calls with today's stat lines (done on read, not in the daily tick)."""
    keep = active_inbound_offers(session)
    try:
        from services.trade_finder import enrich_offer_stats

        enrich_offer_stats(session, keep)
    except Exception:
        _log.debug("inbound stat refresh failed", exc_info=True)
    return keep


def _asset_key(asset: Any) -> tuple:
    if not isinstance(asset, dict):
        return ("", "", 0)
    aid = str(asset.get("id") or asset.get("pick_id") or "")
    if aid.startswith("NHL_"):
        aid = aid[4:]
    try:
        retained = int(asset.get("retained") or asset.get("retained_pct") or 0)
    except (TypeError, ValueError):
        retained = 0
    return (str(asset.get("type") or "player").lower(), aid, retained)


def _side_key(assets: Any) -> tuple:
    return tuple(sorted(_asset_key(a) for a in list(assets or []) if isinstance(a, dict) and _asset_key(a)[1]))


def _loose_side_key(assets: Any) -> tuple:
    """(type, id) only: retention is checked separately so a re-built package still matches."""
    return tuple(sorted((k[0], k[1]) for k in (_asset_key(a) for a in list(assets or []) if isinstance(a, dict)) if k[1]))


def _retention_ok(sent: Any, offered: Any) -> bool:
    """The user may retain more than the offer had (better for the partner), not less."""
    want = {_asset_key(a)[1]: _asset_key(a)[2] for a in list(offered or []) if isinstance(a, dict)}
    for a in list(sent or []):
        k = _asset_key(a)
        if k[1] in want and k[2] < want[k[1]]:
            return False
    return True


def _games_out(session: Any, pid: str) -> int:
    try:
        from services.contract_economy import _find_player_in_league

        p, _t = _find_player_in_league(getattr(getattr(session, "sim", None), "league", None), str(pid))
    except Exception:
        return 0
    if p is None:
        return 0
    try:
        g = int(getattr(p, "_world_injury_games_remaining", 0) or 0)
    except (TypeError, ValueError):
        g = 0
    if getattr(p, "on_ltir", False):
        g = max(g, 25)
    return g


def _agreement_still_valid(session: Any, offer: Dict[str, Any]) -> bool:
    """An agreed deal is void if a player the user sends got hurt after the GM said yes
    (it used to stand for 14 days: agree, wait for the injury, dump him)."""
    snap = offer.get("injury_snapshot")
    if not isinstance(snap, dict):
        return True
    for a in offer.get("user_gives") or []:
        if str((a or {}).get("type") or "player").lower() not in ("player", "prospect"):
            continue
        pid = str((a or {}).get("id") or "")
        if pid and _games_out(session, pid) > int(snap.get(pid, 0) or 0) + 3:
            return False
    return True


def remember_agreed_packages(session: Any, offers: List[Dict[str, Any]], *, ttl_days: int = 7) -> None:
    """Store packages a CPU club already agreed to (Trade Finder results, desperate offers)."""
    now = _cursor(session)
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    store = [r for r in list(getattr(session, "_agreed_trade_packages", None) or [])
             if int(r.get("expires_day", -1)) >= now and int(r.get("season_year", season)) == season]
    for o in offers or []:
        if not isinstance(o, dict) or not o.get("partner_team_id"):
            continue
        store.append({
            "partner_team_id": str(o.get("partner_team_id")),
            "user_gives": [{k: a.get(k) for k in ("type", "id", "retained")} for a in o.get("user_gives") or []],
            "user_gets": [{k: a.get(k) for k in ("type", "id", "retained")} for a in o.get("user_gets") or []],
            "injury_snapshot": {
                str(a.get("id")): _games_out(session, str(a.get("id")))
                for a in o.get("user_gives") or []
                if isinstance(a, dict) and str(a.get("type") or "player").lower() in ("player", "prospect") and a.get("id")
            },
            "expires_day": now + int(min(int(ttl_days), 7)),
            "season_year": season,
        })
    session._agreed_trade_packages = store[-200:]


def _matches(offer: Dict[str, Any], assets_by_team: Dict[str, List[Dict[str, Any]]], user_tid: str) -> bool:
    partner = str(offer.get("partner_team_id") or "")
    if not partner or partner not in assets_by_team or user_tid not in assets_by_team:
        return False
    if len(assets_by_team) != 2:
        return False
    if _loose_side_key(assets_by_team.get(partner)) != _loose_side_key(offer.get("user_gives")):
        return False
    if _loose_side_key(assets_by_team.get(user_tid)) != _loose_side_key(offer.get("user_gets")):
        return False
    # Both sides: the user may retain more on what he sends, and may not make the partner
    # retain more on what he gets. Only the sent side was checked, so a Trade Finder deal
    # could be re-sent with the partner eating 50% of every incoming salary, auto-accepted.
    return _retention_ok(assets_by_team.get(partner), offer.get("user_gives")) and _partner_retention_ok(
        assets_by_team.get(user_tid), offer.get("user_gets")
    )


def _partner_retention_ok(gets: Any, offered: Any) -> bool:
    have = {_asset_key(a)[1]: _asset_key(a)[2] for a in list(offered or []) if isinstance(a, dict)}
    for a in list(gets or []):
        k = _asset_key(a)
        if k[2] > have.get(k[1], 0):
            return False
    return True


def package_matches_open_inbound(session: Any, assets_by_team: Dict[str, List[Dict[str, Any]]]) -> bool:
    """True when this package is an open call the partner already agreed to.

    ``assets_by_team`` is keyed by the club that receives each side: the partner
    key is what the user sends, the user key is what the user gets.
    """
    user_tid = str(getattr(session, "user_team_id", "") or "")
    if not user_tid or not isinstance(assets_by_team, dict):
        return False
    now = _cursor(session)
    # Calls on the phone: a day of grace, so an offer that lapsed while the popup sat
    # open is still honoured.
    for offer in list(getattr(session, "cpu_inbound_trade_offers", None) or []):
        if offer.get("status") in ("declined", "accepted"):
            continue
        if int(offer.get("expires_day", -1)) + 1 < now:
            continue
        if _matches(offer, assets_by_team, user_tid):
            return True
    season = int(getattr(session, "season_calendar_year", 0) or 0)
    for offer in list(getattr(session, "_agreed_trade_packages", None) or []):
        if int(offer.get("expires_day", -1)) < now or int(offer.get("season_year", season)) != season:
            continue
        if _matches(offer, assets_by_team, user_tid) and _agreement_still_valid(session, offer):
            return True
    return False


def mark_matching_inbound_accepted(session: Any, assets_by_team: Dict[str, List[Dict[str, Any]]]) -> None:
    """Close the call once the user takes the package the club already offered."""
    user_tid = str(getattr(session, "user_team_id", "") or "")
    rows = list(getattr(session, "cpu_inbound_trade_offers", None) or [])
    changed = False
    for offer in rows:
        if str(offer.get("status") or "open") != "open":
            continue
        if not _matches(offer, assets_by_team or {}, user_tid):
            continue
        offer["status"] = "accepted"
        changed = True
    if changed:
        session.cpu_inbound_trade_offers = rows


def decline_inbound_offer(session: Any, offer_id: str) -> Dict[str, Any]:
    # Declining does not clear the need. It stays until it expires or the club fills it.
    rows = list(getattr(session, "cpu_inbound_trade_offers", None) or [])
    for o in rows:
        if str(o.get("offer_id")) == str(offer_id):
            o["status"] = "declined"
    for row in _call_log(session):
        if str(row.get("offer_id")) == str(offer_id):
            row["declined"] = True
    session.cpu_inbound_trade_offers = rows
    # Close the call's popup on the server too, so it can't come back on the next refresh
    # (also when the offer had already expired: declining a dead call just closes it).
    pending = list(getattr(session, "pending_ui_popups", None) or [])
    left = [
        p for p in pending
        if not (isinstance(p, dict) and isinstance(p.get("trade_offer"), dict)
                and str(p["trade_offer"].get("offer_id") or "") == str(offer_id))
    ]
    closed = [str(p.get("id") or "") for p in pending if p not in left]
    if len(left) != len(pending):
        session.pending_ui_popups = left
    return {"ok": True, "offer_id": str(offer_id), "closed_popups": closed, "offers": inbound_offers_for_ui(session)}


CALL_LOG_KEEP = 400
SAME_SUBJECT_DAYS = 30  # the same club calling about the same name again
ANY_CLUB_SUBJECT_DAYS = 7  # any club calling about a name another club just called about
DECLINED_SUBJECT_DAYS = 60  # you said no: that club doesn't call about him again for two months


def _call_log(session: Any) -> List[Dict[str, Any]]:
    """Every call this save has taken. The open-offer list is pruned when calls expire,
    so the cooldowns that read it (caller cooldown, season cap, repeat-caller fade,
    desperate cooldown) forgot each call the day it lapsed."""
    log = getattr(session, "cpu_inbound_call_log", None)
    if not isinstance(log, list):
        log = []
        try:
            session.cpu_inbound_call_log = log
        except Exception:
            pass
    return log


def _log_call(session: Any, offer: Dict[str, Any], subject_id: str) -> None:
    log = _call_log(session)
    log.append({
        "offer_id": offer.get("offer_id"),
        "season_year": offer.get("season_year"),
        "day": int(offer.get("created_day") or 0),
        "partner": str(offer.get("partner_team_id") or ""),
        "subject": str(subject_id or ""),
        "package": [list(_loose_side_key(offer.get("user_gives"))), list(_loose_side_key(offer.get("user_gets")))],
        "desperate": bool(offer.get("desperate")),
        "lowball": bool(offer.get("lowball")),
    })
    if len(log) > CALL_LOG_KEEP:
        del log[: len(log) - CALL_LOG_KEEP]


def _season_log(session: Any) -> List[Dict[str, Any]]:
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    return [r for r in _call_log(session) if isinstance(r, dict) and int(r.get("season_year") or sy) == sy]


def _caller_history(session: Any) -> Dict[str, List[int]]:
    """Days each club called the user this season (open, expired, accepted or declined)."""
    out: Dict[str, List[int]] = {}
    for r in _season_log(session):
        out.setdefault(str(r.get("partner") or ""), []).append(int(r.get("day") or 0))
    sy = int(getattr(session, "season_calendar_year", 0) or 0)
    logged = {str(r.get("offer_id")) for r in _season_log(session)}
    for o in list(getattr(session, "cpu_inbound_trade_offers", None) or []):
        if not isinstance(o, dict) or int(o.get("season_year") or sy) != sy or str(o.get("offer_id")) in logged:
            continue
        out.setdefault(str(o.get("partner_team_id") or ""), []).append(int(o.get("created_day") or 0))
    return out


def _recent_subject_ids(session: Any, today: int) -> set:
    """Names any club called about in the last week: the phone doesn't ring twice about one guy."""
    return {str(r.get("subject")) for r in _season_log(session) if today - int(r.get("day") or 0) < ANY_CLUB_SUBJECT_DAYS}


def _is_repeat_call(session: Any, offer: Dict[str, Any], partner: str, subject: str, today: int) -> bool:
    """Same club, same name inside a month (two months if you declined), or the exact
    same package again this season: that's a rerun, not a new call."""
    pkg = [list(_loose_side_key(offer.get("user_gives"))), list(_loose_side_key(offer.get("user_gets")))]
    for r in _season_log(session):
        age = today - int(r.get("day") or 0)
        if r.get("package") == pkg:
            return True
        if str(r.get("partner")) == partner and str(r.get("subject")) == subject:
            if age < (DECLINED_SUBJECT_DAYS if r.get("declined") else SAME_SUBJECT_DAYS):
                return True
    return False


def _blocked_callers(session: Any) -> set:
    """Clubs that called in the last CALLER_COOLDOWN_DAYS, or have already called a lot this season."""
    today = _cursor(session)
    out = set()
    for tid, days in _caller_history(session).items():
        if any(today - d < CALLER_COOLDOWN_DAYS for d in days) or len(days) >= CALLER_SEASON_SOFT_CAP + 2:
            out.add(tid)
    return out


def _caller_weight(session: Any, tid: str) -> float:
    n = len(_caller_history(session).get(str(tid), []))
    return 1.0 / (1.0 + 0.6 * n)


def _pick_target(session: Any, user_team: Any, rng: random.Random, deadline_phase: float) -> Optional[Any]:
    roster = sorted(list(getattr(user_team, "roster", None) or []), key=_ovr, reverse=True)
    if len(roster) < 8:
        return None
    # Mostly the middle of the lineup. About a quarter of calls are for a real piece,
    # which is when a desperate club overpays.
    if rng.random() < 0.28:
        pool = roster[1:10]
    else:
        pool = roster[3:18]
    weights = []
    for p in pool:
        w = 1.0
        c = getattr(p, "contract", None)
        yrs = (c.get("years_remaining") if isinstance(c, dict) else getattr(c, "years_remaining", None)) if c is not None else None
        if yrs is not None and int(yrs or 0) <= 1:
            w += 1.5 * deadline_phase  # expiring players are the deadline calls
        if bool(getattr(p, "_trade_demand_active", False)):
            w += 2.0
        weights.append(w)
    if not pool:
        return None
    return rng.choices(pool, weights=weights, k=1)[0]


def _asset_phrase(a: Dict[str, Any]) -> str:
    if a.get("type") == "pick":
        yr, rd = a.get("year"), a.get("round")
        return f"a {yr} round-{rd} pick" if yr else "a pick"
    return str(a.get("name") or "a player")


def _join(items: List[str]) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def _direction(league: Any, team: Any, tid: str) -> str:
    try:
        from services.trade_finder import _direction_bucket

        return _direction_bucket(league, team, tid)
    except Exception:
        return "middle"


def _targeted_ids(active: List[Dict[str, Any]]) -> set:
    out: set = set()
    for o in active:
        for side in ("user_gives", "user_gets"):
            for a in list(o.get(side) or []):
                out.add(str(a.get("id")))
    return out


def _stamp_lowball(offer: Dict[str, Any]) -> bool:
    """True when the user is giving up clearly more than he gets back."""
    try:
        gives = float(offer.get("user_gives_value") or 0)
        gets = float(offer.get("user_gets_value") or 0)
    except (TypeError, ValueError):
        return False
    if gets <= 0 or gives <= gets * 1.45:
        return False
    # A lowball is a GM kicking tires at 50-70 cents on the dollar. Calls at 13-25 cents
    # (McKenna for Kreider) read as broken, not cheeky, and no club phones in a lowball
    # for a franchise piece: it just burns the relationship.
    if gives > gets * LOWBALL_FLOOR_RATIO:
        return False
    if any(float(x.get("value") or 0) >= LOWBALL_UNTOUCHABLE_VALUE for x in list(offer.get("user_gives") or []) if isinstance(x, dict)):
        return False
    offer["lowball"] = True
    offer["lopsided"] = True
    offer["call_label"] = "Lowball — you'd give up more than you get"
    arch = str(offer.get("archetype") or "Package")
    if "lowball" not in arch.lower():
        offer["archetype"] = arch + " · lowball"
    return True


def _call_from_need(session, league, teams, user_tid, user_team, active, rng, dphase):
    """Phone only a club whose need this asset actually fills. The roll already happened."""
    from services.desperation import cached_team_needs, dump_fits_need, player_fits_need
    from services.trade_finder import _cap_budget
    from services.trade_service import _ensure_trade_infrastructure

    already = {str(o.get("partner_team_id")) for o in active} | _blocked_callers(session)
    busy = _targeted_ids(active)
    try:
        trade_ctx = _ensure_trade_infrastructure(session)
        room = float(_cap_budget(user_team, trade_ctx))
    except Exception:
        _log.debug("inbound need context failed", exc_info=True)
        room = 0.0
    roster = [
        p for p in list(getattr(user_team, "roster", None) or [])
        if str(getattr(p, "id", "") or "") and str(getattr(p, "id", "")) not in busy and not getattr(p, "retired", False)
    ]
    sheet = []
    for tid, team in teams.items():
        if tid == user_tid or tid in already:
            continue
        try:
            needs = cached_team_needs(session, team)
        except Exception:
            _log.debug("inbound need scan failed", exc_info=True)
            continue
        weight = _caller_weight(session, tid)
        for need in needs:
            kind = str(need.get("kind") or "")
            if kind in ("INJURY_HOLE", "CONTENDER_GAP"):
                best = None
                for p in roster:
                    fit = player_fits_need(need, p, team, user_team)
                    if not fit:
                        continue
                    if best is None or float(fit.get("lineup_gain") or 0) > best[0]:
                        best = (float(fit.get("lineup_gain") or 0), p)
                if best is None:
                    continue
                pid = str(getattr(best[1], "id", "") or "")
                sheet.append((float(need.get("severity") or 0) * weight, "sell", "player", pid, tid, best[1]))
            elif kind == "CAP_CRISIS":
                for row in list(need.get("shed") or []):
                    pid = str(row.get("id") or "")
                    if not pid or pid in busy:
                        continue
                    if not dump_fits_need(need, pid, user_cap_room=room):
                        continue
                    sheet.append((float(need.get("severity") or 0) * weight, "buy", "player", pid, tid, None))
                    break
            elif kind == "DRAFT_TARGET":
                pid = str(need.get("user_pick_id") or "")
                if pid and pid not in busy:
                    sheet.append((float(need.get("severity") or 0) * weight, "sell", "pick", pid, tid, None))
    if not sheet:
        return None
    weights = [max(0.05, row[0]) for row in sheet]
    order = list(range(len(sheet)))
    rng.shuffle(order)
    order.sort(key=lambda i: -weights[i] + rng.random() * 0.1)
    for i in order[:4]:
        _w, mode, asset_type, aid, tid, player = sheet[i]
        try:
            res = _budgeted_find(
                session, asset_type=asset_type, asset_id=aid, mode=mode,
                target_team_id=tid, limit=1, lead=rng.randrange(100000),
                desperate_only=True, desperate_ttl=OFFER_LIFETIME_DAYS + 1,
            )
        except Exception:
            _log.debug("inbound desperate build failed", exc_info=True)
            continue
        found = list((res or {}).get("offers") or [])
        if not found or not found[0].get("desperate"):
            continue
        offer = dict(found[0])
        if not list(offer.get("user_gets") or []):
            continue
        reason = str((offer.get("desperation") or {}).get("reason") or offer.get("desperate_note") or "")
        if not reason:
            continue
        partner_name = offer.get("partner_name") or tid
        if mode == "buy":
            pname = str((offer.get("user_gets") or [{}])[0].get("name") or "a contract")
            offer["call_type"] = "shopping"
            offer["call_label"] = "Desperate — paying you to take the contract"
            offer["_subject"] = (tid, aid, f"{partner_name} called to move {pname}")
        elif asset_type == "pick":
            offer["call_type"] = "wants_youth"
            offer["call_label"] = "Desperate — overpaying"
            offer["_subject"] = (tid, aid, f"{partner_name} called about your pick")
        else:
            ident = getattr(player, "identity", None) if player is not None else None
            pname = str(getattr(player, "name", None) or getattr(ident, "name", None) or "one of your players")
            offer["call_type"] = "wants_player"
            offer["call_label"] = "Desperate — overpaying"
            offer["_subject"] = (tid, aid, f"{partner_name} called about {pname}")
        return offer
    return None


def _call_wants_player(session, league, teams, user_tid, user_team, active, rng, dphase, desperate=False, lowball=False):
    """A club short at a position phones about one of your roster players."""
    if desperate:
        return None
    from app.sim_engine.trades.trade_value import _pos_group  # noqa: WPS433
    from services.trade_finder import _clause_blocked

    already = {str(o.get("partner_team_id")) for o in active} | _blocked_callers(session)
    busy = _targeted_ids(active)
    tried: set = set()
    builds = 0
    # Up to three names come up on the call sheet. Before, the first name with any
    # interested club was the only try: a no-trade clause or a contract nobody could fit
    # under the cap killed the whole call (about half of them), and the eager build was
    # then repeated word for word as a "fallback".
    for _ in range(8):
        if builds >= WANTS_PLAYER_MAX_BUILDS:
            break
        cand = _pick_target(session, user_team, rng, dphase)
        if cand is None:
            return None
        pid = str(getattr(cand, "id", ""))
        if pid in busy or pid in tried:
            continue
        tried.add(pid)
        try:
            if _clause_blocked(cand):
                continue  # he'd have to waive first; GMs call about players they can get
        except Exception:
            pass
        grp = _pos_group(_pos(cand))
        scored = []
        for tid, t in teams.items():
            if tid == user_tid or tid in already:
                continue
            same = sorted((_ovr(p) for p in list(getattr(t, "roster", None) or []) if _pos_group(_pos(p)) == grp), reverse=True)
            slots = {"G": 1, "D": 4, "C": 2, "W": 4}.get(grp, 3)
            worst = same[slots - 1] if len(same) >= slots else 0.0
            gap = _ovr(cand) - worst
            if gap > 0:
                scored.append(((gap + rng.random() * 3.0) * _caller_weight(session, tid), tid, gap))
        if not scored:
            continue
        scored.sort(reverse=True)
        # Don't always take the single best fit: shuffle the top of the list.
        head = scored[:4]
        rng.shuffle(head)
        for _w, tid, gap in head[:3]:
            if builds >= WANTS_PLAYER_MAX_BUILDS:
                break
            found: List[Dict[str, Any]] = []
            try:
                want_him = (not lowball) and (gap >= 5.0 or rng.random() < FAIR_CALL_CHANCE)
                builds += 1
                res = _budgeted_find(session, asset_type="player", asset_id=pid, mode="sell",
                                        target_team_id=tid, limit=1, eager=want_him, lowball=lowball,
                                        lead=rng.randrange(10))
                found = list((res or {}).get("offers") or [])
                if not found and not lowball and not want_him and builds < WANTS_PLAYER_MAX_BUILDS:
                    builds += 1
                    res = _budgeted_find(session, asset_type="player", asset_id=pid, mode="sell",
                                            target_team_id=tid, limit=1, eager=True, lead=0)
                    found = list((res or {}).get("offers") or [])
            except Exception:
                _log.debug("inbound offer build failed", exc_info=True)
                continue
            if not found:
                continue
            offer = dict(found[0])
            if not list(offer.get("user_gets") or []):
                continue  # a call that hands the user nothing is a cap dump, not a proposal
            if lowball and not _stamp_lowball(offer):
                continue
            if gap >= 8.0 and float(offer.get("user_gets_value") or 0) > float(offer.get("user_gives_value") or 0):
                offer["lopsided"] = True
                offer["archetype"] = str(offer.get("archetype") or "Package") + " · they want him"
            ident = getattr(cand, "identity", None)
            pname = str(getattr(cand, "name", None) or getattr(ident, "name", None) or "one of your players")
            offer["call_type"] = "wants_player"
            offer["call_label"] = "Desperate — overpaying" if offer.get("desperate") else "They want your player"
            offer["_subject"] = (tid, pid, f"{offer.get('partner_name') or tid} called about {pname}")
            return offer
    return None


def _call_wants_youth(session, league, teams, user_tid, user_team, active, rng, dphase, desperate=False, lowball=False):
    """A club (usually a rebuilder) asks about one of your prospects, AHL kids or picks."""
    if desperate:
        return None
    from services.trade_finder import _team_picks, _player_label
    from services.trade_service import _ensure_trade_infrastructure

    busy = _targeted_ids(active)
    already = {str(o.get("partner_team_id")) for o in active} | _blocked_callers(session)
    kids = [p for p in list(getattr(user_team, "prospect_pool", None) or []) + list(getattr(user_team, "ahl_roster", None) or [])
            if str(getattr(p, "id", "")) not in busy and not getattr(p, "retired", False)]
    pool: List[Any] = []
    if kids:
        def _pot(p):
            try:
                return float(_player_label(p).get("pot") or 0)
            except Exception:
                return 0.0
        kids = sorted(kids, key=_pot, reverse=True)[:8]
        pool += [("player", str(getattr(p, "id", "")), str(getattr(getattr(p, "identity", None), "name", None) or getattr(p, "name", "") or "a prospect")) for p in kids]
    if rng.random() < 0.45:
        try:
            ctx = _ensure_trade_infrastructure(session)
            picks = [r for r in _team_picks(league, user_tid, ctx) if int(r.get("round") or 9) <= 3 and str(r.get("pick_id")) not in busy]
            pool += [("pick", str(r.get("pick_id")), str(r.get("display") or "a pick")) for r in picks[:5]]
        except Exception:
            _log.debug("inbound pick list failed", exc_info=True)
    if not pool:
        return None
    asset_type, aid, label = rng.choice(pool)
    partners = [(tid, t) for tid, t in teams.items() if tid != user_tid and tid not in already]
    # Rebuilders ask about kids most, but spread across the league (repeat callers fade).
    partners.sort(key=lambda kv: -((1.6 if _direction(league, kv[1], kv[0]) == "rebuild" else 1.0)
                                   * _caller_weight(session, kv[0]) * (0.35 + rng.random())))
    for tid, _t in partners[:3]:
        try:
            res = _budgeted_find(session, asset_type=asset_type, asset_id=aid, mode="sell",
                                    target_team_id=tid, limit=1, lowball=lowball,
                                    eager=(not lowball) and rng.random() < FAIR_CALL_CHANCE + 0.1, lead=rng.randrange(10))
        except Exception:
            _log.debug("inbound youth build failed", exc_info=True)
            continue
        found = list((res or {}).get("offers") or [])
        if not found or not list(found[0].get("user_gets") or []):
            continue
        offer = dict(found[0])
        if lowball and not _stamp_lowball(offer):
            continue
        offer["call_type"] = "wants_youth"
        offer["call_label"] = "Desperate — overpaying" if offer.get("desperate") else "Asking about your futures"
        offer["_subject"] = (tid, aid, f"{offer.get('partner_name') or tid} asked about {label}")
        return offer
    return None


def _call_shopping(session, league, teams, user_tid, user_team, active, rng, dphase, desperate=False, lowball=False):
    """A club shops one of its own players to you and names the package it wants back."""
    if desperate:
        return None
    from app.sim_engine.trades.trade_value import _pos_group  # noqa: WPS433
    from services.trade_finder import _clause_blocked, _value_player
    from services.trade_service import _ensure_trade_infrastructure

    busy = _targeted_ids(active)
    already = {str(o.get("partner_team_id")) for o in active} | _blocked_callers(session)
    # Where are you thin? Your weakest top-slot at each position group.
    mine: Dict[str, List[float]] = {}
    for p in list(getattr(user_team, "roster", None) or []):
        mine.setdefault(_pos_group(_pos(p)), []).append(_ovr(p))
    # The weakest DRESSED slot (2 G, 6 D, 4 C, 8 W). Using the top slots only meant that
    # for a deep roster just the league's stars counted as upgrades, nobody could afford
    # them at a fair price, and every shopping call that got through was a lowball.
    slot_n = {"G": 2, "D": 6, "C": 4, "W": 8}
    floor: Dict[str, float] = {}
    for grp, n in slot_n.items():
        vals = sorted(mine.get(grp, []), reverse=True)
        floor[grp] = vals[n - 1] if len(vals) >= n else 0.0
    cands: List[Any] = []
    for tid, t in teams.items():
        if tid == user_tid or tid in already:
            continue
        direction = _direction(league, t, tid)
        roster = sorted(list(getattr(t, "roster", None) or []), key=_ovr, reverse=True)
        for p in roster[1:16]:
            if str(getattr(p, "id", "")) in busy:
                continue
            grp = _pos_group(_pos(p))
            upgrade = _ovr(p) - floor.get(grp, 0.0)
            if upgrade <= 0:
                continue
            try:
                if _clause_blocked(p):
                    continue  # a club can't shop a player who can veto the move
            except Exception:
                pass
            ident = getattr(p, "identity", None)
            age = int(getattr(ident, "age", None) or getattr(p, "age", 0) or 0)
            # A real upgrade is enough. Weighting by the raw gap put the league's stars at
            # the top of every call sheet, and no fair package for them ever came together.
            w = min(upgrade, 8.0)
            if direction == "rebuild" and age >= 28:
                w *= 1.8  # sellers move veterans
            c = getattr(p, "contract", None)
            yrs = (c.get("years_remaining") if isinstance(c, dict) else getattr(c, "years_remaining", None)) if c is not None else None
            if yrs is not None and int(yrs or 0) <= 1:
                w *= 1.0 + dphase  # rentals near the deadline
            cands.append(((w + rng.random() * 4.0) * _caller_weight(session, tid), tid, p))
    if not cands:
        return None
    cands.sort(key=lambda c: c[0], reverse=True)
    # Clubs shop players you can actually pay for: skip franchise-tier names.
    head = []
    try:
        ctx = _ensure_trade_infrastructure(session)
    except Exception:
        ctx = None
    for row in cands:
        if len(head) >= 8:
            break
        if ctx is not None:
            try:
                if _value_player(row[2], teams.get(row[1]), user_team, league, ctx) >= SHOP_MAX_VALUE:
                    continue
            except Exception:
                pass
        head.append(row)
    rng.shuffle(head)
    for _w, tid, p in head[:2]:
        pid = str(getattr(p, "id", ""))
        try:
            res = _budgeted_find(session, asset_type="player", asset_id=pid, mode="buy",
                                    target_team_id=tid, limit=1, lowball=lowball,
                                    lead=rng.randrange(100000))
        except Exception:
            _log.debug("inbound shopping build failed", exc_info=True)
            continue
        found = list((res or {}).get("offers") or [])
        if not found or not list(found[0].get("user_gives") or []):
            continue
        offer = dict(found[0])
        if lowball and not _stamp_lowball(offer):
            continue
        ident = getattr(p, "identity", None)
        pname = str(getattr(ident, "name", None) or getattr(p, "name", "") or "a player")
        offer["call_type"] = "shopping"
        offer["call_label"] = "Fire sale — discount" if offer.get("desperate") else "They're shopping a player"
        offer["_subject"] = (tid, pid, f"{offer.get('partner_name') or tid} are shopping {pname} to you")
        return offer
    return None


def _md_at(session: Any, idx: int) -> tuple:
    cal = getattr(session, "nhl_calendar", None) or []
    try:
        iso = str((cal[int(idx)] or {}).get("iso") or "") if 0 <= int(idx) < len(cal) else ""
        return int(iso[5:7]), int(iso[8:10])
    except (TypeError, ValueError, IndexError):
        return 0, 0


def _in_freeze(session: Any, idx: int) -> bool:
    try:
        from services.gm_powers import FREEZE_END, FREEZE_START
    except Exception:
        FREEZE_START, FREEZE_END = (12, 19), (12, 27)
    m, d = _md_at(session, idx)
    return m == FREEZE_START[0] and FREEZE_START[1] <= d <= FREEZE_END[1]


def _call_window(session: Any, idx: int, days_left: int) -> int:
    """Days the call stays open past today, or -1 when no deal can be made today.

    Calls used to come in through the holiday freeze and lapse inside it, and calls in
    deadline week stayed "open" after the deadline: either way they could never be
    accepted. The window now ends the day before the freeze and on deadline day."""
    # The call is made while day ``idx`` is simmed; the GM first sees it the next morning
    # (cursor idx + 1) and can act through ``idx + window``. A call made on deadline day
    # (or the eve of the freeze) was already dead when it popped up.
    if int(days_left) < 1 or _in_freeze(session, idx + 1):
        return -1
    window = min(OFFER_LIFETIME_DAYS, int(days_left))
    for k in range(2, window + 1):
        if _in_freeze(session, idx + k):
            return k - 1
    return window


CALL_TYPES = (
    ("wants_player", _call_wants_player, 0.50),
    ("shopping", _call_shopping, 0.28),
    ("wants_youth", _call_wants_youth, 0.22),
)


# The trade finder is the costliest thing a sim day does (~0.25 s a build). One call
# gets a fixed number of builds across all its attempts; past that, no call today.
INBOUND_BUILD_BUDGET = 5
_BUILD_LEFT = [INBOUND_BUILD_BUDGET]


def _budgeted_find(session: Any, **kw: Any) -> Dict[str, Any]:
    if _BUILD_LEFT[0] <= 0:
        return {}
    _BUILD_LEFT[0] -= 1
    from services.trade_finder import find_trade_offers  # noqa: WPS433

    return find_trade_offers(session, **kw)


def maybe_generate_inbound_offer(session: Any, calendar_idx: int, *, _pass: int = 0) -> Optional[Dict[str, Any]]:
    """Roll for a CPU call today. Cheap when it doesn't fire (one RNG draw)."""
    phase = str(getattr(session, "phase", "") or "").lower()
    if phase not in ("regular", "regular_season", "in_season"):
        return None
    league = getattr(getattr(session, "sim", None), "league", None)
    if league is None:
        return None
    active = active_inbound_offers(session)
    if len(active) >= MAX_ACTIVE_OFFERS:
        return None
    try:
        from app.sim_engine.trades.trade_deadline import days_to_deadline, deadline_phase as _dphase

        max_d = max(40, int(getattr(session, "nhl_regular_season_last_index", 0) or 0))
        days_left = int(days_to_deadline(league, int(calendar_idx), max_d))
        dphase = float(_dphase(league, int(calendar_idx), max_d) or 0.0)
    except Exception:
        days_left, dphase = 99, 0.0
    _dl = _deadline_idx(session)
    if _dl is not None:
        days_left = int(_dl) - int(calendar_idx)
    if days_left < 1 or trading_closed_for_calls(session, int(calendar_idx) + 1):
        return None  # deadline day or later: the GM would only see it once trading is closed
    window = _call_window(session, int(calendar_idx), days_left)
    if window < 0:
        return None  # holiday roster freeze: nobody can make a deal, so nobody calls
    chance = DEADLINE_DAILY_CHANCE if 0 <= days_left <= 7 else BASE_DAILY_CHANCE + 0.10 * dphase
    _sy = int(getattr(session, "season_calendar_year", 0) or 0)
    seed = zlib.crc32(f"inbound|{getattr(session, 'session_id', '')}|{_sy}|{int(calendar_idx)}|{int(_pass)}".encode("utf-8"))
    rng = random.Random(seed)
    if _pass == 0 and rng.random() >= chance:
        return None
    _BUILD_LEFT[0] = INBOUND_BUILD_BUDGET if _pass == 0 else 3

    user_tid = str(getattr(session, "user_team_id", "") or "")
    teams = {str(getattr(t, "team_id", "")): t for t in list(getattr(league, "teams", None) or [])}
    user_team = teams.get(user_tid)
    if user_team is None:
        return None

    # Pick the kind of call, avoiding a repeat of the last open call's kind when possible.
    last_kind = str((active[-1] if active else {}).get("call_type") or "")
    kinds = list(CALL_TYPES)
    weights = [w * (0.4 if k == last_kind else 1.0) for k, _f, w in kinds]
    first = rng.choices(range(len(kinds)), weights=weights, k=1)[0]
    ordered = [kinds[first]] + [k for i, k in enumerate(kinds) if i != first]
    # Not every call is a lowball: some clubs are desperate (overpay for your
    # player, or dump theirs at a discount). Never more than one open at once.
    has_desperate = any(o.get("desperate") for o in active)
    last_desp = max([int(o.get("created_day") or -999) for o in list(getattr(session, "cpu_inbound_trade_offers", None) or [])
                     if isinstance(o, dict) and o.get("desperate") and int(o.get("season_year") or _sy) == _sy]
                    + [int(r.get("day") or -999) for r in _season_log(session) if r.get("desperate")] or [-999])
    if int(calendar_idx) - last_desp < DESPERATE_COOLDOWN_DAYS:
        has_desperate = True
    d_chance = DESPERATE_CALL_CHANCE_DEADLINE if 0 <= days_left <= 7 else DESPERATE_CALL_CHANCE
    want_desperate = (not has_desperate) and rng.random() < d_chance
    want_lowball = (not want_desperate) and rng.random() < LOWBALL_CALL_CHANCE
    offer = None
    # Names just called about count as busy for every club this week.
    seen = [{"user_gives": [{"id": sid}]} for sid in _recent_subject_ids(session, int(calendar_idx))]
    active = list(active) + seen
    # The roll only decides whether to look. No club with a real need means no desperate call.
    if want_desperate:
        try:
            offer = _call_from_need(session, league, teams, user_tid, user_team, active, rng, dphase)
        except Exception:
            _log.debug("inbound desperate call failed", exc_info=True)
            offer = None
    attempts = []
    if not offer and want_lowball:
        attempts += [(k, f, False, True) for k, f, _w in ordered]
    if not offer:
        attempts += [(k, f, False, False) for k, f, _w in ordered]
    # Each attempt runs the trade finder (the priciest thing in a sim day). Four tries is
    # plenty: a call that can't be built in four just doesn't happen today.
    for _kind, fn, desp, low in attempts[:4]:
        try:
            offer = fn(session, league, teams, user_tid, user_team, active, rng, dphase, desperate=desp, lowball=low)
        except Exception:
            _log.debug("inbound call %s failed", _kind, exc_info=True)
            offer = None
        if offer:
            p_tid, s_id, _h = offer.get("_subject") or ("", "", "")
            if _is_repeat_call(session, offer, str(p_tid), str(s_id), int(calendar_idx)):
                offer = None
                continue
            break
    if not offer:
        return None
    partner_tid, subject_id, headline = offer.pop("_subject")
    partner = teams.get(partner_tid)
    offer.update(
        {
            "offer_id": f"inb_{_sy}_{int(calendar_idx)}_{partner_tid}_{subject_id}",
            "season_year": _sy,
            "inbound": True,
            "created_day": int(calendar_idx),
            "expires_day": int(calendar_idx) + window,
            "status": "open",
            "headline": headline,
        }
    )
    rows = list(getattr(session, "cpu_inbound_trade_offers", None) or [])
    rows.append(offer)
    session.cpu_inbound_trade_offers = rows
    _log_call(session, offer, str(subject_id))
    try:
        from services.franchise_sim import _append_showcase_popup

        try:
            from services.trade_finder import enrich_offer_stats

            enrich_offer_stats(session, [offer])
        except Exception:
            _log.debug("popup stat enrich failed", exc_info=True)
        gets = _join([_asset_phrase(a) for a in list(offer.get("user_gets") or [])[:3]]) or "a package"
        gives = _join([_asset_phrase(a) for a in list(offer.get("user_gives") or [])[:3]]) or "nothing"
        why = str((offer.get("desperation") or {}).get("reason") or "")
        if window <= 1:
            open_for = "today only"
        else:
            open_for = f"for {window} days"
        why_short = ""
        if window < OFFER_LIFETIME_DAYS:
            why_short = " (the deadline is close)" if days_left <= OFFER_LIFETIME_DAYS else " (the holiday freeze starts soon)"
        summary = f"You'd send {gives}. You'd get {gets}. The offer is open {open_for}{why_short}. Review the full breakdown in the Trade Hub."
        if why:
            summary = f"Why they're desperate: {why} {summary}"
        _append_showcase_popup(
            session,
            f"inbound_offer:{offer['offer_id']}",
            {
                "kind": "breaking_news",
                "presentation_type": "trade_call",
                "source_label": (
                    "Desperate Call" if offer.get("desperate")
                    else "Lowball" if offer.get("lowball")
                    else "Trade Call"
                ),
                "team_id": user_tid,
                "headline": offer["headline"],
                "summary": summary,
                "theme": "positive" if offer.get("desperate") else ("warning" if offer.get("lowball") else "info"),
                "interrupt_sim": True,
                "team_abbr": str(getattr(partner, "abbreviation", "") or ""),
                # The full offer, so the popup shows the same card as the Trade Hub.
                "trade_offer": {k: v for k, v in offer.items() if not str(k).startswith("_")},
            },
        )
    except Exception:
        _log.debug("inbound popup failed", exc_info=True)
    if _pass == 0 and rng.random() < SECOND_CALL_CHANCE:
        try:
            maybe_generate_inbound_offer(session, calendar_idx, _pass=1)
        except Exception:
            _log.debug("second inbound call failed", exc_info=True)
    return offer
