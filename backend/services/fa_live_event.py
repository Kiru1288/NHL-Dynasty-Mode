"""The Free Agent Frenzy: free agency as one live fifteen-minute event.

Design: docs/concepts/free-agency-frenzy.md.

The server owns the clock. The page sends a beat about once a second and the event moves
by the real time since the last beat, never more than MAX_BEAT_S. Nobody watching means
no beats, so leaving the page pauses the event. The user can also pause whenever they like.

Headline free agents are sold in "lots" (fights). Everyone else keeps signing through the
normal market (one market day per DAY_S). Interest, prices, player preferences, cap checks
and signings all come from the existing contract and market code.

Everything on ``session.fa_live`` is plain data (ids, numbers, strings) so saves work.
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from services import contract_economy as ce
from services import fa_market_engine as fm

_log = logging.getLogger(__name__)

EVENT_S = 900.0
DAY_S = 30.0
MAX_BEAT_S = 3.0
SKIP_CHUNK_S = 20.0
SNIPE_S = 12.0
SNIPE_TOTAL_S = 60.0
RESULT_SHOW_S = 6.0
BOX_USER_S = 45.0
BOX_WRONG_CALL_S = 20.0
BOX_CPU_S = 45.0
MIN_LOT_OVR = 72
#: When the three biggest names hit the ice. The last one runs into the buzzer.
MAIN_EVENTS_AT = (60.0, 480.0, 770.0)
#: He signs only when the winning offer is worth at least this share of his price to him.
FLOOR_SHARE = 0.92

PHASES = (
    (0.0, "bell", "Opening bell"),
    (180.0, "frenzy", "The frenzy"),
    (450.0, "second", "Second wave"),
    (720.0, "last", "Last call"),
)

#: kind -> (label, base chance of getting caught, heat added)
TRICKS = {
    "peek": ("Peek at their books", 0.08, 12.0),
    "dinner": ("Secret dinner", 0.18, 20.0),
    "rumour": ("Spread a rumour", 0.28, 28.0),
}
DINNER_BOOST = 1.08
PUNCHES = {"jab": 1.005, "hook": 1.05, "haymaker": 1.12}
FLINCH_CHANCE = 0.35

_LOCKS: Dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()
#: Club cap/roster reads for the running event. Rebuilt whenever a club changes.
_CTX: Dict[str, Dict[str, Dict[str, Any]]] = {}


class LiveError(ValueError):
    """A move the event does not allow right now. The text is shown to the player."""


def _lock(session: Any) -> threading.RLock:
    key = str(getattr(session, "session_id", "") or id(session))
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.RLock())


# ---------------------------------------------------------------------------
# small reads


def _season(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 2025) or 2025)


def _cap_season(session: Any) -> int:
    """The season July money is spent on: the one the summer books are kept for."""
    books = getattr(_league(session), "_session_cap_books", None) or {}
    year = int(books.get("season_year") or _season(session))
    return year + (1 if books.get("opening_day") and year <= _season(session) else 0)


def _league(session: Any) -> Any:
    return getattr(getattr(session, "sim", None), "league", None)


def _utid(session: Any) -> str:
    return str(getattr(session, "user_team_id", "") or "")


def _team(session: Any, tid: str) -> Any:
    return (getattr(session, "team_by_id", None) or {}).get(str(tid))


def _abbr(session: Any, tid: str) -> str:
    return ce._team_abbrev(_team(session, tid)) or str(tid)


def _team_name(session: Any, tid: str) -> str:
    t = _team(session, tid)
    return str(getattr(t, "name", "") or getattr(t, "city", "") or tid)


def _entries(session: Any) -> Dict[str, Any]:
    book = getattr(session, "fa_market_book", None)
    return (book.get("entries") or {}) if isinstance(book, dict) else {}


def _unsigned(session: Any, pid: str) -> Optional[Dict[str, Any]]:
    e = _entries(session).get(str(pid))
    if isinstance(e, dict) and e.get("state") != fm.STATE_SIGNED and e.get("player_ref") is not None:
        return e
    return None


def _state(session: Any) -> Optional[Dict[str, Any]]:
    st = getattr(session, "fa_live", None)
    if isinstance(st, dict) and int(st.get("season") or 0) == _season(session):
        return st
    return None


def is_running(session: Any) -> bool:
    st = _state(session)
    return bool(st and st.get("status") == "live")


def _rng(st: Dict[str, Any], tag: str = "") -> random.Random:
    st["rolls"] = int(st.get("rolls") or 0) + 1
    return random.Random(f"{st['seed']}|{tag}|{st['rolls']}")


def _phase(t: float) -> Tuple[str, str]:
    cur = PHASES[0]
    for p in PHASES:
        if t >= p[0]:
            cur = p
    return cur[1], cur[2]


def _ctx(session: Any, tid: str) -> Dict[str, Any]:
    cache = _CTX.setdefault(str(getattr(session, "session_id", "") or id(session)), {})
    if tid not in cache:
        cache[tid] = ce.evaluate_team_position_needs(
            _team(session, tid), _league(session), session.sim, season_year=_season(session)
        )
    return cache[tid]


def _drop_ctx(session: Any, tid: Optional[str] = None) -> None:
    cache = _CTX.setdefault(str(getattr(session, "session_id", "") or id(session)), {})
    if tid is None:
        cache.clear()
    else:
        cache.pop(str(tid), None)


def _cap_space(session: Any, tid: str) -> float:
    if tid == _utid(session):
        # The same summer books a signing is checked against.
        snap = ce.offseason_books_snapshot(_team(session, tid), _league(session))
        if snap is not None:
            return float(snap.get("usable_cap_space_m") or 0.0)
    return float(_ctx(session, tid).get("cap_space_m") or 0.0)


def _open_lots(st: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [l for l in st["lots"].values() if l["status"] == "open"]


def _promised(st: Dict[str, Any], tid: str, skip_pid: str = "") -> Tuple[float, int]:
    """Money and contracts a club is leading with in other fights."""
    m, n = 0.0, 0
    for lot in _open_lots(st):
        if lot["pid"] != skip_pid and lot.get("lead") == tid:
            m += float(lot["bids"][tid]["aav"])
            n += 1
    return m, n


def _room(session: Any, st: Dict[str, Any], tid: str, skip_pid: str = "") -> float:
    promised, n = _promised(st, tid, skip_pid)
    if int(_ctx(session, tid).get("slots_remaining") or 0) - n <= 0:
        return 0.0
    return max(0.0, _cap_space(session, tid) - promised)


def _feed(st: Dict[str, Any], kind: str, text: str, *, at: Optional[float] = None, **extra: Any) -> None:
    st["feed_id"] = int(st.get("feed_id") or 0) + 1
    st["feed"].append({"id": st["feed_id"], "t": round(st["t"] if at is None else at, 1), "kind": kind, "text": text, **extra})
    st["feed"] = st["feed"][-90:]


def _money(v: float) -> str:
    return f"${float(v):.2f}M"


# ---------------------------------------------------------------------------
# lots


def _face_row(session: Any, player: Any, entry: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "id": entry["player_id"],
        "player_id": entry["player_id"],
        "name": entry["name"],
        "position": entry["position"],
        "age": entry["age"],
        "overall": entry["overall"],
        "nationality": getattr(player, "nationality", None) or getattr(getattr(player, "identity", None), "nationality", None),
    }
    try:
        from app.sim_engine.generation.player_headshots import merge_headshot_into_row

        row = merge_headshot_into_row(row, player)
    except Exception:
        _log.debug("headshot fields unavailable", exc_info=True)
    try:
        row.update(ce._last_season_line_fields(session, player) or {})
    except Exception:
        _log.debug("last season line unavailable", exc_info=True)
    return row


LINES = {
    "F": ("First line", "Second line", "Third line", "Fourth line"),
    "D": ("Top pair", "Second pair", "Third pair"),
    "G": ("Starter", "Backup"),
}


def _fit(session: Any, player: Any, entry: Dict[str, Any]) -> Dict[str, Any]:
    """What he would be on the user's club: where he slots in, who he pushes out, a fair price."""
    pos, ovr = str(entry.get("position") or ""), float(entry.get("overall") or 0)
    key = "G" if pos == "G" else ("D" if pos in ("LD", "RD", "D") else "F")
    group = {"G": ("G",), "D": ("LD", "RD"), "F": ("C", "LW", "RW")}[key]
    per, dressed = {"F": (3, 12), "D": (2, 6), "G": (1, 2)}[key]
    team = _team(session, _utid(session))
    have = sorted((p for p in ce._active_roster(team) if ce._position_bucket(p) in group), key=lambda p: -float(ce._player_ovr(p)))
    ahead = sum(1 for p in have if float(ce._player_ovr(p)) >= ovr)
    slot = ahead // per
    out: Dict[str, Any] = {
        "role": LINES[key][slot] if ahead < dressed and slot < len(LINES[key]) else "Extra player",
        "have": len(have), "want": {"F": 13, "D": 7, "G": 2}[key], "group": key, "bumps": None,
        "fair": round(float(ce.compute_market_value(player, _league(session)) or 0.0), 3), "pot": None,
    }
    if ahead < dressed <= len(have):
        out["bumps"] = {"name": ce._player_name(have[dressed - 1]), "ovr": int(round(float(ce._player_ovr(have[dressed - 1]))))}
    return out


def _worth(session: Any, player: Any, tid: str, years: int) -> float:
    """What $1M a year from this club is worth to him (city, roster, role, term)."""
    return max(0.0, float(fm.fa_offer_value(session, player, tid, 1.0, years, league=_league(session))))


def _upgrade(team: Any, pos: str, ovr: float) -> float:
    """How much better he is than the weakest player this club dresses in his role."""
    group, dressed = (("G",), 2) if pos == "G" else ((("LD", "RD"), 6) if pos in ("LD", "RD") else (("C", "LW", "RW"), 12))
    have = sorted((float(ce._player_ovr(p)) for p in ce._active_roster(team) if ce._position_bucket(p) in group), reverse=True)
    if len(have) < dressed:
        return 10.0
    return ovr - have[dressed - 1]


def _pick_fighters(session: Any, st: Dict[str, Any], lot: Dict[str, Any], player: Any, rng: random.Random) -> Dict[str, Any]:
    """CPU clubs that want him, judged by the same rules as the normal market."""
    league = _league(session)
    utid = _utid(session)
    ovr, pos, ask = float(lot["ovr"]), lot["pos"], float(lot["ask"])
    seen: Dict[str, int] = st["club_fights"]
    ranked: List[Tuple[float, str, float]] = []
    book = getattr(session, "fa_market_book", None) or {}
    for team in list(getattr(league, "teams", None) or []):
        tid = str(getattr(team, "team_id", "") or getattr(team, "id", ""))
        if not tid or tid == utid or float(st["box"].get(tid) or 0) > st["t"]:
            continue
        ctx = _ctx(session, tid)
        promised, n = _promised(st, tid)
        if int(ctx.get("slots_remaining") or 0) - n <= 0:
            continue
        # Money kept back: next summer's extensions, and a minimum deal for each empty spot.
        space = float(ctx.get("spendable_cap_space_m") or 0.0) - promised
        empty = max(0, fm.ROSTER_FILL_TARGET - int(ctx.get("roster_count") or 0) - n)
        if ovr >= 82:
            space += 0.5 * float(ctx.get("extension_reserve_m") or 0.0)
            empty = min(empty, 3)
        space -= max(0, empty - 1) * ce.LEAGUE_MINIMUM_AAV_M * 1.1
        need = float((ctx.get("need_score") or {}).get(pos) or 0.0)
        if ovr >= fm.STAR_FA_OVR and fm._team_at_star_cap(book, tid, space):
            continue
        limit = fm._cpu_offer_vs_ask(
            ask=ask, ovr=ovr, cap_space_m=space, need=need, window=str(ctx.get("window") or ""),
            roster_count=int(ctx.get("roster_count") or 0), rng=rng,
        )
        if limit is None:
            continue
        # The daily market turns away a seventh defenceman even when he would start. Here a
        # club fights for a clear upgrade and moves its weakest regular out before camp.
        better = _upgrade(team, pos, ovr)
        blocked = ce.cpu_signing_blocked(team, player, ctx, limit)
        if better < (2.0 if st["phase"] in ("bell", "frenzy") else 0.5):
            continue
        if blocked and blocked not in ("position_overload", "depth_no_upgrade", "goalie_overload", "fringe_no_need"):
            continue
        score = need + min(0.6, better * 0.05) + rng.random() * 0.45 - 0.05 * seen.get(tid, 0)
        ranked.append((score, tid, float(limit)))
    ranked.sort(reverse=True)
    size = 7 if ovr >= 85 else (5 if ovr >= 79 else 4)
    out: Dict[str, Any] = {}
    max_term = ce.cba_max_term(league, own_team=False)
    for i, (_score, tid, limit) in enumerate(ranked[: rng.randint(max(2, size - 2), size)]):
        ctx = _ctx(session, tid)
        _aav, years, _b = ce.generate_contract_terms(player, _team(session, tid), league, rng, context="ufa")
        if ctx.get("window") == "rebuilder":
            years = min(years, 4)
        elif ctx.get("window") == "cap_strapped":
            years = min(years, 3)
        if ovr < 76:
            years = min(years, 3)
        years = max(1, min(int(years), max_term))
        k = _worth(session, player, tid, years)
        if k <= 0:
            continue
        out[tid] = {
            "limit": round(min(limit, ce.league_max_salary_m(league)), 3),
            "years": years, "k": round(k, 4), "out": False,
            "next": round(st["t"] + 2.0 + i * rng.uniform(3.0, 6.0), 2),
        }
        seen[tid] = seen.get(tid, 0) + 1
    return out


def _ask_now(st: Optional[Dict[str, Any]], pid: str, entry: Dict[str, Any]) -> float:
    """His price today: 10% off for every time nobody paid it."""
    cuts = int((st["lots"].get(pid) or {}).get("walks") or 0) + int((st["skipped"].get(pid) or [0, 0])[1]) if st else 0
    return max(ce.LEAGUE_MINIMUM_AAV_M, float(entry.get("ask_aav_m") or 0.0) * (0.90 ** min(4, cuts)))


def _open_lot(session: Any, st: Dict[str, Any], pid: str, *, by_user: bool = False, main: bool = False) -> Optional[Dict[str, Any]]:
    entry = _unsigned(session, pid)
    if entry is None:
        return None
    player = entry["player_ref"]
    if by_user and getattr(player, "_euro_signable_flag", True) is False:
        raise LiveError(str(getattr(player, "_euro_block_reason", "") or "He is under contract in Europe."))
    rng = _rng(st, f"lot{pid}")
    prev = st["lots"].get(pid) or {}
    ask = _ask_now(st, pid, entry)
    last = _phase(st["t"])[0] == "last"
    ovr = float(entry["overall"])
    length = 120.0 if main else (60.0 if (last or by_user) else 75.0 + (20.0 if ovr >= 84 else 0.0) + rng.uniform(-5, 8))
    twist = ""
    if not main and not by_user and not prev:
        roll = rng.random()
        twist = "hothead" if roll < 0.10 else ("mystery" if roll < 0.20 else ("fax" if roll < 0.30 else ""))
    if twist == "hothead":
        length *= 0.6
    utid = _utid(session)
    max_term = ce.cba_max_term(_league(session), own_team=False)
    lot: Dict[str, Any] = {
        "pid": pid, "name": entry["name"], "pos": entry["position"], "ovr": int(round(ovr)), "age": int(entry["age"]),
        "status": "open", "ask": round(ask, 3), "first_ask": prev.get("first_ask") or round(ask, 3),
        "want_years": min(max_term, fm._fa_preferred_years(player)),
        "opened": round(st["t"], 2), "closes": round(st["t"] + length, 2), "length": round(length, 1), "extra": 0.0,
        "bids": {}, "lead": "", "raises": 0, "brawl": False, "last_bid": st["t"], "main": main, "twist": twist,
        "hidden": "", "log": [], "walks": int(prev.get("walks") or 0), "called": by_user,
        "user_k": {str(y): round(_worth(session, player, utid, y), 4) for y in range(1, max_term + 1)},
        "boost": float(prev.get("boost") or 1.0), "peek": bool(prev.get("peek")), "banned": bool(prev.get("banned")),
        "shady": None, "face": _face_row(session, player, entry), "fit": _fit(session, player, entry),
    }
    lot["fighters"] = _pick_fighters(session, st, lot, player, rng)
    if not by_user and not main and len(lot["fighters"]) < (2 if ovr < 82 and st["phase"] in ("bell", "frenzy") else 1):
        # Nobody to fight. The daily market can have him; the user can still call him in.
        st["queue"] = [p for p in st["queue"] if p != pid]
        # He drops his price each time, so somebody bites in the later waves.
        st["skipped"][pid] = [round(st["t"], 1), int((st["skipped"].get(pid) or [0, 0])[1]) + 1]
        _sync_hold(session, st)
        return None
    if twist == "mystery" and lot["fighters"]:
        lot["hidden"] = rng.choice(sorted(lot["fighters"]))
    st["lots"][pid] = lot
    if pid in st["queue"]:
        st["queue"].remove(pid)
    _sync_hold(session, st)
    if main:
        _feed(st, "main", f"Big name: bidding is open on {lot['name']}", pid=pid)
    return lot


def _value(lot: Dict[str, Any], tid: str) -> float:
    return float((lot["bids"].get(tid) or {}).get("value") or 0.0)


def _set_lead(lot: Dict[str, Any]) -> None:
    lot["lead"] = max(lot["bids"], key=lambda k: _value(lot, k)) if lot["bids"] else ""


def _hit(lot: Dict[str, Any], t: float, kind: str, tid: str, aav: Optional[float] = None, by: str = "") -> None:
    lot["hit_id"] = int(lot.get("hit_id") or 0) + 1
    lot["log"] = (lot["log"] + [{"id": lot["hit_id"], "t": round(t, 1), "kind": kind, "tid": tid, "aav": aav, "by": by}])[-7:]


def _place_bid(session: Any, st: Dict[str, Any], lot: Dict[str, Any], tid: str, aav: float, years: int, k: float, *, big: bool = False) -> None:
    first = tid not in lot["bids"]
    lot["bids"][tid] = {"aav": round(aav, 3), "years": int(years), "value": aav * k, "t": round(st["t"], 1)}
    _set_lead(lot)
    lot["raises"] += 1
    lot["last_bid"] = st["t"]
    _hit(lot, st["t"], "enter" if first else ("haymaker" if big else "jab"), tid, round(aav, 3))
    left = lot["closes"] - st["t"]
    if left < SNIPE_S and lot["extra"] < SNIPE_TOTAL_S:
        add = min(SNIPE_S - left, SNIPE_TOTAL_S - lot["extra"])
        lot["closes"] = round(lot["closes"] + add, 2)
        lot["extra"] = round(lot["extra"] + add, 2)
    if not lot["brawl"] and lot["raises"] >= 8 and sum(1 for h in lot["log"] if h["kind"] in ("jab", "haymaker")) >= 3:
        lot["brawl"] = True
        _feed(st, "brawl", f"Bidding war: {len(lot['bids'])} clubs want {lot['name']}", pid=lot["pid"])


def _knock_out(session: Any, st: Dict[str, Any], lot: Dict[str, Any], tid: str, *, by: str = "", kind: str = "ko") -> None:
    f = lot["fighters"].get(tid)
    if not f or f["out"]:
        return
    f["out"] = True
    if lot["hidden"] == tid:
        lot["hidden"] = ""
    _hit(lot, st["t"], kind, tid, by=by)
    if by == _utid(session) and tid in lot["bids"] and tid not in st["grudges"]:
        st["grudges"].append(tid)
        _feed(st, "grudge", f"{_team_name(session, tid)} did not like losing that one. They will pay a little extra to beat you.", tid=tid)


def _headroom(session: Any, st: Dict[str, Any], lot: Dict[str, Any], tid: str) -> float:
    """The most this club can and will pay for this player right now."""
    f = lot["fighters"][tid]
    limit = float(f["limit"])
    if tid in st["grudges"] and _utid(session) in lot["bids"]:
        limit *= 1.04
    if (lot.get("shady") or {}).get("tid") == tid and lot["shady"].get("real") and not lot["shady"].get("called"):
        limit *= 1.08
    return min(limit, _room(session, st, tid, lot["pid"]))


def _cpu_turn(session: Any, st: Dict[str, Any], lot: Dict[str, Any], tid: str, rng: random.Random) -> None:
    f = lot["fighters"][tid]
    left = lot["closes"] - st["t"]
    pace = (3.0, 6.0) if left < 12 else ((6.0, 12.0) if _phase(st["t"])[0] == "last" else (9.0, 18.0))
    f["next"] = round(st["t"] + rng.uniform(*pace), 2)
    lead = lot["lead"]
    if lead == tid:
        return
    cap = _headroom(session, st, lot, tid)
    if not lead:
        want = lot["ask"] * rng.uniform(0.80, 0.90)
    else:
        big = rng.random() < 0.12
        step = rng.uniform(0.07, 0.11) if big else rng.uniform(0.01, 0.04)
        want = _value(lot, lead) * (1.0 + step) / f["k"]
        if want > cap:
            want = _value(lot, lead) * 1.005 / f["k"]
    if want > cap + 1e-6:
        _knock_out(session, st, lot, tid, by=lead)
        return
    aav = min(cap, max(ce.LEAGUE_MINIMUM_AAV_M, want))
    haymaker = bool(lead) and aav * f["k"] > _value(lot, lead) * 1.06
    _place_bid(session, st, lot, tid, aav, f["years"], f["k"], big=haymaker)
    if haymaker and lead == _utid(session):
        _feed(st, "outbid", f"{'A mystery club' if lot['hidden'] == tid else _team_name(session, tid)} outbid you by a lot for {lot['name']}", pid=lot["pid"], tid=tid)


# ---------------------------------------------------------------------------
# deciding a fight


def _sign_user(session: Any, st: Dict[str, Any], lot: Dict[str, Any], player: Any) -> Dict[str, Any]:
    bid = lot["bids"][_utid(session)]
    ntc, nmc = _clauses(lot["ovr"], bid["years"])
    team = _team(session, _utid(session))
    res = ce.sign_player_to_team(player, team, _league(session), _season(session), {
        "aav_m": bid["aav"], "years": bid["years"], "ntc": ntc, "nmc": nmc, "ntc_mode": "FULL" if ntc else "NONE",
        "contract_category": "nhl_one_way", "nhl_roster": True, "context": "ufa",
        "force": True, "resolve_pending": True, "_session": session,
    })
    if not (res.get("ok") and res.get("status") == "accepted"):
        return res
    # mark_fa_player_signed only flags him; the "who" is needed by the star limit and the recap.
    fm.record_user_fa_offer(session, player_id=lot["pid"], aav_m=bid["aav"], years=bid["years"], ntc=ntc, nmc=nmc, status="accepted")
    fm.mark_fa_player_signed(session, lot["pid"])
    e = _entries(session).get(lot["pid"])
    if isinstance(e, dict):
        e.update(signed_team_id=_utid(session), signed_team_name=_team_name(session, _utid(session)),
                 signed_aav_m=bid["aav"], signed_years=bid["years"])
    log = getattr(session, "cpu_fa_signings", None)
    if not isinstance(log, dict):
        log = session.cpu_fa_signings = {"signings": []}
    log.setdefault("signings", []).append({
        "team_id": _utid(session), "team_name": _team_name(session, _utid(session)), "team_abbrev": _abbr(session, _utid(session)),
        "player_id": lot["pid"], "name": lot["name"], "aav_m": bid["aav"], "years": bid["years"], "position": lot["pos"],
        "overall": lot["ovr"], "day": int(getattr(session, "fa_market_day", 0) or 0), "source": "user",
    })
    st["user_signed"] = True
    return res


def _clauses(ovr: float, years: int) -> Tuple[bool, bool]:
    """No-trade / no-move promises good players expect. Same rule for every club."""
    nmc = ovr >= 90 and years >= 5
    return bool(ovr >= 84 and not nmc), bool(nmc)


def _note_signing(session: Any, st: Dict[str, Any], *, tid: str, pid: str, name: str, pos: str, ovr: int, aav: float, years: int, ask: float, at: Optional[float] = None, why: str = "", lot: bool = False) -> None:
    st["signs"].append({"tid": tid, "pid": pid, "name": name, "pos": pos, "ovr": int(ovr), "aav": round(float(aav), 3),
                        "years": int(years), "ask": round(float(ask or 0), 3), "t": round(st["t"] if at is None else at, 1)})
    mine = tid == _utid(session)
    _feed(st, "mine" if mine else "sign",
          f"{'You sign' if mine else _team_name(session, tid) + ' sign'} {name}: {_money(aav)} a year, {years} year{'s' if years != 1 else ''}",
          at=at, tid=tid, pid=pid, big=bool(lot or ovr >= 80), why=why)


def _decide(session: Any, st: Dict[str, Any], lot: Dict[str, Any]) -> None:
    """Time is up: the best offer he can really get wins, if it is close to his price."""
    utid = _utid(session)
    entry = _unsigned(session, lot["pid"])
    user_in = utid in lot["bids"]
    lot["ended"] = round(st["t"], 2)
    if entry is None:
        lot["status"] = "gone"
        return
    player = entry["player_ref"]
    floor = lot["ask"] * FLOOR_SHARE
    order = sorted((t for t in lot["bids"] if _value(lot, t) >= floor), key=lambda t: -_value(lot, t))
    entry["offers"] = [{"team_id": t, "team_name": _team_name(session, t), "team_abbrev": _abbr(session, t), "aav_m": b["aav"],
                        "years": b["years"], "day": int(getattr(session, "fa_market_day", 0) or 0), "is_user": t == utid}
                       for t, b in lot["bids"].items()]
    entry["offer_count"] = len(entry["offers"])
    winner, why, trouble = "", "", ""
    for tid in order:
        bid = lot["bids"][tid]
        if tid == utid:
            res = _sign_user(session, st, lot, player)
            if res.get("ok") and res.get("status") == "accepted":
                winner = tid
                break
            trouble = str(res.get("reason") or "The deal could not be filed")
            continue
        ntc, nmc = _clauses(lot["ovr"], bid["years"])
        row = fm.sign_with_best_cpu_rival(
            session, player,
            [{"team_id": tid, "aav_m": bid["aav"], "years": bid["years"], "ntc": ntc, "nmc": nmc}],
            path="outbid" if user_in else "market",
        )
        if row is not None:
            winner = tid
            why = str((row.get("why") or {}).get("label") or "")
            break
    lot["hidden"] = ""
    if winner:
        bid = lot["bids"][winner]
        lot.update(status="signed", winner=winner, why=why)
        _drop_ctx(session, winner)
        _hit(lot, st["t"], "win", winner, bid["aav"])
        _note_signing(session, st, tid=winner, pid=lot["pid"], name=lot["name"], pos=lot["pos"], ovr=lot["ovr"], aav=bid["aav"],
                      years=bid["years"], ask=lot["first_ask"], why=why, lot=True)
        if user_in and winner != utid:
            mine = lot["bids"][utid]
            st["lost"].append({"pid": lot["pid"], "name": lot["name"], "ovr": lot["ovr"], "tid": winner, "aav": bid["aav"], "years": bid["years"],
                               "mine": mine["aav"], "mine_years": mine["years"], "why": trouble or why})
        if lot["raises"] > int((st.get("best_brawl") or {}).get("raises") or 0):
            st["best_brawl"] = {"pid": lot["pid"], "name": lot["name"], "raises": lot["raises"], "clubs": len(lot["bids"]), "tid": winner, "aav": bid["aav"]}
    else:
        lot["status"] = "walked"
        lot["walks"] += 1
        if lot["walks"] <= 2 and st["t"] < EVENT_S - 60:
            st["queue"].insert(min(len(st["queue"]), 6), lot["pid"])
            _feed(st, "walk", f"{lot['name']} turns everybody down. He will be back, and cheaper.", pid=lot["pid"])
        else:
            _feed(st, "walk", f"{lot['name']} turns everybody down.", pid=lot["pid"])
    _sync_hold(session, st)


# ---------------------------------------------------------------------------
# the clock


def _sync_hold(session: Any, st: Dict[str, Any]) -> None:
    """The background market leaves the event's players alone."""
    session._fa_live_hold = set(st["queue"]) | {m[1] for m in st["mains"]} | {l["pid"] for l in _open_lots(st)} if st["status"] == "live" else set()


def _background_day(session: Any, st: Dict[str, Any]) -> None:
    from services.franchise_offseason import advance_free_agency_day

    # Clubs keep the money they are leading with here out of the daily market.
    session._fa_live_promised = {l["lead"]: _promised(st, l["lead"])[0] for l in _open_lots(st) if l["lead"]}
    try:
        with ce.market_value_memo():
            res = advance_free_agency_day(session, days=1, assemble=False)
    finally:
        session._fa_live_promised = {}
    st["day"] = int(res.get("day") or 0)
    _drop_ctx(session)
    for lot in _open_lots(st):
        # A re-signed restricted player can still eat a club's money: it has to pull its bid.
        tid = lot["lead"]
        if tid and tid != _utid(session) and float(lot["bids"][tid]["aav"]) > _room(session, st, tid, lot["pid"]) + 1e-6:
            lot["bids"].pop(tid)
            _set_lead(lot)
            _knock_out(session, st, lot, tid, kind="broke")
    rows = list((res.get("tick") or {}).get("signings") or [])
    for i, r in enumerate(rows):
        _note_signing(session, st, tid=str(r.get("team_id")), pid=str(r.get("player_id")), name=str(r.get("name")), pos=str(r.get("position")),
                      ovr=int(r.get("overall") or 0), aav=float(r.get("aav_m") or 0), years=int(r.get("years") or 1), ask=0.0,
                      at=min(EVENT_S, st["t"] + i * (DAY_S - 1) / max(1, len(rows))))
    # A restricted player's old club can answer an offer sheet on any market day.
    # Players signed from the user's earlier (pre-event) offers show up here too.
    for r in (res.get("user_resolve") or {}).get("signed") or []:
        st["user_signed"] = True
        _note_signing(session, st, tid=_utid(session), pid=str(r.get("player_id")), name=str(r.get("name")), pos="", ovr=0,
                      aav=float(r.get("aav_m") or 0), years=int(r.get("years") or 1), ask=0.0)


def _refill(session: Any, st: Dict[str, Any]) -> None:
    held = set(st["queue"]) | {m[1] for m in st["mains"]} | {l["pid"] for l in _open_lots(st)}
    done = {p for p, l in st["lots"].items() if l["walks"] > 2}
    done |= {p for p, (at, n) in st["skipped"].items() if st["t"] - at < (20 if st["phase"] == "last" else 45) or n > 6}
    rest = [e for p, e in _entries(session).items()
            if e.get("state") != fm.STATE_SIGNED and p not in held and p not in done and float(e.get("overall") or 0) >= 70
            and getattr(e.get("player_ref"), "_euro_signable_flag", True) is not False]
    rest.sort(key=lambda e: -float(e.get("overall") or 0))
    st["queue"].extend(str(e["player_id"]) for e in rest[:10])


def _maybe_shady(session: Any, st: Dict[str, Any], rng: random.Random) -> None:
    """Now and then a rival looks like it is cheating. The clue is a hint, not proof."""
    if st["t"] < st["next_shady"]:
        return
    st["next_shady"] = st["t"] + rng.uniform(55, 95)
    lots = [l for l in _open_lots(st) if not l["shady"] and l["closes"] - st["t"] > 14 and not l["hidden"]
            and any(not f["out"] and t in l["bids"] for t, f in l["fighters"].items())]
    if not lots:
        return
    lot = max(lots, key=lambda l: (_utid(session) in l["bids"], l["ovr"] + rng.random() * 6))
    tid = rng.choice(sorted(t for t, f in lot["fighters"].items() if not f["out"] and t in lot["bids"]))
    strong = rng.random() < 0.5
    clue = rng.choice(
        ["offered his agent a side payment", "had him at a team dinner before the market opened", "texted him their offer last week"]
        if strong else
        ["seem to know every number already", "keep calling his agent", "are bidding very confidently"]
    )
    lot["shady"] = {"tid": tid, "real": rng.random() < (0.85 if strong else 0.40), "strong": strong, "clue": clue, "called": False}
    _feed(st, "shady", f"Possible tampering: {_team_name(session, tid)} {clue}.", pid=lot["pid"], tid=tid)


def _step(session: Any, st: Dict[str, Any], dt: float) -> None:
    st["t"] = min(EVENT_S, st["t"] + dt)
    t = st["t"]
    st["heat"] = max(0.0, st["heat"] - 0.10 * dt)
    key, label = _phase(t)
    if key != st["phase"]:
        st["phase"] = key
        _feed(st, "phase", f"{label}!")
    while st["next_day"] <= t and t < EVENT_S:
        st["next_day"] += DAY_S
        _background_day(session, st)
    rng = _rng(st, "step")
    for lot in _open_lots(st):
        if t < lot["closes"]:
            for tid, f in sorted(lot["fighters"].items(), key=lambda kv: kv[1]["next"]):
                if not f["out"] and f["next"] <= t and float(st["box"].get(tid) or 0) <= t:
                    _cpu_turn(session, st, lot, tid, rng)
            alive = [x for x, f in lot["fighters"].items() if not f["out"] and x != lot["lead"]]
            quiet = t - max(lot["last_bid"], lot["opened"] + 12)
            if lot["lead"] and not alive and quiet >= 12 and _value(lot, lot["lead"]) >= lot["ask"] * FLOOR_SHARE:
                lot["closes"] = min(lot["closes"], round(t + 12, 2))
                lot["going"] = True
            else:
                lot["going"] = False
        elif lot["twist"] == "fax":
            lot["twist"] = "faxed"
            lot["closes"] = round(t + 12, 2)
            _feed(st, "fax", f"Paperwork delay on {lot['name']}. 12 more seconds.", pid=lot["pid"])
        if t >= lot["closes"] and t < EVENT_S:
            _decide(session, st, lot)
    if t >= EVENT_S:
        _buzzer(session, st)
        return
    _maybe_shady(session, st, rng)
    # New fights, one at a time so the countdowns do not all end together.
    target = {"bell": 4, "frenzy": 4, "second": 4, "last": 6}[key]
    if t >= st["next_lot"] and EVENT_S - t > 12:
        if len(st["queue"]) < 3:
            _refill(session, st)
        ready = [p for p in st["queue"] if t - float((st["lots"].get(p) or {}).get("ended") or -99) > 20]
        if st["mains"] and t >= st["mains"][0][0]:
            pid = st["mains"].pop(0)[1]
            if pid not in {l["pid"] for l in _open_lots(st)}:
                _open_lot(session, st, pid, main=True)
        elif len(_open_lots(st)) < target and ready:
            for pid in ready[:5]:
                if _open_lot(session, st, pid) is not None:
                    break
                if pid in st["queue"]:
                    st["queue"].remove(pid)
        st["next_lot"] = t + (1.5 if t < 12 else 3.5)


def _buzzer(session: Any, st: Dict[str, Any]) -> None:
    if st["status"] != "live":
        return
    for lot in _open_lots(st):
        _decide(session, st, lot)
    st["status"] = "done"
    st["queue"], st["mains"] = [], []
    _sync_hold(session, st)
    st["phase"] = "done"
    _feed(st, "phase", "Time is up. Free agency is over.")
    try:
        # Everyone who was held back for a fight gets one normal market day, and the
        # stage payload is rebuilt from the finished books.
        from services.franchise_offseason import advance_free_agency_day

        res = advance_free_agency_day(session, days=1)
        for r in (res.get("tick") or {}).get("signings") or []:
            _note_signing(session, st, tid=str(r.get("team_id")), pid=str(r.get("player_id")), name=str(r.get("name")), pos=str(r.get("position")),
                          ovr=int(r.get("overall") or 0), aav=float(r.get("aav_m") or 0), years=int(r.get("years") or 1), ask=0.0, at=EVENT_S)
    except Exception:
        _log.warning("market day after the buzzer failed", exc_info=True)
    _drop_ctx(session)


def _run(session: Any, st: Dict[str, Any], seconds: float) -> None:
    left = seconds
    while left > 1e-6 and st["status"] == "live":
        dt = min(1.0, left)
        _step(session, st, dt)
        left -= dt


# ---------------------------------------------------------------------------
# public moves


def _check_stage(session: Any) -> None:
    if str(getattr(session, "phase", "") or "") != "offseason" or str(getattr(session, "offseason_stage", "") or "") != "free_agency":
        raise LiveError("The Frenzy only runs in July, when free agency opens.")


def start(session: Any) -> Dict[str, Any]:
    with _lock(session):
        _check_stage(session)
        if _state(session) is None:
            if not getattr(session, "free_agency_open", False):
                from services.franchise_offseason import _open_free_agency

                _open_free_agency(session, force=True)
            fm.ensure_fa_market_book(session)
            _drop_ctx(session)
            seed = f"{getattr(session, 'session_id', '')}|{_season(session)}|{_utid(session)}"
            rng = random.Random(seed)
            pool = [e for e in _entries(session).values()
                    if e.get("state") != fm.STATE_SIGNED and float(e.get("overall") or 0) >= MIN_LOT_OVR
                    and e.get("player_ref") is not None and getattr(e["player_ref"], "_euro_signable_flag", True) is not False]
            pool.sort(key=lambda e: -float(e["overall"]))
            ids = [str(e["player_id"]) for e in pool[:84]]
            mains = [[at, pid] for at, pid in zip(MAIN_EVENTS_AT, ids)]
            # Every fifth fight is a big name, so there is a reason to save money for later.
            stars, rest = ids[len(mains):16], ids[16:]
            jitter = {pid: i + rng.uniform(0, 26) for i, pid in enumerate(rest)}
            rest.sort(key=lambda pid: jitter[pid])
            rng.shuffle(stars)
            queue: List[str] = []
            while rest or stars:
                queue += rest[:4] + stars[:1]
                rest, stars = rest[4:], stars[1:]
            session.fa_live = {
                "version": 1, "season": _season(session), "seed": seed, "status": "live", "t": 0.0, "last": time.time(),
                "paused": False, "phase": "bell", "day": int(getattr(session, "fa_market_day", 0) or 0),
                "next_day": DAY_S, "next_lot": 0.0, "next_shady": 50.0, "mains": mains,
                "queue": queue, "lots": {}, "skipped": {}, "club_fights": {}, "grudges": [], "box": {}, "heat": 0.0,
                "caught": [], "tricks": 0, "feed": [], "feed_id": 0, "signs": [], "lost": [], "best_brawl": {}, "rolls": 0,
            }
            st = session.fa_live
            _sync_hold(session, st)
            _feed(st, "phase", "The market is open.")
            _run(session, st, 1.0)
        return view(session)


def beat(session: Any, *, since: int = 0, skip: bool = False, focus: str = "", day: int = -1) -> Dict[str, Any]:
    with _lock(session):
        st = _state(session)
        if st and st["status"] == "live":
            now = time.time()
            real = max(0.0, now - float(st.get("last") or now))
            st["last"] = now
            if skip:
                st["paused"] = False
                _run(session, st, SKIP_CHUNK_S)
            elif not st.get("paused"):
                _run(session, st, min(MAX_BEAT_S, real))
        return view(session, since=since, quote=focus, day=day)


def finish_if_running(session: Any) -> bool:
    """Play the rest of a running event in one go (used when the season moves on)."""
    with _lock(session):
        st = _state(session)
        if not st or st["status"] != "live":
            return False
        st["paused"] = False
        _run(session, st, EVENT_S)
        return True


def _live(session: Any) -> Dict[str, Any]:
    _check_stage(session)
    st = _state(session)
    if not st or st["status"] != "live":
        raise LiveError("The event is not running.")
    return st


def _not_boxed(session: Any, st: Dict[str, Any]) -> None:
    left = float(st["box"].get(_utid(session)) or 0) - st["t"]
    if left > 0:
        raise LiveError(f"You are suspended for {math.ceil(left)} more seconds.")


def _take_price(session: Any, lot: Dict[str, Any], years: int, punch: str = "jab") -> Optional[float]:
    """Salary that puts the user in front on this term. None: he will not play here."""
    k = float(lot["user_k"].get(str(years)) or 0.0) * float(lot["boost"])
    if k <= 0:
        return None
    utid = _utid(session)
    rivals = [_value(lot, t) for t in lot["bids"] if t != utid]
    need = max(max(rivals, default=0.0) * PUNCHES[punch], lot["ask"] * FLOOR_SHARE * (PUNCHES[punch] if not rivals else 1.0))
    aav = math.ceil(need / k * 40 - 1e-9) / 40  # steps of $25K, always rounded up
    mine = lot["bids"].get(utid)
    if mine and int(mine["years"]) == int(years) and lot["lead"] == utid:
        aav = max(aav, float(mine["aav"]) * PUNCHES[punch] if punch != "jab" else 0.0)
    return round(max(ce.league_minimum_aav(_league(session)), aav), 3)


def bid(session: Any, *, player_id: str, years: int, punch: str = "jab", max_aav_m: Optional[float] = None) -> Dict[str, Any]:
    with _lock(session):
        st = _live(session)
        _not_boxed(session, st)
        pid, utid = str(player_id or ""), _utid(session)
        if punch not in PUNCHES:
            raise LiveError("Unknown bid.")
        lot = st["lots"].get(pid)
        if lot is None or lot["status"] != "open":
            if _unsigned(session, pid) is None:
                raise LiveError("He has already signed.")
            if EVENT_S - st["t"] < 5:
                raise LiveError("Too late to open bidding on a new player.")
            if lot is not None and lot.get("banned"):
                raise LiveError("The league has shut you out of the bidding for him.")
            lot = _open_lot(session, st, pid, by_user=True)
            if lot is None:
                raise LiveError("He has already signed.")
        if lot["banned"]:
            raise LiveError("The league has shut you out of the bidding for him.")
        years = max(1, min(int(years or 1), len(lot["user_k"])))
        aav = _take_price(session, lot, years, punch)
        if aav is None:
            raise LiveError(f"{lot['name']} will not play in your city.")
        if max_aav_m is not None and aav > float(max_aav_m) + 1e-6:
            # The price moved between his screen and the server. Never spend more than he saw.
            raise LiveError(f"Another club bid first. It now takes {_money(aav)}.")
        top = ce.league_max_salary_m(_league(session))
        if aav > top + 1e-6:
            raise LiveError(f"That is over the league's top salary ({_money(top)}).")
        room = _room(session, st, utid, pid)
        if aav > room + 1e-6:
            raise LiveError(f"You need {_money(aav)} but only have {_money(room)} free.")
        rival = lot["lead"] if lot["lead"] != utid else ""
        _place_bid(session, st, lot, utid, aav, years, float(lot["user_k"][str(years)]) * float(lot["boost"]), big=punch == "haymaker")
        if punch == "haymaker":
            rng = _rng(st, "flinch")
            for tid, f in lot["fighters"].items():
                if not f["out"] and rng.random() < FLINCH_CHANCE:
                    _knock_out(session, st, lot, tid, by=utid, kind="flinch")
        for tid, f in lot["fighters"].items():
            if not f["out"]:
                f["next"] = max(f["next"], st["t"] + 1.5)
        lot["hit_by_user"] = rival
        return view(session, focus=pid)


def sign_kid(session: Any, *, player_id: str) -> Dict[str, Any]:
    """A college or undrafted player: one flat entry-level deal, an answer on the spot. Works on any market day."""
    from services.summer_kids import sign_user

    with _lock(session):
        _check_stage(session)
        res = sign_user(session, str(player_id or ""))
        if not res.get("ok"):
            raise LiveError(str(res.get("reason") or "The deal could not be filed."))
        _drop_ctx(session, _utid(session))
        st = _state(session)
        if st is not None:
            st["signs"].append({"tid": _utid(session), "pid": str(player_id), "name": res["name"], "pos": "", "ovr": 0, "aav": res["aav_m"],
                                "years": res["years"], "ask": 0.0, "t": round(st["t"], 1)})
            _feed(st, "mine", res["text"], tid=_utid(session), pid=str(player_id), big=True)
        out = view(session)
        out["result"] = {"kind": "ok", "text": res["text"]}
        out["roster_changed"] = True
        return out


def call(session: Any, *, player_id: str) -> Dict[str, Any]:
    """Bring any unsigned player onto the ice without bidding yet."""
    with _lock(session):
        st = _live(session)
        _not_boxed(session, st)
        pid = str(player_id or "")
        lot = st["lots"].get(pid)
        if lot is None or lot["status"] != "open":
            if EVENT_S - st["t"] < 5:
                raise LiveError("Too late to open bidding on a new player.")
            if lot is not None and lot.get("banned"):
                raise LiveError("The league has shut you out of the bidding for him.")
            if sum(1 for l in _open_lots(st) if l["called"]) >= 3:
                raise LiveError("You already opened bidding on three players. Finish one of those first.")
            if _open_lot(session, st, pid, by_user=True) is None:
                raise LiveError("He has already signed.")
        return view(session, focus=pid)


def trick_chance(st: Dict[str, Any], kind: str) -> float:
    return min(0.90, TRICKS[kind][1] + float(st["heat"]) * 0.0045)


def _punish(session: Any, st: Dict[str, Any], tid: str, count: int) -> str:
    """Real league punishment, through the same sanction ledger other scandals use."""
    from services import espionage as esp

    rng = _rng(st, "punish")
    fine, cap, rnd = [((0.2, 0.5), (0.5, 1.0), None), ((0.5, 1.0), (1.0, 2.0), 2), ((1.0, 2.0), (2.0, 3.0), 1)][min(2, max(0, count - 1))]
    san = esp._sanction(session, tid, f"fa_tampering_{_season(session)}_{st['rolls']}", fine, cap, rnd, rng, season=_cap_season(session))
    _drop_ctx(session, tid)
    return esp._sanction_line(san) if san else "a warning"


def trick(session: Any, *, player_id: str, kind: str) -> Dict[str, Any]:
    with _lock(session):
        st = _live(session)
        _not_boxed(session, st)
        if kind not in TRICKS:
            raise LiveError("Unknown trick.")
        utid = _utid(session)
        lot = st["lots"].get(str(player_id or ""))
        if lot is None or lot["status"] != "open":
            raise LiveError("The bidding on him is over.")
        if lot["banned"]:
            raise LiveError("The league has shut you out of the bidding for him.")
        if kind == "peek" and lot["peek"]:
            raise LiveError("You already saw their books.")
        if kind == "dinner" and lot["boost"] > 1.0:
            raise LiveError("You already took him to dinner.")
        target = ""
        if kind == "rumour":
            alive = [t for t, f in lot["fighters"].items() if not f["out"]]
            if not alive:
                raise LiveError("There are no other clubs left in this one.")
            target = lot["lead"] if lot["lead"] in alive else max(alive, key=lambda t: _value(lot, t))
        chance = trick_chance(st, kind)
        st["tricks"] += 1
        st["heat"] = min(100.0, st["heat"] + TRICKS[kind][2])
        if _rng(st, "caught").random() < chance:
            count = len(st["caught"]) + 1
            line = _punish(session, st, utid, count)
            lot["bids"].pop(utid, None)
            lot["banned"] = True
            _set_lead(lot)
            st["box"][utid] = st["t"] + BOX_USER_S
            st["caught"].append({"t": round(st["t"], 1), "kind": kind, "name": lot["name"], "punishment": line})
            _hit(lot, st["t"], "whistle", utid)
            _feed(st, "caught", f"Your club is caught tampering with {lot['name']}: {line}.", pid=lot["pid"], tid=utid, big=True)
            out = view(session, focus=lot["pid"])
            out["result"] = {"kind": "caught", "trick": kind, "text": f"You are out of the bidding for {lot['name']} and suspended for {int(BOX_USER_S)} seconds. The league hands you {line}."}
            return out
        if kind == "peek":
            lot["peek"] = True
            text = "Got it. Every rival's true limit is on the board."
        elif kind == "dinner":
            lot["boost"] = DINNER_BOOST
            mine = lot["bids"].get(utid)
            if mine:
                mine["value"] *= DINNER_BOOST
                _set_lead(lot)
            text = f"{lot['name']} enjoyed the dinner. Your offers count for 8% more with him."
        else:
            hidden = lot["hidden"] == target
            lot["bids"].pop(target, None)
            _set_lead(lot)
            _knock_out(session, st, lot, target, by="", kind="rumour")
            text = f"{'The mystery club was ' if hidden else ''}{_team_name(session, target)}{'. They' if hidden else ''} panicked and pulled out."
        out = view(session, focus=lot["pid"])
        out["result"] = {"kind": "ok", "trick": kind, "text": text}
        return out


def whistle(session: Any, *, player_id: str) -> Dict[str, Any]:
    with _lock(session):
        st = _live(session)
        _not_boxed(session, st)
        lot = st["lots"].get(str(player_id or ""))
        sh = (lot or {}).get("shady")
        if not lot or lot["status"] != "open" or not sh or sh["called"]:
            raise LiveError("There is nothing to report here.")
        sh["called"] = True
        tid = sh["tid"]
        if sh["real"]:
            st["box"][tid] = st["t"] + BOX_CPU_S
            line = _punish(session, st, tid, 1)
            lot["bids"].pop(tid, None)
            _set_lead(lot)
            _knock_out(session, st, lot, tid, kind="whistle")
            st["heat"] = max(0.0, st["heat"] - 25.0)
            _feed(st, "whistle", f"{_team_name(session, tid)} caught tampering with {lot['name']} and removed: {line}.", pid=lot["pid"], tid=tid, big=True)
            result = {"kind": "ok", "text": f"You were right. {_team_name(session, tid)} are out of the bidding and suspended for {int(BOX_CPU_S)} seconds."}
        else:
            st["box"][_utid(session)] = st["t"] + BOX_WRONG_CALL_S
            _hit(lot, st["t"], "whistle", _utid(session))
            _feed(st, "badcall", f"False report. {_team_name(session, tid)} did nothing wrong, so you are suspended for {int(BOX_WRONG_CALL_S)} seconds.", pid=lot["pid"], tid=tid)
            result = {"kind": "caught", "text": f"{_team_name(session, tid)} did nothing wrong. You are suspended for {int(BOX_WRONG_CALL_S)} seconds."}
        out = view(session, focus=lot["pid"])
        out["result"] = result
        return out


def pause(session: Any, *, on: bool = True) -> Dict[str, Any]:
    """Stop or restart the clock. Rivals wait too, so there is always time to read."""
    with _lock(session):
        st = _live(session)
        st["paused"] = bool(on)
        st["last"] = time.time()
        return view(session)


def pool(session: Any, *, query: str = "", pos: str = "", limit: int = 60) -> Dict[str, Any]:
    """Unsigned players who are not in a fight right now: the user can call any of them."""
    with _lock(session):
        st = _state(session)
        openp = {l["pid"] for l in _open_lots(st)} if st else set()
        q = str(query or "").strip().lower()
        groups = {"F": ("C", "LW", "RW"), "D": ("LD", "RD"), "G": ("G",)}.get(str(pos or "").upper())
        rows = []
        for pid, e in _entries(session).items():
            if e.get("state") == fm.STATE_SIGNED or pid in openp or e.get("player_ref") is None:
                continue
            if getattr(e["player_ref"], "_euro_signable_flag", True) is False:
                continue
            if groups and e.get("position") not in groups or q and q not in str(e.get("name") or "").lower():
                continue
            rows.append(e)
        rows.sort(key=lambda e: (-float(e.get("overall") or 0), str(e.get("name"))))
        return {"total": len(rows), "rows": [
            {"pid": str(e["player_id"]), "name": e["name"], "pos": e["position"], "ovr": int(e["overall"]), "age": int(e["age"]),
             "ask": round(float(e.get("ask_aav_m") or 0), 3), "want_years": fm._fa_preferred_years(e["player_ref"]),
             "face": _face_row(session, e["player_ref"], e)} for e in rows[: max(1, min(100, int(limit)))]]}


# ---------------------------------------------------------------------------
# what the page sees


def _hearts(session: Any, st: Dict[str, Any], lot: Dict[str, Any], tid: str) -> int:
    f = lot["fighters"][tid]
    if f["out"]:
        return 0
    lead = lot["lead"]
    price = float(lot["bids"][tid]["aav"]) if lead == tid else (_value(lot, lead) / f["k"] if lead else lot["ask"] * 0.85)
    spare = _headroom(session, st, lot, tid) / max(0.01, price) - 1.0
    return 3 if spare > 0.10 else (2 if spare > 0.04 else 1)


def _lot_view(session: Any, st: Dict[str, Any], lot: Dict[str, Any]) -> Dict[str, Any]:
    utid = _utid(session)
    hide = lot["hidden"]

    def who(tid: str) -> str:
        return "?" if tid and tid == hide else tid

    fighters = []
    for tid, f in lot["fighters"].items():
        b = lot["bids"].get(tid)
        fighters.append({
            "tid": who(tid), "hearts": _hearts(session, st, lot, tid) if lot["status"] == "open" else 0, "out": f["out"],
            "aav": b["aav"] if b else None, "years": b["years"] if b else f["years"], "value": round(_value(lot, tid), 3),
            "box": max(0.0, round(float(st["box"].get(tid) or 0) - st["t"], 1)),
            "limit": round(_headroom(session, st, lot, tid), 2) if lot["peek"] and not f["out"] and lot["status"] == "open" else None,
            "grudge": tid in st["grudges"] and tid != hide,
        })
    fighters.sort(key=lambda r: (r["out"], -r["value"]))
    prices: Dict[str, Any] = {}
    if lot["status"] == "open":
        prices = {str(y): {p: _take_price(session, lot, y, p) for p in PUNCHES} for y in range(1, len(lot["user_k"]) + 1)}
    k_mid = float(lot["user_k"].get("1") or 0.0)
    sh = lot.get("shady")
    mine = lot["bids"].get(utid)
    return {
        "pid": lot["pid"], "name": lot["name"], "pos": lot["pos"], "ovr": lot["ovr"], "age": lot["age"], "face": lot["face"],
        "status": lot["status"], "ask": lot["ask"], "want_years": lot["want_years"], "main": lot["main"], "brawl": lot["brawl"],
        "twist": lot["twist"], "left": max(0.0, round(lot["closes"] - st["t"], 2)), "length": lot["length"], "going": bool(lot.get("going")),
        "lead": who(lot["lead"]), "lead_bid": {k: lot["bids"][lot["lead"]][k] for k in ("aav", "years")} if lot["lead"] else None,
        "mine": {"aav": mine["aav"], "years": mine["years"], "value": round(_value(lot, utid), 3)} if mine else None, "fighters": fighters, "prices": prices,
        "likes_you": round((k_mid - 1.0) * 100), "raises": lot["raises"], "log": [{**h, "tid": who(h["tid"]), "by": who(h["by"])} for h in lot["log"]],
        "boost": lot["boost"] > 1.0, "peek": lot["peek"], "banned": lot["banned"], "fit": lot.get("fit"),
        "shady": {"tid": sh["tid"], "clue": sh["clue"], "strong": sh["strong"]} if sh and not sh["called"] else None,
        "winner": lot.get("winner") or "", "why": lot.get("why") or "", "walks": lot["walks"],
        "clauses": [bool(x) for x in _clauses(lot["ovr"], lot["want_years"])],
    }


def _asks(session: Any, st: Optional[Dict[str, Any]]) -> Dict[str, List[Any]]:
    """Everyone still on the board: price, years he wants, and 1 if he would play for the user's club.
    Players the user may not sign are left out."""
    utid, top = _utid(session), ce.cba_max_term(_league(session), own_team=False)
    return {
        str(pid): [round(_ask_now(st, pid, e), 3), min(top, fm._fa_preferred_years(e["player_ref"])), int(_worth(session, e["player_ref"], utid, 1) > 0)] for pid, e in _entries(session).items()
        if e.get("state") != fm.STATE_SIGNED and e.get("player_ref") is not None and getattr(e["player_ref"], "_euro_signable_flag", True) is not False
    }


def _quote(session: Any, st: Dict[str, Any], pid: str) -> Optional[Dict[str, Any]]:
    """What it costs to open the bidding on a player nobody is bidding on yet."""
    entry = _unsigned(session, pid)
    old = st["lots"].get(pid) or {}
    if entry is None or old.get("status") == "open":
        return None
    player, utid = entry["player_ref"], _utid(session)
    top = ce.cba_max_term(_league(session), own_team=False)
    lot = {"ask": round(_ask_now(st, pid, entry), 3), "bids": {}, "lead": "", "boost": float(old.get("boost") or 1.0),
           "user_k": {str(y): round(_worth(session, player, utid, y), 4) for y in range(1, top + 1)}}
    ovr = float(entry["overall"])
    return {"pid": pid, "ask": lot["ask"], "want_years": min(top, fm._fa_preferred_years(player)), "banned": bool(old.get("banned")),
            "prices": {str(y): {p: _take_price(session, lot, y, p) for p in PUNCHES} for y in range(1, top + 1)},
            "likes_you": round((float(lot["user_k"].get("1") or 0.0) - 1.0) * 100), "clauses": list(_clauses(ovr, 5)), "fit": _fit(session, player, entry)}


def _needs(session: Any) -> List[Dict[str, Any]]:
    c = _ctx(session, _utid(session)).get("counts") or {}
    return [
        {"key": key, "have": int(sum(c.get(p, 0) for p in ps)), "want": want}
        for key, ps, want in (("F", ("C", "LW", "RW"), 13), ("D", ("LD", "RD"), 7), ("G", ("G",), 2))
    ]


def _recap(session: Any, st: Dict[str, Any]) -> Dict[str, Any]:
    clubs: Dict[str, Dict[str, Any]] = {}
    for s in st["signs"]:
        c = clubs.setdefault(s["tid"], {"tid": s["tid"], "n": 0, "spent": 0.0, "best": None})
        c["n"] += 1
        c["spent"] = round(c["spent"] + s["aav"], 3)
        if not c["best"] or s["ovr"] > c["best"]["ovr"]:
            c["best"] = {"name": s["name"], "ovr": s["ovr"], "aav": s["aav"]}
    named = [s for s in st["signs"] if s["ask"] > 0 and s["ovr"] >= 78]
    return {
        "mine": [s for s in st["signs"] if s["tid"] == _utid(session)],
        "lost": st["lost"], "brawl": st["best_brawl"] or None, "caught": st["caught"], "tricks": st["tricks"],
        "clubs": sorted(clubs.values(), key=lambda c: -c["spent"]), "total": len(st["signs"]),
        "priciest": max(st["signs"], key=lambda s: s["aav"], default=None),
        "bargain": min(named, key=lambda s: s["aav"] / s["ask"], default=None),
    }


def view(session: Any, *, since: int = 0, focus: str = "", quote: str = "", day: int = -1) -> Dict[str, Any]:
    st = _state(session)
    utid = _utid(session)
    league = _league(session)
    teams = {
        str(getattr(t, "team_id", "") or getattr(t, "id", "")): {
            "abbr": ce._team_abbrev(t), "name": str(getattr(t, "name", "") or ""), "city": str(getattr(t, "city", "") or ""),
        } for t in list(getattr(league, "teams", None) or [])
    }
    base: Dict[str, Any] = {"ok": True, "user": utid, "teams": teams, "length": EVENT_S}
    if st is None:
        rows = sorted((e for e in _entries(session).values() if e.get("state") != fm.STATE_SIGNED and e.get("player_ref") is not None),
                      key=lambda e: -float(e.get("overall") or 0))
        room = _cap_space(session, utid)
        _drop_ctx(session)
        return {**base, "status": "lobby", "me": {"room": round(room, 3), "needs": _needs(session), "slots": int(_ctx(session, utid).get("slots_remaining") or 0)},
                "available": len(rows), "asks": _asks(session, None),
                "headliners": [{"pid": str(e["player_id"]), "name": e["name"], "pos": e["position"], "ovr": int(e["overall"]), "age": int(e["age"]),
                                "ask": round(float(e.get("ask_aav_m") or 0), 3), "face": _face_row(session, e["player_ref"], e)} for e in rows[:6]]}
    t = st["t"]
    if st["status"] == "live":
        shown = [l for l in st["lots"].values() if l["status"] == "open" or t - float(l.get("ended") or -99) < RESULT_SHOW_S or l["pid"] == focus]
        shown.sort(key=lambda l: (l["status"] != "open", l["closes"]))
        lots = [_lot_view(session, st, l) for l in shown]
        promised, n = _promised(st, utid)
        me = {
            "room": round(_room(session, st, utid), 3), "space": round(_cap_space(session, utid), 3), "promised": round(promised, 3), "leading": n,
            "slots": max(0, int(_ctx(session, utid).get("slots_remaining") or 0) - n), "needs": _needs(session), "heat": round(st["heat"]),
            "box": max(0.0, round(float(st["box"].get(utid) or 0) - t, 1)),
            "signed": [s for s in st["signs"] if s["tid"] == utid], "caught": len(st["caught"]),
        }
        nxt = []
        for at, pid in [(m[0], m[1]) for m in st["mains"][:1]] + [(0.0, p) for p in st["queue"]]:
            e = _unsigned(session, pid)
            if e:
                nxt.append({"pid": pid, "name": e["name"], "pos": e["position"], "ovr": int(e["overall"]), "main": at > 0, "in": max(0, round(at - t)) if at else None})
            if len(nxt) >= 5:
                break
        got: Dict[str, List[float]] = {}
        for s in st["signs"]:
            g = got.setdefault(s["tid"], [0, 0.0])
            g[0] += 1
            g[1] += s["aav"]
        fighting = {x for l in _open_lots(st) for x, f in l["fighters"].items() if not f["out"] and x != l["hidden"]}
        clubs = [{"tid": x, "n": int(got.get(x, [0, 0])[0]), "spent": round(got.get(x, [0, 0.0])[1], 1), "room": round(_ctx(session, x)["cap_space_m"], 1),
                  "fighting": x in fighting, "box": float(st["box"].get(x) or 0) > t, "grudge": x in st["grudges"]} for x in teams if x != utid]
        extra = {"lots": lots, "me": me, "next": nxt, "clubs": clubs, "quote": _quote(session, st, quote) if quote else None,
                 "signs": [{k: s[k] for k in ("tid", "pid", "aav", "years", "t")} for s in st["signs"] if s["t"] <= t],
                 # Prices move once a day, so the list is only sent when the page is a day behind.
                 "asks": _asks(session, st) if int(day) != int(st["day"]) else None,
                 "tricks": [{"kind": k, "label": v[0], "chance": round(trick_chance(st, k) * 100)} for k, v in TRICKS.items()]}
    else:
        extra = {"recap": _recap(session, st)}
    key, label = _phase(t)
    st["rev"] = int(st.get("rev") or 0) + 1  # lets the page drop an answer that arrives late
    return {**base, "rev": st["rev"], "status": st["status"], "left": round(EVENT_S - t, 2), "phase": {"key": key, "label": label}, "paused": bool(st.get("paused")),
            "day": st["day"], "feed": [f for f in st["feed"] if f["id"] > since and f["t"] <= t][-30:], **extra}
