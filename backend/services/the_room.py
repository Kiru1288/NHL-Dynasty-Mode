"""The room: who is friends with whom.

A friendship comes from things that happened: seasons in the same room (real ones before the save, simulated ones after),
the same small hockey country, the same age, and a bit of plain luck between two people. It then does things: send a man
away and his friends are down, leave a newcomer alone and he slowly loses heart, and a free agent likes a club where a
close friend plays (every club, not only yours). You can put a man on the road with a roommate, and ask a player to call
a friend who needs a contract.

State: ``session.the_room`` = {"for", "men": {id: name}, "mates": {id: {"with", "since"}}, "calls": {"season", "done": {friend id: caller id}}, "week"}.
Friendships between roommates grow in ``session.room_ties`` {"id|id": points}; everything else is worked out on request.
"""
from __future__ import annotations

import logging
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

FRIEND, CLOSE = 45, 62
MAX_MATES, MATE_DAYS, MATE_GAIN = 3, 70, 34
MAX_CALLS = 3
CALL_ASK = 0.95
_BIO: Dict[str, Tuple[Any, Any]] = {}
_COUNTRY = {"CAN": "CANADA", "USA": "UNITED STATES", "US": "UNITED STATES", "SWE": "SWEDEN", "FIN": "FINLAND", "RUS": "RUSSIA", "CZE": "CZECHIA", "CZECH REPUBLIC": "CZECHIA", "SVK": "SLOVAKIA", "SUI": "SWITZERLAND", "CHE": "SWITZERLAND", "GER": "GERMANY"}


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "the_room", None)
    if not isinstance(st, dict) or st.get("for") != _uid(s):
        st = s.the_room = {"for": _uid(s), "men": None, "mates": {}, "calls": {"season": _season(s), "done": {}}, "week": -1}
    if not isinstance(getattr(s, "room_ties", None), dict):
        s.room_ties = {}
    return st


# ------------------------------------------------------------------ how close are two men
def _bio(s: Any, p: Any) -> Dict[str, Any]:
    """Where he has played, per season. Cached for one season."""
    from services.legacy_hall import ensure_legacy

    pid = str(p.id)
    key = (id(s), _season(s))
    had = _BIO.get(pid)
    if had and had[0] == key:
        return had[1]
    h = ensure_legacy(s)
    names = {}
    for tid, fr in (h.get("franchises") or {}).items():
        for v in [{"identity": fr.get("original_identity") or {}}] + list(fr.get("identity_versions") or []):
            names[str((v.get("identity") or {}).get("name") or "").lower()] = str(tid)
    row = (h.get("players") or {}).get(pid) or {}
    rooms = {}
    for r in row.get("imported_seasons") or []:
        if r.get("league") in ("NHL", "AHL") and int(r.get("gp") or 0) >= 15:
            y, club = str(r.get("season") or "")[:4], str(r.get("team") or "").lower()
            if y.isdigit() and club:
                rooms.setdefault(int(y), set()).add(names.get(club, club))
    for r in row.get("seasons") or []:
        if r.get("scope") == "regular" and int(r.get("gp") or 0) >= 15:
            rooms.setdefault(int(r["season"]), set()).add(str(r["team_id"]))
    land = str(getattr(getattr(p, "identity", None), "birth_country", "") or "").upper()
    out = {"rooms": rooms, "land": _COUNTRY.get(land, land), "age": _ce()._player_age(p)}
    if len(_BIO) > 4000:
        _BIO.clear()
    _BIO[pid] = (key, out)
    return out


def _key(a: str, b: str) -> str:
    return "|".join(sorted((a, b)))


def years_together(x: Dict[str, Any], y: Dict[str, Any]) -> int:
    return sum(1 for k, v in x["rooms"].items() if v & y["rooms"].get(k, set()))


def tie(s: Any, a: Any, b: Any) -> int:
    """0 to 100. 45 is a friend, 62 a close friend."""
    ia, ib = str(a.id), str(b.id)
    x, y = _bio(s, a), _bio(s, b)
    n = years_together(x, y)
    v = zlib.crc32(_key(ia, ib).encode()) % 27                      # some people just get along
    v += min(48, 15 * n if n <= 2 else 24 + 6 * n)
    if x["land"] and x["land"] == y["land"]:
        v += 4 if x["land"] in ("CANADA", "UNITED STATES") else 22
    gap = abs(x["age"] - y["age"])
    v += 11 if gap <= 2 else 5 if gap <= 5 else -8 if gap >= 10 else 0
    if ib in (getattr(a, "_brothers", None) or []):
        v += 60
    return int(max(0, min(100, v + float((getattr(s, "room_ties", None) or {}).get(_key(ia, ib), 0)))))


def _why(s: Any, a: Any, b: Any) -> str:
    if str(b.id) in (getattr(a, "_brothers", None) or []):
        return "brothers"
    x, y = _bio(s, a), _bio(s, b)
    n = years_together(x, y)
    if n:
        return f"{n} season{'s' * (n > 1)} together"
    if (getattr(s, "room_ties", None) or {}).get(_key(str(a.id), str(b.id)), 0) >= 12:
        return "roommates"
    if x["land"] == y["land"] and x["land"]:
        return f"both from {'the ' * (x['land'] == 'UNITED STATES')}{x['land'].title()}"
    return "they get along"


def ties(s: Any, men: List[Any]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {str(p.id): {} for p in men}
    for i, a in enumerate(men):
        for b in men[i + 1:]:
            v = tie(s, a, b)
            if v >= FRIEND:
                out[str(a.id)][str(b.id)] = out[str(b.id)][str(a.id)] = v
    return out


def groups(t: Dict[str, Dict[str, int]]) -> List[List[str]]:
    """Every man joins the group he is closest to on average; small and steady, biggest first."""
    rooms: List[List[str]] = []
    for pid in sorted(t, key=lambda k: (-sum(t[k].values()), k)):
        best, score = None, 0.0
        for g in rooms:
            inside = [t[pid][o] for o in g if o in t[pid]]
            w = sum(inside) / (len(g) + 1) if inside else 0.0
            if w > score and len(inside) >= len(g) / 2:
                best, score = g, w
        if best is not None:
            best.append(pid)
        elif t[pid]:
            rooms.append([pid])
    single = [g[0] for g in rooms if len(g) == 1]
    rooms = [g for g in rooms if len(g) > 1]
    for pid in single:                                             # has a friend, so belongs somewhere
        best = max(rooms, key=lambda g: sum(t[pid].get(o, 0) for o in g), default=None)
        if best is not None and any(o in t[pid] for o in best):
            best.append(pid)
    return sorted(rooms, key=len, reverse=True)


# ------------------------------------------------------------------ what it does
def _feel(p: Any, d: float, lo: float = 0.05, hi: float = 1.0) -> None:
    ps = getattr(p, "psych", None)
    if ps is not None:
        now = float(getattr(ps, "morale", 0.6) or 0.6)
        if (d < 0 and now > lo) or (d > 0 and now < hi):
            ps.morale = max(lo, min(hi, now + d))


def _popup(s: Any, key: str, head: str, body: str, tone: str = "info") -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"room:{key}", {"headline": head, "summary": body, "body": body, "source_label": "The room", "theme": tone, "event_type": "room",
                                "summer": str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs"), "actions": [{"id": "open_room", "label": "Open The room"}]})
    except Exception:
        _log.debug("room popup failed", exc_info=True)


def _names(rows: List[str]) -> str:
    return rows[0] if len(rows) == 1 else f"{', '.join(rows[:-1])} and {rows[-1]}"


def losses(s: Any, out: List[Any], room: Optional[List[Any]] = None) -> List[Tuple[Any, Any, int]]:
    """(who stays, who left, how close) for every friend left behind, each man once with his closest."""
    gone = {str(p.id) for p in out}
    best: Dict[str, Tuple[Any, Any, int]] = {}
    for a in room if room is not None else list(_teams(s)[_uid(s)].roster):
        if str(a.id) in gone:
            continue
        for b in out:
            v = tie(s, a, b)
            if v >= FRIEND and v > best.get(str(a.id), (0, 0, 0))[2]:
                best[str(a.id)] = (a, b, v)
    return sorted(best.values(), key=lambda x: -x[2])


def trade_note(s: Any, ids: List[str]) -> str:
    """One line for the trade table, or nothing."""
    t = _teams(s).get(_uid(s))
    out = [p for p in getattr(t, "roster", None) or [] if str(p.id) in set(map(str, ids))]
    rows = [r for r in losses(s, out) if r[2] >= CLOSE] if out else []
    if not rows:
        return ""
    ce = _ce()
    who = [ce._player_name(r[0]) for r in rows[:3]]
    more = len(rows) - len(who)
    lost = _names([ce._player_name(p) for p in out if any(r[1] is p for r in rows)])
    return f"{_names(who) if not more else ', '.join(who) + f' and {more} more'} will lose a close friend ({lost}). Their morale drops."


def pal_factor(player: Any, team: Any, own: bool = False) -> Tuple[str, float]:
    """A close friend already plays there (read by player_destination_factors, for every club)."""
    pals = getattr(player, "_pals", None)
    if not pals:
        return "", 0.0
    here = [n for p in getattr(team, "roster", None) or [] if (n := pals.get(str(p.id)))]
    call = getattr(player, "_pal_call", None)
    asked = isinstance(call, dict) and here and call.get("team_id") == str(getattr(team, "team_id", "") or getattr(team, "id", ""))
    if not here:
        return "", 0.0
    pts = min(3.0, 1.0 + 0.5 * len(here)) if own else min(9.0, 4.0 + 2.0 * (len(here) - 1)) + (5.0 if asked else 0.0)
    return (f"{call['name']} called him: come and play with us" if asked else f"His friend {here[0]} plays here" if len(here) == 1 else f"His friends {_names(here[:3])} play here"), pts


def ask_multiplier(player: Any, team: Any) -> float:
    """A friend's phone call saves a little money too."""
    call = getattr(player, "_pal_call", None)
    if not isinstance(call, dict) or call.get("team_id") != str(getattr(team, "team_id", "") or getattr(team, "id", "")):
        return 1.0
    return CALL_ASK if any(str(p.id) == call.get("by") for p in getattr(team, "roster", None) or []) else 1.0


def _expiring(p: Any) -> bool:
    c = getattr(p, "contract", None)
    get = c.get if isinstance(c, dict) else lambda k, d=None: getattr(c, k, d)
    try:
        return c is None or int(float(get("years_remaining", 9) or 0)) <= 1
    except Exception:
        return False


def _market(s: Any) -> List[Any]:
    """Unrestricted men worth a call: free agents, and players whose deal ends this season."""
    ce, out, seen = _ce(), [], set()
    for p in getattr(getattr(s.sim, "league", None), "free_agents", None) or []:
        if ce._player_ovr(p) >= 74 and str(p.id) not in seen:
            seen.add(str(p.id))
            out.append((p, ""))
    for tid, t in _teams(s).items():
        for p in t.roster:
            if ce._player_age(p) >= 27 and ce._player_ovr(p) >= 78 and str(p.id) not in seen and _expiring(p):
                seen.add(str(p.id))
                out.append((p, tid))
    return out


def _stamp_pals(s: Any) -> None:
    """Once a season, and again when the market opens: every man on the market knows where his close friends play."""
    ce = _ce()
    league = [p for t in _teams(s).values() for p in t.roster]
    for p, _ in _market(s):
        p._pals = {str(q.id): ce._player_name(q) for q in league if q is not p and tie(s, p, q) >= CLOSE}


def tick(s: Any) -> None:
    """Once a day: notice who left and who came, let roommates grow closer, and once a week the mood drifts."""
    me = _uid(s)
    t = _teams(s).get(me)
    if t is None:
        return
    st, ce = _state(s), _ce()
    room = list(t.roster)
    now = {str(p.id): p for p in room}
    phase = str(getattr(s, "phase", ""))
    summer = phase not in ("regular", "preseason", "playoffs")
    mark = f"{_season(s)}:{summer}"
    if st.get("stamp") != mark:
        st["stamp"] = mark
        _stamp_pals(s)
    if st["calls"]["season"] != _season(s):
        st["calls"] = {"season": _season(s), "done": {}}
    old = st["men"]
    st["men"] = {k: ce._player_name(p) for k, p in now.items()}
    if old is not None and set(old) != set(now):
        _moves(s, st, set(old) - set(now), [now[k] for k in now if k not in old], room)
    # Roommates
    for pid, x in list(st["mates"].items()):
        if pid not in now or x["with"] not in now:
            st["mates"].pop(pid)
            continue
        days = _day(s) - int(x.get("at", _day(s)))
        x["at"] = _day(s)
        if phase in ("regular", "playoffs") and days > 0:
            k = _key(pid, x["with"])
            was = tie(s, now[pid], now[x["with"]])
            s.room_ties[k] = min(MATE_GAIN, float(s.room_ties.get(k, 0)) + MATE_GAIN * min(days, MATE_DAYS) / MATE_DAYS)
            if was < FRIEND <= tie(s, now[pid], now[x["with"]]):
                _feel(now[pid], 0.08)
                _popup(s, f"mates:{pid}:{x['with']}", f"{ce._player_name(now[pid])} has a friend here now", f"Sharing a room with {ce._player_name(now[x['with']])} worked. He feels at home.", "success")
    week = _day(s) // 7
    if phase == "regular" and week != st["week"]:
        st["week"] = week
        net = ties(s, room)
        for p in room:
            n = len(net[str(p.id)])
            if n == 0:
                _feel(p, -0.015, lo=0.45)
            elif n >= 2:
                _feel(p, 0.008, hi=0.75)


def _moves(s: Any, st: Dict[str, Any], out: set, came: List[Any], room: List[Any]) -> None:
    ce, me = _ce(), _uid(s)
    summer = str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs")
    at = {str(p.id): (p, tid) for tid, t in _teams(s).items() for p in t.roster}
    farm = {str(p.id) for a in ("ahl_roster", "echl_roster", "prospect_pool") for p in getattr(_teams(s)[me], a, None) or []}
    left = [at[k][0] for k in out if k in at and at[k][1] != me and k not in farm]       # playing for somebody else now
    rows = losses(s, left, room) if left else []
    for a, _, v in rows:
        _feel(a, (-0.09 if v >= CLOSE else -0.03) * (0.5 if summer else 1.0))
    near = [r for r in rows if r[2] >= CLOSE]
    if near and not summer:
        b = near[0][1]
        who = [ce._player_name(r[0]) for r in near if r[1] is b]
        _popup(s, f"left:{b.id}:{_season(s)}:{_day(s)}", f"{_names(who[:3])} lost a close friend", f"{ce._player_name(b)} is gone. {len(rows)} {'players are' if len(rows) != 1 else 'player is'} in a worse mood.", "warning")
    if summer or str(getattr(s, "phase", "")) != "regular":
        return
    for p in came:
        if ce._player_ovr(p) < 74 or int(getattr(p, "_room_known", 0) or 0) == _season(s):
            continue
        p._room_known = _season(s)
        pals = sorted(((tie(s, p, q), q) for q in room if q is not p), key=lambda x: -x[0])
        if pals and pals[0][0] >= CLOSE:
            _feel(p, 0.06)
        elif not pals or pals[0][0] < FRIEND:
            _popup(s, f"alone:{p.id}:{_season(s)}", f"{ce._player_name(p)} knows nobody here", "Without a friend he slowly loses heart. Give him a roommate: after a few weeks on the road they are friends.", "info")


# ------------------------------------------------------------------ the desk
def _row(s: Any, p: Any) -> Dict[str, Any]:
    from services.trade_trees import _face as photo

    ce = _ce()
    return {"id": str(p.id), "name": ce._player_name(p), "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)), "face": photo(p)}


def payload(s: Any) -> Dict[str, Any]:
    st, ce = _state(s), _ce()
    room = list(_teams(s)[_uid(s)].roster)
    by = {str(p.id): p for p in room}
    net = ties(s, room)

    def card(pid: str) -> Dict[str, Any]:
        best = sorted(net[pid].items(), key=lambda x: -x[1])
        return {**_row(s, by[pid]), "friends": len(best), "close": sum(v >= CLOSE for _, v in best),
                "best": {"name": ce._player_name(by[best[0][0]]), "why": _why(s, by[pid], by[best[0][0]])} if best else None}

    alone = []
    for pid in [k for k in net if not net[k]]:
        m = st["mates"].get(pid)
        near = sorted((q for q in room if str(q.id) != pid), key=lambda q: -tie(s, by[pid], q))[:8]
        alone.append({**_row(s, by[pid]), "mate": {"id": m["with"], "name": ce._player_name(by[m["with"]]), "pct": min(99, round(100 * tie(s, by[pid], by[m["with"]]) / FRIEND))} if m and m["with"] in by else None,
                      "with": [{"id": str(q.id), "name": ce._player_name(q), "weeks": _weeks(s, by[pid], q)} for q in near]})
    done = st["calls"]["done"]
    calls, T = [], _teams(s)
    for p, tid in _market(s):
        if tid == _uid(s) or str(p.id) in by:
            continue
        pals = sorted(((tie(s, p, q), q) for q in room), key=lambda x: -x[0])
        pals = [x for x in pals if x[0] >= CLOSE]
        if pals:
            q = pals[0][1]
            calls.append({**_row(s, p), "club": getattr(T.get(tid), "name", "") or "Free agent", "friend": ce._player_name(q), "friend_id": str(q.id), "why": _why(s, p, q), "more": len(pals) - 1, "called": str(p.id) in done})
    calls.sort(key=lambda r: (not r["called"], -r["ovr"]))
    return {"groups": [[card(k) for k in g] for g in groups(net)], "alone": alone, "calls": calls[:12], "left": MAX_CALLS - len(done), "mates": len(st["mates"]), "max_mates": MAX_MATES}


def _weeks(s: Any, a: Any, b: Any) -> int:
    """How long until they are friends, or 0 when sharing a room will not get them there."""
    need = FRIEND - tie(s, a, b)
    room = MATE_GAIN - float(s.room_ties.get(_key(str(a.id), str(b.id)), 0))
    return max(1, round(need / MATE_GAIN * MATE_DAYS / 7)) if need <= room else 0


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, ce, do = _state(s), _ce(), str(body.get("do") or "")
    by = {str(p.id): p for p in _teams(s)[_uid(s)].roster}
    pid, other = str(body.get("id") or ""), str(body.get("with") or "")
    if do == "mate":
        if pid not in by or other not in by or pid == other:
            raise ValueError("Pick two players from your roster.")
        if pid not in st["mates"] and len(st["mates"]) >= MAX_MATES:
            raise ValueError(f"You can look after {MAX_MATES} players at a time.")
        st["mates"][pid] = {"with": other, "at": _day(s)}
        return {"ok": True, "message": f"{ce._player_name(by[pid])} shares a room with {ce._player_name(by[other])}."}
    if do == "unmate":
        st["mates"].pop(pid, None)
        return {"ok": True, "message": "Done."}
    if do == "call":
        if len(st["calls"]["done"]) >= MAX_CALLS:
            raise ValueError("Your players have made their calls for this season.")
        p = next((q for q, tid in _market(s) if str(q.id) == pid and tid != _uid(s)), None)
        if p is None or other not in by or pid in st["calls"]["done"] or tie(s, p, by[other]) < CLOSE:
            raise ValueError("That call will not help.")
        name = ce._player_name(by[other])
        p._pals = {**(getattr(p, "_pals", None) or {}), other: name}
        p._pal_call = {"team_id": _uid(s), "by": other, "name": name}
        st["calls"]["done"][pid] = other
        return {"ok": True, "message": f"{name} called {ce._player_name(p)}. He likes the idea, and will ask for a little less."}
    raise ValueError("Unknown action.")
