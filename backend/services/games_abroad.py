"""Games abroad: one of your home games, played in Europe, in front of a country that then follows your club.

About every other fall the league offers your club three cities. You pick one, or stay home. You choose what the club does
with its two free days there. The men who grew up in that country play their best game of the year. The flight costs legs.
A country that follows you sends you its free agents, for a little less money. Computer clubs go too.

State: ``session.abroad`` {"season", "asked", "went", "offer", "trip", "cpu", "log", "fans": {team: {country: 0-100}}}.
"""
from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

# city: arena, seats, country, latitude, longitude
CITIES: Dict[str, Tuple[str, int, str, float, float]] = {
    "Stockholm": ("Avicii Arena", 13850, "Sweden", 59.3, 18.1), "Gothenburg": ("Scandinavium", 12044, "Sweden", 57.7, 12.0),
    "Helsinki": ("Veikkaus Arena", 13349, "Finland", 60.2, 24.9), "Tampere": ("Nokia Arena", 13455, "Finland", 61.5, 23.8),
    "Prague": ("O2 Arena", 17383, "Czechia", 50.1, 14.5), "Berlin": ("Uber Arena", 14200, "Germany", 52.5, 13.4),
    "Zurich": ("Swiss Life Arena", 12000, "Switzerland", 47.4, 8.5), "Bratislava": ("Tipos Arena", 10055, "Slovakia", 48.2, 17.1),
    "Copenhagen": ("Royal Arena", 12500, "Denmark", 55.6, 12.6), "Riga": ("Arena Riga", 10300, "Latvia", 57.0, 24.1),
}
ISO = {"Sweden": "SE", "Finland": "FI", "Czechia": "CZ", "Germany": "DE", "Switzerland": "CH", "Slovakia": "SK", "Denmark": "DK", "Latvia": "LV"}
PLANS = {
    "rest": ("Sleep and light skates", "The flight costs half as much energy."),
    "open": ("Open practice", "Thousands of kids come. Ten more points of love for your club."),
    "dinner": ("Dinner at a player's home", "The whole room is happier."),
    "kids": ("Watch the local kids", "Your scouts learn a lot about the three best draft prospects there."),
}
ANSWER = 8            # days to answer the league
LEGS = 13.0           # energy a flight over the ocean costs, there and back
LOVED = 25            # from here a country really follows you


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return getattr(s, "team_by_id", None) or {}


def _og():
    from services import outdoor_games

    return outdoor_games


def country(p: Any) -> str:
    i = getattr(p, "identity", None)
    c = str(getattr(i, "nationality", "") or getattr(i, "birth_country", "") or "")
    return {"Czech Republic": "Czechia", "SWE": "Sweden", "FIN": "Finland", "CZE": "Czechia", "GER": "Germany", "SUI": "Switzerland", "SVK": "Slovakia", "DEN": "Denmark", "LAT": "Latvia"}.get(c, c)


def _name(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "name", "") or "Player")


def _from(t: Any, land: str) -> List[Any]:
    return [p for p in getattr(t, "roster", None) or [] if country(p) == land]


def _rng(s: Any, *what: Any) -> random.Random:
    return random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|abroad|{what}".encode()))


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "abroad", None)
    if not isinstance(st, dict) or st.get("for") != _uid(s):
        old = st if isinstance(st, dict) else {}
        st = {"for": _uid(s), "season": None, "asked": None, "went": None, "offer": None, "trip": None, "cpu": None, "log": [],
              "fans": old.get("fans") or {tid: _base(t) for tid, t in _teams(s).items()}}
        s.abroad = st
        _stamp(s, st)
    return st


def _base(t: Any) -> Dict[str, int]:
    out = {}
    for land in ISO:
        n = len(_from(t, land))
        if n:
            out[land] = min(20, 4 * n)
    return out


def _stamp(s: Any, st: Dict[str, Any]) -> None:
    for tid, t in _teams(s).items():
        t._abroad_fans = dict(st["fans"].get(tid) or {})


def _love(s: Any, st: Dict[str, Any], tid: str, land: str, pts: int) -> int:
    f = st["fans"].setdefault(tid, {})
    was = int(f.get(land, 0))
    f[land] = max(0, min(100, was + pts))
    _stamp(s, st)
    return f[land] - was


# ------------------------------------------------------------------ what other systems read
def pull(player: Any, team: Any) -> Tuple[str, float]:
    """Read by player_destination_factors, for every club."""
    land = country(player)
    n = int((getattr(team, "_abroad_fans", None) or {}).get(land, 0))
    return (f"His country loves this club ({land})", round(6.0 * n / 100, 1)) if n >= LOVED else ("", 0.0)


def ask_multiplier(player: Any, team: Any) -> float:
    n = int((getattr(team, "_abroad_fans", None) or {}).get(country(player), 0))
    return 1.0 - 0.05 * n / 100 if n >= LOVED else 1.0


def overlay_for_day(s: Any, iso: str) -> Optional[Dict[str, Any]]:
    """For the calendar and the live game: the arena abroad."""
    st = getattr(s, "abroad", None)
    if not isinstance(st, dict) or not iso:
        return None
    for t in (st.get("trip"), st.get("cpu")):
        if t and t["iso"] == iso:
            return {"kind": "global_series", "title": f"Global Series: {t['city']}", "home": t["home"], "away": t["away"], "venue": t["arena"], "outdoor": False,
                    "result": t.get("result")}
    return None


# ------------------------------------------------------------------ the season
def _slots(s: Any, tid: str) -> List[Any]:
    """Home games in the first two months with an empty day on each side."""
    now, busy, mine = _day(s), {}, []
    for g in getattr(s, "schedule", None) or []:
        if getattr(g, "is_playoff", False):
            continue
        for x in (str(g.home_id), str(g.away_id)):
            busy.setdefault(x, set()).add(int(g.day))
        if str(g.home_id) == tid:
            mine.append(g)
    out = []
    for g in mine:
        d, a = int(g.day), str(g.away_id)
        if now + ANSWER + 3 <= d <= 85 and not {d - 1, d + 1} & (busy[tid] | busy[a]):
            out.append(g)
    return out


def _spot(s: Any, g: Any, city: str) -> Dict[str, Any]:
    og, t = _og(), _teams(s)
    arena, seats, land, *_ = CITIES[city]
    h, a = str(g.home_id), str(g.away_id)
    side = lambda x: {"id": x, "team_id": x, "abbr": og._abbr(t[x]), "name": og._tname(t[x])}  # noqa: E731
    return {"city": city, "arena": arena, "seats": seats, "country": land, "code": ISO[land], "day": int(g.day), "iso": og._iso_for_day(s, int(g.day)),
            "home_id": h, "away_id": a, "home": side(h), "away": side(a), "season": _season(s)}


def _open_season(s: Any, st: Dict[str, Any]) -> None:
    sy, uid, r = _season(s), _uid(s), _rng(s, _season(s))
    if st["season"] is not None:
        for tid, t in _teams(s).items():                       # love fades, and grows again with every man you have from there
            f = st["fans"].setdefault(tid, {})
            for land in ISO:
                v = int(f.get(land, 0)) - 6 + min(9, 3 * len(_from(t, land)))
                f[land] = max(0, min(100, v))
        _stamp(s, st)
    st.update({"season": sy, "offer": None, "trip": None, "cpu": None})
    far = [c for c in CITIES]
    others = [x for x in _teams(s) if x != uid]
    r.shuffle(others)
    for tid in others:
        slots = [g for g in _slots(s, tid) if str(g.away_id) != uid]
        if slots:
            best = max(far, key=lambda c: len(_from(_teams(s)[tid], CITIES[c][2])) + r.random() * 3)
            st["cpu"] = {**_spot(s, r.choice(slots), best), "plans": ["rest", "open"], "status": "set"}
            break
    due = st["asked"] is None or sy - int(st["went"] or -99) >= 3 or (sy - int(st["went"] or -99) >= 2 and r.random() < 0.4)
    slots = [g for g in _slots(s, uid) if not st["cpu"] or int(g.day) != st["cpu"]["day"]] if uid in _teams(s) and due else []
    if not slots:
        return
    mine = _teams(s)[uid]
    rank = sorted(CITIES, key=lambda c: -(min(3, len(_from(mine, CITIES[c][2]))) + r.random() * 3.0))
    picks: List[str] = []
    for c in rank:                                              # three cities in three countries
        if CITIES[c][2] not in {CITIES[x][2] for x in picks}:
            picks.append(c)
        if len(picks) == 3:
            break
    r.shuffle(slots)
    seen: Dict[str, Any] = {}
    for g in slots:
        seen.setdefault(str(g.away_id), g)
    games = (list(seen.values()) or slots)[:3]
    st["asked"] = sy
    st["offer"] = {"day": _day(s), "spots": [_spot(s, games[i % len(games)], c) for i, c in enumerate(picks)]}
    names = [x["city"] for x in st["offer"]["spots"]]
    _pop(s, f"offer:{sy}", "The league wants you in Europe", f"One of your home games can be played in {names[0]}, {names[1]} or {names[2]}. Or you stay home.", "Pick a city")


def _pop(s: Any, key: str, head: str, body: str, button: str = "See it", tone: str = "info", **extra: Any) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"abroad:{key}", {"headline": head, "summary": body, "body": body, "source_label": "Games abroad", "theme": tone, "event_type": "global_series", "interrupt_sim": key.startswith("offer"),
                                    "actions": [{"id": "open_abroad", "label": button, "primary": True}], **extra})
    except Exception:
        _log.debug("abroad popup failed", exc_info=True)


def tick(s: Any) -> None:
    phase = str(getattr(s, "phase", ""))
    if phase not in ("preseason", "regular"):
        return
    st = state(s)
    if st["season"] != _season(s):
        if _day(s) > 45:                                        # too late this year
            return
        _open_season(s, st)
    if st["offer"] and _day(s) - st["offer"]["day"] >= ANSWER:
        st["offer"] = None
    for k in ("trip", "cpu"):
        t = st[k]
        if t and t["status"] == "set" and _day(s) >= t["day"] - 1:
            _fly(s, st, t)
        if t and t["status"] == "there" and _day(s) > t["day"]:
            _home_again(s, st, t, mine=k == "trip")


def _tire(t: Any, pts: float) -> None:
    from app.sim_engine.world import fatigue as wf

    for p in getattr(t, "roster", None) or []:
        wf.set_fatigue(p, wf.get_fatigue(p) + pts)


def _fly(s: Any, st: Dict[str, Any], t: Dict[str, Any]) -> None:
    from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier as lift

    t["status"] = "there"
    for tid in (t["home_id"], t["away_id"]):
        club = _teams(s).get(tid)
        _tire(club, LEGS * (0.5 if "rest" in t["plans"] else 1.0) if tid == t["home_id"] else LEGS * 0.75)
        for p in _from(club, t["country"]):
            _og()._bump_morale(p, 0.06)
            lift(p, source="HOMECOMING", amount=2, reason=f"At home in {t['country']}", duration_games=1, storyline_id=f"abroad_{t['season']}_{tid}",
                 cause_type="HOMECOMING", modifier_type="homecoming")
    home = _teams(s).get(t["home_id"])
    t["men"] = [_name(p) for p in _from(home, t["country"])]
    if "dinner" in t["plans"]:
        for p in getattr(home, "roster", None) or []:
            _og()._bump_morale(p, 0.03)
    if "kids" in t["plans"] and t["home_id"] == _uid(s):
        t["kids"] = _watch(s, t["country"])


def _watch(s: Any, land: str) -> List[Dict[str, Any]]:
    """The three best draft prospects of the country: your scouts sit in the rink with them for two days."""
    try:
        from services.franchise_scouting import _draft_entries, _ensure_scouting_state, _prospect_overlay, _set_prospect_overlay

        rows = [e for e in _draft_entries(s, background=True) if str(e.get("nationality") or e.get("country") or e.get("birth_country") or "") in (land, ISO[land])]
        sc, out = _ensure_scouting_state(s), []
        for e in rows[:3]:
            pid = str(e.get("key") or e.get("id") or "")
            o = _prospect_overlay(sc, pid)
            was = float(o.get("scouted_percentage") or 0)
            now = round(min(100.0, was + 35), 1)
            _set_prospect_overlay(sc, pid, {"scouted_percentage": now})
            out.append({"id": pid, "name": str(e.get("name") or ""), "pos": str(e.get("position") or e.get("pos") or ""), "was": int(was), "now": int(now)})
        return out
    except Exception:
        _log.debug("abroad scouting failed", exc_info=True)
        return []


def _home_again(s: Any, st: Dict[str, Any], t: Dict[str, Any], mine: bool) -> None:
    g = _og()._find_result(s, t)
    if g is None:
        if _day(s) - t["day"] > 3:
            t["status"] = "off"
        return
    hg, ag = int(g.get("home_score", g.get("home_goals", 0)) or 0), int(g.get("away_score", g.get("away_goals", 0)) or 0)
    t["status"], t["result"], won = "done", {"home_goals": hg, "away_goals": ag}, hg > ag
    for tid in (t["home_id"], t["away_id"]):
        _tire(_teams(s).get(tid), LEGS * 0.4)
    men = len(_from(_teams(s).get(t["home_id"]), t["country"]))
    t["love"] = _love(s, st, t["home_id"], t["country"], 20 + 10 * won + 10 * ("open" in t["plans"]) + min(9, 3 * men))
    _love(s, st, t["away_id"], t["country"], 10 + 5 * (not won))
    if mine:
        st["went"] = t["season"]
        st["log"] = (st["log"] + [{k: t[k] for k in ("season", "city", "country", "code", "love", "away", "home")} | {"us": hg, "them": ag}])[-12:]
    a, b, hi, lo = (t["home"], t["away"], hg, ag) if won else (t["away"], t["home"], ag, hg)
    head = f"{a['name']} win {hi}-{lo} in {t['city']}"
    total = st["fans"][t["home_id"]][t["country"]]
    if mine:
        _pop(s, f"done:{t['season']}", head, f"{t['seats']:,} people came to {t['arena']}. {t['country']} now follows your club: {total} of 100. "
             + (f"Free agents from {t['country']} want to play for you." if total >= LOVED else ""), tone="positive" if won else "info")
    else:
        try:
            _og()._wire(s, head, f"{t['home']['name']} and {t['away']['name']} played at {t['arena']}.", t["home_id"])
        except Exception:
            _log.debug("abroad wire failed", exc_info=True)


def _tag(s: Any, t: Dict[str, Any]) -> None:
    cal = getattr(s, "nhl_calendar", None)
    if isinstance(cal, list) and 0 <= t["day"] < len(cal) and isinstance(cal[t["day"]], dict):
        cal[t["day"]]["tags"] = [*(x for x in cal[t["day"]].get("tags") or [] if x != "global_series"), "global_series"]


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = state(s), str(body.get("do") or "")
    if not st["offer"]:
        return {"ok": False, "message": "There is no offer from the league right now."}
    if do == "stay":
        st["offer"] = None
        return {"ok": True, "message": "You stay home this year."}
    if do == "go":
        spot = next((x for x in st["offer"]["spots"] if x["city"] == body.get("city")), None)
        plans = [k for k in PLANS if k in (body.get("plans") or [])]
        if spot is None or len(plans) != 2:
            return {"ok": False, "message": "Pick a city and two things to do there."}
        st["trip"], st["offer"] = {**spot, "plans": plans, "status": "set"}, None
        _tag(s, st["trip"])
        return {"ok": True, "message": f"You play the {spot['away']['name']} in {spot['city']}."}
    return {"ok": False, "message": "Pick a city first."}


def left(s: Any) -> int:
    o = state(s)["offer"]
    return max(0, ANSWER - (_day(s) - o["day"])) if o else 0


def payload(s: Any) -> Dict[str, Any]:
    from services.practice_plan import ARENAS, km
    from services.trade_trees import _face

    st, me = state(s), _teams(s).get(_uid(s))
    here = ARENAS.get(_og()._abbr(me))
    fans = st["fans"].get(_uid(s)) or {}

    def show(x: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not x:
            return None
        c = CITIES[x["city"]]
        return {**x, "km": km(here, (c[3], c[4], 0)) if here else None, "fans": int(fans.get(x["country"], 0)),
                "locals": [{"id": str(p.id), "name": _name(p), **_face(p)} for p in _from(me, x["country"])]}

    rows = sorted(({"country": c, "code": ISO[c], "fans": int(fans.get(c, 0)), "men": len(_from(me, c))} for c in ISO), key=lambda x: (-x["fans"], x["country"]))
    return {"offer": {"left": left(s), "spots": [show(x) for x in st["offer"]["spots"]]} if st["offer"] else None,
            "trip": show(st["trip"]), "plans": [{"key": k, "name": a, "does": b} for k, (a, b) in PLANS.items()], "fans": rows, "loved": LOVED,
            "log": list(reversed(st["log"])), "cpu": show(st["cpu"]) if st["cpu"] and st["cpu"]["status"] != "off" else None, "in_days": st["trip"]["day"] - _day(s) if st["trip"] else None}
