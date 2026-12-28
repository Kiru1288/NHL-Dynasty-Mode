"""The rooms behind the bench: practice rink, medical room, skills centre, players' wing, analytics room.

Every club has five rooms at level 1 to 5. The owner pays into a building fund once a season (his nature,
plus a slice of last year's profit) and a club can run one project at a time. A room that gets no work for
four seasons falls a level, so nobody stays on top for free. CPU clubs live by the same rules and money.

What a room does is measured against the league's average room, so the league as a whole never drifts:
  rink    how fast practice sharpens the team          6% a level
  medical injury length 4% a level, and legs that come back quicker
  skills  growth of players 24 and under               1.2% a level
  wing    what free agents think of the place          1.4 interest points a level
  data    0.1% club strength and 5% scouting budget a level
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

VERSION = 1
ROOMS = {
    "rink": ("Practice rink", "Practice works faster"),
    "medical": ("Medical room", "Shorter injuries, fresher legs"),
    "skills": ("Skills centre", "Players 24 and under grow faster"),
    "wing": ("Players' wing", "Free agents like you more"),
    "data": ("Analytics room", "Better game plans, more scouting money"),
}
TOP = 5
UP_COST = {1: 4.0, 2: 6.0, 3: 9.0, 4: 14.0}          # $M before the cap index, to leave this level
UP_DAYS = {1: 60, 2: 80, 3: 110, 4: 150}
FIX_COST = {1: 1.5, 2: 2.4, 3: 3.6, 4: 5.4, 5: 8.4}
FIX_DAYS = 40
LIFE = 4                                             # seasons before a room falls a level
SUMMER = 75                                          # building days between two seasons
ASK_TRUST = 5.0


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _abbr(t: Any) -> str:
    return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or "")


def _name(t: Any) -> str:
    return str(getattr(t, "full_name", None) or f"{getattr(t, 'city', '')} {getattr(t, 'name', '')}").strip()


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(str(x) for x in (getattr(s, "session_id", ""), "building", *salt)))


def _willing(t: Any) -> float:
    try:
        return max(0.0, min(1.0, float(getattr(getattr(t, "ownership", None), "budget_willingness", 0.5) or 0.5)))
    except (TypeError, ValueError):
        return 0.5


def _index(s: Any) -> float:
    try:
        from services.league_operations import _cap_index

        return max(0.5, float(_cap_index(s) or 1.0))
    except Exception:
        return 1.0


def _grant(s: Any, tid: str, t: Any) -> float:
    ci = _index(s)
    profit = 0.0
    try:
        from services.league_operations import calculate_team_revenue

        profit = float(calculate_team_revenue(s, t, tid, annual=True).get("profit") or 0.0) / ci
    except Exception:
        _log.debug("no profit figure for the building fund", exc_info=True)
    return round(max(3.0, min(16.0, 4.5 + 6.0 * _willing(t) + 0.08 * profit)) * ci, 1)


# ------------------------------------------------------------------ state
def ensure(s: Any) -> Dict[str, Any]:
    st = getattr(s, "building", None)
    if not (isinstance(st, dict) and st.get("v") == VERSION):
        st = s.building = {"v": VERSION, "clubs": {}, "season": None, "clock": (_season(s), _day(s)), "auto": True, "for": _uid(s), "asked": None, "log": []}
    for tid, t in _teams(s).items():
        if tid not in st["clubs"]:
            st["clubs"][tid] = _new_club(s, tid, t)
    if st["for"] != _uid(s):                         # the GM changed clubs
        st.update({"for": _uid(s), "auto": True, "asked": None, "log": []})
    if st["season"] != _season(s):
        _new_season(s, st)
    return st


def _new_club(s: Any, tid: str, t: Any) -> Dict[str, Any]:
    rng = _rng(s, "start", tid)
    base = 2.0 + 1.9 * _willing(t)
    rooms = {k: {"level": max(1, min(TOP, int(round(base + rng.uniform(-1.15, 1.15))))), "age": rng.randint(0, LIFE - 2)} for k in ROOMS}
    return {"rooms": rooms, "fund": 0.0, "grant": 0.0, "project": None}


def _new_season(s: Any, st: Dict[str, Any]) -> None:
    first = st["season"] is None
    st["season"] = _season(s)
    for tid, t in _teams(s).items():
        c = st["clubs"][tid]
        c["grant"] = _grant(s, tid, t)
        c["fund"] = round(min(c["fund"], c["grant"] * 2.0) + c["grant"], 1)
        if first:
            continue
        busy = (c["project"] or {}).get("room")
        for k, r in c["rooms"].items():
            r["age"] += 1
            if r["age"] >= LIFE and k != busy:
                r["age"] = 0
                if r["level"] > 1:
                    r["level"] -= 1
                    if tid == _uid(s):
                        _note(s, st, f"The {ROOMS[k][0].lower()} fell to level {r['level']}. Nobody had worked on it for {LIFE} seasons.", False)
    sync(s)
    if not first and not st["auto"] and not st["clubs"][_uid(s)]["project"]:
        _popup(s, st)


def _note(s: Any, st: Dict[str, Any], text: str, good: bool) -> None:
    st["log"] = ([{"season": _season(s), "text": text, "good": good}] + st["log"])[:10]


def _popup(s: Any, st: Dict[str, Any]) -> None:
    try:
        from services.user_season_alerts import _popup as show

        c = st["clubs"][_uid(s)]
        text = f"The owner put ${c['grant']:.1f}M into the building fund. You have ${c['fund']:.1f}M and no project running."
        show(s, f"building:{_season(s)}:{_uid(s)}", {
            "headline": "Money to build with", "summary": text, "body": text, "source_label": "Facilities", "theme": "info",
            "event_type": "club_building", "actions": [{"id": "open_building", "label": "Pick a project"}]})
    except Exception:
        _log.debug("building popup failed", exc_info=True)


# ------------------------------------------------------------------ what the rooms do
def _averages(st: Dict[str, Any]) -> Dict[str, float]:
    n = max(1, len(st["clubs"]))
    return {k: sum(c["rooms"][k]["level"] for c in st["clubs"].values()) / n for k in ROOMS}


def effects(gap: Dict[str, float]) -> Dict[str, float]:
    return {
        "rink": 1.0 + 0.06 * gap["rink"], "injury": 1.0 - 0.04 * gap["medical"], "legs": 0.25 * gap["medical"],
        "skills": 1.0 + 0.012 * gap["skills"], "wing": 1.4 * gap["wing"], "edge": 1.0 + 0.001 * gap["data"], "scouting": 1.0 + 0.05 * gap["data"],
    }


def sync(s: Any) -> None:
    """The one writer of ``team._building_fx`` (read by practice, injuries, growth, free agency and scouting)."""
    st = s.building
    avg = _averages(st)
    for tid, t in _teams(s).items():
        t._building_fx = effects({k: r["level"] - avg[k] for k, r in st["clubs"][tid]["rooms"].items()})


def fx(t: Any, key: str, default: float = 1.0) -> float:
    d = getattr(t, "_building_fx", None)
    return float(d.get(key, default)) if isinstance(d, dict) else default


def _stamp_players(s: Any) -> None:
    for t in _teams(s).values():
        m = round(fx(t, "injury"), 3)
        for p in getattr(t, "roster", None) or []:
            if getattr(p, "_medical_mult", 1.0) != m:
                p._medical_mult = m


# ------------------------------------------------------------------ projects
def _cost(s: Any, room: Dict[str, Any], kind: str) -> float:
    return round((UP_COST[room["level"]] if kind == "up" else FIX_COST[room["level"]]) * _index(s), 1)


def _start(s: Any, c: Dict[str, Any], key: str, kind: str) -> None:
    r = c["rooms"][key]
    days = UP_DAYS[r["level"]] if kind == "up" else FIX_DAYS
    c["fund"] = round(c["fund"] - _cost(s, r, kind), 1)
    c["project"] = {"room": key, "kind": kind, "days": days, "total": days, "to": r["level"] + (kind == "up")}


def _finish(s: Any, st: Dict[str, Any], tid: str, c: Dict[str, Any]) -> None:
    p, c["project"] = c["project"], None
    r = c["rooms"][p["room"]]
    r["level"], r["age"] = min(TOP, max(r["level"], int(p["to"]))), 0
    t = _teams(s)[tid]
    name = ROOMS[p["room"]][0].lower()
    if tid == _uid(s):
        _note(s, st, f"The {name} is now level {r['level']}." if p["kind"] == "up" else f"The {name} was renovated and stays at level {r['level']}.", True)
    if p["kind"] == "up" and (r["level"] == TOP or tid == _uid(s)):
        try:
            from services import gm_powers

            gm_powers._wire(s, f"{_abbr(t)} open a new {name}", f"The {_name(t)} finished work on their {name}. "
                            + ("There is none better in the league." if r["level"] == TOP else "The players moved in this week."), tid)
        except Exception:
            _log.debug("building wire failed", exc_info=True)


def pick(s: Any, tid: str, c: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """What a sensible club builds next, or None to save up."""
    rooms = c["rooms"]
    old = sorted((k for k, r in rooms.items() if r["age"] >= LIFE - 1 and r["level"] > 1), key=lambda k: -rooms[k]["level"])
    for k in old:
        if rooms[k]["level"] < TOP and _cost(s, rooms[k], "up") <= c["fund"]:
            return k, "up"                           # an upgrade also makes it new again
        if _cost(s, rooms[k], "fix") <= c["fund"]:
            return k, "fix"
    if old:
        return None
    try:
        from services.coaching_staff import _young_club

        young = bool(_young_club(_teams(s)[tid]))
    except Exception:
        young = False
    want = {"skills": 1.0 if young else 0.0, "rink": 0.5, "medical": 0.2 if young else 0.7, "wing": 0.1 if young else 0.6, "data": 0.6}
    rng = _rng(s, "pick", tid, _season(s))
    order = sorted((k for k in rooms if rooms[k]["level"] < TOP), key=lambda k: rooms[k]["level"] - want[k] - rng.random() * 0.8)
    if order and _cost(s, rooms[order[0]], "up") <= c["fund"]:
        return order[0], "up"
    return None


def tick(s: Any) -> None:
    """Once a league day, from camp to the end of the regular season; the summer is counted in one go."""
    if str(getattr(s, "phase", "") or "") not in ("preseason", "regular"):
        return
    st = ensure(s)
    y, d = st["clock"]
    now = (_season(s), _day(s))
    gone = now[1] - d if now[0] == y else SUMMER + now[1]
    if gone <= 0 and now[0] == y:
        return
    st["clock"] = now
    done = False
    for tid, c in st["clubs"].items():
        if tid not in _teams(s):
            continue
        if c["project"]:
            c["project"]["days"] -= gone
            if c["project"]["days"] <= 0:
                _finish(s, st, tid, c)
                done = True
        if not c["project"] and (tid != _uid(s) or st["auto"]):
            nxt = pick(s, tid, c)
            if nxt:
                _start(s, c, *nxt)
    if done:
        sync(s)
    _stamp_players(s)


# ------------------------------------------------------------------ the user's side
def _ask(s: Any, st: Dict[str, Any]) -> Dict[str, Any]:
    from services import gm_career

    trust = float(gm_career.ensure(s)["trust"])
    amount = round(st["clubs"][_uid(s)]["grant"] * (0.25 + 0.35 * _willing(_teams(s)[_uid(s)])), 1)
    why = "You already asked this season." if st["asked"] == _season(s) else "The owner does not trust you enough. You need 40." if trust < 40 else ""
    return {"amount": amount, "trust": int(ASK_TRUST), "can": not why, "why": why}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = ensure(s)
    c = st["clubs"][_uid(s)]
    do = str(body.get("do") or "")
    if do == "auto":
        st["auto"] = bool(body.get("on"))
        return {"ok": True, "message": "Your staff picks the projects." if st["auto"] else "You pick the projects."}
    if do == "ask":
        a = _ask(s, st)
        if not a["can"]:
            raise ValueError(a["why"])
        from services import gm_career

        job = gm_career.ensure(s)
        job["trust"] = max(0.0, float(job["trust"]) - ASK_TRUST)
        c["fund"], st["asked"] = round(c["fund"] + a["amount"], 1), _season(s)
        return {"ok": True, "message": f"The owner added ${a['amount']:.1f}M. Trust dropped by {int(ASK_TRUST)}."}
    if do == "start":
        key, kind = str(body.get("room") or ""), str(body.get("kind") or "up")
        if key not in ROOMS or kind not in ("up", "fix"):
            raise ValueError("Pick a room and what to do with it.")
        if c["project"]:
            raise ValueError("One project at a time. Wait until the builders are done.")
        r = c["rooms"][key]
        if kind == "up" and r["level"] >= TOP:
            raise ValueError("That room is already the best there is.")
        if kind == "fix" and r["age"] == 0:
            raise ValueError("That room is as good as new.")
        cost = _cost(s, r, kind)
        if cost > c["fund"] + 1e-6:
            raise ValueError(f"That costs ${cost:.1f}M and the fund has ${c['fund']:.1f}M.")
        st["auto"] = False
        _start(s, c, key, kind)
        return {"ok": True, "message": f"Work on the {ROOMS[key][0].lower()} has started. It takes {c['project']['total']} days."}
    raise ValueError("Unknown request.")


def _says(key: str, gap: float) -> str:
    e = effects({k: gap if k == key else 0.0 for k in ROOMS})
    pct = lambda v: f"{abs(v) * 100:.1f}".rstrip("0").rstrip(".") + "%"  # noqa: E731
    if abs(gap) < 0.1:
        return "Same as an average club"
    up = gap > 0
    if key == "rink":
        return f"Practice works {pct(e['rink'] - 1)} {'faster' if up else 'slower'}"
    if key == "medical":
        return f"Injuries last {pct(e['injury'] - 1)} {'shorter' if up else 'longer'}"
    if key == "skills":
        return f"Kids grow {pct(e['skills'] - 1)} {'faster' if up else 'slower'}"
    if key == "wing":
        return f"Free agents: {e['wing']:+.1f} interest"
    return f"Scouting money {'up' if up else 'down'} {pct(e['scouting'] - 1)}"


def payload(s: Any) -> Dict[str, Any]:
    st = ensure(s)
    uid = _uid(s)
    teams = _teams(s)
    c = st["clubs"][uid]
    avg = _averages(st)
    rooms: List[Dict[str, Any]] = []
    for k, (label, what) in ROOMS.items():
        r = c["rooms"][k]
        top = r["level"] >= TOP
        up = None if top else _cost(s, r, "up")
        fix = _cost(s, r, "fix") if r["age"] else None
        rooms.append({
            "key": k, "name": label, "what": what, "level": r["level"], "average": round(avg[k], 1), "left": max(0, LIFE - r["age"]),
            "rank": 1 + sum(1 for x in st["clubs"].values() if x["rooms"][k]["level"] > r["level"]),
            "now": _says(k, r["level"] - avg[k]), "next": None if top else _says(k, r["level"] + 1 - avg[k]),
            "up": None if top else {"cost": up, "days": UP_DAYS[r["level"]], "can": not c["project"] and up <= c["fund"]},
            "fix": None if fix is None else {"cost": fix, "days": FIX_DAYS, "can": not c["project"] and fix <= c["fund"]}})
    league = sorted(({"team_id": t, "abbr": _abbr(teams[t]), "mine": t == uid, "total": sum(r["level"] for r in x["rooms"].values()),
                      "best": ROOMS[max(x["rooms"], key=lambda k: x["rooms"][k]["level"])][0]} for t, x in st["clubs"].items() if t in teams), key=lambda r: -r["total"])
    for r in league:
        r["rank"] = 1 + sum(1 for x in league if x["total"] > r["total"])
    p = c["project"]
    return {"building": {
        "club": _name(teams[uid]), "fund": c["fund"], "grant": c["grant"], "auto": st["auto"], "ask": _ask(s, st),
        "project": None if not p else {**p, "name": ROOMS[p["room"]][0], "days": max(1, int(p["days"]))},
        "rooms": rooms, "league": league, "rank": next((r["rank"] for r in league if r["team_id"] == uid), None), "log": st["log"]}}
