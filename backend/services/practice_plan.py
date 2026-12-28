"""Practice, rest and travel: what every club does on the days between games.

Each off day in the season a club practises one thing or rests. That moves two numbers:
  energy      each skater's own tiredness (``world.fatigue``), which already drags on finishing,
              club strength and injury risk
  sharpness   0-100 for the power play, penalty kill, team play and the kids. 50 is a normal NHL
              club; it slips a little every day it is not worked on.
Effects at the very ends of the scale: 3% on special-teams chances, 0.5% on club strength, 3% on how
fast players 24 and under grow. CPU clubs plan with the same rules (``coach_pick``); the user's coach
does it too unless the GM sets a day himself.

Flights are real: arenas have coordinates, and a club pays for the distance between its games.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

KINDS = {
    "rest": ("Day off", "Nobody skates. The most energy back."),
    "light": ("Light skate", "Easy skate. Normal recovery."),
    "pp": ("Power play", "Sharper power play. Costs a little energy."),
    "pk": ("Penalty kill", "Sharper penalty kill. Costs a little energy."),
    "team": ("Team play", "Breakouts, forecheck and coverage. Costs more energy."),
    "kids": ("Kids", "Extra work for players 24 and under."),
}
AREAS = {"pp": "Power play", "pk": "Penalty kill", "team": "Team play", "kids": "Kids"}
GAIN = {"pp": 15.0, "pk": 15.0, "team": 13.0, "kids": 14.0}
COST = {"pp": 1.6, "pk": 1.6, "team": 2.8, "kids": 0.6}
SLIP = 0.045                    # share of the distance from 30 lost each day
AHEAD = 10

# Arena: latitude, longitude, hours behind the Atlantic coast
ARENAS = {
    "ANA": (33.81, -117.88, 4), "BOS": (42.37, -71.06, 1), "BUF": (42.88, -78.88, 1), "CGY": (51.04, -114.05, 3), "CAR": (35.80, -78.72, 1),
    "CHI": (41.88, -87.67, 2), "COL": (39.75, -105.01, 3), "CBJ": (39.97, -83.01, 1), "DAL": (32.79, -96.81, 2), "DET": (42.34, -83.06, 1),
    "EDM": (53.55, -113.50, 3), "FLA": (26.16, -80.33, 1), "LAK": (34.04, -118.27, 4), "MIN": (44.94, -93.10, 2), "MTL": (45.50, -73.57, 1),
    "NSH": (36.16, -86.78, 2), "NJD": (40.73, -74.17, 1), "NYI": (40.72, -73.72, 1), "NYR": (40.75, -73.99, 1), "OTT": (45.30, -75.93, 1),
    "PHI": (39.90, -75.17, 1), "PIT": (40.44, -79.99, 1), "SJS": (37.33, -121.90, 4), "SEA": (47.62, -122.35, 4), "STL": (38.63, -90.20, 2),
    "TBL": (27.94, -82.45, 1), "TOR": (43.64, -79.38, 1), "UTA": (40.77, -111.90, 3), "VAN": (49.28, -123.11, 4), "VGK": (36.10, -115.18, 4),
    "WSH": (38.90, -77.02, 1), "WPG": (49.89, -97.14, 2),
}


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _abbr(t: Any) -> str:
    return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or "")


def _cur(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _iso(s: Any, day: int) -> str:
    cal = getattr(s, "nhl_calendar", None) or []
    return str((cal[day] or {}).get("iso") or "") if 0 <= day < len(cal) else ""


def ensure(s: Any) -> Dict[str, Any]:
    st = getattr(s, "practice", None)
    if not isinstance(st, dict) or st.get("season") != _season(s):
        old = st if isinstance(st, dict) else {}
        # Habits half carry over the summer.
        sharp = {tid: {a: 50.0 + 0.3 * (float((old.get("sharp") or {}).get(tid, {}).get(a, 50.0)) - 50.0) for a in AREAS} for tid in _teams(s)}
        st = {"season": _season(s), "sharp": sharp, "plan": {}, "rest": {}, "day": _cur(s) - 1, "log": [], "kids_sum": {}, "kids_n": 0}
        s.practice = st
    for tid in _teams(s):
        st["sharp"].setdefault(tid, {a: 50.0 for a in AREAS})
    _share_arenas(s)
    return st


# ------------------------------------------------------------------ schedule and flights
def _share_arenas(s: Any) -> None:
    from app.sim_engine.world import calendar as wc

    wc.ARENAS = {tid: ARENAS[_abbr(t)] for tid, t in _teams(s).items() if _abbr(t) in ARENAS}


def km(a: Tuple[float, float, int], b: Tuple[float, float, int]) -> int:
    la, lb = math.radians(a[0]), math.radians(b[0])
    h = math.sin((lb - la) / 2) ** 2 + math.cos(la) * math.cos(lb) * math.sin(math.radians(b[1] - a[1]) / 2) ** 2
    return int(round(12742 * math.asin(math.sqrt(h)), -1))


def slate(s: Any, tid: str) -> List[Tuple[int, str, bool]]:
    """[(day, opponent id, home)] in order."""
    out = []
    for g in getattr(s, "schedule", None) or []:
        if getattr(g, "is_playoff", False):
            continue
        h, a = str(g.home_id), str(g.away_id)
        if tid == h:
            out.append((int(g.day), a, True))
        elif tid == a:
            out.append((int(g.day), h, False))
    return sorted(out)


def _legs(s: Any, tid: str, games: List[Tuple[int, str, bool]]) -> Dict[int, int]:
    """Kilometres flown to reach each game day. A club goes home when it has three or more days free."""
    from app.sim_engine.world import calendar as wc

    home = wc.ARENAS.get(tid)
    out: Dict[int, int] = {}
    if home is None:
        return out
    here, last = home, None
    for day, opp, at_home in games:
        d = 0
        if last is not None and day - last > 3 and here != home:
            d += km(here, home)
            here = home
        to = home if at_home else (wc.ARENAS.get(opp) or here)
        d += km(here, to)
        out[day], here, last = d, to, day
    return out


# ------------------------------------------------------------------ one day of practice
def _young(p: Any) -> bool:
    return int(getattr(getattr(p, "identity", None), "age", 30) or 30) <= 24


def energy(t: Any) -> int:
    from app.sim_engine.world import fatigue as wf

    return int(round(100 - wf.team_minutes_weighted_fatigue(t)))


def apply_day(st: Dict[str, Any], tid: str, t: Any, kind: str) -> None:
    from app.sim_engine.world import fatigue as wf
    from services.club_building import fx

    sh = st["sharp"][tid]
    for a in AREAS:
        sh[a] -= SLIP * (sh[a] - 30.0) if sh[a] > 30 else 0.0
    if kind in GAIN:
        sh[kind] = min(100.0, sh[kind] + GAIN[kind] * fx(t, "rink") * (1.0 - sh[kind] / 125.0))
    legs = fx(t, "legs", 0.0)
    for p in getattr(t, "roster", None) or []:
        if getattr(p, "retired", False) or wf._is_sidelined(p):
            continue
        f = wf.get_fatigue(p) - legs
        wf.set_fatigue(p, f)
        if kind == "rest":
            wf.set_fatigue(p, f - (1.6 + 0.05 * f))
        elif kind in COST and (kind != "kids" or _young(p)):
            wf.set_fatigue(p, f + COST[kind])


def coach_pick(sh: Dict[str, float], tired: float, day: int, games: Any, rebuilding: bool = False) -> str:
    """What a sensible coach does today: rest a tired club or one that just played twice, easy the day
    before a game when legs are heavy, otherwise work on whatever has slipped most."""
    played = [(day - 1) in games, (day - 2) in games]
    if tired >= 34 or (all(played) and tired >= 20):
        return "rest"
    if tired >= 25 and (day + 1) in games:
        return "light"
    if tired >= 25:
        return "rest"
    want = {"pp": sh["pp"], "pk": sh["pk"], "team": sh["team"] - 3, "kids": sh["kids"] + (0 if rebuilding else 9)}
    return min(want, key=want.get)


def _boosts(sh: Dict[str, float]) -> Dict[str, float]:
    return {
        "pp": 1.0 + (sh["pp"] - 50.0) * 0.0006, "pk": 1.0 - (sh["pk"] - 50.0) * 0.0006,
        "team": 1.0 + (sh["team"] - 50.0) * 0.0001, "kids": 1.0 + (sh["kids"] - 50.0) * 0.0006,
    }


def boosts(s: Any, tid: str) -> Dict[str, float]:
    """For ``coaching_staff.sync_team``, the one writer of the engine's multipliers."""
    st = getattr(s, "practice", None)
    if not isinstance(st, dict) or tid not in (st.get("sharp") or {}):
        return {"pp": 1.0, "pk": 1.0, "team": 1.0, "kids": 1.0}
    b = _boosts(st["sharp"][tid])
    n = int(st.get("kids_n") or 0)
    if n >= 20:                                                  # growth pays for the whole year's work, not the last week
        b["kids"] = 1.0 + (float(st["kids_sum"].get(tid, 50.0 * n)) / n - 50.0) * 0.0006
    return b


def tick(s: Any) -> None:
    """Every day of the regular season, for every club that did not play."""
    if str(getattr(s, "phase", "") or "") != "regular" or bool(getattr(s, "regular_season_complete", False)):
        return
    st = ensure(s)
    cur = _cur(s)
    if cur <= int(st["day"]):
        return
    teams = _teams(s)
    from services import coaching_staff as cs

    cs.ensure(s)
    play: Dict[str, set] = {tid: set() for tid in teams}
    for g in getattr(s, "schedule", None) or []:
        if not getattr(g, "is_playoff", False) and cur - 20 <= int(g.day) <= cur + 3:
            for k in (str(g.home_id), str(g.away_id)):
                if k in play:
                    play[k].add(int(g.day))
    cal = getattr(s, "nhl_calendar", None) or []
    uid = _uid(s)
    for day in range(max(int(st["day"]) + 1, cur - 14), cur + 1):
        if not (0 <= day < len(cal)) or str((cal[day] or {}).get("segment") or "") != "regular":
            continue
        for tid, t in teams.items():
            if day in play[tid]:
                for a in AREAS:
                    sh = st["sharp"][tid]
                    sh[a] -= 0.5 * SLIP * max(0.0, sh[a] - 30.0)  # games keep habits half alive
                continue
            if tid == uid:
                kind = st["plan"].pop(day, None) or coach_pick(st["sharp"][tid], 100 - energy(t), day, play[tid])
                st["log"] = ([{"day": day, "kind": kind}] + st["log"])[:14]
            else:
                kind = coach_pick(st["sharp"][tid], 100 - energy(t), day, play[tid], cs._young_club(t))
            apply_day(st, tid, t, kind)
        st["kids_n"] += 1
        for tid in teams:
            st["kids_sum"][tid] = float(st["kids_sum"].get(tid, 0.0)) + st["sharp"][tid]["kids"]
    st["day"] = cur
    st["plan"] = {d: k for d, k in st["plan"].items() if d > cur}
    for tid in teams:
        cs.sync_team(s, tid)


# ------------------------------------------------------------------ the user's side
def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = ensure(s)
    do = str(body.get("do") or "")
    cur = _cur(s)
    if do == "plan":
        day, kind = int(body.get("day") or 0), str(body.get("kind") or "")
        if not cur < day <= cur + 21 and not (day == cur and int(st["day"]) < cur):
            raise ValueError("That day is gone.")
        if kind == "coach":
            st["plan"].pop(day, None)
        elif kind in KINDS:
            st["plan"][day] = kind
        else:
            raise ValueError("Pick a kind of practice.")
        return {"ok": True}
    if do == "clear":
        st["plan"] = {}
        return {"ok": True, "message": "Your coach plans every day again."}
    if do == "rest_player":
        t = _teams(s)[_uid(s)]
        pid = str(body.get("player_id") or "")
        p = next((x for x in getattr(t, "roster", None) or [] if str(getattr(x, "id", "")) == pid), None)
        if p is None:
            raise ValueError("He is not on your NHL roster.")
        nxt = next((d for d, _o, _h in slate(s, _uid(s)) if d >= cur and d > int(getattr(s, "last_game_day", {}).get(_uid(s)) or -1)), None)
        if nxt is None:
            raise ValueError("No games left to rest him for.")
        if getattr(p, "_rest_day", None) == nxt:
            p._rest_day = None
            return {"ok": True, "message": f"{p.identity.name} plays the next game after all."}
        resting = [x for x in t.roster if getattr(x, "_rest_day", None) == nxt]
        if len(resting) >= 2:
            raise ValueError("Two players at a time is the limit.")
        pos = _pos(p)
        fit = [x for x in t.roster if x not in resting and x is not p and _pos(x) == pos and _healthy(x)]
        if len(fit) < {"G": 1, "D": 6, "F": 12}[pos]:
            raise ValueError("You have nobody healthy to take his place. Call someone up first.")
        p._rest_day = nxt
        return {"ok": True, "message": f"{p.identity.name} sits out the next game."}
    raise ValueError("Unknown practice move.")


def _pos(p: Any) -> str:
    v = getattr(p, "position", None)
    v = str(getattr(v, "value", v) or "").upper().split(".")[-1]
    return "G" if v == "G" else "D" if v in ("D", "LD", "RD") else "F"


def _healthy(p: Any) -> bool:
    from app.sim_engine.world import fatigue as wf

    return not wf._is_sidelined(p) and not getattr(p, "retired", False) and not int(getattr(p, "suspension_games_remaining", 0) or 0)


def payload(s: Any) -> Dict[str, Any]:
    from app.sim_engine.world import fatigue as wf
    from services import gm_powers

    st = ensure(s)
    uid, teams, cur = _uid(s), _teams(s), _cur(s)
    me = teams[uid]
    games = slate(s, uid)
    legs = _legs(s, uid, games)
    days_play = [d for d, _o, _h in games]
    by_day = {d: (o, h) for d, o, h in games}
    live = str(getattr(s, "phase", "") or "") == "regular" and not bool(getattr(s, "regular_season_complete", False))
    start = max(cur, int(st["day"]) + 1) if live else cur
    strip = []
    # A rough look ahead at the club's legs, so a plan can be compared before it is lived.
    f = float(100 - energy(me))
    ghost = dict(st["sharp"][uid])
    cal = getattr(s, "nhl_calendar", None) or []
    for day in range(start, min(start + AHEAD, len(cal))):
        wd = str((cal[day] or {}).get("weekday") or "")
        row: Dict[str, Any] = {"day": day, "iso": _iso(s, day), "weekday": wd, "energy": int(round(100 - f))}
        if day in by_day:
            o, h = by_day[day]
            row.update(game=True, home=h, opp=_abbr(teams.get(o)), opp_id=o, km=legs.get(day, 0), b2b=(day - 1) in by_day)
            f += (3.5 + (5.5 if row["b2b"] else 0) + min(0.12, legs.get(day, 0) / 1000.0 * 0.018) * 18)
        elif str((cal[day] or {}).get("segment") or "") == "regular":
            mine = st["plan"].get(day)
            auto = coach_pick(ghost, f, day, days_play)
            kind = mine or auto
            row.update(game=False, kind=kind, mine=bool(mine), coach=auto)
            sh = ghost
            for a in AREAS:
                sh[a] -= SLIP * max(0.0, sh[a] - 30.0)
            if kind in GAIN:
                sh[kind] = min(100.0, sh[kind] + GAIN[kind] * (1.0 - sh[kind] / 125.0))
            f = max(0.0, f - (3.8 + 0.04 * f) + (COST.get(kind, 0.0) if kind != "kids" else 0.2) - ((1.6 + 0.05 * f) if kind == "rest" else 0.0))
        else:
            row.update(game=False, closed=True)
        strip.append(row)
    nxt = next((d for d in days_play if d >= start), None)
    people = []
    fit = {k: sum(_pos(x) == k and _healthy(x) for x in getattr(me, "roster", None) or []) for k in ("F", "D")}
    for p in getattr(me, "roster", None) or []:
        if _pos(p) == "G" or not _healthy(p):
            continue
        r = gm_powers._prow(s, p, me, "NHL")
        people.append({"id": r["id"], "name": r["name"], "pos": r["pos"], "age": r["age"], "ovr": r["ovr"], "energy": int(round(100 - wf.get_fatigue(p))),
                       "spare": fit[_pos(p)] > (6 if _pos(p) == "D" else 12), "resting": nxt is not None and getattr(p, "_rest_day", None) == nxt})
    people.sort(key=lambda r: r["energy"])
    table = []
    for tid, t in teams.items():
        g = games if tid == uid else slate(s, tid)
        lg = legs if tid == uid else _legs(s, tid, g)
        done = [d for d, _o, _h in g if d < start]
        table.append({"abbr": _abbr(t), "is_you": tid == uid, "km": sum(lg.get(d, 0) for d in done), "season_km": sum(lg.values()), "energy": energy(t),
                      "b2b": sum((d - 1) in set(x[0] for x in g) for d, _o, _h in g)})
    table.sort(key=lambda r: -r["season_km"])
    b = _boosts(st["sharp"][uid])
    fx = {"pp": ("Your power-play chances", b["pp"], False), "pk": ("Their power-play chances", b["pk"], True), "team": ("Club strength", b["team"], False),
          "kids": ("Growth, age 24 and under", boosts(s, uid)["kids"], False)}
    ranks = {a: 1 + sum(st["sharp"][k][a] > st["sharp"][uid][a] for k in teams) for a in AREAS}
    return {"practice": {
        "live": live, "energy": energy(me), "energy_rank": 1 + sum(r["energy"] > energy(me) for r in table), "clubs": len(teams),
        "drag": round((wf.team_fatigue_strength_factor(me) - 1) * 100, 1),
        "sharp": [{"key": a, "label": AREAS[a], "value": round(st["sharp"][uid][a]), "rank": ranks[a], "text": fx[a][0], "effect": round((fx[a][1] - 1) * 100, 1), "low_is_good": fx[a][2]} for a in AREAS],
        "strip": strip, "kinds": [{"key": k, "label": v[0], "note": v[1]} for k, v in KINDS.items()], "people": people[:10], "travel": table,
        "planned": len(st["plan"]),
    }}
