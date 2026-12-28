"""Your playbook: draw a play for the attacking zone and the team skates it.

A play is up to six moments. In each one the five men stand somewhere and one of them has the puck. Between two moments
they skate (nobody faster than a man can), and when the puck is with somebody else it was passed. After the last moment
the man with the puck shoots. Defenders are put on the ice by the same simple rules real ones follow (one on the puck,
the others between their man and the net), so the odds of each pass and of the shot come from where people stand.

A good play the team has learned is worth a little every night (``edge``, at most ``FULL`` goals), until the other clubs
have seen it too often. In a watched game the live playbook (live_plays.Runner) picks it up and the five men on the ice run it.

Rink of the plays: 200 x 85 feet, attack to the right, their net at x 189.

State: ``session.own_plays`` = {"plays": [...], "gp", "n"}.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

MOST = 3
ROLES = ("LW", "C", "RW", "LD", "RD")
STEPS = 6
FULL = 0.10
LEARN = 3                   # games until they know it
NET = (189.0, 42.5)
LOW, HIGH = 126.5, 198.0
REACH = 24.0                # feet in a second
RATE = 10
SEEN_GAME, SEEN_REST = 0.016, 0.012
START = {"who": "LD", "pos": {"LW": [168, 14], "C": [176, 40], "RW": [168, 66], "LD": [140, 28], "RD": [140, 58]}}

Pt = Tuple[float, float]


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "own_plays", None)
    if not isinstance(st, dict):
        st = s.own_plays = {"plays": [], "gp": _gp(s), "n": 0}
    return st


def _gp(s: Any) -> int:
    r = (getattr(getattr(s, "standings", None), "records", None) or {}).get(_uid(s))
    return int(getattr(r, "gp", 0) or 0)


# ------------------------------------------------------------------ drawing -> skating
def clean(steps: Any) -> List[Dict[str, Any]]:
    """What came in from the board, made possible: on the ice, onside, at most as far as a man skates."""
    if not isinstance(steps, list) or not 2 <= len(steps) <= STEPS:
        raise ValueError(f"A play has 2 to {STEPS} moments.")
    out: List[Dict[str, Any]] = []
    for st in steps:
        who, pos = str((st or {}).get("who") or ""), (st or {}).get("pos") or {}
        if who not in ROLES or any(r not in pos for r in ROLES):
            raise ValueError("Every moment needs five players and one of them with the puck.")
        at = {}
        for r in ROLES:
            try:
                x, y = float(pos[r][0]), float(pos[r][1])
            except (TypeError, ValueError, IndexError):
                raise ValueError("A player is not on the ice.")
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("A player is not on the ice.")
            x, y = min(HIGH, max(LOW, x)), min(82.0, max(3.0, y))
            if out:
                a, b = out[-1]["pos"][r]
                d = math.hypot(x - a, y - b)
                if d > REACH:
                    x, y = a + (x - a) * REACH / d, b + (y - b) * REACH / d
            at[r] = [round(x, 1), round(y, 1)]
        out.append({"who": who, "pos": at})
    return out


def _cover(puck: Pt, men: List[Pt]) -> List[Pt]:
    """Where five defenders want to be: D1, D2, F1, F2, F3."""
    px, py = puck
    s = 1.0 if py >= 42.5 else -1.0
    dx, dy = NET[0] - px, NET[1] - py
    d = max(1.0, math.hypot(dx, dy))
    on = lambda gap: (px + dx / d * gap, py + dy / d * gap)  # noqa: E731
    if px > 163.0:                                             # low: a defenceman goes at him
        want = [on(4.5), (182.0, 42.5 - s * 5), (173.0, 42.5 + s * 5), (152.0, 42.5 + s * 17), (163.0, 42.5 - s * 9)]
        busy = 0
    else:                                                      # high: a forward does
        want = [(181.0, 42.5 + s * 7), (182.0, 42.5 - s * 6), (170.0, 42.5 + s * 3), on(8.0), (160.0, 42.5 - s * 9)]
        busy = 3
    out = []
    for i, (x, y) in enumerate(want):
        if i != busy:                                          # and everybody else leans to the nearest man
            m = min(men, key=lambda q: math.hypot(q[0] - x, q[1] - y))
            if math.hypot(m[0] - x, m[1] - y) < 16.0:
                e = max(1.0, math.hypot(NET[0] - m[0], NET[1] - m[1]))
                g = (m[0] + (NET[0] - m[0]) / e * 4.0, m[1] + (NET[1] - m[1]) / e * 4.0)
                x, y = x + (g[0] - x) * 0.45, y + (g[1] - y) * 0.45
        out.append((x, y))
    return out


def _off(p: Pt, a: Pt, b: Pt) -> float:
    """How far a man stands from the line a-b."""
    vx, vy = b[0] - a[0], b[1] - a[1]
    n = vx * vx + vy * vy
    t = 0.0 if n < 1e-6 else max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / n))
    return math.hypot(p[0] - a[0] - vx * t, p[1] - a[1] - vy * t)


def build(steps: List[Dict[str, Any]], name: str = "", pid: str = "MY-0") -> Dict[str, Any]:
    """The play as ten pictures a second in the format of plays.json, with the odds of every part."""
    from services.live_hockey import shot_xg

    times = [0]
    for a, b in zip(steps, steps[1:]):
        far = max(math.hypot(b["pos"][r][0] - a["pos"][r][0], b["pos"][r][1] - a["pos"][r][1]) for r in ROLES)
        times.append(times[-1] + max(9, int(round(far / 22.0 * RATE))))
    n = times[-1] + 3
    us: Dict[str, List[Pt]] = {r: [] for r in ROLES}
    for f in range(n):
        k = max(i for i, t in enumerate(times) if t <= f)
        for r in ROLES:
            a = steps[k]["pos"][r]
            if k + 1 >= len(steps):
                us[r].append((a[0], a[1]))
                continue
            b = steps[k + 1]["pos"][r]
            q = (f - times[k]) / (times[k + 1] - times[k])
            q = q * q * (3 - 2 * q) * 0.5 + q * 0.5              # they start and stop a little softly
            us[r].append((a[0] + (b[0] - a[0]) * q, a[1] + (b[1] - a[1]) * q))
    # the puck
    stick = lambda r, f: (us[r][f][0] + 1.5, us[r][f][1])  # noqa: E731
    puck, car, events = [], [], []
    i, own, fly = 0, steps[0]["who"], None
    for f in range(n):
        if fly is None and i + 1 < len(steps) and f == times[i] + 1 and steps[i + 1]["who"] != own:
            to = steps[i + 1]["who"]
            dist = math.hypot(us[to][f][0] - us[own][f][0], us[to][f][1] - us[own][f][1])
            land = min(times[i + 1] - 1, f + max(2, int(round(dist / 65.0 * RATE))))
            fly = (f, land, stick(own, f), to)
            events.append({"t": f / RATE, "type": "pass", "by": own, "to": to, "_f": f, "_land": land})
        if fly is not None:
            q = (f - fly[0]) / max(1, fly[1] - fly[0])
            end = stick(fly[3], fly[1])
            puck.append((fly[2][0] + (end[0] - fly[2][0]) * q, fly[2][1] + (end[1] - fly[2][1]) * q))
            if f >= fly[1]:
                own, fly = fly[3], None
            car.append(None if fly is not None else own)
        else:
            puck.append(stick(own, f))
            car.append(own)
        if i + 1 < len(steps) and f >= times[i + 1]:
            i += 1
    shot = times[-1]
    events.append({"t": shot / RATE, "type": "shot", "by": own})
    for f in range(shot + 1, n):                               # and it goes in on the net
        q = (f - shot) / (n - 1 - shot)
        a = puck[shot]
        puck[f], car[f] = (a[0] + (NET[0] - a[0]) * q, a[1] + (NET[1] - a[1]) * q), None
    # the other side, always a quarter of a second behind
    them: Dict[str, List[Pt]] = {k: [] for k in ("D1", "D2", "F1", "F2", "F3")}
    now = _cover(puck[0], [us[r][0] for r in ROLES])
    for f in range(n):
        g = max(0, f - 3)
        want = _cover(puck[g], [us[r][g] for r in ROLES])
        for j, k in enumerate(them):
            dx, dy = want[j][0] - now[j][0], want[j][1] - now[j][1]
            d = math.hypot(dx, dy)
            step = min(d, 2.0)
            if d > 0.01:
                now[j] = (now[j][0] + dx / d * step, now[j][1] + dy / d * step)
            them[k].append(now[j])
    # what are the chances
    parts, p = [], 1.0
    for e in events[:-1]:
        f, land = e.pop("_f"), e.pop("_land")
        a, b = puck[f], puck[land]
        lane = min(_off(them[k][g], a, b) for k in them for g in (f, (f + land) // 2))
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        ok = max(0.25, min(0.97, 0.52 + 0.062 * min(lane, 9.0) - 0.0024 * dist))
        parts.append({"by": e["by"], "to": e["to"], "ok": round(ok, 2)})
        p *= ok
    sx, sy = puck[shot]
    near = min(math.hypot(them[k][shot][0] - sx, them[k][shot][1] - sy) for k in them)
    lane = min(_off(them[k][shot], (sx, sy), NET) for k in them)
    last = max((k for k in range(shot) if car[k] is None), default=-99)
    one = shot - last <= 7                                     # it goes off the pass
    came = next((e for e in reversed(events) if e["type"] == "pass"), None)
    seam = one and came is not None and (us[came["by"]][int(came["t"] * RATE)][1] - 42.5) * (sy - 42.5) < 0 and sx > 160.0
    screen = any(math.hypot(us[r][shot][0] - 183.0, us[r][shot][1] - 42.5) < 6.5 and _off(us[r][shot], (sx, sy), NET) < 4.5 for r in ROLES if r != own)
    xg = min(0.45, shot_xg(sx - 100.0, sy - 42.5, near, lane, one, False, screen) * (1.35 if seam else 1.0))
    total = p * xg
    r1 = lambda t: [[round(x, 1), round(y, 1)] for x, y in t]  # noqa: E731
    return {
        "id": pid, "name": name, "category": "oz_trick", "group": "Your play", "forecheck": None, "note": "", "goal_time": None,
        "events": events, "puck": r1(puck), "carrier": car, "home": {**{r: r1(us[r]) for r in ROLES}, "G": [[14.0, 42.5]] * n}, "away": {**{k: r1(t) for k, t in them.items()}, "G": [[187.0, 42.5]] * n},
        "times": times,
        "odds": {"passes": parts, "shot": round(xg, 3), "all": round(total, 3), "by": own, "one": one, "seam": seam, "screen": screen, "near": round(near, 1), "lane": round(lane, 1)},
    }


def worth(total: float) -> float:
    """0 to 1. An ordinary chance (5%) is worth nothing special."""
    return max(0.0, min(1.0, (total - 0.05) / 0.13))


def words(total: float) -> str:
    w = worth(total)
    return "A great play" if w > 0.75 else "A good play" if w > 0.45 else "It can work" if w > 0.15 else "Too easy to stop"


def tips(o: Dict[str, Any]) -> List[str]:
    """The two things that would help most."""
    out = []
    bad = min(o["passes"], key=lambda x: x["ok"], default=None)
    if not o["passes"]:
        out.append("Move the puck. Defenders are set when nobody passes.")
    elif bad["ok"] < 0.72:
        out.append(f"The pass from {bad['by']} to {bad['to']} goes past a defender. Open the lane.")
    if o["lane"] < 2.2:
        out.append("A defender stands in front of the shot. Move it sideways first.")
    if o["shot"] < 0.09 and not o["screen"]:
        out.append("Shoot from closer, or put a man in front of the goalie.")
    if o["passes"] and not o["one"]:
        out.append("Shoot right off the pass, before they turn.")
    elif o["passes"] and not o["seam"]:
        out.append("A pass across the middle just before the shot beats the goalie.")
    return out[:2]


# ------------------------------------------------------------------ the season
def _live(p: Dict[str, Any]) -> float:
    return worth(p["total"]) * (1.0 - 0.75 * p["seen"]) if p["learned"] >= LEARN and p["on"] else 0.0


def edge(s: Any, home: Any, away: Any) -> float:
    """Goals for the home side tonight because of your plays."""
    st = getattr(s, "own_plays", None)
    me = _uid(s)
    if not isinstance(st, dict) or me not in (str(home), str(away)):
        return 0.0
    v = FULL * sum(w * x for w, x in zip((0.6, 0.25, 0.15), sorted((_live(p) for p in st["plays"]), reverse=True)))
    return v if me == str(home) else -v


def tick(s: Any) -> None:
    st = getattr(s, "own_plays", None)
    if not isinstance(st, dict):
        return
    gp = _gp(s)
    new = gp - st["gp"]
    st["gp"] = gp
    for p in st["plays"]:
        for _ in range(max(0, min(new, 10))):
            if not p["on"]:
                p["seen"] = max(0.0, p["seen"] - SEEN_REST)
                continue
            p["learned"] += 1
            if p["learned"] == LEARN:
                _pop(s, f"{p['id']}:{p['made']}", f"They know “{p['name']}”", "Your team has learned your play. Watch a game to see it on the ice.", True)
            if p["learned"] > LEARN:
                p["seen"] = min(1.0, p["seen"] + SEEN_GAME)
            if p["seen"] >= 0.7 and not p.get("told"):
                p["told"] = True
                _pop(s, f"{p['id']}:{p['made']}:seen", f"Everybody knows “{p['name']}” now", "Other clubs have seen your play too often. Rest it or draw a new one.", False)
    if new < 0:                                                # a new season: half forgotten over the summer
        for p in st["plays"]:
            p["seen"], p["told"] = p["seen"] * 0.5, False


def _pop(s: Any, key: str, headline: str, body: str, good: bool) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"ownplay:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Your playbook", "theme": "success" if good else "warning", "event_type": "own_play",
                                     "actions": [{"id": "open_plays", "label": "Open your playbook"}]})
    except Exception:
        _log.debug("own play popup failed", exc_info=True)


# ------------------------------------------------------------------ the live game
def for_live(s: Any, side_ids: Dict[str, Any]) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """(side, plays) of the user in this game. A play still being learned is not used yet."""
    st = getattr(s, "own_plays", None)
    me = _uid(s)
    side = next((k for k, v in side_ids.items() if str(v) == me), None)
    if side is None or not isinstance(st, dict):
        return None, []
    return side, [build(p["steps"], p["name"], p["id"]) for p in st["plays"] if p["on"] and p["learned"] >= LEARN]


def ran(s: Any, pid: str, goal: bool) -> None:
    for p in (getattr(s, "own_plays", None) or {}).get("plays", ()):
        if p["id"] == pid:
            p["ran"] += 1
            p["goals"] += bool(goal)


# ------------------------------------------------------------------ the desk
def _look(b: Dict[str, Any]) -> Dict[str, Any]:
    o = b["odds"]
    return {"rate": RATE, "times": b["times"], "puck": b["puck"], "carrier": b["carrier"], "home": {r: b["home"][r] for r in ROLES}, "away": {k: v for k, v in b["away"].items() if k != "G"},
            "passes": o["passes"], "shot": o["shot"], "by": o["by"], "all": o["all"], "words": words(o["all"]), "worth": round(worth(o["all"]), 2), "tips": tips(o)}


def payload(s: Any) -> Dict[str, Any]:
    st = state(s)
    return {
        "most": MOST, "steps": STEPS, "reach": REACH, "start": START, "learn": LEARN,
        "plays": [{k: p[k] for k in ("id", "name", "steps", "on", "ran", "goals", "total")} | {"left": max(0, LEARN - p["learned"]), "seen": round(100 * p["seen"]), "words": words(p["total"]), "help": round(82 * FULL * 0.6 * _live(p), 1), "view": _look(build(p["steps"]))}
                  for p in st["plays"]],
    }


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = state(s), str(body.get("do") or "")
    if do == "try":
        return {"ok": True, "view": _look(build(clean(body.get("steps"))))}
    p = next((p for p in st["plays"] if p["id"] == str(body.get("id") or "")), None)
    if do == "save":
        steps = clean(body.get("steps"))
        name = " ".join(str(body.get("name") or "").split())[:24]
        if not name:
            raise ValueError("Give your play a name.")
        if any(q is not p and q["name"].lower() == name.lower() for q in st["plays"]):
            raise ValueError("You already have a play with that name.")
        total = build(steps)["odds"]["all"]
        if p is not None and p["steps"] == steps:
            p["name"] = name
            return {"ok": True, "message": "Saved."}
        if p is None:
            if len(st["plays"]) >= MOST:
                raise ValueError(f"Your team can hold {MOST} plays. Throw one away first.")
            st["n"] += 1
            p = {"id": f"MY-{st['n']}", "ran": 0, "goals": 0, "made": 0}
            st["plays"].append(p)
        p.update({"name": name, "steps": steps, "total": total, "on": True, "learned": 0, "seen": min(0.35, p.get("seen", 0.0) * 0.5), "told": False, "made": p["made"] + 1})
        return {"ok": True, "message": f"“{name}” is in the book. The team needs {LEARN} games to learn it."}
    if p is None:
        raise ValueError("That play is not in your book.")
    if do == "rest":
        p["on"] = not p["on"]
        return {"ok": True, "message": f"“{p['name']}” is {'back in use' if p['on'] else 'resting. Other clubs will slowly forget it'}."}
    if do == "drop":
        st["plays"].remove(p)
        return {"ok": True, "message": f"“{p['name']}” is out of the book."}
    raise ValueError("Unknown action.")
