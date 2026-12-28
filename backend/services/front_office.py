"""Your people: four staff who say what will happen, in public, before it happens.

Each one makes calls about real players and clubs. The game then plays on, and the call turns out right or
wrong by what really happened. How sharp somebody is stays hidden: you find out from the record, as in real life.

  pros     players on other clubs who are about to get better, or fall
  kids     prospects who will take a big step
  numbers  clubs and scorers who are winning or scoring on luck
  money    your players whose price will go up or down by the summer

State: ``session.front_office`` {"for", "staff", "calls", "pool", "offer", "next", "season", "seen", "backed"}.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

ROLES = {
    "pros": ("Pro scout", "Watches players on the other clubs", "Scouting reports on other clubs' players come back sooner"),
    "kids": ("Prospect scout", "Watches players who are not in the NHL yet", "Draft reports are closer to the truth"),
    "numbers": ("Numbers expert", "Tells luck from skill", "Guesses the other coach's plan in the playoffs"),
    "money": ("Contract expert", "Knows what players will cost", "Your own players and free agents ask for a little less"),
}
STYLES = {
    "pros": ("Trusts legs and size", "Watches every game twice", "Goes by feel, and says so", "Hates to be wrong, so says little"),
    "kids": ("Falls for skill", "Loves late growers", "Talks to every coach a kid ever had", "Bets on hard workers"),
    "numbers": ("Never watches a game without a laptop", "Used to teach maths", "Used to work for a betting company", "Played college hockey, then learned to code"),
    "money": ("A lawyer who never raises the voice", "Used to be a player agent", "Reads the salary rules for fun", "Remembers every contract since 2005"),
}
FIRST = ("Dana", "Robin", "Alex", "Jamie", "Morgan", "Kim", "Sam", "Toni", "Jo", "Kris", "Marty", "Pat", "Lee", "Sasha", "Micha", "Andy", "Chris", "Nico", "Terry", "Ray")
LAST = ("Halvorsen", "Beaudry", "Okada", "Pelletier", "Strand", "Novotny", "Whitlock", "Asante", "Reyes", "Laakso", "Drummond", "Vance", "Ibarra", "Kessel-Moor", "Thorne", "Zeman", "Falk", "Osei", "Lindqvist", "Marchetti")
EVERY = {"pros": 46, "kids": 60, "numbers": 24, "money": 44}   # days between calls
KEEP_COST, HIRE_COST = 1.0, 0.5                                    # facilities money, $M
HIRE_EVERY = 45
BACK_DAYS = 10
OFFER_DAYS = 14


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return _season(s) * 400 + int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _name(p: Any) -> str:
    return str(_ce()._player_name(p))


def _clamp(v: float, a: float, b: float) -> float:
    return max(a, min(b, v))


def _person(rng: random.Random, role: str, taken: set) -> Dict[str, Any]:
    while True:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if name.split()[-1] not in taken:
            break
    taken.add(name.split()[-1])
    sharp = round(_clamp(rng.gauss(0.60, 0.17), 0.22, 0.95), 2)
    n = rng.randint(24, 70)
    right = sum(rng.random() < 0.32 + 0.46 * sharp for _ in range(n))
    return {"name": name, "role": role, "sharp": sharp, "style": rng.choice(STYLES[role]), "before": [right, n], "right": 0, "wrong": 0, "since": 0}


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "front_office", None)
    if not isinstance(st, dict) or st.get("for") != _uid(s):     # a new club has its own people
        rng = random.Random(f"{getattr(s, 'session_id', '')}|office|{_uid(s)}|{_season(s)}")
        taken: set = set()
        st = s.front_office = {"for": _uid(s), "staff": {r: _person(rng, r, taken) for r in ROLES}, "calls": [], "pool": {}, "offer": None,
                               "next": {}, "season": _season(s), "seen": 0, "backed": [0, 0], "hired": {}, "id": 0}
        for x in st["staff"].values():
            x["since"] = _season(s)
    return st


def sharp(s: Any, role: str) -> float:
    """0.6 is ordinary. Other parts of the game ask here."""
    try:
        if _uid(s) not in _teams(s):
            return 0.6
        return float(state(s)["staff"][role]["sharp"])
    except Exception:
        _log.debug("front office read failed", exc_info=True)
        return 0.6


def _stamp(s: Any) -> None:
    """What the contract expert is worth, where the ask is worked out (negotiation_meetings.demand_multiplier)."""
    for tid, t in _teams(s).items():
        t._office_ask = 1.0 - (sharp(s, "money") - 0.6) * 0.07 if tid == _uid(s) else 1.0


# ------------------------------------------------------------------ what there is to see
def _rows(s: Any) -> Dict[str, Dict[str, Any]]:
    from services.gm_powers import _standing_rows

    return _standing_rows(s)


def _stat(s: Any, pid: str) -> Dict[str, Any]:
    return dict((getattr(s, "player_season_stats", None) or {}).get(pid) or {})


def _luck(s: Any) -> Dict[str, Dict[str, float]]:
    """Goals each club has that its chances do not explain, per game."""
    out: Dict[str, Dict[str, float]] = {}
    night = getattr(s.sim, "_gm_goalie_night_mult", lambda g: 1.0)
    men = {str(p.id): p for x in _teams(s).values() for p in x.roster if _ce()._position_bucket(p) == "G"}
    for pid, r in (getattr(s, "player_season_stats", None) or {}).items():
        t = out.setdefault(str(r.get("team_id") or ""), {"g": 0.0, "xg": 0.0, "ga": 0.0, "xga": 0.0})
        t["g"] += float(r.get("g") or 0)
        t["xg"] += float(r.get("ixg") or 0)
        t["ga"] += float(r.get("goalie_ga") or 0)
        x = float(r.get("goalie_xga") or 0)
        if x:                                # a great goalie beating the numbers is skill, not luck
            x *= night(men.get(pid)) if pid in men else 1.0
        t["xga"] += x
    return out


def _pct(r: Dict[str, Any]) -> Tuple[int, int]:
    return int(r.get("points") or 0), int(r.get("gp") or 0)


def _busy(st: Dict[str, Any]) -> set:
    return {c["about"] for c in st["calls"] if c["right"] is None}


def _pot(p: Any) -> float:
    v = float(getattr(p, "potential", 0) or 0)
    return v * 100 if v <= 1.5 else v


def _choose(rng: random.Random, hit: bool, scored: List[Tuple[float, Any]], top: int = 5) -> Optional[Any]:
    """A sharp call takes one of the best cases. A bad one falls for a case that only looks good."""
    if not scored:
        return None
    scored = sorted(scored, key=lambda x: -x[0])
    if hit or len(scored) <= top:
        return rng.choice(scored[:top])[1]
    rest = scored[max(top, len(scored) // 2):] or scored[top:]
    return rng.choice(rest)[1]


def _call_numbers(s: Any, st: Dict[str, Any], rng: random.Random, hit: bool) -> Optional[Dict[str, Any]]:
    rows, busy = _rows(s), _busy(st)
    ce = _ce()
    if rng.random() < 0.5:
        luck = _luck(s)
        cases = []
        for tid, t in _teams(s).items():
            pts, gp = _pct(rows.get(tid) or {})
            x = luck.get(tid)
            if gp < 14 or gp > 60 or not x or tid in busy:
                continue
            per = ((x["g"] - x["xg"]) + (x["xga"] - x["ga"])) / gp
            pct = pts / (2.0 * gp)
            if pct >= 0.56:
                cases.append((per + (pct - 0.56) * 3, (tid, t, "down", per, pts, gp)))
            elif pct <= 0.46:
                cases.append((-per + (0.46 - pct) * 3, (tid, t, "up", per, pts, gp)))
        got = _choose(rng, hit, cases, 3)
        if not got:
            return None
        tid, t, way, per, pts, gp = got
        club = f"The {t.name}"
        goals = abs(per * gp)
        why = (f"They have {goals:.0f} more goals than their chances are worth" if per > 0.05 else f"They have {goals:.0f} fewer goals than their chances are worth" if per < -0.05 else "The goals and the chances tell different stories")
        return {"kind": "club", "about": tid, "way": way, "title": f"{club} {'will cool off' if way == 'down' else 'will start to win'}", "why": f"{why}. They have {pts} points in {gp} games.",
                "start": [pts, gp], "due_gp": gp + 20, "when": "after 20 more games"}
    cases = []
    for t in _teams(s).values():
        for p in t.roster:
            pid = str(p.id)
            r = _stat(s, pid)
            gp, g, x = int(r.get("gp") or 0), int(r.get("g") or 0), float(r.get("ixg") or 0)
            if gp < 14 or gp > 60 or pid in busy or x < 2.5 or ce._position_bucket(p) == "G":
                continue
            if g >= 8 and g - x >= 2.5:
                cases.append((g - x, (p, t, "down", g, x, gp, int(r.get("sog") or 0))))
            elif x - g >= 1.8 and ce._player_ovr(p) >= 78:
                cases.append((x - g, (p, t, "up", g, x, gp, int(r.get("sog") or 0))))
    got = _choose(rng, hit, cases, 6)
    if not got:
        return None
    p, t, way, g, x, gp, sog = got
    return {"kind": "scorer", "about": str(p.id), "way": way, "title": f"{_name(p)} {'will stop scoring like this' if way == 'down' else 'will start to score'}",
            "why": f"{g} goals in {gp} games on {sog} shots. Chances like that are usually worth {x:.0f}.", "start": [g, gp], "due_gp": gp + 20, "when": "after 20 more games", "ovr": round(ce._player_ovr(p)), "club": ce._team_abbrev(t)}


def _call_growth(s: Any, st: Dict[str, Any], rng: random.Random, hit: bool, role: str) -> Optional[Dict[str, Any]]:
    ce, busy, uid = _ce(), _busy(st), _uid(s)
    cases = []
    for tid, t in _teams(s).items():
        if role == "pros":
            for p in t.roster:
                age, ovr, form = ce._player_age(p), ce._player_ovr(p), float(getattr(p, "_dev_season_points_surplus", 0) or 0)
                if str(p.id) in busy or ovr < 76 or tid == uid:
                    continue
                if 20 <= age <= 24 and ovr <= 90:
                    cases.append((_pot(p) - 74 + 0.4 * form, (p, t, "up", age, ovr)))
                elif age >= 31 and ovr >= 82:
                    cases.append(((age - 31) * 1.6 - 0.8 * form + 4, (p, t, "down", age, ovr)))
        else:
            for p in list(getattr(t, "ahl_roster", None) or []) + [q for q in t.roster if ce._player_age(q) <= 20]:
                age, ovr = ce._player_age(p), ce._player_ovr(p)
                if str(p.id) in busy or age > 22 or ovr < 58:
                    continue
                cases.append(((_pot(p) - ovr) - (age - 18) * 1.0 + (4 if tid == uid else 0), (p, t, "up", age, ovr)))
    got = _choose(rng, hit, cases, 8)
    if not got:
        return None
    p, t, way, age, ovr = got
    need = 1 if way == "up" else 2
    mine = str(getattr(t, "team_id", "") or "") == uid or t is _teams(s).get(uid)
    text = {"up": "will be better next season", "down": "will get worse"}[way]
    return {"kind": "growth", "about": str(p.id), "way": way, "need": need, "title": f"{_name(p)} {text}",
            "why": f"{age} years old, overall {ovr:.0f}. " + ("Right if he goes up" if way == "up" else f"Right if he drops {need} or more") + " by the start of next season.",
            "start": [ovr], "when": "when next season starts", "ovr": round(ovr), "club": ce._team_abbrev(t), "mine": bool(mine)}


def _call_money(s: Any, st: Dict[str, Any], rng: random.Random, hit: bool) -> Optional[Dict[str, Any]]:
    ce, busy = _ce(), _busy(st)
    t = _teams(s).get(_uid(s))
    cases = []
    for p in t.roster:
        c = getattr(p, "contract", None)
        left = int(ce._get(c, "years_remaining", 0) or 0) if c is not None else 0
        age, ovr = ce._player_age(p), ce._player_ovr(p)
        if str(p.id) in busy or left < 1 or left > 2 or ovr < 75:
            continue
        price = float(ce.compute_market_value(p, s.sim.league))
        if age <= 25:
            cases.append(((_pot(p) - ovr) + (25 - age) * 0.8, (p, "up", price, age, left)))
        elif age >= 29:
            cases.append(((age - 29) * 1.2, (p, "down", price, age, left)))
    got = _choose(rng, hit, cases, 4)
    if not got:
        return None
    p, way, price, age, left = got
    return {"kind": "price", "about": str(p.id), "way": way, "title": f"{_name(p)} will cost {'more' if way == 'up' else 'less'} this summer",
            "why": f"Worth ${price:.1f}M a year today, {'one year' if left == 1 else 'two years'} left on his contract. " + ("Right if his price is up 8% or more after the playoffs." if way == "up" else "Right if his price is down 8% or more after the playoffs."),
            "start": [price], "when": "after the playoffs", "ovr": round(ce._player_ovr(p)), "club": ce._team_abbrev(t), "mine": True}


# ------------------------------------------------------------------ was it right?
def _find(s: Any, pid: str) -> Any:
    for t in _teams(s).values():
        for a in ("roster", "ahl_roster", "injured_reserve"):
            for p in getattr(t, a, None) or []:
                if str(p.id) == pid:
                    return p
    return None


def _judge(s: Any, c: Dict[str, Any], rows: Dict[str, Any]) -> Optional[Tuple[Optional[bool], str]]:
    """None: too early. (None, text): it can no longer be judged."""
    ce, phase = _ce(), str(getattr(s, "phase", "") or "")
    down = c["way"] == "down"
    if c["kind"] in ("club", "scorer"):
        over = c["season"] != _season(s) or phase not in ("regular",)
        if c["kind"] == "club":
            a, gp = _pct(rows.get(c["about"]) or {})
        else:
            r = _stat(s, c["about"])
            a, gp = int(r.get("g") or 0), int(r.get("gp") or 0)
        n = gp - c["start"][1]
        if gp < c["due_gp"]:
            if not over:
                return None
            if n < 12 or c["season"] != _season(s):
                return None if phase == "regular" and c["season"] == _season(s) else (None, "He did not play enough to tell" if c["kind"] == "scorer" else "The season ended too soon to tell")
        was, now = c["start"][0] / max(1, c["start"][1]), (a - c["start"][0]) / max(1, n)
        if c["kind"] == "club":
            ok = now <= was - 0.12 if down else now >= was + 0.12           # points a game
            return ok, f"{a - c['start'][0]} points in the next {n} games. It was {was * n:.0f} at the old pace"
        ok = now <= was * 0.8 if down else (now - was) * 20 >= 1.5
        return ok, f"{a - c['start'][0]} goals in the next {n} games. It was {was * n:.0f} at the old pace"
    if c["kind"] == "price":
        if c["season"] == _season(s) and phase not in ("post_cup", "offseason"):
            return None
        p = _find(s, c["about"])
        if p is None:
            return None, "He left before we could tell"
        now = float(ce.compute_market_value(p, s.sim.league))
        return (now <= c["start"][0] * 0.92 if down else now >= c["start"][0] * 1.08), f"${now:.1f}M a year now. It was ${c['start'][0]:.1f}M"
    if c["season"] == _season(s) or phase not in ("preseason", "regular"):
        return None
    p = _find(s, c["about"])
    if p is None:
        return None, "He is not in the league any more"
    now = ce._player_ovr(p)
    d = round(now) - round(c["start"][0])
    return (d <= -c["need"] if down else d >= c["need"]), f"Overall {round(c['start'][0])} then, {round(now)} now"


# ------------------------------------------------------------------ day by day
def _popup(s: Any, key: str, headline: str, body: str, tone: str = "info") -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"office:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Your people", "theme": tone, "event_type": "front_office",
                                  "summer": str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs"), "actions": [{"id": "open_people", "label": "Open your people"}]})
    except Exception:
        _log.debug("front office popup failed", exc_info=True)


def _new_season(s: Any, st: Dict[str, Any]) -> None:
    st["season"] = _season(s)
    st["pool"] = {}
    st["next"] = {}
    rng = random.Random(f"{getattr(s, 'session_id', '')}|poach|{_season(s)}")
    stars = [(r, x) for r, x in st["staff"].items() if x["right"] + x["wrong"] >= 4 and x["right"] / (x["right"] + x["wrong"]) >= 0.66]
    if stars and not st["offer"] and rng.random() < 0.4:
        role, x = max(stars, key=lambda y: y[1]["right"] / (y[1]["right"] + y[1]["wrong"]))
        club = rng.choice([t for tid, t in _teams(s).items() if tid != _uid(s)])
        st["offer"] = {"role": role, "club": club.name, "until": _day(s) + OFFER_DAYS}
        _popup(s, f"poach:{_season(s)}", f"The {club.name} want {x['name']}", f"Your {ROLES[role][0].lower()} was right {x['right']} times out of {x['right'] + x['wrong']}, and other clubs noticed. Pay to keep {x['name']}, or say goodbye. You have {OFFER_DAYS} days.", "warning")


def _leave(s: Any, st: Dict[str, Any], role: str) -> str:
    gone = st["staff"][role]
    x = min(_pool(s, st, role), key=lambda y: abs(y["sharp"] - 0.55))
    st["pool"][role] = [y for y in st["pool"][role] if y is not x]
    st["staff"][role] = {**x, "since": _season(s)}
    st["offer"] = None
    return f"{gone['name']} left. {x['name']} takes over."


def tick(s: Any) -> None:
    """Once a league day."""
    if _uid(s) not in _teams(s):
        return
    st = state(s)
    if st["season"] != _season(s):
        _new_season(s, st)
    _stamp(s)
    now, phase = _day(s), str(getattr(s, "phase", "") or "")
    if st["offer"] and now >= st["offer"]["until"]:
        text = _leave(s, st, st["offer"]["role"])
        _popup(s, f"left:{now}", "You did not answer in time", text, "danger")
    rows = _rows(s) if st["calls"] else {}
    for c in st["calls"]:
        if c["right"] is not None or c.get("void"):
            continue
        v = _judge(s, c, rows)
        if v is None:
            continue
        ok, c["result"] = v
        c["done"] = now
        if ok is None:
            c["void"] = True
            continue
        c["right"] = bool(ok)
        who = next((x for x in st["staff"].values() if x["name"] == c["by"]), None)
        if who:
            who["right" if ok else "wrong"] += 1
        if c.get("backed"):
            st["backed"][0 if ok else 1] += 1
            try:
                from services import gm_career

                gm_career._move(gm_career.ensure(s), 2.0 if ok else -1.5, f"You backed {c['by']}: {c['title']}. {'Right' if ok else 'Wrong'}", s)
            except Exception:
                _log.debug("owner trust not moved", exc_info=True)
            _popup(s, f"call:{c['id']}", f"{c['by']} was {'right' if ok else 'wrong'}", f"{c['title']}. {c['result']}. You backed this one, and the owner knows it.", "good" if ok else "warning")
    st["calls"] = [c for c in st["calls"] if c["right"] is None and not c.get("void")] + [c for c in st["calls"] if c["right"] is not None or c.get("void")][-60:]
    cur = int(getattr(s, "calendar_cursor", 0) or 0)
    if phase != "regular":
        return
    for i, role in enumerate(ROLES):
        due = st["next"].setdefault(role, now + (3 + i * 4 if role != "numbers" else 30))
        if now < due or cur > 165:
            continue
        rng = random.Random(f"{getattr(s, 'session_id', '')}|call|{role}|{now}")
        st["next"][role] = now + EVERY[role] + rng.randint(-5, 5)
        if sum(1 for c in st["calls"] if c["role"] == role and c["right"] is None and not c.get("void")) >= 3:
            continue
        x = st["staff"][role]
        hit = rng.random() < x["sharp"]
        make = {"numbers": _call_numbers, "money": _call_money}.get(role)
        c = make(s, st, rng, hit) if make else _call_growth(s, st, rng, hit, role)
        if not c:
            st["next"][role] = now + 6
            continue
        st["id"] += 1
        st["calls"].insert(0, {"id": st["id"], "role": role, "by": x["name"], "day": now, "season": _season(s), "right": None, **c})
        if st["id"] == 1:
            _popup(s, "first", f"{x['name']} makes a call", f"{c['title']}. {c['why']} Your people will say things like this all year, and you will see who gets it right.")


# ------------------------------------------------------------------ the desk
def _pool(s: Any, st: Dict[str, Any], role: str) -> List[Dict[str, Any]]:
    if role not in st["pool"]:
        rng = random.Random(f"{getattr(s, 'session_id', '')}|pool|{role}|{_season(s)}|{len(st['hired'])}")
        taken = {x["name"].split()[-1] for x in st["staff"].values()}
        st["pool"][role] = [_person(rng, role, taken) for _ in range(3)]
    return st["pool"][role]


def _fund(s: Any) -> Dict[str, Any]:
    from services.club_building import ensure

    return ensure(s)["clubs"][_uid(s)]


def _record(x: Dict[str, Any]) -> Dict[str, Any]:
    return {"name": x["name"], "style": x["style"], "right": x["right"], "of": x["right"] + x["wrong"], "before": x["before"]}


def payload(s: Any) -> Dict[str, Any]:
    st = state(s)
    now = _day(s)
    out = []
    for role, (title, watches, also) in ROLES.items():
        x = st["staff"][role]
        calls = [c for c in st["calls"] if c["role"] == role]
        show = lambda c: {**{k: c.get(k) for k in ("id", "title", "why", "when", "right", "result", "ovr", "club", "kind", "about", "way", "mine", "backed", "by")}, "void": bool(c.get("void")), "can_back": c["right"] is None and not c.get("void") and not c.get("backed") and now - c["day"] <= BACK_DAYS and c["season"] == _season(s), "back_days": BACK_DAYS - (now - c["day"])}  # noqa: E731
        wait = int(st["hired"].get(role) or -10**9) + HIRE_EVERY - now
        out.append({"role": role, "title": title, "watches": watches, "also": also, **_record(x), "since": x["since"], "open": [show(c) for c in calls if c["right"] is None and not c.get("void")],
                    "past": [show(c) for c in calls if c["right"] is not None or c.get("void")][-8:][::-1], "pool": [_record(y) for y in _pool(s, st, role)], "wait": max(0, wait)})
    o = st["offer"]
    return {"people": out, "fund": round(float(_fund(s)["fund"]), 1), "hire_cost": HIRE_COST, "keep_cost": KEEP_COST, "backed": st["backed"],
            "offer": {**o, "name": st["staff"][o["role"]]["name"], "title": ROLES[o["role"]][0], "days": max(1, o["until"] - now)} if o else None}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do, role = state(s), str(body.get("do") or ""), str(body.get("role") or "")
    c = _fund(s)
    if do == "back":
        x = next((y for y in st["calls"] if str(y["id"]) == str(body.get("id"))), None)
        if not x or x["right"] is not None or x.get("void") or x.get("backed") or _day(s) - x["day"] > BACK_DAYS:
            return {"ok": False, "message": "It is too late to back this one."}
        x["backed"] = True
        return {"ok": True, "message": f"You told the owner you agree with {x['by']}."}
    if do in ("keep", "goodbye"):
        if not st["offer"]:
            return {"ok": False, "message": "Nobody is trying to take your people."}
        if do == "goodbye":
            return {"ok": True, "message": _leave(s, st, st["offer"]["role"])}
        if c["fund"] < KEEP_COST:
            return {"ok": False, "message": f"You need ${KEEP_COST:.1f}M of facilities money. You have ${c['fund']:.1f}M."}
        c["fund"] = round(c["fund"] - KEEP_COST, 1)
        name = st["staff"][st["offer"]["role"]]["name"]
        st["offer"] = None
        return {"ok": True, "message": f"{name} stays."}
    if do == "hire" and role in ROLES:
        x = next((y for y in _pool(s, st, role) if y["name"] == str(body.get("name") or "")), None)
        if x is None:
            return {"ok": False, "message": "That person took another job."}
        if _day(s) < int(st["hired"].get(role) or -10**9) + HIRE_EVERY:
            return {"ok": False, "message": "You just changed this job. Give it time."}
        if c["fund"] < HIRE_COST:
            return {"ok": False, "message": f"You need ${HIRE_COST:.1f}M of facilities money. You have ${c['fund']:.1f}M."}
        c["fund"] = round(c["fund"] - HIRE_COST, 1)
        old = st["staff"][role]["name"]
        if st["offer"] and st["offer"]["role"] == role:
            st["offer"] = None
        st["pool"][role].remove(x)
        st["staff"][role] = {**x, "since": _season(s)}
        st["hired"][role] = _day(s)
        _stamp(s)
        return {"ok": True, "message": f"{x['name']} replaces {old}."}
    return {"ok": False, "message": "Unknown step."}
