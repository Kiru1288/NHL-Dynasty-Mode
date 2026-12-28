"""Box office: the GM sets the ticket price and picks special nights.

Demand is worth more or fewer than the building's seats. It comes from the club's own attendance rate, fan mood, the visitor
and the day of the week; a higher price lowers it. Money is counted against the normal price with no nights: one dollar in
three of the difference goes to (or comes out of) the building fund. Dear tickets wear the fans down, cheap ones lift them,
and fan mood already moves the home edge. Clubs you visit hold loud nights too, by the same rule.

State: ``session.box_office`` {"for", "season", "price", "seen", "nights": [..], "rival": {club: [days]}, "extra", "fund", "log"}.
"""
from __future__ import annotations

import datetime as _dt
import logging
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

FAIR = {"large": 135.0, "medium": 105.0, "small": 85.0}
ELASTIC = 1.25
SHARE = 1 / 3
MAX_NIGHTS, SAME, NOTICE, APART = 8, 2, 5, 6
EDGE = 0.12           # goals to the home side on a loud night: about two wins in a hundred games
LOW, HIGH = 0.6, 1.6
NIGHTS = {
    "star": {"name": "Bobblehead night", "cost": 0.30, "shop": 26.0, "draw": 1.12, "gate": 1.0, "fans": 1.5, "line": "One of your players on a bobblehead. He loves it. A bigger star sells more."},
    "legend": {"name": "Throwback night", "cost": 0.20, "shop": 17.0, "draw": 1.12, "gate": 1.0, "fans": 2.0, "line": "Old sweaters and old heroes. A safe way to fill seats."},
    "kids": {"name": "Kids' night", "cost": 0.10, "shop": 6.0, "draw": 1.35, "gate": 0.55, "fans": 4.0, "line": "Tickets at about half price. You lose money and win the most fans."},
    "loud": {"name": "Loud night", "cost": 0.40, "shop": 10.0, "draw": 1.08, "gate": 1.0, "fans": 1.0, "line": "Everyone in white, a towel on every seat. Your chance to win goes up about 2 points."},
}


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _cur(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _open(s: Any) -> bool:
    return str(getattr(s, "phase", "")) in ("regular", "preseason")


def _index(s: Any) -> float:
    try:
        from services.league_operations import _cap_index

        return max(0.5, float(_cap_index(s) or 1.0))
    except Exception:
        return 1.0


def _home_games(s: Any, tid: str) -> List[Any]:
    return sorted((g for g in getattr(s, "schedule", None) or [] if str(g.home_id) == tid and not getattr(g, "is_playoff", False)), key=lambda g: int(g.day))


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "box_office", None)
    if not isinstance(st, dict):
        st = s.box_office = {"for": "", "season": 0, "price": 1.0}
    if st["for"] != _uid(s) or st["season"] != _season(s):
        keep = st["price"] if st["for"] == _uid(s) else 1.0
        st.clear()
        # A save that switches this on in mid-season starts counting today.
        st.update({"for": _uid(s), "season": _season(s), "price": keep, "seen": _cur(s) - 1, "nights": [], "rival": _rival_nights(s), "extra": 0.0, "fund": 0.0, "log": [], "gate": 0.0, "full": []})
    return st


def _rival_nights(s: Any) -> Dict[str, List[int]]:
    """Every other club keeps its two loud nights for the best visitors."""
    from app.sim_engine.league.game_rules import team_fan_confidence

    me, out, by, T = _uid(s), {}, {}, _teams(s)
    for g in getattr(s, "schedule", None) or []:
        if not getattr(g, "is_playoff", False):
            by.setdefault(str(g.home_id), []).append(g)
    pull = {t: team_fan_confidence(x) for t, x in T.items()}
    for tid, games in by.items():
        if tid != me:
            rng = random.Random(f"{getattr(s, 'session_id', '')}|loud|{tid}|{_season(s)}")
            games.sort(key=lambda g: -(pull.get(str(g.away_id), 50.0) + rng.random() * 40))
            out[tid] = sorted(int(g.day) for g in games[:SAME])
    return out


def night_edge(s: Any, home_id: Any, day: int) -> float:
    """Extra home goals tonight (asked once per game by the simulation)."""
    st = getattr(s, "box_office", None)
    if not isinstance(st, dict) or st.get("season") != _season(s):
        return 0.0
    if str(home_id) == st["for"]:
        return EDGE if any(n["day"] == int(day) and n["kind"] == "loud" for n in st["nights"]) else 0.0
    return EDGE if int(day) in (st["rival"].get(str(home_id)) or ()) else 0.0


# ------------------------------------------------------------------ demand and money
def _club(s: Any) -> Dict[str, Any]:
    from services.league_operations import calculate_team_revenue

    me = _uid(s)
    r = calculate_team_revenue(s, _teams(s)[me], me, annual=True)
    fans = float(r.get("fan_sentiment") or 55.0)
    seats = 18500
    try:
        from services.legacy_hall import arena_report  # noqa: F401  (the club's own building, when it has one)

        ident = (getattr(s, "legacy", None) or {}).get("identity", {}).get(me) or {}
        seats = int((ident.get("arena") or {}).get("capacity") or seats)
    except Exception:
        _log.debug("standard building size", exc_info=True)
    return {"want": float(r.get("attendance_rate") or 0.85) + max(0.0, fans - 60.0) * 0.006, "fans": fans, "seats": seats, "fair": round(FAIR.get(str(r.get("market_tier_key")), 105.0) * _index(s))}


def _pull(s: Any, g: Any) -> float:
    """What the visitor and the day do to demand."""
    ce, T = _ce(), _teams(s)
    away = T.get(str(g.away_id))
    top = max((ce._player_ovr(p) for p in getattr(away, "roster", None) or []), default=85.0)
    m = 1.0 + max(-0.05, min(0.12, (top - 90.0) * 0.015))
    d = _date(s, int(g.day))
    if d is not None:
        m *= 1.06 if d.weekday() in (4, 5) else 0.96 if d.weekday() in (0, 1) else 1.0
    a, b = (s.standings.records.get(x) for x in (str(g.home_id), str(g.away_id))) if getattr(s, "standings", None) else (None, None)
    if a and b and a.division == b.division:
        m *= 1.03
    from services import bad_blood, last_dance

    return m * bad_blood.draw(s, g) * last_dance.draw(s, g)


def _date(s: Any, day: int) -> Optional[_dt.date]:
    try:
        from services.franchise_sim import _calendar_iso_for_day

        return _dt.date.fromisoformat(str(_calendar_iso_for_day(s, day))[:10])
    except Exception:
        return None


def _star(s: Any, pid: str) -> float:
    ce = _ce()
    p = next((p for p in getattr(_teams(s)[_uid(s)], "roster", None) or [] if str(p.id) == str(pid)), None)
    return max(0.0, min(0.18, (ce._player_ovr(p) - 78.0) * 0.012)) if p is not None else 0.0


def _night(s: Any, c: Dict[str, Any], pull: float, price: float, kind: str = "", pid: str = "") -> Dict[str, float]:
    n = NIGHTS.get(kind)
    draw = pull * (n["draw"] if n else 1.0) + (_star(s, pid) if kind == "star" else 0.0)
    paid = price * (n["gate"] if n else 1.0)
    fill = max(0.30, min(1.0, c["want"] * draw * paid ** -ELASTIC)) if kind == "kids" else max(0.30, min(1.0, c["want"] * draw * price ** -ELASTIC))
    base = max(0.30, min(1.0, c["want"] * pull)) * c["seats"] * c["fair"] / 1e6
    gate = fill * c["seats"] * c["fair"] * paid / 1e6
    if n:                                            # what fans buy that night, less what it costs to put on
        gate += (n["shop"] * (1.0 + (4 * _star(s, pid) if kind == "star" else 0.0)) * fill * c["seats"] / 1e6 - n["cost"]) * _index(s)
    return {"fill": fill, "gate": gate, "extra": gate - base}


def _mood(price: float) -> float:
    """Fan points per home game at this price."""
    return -(price - 1.0) * 2.5


# ------------------------------------------------------------------ once a day (or once per stop in a fast sim)
def tick(s: Any) -> None:
    me = _uid(s)
    if me not in _teams(s) or not _open(s):
        return
    st = state(s)
    day = _cur(s)
    # An injured or traded man loses his night to another star; a night never just disappears.
    for n in st["nights"]:
        if n["kind"] == "star" and n["day"] >= day and not any(str(p.id) == n.get("pid") for p in _teams(s)[me].roster):
            star = max(_teams(s)[me].roster, key=_ce()._player_ovr, default=None)
            if star is not None:
                n["pid"], n["who"] = str(star.id), _ce()._player_name(star)
    done = [g for g in _home_games(s, me) if st["seen"] < int(g.day) < day]
    st["seen"] = max(st["seen"], day - 1)
    if not done:
        return
    c, mood = _club(s), 0.0
    T = _teams(s)
    for g in done:
        n = next((x for x in st["nights"] if x["day"] == int(g.day)), None)
        r = _night(s, c, _pull(s, g), st["price"], n["kind"] if n else "", (n or {}).get("pid", ""))
        mood += _mood(st["price"])
        st["extra"], st["gate"] = st["extra"] + r["extra"], st["gate"] + r["gate"]
        st["full"] = (st["full"] + [round(r["fill"], 3)])[-41:]
        if n:
            mood += NIGHTS[n["kind"]]["fans"]
            st["log"] = ([{"day": int(g.day), "name": NIGHTS[n["kind"]]["name"], "who": n.get("who", ""), "foe": T[str(g.away_id)].name, "fill": round(100 * r["fill"]), "extra": round(r["extra"], 2)}] + st["log"])[:12]
            if n["kind"] == "star":
                p = next((p for p in T[me].roster if str(p.id) == n.get("pid")), None)
                ps = getattr(p, "psych", None)
                if ps is not None:
                    ps.morale = max(0.05, min(1.0, float(getattr(ps, "morale", 0.6) or 0.6) + 0.10))
    _pay(s, st)
    if abs(mood) >= 0.05:
        try:
            from services.gm_powers import _effects

            _effects(s, me, "", {"fan_confidence": round(mood, 2)})
        except Exception:
            _log.debug("fan mood not moved", exc_info=True)


def _pay(s: Any, st: Dict[str, Any]) -> None:
    """The building fund's third of the difference, never below an empty fund."""
    from services import club_building as cb

    due = (st["extra"] - st.get("paid", 0.0)) * SHARE
    c = cb.ensure(s)["clubs"].get(st["for"])
    if c is None or abs(due) < 0.05:
        return
    due, st["paid"] = max(due, -c["fund"]), st["extra"]      # an empty fund owes nothing later
    c["fund"] = round(c["fund"] + due, 2)
    st["fund"] = round(st["fund"] + due, 3)


# ------------------------------------------------------------------ desk
def _can(s: Any, st: Dict[str, Any], day: int, kind: str) -> str:
    if len(st["nights"]) >= MAX_NIGHTS:
        return f"You have used all {MAX_NIGHTS} nights this season"
    if sum(n["kind"] == kind for n in st["nights"]) >= SAME:
        return "Twice a season at most"
    if day < _cur(s) + NOTICE:
        return f"Needs {NOTICE} days' notice"
    if any(abs(n["day"] - day) < APART for n in st["nights"]):
        return "Too close to another special night"
    return ""


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    if not _open(s):
        raise ValueError("The box office opens in the preseason.")
    st, do = state(s), str(body.get("do") or "")
    if do == "price":
        c = _club(s)
        st["price"] = max(LOW, min(HIGH, float(body.get("price") or c["fair"]) / c["fair"]))
        return {"ok": True, "message": f"Tickets now cost ${round(st['price'] * c['fair'])} on average."}
    day = int(body.get("day") or 0)
    if do == "cancel":
        if day < _cur(s) + 1:
            raise ValueError("That night has already started.")
        st["nights"] = [n for n in st["nights"] if n["day"] != day]
        return {"ok": True, "message": "Special night cancelled."}
    kind = str(body.get("kind") or "")
    g = next((g for g in _home_games(s, _uid(s)) if int(g.day) == day), None)
    if do != "book" or kind not in NIGHTS or g is None:
        raise ValueError("Pick a home game first.")
    why = _can(s, st, day, kind)
    if why:
        raise ValueError(why + ".")
    n = {"day": day, "kind": kind}
    if kind == "star":
        p = next((p for p in _teams(s)[_uid(s)].roster if str(p.id) == str(body.get("player_id") or "")), None)
        if p is None:
            raise ValueError("Pick a player for the bobblehead.")
        n.update(pid=str(p.id), who=_ce()._player_name(p))
    st["nights"] = sorted(st["nights"] + [n], key=lambda x: x["day"])
    return {"ok": True, "message": f"{NIGHTS[kind]['name']} booked against the {_teams(s)[str(g.away_id)].name}."}


def payload(s: Any) -> Dict[str, Any]:
    me, T = _uid(s), _teams(s)
    if not _open(s):
        return {"open": False}
    from services.trade_trees import _face

    ce, st, c, cur = _ce(), state(s), _club(s), _cur(s)
    games = [g for g in _home_games(s, me) if int(g.day) >= cur]
    pulls = {int(g.day): _pull(s, g) for g in games}
    avg = sum(pulls.values()) / len(pulls) if pulls else 1.0
    steps: List[Dict[str, Any]] = []
    lo, hi = round(c["fair"] * LOW / 5) * 5, round(c["fair"] * HIGH / 5) * 5
    for d in range(lo, hi + 1, 5):
        rows = [_night(s, c, p, d / c["fair"]) for p in pulls.values()] or [_night(s, c, 1.0, d / c["fair"])]
        steps.append({"price": d, "fill": round(100 * sum(r["fill"] for r in rows) / len(rows)), "gate": round(sum(r["gate"] for r in rows) / len(rows), 2),
                      "extra": round(sum(r["extra"] for r in rows), 1), "mood": round(_mood(d / c["fair"]) * 1.9, 1)})
    stars = sorted(T[me].roster, key=ce._player_ovr, reverse=True)[:12]
    out = []
    for g in games[:14]:
        day = int(g.day)
        d, booked = _date(s, day), next((n for n in st["nights"] if n["day"] == day), None)
        plain = _night(s, c, pulls[day], st["price"])
        row = {"day": day, "date": d.strftime("%a, %b ") + str(d.day) if d else "", "foe": T[str(g.away_id)].name, "foe_id": str(g.away_id), "fill": round(100 * plain["fill"]),
               "draw": max(((round(ce._player_ovr(p)), ce._player_name(p)) for p in T[str(g.away_id)].roster), default=(0, ""))[1], "booked": None, "kinds": []}
        if booked:
            r = _night(s, c, pulls[day], st["price"], booked["kind"], booked.get("pid", ""))
            row["booked"] = {"kind": booked["kind"], "name": NIGHTS[booked["kind"]]["name"], "who": booked.get("who", ""), "fill": round(100 * r["fill"])}
        else:
            for k, n in NIGHTS.items():
                r = _night(s, c, pulls[day], st["price"], k, str(stars[0].id) if k == "star" and stars else "")
                row["kinds"].append({"kind": k, "name": n["name"], "line": n["line"], "fill": round(100 * r["fill"]), "extra": round(r["extra"] - plain["extra"], 2), "fans": n["fans"], "no": _can(s, st, day, k)})
        out.append(row)
    away = sorted((int(g.day), str(g.home_id)) for g in getattr(s, "schedule", None) or [] if str(g.away_id) == me and int(g.day) >= cur and int(g.day) in (st["rival"].get(str(g.home_id)) or ()))
    now = round(st["price"] * c["fair"])
    return {"open": True, "price": min((x["price"] for x in steps), key=lambda p: abs(p - now)), "fair": c["fair"], "seats": c["seats"], "fans": round(c["fans"]), "steps": steps, "games": out, "left": len(games), "nights_left": MAX_NIGHTS - len(st["nights"]), "max": MAX_NIGHTS,
            "extra": round(st["extra"], 1), "fund": round(st["fund"], 1), "full": round(100 * sum(st["full"]) / len(st["full"])) if st["full"] else None, "sold_out": sum(x >= 0.995 for x in st["full"]), "played": len(st["full"]), "log": [{**x, "date": _nice(s, x["day"])} for x in st["log"]],
            "stars": [{"id": str(p.id), "name": ce._player_name(p), "ovr": round(ce._player_ovr(p)), "pos": ce._player_pos(p), "face": _face(p)} for p in stars],
            "against": [{"date": _nice(s, d), "club": T[t].name} for d, t in away[:4]], "visitors": round(100 * avg - 100)}


def _nice(s: Any, day: int) -> str:
    d = _date(s, day)
    return f"{d.strftime('%b')} {d.day}" if d else ""
