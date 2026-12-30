"""Five more GM jobs, each on its own screen. Same shape as gm_desks.py, which registers them.

ladder   AHL lines          who comes up first when somebody is hurt
thirds   Franchise Identity which home nights you wear the third jersey
stops    Franchise Command  your own reasons for the sim to stop
visits   Europe             fly out and win a player over before he can sign
fit      Trade Desk         what a player would change on your club
pairs    Team chemistry     who practises together until they know each other
versus   Stats Central      two players, line by line
four     Legacy Hall        the four faces of your club, and whether the fans agree
calls    Trade Desk         every offer you made and what came of it
shop     Team Needs         who around the league would fix your weakest spot, and who he is worth
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from services import gm_desks as d

_log = logging.getLogger(__name__)

THIRDS_MAX, SHIRT = 15, 0.22               # $M of sweaters sold on a fresh night in an average market
VISIT_GAP, VISIT_MAX, VISIT_OFF = 21, 3, 0.04
RULES = {
    "slide": ("You lose three in a row", "The third loss stops the sim."),
    "run": ("You win five in a row", "Time to look at the standings."),
    "star": ("One of your best five is hurt", "Any injury to your five highest rated."),
    "spot": ("You move in or out of a playoff place", "Checked from game 20."),
    "mark": ("One of your players hits a round number", "20 goals, 50 points, 30 wins and so on."),
    "month": ("A new month starts", "A quick look at where you are."),
}


def _keep(s: Any) -> Dict[str, Any]:
    """What survives the summer: the call-up order and the stop rules."""
    k = getattr(s, "gm_standing_orders", None)
    if not isinstance(k, dict) or k.get("for") != d._uid(s):
        k = s.gm_standing_orders = {"for": d._uid(s), "ladder": {}, "stops": {}}
    return k


# ------------------------------------------------------------------ ladder
def _farm(s: Any, bucket: str) -> List[Any]:
    from services.roster_transactions import recall_candidates

    return [p for _, p in recall_candidates(d._me(s), bucket)]


def _ladder(s: Any) -> Dict[str, Any]:
    from services.lineup_integrity import is_injured, position_bucket

    k = _keep(s)["ladder"]
    team = d._me(s)
    farm = {str(p.id): p for a in ("ahl_roster", "echl_roster") for p in getattr(team, a, None) or []}
    out = []
    for b, name in (("F", "Forwards"), ("D", "Defence"), ("G", "Goalies")):
        k[b] = [i for i in k.get(b) or [] if i in farm and position_bucket(farm[i]) == b]
        ready = _farm(s, b)
        out.append({"key": b, "name": name, "order": [d._row(farm[i], hurt=is_injured(farm[i])) for i in k[b]], "rest": [d._row(p) for p in ready if str(p.id) not in k[b]][:12]})
    return {"open": True, "groups": out}


def _ladder_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    k, g, pid, do = _keep(s)["ladder"], str(b.get("group") or ""), str(b.get("player_id") or ""), str(b.get("do") or "")
    if g not in ("F", "D", "G"):
        raise ValueError("Pick a position.")
    row = k.setdefault(g, [])
    if do == "add":
        if pid not in [str(p.id) for p in _farm(s, g)]:
            raise ValueError("He can't come up right now.")
        if pid not in row:
            if len(row) >= 6:
                raise ValueError("Six names are enough.")
            row.append(pid)
    elif pid in row:
        i = row.index(pid)
        if do == "drop":
            row.pop(i)
        elif do == "up" and i:
            row[i - 1], row[i] = row[i], row[i - 1]
    return {"message": ""}


def next_up(s: Any, team: Any, bucket: str) -> Dict[str, Any]:
    """Asked by roster_transactions.cover_injury before it bothers the GM: bring up the first man on the list who can come."""
    k = getattr(s, "gm_standing_orders", None)
    if not isinstance(k, dict) or k.get("for") != d._uid(s) or team is not d._me(s):
        return {}
    from services.roster_transactions import recall

    for pid in (k.get("ladder") or {}).get(bucket) or []:
        res = recall(s, team, bucket, player_id=pid)
        if res.get("ok"):
            return res
    return {}


# ------------------------------------------------------------------ thirds
def _alternate(s: Any) -> Optional[Dict[str, Any]]:
    from services.legacy_hall import current_identity

    return (current_identity(s, d._uid(s)).get("uniforms") or {}).get("alternate")


def _t(s: Any) -> Dict[str, Any]:
    return d._st(s).setdefault("thirds", {"days": [], "log": [], "worn": 0, "sold": 0.0, "seen": d._cur(s) - 1})


def _sales(s: Any, g: Any, worn: int, club: Optional[Dict[str, Any]] = None) -> float:
    """$M on the night. Every night after the sixth sells a bit less: the novelty goes."""
    from services import box_office as bo

    try:
        club, pull = club or bo._club(s), bo._pull(s, g)
        size = min(1.0, club["want"] * pull) * club["seats"] / 18500.0 * bo._index(s) * club["fair"] / 105.0 * pull
    except Exception:
        size = 0.9
    return SHIRT * size * 0.86 ** max(0, worn - 6)


def _thirds(s: Any) -> Dict[str, Any]:
    if d._phase(s) not in ("preseason", "regular"):
        return {"open": False, "why": "Pick your nights once the schedule is out."}
    alt, t, T = _alternate(s), _t(s), d._teams(s)
    home = [g for g in d._ahead(s) if str(g.home_id) == d._uid(s)]
    n = t["worn"] + len(t["days"])
    from services import box_office as bo

    club = bo._club(s)
    rows = [{"day": int(g.day), "date": d._nice(s, g.day), "foe": T[str(g.away_id)].name, "abbr": getattr(T[str(g.away_id)], "abbreviation", ""), "on": int(g.day) in t["days"], "sells": round(_sales(s, g, n + 1, club), 2)} for g in home]
    return {"open": True, "ready": bool(alt), "games": rows, "max": THIRDS_MAX, "used": n, "worn": t["worn"], "sold": round(t["sold"], 2), "log": t["log"][:6]}


def _thirds_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    t, day = _t(s), int(b.get("day") or -1)
    if not _alternate(s):
        raise ValueError("Design a third jersey first.")
    if day in t["days"]:
        t["days"].remove(day)
        return {"message": ""}
    if t["worn"] + len(t["days"]) >= THIRDS_MAX:
        raise ValueError(f"The league allows {THIRDS_MAX} nights a season.")
    if not any(int(g.day) == day and str(g.home_id) == d._uid(s) for g in d._ahead(s)):
        raise ValueError("Pick a home game that has not been played.")
    t["days"].append(day)
    return {"message": ""}


def _thirds_tick(s: Any) -> None:
    t = (getattr(s, "gm_desks", None) or {}).get("thirds")
    due = [x for x in (t or {}).get("days") or [] if x < d._cur(s)]
    if not due:
        return
    from services import club_building as cb

    for x in sorted(due):
        t["days"].remove(x)
        g = next((g for g in getattr(s, "schedule", None) or [] if int(g.day) == x and str(g.home_id) == d._uid(s)), None)
        if g is None:
            continue
        t["worn"] += 1
        got = _sales(s, g, t["worn"])
        t["sold"] += got
        t["log"].insert(0, {"date": d._nice(s, x), "foe": d._teams(s)[str(g.away_id)].name, "sold": round(got, 2)})
        c = cb.ensure(s)["clubs"].get(d._uid(s))
        if c:
            c["fund"] = round(c["fund"] + got / 3.0, 2)
    del t["log"][12:]


def third_tonight(s: Any, home_id: Any, day: Any) -> bool:
    """Read by the live game: does the user's club wear the third jersey at home today?"""
    t = (getattr(s, "gm_desks", None) or {}).get("thirds") if str(home_id) == d._uid(s) else None
    return bool(t and int(day) in t["days"] and _alternate(s))


# ------------------------------------------------------------------ stops
def _stops(s: Any) -> Dict[str, Any]:
    on = _keep(s)["stops"]
    return {"open": True, "rules": [{"key": k, "name": a, "text": b, "on": bool(on.get(k))} for k, (a, b) in RULES.items()], "last": getattr(s, "_gm_stop_line", "")}


def _facts(s: Any) -> Dict[str, Any]:
    """Where things stand now; a rule fires on the change between two days."""
    me, ce = d._uid(s), d._ce()
    rec = (s.standings.records or {}).get(me) if getattr(s, "standings", None) else None
    form = ""
    for g in reversed(getattr(s, "game_results", None) or []):
        if me in (str(g.get("home_id")), str(g.get("away_id"))):
            won = (int(g.get("home_goals") or 0) > int(g.get("away_goals") or 0)) == (str(g.get("home_id")) == me)
            form += "W" if won else "L"
            if len(form) >= 5:
                break
    top = sorted(d._me(s).roster, key=ce._player_ovr, reverse=True)[:5]
    marks = {}
    for p in d._me(s).roster:
        l = d._stats(s).get(str(p.id)) or {}
        for k in ("w", "so") if ce._player_pos(p) == "G" else ("g", "a", "pts"):
            hit = max((m for m in d._MARKS[k] if m <= int(l.get(k) or 0)), default=0)
            if hit:
                marks[f"{p.id}:{k}"] = hit
    gp = int(getattr(rec, "gp", 0) or 0) if rec is not None else 0
    spot = None
    if _keep(s)["stops"].get("spot") and gp >= 20:
        spot = bool(((s.standings.playoff_status_map() or {}).get(me) or {}).get("is_playoff_team"))
    return {"games": gp, "form": form, "hurt": [str(p.id) for p in top if d._hurt(s, p)], "top": {str(p.id): d._name(p) for p in top}, "marks": marks, "spot": spot, "month": d._iso(s, d._cur(s))[:7]}


def stop_now(s: Any) -> str:
    """Asked after every simulated day. A sentence when one of the GM's own rules says stop, else ""."""
    if d._phase(s) != "regular" or not any(_keep(s)["stops"].values()):
        return ""
    on, was, now = _keep(s)["stops"], getattr(s, "_gm_stop_seen", None), _facts(s)
    s._gm_stop_seen = {**now, "season": d._season(s)}
    if not isinstance(was, dict) or was.get("season") != d._season(s):
        return ""
    line, played = "", now["games"] > was["games"]
    if on.get("star"):
        new = [i for i in now["hurt"] if i not in was["hurt"]]
        if new:
            line = f"{now['top'][new[0]]} is hurt"
    if not line and on.get("slide") and played and now["form"][:3] == "LLL" and was["form"][:3] != "LLL":
        line = "You have lost three in a row"
    if not line and on.get("run") and played and now["form"][:5] == "WWWWW" and was["form"][:5] != "WWWWW":
        line = "You have won five in a row"
    if not line and on.get("spot") and now["spot"] is not None and was["spot"] is not None and now["spot"] != was["spot"]:
        line = "You moved into a playoff place" if now["spot"] else "You dropped out of the playoff places"
    if not line and on.get("mark"):
        for k, v in now["marks"].items():
            if v > was["marks"].get(k, 0):
                pid, what = k.rsplit(":", 1)
                p = next((p for p in d._me(s).roster if str(p.id) == pid), None)
                if p is not None and pid in {x.rsplit(":", 1)[0] for x in was["marks"]} | set(was["top"]) or p is not None and v == d._MARKS[what][0]:
                    line = f"{d._name(p)} has {v} {d._WORD[what]}"
                    break
    if not line and on.get("month") and now["month"] != was["month"]:
        line = "A new month starts"
    if line:
        s._gm_stop_line = f"{d._nice(s, d._cur(s))}: {line}"
    return line


def _stops_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    k = str(b.get("key") or "")
    if k not in RULES:
        raise ValueError("Pick a rule.")
    on = _keep(s)["stops"]
    on[k] = not on.get(k)
    s._gm_stop_seen = {**_facts(s), "season": d._season(s)} if d._phase(s) == "regular" else None
    return {"message": ""}


# ------------------------------------------------------------------ visits
def _v(s: Any) -> Dict[str, Any]:
    k = _keep(s)
    return k.setdefault("visits", {"last": None, "men": {}})


def _abs_day(s: Any) -> int:
    return d._season(s) * 1000 + d._cur(s)


def _europeans(s: Any) -> Dict[str, Any]:
    from services.euro_leagues import _pool

    return {str(p.id): p for p in _pool(s) if getattr(p, "_euro_club", None)}


def _wait(s: Any, v: Dict[str, Any]) -> int:
    return 0 if v["last"] is None else max(0, VISIT_GAP - (_abs_day(s) - v["last"])) if _abs_day(s) - v["last"] < 300 else 0


def _visits(s: Any) -> Dict[str, Any]:
    from services.euro_leagues import _pot, club_label, signability

    v, E, ce = _v(s), _europeans(s), d._ce()

    def row(p: Any) -> Dict[str, Any]:
        m = v["men"].get(str(p.id)) or {}
        n = int(m.get("n") or 0)
        ok, why = signability(s, p)
        return d._row(p, club=club_label(p._euro_club), n=n, off=round(100 * VISIT_OFF * n), signable=bool(ok), why=why, ceiling=round(_pot(p)) if n else None)

    for pid in [i for i in v["men"] if i not in E]:
        v["men"].pop(pid)
    top = sorted(E.values(), key=lambda p: (-(ce._player_ovr(p) + max(0, 27 - d._row(p)["age"]) * 0.6)))[:24]
    return {"open": True, "wait": _wait(s, v), "gap": VISIT_GAP, "max": VISIT_MAX, "off": round(100 * VISIT_OFF), "mine": [row(E[i]) for i in v["men"]], "pool": [row(p) for p in top if str(p.id) not in v["men"]]}


def _visits_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    from services.euro_leagues import _pot, club_label

    v, p = _v(s), _europeans(s).get(str(b.get("player_id") or ""))
    if p is None:
        raise ValueError("He is not playing in Europe any more.")
    if _wait(s, v):
        raise ValueError(f"You were away not long ago. Next trip in {_wait(s, v)} days.")
    m = v["men"].setdefault(str(p.id), {"n": 0})
    if m["n"] >= VISIT_MAX:
        raise ValueError("He knows what you think of him. Now sign him.")
    m["n"] += 1
    v["last"] = _abs_day(s)
    p._courted = {**(getattr(p, "_courted", None) or {}), d._uid(s): m["n"]}
    how = {1: "He liked that you came yourself.", 2: "He asked about houses and schools.", 3: "He would rather come to you than to anybody."}[m["n"]]
    return {"message": f"Dinner with {d._name(p)} of {club_label(p._euro_club)}. {how} Your scouts put his ceiling at {round(_pot(p))}."}


def courted(player: Any, team: Any) -> int:
    return int((getattr(player, "_courted", None) or {}).get(str(getattr(team, "team_id", getattr(team, "id", "")) or ""), 0))


def ask_multiplier(player: Any, team: Any) -> float:
    return 1.0 - VISIT_OFF * courted(player, team)


def pull(player: Any, team: Any) -> tuple:
    n = courted(player, team)
    return ("Your GM flew out to see him", 3.0 * n) if n else ("", 0.0)


# ------------------------------------------------------------------ fit
_SIZE = {"F": 12, "D": 6, "G": 1}


def _bucket(p: Any) -> str:
    from services.lineup_integrity import position_bucket

    return position_bucket(p)


def _strength(men: List[Any], b: str, plus: Any = None) -> float:
    o = sorted([d._ce()._player_ovr(p) for p in men if _bucket(p) == b] + ([d._ce()._player_ovr(plus)] if plus is not None else []), reverse=True)[:_SIZE[b]]
    w = [1.0 - 0.055 * i for i in range(len(o))]
    return sum(a * c for a, c in zip(o, w)) / max(0.01, sum(w))


def _fit(s: Any, pid: str = "") -> Dict[str, Any]:
    ce, T, me = d._ce(), d._teams(s), d._uid(s)
    clubs = [{"id": tid, "name": t.name, "abbr": getattr(t, "abbreviation", ""), "players": [{"id": str(p.id), "name": ce._player_name(p), "pos": ce._player_pos(p), "ovr": round(ce._player_ovr(p))} for p in sorted(t.roster, key=ce._player_ovr, reverse=True)]} for tid, t in sorted(T.items(), key=lambda x: x[1].name) if tid != me]
    out: Dict[str, Any] = {"open": True, "clubs": clubs, "result": None}
    if not pid:
        return out
    club, p = next(((t, p) for tid, t in T.items() if tid != me for p in t.roster if str(p.id) == pid), (None, None))
    if p is None:
        raise ValueError("Pick a player from another club.")
    b, mine = _bucket(p), T[me].roster
    word = {"F": "forwards", "D": "defence", "G": "goalies"}[b]
    before, after = _strength(mine, b), _strength(mine, b, p)
    others = [_strength(t.roster, b) for tid, t in T.items() if tid != me]
    place = lambda v: 1 + sum(o > v for o in others)  # noqa: E731
    same = sorted([q for q in mine if _bucket(q) == b] + [p], key=ce._player_ovr, reverse=True)
    i = same.index(p)
    spot = ["First line", "Second line", "Third line", "Fourth line"][min(3, i // 3)] if b == "F" else ["First pair", "Second pair", "Third pair"][min(2, i // 2)] if b == "D" else ("Starter" if i == 0 else "Backup")
    if i >= {"F": 12, "D": 6, "G": 2}[b]:
        spot = "Extra"
    pos = ce._player_pos(p)
    exact = sorted([q for q in mine if ce._player_pos(q) == pos] + [p], key=ce._player_ovr, reverse=True)
    snap = ce.get_team_cap_snapshot_full(T[me], s.sim.league, s.sim, season_year=d._season(s))
    c = getattr(p, "contract", None)
    get = (lambda k: c.get(k)) if isinstance(c, dict) else (lambda k: getattr(c, k, None))
    hit = float(get("cap_hit_m") or get("aav_m") or 0)
    room = float(snap.get("usable_cap_space_m") or 0)
    try:
        ask = float(ce.compute_player_demand(p, T[me], s.sim.league, context="re_sign").get("want_aav_m") or hit)
    except Exception:
        ask = hit
    l = d._stats(s).get(pid) or {}
    out["result"] = {**d._row(p), "club": club.name, "spot": spot, "pushed": ce._player_name(same[i + 1]) if i + 1 < len(same) and spot != "Extra" else "", "at_pos": exact.index(p) + 1, "pos_men": [ce._player_name(q) for q in exact if q is not p][:3], "word": word,
                     "from": place(before), "to": place(after), "hit": round(hit, 2), "years": int(get("years_remaining") or 0), "room": round(room, 2), "left": round(room - hit, 2), "ask": round(ask, 2),
                     "line": (f"{int(l.get('g') or 0)} goals, {int(l.get('a') or 0)} assists in {int(l.get('gp') or 0)} games" if b != "G" else f"{int(l.get('w') or 0)} wins in {int(l.get('gp') or 0)} games") if l.get("gp") else ""}
    return out


def _fit_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    return {"desk": _fit(s, str(b.get("player_id") or ""))}


# ------------------------------------------------------------------- pairs
PAIRS_MAX, PAIR_GAIN, PAIR_FULL = 2, 1.5, 90.0


def _chem() -> Any:
    from app.sim_engine.systems import chemistry

    return chemistry


def _know(a: Any, b: Any) -> float:
    return float((getattr(a, "chemistry_relationships", None) or {}).get(str(b.id), 50.0) or 0)


def _pairs_kept(s: Any) -> List[Dict[str, Any]]:
    return _keep(s).setdefault("pairs", [])


def _pairs(s: Any) -> Dict[str, Any]:
    men = {str(p.id): p for p in d._me(s).roster}
    now = [{"a": d._row(men[x["a"]]), "b": d._row(men[x["b"]]), "know": round(_know(men[x["a"]], men[x["b"]])), "start": round(x["start"]), "days": x["days"], "full": _know(men[x["a"]], men[x["b"]]) >= PAIR_FULL}
           for x in _pairs_kept(s) if x["a"] in men and x["b"] in men]
    rest = sorted((p for p in men.values() if _bucket(p) != "G"), key=d._ce()._player_ovr, reverse=True)
    know = {str(p.id): {str(q.id): round(_know(p, q)) for q in rest if q is not p} for p in rest}
    return {"open": True, "pairs": now, "max": PAIRS_MAX, "men": [{"id": str(p.id), "name": d._ce()._player_name(p), "pos": d._ce()._player_pos(p), "side": _bucket(p)} for p in rest], "know": know}


def _pairs_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    L = _pairs_kept(s)
    a, c = str(b.get("a") or ""), str(b.get("b") or "")
    if b.get("do") == "stop":
        L[:] = [x for x in L if {x["a"], x["b"]} != {a, c}]
        return {"message": "They go back to the full group."}
    p, q = d._mine(s, a), d._mine(s, c)
    if p is q or "G" in (_bucket(p), _bucket(q)):
        raise ValueError("Pick two different skaters.")
    if _bucket(p) != _bucket(q):
        raise ValueError("Forwards practise with forwards, defensemen with defensemen.")
    men = {str(x.id) for x in d._me(s).roster}
    L[:] = [x for x in L if x["a"] in men and x["b"] in men]
    if any({x["a"], x["b"]} & {a, c} for x in L):
        raise ValueError("One of them already has a practice partner.")
    if len(L) >= PAIRS_MAX:
        raise ValueError(f"Your coaches can run {PAIRS_MAX} pairs. Stop one first.")
    d._st(s)                                  # the daily tick only runs for a GM who uses these desks
    _keep(s)["pairs_day"] = [d._season(s), d._cur(s)]
    L.append({"a": a, "b": c, "start": _know(p, q), "days": 0})
    return {"message": f"{d._name(p)} and {d._name(q)} work together on every day without a game."}


def pairs_tick(s: Any, st: Dict[str, Any]) -> None:
    """Days without a game since the last look, for the pairs who are both here and healthy."""
    k, now, me = _keep(s), d._cur(s), d._uid(s)
    was, k["pairs_day"] = k.get("pairs_day"), [d._season(s), now]
    if not k.get("pairs") or not was or was[0] != d._season(s) or d._phase(s) not in ("regular", "preseason"):
        return
    busy = {int(g.day) for g in getattr(s, "schedule", None) or [] if me in (str(g.home_id), str(g.away_id))}
    n = min(30, len([x for x in range(int(was[1]), now) if x not in busy]))
    men, hurt = {str(p.id): p for p in d._me(s).roster}, getattr(s.sim, "_injury_sidelined", lambda p: False)
    for x in k["pairs"]:
        p, q = men.get(x["a"]), men.get(x["b"])
        if not n or p is None or q is None or hurt(p) or hurt(q):
            continue
        gain = min(n * PAIR_GAIN, max(0.0, PAIR_FULL - _know(p, q)))
        if gain > 0:
            x["days"] += n
            _chem()._bump_pair_familiarity(p, q, gain)
            _chem().bump_team_familiarity_version(d._me(s))


# -------------------------------------------------------------------- shop
SPOTS = {"C": ("Center", "F"), "LW": ("Left wing", "F"), "RW": ("Right wing", "F"), "D": ("Defense", "D"), "G": ("Goalie", "G")}
_DEEP = {"C": 3, "LW": 3, "RW": 3, "D": 6, "G": 1}


def _spot(p: Any) -> str:
    pos = str(d._ce()._player_pos(p)).upper()
    return "G" if _bucket(p) == "G" else "D" if _bucket(p) == "D" else pos if pos in SPOTS else "C"


def _worth(s: Any, p: Any, club: Any) -> float:
    from app.sim_engine.trades.trade_value import evaluate_player_asset_value as value

    try:
        r = value(p, club, d._me(s), s.sim.league)
        return float(r.get("trade_value") or r.get("total") or 0)
    except Exception:
        _log.debug("no trade value", exc_info=True)
        return 0.0


def _can_come(s: Any, p: Any, club: Any) -> bool:
    """No clause, no block: his club could trade him to you today."""
    from services.franchise_sim import _serialize_player_trade_block as block

    return block(p, source_team=club, acquiring_team=d._me(s), league=s.sim.league, session=s).get("can_trade_to_partner") is not False


def _shop(s: Any, spot: str = "") -> Dict[str, Any]:
    ce, T, me = d._ce(), d._teams(s), d._uid(s)
    ovr = ce._player_ovr

    def top(men: List[Any], k: str) -> float:
        o = sorted((ovr(p) for p in men if _spot(p) == k), reverse=True)[:_DEEP[k]]
        return sum(o) / _DEEP[k]

    rank = {}
    for k in SPOTS:
        mine = top(T[me].roster, k)
        rank[k] = 1 + sum(top(t.roster, k) > mine for tid, t in T.items() if tid != me)
    spot = spot if spot in SPOTS else max(rank, key=rank.get)
    mine = sorted((p for p in T[me].roster if _spot(p) == spot), key=ovr, reverse=True)[:_DEEP[spot]]
    floor = ovr(mine[-1]) if len(mine) == _DEEP[spot] else 0
    snap = ce.get_team_cap_snapshot_full(T[me], s.sim.league, s.sim, season_year=d._season(s))
    room = float(snap.get("usable_cap_space_m") or 0)
    own = sorted(((_worth(s, p, T[me]), p) for p in [*T[me].roster, *(getattr(T[me], "ahl_roster", None) or [])]), key=lambda x: x[0])
    rows = []
    for tid, t in T.items():
        for p in t.roster if tid != me else ():
            if _spot(p) != spot or ovr(p) < floor + 2:
                continue
            hit, years = ce._contract_cap_hit_m(p), ce._contract_years_remaining(p)
            if hit > room + 6:
                continue
            rows.append((ovr(p), hit, years, p, t))
    # The men his club would miss least come first: spare parts and deals that end this summer, not franchise players.
    def spare(x: tuple) -> float:
        better = sum(1 for q in x[4].roster if _spot(q) == spot and ovr(q) > x[0])
        return (x[0] - floor) * 0.6 + better * 2.5 + (3 if x[2] <= 1 else 0) - max(0.0, x[1] - room) * 1.5 - max(0.0, x[0] - 90) * 1.5
    out = []
    for o, hit, years, p, t in sorted(rows, key=spare, reverse=True):
        if len(out) == 8:
            break
        if not _can_come(s, p, t):
            continue
        v = _worth(s, p, t)
        like = min(own, key=lambda x: abs(x[0] - v))[1] if own and v > 0 else None
        near = like is not None and abs(_worth(s, like, T[me]) - v) <= max(3.0, v * 0.12)
        out.append({**d._row(p), "club": t.name, "team_id": str(t.team_id), "hit": round(hit, 2), "years": years, "fits": hit <= room, "short": round(max(0.0, hit - room), 2),
                    "like": d._name(like) if near else "", "above": bool(own and v > own[-1][0]), "better": round(o - floor) if floor else 0})
    return {"open": True, "spot": spot, "spots": [{"key": k, "name": n, "rank": rank[k]} for k, (n, _b) in SPOTS.items()], "men": out, "room": round(room, 2), "now": d._name(mine[-1]) if floor else ""}


def _shop_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    return {"desk": _shop(s, str(b.get("spot") or ""))}


# ----------------------------------------------------------------- versus
def _show(as_: str, v: Any) -> str:
    v = float(v or 0)
    if as_ == "%":
        return f"{v:.0f}%"
    if as_ == "s":
        return f"{v:.3f}".lstrip("0")
    if as_ == "t":
        return f"{int(v)}:{int(round((v % 1) * 60)) % 60:02d}"
    n = int(as_[-1]) if as_[-1:].isdigit() else 1
    return f"{v:+.{n}f}" if as_.startswith("+") else f"{v:.{n}f}"


def _versus(s: Any, a: str = "", b: str = "") -> Dict[str, Any]:
    from services.player_card import card

    ce, T, me = d._ce(), d._teams(s), d._uid(s)
    everyone = {str(p.id): (p, t) for t in T.values() for p in t.roster}
    if a not in everyone:
        a = str(max((p for p in T[me].roster if _bucket(p) != "G"), key=ce._player_ovr).id)
    p = everyone[a][0]
    goalie = _bucket(p) == "G"
    if b not in everyone or b == a:                       # the man most like him, on another club
        b = min((k for k, (q, t) in everyone.items() if str(t.team_id) != str(everyone[a][1].team_id) and _bucket(q) == _bucket(p)), key=lambda k: abs(ce._player_ovr(everyone[k][0]) - ce._player_ovr(p)))
    if (_bucket(everyone[b][0]) == "G") != goalie:
        raise ValueError("Compare a goalie with a goalie and a skater with a skater.")
    st, men, num = d._stats(s), [], []
    for k in (a, b):
        q, t = everyone[k]
        view = (card(s, k).get("views") or {}).get("now") or {}
        l = st.get(k) or {}
        line = f"{int(l.get('w') or 0)} wins in {int(l.get('gp') or 0)} games" if goalie else f"{int(l.get('g') or 0)} goals, {int(l.get('a') or 0)} assists in {int(l.get('gp') or 0)} games"
        men.append({**d._row(q), "club": t.name, "hit": round(ce._contract_cap_hit_m(q), 2), "years": ce._contract_years_remaining(q), "line": line, "wins": view.get("wins"), "worth": view.get("worth")})
        num.append({n["key"]: n for n in view.get("numbers") or []})
    rows = [{"key": k, "label": str(x["label"]).replace("-", " "), "a": _show(x["as"], x["value"]), "b": _show(y["as"], y["value"]), "pa": x["pct"], "pb": y["pct"], "flat": bool(x.get("flat"))}
            for k, x in num[0].items() if (y := num[1].get(k)) and x.get("pct") is not None and y.get("pct") is not None]
    for r in rows:                                          # the same number on the screen is a tie
        r["win"] = "" if r["flat"] or r["a"] == r["b"] or r["pa"] == r["pb"] else "a" if r["pa"] > r["pb"] else "b"
    real = [r for r in rows if not r["flat"]]
    clubs = [{"id": tid, "name": t.name, "players": [{"id": str(q.id), "name": ce._player_name(q), "pos": ce._player_pos(q)} for q in sorted(t.roster, key=ce._player_ovr, reverse=True)]} for tid, t in sorted(T.items(), key=lambda x: x[1].name)]
    return {"open": True, "clubs": clubs, "a": men[0], "b": men[1], "at": [str(everyone[a][1].team_id), str(everyone[b][1].team_id)], "rows": rows, "of": len(real), "wins": [sum(r["win"] == k for r in real) for k in "ab"]}


def _versus_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    return {"desk": _versus(s, str(b.get("a") or ""), str(b.get("b") or ""))}


# ------------------------------------------------------------------ calls
CALLS_MAX = 40


def _side(s: Any, assets: Any) -> List[str]:
    ce, out = d._ce(), []
    by = {str(p.id): p for t in d._teams(s).values() for a in ("roster", "ahl_roster", "echl_roster", "prospects") for p in getattr(t, a, None) or []}
    for x in assets or []:
        if not isinstance(x, dict):
            continue
        if str(x.get("type") or "").lower() == "pick":
            rd = int(x.get("round") or 0)
            out.append(f"{x.get('year')} {({1: '1st', 2: '2nd', 3: '3rd'}.get(rd) or f'{rd}th')}-round pick")
        else:
            p = by.get(str(x.get("id") or x.get("player_id") or ""))
            out.append(ce._player_name(p) if p is not None else str(x.get("name") or "A player"))
    return out


def _why(r: str) -> str:
    """The evaluator's reason, the way their GM would say it on the phone."""
    import re

    r = re.sub(r"^[^:]{2,30}: ", "", r)
    if "net value" in r or "valuation threshold" in r:
        return "You asked for more than you gave."
    if "usable cap space" in r:
        return "It does not fit under their cap."
    return r if r.endswith((".", "!", "?")) or not r else r + "."


def note_offer(s: Any, assets: Any, verdict: Any = None, done: bool = False) -> None:
    """Every offer you put to another club, newest first. ``assets`` lists what each club would get."""
    me, today = d._uid(s), d._nice(s, int(getattr(s, "calendar_cursor", 0) or 0)) or "Summer"
    # each asset names the club it comes from, so a three-club deal sorts itself out
    give = [x for t, a in (assets or {}).items() if str(t) != me for x in a or [] if str((x or {}).get("team") or (x or {}).get("source_team_id") or "") == me]
    get = [x for x in (assets or {}).get(me) or [] if isinstance(x, dict)]
    clubs = [str(t) for t in (assets or {}) if str(t) != me] or list({str(x.get("team") or "") for x in get})
    if not clubs or not (give or get):
        return
    book = _keep(s).setdefault("calls", [])
    row = {"date": today, "club": clubs[0], "give": _side(s, give), "get": _side(s, get), "ids": [str(x.get("id") or "") for x in get if str(x.get("type") or "").lower() != "pick"]}
    if done:
        for old in book:                                     # the yes he gave a second ago, now signed
            if all(old.get(k) == row[k] for k in ("date", "club", "give", "get")):
                old.update(how="done", why="")
                return
        book.insert(0, {**row, "how": "done", "why": ""})
    else:
        v = verdict or {}
        yes = bool(v.get("accepted"))
        why = "" if yes else str(next((r for r in v.get("rejection_reasons") or [] if r), ""))
        book.insert(0, {**row, "how": "yes" if yes else "no", "why": _why(why)[:200]})
    del book[CALLS_MAX:]


def _calls(s: Any) -> Dict[str, Any]:
    T = d._teams(s)
    here = {str(p.id): tid for tid, t in T.items() for p in t.roster}
    rows = []
    for x in _keep(s).get("calls") or []:
        t = T.get(x["club"])
        # ask again only while the man you wanted is still there
        still = next((i for i in x.get("ids") or [] if here.get(i) == x["club"]), "")
        rows.append({**x, "name": getattr(t, "name", "") or "Their club", "again": still if x["how"] != "done" else ""})
    return {"open": True, "rows": rows, "made": len(rows), "done": sum(r["how"] == "done" for r in rows), "no": sum(r["how"] == "no" for r in rows)}


# ------------------------------------------------------------------- four
FOUR_FANS = {4: 3, 3: 2, 2: 0, 1: -1, 0: -2}


def _greats(s: Any) -> List[Dict[str, Any]]:
    """Everybody who has played for the club in this save, the fans' favourites first."""
    from services.legacy_hall import ensure_legacy, leaders

    tid = d._uid(s)
    rows: Dict[str, Dict[str, Any]] = {}
    for stat, worth in (("pts", 1.0), ("w", 2.0)):
        for x in leaders(s, stat=stat, team_id=tid, limit=100)["rows"]:
            if x["value"] > 0:
                r = rows.setdefault(str(x["player_id"]), {"id": str(x["player_id"]), "name": x["name"], "pos": x["position"], "gp": x["gp"], "love": 0.0, "line": f"{x['value']} {'wins' if stat == 'w' else 'points'} in {x['gp']} games"})
                r["love"] += x["value"] * worth + x["gp"] * .1
    hung = {str(x.get("player_id")) for x in ((ensure_legacy(s).get("retired_numbers") or {}).get(tid) or {}).values() if isinstance(x, dict)}
    for r in rows.values():
        r["hung"] = r["id"] in hung
        r["love"] *= 1.5 if r["hung"] else 1.0
    return sorted(rows.values(), key=lambda r: (-r["love"], r["name"] or ""))


def _four(s: Any) -> Dict[str, Any]:
    men = _greats(s)
    if len(men) < 8:
        return {"open": False, "why": "Finish your first season here. Then the club has a history to choose from."}
    k = _keep(s).get("four") or {}
    by = {m["id"]: m for m in men}
    from services.player_search import find_player_entry
    from services.trade_trees import _face

    def show(m: Dict[str, Any]) -> Dict[str, Any]:
        e = find_player_entry(s, m["id"])
        return {**{x: m[x] for x in ("id", "name", "pos", "line", "hung")}, **({"face": _face(e[0])} if e else {})}

    fans = [m["id"] for m in men[:4]]
    mine = [i for i in k.get("ids") or [] if i in by]
    return {"open": True, "locked": k.get("season") == d._season(s), "mine": [show(by[i]) for i in mine], "fans": [show(by[i]) for i in fans] if mine else [],
            "agree": sum(i in fans for i in mine), "men": [show(m) for m in men[:40]]}


def _four_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    ids = [str(x) for x in b.get("ids") or []]
    men = _greats(s)
    if _keep(s).get("four", {}).get("season") == d._season(s):
        raise ValueError("The wall is painted. You can change it next season.")
    if len(set(ids)) != 4 or not set(ids) <= {m["id"] for m in men}:
        raise ValueError("Pick four different players.")
    _keep(s)["four"] = {"season": d._season(s), "ids": ids}
    n = len(set(ids) & {m["id"] for m in men[:4]})
    if FOUR_FANS[n]:
        d._fans(s, FOUR_FANS[n])
    return {"message": {4: "The fans would have picked the same four.", 3: "The fans love it. They would change one.", 2: "Half the building agrees with you."}.get(n, "The fans are arguing about it. Loudly.")}


READ = {"four": _four, "calls": _calls, "versus": _versus, "pairs": _pairs, "shop": _shop, "ladder": _ladder, "thirds": _thirds, "stops": _stops, "visits": _visits, "fit": _fit}
DO = {"four": _four_do, "versus": _versus_do, "pairs": _pairs_do, "shop": _shop_do, "ladder": _ladder_do, "thirds": _thirds_do, "stops": _stops_do, "visits": _visits_do, "fit": _fit_do}
