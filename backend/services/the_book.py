"""The book on you: what the other 31 clubs have worked out about your team and about you.

On the ice   Every club has four looks (attack, defence, power play, penalty kill). Each game played with the same look lets the
             league read it a little better (0-100), and faster when many clubs play that way: they see it every night. Being read more than the average club costs shots, goals or both; being
             harder to read helps. Changing the system makes the video useless, but the players lose what they had learned.
             The same rule holds for all clubs, and computer coaches change their look too.
At the table Rival GMs remember your trades of the last three seasons. If they show a habit, a deal that feeds it costs you more.
             Once a season you can plant a story that hides one habit. If it leaks that you planted it, the habit counts more.

State: ``session.the_book`` = {"season", "looks": {team: {look: {"sig", "read"}}}, "gp": {team: games}, "story": {...} | None,
"told": [keys of habits you were warned about]}.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)
# look: name, systems it is made of, effects at the far end of the scale, what it costs in words
LOOKS: Dict[str, tuple] = {
    "attack": ("Attack", ("entry", "ozone", "shots"), {"vol": -0.022, "xg": -0.008}, "shots"),
    "defence": ("Defence", ("forecheck", "neutral", "dzone"), {"allow": 0.022}, "shots against"),
    "pp": ("Power play", ("pp",), {"pp": -0.07}, "power-play goals"),
    "pk": ("Penalty kill", ("pk",), {"pk": 0.07}, "goals against on the penalty kill"),
}
PER_GAME, FAR, SUMMER = 1.7, 35.0, 0.35  # read gained a game, distance from the average that gives the full effect, what is left next season
WINDOW, MOST = 14, 0.06  # trades that count, most a habit adds to what a GM wants
HIDE_DAYS = 45
HABITS: Dict[str, tuple] = {  # name, how the other GMs say it, what it does
    "picks": ("You always want draft picks", "They ask for more when a pick goes your way."),
    "kids": ("You fall in love with young players", "Players of 22 and under cost you more."),
    "vets": ("You buy players past 30", "They charge you extra for their older men."),
    "goalies": ("You are always looking for a goalie", "Goalies cost you more."),
    "late": ("You panic at the deadline", "Everything costs you more in the last three weeks."),
    "dump": ("When you sell a big name, something is wrong with him", "They pay less for your men of 85 and over."),
}


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _gp(s: Any, tid: str) -> int:
    from services.gm_career import _gp as gp

    return gp(s, tid)


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "the_book", None)
    if not isinstance(st, dict):
        st = s.the_book = {"season": _season(s), "looks": {}, "gp": {}, "story": None, "told": []}
    if st["season"] != _season(s):
        for looks in st["looks"].values():
            for k in looks.values():
                k["read"] *= SUMMER
        st.update(season=_season(s), gp={}, story=None, told=[])
    return st


# ------------------------------------------------------------------ on the ice
def _look(s: Any, st: Dict[str, Any], tid: str, team: Any) -> Dict[str, Dict[str, Any]]:
    """The club's four looks. A changed system makes a part of the video useless."""
    from app.sim_engine.systems.tactics import team_systems

    sys_, book = team_systems(team), st["looks"].setdefault(tid, {})
    for key, (_n, cats, _fx, _w) in LOOKS.items():
        sig = [sys_.get(c) for c in cats]
        row = book.setdefault(key, {"sig": sig, "read": 0.0})
        if row["sig"] != sig:
            new = sum(a != b for a, b in zip(row["sig"], sig)) / len(cats)
            row.update(sig=sig, read=row["read"] * (1.0 - 0.8 * new ** 0.6))
    return book


def _averages(st: Dict[str, Any]) -> Dict[str, float]:
    return {k: sum(b[k]["read"] for b in st["looks"].values() if k in b) / max(1, len(st["looks"])) for k in LOOKS}


def _common(s: Any) -> Dict[tuple, int]:
    """How many clubs play each system."""
    from app.sim_engine.systems.tactics import team_systems

    out: Dict[tuple, int] = {}
    for team in _teams(s).values():
        for pair in team_systems(team).items():
            out[pair] = out.get(pair, 0) + 1
    return out


def _pace(seen: Dict[tuple, int], key: str, sig: List[Any], clubs: int) -> float:
    """0.55 for a look nobody else plays, up to 1.5 for the most common ones."""
    cats = LOOKS[key][1]
    return min(1.5, 0.55 + 1.7 * sum(seen.get((c, o), 1) - 1 for c, o in zip(cats, sig)) / len(cats) / max(1, clubs))


def _x(read: float, avg: float) -> float:
    return max(-1.0, min(1.0, (read - avg) / FAR))


def _apply(s: Any, st: Dict[str, Any]) -> None:
    avg = _averages(st)
    for tid, team in _teams(s).items():
        fx: Dict[str, float] = {}
        for key, (_n, _c, eff, _w) in LOOKS.items():
            row = (st["looks"].get(tid) or {}).get(key)
            for stat, v in eff.items() if row else ():
                fx[stat] = round(1.0 + v * _x(row["read"], avg[key]), 4)
        team._book_fx = fx or None


def _coach_changes(s: Any, st: Dict[str, Any], tid: str, team: Any) -> None:
    """A computer coach who is read much better than the others tries his next best system."""
    avg = _averages(st)
    key = max(LOOKS, key=lambda k: st["looks"][tid][k]["read"] - avg[k])
    row = st["looks"][tid][key]
    rng = random.Random(f"{getattr(s, 'session_id', '')}|book|{tid}|{_season(s)}|{st['gp'].get(tid)}")
    brain = float(getattr(team, "coach_rating", 72) or 72)
    if row["read"] < 60 or row["read"] - avg[key] < 6 or rng.random() > 0.05 + (brain - 60.0) / 250.0:
        return
    alt = _alternative(team, key)
    if alt and alt["fit"] >= alt["now"] - 9:
        team.tactical_systems = {**team.tactical_systems, alt["cat"]: alt["opt"]}
        team._tac_cache = team._tactic_profile_cache = team._chance_mix_cache = None


def _alternative(team: Any, key: str) -> Optional[Dict[str, Any]]:
    from app.sim_engine.systems.tactics import SYSTEMS, system_match, team_systems

    sys_, best = team_systems(team), None
    for cat in LOOKS[key][1]:
        now = int(system_match(team, cat, sys_[cat]))
        for opt, meta in SYSTEMS[cat]["options"].items():
            if opt == sys_[cat]:
                continue
            fit = int(system_match(team, cat, opt))
            if best is None or fit - now > best["fit"] - best["now"]:
                best = {"cat": cat, "cat_name": SYSTEMS[cat]["label"], "opt": opt, "name": meta["label"], "from": SYSTEMS[cat]["options"][sys_[cat]]["label"], "fit": fit, "now": now}
    return best


def tick(s: Any) -> None:
    st = state(s)
    if str(getattr(s, "phase", "")) not in ("regular", "playoffs"):
        return
    moved, seen, clubs = False, _common(s), len(_teams(s))
    for tid, team in _teams(s).items():
        book, gp = _look(s, st, tid, team), _gp(s, tid)
        n = max(0, gp - int(st["gp"].get(tid) or 0))
        if not n and tid in st["gp"]:
            continue
        st["gp"][tid], moved = gp, True
        for key, row in book.items():
            for _ in range(n):
                row["read"] = min(100.0, row["read"] + PER_GAME * _pace(seen, key, row["sig"], clubs) * (1.0 - row["read"] / 140.0))
    if not moved:
        return
    for tid, team in _teams(s).items():
        if tid != _uid(s):
            _coach_changes(s, st, tid, team)
    _apply(s, st)
    _warn(s, st)


# ------------------------------------------------------------------ at the table
def _mine(s: Any) -> List[Dict[str, Any]]:
    league, uid = getattr(getattr(s, "sim", None), "league", None), _uid(s)
    rows = [t for t in getattr(league, "trade_history", None) or [] if uid in [str(x) for x in t.get("participating_teams") or []] and int(t.get("season_year") or 0) >= _season(s) - 2]
    return rows[-WINDOW:]


def _shows(s: Any, t: Dict[str, Any]) -> Dict[str, bool]:
    uid = _uid(s)
    P, K = t.get("moved_players") or [], t.get("moved_picks") or []
    got, gave = [p for p in P if str(p.get("acquiring_team_id")) == uid], [p for p in P if str(p.get("source_team_id")) == uid]
    n = lambda key, who: sum(str(k.get(key)) == who for k in K)
    dl = _deadline(s)
    return {
        "picks": n("acquiring_team_id", uid) > n("source_team_id", uid),
        "kids": any(int(p.get("age") or 99) <= 22 for p in got),
        "vets": any(int(p.get("age") or 0) >= 30 for p in got),
        "goalies": any(p.get("position") == "G" for p in got),
        "late": dl is not None and 0 <= dl - int(t.get("calendar_day") or -99) <= 21,
        "dump": any(int(p.get("ovr") or 0) >= 85 for p in gave),
    }


def _deadline(s: Any) -> Optional[int]:
    from services.trade_service import deadline_day_index

    return deadline_day_index(s)


# How many of your last trades must show it before anybody calls it a habit, and for the full effect.
NEED = {"picks": (0.5, 0.85), "kids": (0.4, 0.75), "vets": (0.4, 0.75), "goalies": (0.25, 0.5), "late": (0.4, 0.75), "dump": (0.35, 0.7)}


def habits(s: Any, *, raw: bool = False) -> Dict[str, Dict[str, Any]]:
    """Every habit your trades show: {key: {"n", "of", "power" 0-1}}."""
    rows, out = [_shows(s, t) for t in _mine(s)], {}
    if len(rows) < 4:
        return {}
    story = state(s)["story"]
    for key, (lo, hi) in NEED.items():
        n = sum(r[key] for r in rows)
        share = n / len(rows)
        if n < 3 or share < lo:
            continue
        power = (0.35 + 0.65 * min(1.0, (share - lo) / (hi - lo))) * min(1.0, len(rows) / 8.0)
        if not raw and story and story["key"] == key and _day(s) <= story["until"]:
            power = power * 0.2 if story["worked"] else min(1.0, power * 1.35)
        out[key] = {"n": n, "of": len(rows), "power": power}
    return out


def bump(ctx: Dict[str, Any], package: Any, tid: str) -> tuple:
    """What a GM adds to the interest he needs before he says yes to you, and why."""
    s = ctx.get("session")
    if s is None:
        return 0.0, ""
    H, uid = habits(s), _uid(s)
    if not H:
        return 0.0, ""
    from app.sim_engine.trades.trade_asset import find_player_in_organization

    def men(rows: Any) -> List[Any]:
        found = [find_player_in_organization(_teams(s).get(str(a.source_team_id)), a.player_id) for a in rows or [] if hasattr(a, "player_id")]
        return [f[0] for f in found if f and f[0] is not None]

    from services.contract_economy import _player_age, _player_ovr, _player_pos

    inc, out = package.incoming_by_team.get(uid) or [], package.incoming_by_team.get(str(tid)) or []
    got, gave = men(inc), men(out)
    left = ctx.get("days_to_deadline")
    feeds = {
        "picks": any(not hasattr(a, "player_id") for a in inc),
        "kids": any(_player_age(p) <= 22 for p in got),
        "vets": any(_player_age(p) >= 30 for p in got),
        "goalies": any(_player_pos(p) == "G" for p in got),
        "late": left is not None and 0 <= int(left) <= 21,
        "dump": any(_player_ovr(p) >= 85 for p in gave),
    }
    hit = [k for k in H if feeds.get(k)]
    if not hit:
        return 0.0, ""
    worst = max(hit, key=lambda k: H[k]["power"])
    return min(MOST, MOST * sum(H[k]["power"] for k in hit)), HABITS[worst][0]


# ------------------------------------------------------------------ telling you
def _warn(s: Any, st: Dict[str, Any]) -> None:
    new = [k for k, h in habits(s).items() if h["power"] >= 0.6 and k not in st["told"]]
    if not new or st["told"]:
        st["told"] += [k for k in new if k not in st["told"]]
        return
    st["told"] += new
    try:
        from services.user_season_alerts import _popup

        body = f"“{HABITS[new[0]][0]},” one GM says about you. {HABITS[new[0]][1]}"
        _popup(s, f"book:{_season(s)}", {"headline": "The other GMs have worked you out", "summary": body, "body": body, "source_label": "The book on you", "theme": "warning", "event_type": "book",
                                         "actions": [{"id": "open_book", "label": "Read the book on you"}]})
    except Exception:
        _log.debug("book popup failed", exc_info=True)


def _words(key: str, x: float) -> str:
    """The effect in words, from the club's side."""
    _n, _c, eff, what = LOOKS[key]
    pct = abs(list(eff.values())[0]) * 100.0 * abs(x)
    if pct < 0.3:
        return "No effect right now"
    more = (x > 0) == (list(eff.values())[0] > 0)
    return f"{pct:.1f}% {'more' if more else 'fewer'} {what}"


def _rows(s: Any, st: Dict[str, Any], tid: str) -> List[Dict[str, Any]]:
    from app.sim_engine.systems.tactics import SYSTEMS

    team, avg, seen = _teams(s)[tid], _averages(st), _common(s)
    book, out = _look(s, st, tid, team), []
    for key, (name, cats, _fx, _w) in LOOKS.items():
        x = _x(book[key]["read"], avg[key])
        others = round(sum(seen.get(p, 1) - 1 for p in zip(cats, book[key]["sig"])) / len(cats))
        out.append({"key": key, "others": others, "name": name, "read": round(book[key]["read"]), "avg": round(avg[key]), "bad": x > 0.05, "good": x < -0.05, "effect": _words(key, x),
                    "runs": [SYSTEMS[c]["options"][o]["label"] for c, o in zip(cats, book[key]["sig"])]})
    return out


def _next(s: Any) -> Optional[Dict[str, Any]]:
    uid = _uid(s)
    for g in sorted(getattr(s, "schedule", None) or [], key=lambda g: int(g.day)):
        if int(g.day) >= _day(s) and uid in (str(g.home_id), str(g.away_id)):
            tid = str(g.away_id) if str(g.home_id) == uid else str(g.home_id)
            return {"tid": tid, "in": int(g.day) - _day(s)} if tid in _teams(s) else None
    return None


def payload(s: Any) -> Dict[str, Any]:
    from services.gm_career import _abbr, _name

    st, uid = state(s), _uid(s)
    for tid, team in _teams(s).items():
        _look(s, st, tid, team)
    looks, seen = _rows(s, st, uid), _common(s)
    for r in looks:
        alt = _alternative(_teams(s)[uid], r["key"])
        r["alt"] = {**alt, "after": round(r["read"] * (1.0 - 0.8 * (1.0 / len(LOOKS[r["key"]][1])) ** 0.6)), "others": seen.get((alt["cat"], alt["opt"]), 0)} if alt else None
    H, story = habits(s), st["story"]
    rows = [{"key": k, "title": HABITS[k][0], "text": HABITS[k][1], "n": h["n"], "of": h["of"], "power": round(100 * h["power"]),
             "hidden": bool(story and story["key"] == k and story["worked"] and _day(s) <= story["until"])} for k, h in sorted(H.items(), key=lambda kv: -kv[1]["power"])]
    nx, opp = _next(s) if str(getattr(s, "phase", "")) == "regular" else None, None
    if nx:
        t = _teams(s)[nx["tid"]]
        opp = {"abbr": _abbr(t), "name": _name(t), "team_id": nx["tid"], "in": nx["in"], "looks": _rows(s, st, nx["tid"])}
    out_story = {**story, "title": HABITS[story["key"]][0], "days": max(0, story["until"] - _day(s))} if story else None
    return {"looks": looks, "habits": rows, "trades": len(_mine(s)), "story": out_story, "can_plant": not story and bool(rows), "next": opp, "playing": str(getattr(s, "phase", "")) in ("regular", "playoffs"),
            "games": int(st["gp"].get(uid) or 0)}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = state(s), str(body.get("do") or "")
    if do == "change":
        key = str(body.get("look") or "")
        alt = _alternative(_teams(s)[_uid(s)], key) if key in LOOKS else None
        if not alt or alt["opt"] != body.get("opt"):
            return {"ok": False, "message": "That changed in the meantime. Look again."}
        from services.systems_service import set_system

        set_system(s, alt["cat"], alt["opt"])
        _look(s, st, _uid(s), _teams(s)[_uid(s)])
        _apply(s, st)
        return {"ok": True, "message": f"{alt['cat_name']}: your team now plays {alt['name']}."}
    if do == "plant":
        key = str(body.get("habit") or "")
        if st["story"] or key not in habits(s):
            return {"ok": False, "message": "You can plant one story a season."}
        worked = random.Random(f"{getattr(s, 'session_id', '')}|story|{_season(s)}|{key}").random() < 0.65
        st["story"] = {"key": key, "worked": worked, "until": _day(s) + HIDE_DAYS}
        return {"ok": True, "message": "They believe it. For 45 days nobody thinks of that habit." if worked else "A reporter found out you planted it. Now everybody talks about that habit."}
    return {"ok": False, "message": "Unknown move."}
