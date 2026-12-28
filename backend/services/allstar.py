"""All-Star weekend: the push for votes, four division teams, a skills night, a 3-on-3 cup, and the fight to host it.

* Until mid-January you push one of your men; fans help him in.
* On January 16 the teams are named: 11 a division, every club has at least one. You choose his two skills events, or rest him.
* On February 1 it is played: six events of six men, decided by the ratings that belong to the event, then two semi-finals and a final.
* Clubs bid from the building fund to host the next one. Hosting lifts the fans, brings money, and free agents remember it.
Nothing here touches the standings or anybody's season numbers. Seasons with the Olympics or a World Cup have no weekend.

State: ``session.allstar`` = {"for", "season", "push", "named", "teams", "mine", "night", "seen", "past", "best", "picked", "hosts", "bid"}.
"""
from __future__ import annotations

import datetime as _dt
import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

EVENTS: Dict[str, Dict[str, Any]] = {
    "fast": {"name": "Fastest skater", "unit": "s", "low": True, "keys": ("skg_speed", "skg_acceleration", "skg_explosiveness"), "text": "One lap of the rink"},
    "shot": {"name": "Hardest shot", "unit": "mph", "low": False, "keys": ("off_slap_shot_power", "off_slap_shot_power", "phy_strength"), "text": "One slap shot, as hard as he can"},
    "aim": {"name": "Accuracy", "unit": "s", "low": True, "keys": ("off_wrist_shot_accuracy", "off_puck_placement", "off_shot_iq"), "text": "Four targets, one in each corner of the net"},
    "hands": {"name": "Stickhandling", "unit": "s", "low": True, "keys": ("pc_stickhandling", "pc_puck_control", "pc_tight_space_control"), "text": "Through the pylons with the puck"},
    "pass": {"name": "Passing", "unit": "points", "low": False, "keys": ("pm_passing_accuracy", "pm_passing_vision", "pm_passing_speed"), "text": "Small nets and moving targets"},
    "solo": {"name": "Breakaway", "unit": "goals", "low": False, "keys": ("pc_deking", "off_finishing", "iqm_composure"), "text": "Eight chances alone with an All-Star goalie"},
}
POINTS = (5, 4, 3, 2, 1, 0)
SPOTS = {"F": 6, "D": 3, "G": 2}
BIDS = {"small": 2.0, "good": 4.0, "huge": 7.0}
INCOME = 5.0                 # $M the weekend brings the host, before the cap index
PUSH = 1.3
VOTE, NIGHT, DECIDE = (1, 16), (2, 1), (3, 15)


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "allstar", *salt))))


def _today(s: Any) -> Optional[_dt.date]:
    cal, cur = getattr(s, "nhl_calendar", None) or [], int(getattr(s, "calendar_cursor", 0) or 0)
    try:
        return _dt.date.fromisoformat(str(cal[min(cur, len(cal) - 1)]["iso"])[:10])
    except Exception:
        return None


def _on(s: Any, md: Tuple[int, int], sy: Optional[int] = None) -> _dt.date:
    return _dt.date((sy if sy is not None else _season(s)) + 1, *md)


def _held(sy: int) -> bool:
    try:
        from services.nhl_season_calendar import _all_star_window

        a, b = _all_star_window(sy)
        return a <= _dt.date(sy + 1, *NIGHT) <= b
    except Exception:
        return True


def _why_not(sy: int) -> str:
    try:
        from services.nhl_season_calendar import _best_on_best_kind, _olympic_winter_season_by_end_year

        if _olympic_winter_season_by_end_year(sy + 1):
            return "The Olympics take its place this season."
        return "The World Cup of Hockey takes its place this season." if _best_on_best_kind(sy) == "world_cup" else "The 4 Nations take its place this season."
    except Exception:
        return "There is none this season."


def _index(s: Any) -> float:
    try:
        from services.league_operations import _cap_index

        return max(0.5, float(_cap_index(s) or 1.0))
    except Exception:
        return 1.0


def _state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "allstar", None)
    if not isinstance(st, dict):
        st = s.allstar = {"for": "", "season": 0, "past": [], "best": {}, "picked": {}, "hosts": {}, "bid": None}
    if st["season"] != _season(s) or st["for"] != _uid(s):
        new = st["season"] != _season(s)
        st.update({"for": _uid(s), "season": _season(s), "push": ""})
        if new:
            st.update({"named": False, "teams": {}, "mine": {}, "night": None, "seen": False, "skip": False})
        else:                                             # a new job in mid-season: your old men are no longer yours to send
            st["mine"] = {}
        if new or st.get("bid"):
            st["bid"] = None
    return st


# ------------------------------------------------------------------ who goes
def _bucket(p: Any) -> str:
    pos = str(_ce()._player_pos(p) or "").upper()
    return "G" if pos.startswith("G") else "D" if "D" in pos else "F"


def _line(s: Any, p: Any) -> Dict[str, Any]:
    r = (getattr(s, "player_season_stats", None) or {}).get(str(p.id)) or {}
    n = lambda *k: next((int(r[x] or 0) for x in k if r.get(x) is not None), 0)  # noqa: E731
    g, a = n("g", "goals"), n("a", "assists")
    return {"gp": n("gp"), "g": g, "pts": g + a, "w": n("w", "wins"), "so": n("so", "shutouts"), "sa": n("goalie_shots_against", "shots_against", "sa"), "ga": n("goalie_ga", "ga", "goals_against")}


def _case(s: Any, p: Any) -> float:
    """How strong his season looks to the voters: mostly what he has done, a little who he is."""
    ln, b, ovr = _line(s, p), _bucket(p), float(_ce()._player_ovr(p))
    if b == "G":
        sv = 1.0 - ln["ga"] / ln["sa"] if ln["sa"] >= 200 else 0.88
        return max(1.0, ln["w"] * 1.1 + ln["so"] * 2.0 + (sv - 0.88) * 500 + (ovr - 75) * 0.7) + ovr / 100
    return max(1.0, ln["pts"] * (1.45 if b == "D" else 1.0) + ln["g"] * 0.2 + (ovr - 75) * 0.8) + ovr / 100


def _hurt(p: Any) -> bool:
    try:
        from services.lineup_integrity import is_injured

        return bool(is_injured(p))
    except Exception:
        return False


def _pool(s: Any, st: Dict[str, Any]) -> Dict[str, List[Tuple[float, str, str, Any]]]:
    """Every healthy regular by division, best case first: (score, position, club, player)."""
    me, out = _uid(s), {}
    for tid, t in _teams(s).items():
        d = str(getattr(t, "division", "") or "")
        if not d:
            continue
        for p in getattr(t, "roster", None) or []:
            if _hurt(p) or st["mine"].get(str(p.id), {}).get("rest"):
                continue
            out.setdefault(d, []).append((_case(s, p) * (PUSH if tid == me and str(p.id) == st.get("push") else 1.0), _bucket(p), tid, p))
    for rows in out.values():
        rows.sort(key=lambda r: (-r[0], str(r[3].id)))
    return out


def _elect(rows: List[Tuple[float, str, str, Any]]) -> List[Tuple[float, str, str, Any]]:
    """Two goalies, three defenders, six forwards; every club has a man there."""
    team = [r for b, n in SPOTS.items() for r in [x for x in rows if x[1] == b][:n]]
    for tid in sorted({r[2] for r in rows}):
        if any(r[2] == tid for r in team):
            continue
        swaps = []                                         # the swap that costs the team least, never a club's best man
        for b in SPOTS:
            man = next((r for r in rows if r[2] == tid and r[1] == b), None)
            for r in team if man else ():
                if r[1] == b and any(x[2] == r[2] and x[0] > r[0] for x in team):
                    swaps.append((r[0] - man[0], str(r[3].id), r, man))
        if swaps:
            _, _, out, man = min(swaps, key=lambda x: x[:2])
            team[team.index(out)] = man
    order = {"F": 0, "D": 1, "G": 2}
    return sorted(team, key=lambda r: (order[r[1]], -r[0]))


def _attr(p: Any, key: str) -> float:
    k = [float((getattr(p, "ratings", None) or {}).get(x, 75) or 75) for x in EVENTS[key]["keys"]]
    return sum(k) / len(k)


def _fit(p: Any, key: str) -> float:
    """His level in one event: the ratings, and what he was born with (always the same for him)."""
    own = random.Random(f"{p.id}|{key}").gauss(0, 4.0)
    return _attr(p, key) + own + (3.0 if key == "shot" and _bucket(p) == "D" else 0.0)


def _name_teams(s: Any, st: Dict[str, Any]) -> None:
    me, mine = _uid(s), []
    st["teams"] = {}
    for d, rows in sorted(_pool(s, st).items()):
        st["teams"][d] = [str(r[3].id) for r in _elect(rows)]
        mine += [r[3] for r in _elect(rows) if r[2] == me]
    for p in mine:
        i = str(p.id)
        if i not in st["mine"]:
            st["mine"][i] = {"rest": False, "events": sorted(EVENTS, key=lambda k: -_fit(p, k))[:2] if _bucket(p) != "G" else []}
    st["named"] = True


def _wish(st: Dict[str, Any], p: Any) -> str:
    n = len(st["picked"].get(str(p.id), []))
    return "go" if n == 0 else "rest" if n >= 3 and _ce()._player_age(p) >= 31 else ""


# ------------------------------------------------------------------ the night
def _value(key: str, fit: float, rng: random.Random) -> float:
    x = fit - 80.0
    if key == "fast":
        return round(max(12.9, 14.05 - x * 0.026 + rng.gauss(0, 0.13)), 3)
    if key == "shot":
        return round(95.0 + x * 0.36 + rng.gauss(0, 1.3), 1)
    if key == "aim":
        return round(max(7.8, 14.5 - x * 0.16 + rng.gauss(0, 1.9)), 2)
    if key == "hands":
        return round(max(20.5, 28.5 - x * 0.17 + rng.gauss(0, 1.1)), 2)
    if key == "pass":
        return float(max(4, min(30, round(13 + x * 0.36 + rng.gauss(0, 3.0)))))
    return float(sum(rng.random() < max(0.15, min(0.8, 0.32 + x * 0.011)) for _ in range(8)))


def _poisson(x: float, rng: random.Random) -> int:
    k, p, lim = 0, 1.0, math.exp(-x)
    while True:
        p *= rng.random()
        if p <= lim:
            return k
        k += 1


def _play(s: Any, st: Dict[str, Any]) -> None:
    ce, T, rng = _ce(), _teams(s), _rng(s, _season(s), "night")
    P = {str(p.id): (p, tid) for tid, t in T.items() for p in getattr(t, "roster", None) or []}
    if not st["named"]:
        _name_teams(s, st)
    else:                                                  # anyone hurt, moved or rested since then is replaced
        pool = _pool(s, st)
        for d, ids in st["teams"].items():
            here = {str(r[3].id): r for r in pool.get(d, [])}
            keep = [i for i in ids if i in here]
            for i in ids:
                if i in here:
                    continue
                b = _bucket(P[i][0]) if i in P else "F"
                sub = next((r for r in pool.get(d, []) if r[1] == b and str(r[3].id) not in keep), None)
                if sub:
                    keep.append(str(sub[3].id))
            st["teams"][d] = keep
    men = {i: d for d, ids in st["teams"].items() for i in ids if i in P}
    skaters = [i for i in men if _bucket(P[i][0]) != "G"]
    use: Dict[str, int] = {}
    field: Dict[str, List[str]] = {k: [] for k in EVENTS}
    for i, m in st["mine"].items():
        if i in men and not m.get("rest"):
            for k in m.get("events") or []:
                if k in field and i in skaters and len(field[k]) < 6:
                    field[k].append(i)
                    use[i] = use.get(i, 0) + 1
    for k in EVENTS:
        for i in sorted(skaters, key=lambda i: (-_fit(P[i][0], k), i)):
            if len(field[k]) >= 6:
                break
            if i not in field[k] and use.get(i, 0) < 2 and (i not in st["mine"]):
                field[k].append(i)
                use[i] = use.get(i, 0) + 1
    card = lambda i: {"id": i, "name": ce._player_name(P[i][0]), "team": P[i][1], "abbr": _abbr(T[P[i][1]]), "div": men[i], "mine": P[i][1] == _uid(s)}  # noqa: E731
    events, pts = [], {}
    for k, E in EVENTS.items():
        rows = [{**card(i), "val": _value(k, _fit(P[i][0], k) + (1.0 if P[i][1] == st["hosts"].get(_season(s)) else 0.0), rng), "tie": rng.random()} for i in field[k]]
        rows.sort(key=lambda r: (r["val"] if E["low"] else -r["val"], r["tie"]))
        tied = len(rows) > 1 and rows[0]["val"] == rows[1]["val"]
        for n, r in enumerate(rows):
            r.pop("tie")
            pts[r["id"]] = pts.get(r["id"], 0) + POINTS[min(n, 5)]
        old = st["best"].get(k)
        new = bool(rows) and (old is None or (rows[0]["val"] < old["val"] if E["low"] else rows[0]["val"] > old["val"]))
        if new:
            st["best"][k] = {"val": rows[0]["val"], "name": rows[0]["name"], "season": _season(s)}
        events.append({"key": k, "rows": rows, "tied": tied, "record": new and old is not None})
    king = max(sorted(pts), key=lambda i: (pts[i], sum(e["rows"][0]["id"] == i for e in events if e["rows"]))) if pts else ""
    # three on three
    lvl = {d: sum(float(ce._player_ovr(P[i][0])) for i in ids if i in P) / max(1, len(ids)) for d, ids in st["teams"].items()}
    goals: Dict[str, int] = {}

    def game(a: str, b: str, final: bool) -> Dict[str, Any]:
        gap = (lvl[a] - lvl[b]) * 0.22
        x, y = _poisson(max(1.5, 4.6 + gap), rng), _poisson(max(1.5, 4.6 - gap), rng)
        so = x == y
        if so:
            x, y = (x + 1, y) if rng.random() < 0.5 else (x, y + 1)
        who = {}
        for d, n in ((a, x), (b, y)):
            ids = [i for i in st["teams"][d] if i in skaters]
            got = rng.choices(ids, weights=[max(1.0, _attr(P[i][0], "solo") - 60) * (0.5 if _bucket(P[i][0]) == "D" else 1.0) for i in ids], k=n - (1 if so and n == max(x, y) else 0)) if ids else []
            for i in got:
                goals[i] = goals.get(i, 0) + 1
            who[d] = [{"name": ce._player_name(P[i][0]), "n": got.count(i)} for i in sorted(set(got), key=lambda i: -got.count(i))]
        return {"a": a, "b": b, "x": x, "y": y, "so": so, "final": final, "goals": who}

    D = sorted(st["teams"])
    rng.shuffle(D)
    games = [game(D[i], D[i + 1], False) for i in range(0, len(D) - 1, 2)]
    won = [g["a"] if g["x"] > g["y"] else g["b"] for g in games]
    if len(won) > 1:
        games.append(game(won[0], won[1], True))
        won = [games[-1]["a"] if games[-1]["x"] > games[-1]["y"] else games[-1]["b"]]
    champ = won[0] if won else ""
    if games:
        games[-1]["final"] = True
    star = max((i for i in st["teams"].get(champ, []) if i in P), key=lambda i: (goals.get(i, 0), i), default="")
    st["night"] = {"events": events, "king": {**card(king), "pts": pts[king]} if king else None, "games": games, "champ": champ,
                   "mvp": {**card(star), "goals": goals.get(star, 0)} if star else None, "host": st["hosts"].get(_season(s), "")}
    for i in men:
        st["picked"].setdefault(i, []).append(_season(s))
    st["past"].insert(0, {"season": _season(s), "champ": champ, "mvp": card(star)["name"] if star else "", "king": card(king)["name"] if king else "", "host": st["hosts"].get(_season(s), ""),
                          "events": {e["key"]: {"name": e["rows"][0]["name"], "val": e["rows"][0]["val"]} for e in events if e["rows"]}})
    st["past"] = st["past"][:12]
    _pay_out(s, st, P, men)


def _pay_out(s: Any, st: Dict[str, Any], P: Dict[str, Any], men: Dict[str, str]) -> None:
    from services import medical_room as md

    N, me = st["night"], _uid(s)
    won = {e["rows"][0]["id"] for e in N["events"] if e["rows"]}
    for i in men:
        p = P[i][0]
        md._feel(p, 0.02 + 0.02 * (i in won))
        _tire(p, 3.0)
    for i, m in st["mine"].items():
        if m.get("rest") and i in P and P[i][1] == me:
            _tire(P[i][0], -9.0)
            md._feel(P[i][0], {"go": -0.05, "rest": 0.03, "": 0.0}[m.get("wish", "")])
    cheer = sum(1.0 for i in won if P[i][1] == me) + (1.5 if N["king"] and N["king"]["mine"] else 0) - sum(1.0 for i, m in st["mine"].items() if m.get("rest") and i in P and P[i][1] == me)
    host = N["host"]
    if host:
        money = round(INCOME * _index(s), 1)
        try:
            from services import club_building as cb

            c = cb.ensure(s)["clubs"].get(host)
            if c is not None:
                c["fund"] = round(c["fund"] + money, 2)
        except Exception:
            _log.debug("no fund for the host", exc_info=True)
        if host == me:
            cheer += 5.0
        else:
            _fans(s, host, 3.0)
    if cheer:
        _fans(s, me, cheer)


def _tire(p: Any, by: float) -> None:
    try:
        from app.sim_engine.world import fatigue as wf

        wf.set_fatigue(p, max(0.0, min(100.0, float(wf.get_fatigue(p)) + by)))
    except Exception:
        _log.debug("tiredness not moved", exc_info=True)


def _fans(s: Any, tid: str, by: float) -> None:
    try:
        from services.gm_powers import _effects

        _effects(s, tid, "", {"fan_confidence": by})
    except Exception:
        _log.debug("all-star fans failed", exc_info=True)


# ------------------------------------------------------------------ hosting
def _next(sy: int, held_out: Dict[Any, Any]) -> int:
    return next((y for y in range(sy + 1, sy + 7) if _held(y) and y not in held_out), sy + 1)


def _club_case(s: Any, st: Dict[str, Any], tid: str) -> Dict[str, Any]:
    from app.sim_engine.league.game_rules import team_fan_confidence

    t = _teams(s)[tid]
    fans = float(team_fan_confidence(t))
    rooms = 2.5
    try:
        from services import club_building as cb

        c = cb.ensure(s)["clubs"][tid]
        rooms = sum(r["level"] for r in c["rooms"].values()) / len(c["rooms"])
    except Exception:
        _log.debug("no building figures", exc_info=True)
    last = max((int(y) for y, h in st["hosts"].items() if h == tid), default=None)
    wait = 0.0 if last is None else -max(0.0, 6.0 - (_season(s) + 1 - last))
    return {"fans": round(fans), "rooms": round(rooms, 1), "last": last, "score": (fans - 50) / 12 + (rooms - 2.5) * 1.2 + wait}


def _rivals(s: Any, st: Dict[str, Any], year: int) -> List[Dict[str, Any]]:
    rng, rows = _rng(s, year, "bids"), []
    for tid in sorted(_teams(s)):
        if tid != _uid(s):
            rows.append({"team": tid, "level": rng.choice(["small", "good", "good", "huge"]), "luck": rng.gauss(0, 1.0), **_club_case(s, st, tid)})
    rows.sort(key=lambda r: -(r["score"] + r["luck"]))
    field = st.setdefault("field", {})
    if field.get("year") != year or _uid(s) in field["clubs"]:          # the same three clubs until the league decides
        field.update(year=year, clubs=[r["team"] for r in rows[:3]])
    return [r for r in rows if r["team"] in field["clubs"]]


def _decide(s: Any, st: Dict[str, Any], quiet: bool = False) -> None:
    year = _next(_season(s), st["hosts"])
    T = _teams(s)
    rows = _rivals(s, st, year)
    b = st.get("bid")
    if b and b.get("year") == year:
        rows.append({"team": _uid(s), "level": b["level"], "luck": _rng(s, year, "own").gauss(0, 1.0), **_club_case(s, st, _uid(s))})
    if not rows:
        return
    win = max(rows, key=lambda r: r["score"] + r["luck"] + BIDS[r["level"]])
    st["hosts"][year] = win["team"]
    st["last_bid"] = {"year": year, "team": win["team"], "level": win["level"], "mine": bool(b)}
    st["bid"] = None
    if not b or quiet:
        return
    from services import club_building as cb

    c = cb.ensure(s)["clubs"].get(_uid(s))
    if win["team"] == _uid(s):
        cost = round(BIDS[b["level"]] * _index(s), 1)
        if c is not None:
            c["fund"] = round(max(0.0, c["fund"] - cost), 2)
        _pop(s, f"host:{year}", f"Your city hosts the {year + 1} All-Star weekend", f"${cost:.1f}M comes out of the building fund. The weekend brings about ${INCOME * _index(s):.0f}M back, and free agents will remember it.", True)
    else:
        t = T[win["team"]]
        _pop(s, f"host:{year}", f"The {getattr(t, 'name', '')} host the {year + 1} All-Star weekend", f"They made a {win['level']} offer. Yours cost you nothing.", False)


def pull(player: Any, team: Any) -> Tuple[str, float]:
    """Free agents remember the city that hosted (stamped on the club for one summer)."""
    return ("He enjoyed the All-Star weekend in your city", 2.5) if getattr(team, "_hosted_allstar", None) else ("", 0.0)


def _stamp(s: Any, st: Dict[str, Any]) -> None:
    host = st["hosts"].get(_season(s)) if st.get("night") else None
    for tid, t in _teams(s).items():
        if tid == host:
            t._hosted_allstar = _season(s)
        elif getattr(t, "_hosted_allstar", None):
            t._hosted_allstar = None


# ------------------------------------------------------------------ every day
def tick(s: Any) -> None:
    day = _today(s)
    if day is None or not _teams(s):
        return
    st = _state(s)
    phase = str(getattr(s, "phase", "") or "")
    if phase == "preseason" or day.year == _season(s) and day.month < 9:
        return
    sy = _season(s)
    first = f"seen{sy}" not in st
    st[f"seen{sy}"] = True
    st.pop(f"seen{sy - 1}", None)
    if _held(sy):
        if sy not in st["hosts"]:
            r = max(_rivals(s, st, sy), key=lambda r: r["score"] + r["luck"] + BIDS[r["level"]], default=None)
            st["hosts"][sy] = r["team"] if r else ""
        if first and day > _on(s, NIGHT) + _dt.timedelta(days=2):
            st["skip"] = True                              # this save was opened after the weekend
        if not st["skip"]:
            if not st["named"] and day >= _on(s, VOTE):
                _name_teams(s, st)
                n = len(st["mine"])
                T = _teams(s).get(_uid(s))
                names = [_ce()._player_name(p) for p in getattr(T, "roster", None) or [] if str(p.id) in st["mine"]]
                if n and day < _on(s, NIGHT):
                    _pop(s, "named", f"{names[0]} is an All-Star" if n == 1 else f"You have {n} All-Stars", f"{', '.join(names)}. Choose the skills events, or rest a man who needs it.", True)
            if st["night"] is None and day >= _on(s, NIGHT):
                for i, m in st["mine"].items():
                    p = next((p for p in getattr(_teams(s).get(_uid(s)), "roster", None) or [] if str(p.id) == i), None)
                    m["wish"] = _wish(st, p) if p is not None else ""
                _play(s, st)
                N = st["night"]
                k = [r for e in N["events"] for r in e["rows"] if r["mine"]]
                _pop(s, "night", "All-Star weekend is on", ("Your men are in the skills night. " if k else "") + "Watch the six events and the 3-on-3 final.", True)
    _stamp(s, st)
    if day >= _on(s, DECIDE) and st.get("decided") != sy:
        st["decided"] = sy
        _decide(s, st)


def weekend(s: Any) -> Optional[Dict[str, Any]]:
    """What the history books keep, in their own shape. None when there was no weekend."""
    tick(s)
    st = _state(s)
    N = st.get("night")
    if not N:
        return None
    ce, T = _ce(), _teams(s)
    P = {str(p.id): (p, tid) for tid, t in T.items() for p in getattr(t, "roster", None) or []}
    row = lambda i: {"player_id": i, "name": ce._player_name(P[i][0]), "team_id": P[i][1], "team": _abbr(T[P[i][1]]), "abbr": _abbr(T[P[i][1]]), "pos": _bucket(P[i][0]), "is_user": P[i][1] == _uid(s), **_line(s, P[i][0])}  # noqa: E731
    return {"teams": {d: [row(i) for i in ids if i in P] for d, ids in st["teams"].items()}, "games": [{k: g[k] for k in ("a", "b", "x", "y", "final")} for g in N["games"]],
            "skills": [{"event": EVENTS[e["key"]]["name"], "winner": e["rows"][0]["name"]} for e in N["events"] if e["rows"]], "winner": N["champ"], "mvp": (N["mvp"] or {}).get("id", ""), "mvp_name": (N["mvp"] or {}).get("name", "")}


def _pop(s: Any, key: str, headline: str, body: str, good: bool) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"allstar:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "All-Star weekend", "theme": "success" if good else "info", "event_type": "allstar",
                                                  "actions": [{"id": "open_allstar", "label": "Open All-Star weekend"}]})
    except Exception:
        _log.debug("all-star popup failed", exc_info=True)


# ------------------------------------------------------------------ desk
def _abbr(t: Any) -> str:
    return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or "")


def _face(p: Any) -> Dict[str, Any]:
    from services.trade_trees import _face as f

    return f(p)


def payload(s: Any) -> Dict[str, Any]:
    ce, st, T, me, sy = _ce(), _state(s), _teams(s), _uid(s), _season(s)
    day = _today(s)
    P = {str(p.id): (p, tid) for tid, t in T.items() for p in getattr(t, "roster", None) or []}
    held = _held(sy) and not st.get("skip")
    club = lambda t: {"id": t, "name": getattr(T.get(t), "name", ""), "abbr": _abbr(T[t]) if t in T else ""}  # noqa: E731
    if held and not st["night"] and day and day > _on(s, NIGHT) + _dt.timedelta(days=2):
        held = False
    step = "none" if not _held(sy) else "missed" if not held else "over" if st["night"] else "named" if st["named"] else "vote"
    out: Dict[str, Any] = {"step": step, "why": "" if held else _why_not(sy) if not _held(sy) else "It was over before you opened this save.", "year": sy + 1, "host": club(st["hosts"][sy]) if held and st["hosts"].get(sy) else None,
                           "events": {k: {x: E[x] for x in ("name", "unit", "low", "text")} for k, E in EVENTS.items()}, "best": st["best"], "past": st["past"], "seen": st.get("seen", False),
                           "days": (_on(s, VOTE if step == "vote" else NIGHT) - day).days if day and step in ("vote", "named") else 0}
    man = lambda p: {"id": str(p.id), "name": ce._player_name(p), "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)), "face": _face(p), "line": _line(s, p), "goalie": _bucket(p) == "G"}  # noqa: E731
    if step == "vote" and me in T:
        rows = _pool(s, st).get(str(getattr(T[me], "division", "")), [])
        team = {str(r[3].id) for r in _elect(rows)}
        cands = []
        for r in [r for r in rows if r[2] == me][:6]:
            same = [str(x[3].id) for x in rows if x[1] == r[1]]
            cands.append({**man(r[3]), "in": str(r[3].id) in team, "ahead": max(0, same.index(str(r[3].id)) - SPOTS[r[1]] + 1), "push": str(r[3].id) == st.get("push")})
        out["cands"] = cands
    if step == "named":
        out["mine"] = [{**man(P[i][0]), **{k: m.get(k) for k in ("rest", "events")}, "wish": _wish(st, P[i][0]), "times": len(st["picked"].get(i, [])),
                        "fit": {k: sum(_fit(P[i][0], k) >= _fit(P[j][0], k) for ids in st["teams"].values() for j in ids if j in P and _bucket(P[j][0]) != "G") for k in EVENTS} if _bucket(P[i][0]) != "G" else {}}
                       for i, m in st["mine"].items() if i in P and P[i][1] == me]
        out["men"] = sum(1 for ids in st["teams"].values() for i in ids if i in P and _bucket(P[i][0]) != "G")
    if step in ("named", "over"):
        out["teams"] = {d: [{"name": ce._player_name(P[i][0]), "pos": _bucket(P[i][0]), "abbr": _abbr(T[P[i][1]]), "mine": P[i][1] == me} for i in ids if i in P] for d, ids in st["teams"].items()}
    if step == "over":
        N = st["night"]
        out["night"] = {**N, "events": [{**e, "rows": [{**r, "face": _face(P[r["id"]][0]) if r["id"] in P else {}, "pos": ce._player_pos(P[r["id"]][0]) if r["id"] in P else ""} for r in e["rows"]]} for e in N["events"]]}
    out["hosting"] = _hosting(s, st, club, day)
    return out


def _hosting(s: Any, st: Dict[str, Any], club: Any, day: Any) -> Dict[str, Any]:
    from services import club_building as cb

    sy, me, idx = _season(s), _uid(s), _index(s)
    year = _next(sy, st["hosts"])
    ahead = sorted(y for y in st["hosts"] if y > sy)
    done = bool(day and day >= _on(s, DECIDE)) or bool(ahead)
    c = cb.ensure(s)["clubs"].get(me) or {}
    row = lambda r: {**club(r["team"]), "fans": r["fans"], "rooms": r["rooms"], "last": r["last"]}  # noqa: E731
    return {"open": not done, "year": (ahead[0] if ahead else year) + 1, "host": club(st["hosts"][ahead[0]]) if ahead else None, "bid": (st.get("bid") or {}).get("level", ""), "fund": round(float(c.get("fund") or 0), 1),
            "costs": {k: round(v * idx, 1) for k, v in BIDS.items()}, "income": round(INCOME * idx, 1), "you": row({"team": me, **_club_case(s, st, me)}) if me in _teams(s) else None,
            "rivals": [row(r) for r in _rivals(s, st, year)] if not done else [], "days": max(0, (_on(s, DECIDE) - day).days) if day else 0}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do, i = _state(s), str(body.get("do") or ""), str(body.get("player_id") or "")
    if do == "push":
        if st["named"] or not _held(_season(s)):
            raise ValueError("The vote is closed.")
        if not any(str(p.id) == i for p in _teams(s)[_uid(s)].roster):
            raise ValueError("He does not play for you.")
        st["push"] = "" if st["push"] == i else i
        return {"ok": True, "message": "Your fans are voting for him." if st["push"] else "You push nobody."}
    if do in ("rest", "events"):
        m = st["mine"].get(i)
        if m is None or st["night"]:
            raise ValueError("It is too late to change that.")
        if do == "rest":
            m["rest"] = bool(body.get("rest"))
            return {"ok": True, "message": "He stays home and rests." if m["rest"] else "He goes."}
        ev = [k for k in (body.get("events") or []) if k in EVENTS]
        if len(ev) > 2:
            raise ValueError("Two events at most.")
        m["events"] = ev
        return {"ok": True}
    if do == "seen":
        st["seen"] = True
        return {"ok": True}
    if do == "bid":
        H = _hosting(s, st, lambda t: {"id": t}, _today(s))
        lvl = str(body.get("level") or "")
        if not H["open"]:
            raise ValueError("The league has already chosen.")
        if lvl and lvl not in BIDS:
            raise ValueError("Pick one of the three offers.")
        if lvl and H["fund"] < H["costs"][lvl]:
            raise ValueError("The building fund does not have that much.")
        st["bid"] = {"year": H["year"] - 1, "level": lvl} if lvl else None
        return {"ok": True, "message": "Your offer is in." if lvl else "Offer taken back."}
    raise ValueError("Unknown action.")
