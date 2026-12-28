"""The other road: take back one decision and see what your season would look like today.

The games since that day really happened. With the other players the chance to win each of them was a bit higher or lower,
so each real result has a known chance to have gone the other way. Added up, that is how many points the decision cost or won.
The rest of the season is then played by the season machine from those points. Nothing in the save changes.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from services import season_machine as sm
from services.hindsight import _ce, _season, _teams, _uid, state

MIN_GAMES = 5
CLOSE = {1: 1.6, 2: 1.0}          # a one-goal game turns more easily than a blowout


def _games(s: Any, year: int, day: int) -> List[Dict[str, Any]]:
    book = ((getattr(s, "box_score_book", None) or {}).get("seasons") or {}).get(str(year)) or {}
    rows = [g for g in (book.get("games") or {}).values() if g.get("scope") == "regular_season" and int(g.get("day") or 0) >= day]
    return sorted(rows, key=lambda g: int(g["day"]))


def _moves(s: Any, x: Dict[str, Any]) -> Tuple[Dict[str, Tuple[set, Tuple[Any, ...]]], List[Any], List[Any], List[str]]:
    """Who changes club when the decision is taken back: moves, men in, men out, and what is left out."""
    me, T = _uid(s), _teams(s)
    where = {str(p.id): (tid, p) for tid, t in T.items() for p in t.roster}
    take, send = (x["got"], x["gave"]) if x["kind"] == "refused" else (x["gave"], x["got"])
    out: Dict[str, set] = {}
    into: Dict[str, List[Any]] = {}
    come: List[Any] = []
    gone: List[Any] = []
    skip: List[str] = []
    for a in take:
        tid, p = where.get(a["id"], ("", None))
        if p is None or tid == me:
            if tid != me:
                skip.append(f"a round {a['round']} pick" if a.get("pick") else a["name"])
            continue
        come.append(p)
        out.setdefault(tid, set()).add(a["id"])
        into.setdefault(me, []).append(p)
    for a in send:
        tid, p = where.get(a["id"], ("", None))
        if tid != me:
            skip.append(f"a round {a['round']} pick" if a.get("pick") else a["name"])
            continue
        gone.append(p)
        out.setdefault(me, set()).add(a["id"])
        into.setdefault(x["club"], []).append(p)
    return {t: (out.get(t, set()), tuple(into.get(t, ()))) for t in {*out, *into} if t in T}, come, gone, skip


def _turn(g: Dict[str, Any], was: Dict[str, float], now: Dict[str, float]) -> Tuple[float, int]:
    """Chance that this real result goes the other way, and for whom (+1 home, -1 away)."""
    h, a = str(g["home"]), str(g["away"])
    if h not in was or a not in was or int(g["hg"]) == int(g["ag"]):
        return 0.0, 0
    p0, p1 = sm._p(was[h] - was[a]), sm._p(now[h] - now[a])
    if int(g["hg"]) > int(g["ag"]):
        return max(0.0, (p0 - p1) / p0), -1
    return max(0.0, (p1 - p0) / (1 - p0)), 1


def walk(s: Any, key: str) -> Dict[str, Any]:
    x = next((i for i in state(s)["items"] if i["key"] == key), None)
    if x is None:
        raise ValueError("This decision cannot be replayed.")
    me, T, year = _uid(s), _teams(s), _season(s)
    start = int(x["day"]) - year * 400
    games = _games(s, year, max(0, start))
    past = False
    if sum(me in (str(g["home"]), str(g["away"])) for g in games) < MIN_GAMES:
        games, past = _games(s, year - 1, max(0, int(x["day"]) - (year - 1) * 400)), True
        if sum(me in (str(g["home"]), str(g["away"])) for g in games) < MIN_GAMES:
            raise ValueError(f"Your team has to play {MIN_GAMES} games first.")
    moves, come, gone, skip = _moves(s, x)
    if not come and not gone:
        raise ValueError("None of these players are on an NHL roster today, so there is nothing to replay.")
    _, was, _ = sm._strengths(s, {})
    _, now, _ = sm._strengths(s, moves)

    mine = [g for g in games if me in (str(g["home"]), str(g["away"]))]
    weight = lambda g: CLOSE.get(abs(int(g["hg"]) - int(g["ag"])), 0.3)  # noqa: E731
    mean = sum(map(weight, games)) / len(games)
    shift: Dict[str, float] = dict.fromkeys(T, 0.0)
    turned = []
    for g in games:
        f, side = _turn(g, was, now)
        if f <= 0:
            continue
        f = min(0.9, f * weight(g) / mean)
        late = bool(g.get("ot") or g.get("so"))
        win, lose = (str(g["home"]), str(g["away"])) if side > 0 else (str(g["away"]), str(g["home"]))
        shift[win] += f * (1.0 if late else 2.0)              # an overtime loser already had one point
        shift[lose] -= f * (1.0 if late else 2.0 - sm.OT)
        if me in (win, lose):
            home = str(g["home"]) == me
            turned.append({"p": f, "iso": str(g["iso"]), "vs": str(getattr(T.get(str(g["away" if home else "home"])), "name", "")), "home": home, "us": int(g["hg" if home else "ag"]), "them": int(g["ag" if home else "hg"]), "win": win == me})
    d = shift[me]
    good = d > 0                      # name games only when at least one probably changed
    turned = sorted((t for t in turned if t["win"] == good), key=lambda t: -t["p"])
    turned = turned[:min(5, int(sum(t["p"] for t in turned) + 0.5))]

    out: Dict[str, Any] = {"key": key, "points": round(d, 1), "games": len(mine), "past": past, "turned": sorted(turned, key=lambda t: t["iso"]), "skip": skip, "odds": None, "place": None,
                           "come": [_ce()._player_name(p) for p in come], "gone": [_ce()._player_name(p) for p in gone]}
    from services.player_rankings import _cap

    out["cap"] = round(sum(map(_cap, come)) - sum(map(_cap, gone)), 1)
    rival = T.get(x["club"])
    out["rival"] = {"name": str(getattr(rival, "name", "")), "points": round(shift.get(x["club"], 0.0), 1)} if rival is not None and x["club"] in moves else None
    if not past and sm.live(s):
        b, r = sm.base(s)["clubs"][me], sm.play(s, moves, keep=False, extra=shift)["clubs"][me]
        out["odds"] = {k: [round(b[k], 1 if k == "cup" else 0), round(r[k], 1 if k == "cup" else 0)] for k in ("pts", "in", "cup")}
    else:
        out["place"] = _place(s, year - 1 if past else year, shift)
    return out


def _place(s: Any, year: int, shift: Dict[str, float]) -> Optional[Dict[str, Any]]:
    """The final table of a finished season, for real and on the other road."""
    recs, me = s.standings.records, _uid(s)
    pts = {str(t): 0.0 for t in recs}
    for g in _games(s, year, 0):
        h, a, hg, ag = str(g["home"]), str(g["away"]), int(g["hg"]), int(g["ag"])
        win, lose = (h, a) if hg > ag else (a, h)
        if win in pts and lose in pts:
            pts[win] += 2
            pts[lose] += 1 if g.get("ot") or g.get("so") else 0
    conf = {str(t): r.conference for t, r in recs.items()}
    rank = lambda v: 1 + sum(v[t] > v[me] for t in v if t != me and conf[t] == conf[me])  # noqa: E731
    then = {t: v + shift.get(t, 0.0) for t, v in pts.items()}
    return {"pts": [round(pts[me]), round(then[me])], "rank": [rank(pts), rank(then)], "conf": str(conf[me])}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    return {"ok": True, "message": "", "result": walk(s, str(body.get("key") or ""))}
