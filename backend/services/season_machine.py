"""The season machine: it plays the rest of the season 2,000 times and counts what happened.

It uses the game's own team strength (lines, pairs, goalies, tactics, injuries) and the win rates measured from the
real engine, so its odds are honest. On top of that you can ask "what if": a trade, or an injury, before it happens.

State: ``session.machine`` = {"for", "season", "line": [[day, playoff %, cup %]]}. Everything else is worked out on request.
"""
from __future__ import annotations

import copy
import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

RUNS = 2000
LINE_RUNS = 500
HOME, SLOPE = 0.09, 3.08       # measured: 4,934 real engine games, win chance against strength gap
OT = 0.15                      # share of games that hand the loser a point
DOUBT = 0.045                  # nobody knows a club's true strength: spread per run
_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def live(s: Any) -> bool:
    return str(getattr(s, "phase", "")) in ("preseason", "regular") and bool(_slots(s))


def _slots(s: Any) -> List[Tuple[int, str, str]]:
    cur = int(getattr(s, "calendar_cursor", 0) or 0)
    return [(int(g.day), str(g.home_id), str(g.away_id)) for g in getattr(s, "schedule", None) or [] if not g.is_playoff and int(g.day) >= cur]


# ------------------------------------------------------------------ how good is everybody
def _fit(p: Any) -> Any:
    from app.sim_engine.entities.player import InjuryStatus

    q = copy.copy(p)
    q._world_injury_games_remaining = 0
    if getattr(p, "health", None) is not None:
        q.health = copy.copy(p.health)
        q.health.injury_status = InjuryStatus.HEALTHY
    return q


def _view(t: Any, out: set = frozenset(), into: Tuple[Any, ...] = (), fit: bool = False) -> Any:
    v = copy.copy(t)
    men = [p for p in list(t.roster) + list(into) if str(p.id) not in out]
    v.roster = [_fit(p) if fit and int(getattr(p, "_world_injury_games_remaining", 0) or 0) > 0 else p for p in men]
    return v


def _strengths(s: Any, moves: Dict[str, Tuple[set, Tuple[Any, ...]]]) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, int]]:
    """Strength today, strength with everyone healthy, and how many games until then."""
    sim = s.sim
    keep = sim.rng.getstate() if hasattr(getattr(sim, "rng", None), "getstate") else None
    now, fit, back = [], [], {}
    for tid, t in _teams(s).items():
        out, into = moves.get(tid, (set(), ()))
        a = _view(t, out, into) if tid in moves else t
        hurt = sorted(int(getattr(p, "_world_injury_games_remaining", 0) or 0) for p in a.roster if int(getattr(p, "_world_injury_games_remaining", 0) or 0) > 0 and _ce()._player_ovr(p) >= 78)
        back[tid] = hurt[len(hurt) // 2] if hurt else 0
        now.append(a)
        fit.append(_view(a, fit=True) if hurt else a)
    had = getattr(sim, "_depth_comp_cache", None)
    try:
        sim._depth_comp_cache = _settled(sim, _teams(s), moves, now, fit)
        m = sim._build_strength_map(now)
        f = sim._build_strength_map(fit)
    finally:
        sim._depth_comp_cache = had
        if keep is not None:
            sim.rng.setstate(keep)
    return m, f, back


def _settled(sim: Any, T: Dict[str, Any], moves: Dict[str, Any], *views: List[Any]) -> Dict[int, Any]:
    """New linemates need a few weeks. A question about a whole season must not charge that rust in every game,
    so a changed club keeps the chemistry its lines have today."""
    out: Dict[int, Any] = {}
    if not hasattr(sim, "_roster_depth_components_build"):
        return out
    for tid in moves:
        if tid not in T:
            continue
        old = sim._roster_depth_components_build(T[tid])
        for v in {id(x): x for rows in views for x in rows if str(getattr(x, "team_id", getattr(x, "id", ""))) == tid}.values():
            out[id(v)] = (v, {**sim._roster_depth_components_build(v), "f_chem": old["f_chem"], "d_chem": old["d_chem"]})
    return out


# ------------------------------------------------------------------ the runs
def _p(gap: float) -> float:
    return 1.0 / (1.0 + math.exp(-(HOME + SLOPE * gap)))


def _bracket(order: Dict[str, List[Tuple[float, str]]], recs: Dict[str, Any]) -> List[List[Tuple[str, str]]]:
    """Per conference the four first-round pairs, in bracket order."""
    out = []
    for conf in sorted(order):
        rows = order[conf]
        divs: Dict[str, List[str]] = {}
        for _, t in rows:
            divs.setdefault(recs[t].division, []).append(t)
        tops = [divs[d][:3] for d in divs]
        inside = {t for x in tops for t in x}
        wild = [t for _, t in rows if t not in inside][:2]
        if len(tops) != 2 or len(wild) < 2 or any(len(x) < 3 for x in tops):
            top = [t for _, t in rows[:8]]
            out.append([(top[0], top[7]), (top[3], top[4]), (top[1], top[6]), (top[2], top[5])])
            continue
        out.append([(tops[0][0], wild[1]), (tops[0][1], tops[0][2]), (tops[1][0], wild[0]), (tops[1][1], tops[1][2])])
    return out


def _series(a: str, b: str, st: Dict[str, float], rnd: Any) -> str:
    g = st[a] - st[b]
    home, away = _p(g), 1.0 - _p(-g)
    p = (4 * home + 3 * away) / 7
    # chance to win four of seven at p a game
    q = 1 - p
    return a if rnd() < p ** 4 * (1 + 4 * q + 10 * q * q + 20 * q ** 3) else b


def play(s: Any, moves: Optional[Dict[str, Tuple[set, Tuple[Any, ...]]]] = None, runs: int = RUNS, keep: bool = True, extra: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    recs = {str(k): r for k, r in s.standings.records.items()}
    slots = _slots(s)
    now, fit, back = _strengths(s, moves or {})
    n: Dict[str, int] = {t: 0 for t in recs}
    games = []
    for i, (_, h, a) in enumerate(slots):
        if h not in recs or a not in recs:
            continue
        gap = (now if n[h] < back.get(h, 0) else fit)[h] - (now if n[a] < back.get(a, 0) else fit)[a]
        n[h] += 1
        n[a] += 1
        games.append((h, a, gap))
    seed = random.Random(f"{getattr(s, 'session_id', '')}|{getattr(s, 'season_calendar_year', 0)}|{getattr(s, 'calendar_cursor', 0)}")
    rnd, gauss, exp = seed.random, seed.gauss, math.exp
    ids = list(recs)
    base = {t: float(recs[t].points) + (extra or {}).get(t, 0.0) for t in ids}
    near = min(len(games), 60)
    tot = {t: [0.0, 0, 0, 0, 0] for t in ids}     # points, in, division, cup, last
    pts: Dict[str, List[int]] = {t: [] for t in ids}
    won: List[int] = []
    into: List[int] = []
    me = _uid(s)
    for _ in range(runs):
        drift = {t: gauss(0.0, DOUBT) for t in ids}
        got = dict(base)
        bits = 0
        for i, (h, a, gap) in enumerate(games):
            u, o = rnd(), rnd()
            if u * (1.0 + exp(-(HOME + SLOPE * (gap + drift[h] - drift[a])))) < 1.0:
                got[h] += 2
                if o < OT:
                    got[a] += 1
                if i < near:
                    bits |= 1 << i
            else:
                got[a] += 2
                if o < OT:
                    got[h] += 1
        order: Dict[str, List[Tuple[float, str]]] = {}
        for t in ids:
            tot[t][0] += got[t]
            pts[t].append(int(got[t]))
            order.setdefault(recs[t].conference, []).append((got[t] + rnd() * 0.9, t))
        for rows in order.values():
            rows.sort(reverse=True)
        tot[min((v, t) for rows in order.values() for v, t in rows)[1]][4] += 1
        st = {t: fit[t] + drift[t] for t in ids}
        champs, inside = [], False
        for four in _bracket(order, recs):
            for x, y in four:
                tot[x][1] += 1
                tot[y][1] += 1
                inside = inside or me in (x, y)
            tot[four[0][0]][2] += 1
            tot[four[2][0]][2] += 1
            w = [_series(x, y, st, rnd) for x, y in four]
            champs.append(_series(_series(w[0], w[1], st, rnd), _series(w[2], w[3], st, rnd), st, rnd))
        if len(champs) == 2:
            tot[_series(champs[0], champs[1], st, rnd)][3] += 1
        won.append(bits)
        into.append(1 if inside else 0)
    out = {t: {"pts": tot[t][0] / runs, "in": 100 * tot[t][1] / runs, "div": 100 * tot[t][2] / runs, "cup": 100 * tot[t][3] / runs, "last": 100 * tot[t][4] / runs} for t in ids}
    return {"clubs": out, "mine": pts.get(me, []) if keep else [], "won": won, "into": into, "games": games[:near], "days": [d for d, h, a in slots if h in recs and a in recs][:near], "runs": runs, "strength": fit}


def _key(s: Any) -> str:
    return "|".join(map(str, (getattr(s, "session_id", ""), getattr(s, "season_calendar_year", 0), getattr(s, "calendar_cursor", 0), sum(r.gp for r in s.standings.records.values()))))


def _sign(s: Any) -> Any:
    """Changes when a roster or an injury does."""
    return tuple(sorted((tid, len(t.roster), sum(hash(str(p.id)) % 100003 + int(getattr(p, "_world_injury_games_remaining", 0) or 0) for p in t.roster)) for tid, t in _teams(s).items()))


def base(s: Any) -> Dict[str, Any]:
    k, sig = _key(s), _sign(s)
    hit = _CACHE.get(k)
    if hit is None or hit[0] != sig:
        if len(_CACHE) > 6:
            _CACHE.clear()
        hit = _CACHE[k] = (sig, play(s))
    return hit[1]


# ------------------------------------------------------------------ once a day
def tick(s: Any) -> None:
    """Once a week the line of your season gets a new point."""
    if not live(s) or _uid(s) not in _teams(s):
        return
    st, day = state(s), int(getattr(s, "calendar_cursor", 0) or 0)
    if st["line"] and day - st["line"][-1][0] < 7:
        return
    got = play(s, runs=LINE_RUNS, keep=False)["clubs"].get(_uid(s))
    if got:
        st["line"].append([day, round(got["in"]), round(got["cup"], 1)])


def state(s: Any) -> Dict[str, Any]:
    st, season = getattr(s, "machine", None), int(getattr(s, "season_calendar_year", 0) or 0)
    if not isinstance(st, dict) or st.get("for") != _uid(s) or st.get("season") != season:
        st = s.machine = {"for": _uid(s), "season": season, "line": []}
    return st


# ------------------------------------------------------------------ the desk
def _nick(t: Any) -> str:
    return str(getattr(t, "name", "") or "")


def _swing(b: Dict[str, Any], i: int) -> Tuple[float, float]:
    """Your playoff chance after a home win, and after an away win."""
    yes = [k for w, k in zip(b["won"], b["into"]) if w >> i & 1]
    no = [k for w, k in zip(b["won"], b["into"]) if not w >> i & 1]
    return (100 * sum(yes) / len(yes) if yes else 0.0, 100 * sum(no) / len(no) if no else 0.0)


def payload(s: Any, team_id: str = "") -> Dict[str, Any]:
    if not live(s):
        return {"on": False}
    from services.franchise_sim import _calendar_iso_for_day

    T, me = _teams(s), _uid(s)
    b = base(s)
    recs = {str(k): r for k, r in s.standings.records.items()}
    c = b["clubs"]
    mine, conf = c[me], recs[me].conference
    rows = sorted(({"id": t, "name": _nick(T[t]), "mine": t == me, "conf": recs[t].conference, "div": recs[t].division, "now": recs[t].points, "gp": recs[t].gp, "pts": round(v["pts"]), "in": round(v["in"]), "cup": round(v["cup"], 1), "last": round(v["last"])}
                   for t, v in c.items() if t in T), key=lambda x: (-x["pts"], -x["in"]))
    hist: Dict[int, int] = {}
    for p in b["mine"]:
        hist[p // 4 * 4] = hist.get(p // 4 * 4, 0) + 1
    ordered = sorted(b["mine"])
    # the line you need: points where half the runs got in
    level: Dict[int, List[int]] = {}
    for p, k in zip(b["mine"], b["into"]):
        level.setdefault(p, []).append(k)
    need = None
    if 3 <= mine["in"] <= 97:
        need = min((p for p in level if sum(map(sum, (level[q] for q in level if abs(q - p) <= 1))) >= 0.5 * sum(len(level[q]) for q in level if abs(q - p) <= 1)), default=None)
    own, root = [], []
    first = b["days"][0] if b["days"] else 0
    for i, (h, a, gap) in enumerate(b["games"]):
        yes, no = _swing(b, i)
        row = {"day": b["days"][i], "iso": str(_calendar_iso_for_day(s, b["days"][i])), "home": _nick(T[h]), "away": _nick(T[a]), "p": round(100 * _p(gap))}
        if me in (h, a):
            own.append({**row, "mine_home": h == me, "win": round(yes if h == me else no), "lose": round(no if h == me else yes), "p": row["p"] if h == me else 100 - row["p"]})
        elif b["days"][i] <= first + 1 and conf in (recs[h].conference, recs[a].conference) and abs(yes - no) >= 3:
            root.append({**row, "club": row["home"] if yes > no else row["away"], "over": row["away"] if yes > no else row["home"], "gain": round(abs(yes - no))})
    root.sort(key=lambda x: -x["gain"])
    other = T.get(str(team_id)) if str(team_id) != me else None
    return {"on": True, "runs": b["runs"], "gp": recs[me].gp, "left": sum(1 for _, h, a in _slots(s) if me in (h, a)), "me": {k: round(v, 1) if k == "cup" else round(v) for k, v in mine.items()}, "low": ordered[len(ordered) // 10], "high": ordered[-1 - len(ordered) // 10],
            "hist": [{"from": k, "n": n, "in": bool(need is None and mine["in"] > 50 or need is not None and k + 2 >= need)} for k, n in sorted(hist.items())], "need": need, "clubs": rows, "conf": conf, "own": own[:5], "root": root[:3],
            "line": state(s)["line"], "men": _men(T[me]), "their": _men(other) if other is not None else [], "their_id": str(team_id) if other is not None else ""}


def _men(t: Any) -> List[Dict[str, Any]]:
    ce = _ce()
    return sorted(({"id": str(p.id), "name": ce._player_name(p), "pos": ce._player_pos(p), "ovr": round(ce._player_ovr(p))} for p in t.roster), key=lambda x: (-x["ovr"], x["name"]))


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    if not live(s):
        return {"ok": False, "message": "The machine runs from September to the last game of the season."}
    T, me = _teams(s), _uid(s)
    give = {str(x) for x in body.get("give") or []}
    get = {str(x) for x in body.get("get") or []}
    lose = {str(x) for x in body.get("hurt") or []}
    moves: Dict[str, Tuple[set, Tuple[Any, ...]]] = {}
    gone = [p for p in T[me].roster if str(p.id) in give]
    come: List[Any] = []
    for tid, t in T.items():
        got = [p for p in t.roster if str(p.id) in get]
        if tid != me and got:
            come += got
            moves[tid] = ({str(p.id) for p in got}, tuple(gone) if len(moves) == 0 else ())
    if not gone and not come and not lose:
        return {"ok": False, "message": "Pick a player first."}
    moves[me] = (give | lose, tuple(come))
    b = base(s)["clubs"][me]
    r = play(s, moves, keep=False)["clubs"]
    keep = {k: [round(b[k], 1 if k == "cup" else 0), round(r[me][k], 1 if k == "cup" else 0)] for k in ("pts", "in", "cup")}
    ce = _ce()
    names = lambda ps: ", ".join(ce._player_name(p) for p in ps)  # noqa: E731
    parts = [f"{names(come)} in" if come else "", f"{names(gone)} out" if gone else "", f"{names([p for p in T[me].roster if str(p.id) in lose])} hurt for the season" if lose else ""]
    return {"ok": True, "message": "", "result": {**keep, "text": ", ".join(x for x in parts if x)}}
