"""Moneyball: the GM builds one number out of the stats he believes in, and the game tells him if it works.

Each ingredient is measured per hour of ice time and compared within the position (forwards with forwards, defenders with
defenders). The mix gives every regular a 1 to 99 number. The test is an honest one: rank the league with last season's
stats (or this season's first half), then see how the men it liked have done since, next to the men with the most points.

State: ``session.moneyball`` {"name", "mix": {key: 1..5}, "book": {year: {pid: line}}, "half": {"season", "lines"}}.
"""
from __future__ import annotations

import bisect
import logging
import statistics as stat
from typing import Any, Callable, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

MIN_GP, HALF_AT, MIN_SINCE = 20, 40, 12
KEEP = ("gp", "g", "a", "pts", "sog", "pim", "hit", "blk", "toi_sec", "ppg", "ppa", "cf", "ca", "xgf", "xga", "ixg", "xa", "gf_on", "ga_on", "primary_assists")


def _hr(x: Dict[str, float], k: str) -> float:
    return x[k] / max(1.0, x["toi_sec"]) * 3600


def _share(x: Dict[str, float], a: str, b: str) -> float:
    return x[a] / (x[a] + x[b]) if x[a] + x[b] > 0 else 0.5


STATS: Dict[str, Tuple[str, str, Callable[[Dict[str, float]], float]]] = {
    "goals": ("Goals", "Goals per hour on the ice", lambda x: _hr(x, "g")),
    "setups": ("First assists", "The pass right before the goal", lambda x: _hr(x, "primary_assists")),
    "shots": ("Shots", "Shots on goal per hour", lambda x: _hr(x, "sog")),
    "danger": ("Dangerous chances", "How good his own chances are, scored or not", lambda x: _hr(x, "ixg")),
    "vision": ("Passes to danger", "How good the chances he sets up are", lambda x: _hr(x, "xa")),
    "puck": ("Puck control", "His team's share of all shots with him on the ice", lambda x: _share(x, "cf", "ca")),
    "tilt": ("Chance control", "His team's share of the good chances with him on the ice", lambda x: _share(x, "xgf", "xga")),
    "won": ("Goals won", "His team's share of the goals with him on the ice", lambda x: _share(x, "gf_on", "ga_on")),
    "power": ("Power play", "Power play points per game", lambda x: (x["ppg"] + x["ppa"]) / max(1.0, x["gp"])),
    "hits": ("Hits", "Hits per hour", lambda x: _hr(x, "hit")),
    "blocks": ("Blocked shots", "Blocked shots per hour", lambda x: _hr(x, "blk")),
    "clean": ("Stays out of the box", "Few penalty minutes", lambda x: -_hr(x, "pim")),
    "trust": ("Ice time", "How much his coach uses him", lambda x: x["toi_sec"] / max(1.0, x["gp"])),
}
READY = (("Scorers", {"goals": 4, "danger": 3, "power": 2}), ("Drivers", {"tilt": 5, "puck": 3, "vision": 3}), ("Old school", {"hits": 4, "blocks": 4, "won": 3}))


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "moneyball", None)
    if not isinstance(st, dict):
        st = s.moneyball = {"name": "My number", "mix": dict(READY[0][1]), "book": {}, "half": None}
    return st


def _line(r: Dict[str, Any]) -> Dict[str, float]:
    return {k: round(float(r.get(k) or 0), 2) for k in KEEP} | {"d": 1.0 if str(r.get("position") or "").upper() in ("D", "LD", "RD") else 0.0}


def _live(s: Any) -> Dict[str, Dict[str, float]]:
    return {str(k): _line(r) for k, r in (getattr(s, "player_season_stats", None) or {}).items()
            if isinstance(r, dict) and str(r.get("position") or "").upper() != "G" and float(r.get("gp") or 0) > 0 and float(r.get("toi_sec") or 0) > 0}


def close_season(s: Any, year: int) -> None:
    """Called when the season's ledger is archived, before it is wiped."""
    st = state(s)
    rows = {k: x for k, x in _live(s).items() if x["gp"] >= MIN_GP}
    if rows:
        st["book"][str(year)] = rows
        for old in sorted(st["book"], key=int)[:-2]:
            del st["book"][old]


def tick(s: Any) -> None:
    """Keeps a copy of the first half of the season, so the number can be tested in the very first year."""
    if str(getattr(s, "phase", "")) != "regular":
        return
    st = state(s)
    if (st["half"] or {}).get("season") == _season(s):
        return
    rec = [int(r.gp) for r in getattr(getattr(s, "standings", None), "records", {}).values()]
    if rec and stat.median(rec) >= HALF_AT:
        st["half"] = {"season": _season(s), "lines": {k: x for k, x in _live(s).items() if x["gp"] >= MIN_GP}}


# ------------------------------------------------------------------ the number
def _score(lines: Dict[str, Dict[str, float]], mix: Dict[str, int]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for d in (0.0, 1.0):
        rows = {k: x for k, x in lines.items() if x["d"] == d}
        if len(rows) < 12:
            continue
        tot = dict.fromkeys(rows, 0.0)
        for key, w in mix.items():
            f = STATS[key][2]
            v = {k: f(x) for k, x in rows.items()}
            m, sd = stat.fmean(v.values()), stat.pstdev(v.values()) or 1.0
            for k in rows:
                tot[k] += w * max(-3.0, min(3.0, (v[k] - m) / sd))
        sd = stat.pstdev(tot.values()) or 1.0
        out.update({k: max(1.0, min(99.0, 50 + 17 * t / sd)) for k, t in tot.items()})
    return out


def _regulars(lines: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    need = min(MIN_GP, max(5, 0.4 * max((x["gp"] for x in lines.values()), default=0)))
    return {k: x for k, x in lines.items() if x["gp"] >= need}


def _minus(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
    return {k: a[k] - b[k] if k != "d" else a["d"] for k in a}


def _test(s: Any, mix: Dict[str, int], live: Dict[str, Dict[str, float]]) -> Optional[Dict[str, Any]]:
    st = state(s)
    half, last = st["half"], str(_season(s) - 1)
    then: Dict[str, Dict[str, float]] = {}
    since: Dict[str, Dict[str, float]] = {}
    when = ""
    if last in st["book"]:
        then, when = st["book"][last], "last season"
        since = {k: x for k, x in live.items() if x["gp"] >= MIN_SINCE}
    if sum(k in since for k in then) < 150 and half and half["season"] == _season(s):
        then, when = half["lines"], "the first half of this season"
        since = {k: _minus(x, then[k]) for k, x in live.items() if k in then and x["gp"] - then[k]["gp"] >= MIN_SINCE}
    if sum(k in since for k in then) < 150:
        years = sorted(st["book"], key=int)
        if len(years) < 2:
            return None
        then, since, when = st["book"][years[-2]], st["book"][years[-1]], f"{years[-2]}-{int(years[-2]) % 100 + 1}"
    mine = _score(then, mix)

    def group(rank: Dict[str, float]) -> List[str]:
        out: List[str] = []
        for d, n in ((0.0, 40), (1.0, 20)):       # the same number of forwards and defenders in both groups
            out += sorted((k for k in rank if k in since and then[k]["d"] == d), key=lambda k: -rank[k])[:n]
        return out

    def won(ids: List[str]) -> float:
        gf, ga = sum(since[k]["gf_on"] for k in ids), sum(since[k]["ga_on"] for k in ids)
        return round(100 * gf / max(1.0, gf + ga), 1)

    a, b = won(group(mine)), won(group({k: then[k]["pts"] / max(1.0, then[k]["gp"]) for k in mine}))
    return {"when": when, "mine": a, "points": b, "all": won([k for k in mine if k in since]), "better": a >= b + 0.1, "same": abs(a - b) < 0.1}


def _limit(s: Any) -> Tuple[int, int]:
    try:
        from services import club_building as cb

        lv = int(cb.ensure(s)["clubs"][_uid(s)]["rooms"]["data"]["level"])
    except Exception:
        lv = 3
    return lv + 2, lv


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = state(s)
    mix = {k: max(1, min(5, int(v))) for k, v in (body.get("mix") or {}).items() if k in STATS and int(v or 0) > 0}
    top, lv = _limit(s)
    if not mix:
        raise ValueError("Pick at least one ingredient.")
    if len(mix) > top:
        raise ValueError(f"Your analytics room is level {lv}. It can handle {top} ingredients.")
    st["mix"], st["name"] = mix, (str(body.get("name") or "").strip()[:22] or "My number")
    return {"ok": True, "message": f"{st['name']} is ready."}


def payload(s: Any) -> Dict[str, Any]:
    from services.player_rankings import _cap
    from services.trade_trees import _face

    ce, st, live = _ce(), state(s), _live(s)
    now, when = _regulars(live), "this season"
    if len(now) < 200 or max(x["gp"] for x in now.values()) < 10:
        years = sorted(st["book"], key=int)
        now, when = (st["book"][years[-1]], "last season") if years else ({}, "")
    top, lv = _limit(s)
    out: Dict[str, Any] = {"name": st["name"], "mix": st["mix"], "limit": top, "room": lv, "when": when, "stats": [{"key": k, "name": v[0], "line": v[1]} for k, v in STATS.items()],
                           "ready": [{"name": n, "mix": {k: w for k, w in list(m.items())[:top]}} for n, m in READY], "test": None, "league": [], "bargains": [], "mine": []}
    if not now:
        return out
    num = _score(now, st["mix"])
    rows: List[Dict[str, Any]] = []
    for tid, t in ((str(k), v) for k, v in (getattr(s, "team_by_id", None) or {}).items()):
        for p in getattr(t, "roster", None) or []:
            pid = str(p.id)
            if pid in num:
                rows.append({"p": p, "id": pid, "tid": tid, "club": t.name, "num": num[pid], "cap": _cap(p), "elc": bool(ce.has_true_elc_contract(p)) or _cap(p) <= 0, "x": now[pid]})
    # What clubs pay for a number like his: the middle salary of the 31 closest veterans at his position.
    for d in (0.0, 1.0):
        paid = sorted((r["num"], r["cap"]) for r in rows if r["x"]["d"] == d and not r["elc"] and r["cap"] > 0)
        nums, caps = [a for a, _ in paid], [b for _, b in paid]
        for r in rows:
            if r["x"]["d"] == d and paid:
                i = bisect.bisect_left(nums, r["num"])
                lo = max(0, min(i - 15, len(paid) - 31))
                r["worth"] = stat.median(caps[lo:lo + 31])
    order = {r["id"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: -r["num"]))}

    def show(r: Dict[str, Any]) -> Dict[str, Any]:
        p, x = r["p"], r["x"]
        return {"id": r["id"], "name": ce._player_name(p), "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)), "club": r["club"], "club_id": r["tid"], "mine": r["tid"] == _uid(s), "num": round(r["num"]), "rank": order[r["id"]],
                "cap": round(r["cap"], 1), "worth": round(r.get("worth", 0.0), 1), "years": int(ce._contract_years_remaining(p) or 0), "elc": r["elc"], "line": f"{x['g']:.0f} goals, {x['a']:.0f} assists in {x['gp']:.0f} games", "face": _face(p)}

    rows.sort(key=lambda r: -r["num"])
    deals = sorted((r for r in rows if not r["elc"] and r["tid"] != _uid(s) and r["cap"] > 0 and r["num"] >= 55), key=lambda r: r["cap"] - r.get("worth", 0.0))
    out.update(league=[show(r) for r in rows[:10]], bargains=[show(r) for r in deals[:8] if r["worth"] - r["cap"] >= 0.5], mine=[show(r) for r in rows if r["tid"] == _uid(s)], of=len(rows), test=_test(s, st["mix"], live))
    return out
