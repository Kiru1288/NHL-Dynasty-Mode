"""The long view: where every club finished in every season of your career, and a time capsule you open years later.

The chart is read from the season book; nothing here changes a season. The capsule holds your guesses and a list of the
men you have today. It stays shut for three or five years. Then it opens, the guesses are checked, and you see where
everybody ended up.

State: ``session.capsule`` {"for", "sealed": {...} or None, "opened": [...]}.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

YEARS = (3, 5)
KEEP = 3                     # how many men you name who will still be here


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _label(y: int) -> str:
    return f"{y}-{str(y + 1)[-2:]}"


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): t for k, t in (getattr(s, "team_by_id", None) or {}).items()}


def _name(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "name", "") or "Player")


def _ovr(p: Any) -> int:
    from services.contract_economy import _player_ovr

    return int(round(float(_player_ovr(p))))


def _book(s: Any) -> Dict[int, Dict[str, Any]]:
    """Finished seasons only: a season counts once its Cup is won."""
    from services.legacy_hall import ensure_legacy

    return {int(y): x for y, x in sorted((ensure_legacy(s).get("seasons") or {}).items(), key=lambda z: int(z[0])) if x.get("standings") and x.get("champion_id")}


def _live(s: Any) -> Dict[str, Dict[str, int]]:
    rows = getattr(getattr(s, "standings", None), "records", None) or {}
    out = {}
    for tid, r in rows.items():
        w, l, o = (int(getattr(r, k, 0) or 0) for k in ("wins", "losses", "otl"))
        out[str(tid)] = {"pts": 2 * w + o, "gp": w + l + o, "w": w}
    order = sorted(out, key=lambda t: (-out[t]["pts"] / max(1, out[t]["gp"]), -out[t]["w"]))
    return {t: {**out[t], "rank": i + 1} for i, t in enumerate(order)}


def _mine(s: Any) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for st in (getattr(s, "gm_career", None) or {}).get("stints") or []:
        for x in st.get("seasons") or []:
            out[int(x.get("season") or 0)] = str(st.get("team_id"))
    return out


def chart(s: Any) -> Dict[str, Any]:
    book, teams, uid = _book(s), _teams(s), _uid(s)
    years = list(book)
    live = _live(s) if _season(s) not in book else {}
    now = bool(live) and str(getattr(s, "phase", "")) in ("regular", "playoffs") and max((r["gp"] for r in live.values()), default=0) >= 10
    clubs = []
    for tid, t in teams.items():
        rows = [book[y]["standings"].get(tid) or {} for y in years]
        ranks: List[Optional[int]] = [int(r["league_rank"]) if r.get("league_rank") else None for r in rows]
        pts = [int(r.get("pts") or 0) for r in rows]
        if now:
            ranks.append(live.get(tid, {}).get("rank"))
        have = [r for r in ranks[: len(years)] if r]
        clubs.append({
            "id": tid, "abbr": str(getattr(t, "abbreviation", "") or getattr(t, "abbr", "") or ""), "name": str(getattr(t, "name", "") or "Team"),
            "ranks": ranks, "pts": pts, "cups": [y for y in years if str(book[y].get("champion_id")) == tid],
            "finals": sum(1 for y in years if str(book[y].get("finalist_id")) == tid), "playoffs": sum(1 for r in rows if r.get("made_playoffs")),
            "best": min(have, default=None), "worst": max(have, default=None), "total": sum(pts), "mine": tid == uid,
        })
    out: Dict[str, Any] = {"years": [{"y": y, "label": _label(y)} for y in years] + ([{"y": _season(s), "label": "Now"}] if now else []),
                           "clubs": clubs, "ran": {str(y): t for y, t in _mine(s).items()}, "stories": []}
    if len(years) >= 2:
        top = max(clubs, key=lambda c: (3 * len(c["cups"]) + c["finals"], c["total"]))
        moves = [(c["ranks"][len(years) - 1] - c["ranks"][0], c) for c in clubs if c["ranks"][0] and c["ranks"][len(years) - 1]]
        n = len(years)
        out["stories"].append({"id": top["id"], "title": "Club of the era", "text": f"{len(top['cups'])} Cup{'s' if len(top['cups']) != 1 else ''} and {top['total']} points in {n} seasons"})
        if moves:
            up, down = min(moves, key=lambda m: m[0]), max(moves, key=lambda m: m[0])
            if up[0] < 0:
                out["stories"].append({"id": up[1]["id"], "title": "Biggest climb", "text": f"From {_nth(up[1]['ranks'][0])} to {_nth(up[1]['ranks'][n - 1])}"})
            if down[0] > 0:
                out["stories"].append({"id": down[1]["id"], "title": "Biggest fall", "text": f"From {_nth(down[1]['ranks'][0])} to {_nth(down[1]['ranks'][n - 1])}"})
    return out


def _nth(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


# ------------------------------------------------------------------ the capsule
def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "capsule", None)
    if not isinstance(st, dict):
        st = {"sealed": None, "opened": []}
        s.capsule = st
    return st


def _men(s: Any) -> List[Any]:
    t = _teams(s).get(_uid(s))
    return [p for lvl in ("roster", "ahl_roster", "prospect_pool") for p in getattr(t, lvl, None) or []]


def _where(s: Any) -> Dict[str, Any]:
    """player id -> (player, club id) for everybody in the league."""
    out = {}
    for tid, t in _teams(s).items():
        for lvl in ("prospect_pool", "echl_roster", "ahl_roster", "roster"):
            for p in getattr(t, lvl, None) or []:
                out[str(p.id)] = (p, tid)
    for p in getattr(getattr(getattr(s, "sim", None), "league", None), "free_agents", None) or []:
        out.setdefault(str(getattr(p, "id", "")), (p, ""))
    return out


def seal(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = state(s)
    if st["sealed"]:
        return {"ok": False, "message": "One capsule at a time. This one is shut."}
    ids = {str(p.id): p for p in _men(s)}
    best, stay = str(body.get("best") or ""), [x for x in dict.fromkeys(str(i) for i in body.get("stay") or []) if x in ids][:KEEP]
    club = str(body.get("club") or "")
    try:
        years, cups = int(body.get("years") or 0), int(body.get("cups"))
    except (TypeError, ValueError):
        years, cups = 0, -1
    if best not in ids or len(stay) != KEEP or club not in _teams(s) or club == _uid(s) or years not in YEARS or not 0 <= cups <= 3:
        return {"ok": False, "message": "Answer all five questions first."}
    from services.trade_trees import _face

    team = _teams(s)[_uid(s)]
    roster = sorted(getattr(team, "roster", None) or [], key=_ovr, reverse=True)
    st["sealed"] = {
        "season": _season(s), "opens": _season(s) + years, "team_id": _uid(s), "best": best, "best_name": _name(ids[best]), "stay": stay,
        "stay_names": [_name(ids[i]) for i in stay], "club": club, "cups": cups, "note": " ".join(str(body.get("note") or "").split())[:240],
        "men": [{"id": str(p.id), "name": _name(p), "ovr": _ovr(p), "age": int(getattr(p.identity, "age", 0) or 0), **_face(p)} for p in roster],
        "kids": [str(p.id) for p in _men(s)],
    }
    return {"ok": True, "message": f"Sealed. It opens in the fall of {_season(s) + years}."}


def _open(s: Any, st: Dict[str, Any]) -> None:
    c, at, uid = st["sealed"], _where(s), _uid(s)
    book = {y: x for y, x in _book(s).items() if c["season"] <= y < _season(s)}
    mine = [i for i in c["kids"] if i in at]
    top = max(mine, key=lambda i: _ovr(at[i][0]), default="")
    cups = sum(1 for x in book.values() if str(x.get("champion_id")) == c["team_id"])
    tally: Dict[str, int] = {}
    for x in book.values():
        for tid, r in x["standings"].items():
            if str(tid) != c["team_id"]:
                tally[str(tid)] = tally.get(str(tid), 0) + int(r.get("pts") or 0)
    king = max(tally, key=tally.get, default="")
    teams = _teams(s)
    nm = lambda t: str(getattr(teams.get(t), "name", "") or "nobody")  # noqa: E731
    checks = [
        {"q": "Your best player today", "said": c["best_name"], "was": _name(at[top][0]) if top else "Nobody is left", "ok": top == c["best"] or bool(top) and c["best"] in at and _ovr(at[c["best"]][0]) >= _ovr(at[top][0])},
        *({"q": "Still on your club", "said": n, "was": "Yes" if at.get(i, (None, None))[1] == c["team_id"] else "Gone", "ok": at.get(i, (None, None))[1] == c["team_id"]} for i, n in zip(c["stay"], c["stay_names"])),
        {"q": "Cups won", "said": "3 or more" if c["cups"] == 3 else str(c["cups"]), "was": str(cups), "ok": min(cups, 3) == c["cups"]},
        {"q": "The strongest other club", "said": nm(c["club"]), "was": nm(king), "ok": king == c["club"]},
    ]
    men = []
    for m in c["men"]:
        p, tid = at.get(m["id"], (None, None))
        men.append({**m, "now": _ovr(p) if p is not None else None, "team_id": tid or "", "abbr": str(getattr(teams.get(tid or ""), "abbreviation", "") or ""),
                    "where": "Still here" if tid == c["team_id"] else nm(tid) if tid else "Free agent" if p is not None else "Out of the league"})
    right = sum(1 for x in checks if x["ok"])
    st["opened"] = [{"season": c["season"], "opened": _season(s), "checks": checks, "right": right, "note": c["note"], "men": men}] + st["opened"][:4]
    st["sealed"] = None
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"capsule:{c['season']}", {
            "headline": "Your time capsule is open", "summary": f"You sealed it in {c['season']}.", "source_label": "The long view", "theme": "positive" if right >= 3 else "info",
            "body": f"You sealed it in {c['season']}. {right} of your {len(checks)} guesses came true." + (f" You wrote: \"{c['note']}\"" if c["note"] else ""),
            "event_type": "capsule", "actions": [{"id": "open_long", "label": "Look inside", "primary": True}]})
    except Exception:
        _log.debug("capsule popup failed", exc_info=True)
    if uid == c["team_id"] and right >= 4:
        try:
            from services import gm_career as g

            g._move(g.ensure(s), 3, "You saw years ahead: the time capsule was right", s)
        except Exception:
            _log.debug("capsule trust failed", exc_info=True)


def tick(s: Any) -> None:
    st = state(s)
    if st["sealed"] and _season(s) >= st["sealed"]["opens"] and str(getattr(s, "phase", "")) in ("preseason", "regular"):
        _open(s, st)


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    return seal(s, body) if body.get("do") == "seal" else {"ok": False, "message": "Pick something first."}


def payload(s: Any) -> Dict[str, Any]:
    from services.contract_economy import _player_pos
    from services.trade_trees import _face

    st, c = state(s), state(s)["sealed"]
    picks = []
    if not c:
        for p in _men(s):
            picks.append({"id": str(p.id), "name": _name(p), "pos": str(_player_pos(p) or ""), "age": int(getattr(p.identity, "age", 0) or 0), "ovr": _ovr(p), **_face(p)})
        picks = sorted(picks, key=lambda x: (-x["ovr"], x["age"]))[:45]
    return {"chart": chart(s), "years": list(YEARS), "keep": KEEP, "season": _season(s), "picks": picks,
            "sealed": {"season": c["season"], "opens": c["opens"], "left": max(0, c["opens"] - _season(s)), "men": len(c["men"])} if c else None, "opened": st["opened"]}
