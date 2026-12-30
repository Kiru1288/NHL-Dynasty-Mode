"""What each of your players wants right now, and what he is dreading.

Both are checked against what really happens in games. A wish that comes true lifts his mood
and confidence; a fear that comes true hurts them. Nothing here moves his ratings.
"""

from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Callable, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)
KEEP = 60
LIFT = {"player_morale": 4, "player_confidence": 3}
HURT = {"player_morale": -4, "player_confidence": -3}

Check = Callable[[Dict[str, float], Dict[str, float]], Optional[bool]]


def _up(key: str, n: float) -> Check:
    return lambda a, b: True if b[key] - a[key] >= n else None


def _run(key: str, n: float) -> Check:
    return lambda a, b: True if b[key] >= n and b["tgp"] - a["tgp"] >= 1 else None


# id, words, days to happen, who, check
WANTS: List[Tuple[str, str, int, Callable[[Dict[str, Any]], bool], Check]] = [
    ("g1", "score a goal", 12, lambda f: not f["goalie"], _up("g", 1)),
    ("g3", "score three goals this month", 30, lambda f: not f["goalie"] and f["ovr"] >= 74, _up("g", 3)),
    ("g6", "score six goals this month", 30, lambda f: not f["goalie"] and f["ovr"] >= 84, _up("g", 6)),
    ("a4", "set up four goals", 24, lambda f: not f["goalie"] and f["ovr"] >= 76, _up("a", 4)),
    ("p5", "get five points", 21, lambda f: not f["goalie"] and f["ovr"] >= 74, _up("pts", 5)),
    ("p10", "get ten points this month", 30, lambda f: not f["goalie"] and f["ovr"] >= 85, _up("pts", 10)),
    ("pp", "score on the power play", 24, lambda f: not f["goalie"] and f["ovr"] >= 77, _up("ppg", 1)),
    ("gwg", "score a winner", 30, lambda f: not f["goalie"] and f["ovr"] >= 74, _up("gwg", 1)),
    ("hit", "throw twenty hits", 24, lambda f: not f["goalie"] and f["competitiveness"] >= 50, _up("hit", 20)),
    ("blk", "block fifteen shots", 24, lambda f: not f["goalie"] and f["character"] >= 55, _up("blk", 15)),
    ("play8", "play eight games in a row", 24, lambda f: not f["goalie"] and f["ovr"] < 80, lambda a, b: True if b["gp"] - a["gp"] >= 8 and b["gp"] - a["gp"] >= b["tgp"] - a["tgp"] else (False if b["tgp"] - a["tgp"] > b["gp"] - a["gp"] else None)),
    ("clean", "stay out of the box for six games", 21, lambda f: not f["goalie"] and f["volatility"] >= 45, lambda a, b: False if b["pim"] > a["pim"] else (True if b["gp"] - a["gp"] >= 6 else None)),
    ("w3", "win three in a row", 24, lambda f: True, _run("run", 3)),
    ("w5", "win five in a row", 30, lambda f: f["ego"] >= 40, _run("run", 5)),
    ("tw6", "see the team win six this month", 30, lambda f: True, _up("tw", 6)),
    ("so", "get a shutout", 30, lambda f: f["goalie"], _up("so", 1)),
    ("gw4", "win four games", 28, lambda f: f["goalie"], _up("w", 4)),
    ("st5", "start five games", 24, lambda f: f["goalie"], _up("gp", 5)),
    ("happy", "feel at home here", 30, lambda f: f["morale"] < 65, _up("belong", 6)),
    ("coach", "win the coach's trust", 30, lambda f: f["coachability"] >= 40, _up("coach", 6)),
]
FEARS: List[Tuple[str, str, int, Callable[[Dict[str, Any]], bool], Check]] = [
    ("dry", "going five games without a point", 21, lambda f: not f["goalie"] and f["ovr"] >= 76, lambda a, b: False if b["pts"] > a["pts"] else (True if b["gp"] - a["gp"] >= 5 else None)),
    ("nogoal", "going eight games without a goal", 28, lambda f: not f["goalie"] and f["ovr"] >= 82, lambda a, b: False if b["g"] > a["g"] else (True if b["gp"] - a["gp"] >= 8 else None)),
    ("sit", "being left out of the lineup", 21, lambda f: not f["goalie"] and f["ovr"] < 80, lambda a, b: True if (b["tgp"] - a["tgp"]) - (b["gp"] - a["gp"]) >= 1 else None),
    ("l4", "losing four in a row", 24, lambda f: True, _run("skid", 4)),
    ("l3", "losing three in a row", 21, lambda f: f["resilience"] < 55, _run("skid", 3)),
    ("box", "costing the team in the box", 21, lambda f: not f["goalie"] and f["volatility"] >= 50, _up("pim", 10)),
    ("ga", "letting in twelve goals in four games", 21, lambda f: f["goalie"], lambda a, b: True if b["ga"] - a["ga"] >= 12 and b["gp"] - a["gp"] <= 4 else (False if b["gp"] - a["gp"] >= 4 else None)),
    ("bench", "losing his place in goal", 24, lambda f: f["goalie"], lambda a, b: True if b["tgp"] - a["tgp"] >= 4 and b["gp"] == a["gp"] else (False if b["gp"] - a["gp"] >= 3 else None)),
    ("gone", "the coach losing faith in him", 30, lambda f: True, lambda a, b: True if a["coach"] - b["coach"] >= 6 else None),
    ("hurt", "getting injured", 30, lambda f: f["age"] >= 30 or f["stress"] >= 45, lambda a, b: True if b["hurt"] > 0 and not a["hurt"] else None),
]
_BY_ID = {("want", r[0]): r for r in WANTS} | {("fear", r[0]): r for r in FEARS}


def _snap(session: Any, team: Any, p: Any) -> Dict[str, float]:
    from services import life_stories as L
    d = L._d()
    pid, tid = d._pid(p), d._tid(team)
    row = (getattr(session, "player_season_stats", None) or {}).get(pid) or {}
    state = L._entity(session, pid).get("state") or {}
    st = getattr(session, "standings", None)
    rec = (getattr(st, "records", None) or {}).get(tid)
    last = list(getattr(rec, "last_10", None) or [])
    run = skid = 0
    for r in reversed(last):
        if r == "W":
            if skid:
                break
            run += 1
        else:
            if run:
                break
            skid += 1
    out = {k: L._num(row, k) for k in ("g", "a", "pts", "gp", "ppg", "gwg", "hit", "blk", "pim", "so", "w", "ga")}
    out.update(tgp=float(getattr(rec, "gp", 0) or 0), tw=float(getattr(rec, "wins", 0) or 0), run=run, skid=skid,
               belong=L._num(state, "belonging", 55), coach=L._num(state, "coach_trust", 55),
               hurt=float(getattr(p, "_world_injury_games_remaining", 0) or 0))
    return out


def tick_wants(session: Any, st: Dict[str, Any], day: int, where: Dict[str, Tuple[Any, Any]]) -> None:
    from services import life_stories as L
    d = L._d()
    team = (getattr(session, "team_by_id", None) or {}).get(str(getattr(session, "user_team_id", "") or ""))
    if team is None:
        return
    book, season = st["wants"], L._season(session)
    here = {d._pid(p): p for p in list(getattr(team, "roster", None) or []) if not getattr(p, "retired", False)}
    for pid in [x for x in book if x not in here]:
        book.pop(pid, None)
    log = st.setdefault("wishes", [])
    for pid, p in here.items():
        now = _snap(session, team, p)
        mine = book.setdefault(pid, {})
        for kind in ("want", "fear"):
            row = mine.get(kind)
            if row and row.get("season") != season:
                row = mine[kind] = None
            if row:
                spec = _BY_ID.get((kind, row["id"]))
                came = spec[4](row["at"], now) if spec else False
                if came is None and day >= row["until"]:
                    came = False
                if came is None:
                    continue
                if came:
                    d._psych(session, d._tid(team), pid, LIFT if kind == "want" else HURT)
                    log.append({"pid": pid, "name": d._name(p), "kind": kind, "text": spec[1], "iso": L._iso(day)})
                mine[kind] = None
                mine[f"{kind}_last"] = row["id"]
                mine[f"{kind}_from"] = day + 2
            if day < int(mine.get(f"{kind}_from") or 0) or now["tgp"] < 1:
                continue
            f = L.facts(session, team, p)
            rng = random.Random(zlib.crc32(f"{kind}|{pid}|{day}".encode()))
            # A wish has to be about something: leave out what has already happened to him.
            pool = [r for r in (WANTS if kind == "want" else FEARS)
                    if r[0] != mine.get(f"{kind}_last") and r[3](f) and r[4](now, {**now, "tgp": now["tgp"] + 1, "gp": now["gp"] + 1}) is None]
            if pool:
                r = rng.choice(pool)
                mine[kind] = {"id": r[0], "text": r[1], "at": now, "until": day + r[2], "season": season}
    st["wishes"] = log[-KEEP:]


# ------------------------------------------------------------------------- what the screen shows
def _story_row(s: Dict[str, Any], today: int) -> Dict[str, Any]:
    from services.life_stories import library
    return {"id": s["id"], "event_id": f"life_{s['id']}_turn", "player_id": s["pid"], "name": s["name"], "team_id": s["team_id"], "team": s["team"],
            "title": s["title"], "stage": s["stage"], "good": s.get("good"), "chapters": s["chapters"], "grade": s.get("grade"),
            "from": s["ovr_from"], "to": s.get("ovr_to"), "choice": library()[s["key"]]["O"].get(s.get("choice") or "", ""),
            "choices": [{"id": k, "label": v} for k, v in library()[s["key"]]["O"].items()] if s.get("ask") else [],
            "days_left": max(0, int(s["ask"]) - today) if s.get("ask") else None}


def faces(session: Any, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The same face for a man on every page."""
    from services.gm_powers import _headshot
    from services.legacy_hall import _player_index
    here = _player_index(session)
    for r in rows:
        p = here.get(str(r.get("player_id") or ""))
        if p is not None:
            for k, v in _headshot(p).items():
                r.setdefault(k, v)
    return rows


def payload(session: Any) -> Dict[str, Any]:
    from app.sim_engine.franchise.storyline_engine import player_emotion
    from services import life_stories as L
    d, st = L._d(), L._state(session)
    today = int(st.get("day") or 0)
    tid = str(getattr(session, "user_team_id", "") or "")
    team = (getattr(session, "team_by_id", None) or {}).get(tid)
    people = []
    for p in list(getattr(team, "roster", None) or []):
        pid = d._pid(p)
        mood = player_emotion(session, pid)
        mine = st["wants"].get(pid) or {}
        people.append({"player_id": pid, "name": d._name(p), "pos": str(d._pos(p)), "age": d._age(p), "overall": round(d._ovr(p)),
                       "mood": mood["feeling"], "tone": mood["tone"], "morale": mood["morale"], "why": mood["why"][:2],
                       "want": (mine.get("want") or {}).get("text") or "", "fear": (mine.get("fear") or {}).get("text") or "",
                       "story": (st["active"].get(pid) or {}).get("title") or ""})
    people.sort(key=lambda r: (-r["overall"], r["name"]))
    live = sorted(st["active"].values(), key=lambda s: (not s.get("ask"), -max(s["ovr_from"], 0)))
    done = list(reversed(st["done"]))
    out = {
        "yours": [_story_row(s, today) for s in live if s["team_id"] == tid],
        "league": [_story_row(s, today) for s in live if s["team_id"] != tid and s["ovr_from"] >= 80][:24],
        "finished": [_story_row(s, today) for s in done if s["team_id"] == tid][:12],
        "league_finished": [_story_row(s, today) for s in done if s["team_id"] != tid and max(s["ovr_from"], s.get("ovr_to") or 0) >= 80][:12],
        "people": people, "wishes": list(reversed(st.get("wishes") or []))[:12], "counts": L.count_storylines(),
    }
    for key in ("yours", "league", "people"):
        faces(session, out[key])
    return out
