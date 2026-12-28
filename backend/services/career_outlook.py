"""Where a career stands: his chance at the Hall of Fame, the round numbers coming up, letters worn and fights.

The Hall chance uses the same ballot the league votes with (``legacy_living.ballot``). "Today" is his case if he
stopped now; "on this path" plays out the seasons a player his age usually has left at his recent pace.
"""
from __future__ import annotations

from typing import Any, Dict, List

LADDERS = {
    "gp": (100, 250, 500, 750, 1000, 1250, 1500), "g": (50, 100, 200, 300, 400, 500, 600, 700, 800),
    "a": (100, 200, 300, 400, 500, 750, 1000), "pts": (100, 250, 500, 750, 1000, 1250, 1500, 1750, 2000),
    "w": (50, 100, 200, 300, 400, 500), "so": (10, 25, 50, 75, 100),
}
WORDS = {"gp": "games", "g": "goals", "a": "assists", "pts": "points", "w": "wins", "so": "shutouts"}


def _chance_words(p: float, sure: bool = False) -> str:
    return ("In" if sure else "Near lock" if p >= 88 else "Likely" if p >= 60 else "Coin flip" if p >= 38
            else "Outside shot" if p >= 12 else "Long shot" if p >= 3 else "Not on this path")


def _seasons_left(age: int, ovr: float) -> int:
    end = 35 + (3 if ovr >= 92 else 2 if ovr >= 87 else 1 if ovr >= 82 else 0)
    return max(1 if age < 40 else 0, end - age)


def career_outlook(session: Any, player_id: Any) -> Dict[str, Any]:
    from app.sim_engine.entities.ratings_model import player_overall_display
    from services import legacy_hall as h
    from services.award_history import _find_player
    from services.legacy_living import ballot, induction_chance
    from services.player_file import player_file

    pid = str(player_id)
    p = _find_player(session, pid)
    lg = h.ensure_legacy(session)
    h._import_career_lines(session, lg)
    pr = lg["players"].get(pid) or {}
    pos = str(pr.get("position") or getattr(getattr(getattr(p, "identity", None), "position", None), "value", "") or "").upper()
    goalie, dman = pos.startswith("G"), pos == "D"
    now = ballot(lg, pid, {**pr, "position": pos})
    # Trophies he won before this franchise began.
    old_awards = old_cups = 0
    for a in list(getattr(p, "nhl_awards", None) or []) if p is not None else []:
        n = len(a.get("seasons") or []) or 1 if isinstance(a, dict) else 1
        name = str((a.get("award_name") or a.get("name") or a.get("trophy") or "") if isinstance(a, dict) else a).lower()
        if "stanley cup" in name:
            old_cups += n
        else:
            old_awards += n
    now["score"] = min(99, now["score"] + old_awards * 6 + old_cups * 5)

    # Seasons one by one: the imported ones, then what this save has played (which includes the current one).
    file = player_file(session, pid)
    rows: Dict[int, Dict[str, float]] = {}
    imported = pr.get("imported_seasons") or ((getattr(p, "career_stats", None) or {}).get("seasons") if p is not None else None) or []
    for r in imported:
        if str(r.get("league") or "NHL").upper() != "NHL":
            continue
        y = int(str(r.get("season") or "0")[:4] or 0)
        t = rows.setdefault(y, dict.fromkeys(LADDERS, 0.0))
        for k in LADDERS:
            t[k] += float(r.get(k) or r.get({"w": "wins", "so": "shutouts"}.get(k, k)) or 0)
    for r in file.get("career") or []:
        if r.get("scope") == "regular":
            rows[int(r["year"])] = {k: float(r.get(k) or 0) for k in LADDERS}
    total = {k: int(sum(r[k] for r in rows.values())) for k in LADDERS}

    out: Dict[str, Any] = {"goalie": goalie, "totals": total, "seasons": len(rows)}
    inducted = (lg.get("hof") or {}).get(pid)
    age = int(getattr(getattr(p, "identity", None), "age", 0) or 0) if p is not None else 0
    ovr = float(player_overall_display(p) or 0) if p is not None else 0.0

    # What the recent pace adds up to.
    recent = [rows[y] for y in sorted(rows)[-3:]]
    gp = sum(r["gp"] for r in recent)
    key = "w" if goalie else "pts"
    base = {"w": max(0.0, (ovr - 70) * 1.7), "pts": max(4.0, (ovr - 72) * (2.3 if dman else 3.4))}[key]
    per = sum(r[key] for r in recent) / gp * (55 if goalie else 77) if gp >= 40 else base
    if age and age <= 22:
        per = max(per, base * 1.05)  # still growing into it
    left = _seasons_left(age, ovr) if p is not None and not pr.get("retired_season") else 0
    more = sum(per * (1.0 if age + i <= 31 else 0.94 ** (age + i - 31)) for i in range(1, left + 1))
    trophies = left * (0.40 if ovr >= 96 else 0.20 if ovr >= 93 else 0.07 if ovr >= 90 else 0.02 if ovr >= 86 else 0.0)
    chance = 0.0
    for share, weight in ((0.45, 0.2), (0.75, 0.3), (1.0, 0.35), (1.15, 0.15)):  # injuries, early exits, long careers
        add = more * share / (6 if goalie else 10 if dman else 16) + trophies * share * 9 + left * share * 0.045 * 5
        add += min(18.0, (total["gp"] + left * share * (55 if goalie else 77)) / 55) - min(18.0, total["gp"] / 55)
        chance += weight * induction_chance(min(99.0, now["score"] + add))
    today = 100 if inducted else min(99, round(100 * induction_chance(now["score"])))
    path = 100 if inducted else max(today, min(99, round(100 * chance)))
    out["hall"] = {
        "inducted": (inducted or {}).get("inducted_season"), "today": today, "path": path, "word": _chance_words(path, bool(inducted)),
        "seasons_left": left, "finish": {key: int(total[key] + more), "gp": int(total["gp"] + left * (55 if goalie else 72))},
        "stat": WORDS[key], "awards": f"{int(now['reasons'][3].split()[0]) + old_awards} awards", "cups": f"{int(now['reasons'][4].split()[0]) + old_cups} Cups",
    }

    pace = {k: (sum(r[k] for r in recent) / gp if gp else 0.0) for k in LADDERS}
    miles: List[Dict[str, Any]] = []
    for k in (("gp", "w", "so") if goalie else ("gp", "g", "a", "pts")):
        nxt = next((n for n in LADDERS[k] if n > total[k]), None)
        if nxt and (total[k] or k == "gp"):
            need = nxt - total[k]
            games = round(need / pace[k]) if pace[k] > 0.005 else None
            miles.append({"stat": WORDS[k], "now": total[k], "target": nxt, "left": need, "games": games})
    miles.sort(key=lambda m: m["games"] if m["games"] is not None else 9999)
    out["milestones"] = miles[:4]

    letters = [dict(t, team=h._team_name_at(session, lg, tid)) for tid, ts in (lg.get("captaincy") or {}).items()
               for t in ts if str(t.get("player_id")) == pid and t.get("role", "C") == "C"]
    out["captaincy"] = [{"team": t["team"], "from": t.get("start_season"), "to": t.get("end_season")} for t in letters]
    out["fights"] = _fights(session, pid)
    return out


def _fights(session: Any, pid: str) -> Dict[str, Any]:
    """His fights on record, newest first."""
    rows = []
    for y, bucket in ((getattr(session, "box_score_book", None) or {}).get("seasons") or {}).items():
        people = bucket.get("people") or {}
        for g in (bucket.get("games") or {}).values():
            for f in (g.get("fights") or []) if isinstance(g, dict) else []:
                ids = (str(f.get("home_player_id") or ""), str(f.get("away_player_id") or ""))
                if pid not in ids:
                    continue
                other = ids[1] if ids[0] == pid else ids[0]
                win = str(f.get("winner") or "")
                rows.append({"date": g.get("iso"), "against": (people.get(other) or ["Unknown"])[0],
                             "result": "Won" if win == pid else "Lost" if win == other else "Even"})
    rows.sort(key=lambda r: str(r["date"] or ""), reverse=True)
    return {"total": len(rows), "won": sum(r["result"] == "Won" for r in rows), "lost": sum(r["result"] == "Lost" for r in rows), "last": rows[:5]}
