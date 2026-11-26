"""Ultra-specific stat questions answered from the save's box scores.

Every stored game keeps a line for every player who dressed, so questions the season
totals can't answer are answered game by game:

- "first player to 50 goals this season" / "first player in history to 100 points"
- "50 goals in 50 games" (who did it, and who did it first)
- "fastest to 30 goals" (fewest games)
- "most points in a single game" / "most saves in one game this year"
- "most hat tricks in a season" / "how many hat tricks does McDavid have"
- "who won the Cup in 2031" (exact year, with a clear answer when the year predates the save)

History here is the save's history: it starts the season the franchise began. Real NHL
history before that is not part of this league, and the answers say so.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

STATS: List[Tuple[str, str, str]] = [
    (r"power[- ]?play goals?|\bppg\b", "ppg", "power-play goals"),
    (r"short[- ]?handed goals?|\bshg\b", "shg", "shorthanded goals"),
    (r"blocked shots?|\bblocks?\b", "blk", "blocked shots"),
    (r"penalty minutes|\bpim\b", "pim", "penalty minutes"),
    (r"shots? on goal|\bshots?\b|\bsog\b", "sog", "shots"),
    (r"\bgoals?\b", "g", "goals"),
    (r"\bassists?\b|\bhelpers?\b", "a", "assists"),
    (r"\bpoints?\b|\bpts\b", "pts", "points"),
    (r"\bhits?\b", "hit", "hits"),
    (r"\bsaves?\b", "saves", "saves"),
    (r"\bshutouts?\b", "so", "shutouts"),
    (r"\bwins?\b", "w", "wins"),
]
_HISTORY = re.compile(r"\bhistory\b|all[- ]time|\bever\b|of all time|\bcareer\b|\bnhl history\b|\bsince\b|\bin this save\b|\bover the (?:last|past) \w+ (?:seasons|years)\b")
_THIS = re.compile(r"\bthis (season|year)\b|\bso far\b|\bthis campaign\b")
_SINGLE = re.compile(r"\b(single|one|1)[- ]game\b|\bin a game\b|\bin one game\b|\bin a single game\b")
_HAT = re.compile(r"\bhat[- ]?tricks?\b|\bhatty\b")
_YEAR = re.compile(r"\b(19[0-9]{2}|20[0-9]{2})\b")


def _stat(q: str) -> Optional[Tuple[str, str]]:
    best = None
    for pat, key, label in STATS:
        m = re.search(pat, q)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), key, label)
    return (best[1], best[2]) if best else None


def _val(line: Dict[str, Any], key: str) -> int:
    if key == "pts":
        return int(line.get("g") or 0) + int(line.get("a") or 0)
    try:
        return int(line.get(key) or 0)
    except (TypeError, ValueError):
        return 0


def _book(view: Any) -> Dict[str, Any]:
    return getattr(view.session, "box_score_book", None) or {}


def _seasons(view: Any, all_time: bool) -> List[int]:
    order = [int(s) for s in (_book(view).get("order") or [])]
    if not order:
        return []
    if all_time:
        return sorted(order)
    order = sorted(order)
    cur = view.season if view.season in order else order[-1]
    if getattr(view, "_feat_last", False):
        in_progress = str(getattr(view.session, "phase", "") or "") in ("preseason", "regular", "playoff_ready", "playoffs")
        if in_progress and view.season in order and cur == order[-1] and len(order) > 1:
            return [order[-2]]
    return [cur]


def _games(view: Any, seasons: Iterable[int], scope: str) -> Iterable[Tuple[int, Dict[str, Any]]]:
    from app.sim_engine.franchise.serialization import _box_line_dict  # noqa: WPS433

    book = _book(view)
    for sy in seasons:
        bucket = (book.get("seasons") or {}).get(str(sy)) or {}
        games = list((bucket.get("games") or {}).values())
        games.sort(key=lambda g: (str(g.get("iso") or ""), int(g.get("day") or 0), str(g.get("id") or "")))
        for g in games:
            if scope and str(g.get("scope") or "regular_season") != scope:
                continue
            lines = {pid: _box_line_dict(row) for pid, row in (g.get("lines") or {}).items()}
            yield sy, {**g, "_lines": lines, "_people": bucket.get("people") or {}}


def _who(people: Dict[str, Any], pid: str) -> Tuple[str, str]:
    p = people.get(pid) or ["Unknown", ""]
    return str(p[0]), str(p[1] if len(p) > 1 else "")


def _team(view: Any, tid: str) -> str:
    return str((view.team_meta.get(str(tid)) or {}).get("abbr") or tid or "")


def _ordinal(n: int) -> str:
    n = int(n)
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def _season_lbl(sy: int) -> str:
    return f"{sy}-{str(sy + 1)[-2:]}"


def _pos_ok(pos: str, want: str) -> bool:
    pos = pos.upper()
    if not want:
        return True
    if want == "G":
        return pos == "G"
    if want == "D":
        return pos in ("D", "LD", "RD")
    return pos not in ("G", "D", "LD", "RD")


def _pos_filter(q: str) -> Tuple[str, str]:
    if re.search(r"\bgoalies?\b|\bgoaltenders?\b|\bnetminders?\b", q):
        return "G", "goalie"
    if re.search(r"\bdefen[cs]em[ae]n\b|\bd-?men\b|\bd-?man\b|\bblueliners?\b", q):
        return "D", "defenceman"
    if re.search(r"\bforwards?\b", q):
        return "F", "forward"
    return "", "player"


def _no_games(view: Any, all_time: bool) -> Dict[str, Any]:
    start = (_book(view).get("order") or [view.season])[0]
    return {
        "answer": "No games are on record yet, so nobody has done it in this league.",
        "analysis": [f"This league's history starts in {_season_lbl(int(start))}. Real NHL history from before the save isn't part of it, so I can't name a real-world record holder from here."],
    }


def _note(view: Any, all_time: bool) -> str:
    order = sorted(int(s) for s in (_book(view).get("order") or []))
    if not order:
        return ""
    if all_time:
        return f"League history in this save: {_season_lbl(order[0])} to now ({len(order)} season{'s' if len(order) != 1 else ''} of box scores). Real NHL history before the save isn't included."
    return f"Season {_season_lbl(order[-1] if view.season not in order else view.season)}, regular season."


# --------------------------------------------------------------------------- handlers
def first_to(view: Any, q: str, key: str, label: str, n: int, within: Optional[int], all_time: bool, pos: str, pos_lbl: str, mine: bool, scope: str) -> Dict[str, Any]:
    seasons = _seasons(view, all_time)
    if not seasons:
        return _no_games(view, all_time)
    hits: List[Dict[str, Any]] = []
    seen: set = set()
    for sy in seasons:
        tot: Dict[str, int] = {}
        gp: Dict[str, int] = {}
        for _sy, g in _games(view, [sy], scope):
            for pid, ln in g["_lines"].items():
                name, ppos = _who(g["_people"], pid)
                if not _pos_ok(ppos or str(ln.get("position") or ""), pos):
                    continue
                if mine and str(ln.get("team_id")) != str(view.user_tid):
                    continue
                gp[pid] = gp.get(pid, 0) + 1
                tot[pid] = tot.get(pid, 0) + _val(ln, key)
                k = (sy, pid)
                if k not in seen and tot[pid] >= n and (within is None or gp[pid] <= within):
                    seen.add(k)
                    hits.append({"id": pid, "name": name, "pos": ppos, "team": _team(view, ln.get("team_id")), "season": sy,
                                 "date": str(g.get("iso") or "")[:10], "gp": gp[pid], "total": tot[pid]})
    where = "in this league's history" if all_time else f"in {_season_lbl(seasons[-1])}"
    feat = f"{n} {label}" + (f" in {within} games" if within else "")
    if not hits:
        # Closest so far: the current leaders by total (within the window, if one was given).
        return {"answer": f"No {pos_lbl} has reached {feat} {where} yet.",
                "analysis": [_note(view, all_time)]}
    first = hits[0]
    rows = [[h["name"], h["team"], h["pos"], _season_lbl(h["season"]), h["date"], h["gp"], h["total"]] for h in hits[:15]]
    ans = (f"{first['name']} ({first['team']}) was the first {pos_lbl} to {feat} {where}: "
           f"he got there on {first['date']}" + (f" in {_season_lbl(first['season'])}" if all_time else "") + f", his {_ordinal(first['gp'])} game.")
    analysis = [f"{len(hits)} time{'s' if len(hits) != 1 else ''} in total." if len(hits) > 1 else "Nobody else has done it.", _note(view, all_time)]
    return {"answer": ans, "say": ans, "analysis": analysis,
            "table": {"cols": ["Player", "Team", "Pos", "Season", "Date", "GP", label.title()], "rows": rows, "ids": [h["id"] for h in hits[:15]]},
            "focus_ids": [first["id"]]}


def fastest_to(view: Any, q: str, key: str, label: str, n: int, all_time: bool, pos: str, pos_lbl: str, mine: bool, scope: str) -> Dict[str, Any]:
    res = first_to(view, q, key, label, n, None, all_time, pos, pos_lbl, mine, scope)
    tbl = res.get("table")
    if not tbl:
        return res
    rows = sorted(zip(tbl["rows"], tbl["ids"]), key=lambda x: (x[0][5], x[0][4]))
    best = rows[0][0]
    where = "in this league's history" if all_time else "in a single season"
    ans = f"Fastest to {n} {label} {where}: {best[0]} ({best[1]}), in {best[5]} games ({best[3]})."
    return {"answer": ans, "say": ans, "analysis": res.get("analysis"),
            "table": {"cols": tbl["cols"], "rows": [r for r, _ in rows], "ids": [i for _, i in rows]}, "focus_ids": [rows[0][1]]}


def single_game(view: Any, q: str, key: str, label: str, all_time: bool, pos: str, pos_lbl: str, mine: bool, scope: str) -> Dict[str, Any]:
    seasons = _seasons(view, all_time)
    if not seasons:
        return _no_games(view, all_time)
    rows: List[Tuple[int, str, Dict[str, Any]]] = []
    for sy, g in _games(view, seasons, scope):
        for pid, ln in g["_lines"].items():
            v = _val(ln, key)
            if v <= 0:
                continue
            name, ppos = _who(g["_people"], pid)
            if not _pos_ok(ppos, pos) or (mine and str(ln.get("team_id")) != str(view.user_tid)):
                continue
            opp = g.get("away") if str(ln.get("team_id")) == str(g.get("home")) else g.get("home")
            rows.append((v, pid, {"name": name, "pos": ppos, "team": _team(view, ln.get("team_id")), "opp": _team(view, opp),
                                  "date": str(g.get("iso") or "")[:10], "season": sy, "line": f"{ln.get('g', 0)}G {ln.get('a', 0)}A" if ppos != "G" else f"{ln.get('saves', 0)} SV"}))
    if not rows:
        return {"answer": f"No {pos_lbl} has recorded any {label} in a game yet.", "analysis": [_note(view, all_time)]}
    rows.sort(key=lambda r: (-r[0], r[2]["date"]))
    top = rows[0]
    ties = sum(1 for r in rows if r[0] == top[0])
    where = "in this league's history" if all_time else f"in {_season_lbl(seasons[-1])}"
    ans = f"Most {label} in a single game {where}: {top[0]}, by {top[2]['name']} ({top[2]['team']}) vs {top[2]['opp']} on {top[2]['date']}."
    if ties > 1:
        ans += f" {ties - 1} other game{'s' if ties > 2 else ''} matched it."
    return {"answer": ans, "say": ans, "analysis": [_note(view, all_time)],
            "table": {"cols": ["Player", "Team", "Vs", "Date", label.title(), "Line"],
                      "rows": [[r[2]["name"], r[2]["team"], r[2]["opp"], r[2]["date"], r[0], r[2]["line"]] for r in rows[:15]],
                      "ids": [r[1] for r in rows[:15]]},
            "focus_ids": [top[1]]}


def hat_tricks(view: Any, q: str, all_time: bool, per_season: bool, pos: str, pos_lbl: str, mine: bool, scope: str, name_hit: Optional[str]) -> Dict[str, Any]:
    seasons = _seasons(view, all_time)
    if not seasons:
        return _no_games(view, all_time)
    count: Dict[Tuple[int, str], int] = {}
    meta: Dict[str, Tuple[str, str, str]] = {}
    for sy, g in _games(view, seasons, scope):
        for pid, ln in g["_lines"].items():
            if int(ln.get("g") or 0) < 3:
                continue
            name, ppos = _who(g["_people"], pid)
            if not _pos_ok(ppos, pos) or (mine and str(ln.get("team_id")) != str(view.user_tid)):
                continue
            k = (sy if per_season else 0, pid)
            count[k] = count.get(k, 0) + 1
            meta[pid] = (name, ppos, _team(view, ln.get("team_id")))
    where = "in this league's history" if all_time else f"in {_season_lbl(seasons[-1])}"
    if name_hit:
        mine_rows = [(k, v) for k, v in count.items() if meta.get(k[1], ("",))[0].lower() == name_hit.lower()]
        n = sum(v for _k, v in mine_rows)
        return {"answer": f"{name_hit} has {n} hat trick{'s' if n != 1 else ''} {where}.", "analysis": [_note(view, all_time)]}
    if not count:
        return {"answer": f"No hat tricks {where} yet.", "analysis": [_note(view, all_time)]}
    ranked = sorted(count.items(), key=lambda kv: -kv[1])
    (sy, pid), n = ranked[0]
    span = f" in {_season_lbl(sy)}" if per_season and sy else ""
    ties = [meta[p][0] for (_s, p), v in ranked[1:] if v == n]
    ans = f"Most hat tricks {'in a season ' if per_season else ''}{where}: {meta[pid][0]} ({meta[pid][2]}), {n}{span}."
    ans += f" Tied with {', '.join(ties[:3])}." if ties else (f" Next best: {ranked[1][1]}." if len(ranked) > 1 else "")
    rows = [[meta[p][0], meta[p][2], meta[p][1], _season_lbl(s) if per_season and s else "—", v] for (s, p), v in ranked[:15]]
    return {"answer": ans, "say": ans, "analysis": [f"{sum(count.values())} hat tricks in total.", _note(view, all_time)],
            "table": {"cols": ["Player", "Team", "Pos", "Season", "Hat tricks"], "rows": rows, "ids": [p for (_s, p), _v in ranked[:15]]},
            "focus_ids": [pid]}


def cup_year(view: Any, year: int) -> Dict[str, Any]:
    from .answers import champions

    order = sorted(int(s) for s in (_book(view).get("order") or [])) or [view.season]
    start = order[0]
    # "the 2031 Cup" is the 2030-31 season's playoffs.
    season = year - 1 if year > start else year
    if season < start:
        return {"answer": f"This league's history starts in {_season_lbl(start)}, so there's no {year} Stanley Cup in it.",
                "analysis": ["Real NHL history from before the save isn't part of this league. Ask about a season since the save began."]}
    if season >= view.season:
        return {"answer": f"The {year} Stanley Cup hasn't been played yet in this save.", "analysis": [f"It's currently the {_season_lbl(view.season)} season."]}
    from .data import archive

    seasons = {int(k): v for k, v in (archive(view.session).get("seasons") or {}).items() if v.get("champion_id")}
    hit = seasons.get(season)
    if not hit:
        return champions(view, {"years_ago": view.season - season}, {})
    champ = (view.team_meta.get(str(hit["champion_id"])) or {}).get("name") or hit["champion_id"]
    fin = (view.team_meta.get(str(hit.get("finalist_id"))) or {}).get("name") if hit.get("finalist_id") else None
    ans = f"The {year} Stanley Cup ({_season_lbl(season)} season) went to the {champ}" + (f", over the {fin} in the final." if fin else ".")
    return {"answer": ans, "say": ans, "analysis": []}


def draft_pick(view: Any, q: str, overall: int, year: Optional[int]) -> Dict[str, Any]:
    try:
        from services.legacy_hall import draft_history as dh  # noqa: WPS433

        classes = (dh(view.session, team_id=None) or {}).get("classes") or []
    except Exception:
        classes = []
    picks = [pk for c in classes for pk in c.get("picks") or []]
    if not picks:
        return {"answer": "No entry drafts are on record in this save yet.", "analysis": ["Draft classes appear after the first entry draft."]}
    years = sorted({int(pk.get("draft_year") or 0) for pk in picks if pk.get("draft_year")})
    want = year if year else years[-1]
    if want not in years:
        return {"answer": f"There's no {want} draft in this save.", "analysis": [f"Drafts on record: {', '.join(str(y) for y in years)}."]}
    hit = [pk for pk in picks if int(pk.get("draft_year") or 0) == want and int(pk.get("pick") or pk.get("overall") or 0) == overall]
    if not hit:
        return {"answer": f"No pick #{overall} on record for the {want} draft."}
    pk = hit[0]
    team = view.team_meta.get(str(pk.get("team_id")), {}).get("abbr", pk.get("team_id"))
    name = pk.get("name") or pk.get("player_name")
    since = f" Since then: {pk.get('nhl_gp') or 0} NHL games, {pk.get('nhl_pts') or 0} points." if pk.get("nhl_gp") is not None else ""
    ans = f"{name} went {_ordinal(overall)} overall to {team} in the {want} draft.{since}"
    others = [p for p in picks if int(p.get("pick") or p.get("overall") or 0) == overall and int(p.get("draft_year") or 0) != want]
    rows = [[p.get("draft_year"), p.get("pick") or p.get("overall"), p.get("name") or p.get("player_name"),
             view.team_meta.get(str(p.get("team_id")), {}).get("abbr", p.get("team_id")), p.get("nhl_gp"), p.get("nhl_pts")] for p in [pk] + others]
    return {"answer": ans, "say": ans, "analysis": [f"Every #{overall} pick in this save is in the table."] if others else [],
            "table": {"cols": ["Year", "Pick", "Player", "Team", "NHL GP", "NHL PTS"], "rows": rows,
                      "ids": [p.get("player_id") for p in [pk] + others]},
            "focus_ids": [pk.get("player_id")]}


def _season_from(view: Any, q: str) -> Optional[int]:
    order = sorted(int(x) for x in (_book(view).get("order") or []))
    m = re.search(r"\b(20\d{2})\s*[-/]\s*(\d{2}|20\d{2})\b", q)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(20\d{2})\b", q)
    if m:
        y = int(m.group(1))
        return y - 1 if (y - 1) in order else y
    return None


def _totals(view: Any, seasons: List[int], scope: str, pos: str, mine: bool) -> Dict[str, Dict[str, Any]]:
    tot: Dict[str, Dict[str, Any]] = {}
    for sy, g in _games(view, seasons, scope):
        for pid, ln in g["_lines"].items():
            name, ppos = _who(g["_people"], pid)
            if not _pos_ok(ppos, pos) or (mine and str(ln.get("team_id")) != str(view.user_tid)):
                continue
            if getattr(view, "_feat_team", "") and str(ln.get("team_id")) != str(view._feat_team):
                continue
            t = tot.setdefault(pid, {"name": name, "pos": ppos, "team": "", "gp": 0})
            t["team"] = _team(view, ln.get("team_id"))
            t["gp"] += 1
            for k in ("g", "a", "sog", "hit", "blk", "pim", "ppg", "shg", "saves", "shots_against", "ga", "w", "so", "plus_minus"):
                t[k] = t.get(k, 0) + _val(ln, k)
    for t in tot.values():
        t["pts"] = t.get("g", 0) + t.get("a", 0)
        sa = t.get("shots_against", 0)
        t["sv_pct"] = (t.get("saves", 0) / sa) if sa else None
    return tot


def season_leader(view: Any, q: str, key: str, label: str, season: Optional[int], min_gp: int, pos: str, pos_lbl: str, mine: bool, scope: str, all_time: bool) -> Dict[str, Any]:
    order = sorted(int(x) for x in (_book(view).get("order") or []))
    if not order:
        return _no_games(view, all_time)
    seasons = order if all_time else ([season] if season else _seasons(view, False))
    if season and season not in order:
        return {"answer": f"There's no {_season_lbl(season)} season in this save.", "analysis": [f"Seasons on record: {', '.join(_season_lbl(y) for y in order)}. Real NHL history before the save isn't included."]}
    tot = _totals(view, seasons, scope, "G" if key in ("sv_pct", "saves", "so", "w") else pos, mine)
    rows = [(pid, t) for pid, t in tot.items() if t["gp"] >= min_gp and t.get(key) is not None]
    if key == "sv_pct" and not min_gp:
        rows = [(pid, t) for pid, t in rows if t["gp"] >= 10]
    if not rows:
        if scope == "playoffs":
            return {"answer": "Playoff game-by-game lines aren't stored in this save, so I can't rank playoff stats by game.",
                    "analysis": ["Regular-season box scores are kept for every game. Ask about the regular season, or Cup winners and series results."]}
        return {"answer": f"Nobody qualifies{f' with {min_gp}+ games' if min_gp else ''}.", "analysis": [_note(view, all_time)]}
    rows.sort(key=lambda r: -(r[1].get(key) or 0))
    pid, top = rows[0]
    fmtv = (lambda v: f"{v:.3f}") if key == "sv_pct" else (lambda v: str(int(v)))
    span = "in this league's history" if all_time else f"in {_season_lbl(seasons[0])}"
    qual = f" (min. {min_gp} GP)" if min_gp else ""
    ft = getattr(view, "_feat_team", "")
    if all_time:
        who = "on your team " if mine else (f"for the {(view.team_meta.get(str(ft)) or {}).get('name', ft)} " if ft else "")
        ans = f"{top['name']} ({top['team']}) has the most {label} {who}since the save began ({_season_lbl(order[0])} on){qual}: {fmtv(top[key])} in {top['gp']} games."
    else:
        lead = "led your team" if mine else (f"led the {(view.team_meta.get(str(ft)) or {}).get('name', ft)}" if ft else "led the league")
        ans = f"{top['name']} ({top['team']}) {lead} in {label} {span}{qual}: {fmtv(top[key])} in {top['gp']} games."
    if len(rows) > 1:
        if rows[1][1].get(key) == top.get(key):
            ans = ans.rstrip(".") + f", tied with {rows[1][1]['name']}."
        else:
            ans += f" Next: {rows[1][1]['name']} ({fmtv(rows[1][1][key])})."
    return {"answer": ans, "say": ans, "analysis": [_note(view, all_time)],
            "table": {"cols": ["Player", "Team", "Pos", "GP", label.title()], "rows": [[t["name"], t["team"], t["pos"], t["gp"], fmtv(t[key])] for _p, t in rows[:15]],
                      "ids": [p for p, _t in rows[:15]]}, "focus_ids": [pid]}


def player_season(view: Any, q: str, season: Optional[int]) -> Optional[Dict[str, Any]]:
    names = sorted({str(r.get("name") or "") for r in view.rows() if r.get("name")}, key=len, reverse=True)
    hit = next((n for n in names if len(n) > 4 and n.lower() in q), None)
    if not hit:
        return None
    seasons = [season] if season else _seasons(view, False)
    pid = next((str(r.get("id")) for r in view.rows() if r.get("name") == hit), "")
    tot = _totals(view, seasons, "regular_season", "", False).get(pid)
    lbl = _season_lbl(seasons[0]) if seasons else "this season"
    if not tot:
        return {"answer": f"{hit} has no regular-season games on record in {lbl}.", "analysis": [_note(view, False)]}
    if tot["pos"] == "G":
        sv = f"{tot['sv_pct']:.3f}" if tot.get("sv_pct") is not None else "—"
        ans = f"{hit} in {lbl}: {tot['gp']} GP, {tot.get('w', 0)} wins, {sv} save %, {tot.get('so', 0)} shutouts."
    else:
        ans = (f"{hit} in {lbl}: {tot.get('g', 0)} goals, {tot.get('a', 0)} assists, {tot['pts']} points in {tot['gp']} games "
               f"({tot['pts'] / max(1, tot['gp']):.2f} per game), {tot.get('plus_minus', 0):+d}, {tot.get('sog', 0)} shots, {tot.get('ppg', 0)} PP goals.")
    return {"answer": ans, "say": ans, "analysis": [f"From {tot['gp']} box scores ({tot['team']})."], "focus_ids": [pid]}


def streak(view: Any, q: str, key: str, label: str, all_time: bool, pos: str, pos_lbl: str, mine: bool) -> Dict[str, Any]:
    seasons = _seasons(view, all_time)
    if not seasons:
        return _no_games(view, all_time)
    best: Dict[str, Any] = {"n": 0}
    cur: Dict[Tuple[int, str], Tuple[int, str]] = {}
    board: Dict[str, Tuple[int, str, str, int]] = {}
    for sy, g in _games(view, seasons, "regular_season"):
        for pid, ln in g["_lines"].items():
            name, ppos = _who(g["_people"], pid)
            if not _pos_ok(ppos, pos) or ppos == "G" or (mine and str(ln.get("team_id")) != str(view.user_tid)):
                continue
            k = (sy, pid)
            n, start = cur.get(k, (0, ""))
            if _val(ln, key) > 0:
                n, start = n + 1, (start or str(g.get("iso") or "")[:10])
                if n > board.get(pid, (0,))[0]:
                    board[pid] = (n, name, _team(view, ln.get("team_id")), sy)
            else:
                n, start = 0, ""
            cur[k] = (n, start)
    if not board:
        return {"answer": f"No {label} streaks on record yet.", "analysis": [_note(view, all_time)]}
    ranked = sorted(board.items(), key=lambda kv: -kv[1][0])
    pid, (n, name, team, sy) = ranked[0]
    where = "in this league's history" if all_time else f"in {_season_lbl(seasons[0])}"
    active = cur.get((sy, pid), (0, ""))[0] == n and sy == seasons[-1]
    ans = f"Longest {label} streak {where}: {name} ({team}), {n} straight games{' and still going' if active else ''}."
    return {"answer": ans, "say": ans, "analysis": [_note(view, all_time)],
            "table": {"cols": ["Player", "Team", "Season", "Games"], "rows": [[b[1], b[2], _season_lbl(b[3]), b[0]] for _p, b in ranked[:15]],
                      "ids": [p for p, _b in ranked[:15]]}, "focus_ids": [pid]}


def _find_player(view: Any, q: str) -> Tuple[str, str]:
    names = sorted(((str(r.get("name") or ""), str(r.get("id") or "")) for r in view.rows() if r.get("name")), key=lambda x: -len(x[0]))
    for n, pid in names:
        if len(n) > 4 and n.lower() in q:
            return n, pid
    return "", ""


def _find_team(view: Any, q: str) -> str:
    for tid, meta in view.team_meta.items():
        for k in ("name", "nickname"):
            v = str(meta.get(k) or "").lower()
            if len(v) > 3 and re.search(r"\b" + re.escape(v) + r"\b", q):
                return str(tid)
    return ""


def player_career(view: Any, q: str) -> Optional[Dict[str, Any]]:
    name, pid = _find_player(view, q)
    if not pid:
        return None
    try:
        from services.legacy_hall import ensure_legacy  # noqa: WPS433

        pr = (ensure_legacy(view.session).get("players") or {}).get(pid) or {}
    except Exception:
        pr = {}
    rows = [x for x in pr.get("seasons") or [] if (x.get("scope") or "regular") == "regular" and not x.get("split")]
    if not rows:
        return {"answer": f"No career lines on record for {name}."}
    tot = {k: sum(int(x.get(k) or 0) for x in rows) for k in ("gp", "g", "a", "pts")}
    best = max(rows, key=lambda x: int(x.get("pts") or 0))
    sim = sum(1 for x in rows if x.get("source") == "simulated")
    ans = (f"{name} career (regular season): {tot['g']} goals, {tot['a']} assists, {tot['pts']} points in {tot['gp']} games. "
           f"Career high: {best.get('pts')} points ({best.get('g')} G) in {_season_lbl(int(best.get('season') or 0))}.")
    table = {"cols": ["Season", "Team", "GP", "G", "A", "P", "Source"],
             "rows": [[_season_lbl(int(x.get("season") or 0)), _team(view, x.get("team_id")), x.get("gp"), x.get("g"), x.get("a"), x.get("pts"),
                       "this save" if x.get("source") == "simulated" else "real NHL (before the save)"] for x in sorted(rows, key=lambda x: int(x.get("season") or 0))],
             "ids": []}
    note = (f"{sim} season{'s' if sim != 1 else ''} simulated in this save; the rest is his real NHL record from before the save."
            if sim < len(rows) else "Only seasons played in this save are on record for him (his pre-save NHL seasons haven't been imported).")
    return {"answer": ans, "say": ans, "analysis": [note],
            "table": table, "focus_ids": [pid]}


def games_with(view: Any, q: str, key: str, label: str, n: int, all_time: bool, pos: str, pos_lbl: str, mine: bool) -> Dict[str, Any]:
    seasons = _seasons(view, all_time)
    if not seasons:
        return _no_games(view, all_time)
    hits = []
    for sy, g in _games(view, seasons, "regular_season"):
        for pid, ln in g["_lines"].items():
            v = _val(ln, key)
            if v >= n:
                name, ppos = _who(g["_people"], pid)
                if _pos_ok(ppos, pos) and not (mine and str(ln.get("team_id")) != str(view.user_tid)):
                    opp = g.get("away") if str(ln.get("team_id")) == str(g.get("home")) else g.get("home")
                    hits.append((v, pid, name, _team(view, ln.get("team_id")), _team(view, opp), str(g.get("iso") or "")[:10]))
    where = "in this league's history" if all_time else f"in {_season_lbl(seasons[0])}"
    if not hits:
        return {"answer": f"No — nobody has had {n}+ {label} in a game {where}.", "analysis": [_note(view, all_time)]}
    hits.sort(key=lambda h: (-h[0], h[5]))
    first = min(hits, key=lambda h: h[5])
    ans = f"Yes — {len(hits)} time{'s' if len(hits) != 1 else ''} {where}. First: {first[2]} ({first[3]}) with {first[0]} vs {first[4]} on {first[5]}."
    return {"answer": ans, "say": ans, "analysis": [_note(view, all_time)],
            "table": {"cols": ["Player", "Team", "Vs", "Date", label.title()], "rows": [[h[2], h[3], h[4], h[5], h[0]] for h in hits[:20]], "ids": [h[1] for h in hits[:20]]}}


def team_record(view: Any, q: str, season: Optional[int]) -> Dict[str, Any]:
    from .data import archive

    seasons = {int(k): v for k, v in (archive(view.session).get("seasons") or {}).items()}
    if not seasons:
        return {"answer": "No completed seasons on record yet."}
    sy = season if season in seasons else max(seasons)
    st = seasons[sy].get("standings") or {}
    rows = sorted(st.items(), key=lambda kv: (-(kv[1].get("pts") or 0), -((kv[1].get("gf") or 0) - (kv[1].get("ga") or 0))))
    worst = bool(re.search(r"\bworst\b", q))
    if worst:
        rows = rows[::-1]
    tid, r = rows[0]
    nm = (view.team_meta.get(str(tid)) or {}).get("name") or tid
    ans = f"{'Worst' if worst else 'Best'} record in {_season_lbl(sy)}: the {nm}, {r.get('w')}-{r.get('l')}-{r.get('otl')} ({r.get('pts')} points, {r.get('gf')} GF, {r.get('ga')} GA)."
    return {"answer": ans, "say": ans, "analysis": [],
            "table": {"cols": ["Team", "W", "L", "OTL", "PTS", "GF", "GA"],
                      "rows": [[(view.team_meta.get(str(t)) or {}).get("abbr") or t, x.get("w"), x.get("l"), x.get("otl"), x.get("pts"), x.get("gf"), x.get("ga")] for t, x in rows[:16]]}}


def awards_count(view: Any, q: str) -> Dict[str, Any]:
    from .data import archive

    cnt: Dict[str, List[str]] = {}
    for sy, v in sorted((archive(view.session).get("seasons") or {}).items()):
        for aw in v.get("awards") or []:
            if str(aw.get("award_id") or "") in ("presidents", "stanley") or not aw.get("player_name") or aw.get("team_id") is None and not aw.get("player_id") and "trophy" in str(aw.get("player_name", "")).lower():
                continue
            cnt.setdefault(str(aw.get("player_name")), []).append(f"{aw.get('award')} ({_season_lbl(int(sy))})")
    if not cnt:
        return {"answer": "No player awards on record yet."}
    ranked = sorted(cnt.items(), key=lambda kv: -len(kv[1]))
    n0, a0 = ranked[0]
    ans = f"Most awards in this save: {n0}, {len(a0)} ({'; '.join(a0[:4])})."
    return {"answer": ans, "say": ans, "analysis": [],
            "table": {"cols": ["Player", "Awards", "Won"], "rows": [[n, len(a), "; ".join(a[:3])] for n, a in ranked[:12]]}}


def cups_count(view: Any, q: str) -> Dict[str, Any]:
    from .data import archive

    seasons = sorted((int(k), v) for k, v in (archive(view.session).get("seasons") or {}).items() if v.get("champion_id"))
    if not seasons:
        return {"answer": "No Stanley Cup has been awarded in this save yet."}
    cnt: Dict[str, List[str]] = {}
    for sy, v in seasons:
        cnt.setdefault(str(v["champion_id"]), []).append(_season_lbl(sy))
    ranked = sorted(cnt.items(), key=lambda kv: -len(kv[1]))
    nm = lambda t: (view.team_meta.get(str(t)) or {}).get("name") or t  # noqa: E731
    top, yrs = ranked[0]
    ties = [nm(t) for t, y in ranked[1:] if len(y) == len(yrs)]
    if len(yrs) == 1 and len(ranked) > 1:
        ans = f"No repeat champions yet: {len(ranked)} different teams have won the {len(seasons)} Cups in this save."
    else:
        ans = f"Most Stanley Cups in this save: the {nm(top)}, {len(yrs)} ({', '.join(yrs)})." + (f" Tied with {', '.join(ties)}." if ties else "")
    mine = len(cnt.get(str(view.user_tid), []))
    return {"answer": ans, "say": ans, "analysis": [f"Your Cups: {mine}."],
            "table": {"cols": ["Team", "Cups", "Seasons"], "rows": [[nm(t), len(y), ", ".join(y)] for t, y in ranked]}}


_PERIOD = {"1st": 0, "first": 0, "opening": 0, "2nd": 1, "second": 1, "middle": 1, "3rd": 2, "third": 2, "final": 2, "ot": 3, "overtime": 3}


def _ours_first(ours: bool, ans: str, mine_line: str, table: Dict[str, Any], extra: List[str]) -> Dict[str, Any]:
    if ours and mine_line:
        lead = mine_line.replace("You:", "Your record:" if "-" in mine_line and "%" not in mine_line else "You:", 1)
        return {"answer": lead, "say": lead, "analysis": [ans] + extra, "table": table}
    return {"answer": ans, "say": ans, "analysis": [mine_line] + extra, "table": table}


def team_splits(view: Any, q: str, season: Optional[int], all_time: bool) -> Optional[Dict[str, Any]]:
    """Team splits from the box scores: by period, home/road, overtime and shootouts, one-goal games,
    comebacks, power play / penalty kill."""
    pm = re.search(r"\b(1st|2nd|3rd|first|second|third|opening|middle|final)\s+periods?\b|\bperiod\s*([123])\b|\b(overtime|ot)\b", q)
    kind = ""
    if pm:
        kind = "period"
        idx = _PERIOD.get((pm.group(1) or pm.group(3) or "").lower(), (int(pm.group(2)) - 1) if pm.group(2) else 0)
    elif re.search(r"\bhome (record|team|ice)\b|\bbest at home\b|\bworst at home\b|\bat home\b", q):
        kind = "home"
    elif re.search(r"\broad (record|team)\b|\bon the road\b|\baway (record|games)\b", q):
        kind = "road"
    elif re.search(r"\bshootouts?\b", q):
        kind = "so"
    elif re.search(r"\bone[- ]goal games?\b|\bclose games\b", q):
        kind = "one_goal"
    elif re.search(r"\bcomebacks?\b|\bcome from behind\b|\btrailing after (?:two|2)\b", q):
        kind = "comeback"
    elif re.search(r"\bpower[- ]?play\b|\bpp ?%|\bpenalty kill\b|\bpk ?%", q) and re.search(r"\bteam\b|\bbest\b|\bworst\b|\bour\b|\bmy\b|\bleague\b", q):
        kind = "pk" if re.search(r"\bpenalty kill\b|\bpk\b", q) else "pp"
    if not kind:
        return None
    order = sorted(int(x) for x in (_book(view).get("order") or []))
    if not order:
        return _no_games(view, all_time)
    seasons = order if all_time else ([season] if season in order else _seasons(view, False))
    agg: Dict[str, Dict[str, float]] = {}

    def _t(tid: str) -> Dict[str, float]:
        return agg.setdefault(str(tid), {"gp": 0, "gf": 0, "ga": 0, "w": 0, "l": 0, "x": 0, "ppg": 0, "ppo": 0, "pkga": 0, "pko": 0})

    for _sy, g in _games(view, seasons, "regular_season"):
        h, a = str(g.get("home")), str(g.get("away"))
        hg, ag = int(g.get("hg") or 0), int(g.get("ag") or 0)
        per = g.get("periods") or [[], []]
        hp, ap = (list(per[0] or []), list(per[1] or [])) if len(per) == 2 else ([], [])
        for me, opp, mine_g, opp_g, my_p, op_p, is_home, pp_i in ((h, a, hg, ag, hp, ap, True, 0), (a, h, ag, hg, ap, hp, False, 1)):
            r = _t(me)
            won = mine_g > opp_g
            if kind == "period":
                if idx < len(my_p) and idx < len(op_p):
                    r["gp"] += 1
                    r["gf"] += int(my_p[idx] or 0)
                    r["ga"] += int(op_p[idx] or 0)
                continue
            if kind == "home" and not is_home or kind == "road" and is_home:
                continue
            if kind == "so" and not g.get("so"):
                continue
            if kind == "one_goal" and abs(mine_g - opp_g) != 1:
                continue
            if kind == "comeback":
                if len(my_p) < 3 or sum(my_p[:2]) >= sum(op_p[:2]):
                    continue
            if kind in ("pp", "pk"):
                pp = g.get("pp") or [[0, 0], [0, 0]]
                r["gp"] += 1
                r["ppg"] += int((pp[pp_i] or [0, 0])[0] or 0)
                r["ppo"] += int((pp[pp_i] or [0, 0])[1] or 0)
                r["pkga"] += int((pp[1 - pp_i] or [0, 0])[0] or 0)
                r["pko"] += int((pp[1 - pp_i] or [0, 0])[1] or 0)
                continue
            r["gp"] += 1
            r["gf"] += mine_g
            r["ga"] += opp_g
            if won:
                r["w"] += 1
            elif g.get("ot") or g.get("so"):
                r["x"] += 1
            else:
                r["l"] += 1
    rows = [(tid, r) for tid, r in agg.items() if r["gp"] > 0]
    if not rows:
        return {"answer": "Nothing on record for that split yet.", "analysis": [_note(view, all_time)]}
    ours = bool(re.search(r"\bour\b|\bmy\b|\bwe\b|\bus\b", q)) and not re.search(r"\bbest\b|\bworst\b|\bwho\b|\bwhich\b", q)
    worst = bool(re.search(r"\bworst\b|\blowest\b|\bleast\b", q))
    ab = lambda t: (view.team_meta.get(str(t)) or {}).get("abbr") or t  # noqa: E731
    nm = lambda t: (view.team_meta.get(str(t)) or {}).get("name") or t  # noqa: E731
    span = "in this save" if all_time else f"in {_season_lbl(seasons[0])}"
    mine_row = agg.get(str(view.user_tid))
    if kind == "period":
        label = ["1st period", "2nd period", "3rd period", "overtime"][min(idx, 3)]
        key = lambda r: (r[1]["gf"] - r[1]["ga"], r[1]["gf"])  # noqa: E731
        rows.sort(key=key, reverse=not worst)
        tid, r = rows[0]
        ans = (f"{'Worst' if worst else 'Best'} {label} team {span}: the {nm(tid)}, {int(r['gf'])} goals for and {int(r['ga'])} against "
               f"({int(r['gf'] - r['ga']):+d}) over {int(r['gp'])} games.")
        mine_line = (f"You: {int(mine_row['gf'])}-{int(mine_row['ga'])} ({int(mine_row['gf'] - mine_row['ga']):+d}) in the {label}, "
                     f"{[t for t, _ in rows].index(str(view.user_tid)) + 1 if not worst else len(rows) - [t for t, _ in rows].index(str(view.user_tid))} of {len(rows)}.") if mine_row and mine_row["gp"] else ""
        table = {"cols": ["Team", "GP", f"{label} GF", f"{label} GA", "Diff"],
                 "rows": [[ab(t), int(x["gp"]), int(x["gf"]), int(x["ga"]), f"{int(x['gf'] - x['ga']):+d}"] for t, x in rows[:32]]}
        return _ours_first(ours, ans, mine_line, table, ["Goals by period come from every stored box score."])
    if kind in ("pp", "pk"):
        if kind == "pp":
            val = lambda x: x["ppg"] / x["ppo"] if x["ppo"] else 0.0  # noqa: E731
            rows.sort(key=lambda r: val(r[1]), reverse=not worst)
        else:
            val = lambda x: 1 - x["pkga"] / x["pko"] if x["pko"] else 0.0  # noqa: E731
            rows.sort(key=lambda r: val(r[1]), reverse=not worst)
        tid, r = rows[0]
        lab = "power play" if kind == "pp" else "penalty kill"
        ans = f"{'Worst' if worst else 'Best'} {lab} {span}: the {nm(tid)}, {val(r) * 100:.1f}%."
        mine_line = f"You: {val(mine_row) * 100:.1f}%." if mine_row and mine_row["gp"] else ""
        table = {"cols": ["Team", "GP", "PP", "PPO" if kind == "pp" else "PK GA", "%"],
                 "rows": [[ab(t), int(x["gp"]), int(x["ppg"] if kind == "pp" else x["pkga"]), int(x["ppo"] if kind == "pp" else x["pko"]), f"{val(x) * 100:.1f}%"] for t, x in rows[:32]]}
        return _ours_first(ours, ans, mine_line, table, [])
    label = {"home": "home record", "road": "road record", "so": "shootout record", "one_goal": "record in one-goal games", "comeback": "record when trailing after two periods"}[kind]
    pct = lambda x: (x["w"] * 2 + x["x"]) / (2 * x["gp"]) if x["gp"] else 0  # noqa: E731
    rows.sort(key=lambda r: (pct(r[1]), r[1]["w"]), reverse=not worst)
    tid, r = rows[0]
    ans = f"{'Worst' if worst else 'Best'} {label} {span}: the {nm(tid)}, {int(r['w'])}-{int(r['l'])}-{int(r['x'])} in {int(r['gp'])} games."
    mine_line = f"You: {int(mine_row['w'])}-{int(mine_row['l'])}-{int(mine_row['x'])}." if mine_row and mine_row["gp"] else ""
    table = {"cols": ["Team", "GP", "W", "L", "OT/SO", "GF", "GA"],
             "rows": [[ab(t), int(x["gp"]), int(x["w"]), int(x["l"]), int(x["x"]), int(x["gf"]), int(x["ga"])] for t, x in rows[:32]]}
    return _ours_first(ours, ans, mine_line, table, [])


def player_goal_splits(view: Any, q: str, season: Optional[int], all_time: bool, pos: str, pos_lbl: str, mine: bool) -> Optional[Dict[str, Any]]:
    """Per-player splits from the goal log: goals/points by period, overtime, empty-net and game-winning goals."""
    pm = re.search(r"\b(1st|2nd|3rd|first|second|third|opening|middle|final)\s+periods?\b|\bperiod\s*([123])\b", q)
    kind = ""
    idx = 0
    if pm:
        kind = "period"
        idx = _PERIOD.get((pm.group(1) or "").lower(), (int(pm.group(2)) - 1) if pm.group(2) else 0) + 1
    elif re.search(r"\bovertime goals?\b|\bot goals?\b|\bovertime winners?\b", q):
        kind, idx = "period", 4
    elif re.search(r"\bempty[- ]net(ters| goals?)?\b|\ben goals?\b", q):
        kind = "en"
    elif re.search(r"\bgame[- ]winn(ing goals?|ers?)\b|\bgwg\b", q):
        kind = "gwg"
    if not kind:
        return None
    pts = bool(re.search(r"\bpoints?\b", q)) and kind == "period"
    order = sorted(int(x) for x in (_book(view).get("order") or []))
    if not order:
        return _no_games(view, all_time)
    seasons = order if all_time else ([season] if season in order else _seasons(view, False))
    tally: Dict[str, int] = {}
    teams: Dict[str, str] = {}
    people: Dict[str, Any] = {}
    games_logged = 0
    for _sy, g in _games(view, seasons, "regular_season"):
        people = g["_people"] or people
        goals = g.get("goals") or []
        if goals:
            games_logged += 1
        if kind == "gwg":
            gw = g.get("gwg")
            pid = str(gw[0] if isinstance(gw, (list, tuple)) and gw else gw or "")
            if pid:
                tally[pid] = tally.get(pid, 0) + 1
                teams[pid] = str((g["_lines"].get(pid) or {}).get("team_id") or "")
            continue
        for gl in goals:
            try:
                per, team_id, scorer, assists, en = int(gl[0] or 0), str(gl[2]), str(gl[3]), list(gl[4] or []), int(gl[6] or 0)
            except Exception:
                continue
            if kind == "period" and per != idx:
                continue
            if kind == "en" and not en:
                continue
            for pid in [scorer] + (assists if pts else []):
                if not pid:
                    continue
                tally[pid] = tally.get(pid, 0) + 1
                teams[pid] = team_id
    rows = []
    for pid, n in tally.items():
        name, ppos = _who(people, pid)
        if not _pos_ok(ppos, pos) or (mine and teams.get(pid) != str(view.user_tid)):
            continue
        if getattr(view, "_feat_team", "") and teams.get(pid) != str(view._feat_team):
            continue
        rows.append((n, pid, name, ppos, _team(view, teams.get(pid, ""))))
    label = {"period": (["", "1st period", "2nd period", "3rd period", "overtime"][idx] + (" points" if pts else " goals")),
             "en": "empty-net goals", "gwg": "game-winning goals"}[kind]
    span = "in this save" if all_time else f"in {_season_lbl(seasons[0])}"
    if not rows:
        return {"answer": f"No {label} on record {span}.", "analysis": [_note(view, all_time)]}
    rows.sort(key=lambda r: (-r[0], r[2]))
    n0, pid0, name0, _p, team0 = rows[0]
    ties = [r[2] for r in rows[1:] if r[0] == n0]
    ans = f"Most {label} {span}: {name0} ({team0}), {n0}." + (f" Tied with {', '.join(ties[:3])}." if ties else (f" Next: {rows[1][2]} ({rows[1][0]})." if len(rows) > 1 else ""))
    return {"answer": ans, "say": ans, "analysis": [f"From the goal log of {games_logged} games."],
            "table": {"cols": ["Player", "Team", "Pos", label.title()], "rows": [[r[2], r[4], r[3], r[0]] for r in rows[:15]], "ids": [r[1] for r in rows[:15]]},
            "focus_ids": [pid0]}


# --------------------------------------------------------------------------- router
def match(view: Any, raw: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """(intent, answer) when this is a box-score feat question, else None."""
    q = " ".join(str(raw or "").lower().replace("’", "'").split())
    if not q:
        return None
    ym = _YEAR.search(q)
    if ym and re.search(r"\bcup\b|\bchampion|\btitle\b", q) and not re.search(r"\bwill\b|\bpredict", q):
        return "feat:cup_year", cup_year(view, int(ym.group(1)))

    dm = re.search(r"\b(?:(first|1st|#1|no\.? ?1|number one|top)|(\d{1,3})(?:st|nd|rd|th)?)\s+(?:overall\s+)?(?:pick|selection|overall)\b", q)
    if dm and re.search(r"\bdraft|\boverall\b|\bpick\b|\bwent\b|\bselected\b", q) and not re.search(r"\bwho has\b|\bwho holds\b|\bmy picks?\b|\bour picks?\b", q):
        overall = 1 if dm.group(1) else int(dm.group(2))
        if 1 <= overall <= 230:
            return "feat:draft_pick", draft_pick(view, q, overall, int(ym.group(1)) if ym else None)

    all_time = bool(_HISTORY.search(q)) and not _THIS.search(q)
    try:
        view._feat_team = ""
    except Exception:
        pass
    try:
        view._feat_last = bool(re.search(r"\blast (season|year)\b|\bprevious season\b", q))
    except Exception:
        pass
    scope = "playoffs" if re.search(r"\bplayoffs?\b|\bpostseason\b", q) else "regular_season"
    pos, pos_lbl = _pos_filter(q)
    mine = bool(re.search(r"\b(my team|our team|on my team|for us|our)\b", q))

    if _HAT.search(q):
        per_season = bool(re.search(r"\b(in a|in one|single|one) season\b", q))
        name_hit = None
        m = re.search(r"how many hat[- ]?tricks? (?:does|has|did) ([a-z .'\-]+?) (?:have|got|get|scored|score)", q)
        if m:
            cand = m.group(1).strip()
            for r in view.rows():
                if str(r.get("name") or "").lower() == cand or str(r.get("name") or "").lower().endswith(" " + cand):
                    name_hit = str(r.get("name"))
                    break
        if per_season and not _THIS.search(q):
            all_time = True
        return "feat:hat_tricks", hat_tricks(view, q, all_time or per_season, per_season, pos, pos_lbl, mine, scope, name_hit)

    team_f = _find_team(view, q)
    if team_f and not mine:
        try:
            view._feat_team = team_f
        except Exception:
            pass
    player_q = bool(re.search(r"\bplayers?\b|\bscorers?\b|\bwho scored\b|\bwho has\b|\bwho had\b|\bindividual\b|\bgoalies?\b|\bscored\b|\bdefen[cs]em[ae]n\b|\bforwards?\b|\bd-?men\b", q)) \
        and not re.search(r"\bteams?\b|\bclubs?\b|\bwe\b|\bour\b", q)
    if player_q or re.search(r"\bempty[- ]net|\bgame[- ]winn|\bgwg\b|\bovertime goals?\b", q):
        pg = player_goal_splits(view, q, _season_from(view, q), all_time, pos, pos_lbl, mine)
        if pg:
            return "feat:player_splits", pg
    if not player_q:
        ts = team_splits(view, q, _season_from(view, q), all_time)
        if ts:
            return "feat:team_splits", ts
    if re.search(r"\bmost (?:stanley )?cups\b|\bmost championships\b|\bmost titles\b|\bwon the most cups\b|\brepeat champions?\b|\bback[- ]to[- ]back\b", q):
        return "feat:cups_count", cups_count(view, q)
    if re.search(r"\bmost awards\b|\bwon the most (?:awards|trophies)\b|\bmost trophies\b", q):
        return "feat:awards_count", awards_count(view, q)
    if re.search(r"\b(best|worst|top) record\b|\bmost points as a team\b|\bpresidents'? trophy\b", q):
        return "feat:team_record", team_record(view, q, _season_from(view, q))
    if re.search(r"\bcareer\b", q) and not re.search(r"\bmost\b|\bleaders?\b|\ball[- ]time\b", q):
        pc = player_career(view, q)
        if pc:
            return "feat:player_career", pc
    st0 = _stat(q)
    nm = re.search(r"\b(\d{1,2})\s*(?:\+\s*)?(?:goals?|points?|assists?|shots?|hits?|blocks?|saves?)\s+in (?:a|one|1|single) game\b", q)
    if nm and st0 and re.search(r"\banyone\b|\banybody\b|\bhas\b|\bdid\b|\bever\b|\bhow many\b|\bwho\b", q):
        if not _THIS.search(q):
            all_time = True
        return "feat:games_with", games_with(view, q, st0[0], st0[1], int(nm.group(1)), all_time, pos, pos_lbl, mine)

    # Streaks: "longest point streak", "goal streak this season".
    sm = re.search(r"\b(point|goal|assist)[- ]?(?:scoring )?streaks?\b", q)
    if sm:
        k = {"point": "pts", "goal": "g", "assist": "a"}[sm.group(1)]
        return "feat:streak", streak(view, q, k, sm.group(1), all_time, pos, pos_lbl, mine)

    season = _season_from(view, q)
    # "how did X do last season / in 2026-27", "X's stats last year"
    if re.search(r"\bhow (did|was|were)\b|\bstats?\b|\bnumbers\b|\bstat line\b|\bseason\b", q) and (season or getattr(view, "_feat_last", False) or _THIS.search(q)):
        ps = player_season(view, q, season)
        if ps:
            return "feat:player_season", ps

    gm = re.search(r"\b(?:at least|min(?:imum)?\.?|minimum of|with)\s*(\d{1,3})\s*(?:\+\s*)?(?:games|gp)\b|\b(\d{1,3})\s*\+\s*(?:games|gp)\b", q)
    min_gp = int(gm.group(1) or gm.group(2)) if gm else 0
    if re.search(r"\bsave (?:percentage|%|pct)\b|\bsv ?%|\bsv pct\b", q):
        return "feat:season_leader", season_leader(view, q, "sv_pct", "save percentage", season, min_gp, "G", "goalie", mine, scope, all_time)

    st = _stat(q)
    if not st:
        return None
    key, label = st
    span = re.search(r"\bover the (?:last|past) (?:\w+ )?(?:seasons?|years?)\b|\bin this save\b|\bsince the save\b|\bsince (?:we|i) (?:started|took over)\b|\bacross all seasons\b", q)
    if span and re.search(r"\bmost\b|\blead(?:s|er|ers)?\b|\bbest\b|\bhighest\b|\btop\b", q) and not re.search(r"\bsingle game\b|\bin a game\b|\bfirst\b", q):
        return "feat:season_leader", season_leader(view, q, key, label, None, min_gp, pos, pos_lbl, mine, scope, True)
    if (season or getattr(view, "_feat_last", False) or min_gp) and re.search(r"\bled\b|\blead(?:s|er|ers)?\b|\bmost\b|\bbest\b|\bhighest\b|\btop\b", q) \
            and not re.search(r"\bfirst\b|\bsingle game\b|\bin a game\b|\bone game\b", q):
        return "feat:season_leader", season_leader(view, q, key, label, season, min_gp, pos, pos_lbl, mine, scope, all_time)

    if _SINGLE.search(q) and re.search(r"\bmost\b|\brecord\b|\bhighest\b|\bbest\b", q):
        return "feat:single_game", single_game(view, q, key, label, not _THIS.search(q), pos, pos_lbl, mine, scope)

    m_in = re.search(r"\b(\d{1,3})\s*(?:\w+\s){0,2}?(?:in|within|through)\s*(?:his |their |the )?(?:first )?(\d{1,3})\s*games?\b", q)
    m_n = re.search(r"\b(\d{1,4})\s*(?:-|\s)?(?:" + "|".join(p for p, _k, _l in STATS) + r")", q)
    if m_in and re.search(r"\b(first|who|anyone|anybody|has|did|ever)\b", q):
        n, within = int(m_in.group(1)), int(m_in.group(2))
        if 0 < n <= 300 and 0 < within <= 100:
            if not _THIS.search(q):
                all_time = True
            return "feat:first_to", first_to(view, q, key, label, n, within, all_time, pos, pos_lbl, mine, scope)
    if m_n and re.search(r"\bfastest\b|\bquickest\b|\bfewest games\b", q):
        if not _THIS.search(q):
            all_time = True
        return "feat:fastest_to", fastest_to(view, q, key, label, int(m_n.group(1)), all_time, pos, pos_lbl, mine, scope)
    if m_n and re.search(r"\bfirst\b", q) and re.search(r"\bto\b|\breach|\bhit\b|\bscore|\bget\b", q):
        n = int(m_n.group(1))
        if 0 < n <= 1000:
            if _HISTORY.search(q) and not _THIS.search(q):
                all_time = True
            return "feat:first_to", first_to(view, q, key, label, n, None, all_time, pos, pos_lbl, mine, scope)
    return None


# Questions the classic intents routinely misread, rewritten to the wording that routes right.
_REDIRECTS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\b(most |biggest |worst )?over[- ]?paid\b|\bworst (contract|deal|value)\b|\bbad contracts?\b"), "worst contract on my team"),
    (re.compile(r"\b(most |biggest |best )?under[- ]?paid\b|\bbest (contract|value deal|bargain)\b|\bbargain contracts?\b"), "best value contract on my team"),
]


def redirect(raw: str) -> Optional[str]:
    q = " ".join(str(raw or "").lower().split())
    if re.search(r"\b(league|in the nhl|any team|across)\b", q):
        return None
    for pat, to in _REDIRECTS:
        if pat.search(q):
            return to
    return None
