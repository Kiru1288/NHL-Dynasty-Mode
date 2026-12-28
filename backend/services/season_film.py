"""The season film: a short documentary of the user's own year.

Everything on screen is read from the save (box scores, trades, injuries, coaching log, playoffs, awards);
nothing is invented. A film is built when the season is over, rebuilt as the awards come in, and then kept
in ``session.films`` so a long career ends up with a shelf of them.
"""
from __future__ import annotations

import logging
import re
import zlib
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from services.bench_buzz_features import _I, _player_name, _player_pos, _regular_games, _winner_loser

_log = logging.getLogger(__name__)

KEEP = 40
ROUNDS = {1: "the first round", 2: "the second round", 3: "the conference final", 4: "the Cup Final"}


def _tid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _team(s: Any, tid: str) -> Any:
    return (getattr(s, "team_by_id", None) or {}).get(tid)


def _abbr(s: Any, tid: str) -> str:
    t = _team(s, tid)
    return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or "")


def _nick(s: Any, tid: str) -> str:
    t = _team(s, tid)
    return str(getattr(t, "name", "") or getattr(t, "nickname", "") or getattr(t, "city", "") or "they")


def _the(s: Any, tid: str) -> str:
    n = _nick(s, tid)
    return n if n.lower().startswith("the ") else f"the {n}"


def _cap(x: str) -> str:
    return x[:1].upper() + x[1:]


def _when(iso: str) -> str:
    try:
        d = date.fromisoformat(str(iso)[:10])
    except ValueError:
        return ""
    return f"{d.strftime('%B')} {d.day}"


def _n(k: int, one: str, many: str = "") -> str:
    return f"{k} {one if k == 1 else many or one + 's'}"


def _pick(key: Any, *options: str) -> str:
    return options[zlib.crc32(str(key).encode()) % len(options)]


# ------------------------------------------------------------------ the raw year
def _rows(s: Any, tid: str) -> List[Dict[str, Any]]:
    out, run = [], 0
    for g in _regular_games(s):
        h = str(g.get("home"))
        if tid not in (h, str(g.get("away"))):
            continue
        home = tid == h
        win, _lose, extra = _winner_loser(g)
        if not win:
            continue
        us, them = (g["hg"], g["ag"]) if home else (g["ag"], g["hg"])
        res = "W" if win == tid else "OTL" if extra else "L"
        run += 1 if res == "W" else -1 if res == "L" else 0
        per = g.get("periods") or []
        mine, theirs = (per[0], per[1]) if home and len(per) == 2 else (per[1], per[0]) if len(per) == 2 else ([], [])
        a = b = low = high = 0
        for x, y in zip(mine[:3], theirs[:3]):
            a, b = a + int(x or 0), b + int(y or 0)
            low, high = min(low, a - b), max(high, a - b)
        out.append({"g": g, "day": int(g["day"]), "iso": str(g.get("iso") or ""), "home": home, "opp": str(g["away"] if home else g["home"]),
                    "us": int(us), "them": int(them), "res": res, "pts": {"W": 2, "OTL": 1, "L": 0}[res], "run": run, "down": -low, "up": high, "extra": extra,
                    "how": "in a shootout" if g.get("so") else "in overtime" if g.get("ot") else ""})
    return out


def _rec(rows: List[Dict[str, Any]]) -> str:
    c = {k: sum(r["res"] == k for r in rows) for k in ("W", "L", "OTL")}
    return f"{c['W']}-{c['L']}-{c['OTL']}"


def _streak(rows: List[Dict[str, Any]], ok) -> Tuple[int, int]:
    """(start index, length) of the longest stretch where ``ok`` holds."""
    best, at, n = (0, 0), 0, 0
    for i, r in enumerate(rows):
        n = n + 1 if ok(r) else 0
        at = i if n == 1 else at
        if n > best[1]:
            best = (at, n)
    return best


def _line(g: Dict[str, Any], pid: str) -> Dict[str, int]:
    row = (g.get("lines") or {}).get(pid) or []
    return {k: int(row[i] or 0) if len(row) > i else 0 for k, i in _I.items() if k in ("gp", "g", "a", "saves", "shots_against", "ga")}


def _best_line(s: Any, r: Dict[str, Any], tid: str) -> Optional[Tuple[str, int, int]]:
    top = None
    for pid, row in (r["g"].get("lines") or {}).items():
        if not row or str(row[0]) != tid:
            continue
        ln = _line(r["g"], pid)
        if ln["g"] + ln["a"] and (top is None or (ln["g"] + ln["a"], ln["g"]) > (top[1] + top[2], top[1])):
            top = (pid, ln["g"], ln["a"])
    return top


def _person(s: Any, pid: str) -> Dict[str, Any]:
    from services.gm_powers import _headshot

    face: Dict[str, Any] = {}
    for t in (getattr(s, "team_by_id", None) or {}).values():
        p = next((x for x in list(getattr(t, "roster", None) or []) + list(getattr(t, "ahl_roster", None) or []) if str(getattr(x, "id", "")) == pid), None)
        if p is not None:
            face = _headshot(p)
            break
    return {"face": face, "id": pid, "name": _player_name(s, pid), "pos": _player_pos(s, pid)}


def _scoreboard(s: Any, r: Dict[str, Any], tid: str) -> Dict[str, Any]:
    per = r["g"].get("periods") or []
    mine, theirs = ((per[0], per[1]) if r["home"] else (per[1], per[0])) if len(per) == 2 else ([], [])
    return {"us": _abbr(s, tid), "them": _abbr(s, r["opp"]), "us_id": tid, "them_id": r["opp"], "a": r["us"], "b": r["them"], "home": r["home"],
            "periods": [[int(x or 0) for x in mine[:3]], [int(x or 0) for x in theirs[:3]]], "how": r["how"], "date": _when(r["iso"])}


def _causes(s: Any, tid: str, lo: str, hi: str) -> List[Dict[str, Any]]:
    """What the club did, or had done to it, between two dates."""
    out = []
    for r in ((getattr(s, "coaching", None) or {}).get("log") or []):
        if str(r.get("team_id")) == tid and lo <= str(r.get("iso") or r.get("date") or "") <= hi and "interim" not in str(r.get("title", "")).lower():
            out.append({"w": 3, "iso": str(r.get("iso") or r.get("date")), "text": str(r.get("title")).rstrip(".")})
    for t in _trades(s, tid, lo, hi):
        if t["in"]:
            out.append({"w": 2 + t["size"] / 10.0, "iso": t["iso"], "text": f"you traded for {t['in'][0]['name']}", "trade": t})
    for r in getattr(s, "injury_log_major", None) or []:
        if str(r.get("team_id")) == tid and lo <= str(r.get("calendar_iso") or "") <= hi:
            out.append({"w": 1.0 + min(1.0, int(r.get("games") or 0) / 60.0), "iso": str(r["calendar_iso"]), "hurt": True,
                        "text": f"{r.get('player_name')} went down for {_n(int(r.get('games') or 0), 'game')}"})
    return sorted(out, key=lambda r: -r["w"])


def _trades(s: Any, tid: str, lo: str, hi: str) -> List[Dict[str, Any]]:
    out = []
    for t in ((getattr(s, "legacy", None) or {}).get("trades") or {}).values():
        if tid not in [str(x) for x in t.get("teams") or []] or not lo <= str(t.get("iso") or "") <= hi:
            continue
        came = [p for p in t.get("players") or [] if str(p.get("to_team_id")) == tid]
        went = [p for p in t.get("players") or [] if str(p.get("from_team_id")) == tid]
        picks_in = [p for p in t.get("picks") or [] if str(p.get("to_team_id")) == tid]
        picks_out = [p for p in t.get("picks") or [] if str(p.get("from_team_id")) == tid]
        out.append({"iso": str(t["iso"]), "in": [{"id": str(p["player_id"]), "name": str(p.get("name"))} for p in came],
                    "out": [{"id": str(p["player_id"]), "name": str(p.get("name"))} for p in went], "picks_in": len(picks_in), "picks_out": len(picks_out),
                    "with": next((str(x) for x in t["teams"] if str(x) != tid), ""), "size": 0.0})
    return out


def _since(rows: List[Dict[str, Any]], every: List[Dict[str, Any]], pid: str, iso: str, tid: str, ours: bool) -> Tuple[int, int, int]:
    """(games, goals, points) after a date, for this club or for the club he went to."""
    gp = g = p = 0
    for r in (rows if ours else every):
        x = r["g"] if ours else r
        if str(x.get("iso") or "") <= iso:
            continue
        row = (x.get("lines") or {}).get(pid)
        if row and (str(row[0]) == tid) == ours:
            ln = _line(x, pid)
            gp, g, p = gp + 1, g + ln["g"], p + ln["g"] + ln["a"]
    return gp, g, p


# ------------------------------------------------------------------ playoffs
def _playoffs(s: Any, tid: str, sy: int) -> Dict[str, Any]:
    from services.legacy_hall import _playoff_series

    pay = getattr(s, "playoff_payload", None) or {}
    if int(pay.get("season_year") or 0) != sy:
        return {"in": False, "series": []}
    mine = []
    for x in _playoff_series(s):
        hi, lo = str(x["team_high_id"]), str(x["team_low_id"])
        if tid not in (hi, lo):
            continue
        a, b = int(x.get("wins_high") or 0), int(x.get("wins_low") or 0)
        if tid == lo:
            a, b = b, a
        opp = lo if tid == hi else hi
        games = [y for y in x["games"] if y["winner_id"]]
        mine.append({"round": int(x["round_index"]), "opp": opp, "abbr": _abbr(s, opp), "won": a, "lost": b, "games": games})
    mine.sort(key=lambda r: r["round"])
    champ = str(pay.get("champion_id") or getattr(s, "champion_id", "") or "")
    return {"in": bool(mine), "series": mine, "champ": champ == tid and bool(mine), "champion": champ}


# ------------------------------------------------------------------ the film
def _title(rank: int, clubs: int, po: Dict[str, Any], last: Optional[Dict[str, Any]], pts: int, turned: float, key: Any) -> Tuple[str, str]:
    if po.get("champ"):
        return "Champions", "The year the Cup came home"
    if po["in"]:
        last_r = po["series"][-1]
        if last_r["round"] >= 4:
            return "One Series Short", "All the way to the last night of the season"
        if last_r["round"] == 1 and rank <= 6:
            return "Gone in Round One", "A great winter and a very short spring"
        if last_r["lost"] == 4 and last_r["won"] == 3:
            return "Game Seven", "It came down to one night"
        if last and pts - int(last.get("pts") or 0) >= 15:
            return "The Climb", f"{pts - int(last['pts'])} points better than a year ago"
        return _pick(key, "The Long Way Round", "Into the Spring", "Eighty-Four and Then Some"), "A playoff year, and what it took"
    if rank >= clubs - 2:
        return "The Bottom", "A season spent looking up"
    if last and int(last.get("pts") or 0) - pts >= 15:
        return "The Fall", f"{int(last['pts']) - pts} points worse than a year ago"
    if turned > 0.3:
        return "Too Late", "The team arrived. The season was nearly over"
    if turned < -0.3:
        return "It Slipped Away", "They had it, and then they did not"
    return _pick(key, "Spring Without Hockey", "The Wrong Side of the Line", "Nearly"), "Eighty-four games and no invitation"


def make(s: Any) -> Optional[Dict[str, Any]]:
    tid, sy = _tid(s), int(getattr(s, "season_calendar_year", 0) or 0)
    rows = _rows(s, tid)
    if len(rows) < 40:
        return None
    every = _regular_games(s)
    first, last_iso = rows[0]["iso"], rows[-1]["iso"]
    nick, the = _nick(s, tid), _the(s, tid)
    pts = sum(r["pts"] for r in rows)
    table: Dict[str, List[int]] = {}
    for g in every:
        w, l, x = _winner_loser(g)
        if w:
            table.setdefault(w, [0, 0])[0] += 2
            table[w][1] += 1
            table.setdefault(l, [0, 0])[0] += int(x)
    rank = 1 + sum(tuple(v) > tuple(table[tid]) for v in table.values())
    legacy = getattr(s, "legacy", None) or {}
    prev = (((legacy.get("seasons") or {}).get(str(sy - 1)) or (legacy.get("seasons") or {}).get(sy - 1) or {}).get("standings") or {}).get(tid)
    po = _playoffs(s, tid, sy)
    scenes: List[Dict[str, Any]] = []

    # Where did it turn? The day that splits the year into its two most different halves.
    turn, best = None, 0.0
    for i in range(15, len(rows) - 15):
        a, b = sum(r["pts"] for r in rows[:i]) / i, sum(r["pts"] for r in rows[i:]) / (len(rows) - i)
        if abs(b - a) > abs(best) + 1e-9:
            turn, best = i, b - a
    title, sub = _title(rank, len(table), po, prev, pts, best, f"{sy}{tid}")

    # 1 · Cold open
    line = f"{_cap(the)} played {len(rows)} games and took {pts} points: {_rec(rows)}, {_ord(rank)} of {len(table)} in the league."
    if prev:
        d = pts - int(prev.get("pts") or 0)
        line += f" A year ago it was {prev.get('pts')}." if abs(d) < 3 else f" That is {_n(abs(d), 'point')} {'better' if d > 0 else 'worse'} than a year ago."
    scenes.append({"kind": "open", "kicker": f"{sy}-{str(sy + 1)[2:]}", "head": title, "sub": sub, "text": line,
                   "stats": [{"v": _rec(rows), "l": "Record"}, {"v": pts, "l": "Points"}, {"v": _ord(rank), "l": f"Of {len(table)}"}]})

    # 2 · The shape of the year
    wi, wn = _streak(rows, lambda r: r["res"] == "W")
    li, ln_ = _streak(rows, lambda r: r["res"] != "W")
    start = rows[:15]
    how = sum(r["pts"] for r in start)
    opening = "They came out flying" if how >= 20 else "They started well" if how >= 17 else "They started slowly" if how >= 11 else "They started terribly"
    marks = [{"i": wi + wn - 1, "label": f"{wn} straight wins", "good": True}, {"i": li + ln_ - 1, "label": f"{ln_} without a win", "good": False}]
    text = f"{opening}: {_rec(start)} through fifteen games."
    a, b = (wi, f"The best stretch was {_n(wn, 'straight win')}, ending {_when(rows[wi + wn - 1]['iso'])}."), (li, f"The worst was {_n(ln_, 'game')} without a win from {_when(rows[li]['iso'])}.")
    text += " " + " ".join(x[1] for x in sorted((a, b)))
    scenes.append({"kind": "shape", "kicker": "The shape of it", "head": "Hot, cold, hot" if wi < li and rows[-1]["run"] > rows[li + ln_ - 1]["run"] + 3 else "Eighty-four nights" if len(rows) == 84 else f"{len(rows)} nights",
                   "text": text, "curve": [r["run"] for r in rows], "marks": marks})

    # 3 · The best night
    def worth(r: Dict[str, Any]) -> float:
        if r["res"] != "W":
            return -1.0
        top = _best_line(s, r, tid)
        return r["down"] * 3.0 + (r["us"] - r["them"]) * 0.9 + (2.0 if r["how"] else 0) + max(0, (top[1] + top[2] - 3) if top else 0) * 1.6 + max(0, (top[1] - 2) if top else 0) * 1.5
    r = max(rows, key=worth)
    top = _best_line(s, r, tid)
    margin = r["us"] - r["them"]
    if r["down"] >= 2:
        head, text = f"Down {r['down']}, won it", f"On {_when(r['iso'])} {the} trailed {_the(s, r['opp'])} by {r['down']} and won {r['us']}-{r['them']}{' ' + r['how'] if r['how'] else ''}."
    elif margin >= 5:
        head, text = f"{r['us']} goals in one night", f"On {_when(r['iso'])} they beat {_the(s, r['opp'])} {r['us']}-{r['them']}. Nothing else this year came that easily."
    else:
        head, text = "The night to keep", f"On {_when(r['iso'])} they beat {_the(s, r['opp'])} {r['us']}-{r['them']}{' ' + r['how'] if r['how'] else ''}."
    people = []
    if top and top[1] + top[2] >= 2:
        people = [_person(s, top[0])]
        bits = [_n(top[1], "goal")] if top[1] else []
        bits += [_n(top[2], "assist")] if top[2] else []
        text += f" {people[0]['name']} had {' and '.join(bits)}."
    scenes.append({"kind": "game", "kicker": "The best night", "head": head, "text": text, "score": _scoreboard(s, r, tid), "people": people, "good": True})

    # 4 · The worst night
    bad = max((x for x in rows if x["res"] != "W"), key=lambda x: (x["them"] - x["us"]) + x["up"] * 1.7, default=None)
    if bad:
        if bad["up"] >= 2:
            head, text = f"Up {bad['up']}, lost it", f"On {_when(bad['iso'])} they led {_the(s, bad['opp'])} by {bad['up']} and lost {bad['them']}-{bad['us']}{' ' + bad['how'] if bad['how'] else ''}."
        else:
            head, text = f"{bad['them']}-{bad['us']}", f"On {_when(bad['iso'])}, {_the(s, bad['opp'])} beat them {bad['them']}-{bad['us']}."
        i = rows.index(bad)
        after = rows[i + 1:i + 6]
        if len(after) == 5:
            w = sum(x["res"] == "W" for x in after)
            text += " They won all of the next five." if w == 5 else f" They won {w} of the next five." if w >= 3 else f" They won only {_n(w, 'of the next five', 'of the next five')}." if w else " They did not win any of the next five."
        scenes.append({"kind": "game", "kicker": "The worst night", "head": head, "text": text, "score": _scoreboard(s, bad, tid), "people": [], "good": False})

    # 5 · The turn
    if turn and abs(best) >= 0.3:
        up = best > 0
        lo, hi = rows[max(0, turn - 4)]["iso"], rows[min(len(rows) - 1, turn + 2)]["iso"]
        why = [c for c in _causes(s, tid, lo, hi) if bool(c.get("hurt")) != up or c["w"] >= 3]
        text = f"Before {_when(rows[turn]['iso'])}: {_rec(rows[:turn])}. From then on: {_rec(rows[turn:])}."
        text += f" That was the week {why[0]['text']}." if why else " No trade and no firing explains it. It just changed."
        scenes.append({"kind": "turn", "kicker": "The turn", "head": f"Everything changed on {_when(rows[turn]['iso'])}" if abs(best) >= 0.5 else f"It {'came together' if up else 'cooled off' if sum(r['pts'] for r in rows[turn:]) >= 1.05 * (len(rows) - turn) else 'came apart'} in {_when(rows[turn]['iso']).split()[0]}",
                       "text": text, "curve": [r["run"] for r in rows], "at": turn, "good": up,
                       "stats": [{"v": f"{sum(r['pts'] for r in rows[:turn]) / turn:.2f}", "l": "Points a game before"}, {"v": f"{sum(r['pts'] for r in rows[turn:]) / (len(rows) - turn):.2f}", "l": "After"}]})

    # 6 · The deal
    deals = []
    for t in _trades(s, tid, first[:4] + "-07-01", last_iso):
        got = [(_since(rows, every, p["id"], t["iso"], tid, True), p) for p in t["in"]]
        gave = [(_since(rows, every, p["id"], t["iso"], tid, False), p) for p in t["out"]]
        t["size"] = sum(x[0][2] + x[0][0] * 0.2 for x in got + gave)
        deals.append((t["size"], t, sorted(got, key=lambda x: -x[0][2]), sorted(gave, key=lambda x: -x[0][2])))
    if deals:
        _z, t, got, gave = max(deals, key=lambda x: x[0])
        if _z >= 8:
            def side(rs: List[Any], picks: int, none: str) -> str:
                bits = [f"{p['name']} ({_n(st[2], 'point')} in {st[0]})" if st[0] else p["name"] for st, p in rs[:3]]
                bits += [_n(picks, "draft pick")] if picks else []
                return ", ".join(bits) or none
            a, b = sum(x[0][2] for x in got), sum(x[0][2] for x in gave)
            verdict = "So far you are ahead." if a > b + 8 else "So far they are ahead." if b > a + 8 and not t["picks_in"] else "Too early to call."
            scenes.append({"kind": "deal", "kicker": "The deal", "head": f"The {_nick(s, t['with'])} trade" if t["with"] else "The trade",
                           "text": f"{_when(t['iso'])}. In: {side(got, t['picks_in'], 'nothing')}. Out: {side(gave, t['picks_out'], 'nothing')}. {verdict}",
                           "people": [_person(s, x[1]["id"]) for x in got[:1] + gave[:1]], "stats": [{"v": a, "l": "Points in"}, {"v": b, "l": "Points out"}]})

    # 7 · The star, 8 · The leap
    stats = getattr(s, "player_season_stats", None) or {}
    old = ((getattr(s, "player_season_archive", None) or {}).get(str(sy - 1)) or {})
    club = [r for r in stats.values() if str(r.get("team_id")) == tid and str(r.get("position") or "").upper() != "G" and int(r.get("gp") or 0) >= 25]
    if club:
        club.sort(key=lambda r: (-int(r.get("pts") or 0), -int(r.get("g") or 0)))
        m = club[0]
        pid = str(m["player_id"])
        text = f"{m['name']} led the team with {_n(int(m['g']), 'goal')} and {_n(int(m['a']), 'assist')} in {_n(int(m['gp']), 'game')}."
        if len(club) > 1:
            gap = int(m["pts"]) - int(club[1]["pts"])
            text += f" {club[1]['name']} was {_n(gap, 'point')} behind." if gap <= 5 else f" Nobody else was within {gap}."
        scenes.append({"kind": "star", "kicker": "The star", "head": str(m["name"]), "text": text, "people": [_person(s, pid)],
                       "stats": [{"v": int(m["g"]), "l": "Goals"}, {"v": int(m["a"]), "l": "Assists"}, {"v": int(m["pts"]), "l": "Points"}]})
        jump = []
        for r in club:
            o = old.get(str(r["player_id"])) or {}
            if r is not m and int(o.get("gp") or 0) >= 30 and int(r["pts"]) >= 25:
                jump.append((int(r["pts"]) / int(r["gp"]) - int(o["pts"]) / int(o["gp"]), r, o))
        if jump:
            d, r, o = max(jump, key=lambda x: x[0])
            if d >= 0.2:
                scenes.append({"kind": "star", "kicker": "The leap", "head": str(r["name"]), "people": [_person(s, str(r["player_id"]))],
                               "text": f"Last year: {_n(int(o['pts']), 'point')} in {_n(int(o['gp']), 'game')}. This year: {int(r['pts'])} in {int(r['gp'])}. No one on the team grew more.",
                               "stats": [{"v": int(o["pts"]), "l": "Last year"}, {"v": int(r["pts"]), "l": "This year"}]})

    # 9 · The rival
    vs: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        vs.setdefault(r["opp"], []).append(r)
    big = [(o, x) for o, x in vs.items() if len(x) >= 3]
    if big:
        def edge(x: List[Dict[str, Any]]) -> float:
            return sum((1 if r["res"] == "W" else -1) + (r["us"] - r["them"]) * 0.05 for r in x)
        o, x = max(big, key=lambda z: abs(edge(z[1])))
        w = sum(r["res"] == "W" for r in x)
        if w in (0, len(x)):
            scenes.append({"kind": "rival", "kicker": "The one you owned" if w else "The one that owned you", "head": _nick(s, o), "good": bool(w), "opp_id": o, "opp": _abbr(s, o),
                           "text": f"{len(x)} meetings, {'every one a win' if w else 'and not a single win'}. Goals: {sum(r['us'] for r in x)} for, {sum(r['them'] for r in x)} against.",
                           "stats": [{"v": f"{r['us']}-{r['them']}", "l": _when(r["iso"])} for r in x[:4]]})

    # 10 · The spring
    if po["in"]:
        lines = []
        for x in po["series"]:
            res = "beat" if x["won"] > x["lost"] else "lost to"
            lines.append(f"{_cap(ROUNDS.get(x['round'], 'a round'))}: {res} {_the(s, x['opp'])} in {x['won'] + x['lost']}.")
        end = po["series"][-1]
        ots = sum(1 for x in po["series"] for g in x["games"] if g["ot_periods"])
        text = " ".join(lines) + (f" {_n(ots, 'game')} went to overtime." if ots else "")
        scenes.append({"kind": "spring", "kicker": "The spring", "head": "Stanley Cup champions" if po["champ"] else f"Out in {ROUNDS.get(end['round'], 'the playoffs')}", "good": po["champ"], "text": text,
                       "series": [{"abbr": x["abbr"], "opp_id": x["opp"], "won": x["won"], "lost": x["lost"], "round": x["round"],
                                   "games": [{"w": str(g["winner_id"]) == tid, "ot": bool(g["ot_periods"]), "s": (f"{g['home_score']}-{g['away_score']}" if str(g["home_id"]) == tid else f"{g['away_score']}-{g['home_score']}")} for g in x["games"]]} for x in po["series"]]})
    else:
        conf = [t for t in table if _conf(s, t) == _conf(s, tid)]
        line_pts = sorted((table[t][0] for t in conf), reverse=True)[7] if len(conf) >= 8 else 0
        gap = max(0, line_pts - pts)
        champ = str(getattr(s, "champion_id", "") or "")
        text = f"The last playoff team in the conference finished with {line_pts} points. {_cap(the)} had {pts}." if gap else "They had the points of a playoff team and still missed."
        if champ and champ != tid:
            text += f" {_cap(_the(s, champ))} won the Cup."
        scenes.append({"kind": "spring", "kicker": "The spring", "head": f"{_n(gap, 'point')} short" if gap else "Out on the last day", "good": False, "text": text, "series": []})

    # 11 · Credits
    won = []
    aw = getattr(s, "awards_payload", None) or {}
    told = str(getattr(s, "offseason_stage", "") or "") not in ("", "None", "awards")      # never spoil awards night
    if told and int(aw.get("season") or 0) == sy:
        for a in aw.get("official_results") or []:
            if str(a.get("winner_team_id")) == tid and a.get("winner_name"):
                who = "" if str(a.get("winner_player_id") or "") in ("", tid) else str(a["winner_name"])
                won.append({"award": str(a.get("name")), "who": who})
    me = _team(s, tid)
    gone = []
    for p in getattr(me, "roster", None) or []:
        c = getattr(p, "contract", None)
        yrs = c.get("years_remaining") if isinstance(c, dict) else getattr(c, "years_remaining", None)
        if yrs is not None and int(yrs or 0) <= 1 and not getattr(p, "retired", False):
            r = stats.get(str(getattr(p, "id", ""))) or {}
            gone.append((int(r.get("pts") or 0) + int(r.get("w") or 0) * 2, str(getattr(getattr(p, "identity", None), "name", "") or "")))
    gone = [n for _v, n in sorted(gone, reverse=True)[:3] if n]
    text = (f"{_n(len(won), 'trophy', 'trophies')} came home." if won else "No trophies this year." if told else "Awards night is still to come.")
    if gone:
        text += f" Contracts running out: {', '.join(gone)}."
    text += " The next film starts in October."
    scenes.append({"kind": "credits", "kicker": "Roll credits", "head": title, "text": text, "awards": won[:8],
                   "cast": [{"name": str(r["name"]), "line": f"{int(r['g'])} G, {int(r['a'])} A"} for r in club[:12]]})
    return {"season": sy, "label": f"{sy}-{str(sy + 1)[2:]}", "team_id": tid, "abbr": _abbr(s, tid), "club": nick, "title": title, "sub": sub,
            "record": _rec(rows), "pts": pts, "result": ("Won the Cup" if po.get("champ") else f"Out in {ROUNDS.get(po['series'][-1]['round'], 'the playoffs')}") if po["in"] else "Missed the playoffs",
            "won_cup": bool(po.get("champ")), "scenes": scenes}


def _ord(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _conf(s: Any, tid: str) -> str:
    t = _team(s, tid)
    return str(getattr(t, "conference", "") or "")


# ------------------------------------------------------------------ the shelf
def store(s: Any) -> Optional[Dict[str, Any]]:
    try:
        f = make(s)
    except Exception:
        _log.exception("season film failed")
        return None
    films = getattr(s, "films", None)
    if not isinstance(films, dict):
        films = s.films = {}
    if f:
        films[str(f["season"])] = f
        for k in sorted(films, key=int)[:-KEEP]:
            films.pop(k, None)
    return f


def on_offseason_stage(s: Any, stage: str) -> None:
    """Built once the Cup is won, then again when the awards are out. Tells the user once."""
    if stage not in ("awards", "retirements", "board_of_governors"):
        return
    f = store(s)
    if f and stage == "retirements" and getattr(s, "_film_told", None) != f["season"]:
        s._film_told = f["season"]
        from services.user_season_alerts import _popup as show

        body = f"{f['title']}: {f['record']}, {f['result'][:1].lower()}{f['result'][1:]}."
        show(s, f"film:{f['season']}", {"headline": "Your season film is ready", "summary": body, "body": body, "source_label": "Film room", "theme": "info",
                                        "event_type": "season_film", "summer": True, "actions": [{"id": "open_film", "label": "Watch"}]})


def shelf(s: Any) -> Dict[str, Any]:
    films = getattr(s, "films", None) or {}
    if str(getattr(s, "phase", "") or "") not in ("preseason", "regular", "playoffs", "playoff_ready"):
        if str(int(getattr(s, "season_calendar_year", 0) or 0)) not in films:
            store(s)
            films = getattr(s, "films", None) or {}
    keys = ("season", "label", "title", "sub", "record", "pts", "result", "won_cup", "abbr", "club", "team_id")
    return {"films": [{k: films[y].get(k) for k in keys} | {"scenes": len(films[y]["scenes"])} for y in sorted(films, key=int, reverse=True)]}


def film(s: Any, season: int) -> Dict[str, Any]:
    f = (getattr(s, "films", None) or {}).get(str(season))
    if not f:
        raise KeyError(season)
    return f


def narrate(s: Any, season: int) -> Dict[str, Any]:
    """Audio keys for each scene, read by the game's own announcer voice when it is running."""
    from services import live_tts

    def say(t: str) -> str:
        t = re.sub(r"\b(\d+)-(\d+)-(\d+)\b", r"\1, \2 and \3", t)       # 47-30-7
        return re.sub(r"\b(\d+)-(\d+)\b", r"\1 to \2", t)               # 6-2

    return {"keys": [live_tts.request_clip(say(f"{x['head']}. {x['text']}"), "en", "pbp", "calm") for x in film(s, season)["scenes"]]}
