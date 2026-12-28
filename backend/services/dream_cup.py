"""The Dream Cup: the best teams of your whole career play each other for one trophy.

A past team is rebuilt from the season book: who played for it, how good he was that year, and what he scored. Eight
teams, best of seven, one knockout bracket. Before each of your series you may borrow one player from another of your
own past teams; every player can help you once. Nothing here changes the real season.

A team can also leave the game as a short text code. A friend pastes it into their own game, and the two teams meet.

State: ``session.dream_cup`` = {"cup": {...} or None, "won": [{"key", "label", "mine"}], "friends": [team]}.
"""
from __future__ import annotations

import base64
import json
import logging
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

# Measured on 165 clubs of the real engine: strength from top line, second line, bottom six, top pair, other four, goalie.
WEIGHTS = (0.00745, 0.0074, 0.00405, 0.00541, 0.00978, 0.00601)
BASE = -2.85062
SIZE = 8
MODES = {"champions": "Cup champions first", "best": "The strongest teams", "mine": "My own teams first"}
SCORES = ((0, 16), (1, 27), (2, 29), (3, 18), (4, 8), (5, 2))      # goals of the losing team
MARGIN = ((1, 46), (2, 28), (3, 17), (4, 7), (5, 2))
_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _ce():
    from services import contract_economy as ce

    return ce


def _state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "dream_cup", None)
    if not isinstance(st, dict):
        st = s.dream_cup = {"cup": None, "won": []}
    return st


def _group(pos: Any) -> str:
    p = str(pos or "").upper()
    return "G" if p.startswith("G") else "D" if "D" in p else "F"


def _year(y: int) -> str:
    return f"{y}-{(y + 1) % 100:02d}"


def _pick(rows: Any, rnd: Any) -> int:
    x = rnd.random() * sum(w for _, w in rows)
    for v, w in rows:
        x -= w
        if x <= 0:
            return v
    return rows[-1][0]


# ------------------------------------------------------------------ the teams
def _line_up(men: List[Dict[str, Any]]) -> Optional[Dict[str, List[Dict[str, Any]]]]:
    """Twelve forwards, six defenders and a goalie; men with a real share of the season come first."""
    out = {}
    for g, n, gp in (("F", 12, 15), ("D", 6, 15), ("G", 1, 12)):
        rows = [m for m in men if m["group"] == g]
        rows.sort(key=lambda m: (m["gp"] >= gp, m["ovr"], m["gp"]), reverse=True)
        if len(rows) < n:
            return None
        out[g] = sorted(rows[:n], key=lambda m: -m["ovr"])
    return out


def _strength(up: Dict[str, List[Dict[str, Any]]]) -> float:
    f, d, g = ([m["ovr"] for m in up[k]] for k in "FDG")
    parts = (sum(f[:3]) / 3, sum(f[3:6]) / 3, sum(f[6:12]) / 6, sum(d[:2]) / 2, sum(d[2:6]) / 4, g[0])
    return BASE + sum(w * v for w, v in zip(WEIGHTS, parts))


def _names(h: Dict[str, Any], tid: str, version: Any, s: Any) -> Dict[str, str]:
    fr = (h.get("franchises") or {}).get(tid) or {}
    ident = fr.get("original_identity") or {}
    for v in fr.get("identity_versions") or []:
        if v.get("version") == version:
            ident = v.get("identity") or ident
    t = {str(k): x for k, x in s.team_by_id.items()}.get(tid)
    return {"abbr": str(ident.get("abbreviation") or getattr(t, "abbreviation", "") or ""),
            "club": str(ident.get("nickname") or getattr(t, "name", "") or "Team")}


def _mine(s: Any) -> set:
    """Every club-season you ran."""
    out = set()
    for st in (getattr(s, "gm_career", None) or {}).get("stints") or []:
        for x in st.get("seasons") or []:
            out.add(f"{x.get('season')}:{st.get('team_id')}")
    return out


def _over(s: Any, year: int) -> bool:
    return year < int(getattr(s, "season_calendar_year", 0) or 0) or str(getattr(s, "phase", "")) not in ("preseason", "regular", "playoffs")


def book(s: Any) -> Dict[str, Dict[str, Any]]:
    """key "2028:10" -> team. Only finished seasons count."""
    from services.legacy_hall import ensure_legacy

    h = ensure_legacy(s)
    seasons = {int(y): x for y, x in (h.get("seasons") or {}).items() if x.get("standings") and _over(s, int(y))}
    sign = (id(s), str(getattr(s, "user_team_id", "")), tuple(sorted(seasons)), str(getattr(s, "phase", "")))
    had = _CACHE.get("book")
    if had and had[0] == sign:
        return had[1]
    men: Dict[str, List[Dict[str, Any]]] = {}
    for pid, p in (h.get("players") or {}).items():
        for r in p.get("seasons") or []:
            if r.get("scope") != "regular" or int(r.get("season") or 0) not in seasons or not r.get("gp") or not r.get("ovr"):
                continue
            men.setdefault(f"{r['season']}:{r['team_id']}", []).append({
                "id": str(pid), "name": p.get("name") or "Unknown", "pos": p.get("position") or "", "group": _group(p.get("position")),
                "ovr": float(r["ovr"]), "gp": int(r["gp"]), "g": int(r.get("g") or 0), "a": int(r.get("a") or 0), "age": r.get("age")})
    mine, out = _mine(s), {}
    for y, x in seasons.items():
        cup = str(x.get("champion_id") or "")
        for tid, r in x["standings"].items():
            key = f"{y}:{tid}"
            up = _line_up(men.get(key) or [])
            if not up:
                continue
            who = _names(h, str(tid), r.get("identity_version"), s)
            out[key] = {"key": key, "season": y, "team_id": str(tid), **who, "label": f"{who['club']} {_year(y)}", "up": up, "power": _strength(up),
                        "record": f"{r.get('w', 0)}-{r.get('l', 0)}-{r.get('otl', 0)}", "pts": int(r.get("pts") or 0),
                        "champion": bool(cup) and cup == str(tid), "mine": key in mine}
    _CACHE["book"] = (sign, out)
    return out


def _now(s: Any) -> Optional[Dict[str, Any]]:
    """This year's team, everyone healthy, on the same scale. His last full season says how he scores."""
    ce = _ce()
    t = {str(k): x for k, x in s.team_by_id.items()}.get(str(getattr(s, "user_team_id", "")))
    if t is None:
        return None
    from services.legacy_hall import ensure_legacy

    h, men, y = ensure_legacy(s), [], int(getattr(s, "season_calendar_year", 0) or 0)
    for p in t.roster:
        rows = [r for r in ((h.get("players") or {}).get(str(p.id)) or {}).get("seasons") or [] if r.get("scope") == "regular" and int(r.get("gp") or 0) >= 20]
        r = rows[-1] if rows else {}
        men.append({"id": str(p.id), "name": ce._player_name(p), "pos": ce._player_pos(p), "group": _group(ce._player_pos(p)), "ovr": round(ce._player_ovr(p)),
                    "gp": int(r.get("gp") or 82), "g": int(r.get("g") or 0), "a": int(r.get("a") or 0), "new": not r})
    up = _line_up(men)
    if not up:
        return None
    tid = str(s.user_team_id)
    for m in up["F"] + up["D"]:
        if m.pop("new", False):                      # no season behind him: a normal line for a man this good
            rate = max(0.0, m["ovr"] - 62) * (1.0 if m["group"] == "F" else 0.45)
            m["g"], m["a"] = round(rate * 0.95), round(rate * 1.25)
    who = _names(h, tid, None, s)
    rec = _record(s, tid)
    return {"key": "today", "season": y, "team_id": tid, **who, "label": f"{who['club']} today", "up": up, "power": _strength(up),
            "record": rec[0], "pts": rec[1], "champion": False, "mine": True}


def _record(s: Any, tid: str) -> Tuple[str, int]:
    r = {str(k): v for k, v in (getattr(getattr(s, "standings", None), "records", None) or {}).items()}.get(tid)
    w, l, o = (int(getattr(r, k, 0) or 0) for k in ("wins", "losses", "otl")) if r is not None else (0, 0, 0)
    return f"{w}-{l}-{o}", 2 * w + o


# ------------------------------------------------------------------ friends
def code_of(t: Dict[str, Any]) -> str:
    """The team as text: club, year, record, and nineteen men with overall, games, goals and assists."""
    men = [[m["name"], m["pos"], round(m["ovr"]), m["gp"], m["g"], m["a"]] for g in "FDG" for m in t["up"][g]]
    raw = json.dumps([t["abbr"], t["club"], t["season"], t["record"], t["pts"], int(t["champion"]), t["team_id"], men], ensure_ascii=False, separators=(",", ":"))
    return "CUP1" + base64.urlsafe_b64encode(zlib.compress(raw.encode(), 9)).decode().rstrip("=")


def _text(v: Any, n: int) -> str:
    return "".join(c for c in str(v) if c.isalnum() or c in " .'-").strip()[:n]


def _num(v: Any, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(v)))


def from_code(code: str) -> Dict[str, Any]:
    """Somebody else's text: trust nothing in it."""
    bad = ValueError("That code does not work. Copy the whole code and try again.")
    code = "".join(str(code or "").split())
    if not code.startswith("CUP1") or len(code) > 6000:
        raise bad
    try:
        body = code[4:]
        box = zlib.decompressobj()
        raw = box.decompress(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)), 20000)
        if box.unconsumed_tail or not box.eof:
            raise bad
        abbr, club, season, record, pts, champ, tid, men = json.loads(raw.decode())
        mark = f"{zlib.crc32(raw):08x}"
        rows = []
        for i, (name, pos, ovr, gp, g, a) in enumerate(list(men)[:19]):
            pos = _text(pos, 3).upper()
            rows.append({"id": f"{mark}-{i}", "name": _text(name, 32) or "Unknown", "pos": pos, "group": _group(pos), "ovr": float(_num(ovr, 40, 99)),
                         "gp": _num(gp, 1, 90), "g": _num(g, 0, 120), "a": _num(a, 0, 170)})
        up = _line_up(rows)
        if not up:
            raise bad
        season, club = _num(season, 1900, 2200), _text(club, 24) or "Team"
        win = [str(_num(x, 0, 90)) for x in str(record).split("-")][:3]
        return {"key": f"friend:{mark}", "season": season, "team_id": _text(tid, 6), "abbr": _text(abbr, 4).upper(), "club": club, "label": f"{club} {_year(season)}", "up": up,
                "power": _strength(up), "record": "-".join(win), "pts": _num(pts, 0, 180), "champion": bool(champ), "mine": False, "friend": True}
    except ValueError:
        raise bad
    except Exception:
        raise bad


def _all(s: Any) -> Dict[str, Dict[str, Any]]:
    """Every team that can play: the book, teams from friends, and today's team (frozen once a cup has started)."""
    st = _state(s)
    out = {**book(s), **{t["key"]: t for t in st.get("friends") or []}}
    t = (st.get("cup") or {}).get("today") or _now(s)
    if t:
        out["today"] = t
    return out


# ------------------------------------------------------------------ the games
def _p(gap: float) -> float:
    from services.season_machine import _p as real

    return real(gap)


def _series_odds(a: float, b: float) -> float:
    p = (4 * _p(a - b) + 3 * (1.0 - _p(b - a))) / 7
    q = 1 - p
    return p ** 4 * (1 + 4 * q + 10 * q * q + 20 * q ** 3)


def _odds(powers: List[float]) -> List[int]:
    """Chance to win the whole thing from here, worked out exactly round by round."""
    alive = [{i: 1.0} for i in range(len(powers))]
    while len(alive) > 1:
        step = []
        for x, y in zip(alive[::2], alive[1::2]):
            z: Dict[int, float] = {}
            for i, pi in x.items():
                for j, pj in y.items():
                    w = _series_odds(powers[i], powers[j])
                    z[i] = z.get(i, 0.0) + pi * pj * w
                    z[j] = z.get(j, 0.0) + pi * pj * (1 - w)
            step.append(z)
        alive = step
    return [round(100 * alive[0].get(i, 0.0)) for i in range(len(powers))]


def _goal(up: Dict[str, List[Dict[str, Any]]], side: int, book_: Dict[Any, List[int]], rnd: Any) -> str:
    # The same man can be on both teams, in two different years.
    men = up["F"] + up["D"]
    w = [(i, max(0.02, m["g"] / max(20, m["gp"]))) for i, m in enumerate(men)]
    who = _pick(w, rnd)
    book_.setdefault((side, men[who]["id"]), [0, 0])[0] += 1
    helpers = [(i, max(0.03, m["a"] / max(20, m["gp"]))) for i, m in enumerate(men) if i != who]
    for _ in range(_pick(((0, 6), (1, 20), (2, 74)), rnd)):
        k = _pick(helpers, rnd)
        helpers = [x for x in helpers if x[0] != k]
        book_.setdefault((side, men[k]["id"]), [0, 0])[1] += 1
    return men[who]["name"]


def _play(a: Dict[str, Any], b: Dict[str, Any], rnd: Any) -> Dict[str, Any]:
    """Best of seven. a has home ice."""
    wins, games, marks = [0, 0], [], {}
    while max(wins) < 4:
        home = len(games) in (0, 1, 4, 6)
        p = _p(a["power"] - b["power"]) if home else 1.0 - _p(b["power"] - a["power"])
        won = 0 if rnd.random() < p else 1
        lose = _pick(SCORES, rnd)
        by = _pick(MARGIN, rnd)
        ot = by == 1 and rnd.random() < 0.45
        score = [lose + by, lose] if won == 0 else [lose, lose + by]
        last = ""
        for side, t in ((1 - won, (a, b)[1 - won]), (won, (a, b)[won])):
            for _ in range(score[side]):
                last = _goal(t["up"], side, marks, rnd)
        wins[won] += 1
        games.append({"score": score, "ot": ot, "hero": last, "home": 0 if home else 1})
    w = 0 if wins[0] == 4 else 1
    best = {}
    men = {(side, m["id"]): (m, side) for side, t in enumerate((a, b)) for m in t["up"]["F"] + t["up"]["D"]}
    rows = sorted(((v[0] + v[1], v[0], k) for k, v in marks.items()), reverse=True)
    stars = [{"id": k[1], "name": men[k][0]["name"], "side": men[k][1], "g": g, "a": t - g} for t, g, k in rows if k in men]
    top = next((x for x in stars if x["side"] == w), None)
    let = sum(g["score"][1 - w] for g in games) / len(games)
    goalie = (a, b)[w]["up"]["G"][0]
    if let <= 1.6 or not top:
        best = {"id": goalie["id"], "name": goalie["name"], "why": f"{let:.1f} goals against a game"}
    else:
        best = {"id": top["id"], "name": top["name"], "why": f"{top['g']} goal{'s' * (top['g'] != 1)}, {top['a']} assist{'s' * (top['a'] != 1)}"}
    return {"wins": wins, "winner": w, "games": games, "mvp": best, "stars": stars[:4]}


# ------------------------------------------------------------------ the bracket
def _field(b: Dict[str, Dict[str, Any]], me: str, mode: str) -> List[str]:
    rest = [t for k, t in b.items() if k not in (me, "today")]
    first = {"champions": lambda t: t["champion"], "mine": lambda t: t["mine"], "best": lambda t: False}[mode]
    rest.sort(key=lambda t: (bool(t.get("friend")), bool(first(t)), t["power"]), reverse=True)
    rows = sorted([b[me]] + rest[:SIZE - 1], key=lambda t: -t["power"])
    return [rows[i]["key"] for i in (0, 7, 3, 4, 1, 6, 2, 5)]


def _with(t: Dict[str, Any], guest: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not guest:
        return t
    men = [m for g in "FDG" for m in t["up"][g] if m["id"] != guest["id"]] + [guest]
    up = _line_up(men) or t["up"]
    return {**t, "up": up, "power": _strength(up)}


def _guests(b: Dict[str, Dict[str, Any]], cup: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Who can help the most, one row per man, never himself in another year."""
    me, out = b.get(cup["me"]), {}
    if me is None:
        return []
    have = {m["id"]: m["ovr"] for g in "FDG" for m in me["up"][g]}
    for k, t in b.items():
        if not t["mine"] or k == cup["me"]:
            continue
        for g in "FDG":
            for m in t["up"][g]:
                if m["id"] in cup["used"] or m["ovr"] <= have.get(m["id"], 0):
                    continue
                gain = _with(me, m)["power"] - me["power"]
                if gain > 0.0005 and gain > out.get(m["id"], {"gain": 0})["gain"]:
                    out[m["id"]] = {"key": f"{k}|{m['id']}", "gain": gain, "name": m["name"], "pos": m["pos"], "ovr": round(m["ovr"]), "from": t["label"]}
    return sorted(out.values(), key=lambda x: -x["gain"])[:12]


def _guest(b: Dict[str, Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    if not key:
        return None
    team, pid = key.split("|", 1)
    t = b.get(team)
    return next((m for g in "FDG" for m in t["up"][g] if m["id"] == pid), None) if t else None


def _brief(t: Dict[str, Any], rank: int = 0) -> Dict[str, Any]:
    men = sorted((m for g in "FDG" for m in t["up"][g]), key=lambda m: -m["ovr"])[:3]
    return {k: t[k] for k in ("key", "abbr", "club", "label", "record", "pts", "champion", "mine", "team_id", "season")} | {
        "rank": rank, "friend": bool(t.get("friend")), "stars": [{"id": m["id"], "name": m["name"], "ovr": round(m["ovr"])} for m in men]}


def _alive(cup: Dict[str, Any]) -> List[str]:
    keys = list(cup["field"])
    for rnd in cup["rounds"]:
        keys = [r["keys"][r["winner"]] for r in rnd]
    return keys


def payload(s: Any) -> Dict[str, Any]:
    b, st = book(s), _state(s)
    if len(b) < SIZE:
        return {"on": False, "need": "Finish your first season. The teams of that season then become the first field."}
    past, b = b, _all(s)
    order = sorted(past.values(), key=lambda t: -t["power"])
    rank = {t["key"]: i + 1 for i, t in enumerate(order)}
    cup = st.get("cup")
    if cup and any(k not in b for k in cup["field"]):
        cup = st["cup"] = None
    titles: Dict[str, int] = {}
    for w in st["won"]:
        titles[w["key"]] = titles.get(w["key"], 0) + 1
    for k, t in b.items():
        rank.setdefault(k, 1 + sum(x["power"] > t["power"] for x in order))
    mine = [t for t in order if t["mine"]]
    now = b.get("today")
    out = {
        "on": True, "count": len(past), "modes": MODES,
        "mine": [{**_brief(t, rank[t["key"]]), "code": code_of(t)} for t in ([now] if now else []) + mine],
        "friends": [_brief(t, rank[t["key"]]) for t in st.get("friends") or []],
        "top": [{**_brief(t, rank[t["key"]]), "titles": titles.get(t["key"], 0)} for t in order[:10]],
        "now": {"rank": rank["today"], "of": len(past) + 1} if now else None,
        "won": st["won"][-6:][::-1],
    }
    if cup:
        alive = _alive(cup)
        teams = {k: _brief(b[k], rank[k]) for k in cup["field"]}
        g = _guest(b, cup.get("guest") or "")
        power = [(_with(b[k], g) if k == cup["me"] else b[k])["power"] for k in alive]
        out["cup"] = {"me": cup["me"], "teams": teams, "field": cup["field"], "rounds": cup["rounds"], "alive": alive, "mode": cup["mode"], "helped": cup["helped"],
                      "odds": dict(zip(alive, _odds(power))) if len(alive) > 1 else {}, "done": len(alive) == 1,
                      "guest": cup.get("guest") or "", "guests": _guests(b, cup) if cup["me"] in alive and len(alive) > 1 else []}
        if cup["me"] in alive and len(alive) > 1:
            i = alive.index(cup["me"])
            foe = alive[i ^ 1]
            plain = _series_odds(b[cup["me"]]["power"], b[foe]["power"])
            out["cup"]["next"] = {"foe": foe, "chance": round(100 * _series_odds(power[i], b[foe]["power"])), "plain": round(100 * plain)}
            for x in out["cup"]["guests"]:
                x["chance"] = round(100 * _series_odds(b[cup["me"]]["power"] + x.pop("gain"), b[foe]["power"]))
    return out


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = _state(s), str(body.get("do") or "")
    if len(book(s)) < SIZE:
        raise ValueError("Finish your first season first.")
    b = _all(s)
    if do == "add":
        t = from_code(body.get("code") or "")
        if t["key"] in b:
            raise ValueError("That team is already here.")
        st["friends"] = ((st.get("friends") or []) + [t])[-SIZE + 1:]
        return {"ok": True, "message": f"The {t['label']} are in. They play in your next Dream Cup."}
    if do == "drop":
        if st.get("cup") and body.get("key") in st["cup"]["field"]:
            raise ValueError("They are playing right now. Finish or stop this Dream Cup first.")
        st["friends"] = [t for t in st.get("friends") or [] if t["key"] != body.get("key")]
        return {"ok": True, "message": "Removed."}
    if do == "start":
        me, mode = str(body.get("me") or ""), str(body.get("mode") or "champions")
        if me not in b or mode not in MODES:
            raise ValueError("Pick your team first.")
        st["cup"] = {"me": me, "mode": mode, "field": _field(b, me, mode), "rounds": [], "used": [], "guest": "", "helped": [], "today": b.get("today") if me == "today" else None}
        return {"ok": True, "message": "The field is set."}
    cup = st.get("cup")
    if not cup:
        raise ValueError("Start a Dream Cup first.")
    if do == "quit":
        st["cup"] = None
        return {"ok": True, "message": "Back to the start."}
    alive = _alive(cup)
    if len(alive) == 1:
        raise ValueError("This Dream Cup is over.")
    if do == "guest":
        key = str(body.get("key") or "")
        if key and key not in {x["key"] for x in _guests(b, cup)}:
            raise ValueError("He can't help you in this round.")
        cup["guest"] = key
        return {"ok": True, "message": f"{_guest(b, key)['name']} joins you for this round." if key else "You go without a guest."}
    if do != "play":
        raise ValueError("Unknown Dream Cup action.")
    rnd, g, res = random.Random(), _guest(b, cup.get("guest") or ""), []
    for x, y in zip(alive[::2], alive[1::2]):
        if b[y]["power"] > b[x]["power"]:
            x, y = y, x
        r = _play(*[_with(b[k], g) if k == cup["me"] else b[k] for k in (x, y)], rnd)
        res.append({"keys": [x, y], **r})
    if g and cup["me"] in alive:
        cup["used"].append(g["id"])
        cup["helped"].append({"round": len(cup["rounds"]), "name": g["name"]})
    cup["guest"] = ""
    cup["rounds"].append(res)
    left = _alive(cup)
    if len(left) == 1:
        t = b[left[0]]
        st["won"].append({"key": t["key"], "label": t["label"], "mine": t["key"] == cup["me"], "me": b[cup["me"]]["label"], "abbr": t["abbr"]})
        del st["won"][:-60]
        return {"ok": True, "message": f"The {t['label']} win the Dream Cup."}
    if cup["me"] in alive and cup["me"] not in left:
        return {"ok": True, "message": "Your team is out."}
    return {"ok": True, "message": "The round is over."}
