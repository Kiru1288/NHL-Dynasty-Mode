"""Challenges made by players of this game, for other players to beat.

A maker picks a club, changes its roster (swap players in and out, edit them, invent new ones), sets the
house rules, the goal and how many seasons there are. The challenge becomes a short code that can be sent
to anyone; pasting the code puts it in their list. Nothing goes online: there is no server behind this, the
code *is* the challenge. As in the games this is modelled on, a challenge says whether its own maker has
beaten it, and it keeps your tries and wins.

A code can come from a stranger, so ``clean`` rebuilds every challenge field by field and nothing else gets in.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import random
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from services import challenge_rules as cr
from services.fantasy_draft import _abbr, _group, _name, _pid, _teams, _uid

_log = logging.getLogger(__name__)
PREFIX = "NHLCH1-"
GOALS = tuple(cr.GOALS)
SEATS = ("C", "W", "D", "G")
NEED = {"F": 12, "D": 6, "G": 2}
ROSTER = (20, 23)
MAX_CODE = 24_000        # characters in a pasted code
MAX_JSON = 60_000        # bytes it may unpack to
MAX_ITEMS = 200


class BadChallenge(ValueError):
    pass


# ------------------------------------------------------------------ files
def _saves() -> Path:
    base = os.environ.get("CHALLENGE_LIBRARY_DIR")
    return Path(base) if base else Path(__file__).resolve().parent.parent / "saves"


def _write(name: str, data: Any) -> None:
    f = _saves() / name
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(f)


def _read(f: Path) -> Any:
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def library() -> Dict[str, Any]:
    d = _read(_saves() / "community_challenges.json")
    d = d if isinstance(d, dict) else {}
    return {"maker": str(d.get("maker") or ""), "items": d.get("items") if isinstance(d.get("items"), dict) else {}}


def _keep(lib: Dict[str, Any]) -> None:
    _write("community_challenges.json", lib)


# ------------------------------------------------------------------ the rosters a maker works from
def make_book(s: Any) -> Dict[str, Any]:
    from services import contract_economy as ce

    league, year = s.sim.league, int(s.season_calendar_year)
    clubs = []
    cap = 0.0
    for t in _teams(s).values():
        snap = ce.get_team_cap_snapshot_full(t, league, s.sim, season_year=year)
        cap = float(snap["upper_limit_m"])
        clubs.append({"abbr": _abbr(t), "name": _name(t), "pay": round(float(snap["total_cap_hit_m"]), 2),
                      "players": [_row(p, a == "ahl_roster") for a in ("roster", "ahl_roster") for p in (getattr(t, a, None) or [])]})
    return {"season": year, "cap": round(cap, 1), "clubs": sorted(clubs, key=lambda c: c["name"])}


def _row(p: Any, farm: bool) -> Dict[str, Any]:
    from services import challenges as ch
    from services import contract_economy as ce

    k = getattr(p, "contract", None)
    years = int((k.get("years_remaining") if isinstance(k, dict) else getattr(k, "years_remaining", 0)) or 1)
    return {"id": _pid(p), "n": p.name, "p": ch._pos(p), "a": ch._age(p), "o": int(round(ch._ovr(p))),
            "t": int(round(ce._player_potential99(p))), "h": round(ch._hit(p), 2), "y": years, **({"farm": 1} if farm else {})}


def note_book(s: Any) -> None:
    """Every real-NHL start refreshes the rosters the maker shows."""
    try:
        _write("challenge_rosters.json", make_book(s))
    except Exception:
        _log.exception("challenge rosters could not be kept")


def book() -> Dict[str, Any]:
    d = _read(_saves() / "challenge_rosters.json")
    if not (isinstance(d, dict) and d.get("clubs")):
        d = _read(Path(__file__).resolve().parent.parent / "data" / "challenge_rosters.json")
    return d if isinstance(d, dict) else {"season": 0, "cap": 0, "clubs": []}


# ------------------------------------------------------------------ one challenge
def _text(v: Any, most: int) -> str:
    return " ".join("".join(c if c.isprintable() else " " for c in str(v or "")).split())[:most]


def _int(v: Any, lo: int, hi: int, dflt: int) -> int:
    try:
        return max(lo, min(hi, int(float(v))))
    except (TypeError, ValueError, OverflowError):
        return dflt


def _money(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        f = 0.0
    return round(max(0.0, min(20.0, f if f == f else 0.0)), 2)      # 0 is an entry-level or minimum deal: no cap hit


def _pay(m: float) -> str:
    return f"${m:.1f}M" if m > 0 else "no cap hit"


def _card(d: Dict[str, Any]) -> Dict[str, Any]:
    o = _int(d.get("o"), 45, 99, 75)
    return {"o": o, "t": max(o, _int(d.get("t"), 45, 99, o)), "h": _money(d.get("h")), "y": _int(d.get("y"), 1, 8, 1)}


def _list(v: Any) -> List[Dict[str, Any]]:
    return [x for x in v if isinstance(x, dict)][:60] if isinstance(v, list) else []


def clean(raw: Any) -> Dict[str, Any]:
    """The challenge rebuilt from what we understand of it. Raises BadChallenge when it cannot be played."""
    if not isinstance(raw, dict):
        raise BadChallenge("That is not a challenge.")
    title = _text(raw.get("title"), 40)
    if len(title) < 3:
        raise BadChallenge("Give the challenge a name.")
    if raw.get("goal") not in GOALS:
        raise BadChallenge("Pick a goal.")
    club = _text(raw.get("club"), 4).upper()
    if not club:
        raise BadChallenge("Pick a club.")
    n = _int(raw.get("seasons"), cr.LEAST.get(raw["goal"], 1), 10, 3)
    rules = cr.clean_rules(raw.get("rules"))
    if cr.clash(rules):
        raise BadChallenge(cr.clash(rules))
    ids = lambda v: list({_text(x.get("id"), 40): {"id": _text(x.get("id"), 40), "n": _text(x.get("n"), 40)} for x in _list(v) if x.get("id")}.values())  # noqa: E731
    edit = raw.get("edit") if isinstance(raw.get("edit"), dict) else {}
    out = {
        "v": 1, "title": title, "pitch": _text(raw.get("pitch"), 160), "maker": _text(raw.get("maker"), 24) or "Unknown", "club": club,
        "goal": raw["goal"], "seasons": n, "by": cr.windows(n), "rules": rules,
        "out": ids(raw.get("out")), "in": ids(raw.get("in")),
        "edit": {_text(k, 40): {**_card(v), "n": _text(v.get("n"), 40)} for k, v in list(edit.items())[:60] if isinstance(v, dict)},
        "made": [{"n": _text(x.get("n"), 32) or "New player", "p": x.get("p") if x.get("p") in SEATS else "C", "a": _int(x.get("a"), 18, 45, 25), **_card(x)} for x in _list(raw.get("made"))[:23]],
        "picks": _int(raw.get("picks"), 0, 3, 0),
    }
    out["id"] = "c_" + hashlib.sha1(json.dumps(out, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    proof = raw.get("proof")
    if isinstance(proof, dict) and proof.get("medal") in ("gold", "silver", "bronze"):
        out["proof"] = {"medal": proof["medal"], "seasons": _int(proof.get("seasons"), 1, 10, 1)}
    return out


def encode(c: Dict[str, Any]) -> str:
    body = {k: v for k, v in c.items() if k not in ("id", "by", "stars") and v not in ({}, [], 0)}
    return PREFIX + base64.urlsafe_b64encode(zlib.compress(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii").rstrip("=")


def decode(code: str) -> Dict[str, Any]:
    text = "".join(str(code or "").split())
    at = text.find(PREFIX)
    if at < 0:
        raise BadChallenge("That is not a challenge code. A code starts with " + PREFIX)
    text = text[at + len(PREFIX):]
    if len(text) > MAX_CODE:
        raise BadChallenge("That code is too long to be a challenge.")
    try:
        z = zlib.decompressobj()
        data = z.decompress(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)), MAX_JSON)
        if not z.eof:
            raise ValueError("cut short")
        raw = json.loads(data.decode("utf-8"))
    except Exception as e:
        raise BadChallenge("Part of the code is missing. Copy all of it and try again.") from e
    return clean(raw)


# ------------------------------------------------------------------ what the roster looks like
def roster(c: Dict[str, Any], b: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], float, Dict[str, Any]]:
    """(players, payroll, club) after the maker's changes."""
    b = b or book()
    club = next((x for x in b["clubs"] if x["abbr"] == c["club"]), None)
    if club is None:
        raise BadChallenge(f"There is no club called {c['club']} here.")
    everyone = {p["id"]: p for x in b["clubs"] for p in x["players"]}
    gone = {x["id"] for x in c["out"]}
    base = [p for p in club["players"] if not p.get("farm")]
    have = {p["id"] for p in base} - gone
    rows = [p for p in base if p["id"] not in gone] + [everyone[x["id"]] for x in c["in"] if x["id"] in everyone and x["id"] not in have]
    rows = [{**p, **{k: v for k, v in c["edit"].get(p["id"], {}).items() if k != "n"}} for p in rows]
    rows += [{**p, "id": f"made{i}", "made": 1} for i, p in enumerate(c["made"])]
    pay = club["pay"] - sum(p["h"] for p in base) + sum(p["h"] for p in rows)
    return rows, round(pay, 2), club


def _power(rows: List[Dict[str, Any]]) -> float:
    by: Dict[str, List[int]] = {"F": [], "D": [], "G": []}
    for p in rows:
        by[_group(p["p"])].append(p["o"])
    top = lambda g, n: sum(sorted(by[g], reverse=True)[:n]) / n  # noqa: E731
    return 0.52 * top("F", 12) + 0.30 * top("D", 6) + 0.18 * top("G", 1)


def check(c: Dict[str, Any]) -> Dict[str, Any]:
    """What the maker sees while building: strength, payroll, stars, and what still stops it."""
    b = book()
    rows, pay, _ = roster(c, b)
    n = {g: sum(_group(p["p"]) == g for p in rows) for g in NEED}
    power = _power(rows)
    rank = 1 + sum(_power([p for p in x["players"] if not p.get("farm")]) > power for x in b["clubs"] if x["abbr"] != c["club"])
    problems = []
    names = {"F": "forwards", "D": "defensemen", "G": "goalies"}
    problems += [f"Needs at least {NEED[g]} {names[g]}. It has {n[g]}." for g in NEED if n[g] < NEED[g]]
    if len(rows) > ROSTER[1]:
        problems.append(f"Too many players: {len(rows)}. The most is {ROSTER[1]}.")
    top = b["cap"] * float(c["rules"].get("budget") or 1.0)
    if pay > top + 0.01:
        problems.append(f"Payroll is ${pay:.1f}M. It has to fit under ${top:.1f}M.")
    return {"rows": rows, "pay": pay, "cap": round(top, 1), "count": len(rows), "power": int(round(power)), "rank": rank, "stars": stars(c, rank), "problems": problems}


def stars(c: Dict[str, Any], rank: int) -> int:
    hard = cr.GOALS[c["goal"]][2] + (0.25 * c["seasons"] if c["goal"] == "streak" else 0.0)
    hard += (rank - 1) / 31.0 * 2.2
    if c["goal"] != "streak":
        hard -= 0.22 * (c["seasons"] - {"cups3": 5, "repeat": 4}.get(c["goal"], 2))
    hard += cr.hardness(c["rules"]) + 0.15 * c["picks"]
    return max(1, min(5, int(round(hard))))


# ------------------------------------------------------------------ the list
def card(row: Dict[str, Any]) -> Dict[str, Any]:
    from services import challenges as ch

    c = row["def"]
    changes = [f"{x['n']} is gone" for x in c["out"]] + [f"{x['n']} is here" for x in c["in"]] + [f"New: {x['n']}, {x['p']}, {x['o']} overall" for x in c["made"]]
    changes += [f"{x['n']} is a {x['o']}, {_pay(x['h'])}" for x in c["edit"].values()]
    if c["picks"]:
        changes.append(f"No first or second round picks for {c['picks']} year{'' if c['picks'] == 1 else 's'}")
    best = ch.medals().get(c["id"])
    return {"id": c["id"], "title": c["title"], "pitch": c["pitch"], "maker": c["maker"], "club": c["club"], "stars": int(row.get("stars") or 3), "goal": ch.goal_line(c),
            "rules": ch.rule_lines(c), "medals": ch.medal_lines(c), "changes": changes, "best": best, "mine": bool(row.get("mine")), "tries": int(row.get("tries") or 0),
            "wins": int(row.get("wins") or 0), "like": int(row.get("like") or 0), "proof": c.get("proof"), "code": encode(c), "def": c, "community": True}


def cards() -> Dict[str, Any]:
    lib = library()
    out = []
    for row in lib["items"].values():
        try:
            out.append(card(row))
        except Exception:
            _log.exception("a community challenge could not be shown")
    return {"maker": lib["maker"], "community": sorted(out, key=lambda c: (bool(c["best"]), -c["like"], c["title"].lower()))}


def save(raw: Any, old_id: str = "") -> Dict[str, Any]:
    c = clean({**raw, "proof": None} if isinstance(raw, dict) else raw)
    seen = check(c)
    if seen["problems"]:
        raise BadChallenge(seen["problems"][0])
    lib = library()
    kept = lib["items"].get(c["id"])
    old = lib["items"].get(str(old_id or ""))
    if old and old.get("mine") and old_id != c["id"]:
        del lib["items"][old_id]      # an edited challenge is a new one: nobody has beaten it yet
    if kept and kept["def"].get("proof"):
        c["proof"] = kept["def"]["proof"]
    _room(lib)
    lib["items"][c["id"]] = {**(kept or {}), "def": c, "mine": True, "stars": seen["stars"]}
    lib["maker"] = c["maker"]
    _keep(lib)
    return card(lib["items"][c["id"]])


def _room(lib: Dict[str, Any]) -> None:
    if len(lib["items"]) >= MAX_ITEMS:
        raise BadChallenge("The list is full. Delete a challenge first.")


def add(code: str) -> Dict[str, Any]:
    c = decode(code)
    seen = check(c)
    if seen["problems"]:
        raise BadChallenge(f"This one cannot be played with your rosters. {seen['problems'][0]}")
    lib = library()
    row = lib["items"].get(c["id"])
    if row:
        row["def"] = {**row["def"], **({"proof": c["proof"]} if c.get("proof") else {})}
    else:
        _room(lib)
        row = lib["items"][c["id"]] = {"def": c, "stars": seen["stars"]}
    _keep(lib)
    return card(row)


def act(body: Dict[str, Any]) -> Dict[str, Any]:
    """Every button on the community page."""
    do = str(body.get("do") or "")
    if do == "check":
        return {"check": check(clean({"title": "Untitled", **{k: v for k, v in (body.get("challenge") or {}).items() if v}}))}
    if do == "save":
        done = save(body.get("challenge"), str(body.get("old") or ""))
    elif do == "add":
        done = add(str(body.get("code") or ""))
    elif do in ("like", "delete"):
        lib, cid = library(), str(body.get("id") or "")
        if cid not in lib["items"]:
            raise BadChallenge("That challenge is not in your list any more.")
        if do == "delete":
            del lib["items"][cid]
        else:
            lib["items"][cid]["like"] = _int(body.get("like"), -1, 1, 0)
        _keep(lib)
        done = None
    else:
        raise BadChallenge("Unknown request.")
    return {**cards(), "done": done}


def find(cid: str) -> Dict[str, Any]:
    row = library()["items"].get(str(cid or ""))
    if not row:
        raise BadChallenge("That challenge is not in your list any more.")
    return clean(row["def"])


def note_result(cid: str, medal: str = "", seasons: int = 0) -> None:
    """A try when it starts, a win when it ends well. The maker's own win proves it can be done."""
    lib = library()
    row = lib["items"].get(cid)
    if not row:
        return
    if medal:
        row["wins"] = int(row.get("wins") or 0) + 1
        if row.get("mine"):
            old = row["def"].get("proof")
            if not old or seasons < old["seasons"]:
                row["def"]["proof"] = {"medal": medal, "seasons": seasons}
    else:
        row["tries"] = int(row.get("tries") or 0) + 1
    try:
        _keep(lib)
    except OSError:
        _log.exception("challenge result could not be kept")


# ------------------------------------------------------------------ the start of a run
def _put(p: Any, team: Any, tid: str, attr: str = "roster") -> None:
    getattr(team, attr).append(p)
    ctx = getattr(p, "context", None)
    if ctx is not None and getattr(ctx, "current_team_id", None) is not None:
        ctx.current_team_id = type(ctx.current_team_id)(tid)
    for k in ("team_id", "current_team_id"):
        if hasattr(p, k):
            setattr(p, k, tid)


def _take(p: Any, team: Any) -> None:
    for a in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
        rows = getattr(team, a, None)
        if rows and any(q is p for q in rows):
            rows[:] = [q for q in rows if q is not p]


def _set(p: Any, k: Dict[str, Any], year: int) -> None:
    from app.sim_engine.progression.league_level import shift_overall
    from app.sim_engine.progression.potential import write_player_potential99
    from services import challenges as ch
    from services import contract_economy as ce

    write_player_potential99(p, float(k["t"]))
    if abs(k["o"] - ch._ovr(p)) >= 0.5:
        shift_overall(p, k["o"] - ch._ovr(p), seed="challenge")
    if abs(k["h"] - ch._hit(p)) > 0.01:
        ce._set_contract_aav(p, max(0.8, k["h"]))
    if isinstance(p.contract, dict):
        p.contract.update(years_remaining=k["y"], years=max(k["y"], int(p.contract.get("years") or 1)), expiry_year=year + k["y"])


def _make(s: Any, k: Dict[str, Any], team: Any, i: int) -> Any:
    from services import contract_economy as ce
    from services.dynasty_ratings_parser import DynastyRatingEntry, normalize_player_name, spawn_player_from_dynasty_entry

    o, pos, year = k["o"], k["p"], int(s.season_calendar_year)
    rng = random.Random(f"{k['n']}|{i}|{o}")
    if pos == "W":
        pos = rng.choice(("LW", "RW"))
    ch = {"overall": o, "potential": k["t"], "glove": o, "blocker": o, "stick": o - 2} if pos == "G" else {
        "overall": o, "character": 82, "offence": o - 4 if pos == "D" else o + 2, "defence": o + 2 if pos == "D" else o - 6,
        "transition": o, "mental": o - 3, "physical": o - 5, "potential": k["t"]}
    entry = DynastyRatingEntry(raw_name=k["n"], lookup_keys=[normalize_player_name(k["n"])], team_abbr=_abbr(team), level="nhl", position_hint=pos,
                               chapters={a: max(40, min(99, v)) for a, v in ch.items()}, is_goalie=pos == "G")
    p = spawn_player_from_dynasty_entry(entry, rng=rng, pool_context="nhl", used_names=set(), league_players=[], as_of_year=year, apply_bio=False)
    p.identity.age, p.identity.birth_year = k["a"], year - k["a"]
    p.identity.draft_year = year - k["a"] + 18
    p.contract = ce.build_contract_for_player(p, team, s.sim.league, year, rng, override_aav=max(0.8, k["h"]), override_years=k["y"], contract_type="STANDARD")
    _put(p, team, _uid(s))
    _set(p, k, year)
    return p


def set_up(s: Any, c: Dict[str, Any]) -> List[str]:
    """Move, edit and invent players so the club looks the way its maker built it."""
    from services import challenges as ch

    teams, uid, year = _teams(s), _uid(s), int(s.season_calendar_year)
    me, notes = teams[uid], []
    where = {_pid(p): (tid, p) for tid, t in teams.items() for a in ("prospect_pool", "echl_roster", "ahl_roster", "roster") for p in (getattr(t, a, None) or [])}
    by_name = {(p.name, ch._pos(p)[:1]): (tid, p) for tid, p in where.values()}
    seek = lambda x: where.get(x["id"]) or next((by_name[k] for k in by_name if k[0] == x["n"]), None)  # noqa: E731

    leaving = []
    for x in c["out"]:
        hit = seek(x)
        if hit and hit[0] == uid:
            _take(hit[1], me)
            leaving.append(hit[1])
            notes.append(f"{hit[1].name} is gone")
    owed: List[Tuple[str, str]] = []          # clubs that gave somebody up, and at which position
    for x in c["in"]:
        hit = seek(x)
        if not hit:
            _log.warning("challenge player %s is not in this league", x["n"])
            continue
        tid, p = hit
        if any(q is p for q in me.roster):
            continue
        was_nhl = any(q is p for q in teams[tid].roster)
        _take(p, teams[tid])
        _put(p, me, uid)
        notes.append(f"{p.name} is here")
        if tid != uid and was_nhl:
            owed.append((tid, _group(ch._pos(p))))
    # Everybody who left goes to a club that gave a player up, the same position first.
    rest = []
    for p in sorted(leaving, key=lambda p: -ch._ovr(p)):
        g = _group(ch._pos(p))
        spot = next((o for o in owed if o[1] == g), None)
        if spot:
            owed.remove(spot)
            _put(p, teams[spot[0]], spot[0])
        else:
            rest.append((p, g))
    others = [t for t in teams if t != uid]
    for p, g in rest:                          # the rest: whoever is weakest there, and their weakest goes to the farm
        worst = lambda t: min((ch._ovr(q) for q in teams[t].roster if _group(ch._pos(q)) == g), default=0.0)  # noqa: E731
        tid = min(others, key=lambda t: (worst(t), t))
        same = [q for q in teams[tid].roster if _group(ch._pos(q)) == g]
        if same:
            down = min(same, key=ch._ovr)
            _take(down, teams[tid])
            _put(down, teams[tid], tid, "ahl_roster")
        _put(p, teams[tid], tid)
    for tid, g in owed:                        # still short: call up the best man from their farm
        farm = [q for q in teams[tid].ahl_roster if _group(ch._pos(q)) == g]
        if farm:
            up = max(farm, key=ch._ovr)
            _take(up, teams[tid])
            _put(up, teams[tid], tid)

    mine = {_pid(p): p for p in me.roster}
    for pid, k in c["edit"].items():
        p = mine.get(pid) or next((q for q in me.roster if q.name == k["n"]), None)
        if p is not None:
            _set(p, k, year)
            notes.append(f"{p.name} is a {k['o']}, {_pay(k['h'])} for {k['y']} year{'' if k['y'] == 1 else 's'}")
    for i, k in enumerate(c["made"]):
        _make(s, k, me, i)
        notes.append(f"New: {k['n']}, {k['o']} overall")
    if c["picks"]:
        notes += ch.lose_picks(s, c["picks"], random.Random(c["id"]))
    return notes
