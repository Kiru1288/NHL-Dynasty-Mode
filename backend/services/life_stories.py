"""Life stories: storylines with a start, a turning point and an ending.

A story belongs to one player and runs for weeks. How it ends depends on who he is, how he
is playing, how the turning point went and, at your club, what you decided. Endings move his
overall. The big ones are kept for good in the Legacy Hall as part of his career.

The words live in backend/data/life_stories/*.txt:

    @key|Title|kind|who it can happen to[|bond or feud]
    S headline :: text      how it starts   (S[condition] limits who gets that opening)
    T+ / T-                 the turning point, going well or badly
    E4 E3 E2 E1             the ending: great, good, poor, terrible
    O support|push|space    what you can do about it

``{n}`` is the player, ``{o}`` a teammate. Any start, turn and ending of one story fit
together, so a story with 8 starts, 6 turns and 8 endings can be told 384 ways.
"""

from __future__ import annotations

import functools
import glob
import logging
import os
import random
import re
import zlib
from datetime import date
from typing import Any, Dict, Iterator, List, Optional, Tuple

_log = logging.getLogger(__name__)
_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "life_stories")

USER_ACTIVE, CPU_ACTIVE = 5, 2
USER_DAILY_P, CPU_DAILY_P = 0.34, 0.036
TURN_DAYS, END_DAYS = (9, 20), (14, 30)
DECIDE_DAYS = 9          # after this he sorts it out alone
REST_DAYS = 50           # a player's gap between two stories
SEASON_CAP = 3.0         # most a player's overall can move through stories in one season
MAX_CATCH_UP = 60
NEWS_OVR = 82.0          # other clubs' stories make the news from here
KEEP_CHAPTERS = 10
#: ending: (least, most) points of overall
MOVE = {4: (1.5, 2.9), 3: (0.7, 1.3), 2: (-1.2, -0.6), 1: (-2.8, -1.5)}
MOOD = {4: {"player_confidence": 10, "player_morale": 8}, 3: {"player_confidence": 5, "player_morale": 4},
        2: {"player_confidence": -4, "player_morale": -3}, 1: {"player_confidence": -10, "player_morale": -8}}
#: A goalie cannot live a sentence about scoring.
_SKATER_ONLY = re.compile(r"\b(scor\w*|goals?|shots?|shoots?|shooting|pass(?:es|ed)?|penalt\w+|corners?|linemates?|blocked|checks|"
                          r"own goalie|power play|men on him|beat five|forecheck|every shift|matchup|weapon|puck)\b", re.I)


# ------------------------------------------------------------------------- the words
@functools.lru_cache(maxsize=1)
def library() -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    cur: Dict[str, Any] = {}
    for path in sorted(glob.glob(os.path.join(_DIR, "*.txt"))):
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line[0] == "@":
                    key, title, kind, cond, *extra = line[1:].split("|")
                    cur = {"key": key, "title": title, "kind": kind, "cond": compile(cond, key, "eval"), "wide": cond == "True",
                           "pair": extra[0] if extra else "", "S": [], "T+": [], "T-": [], "E4": [], "E3": [], "E2": [], "E1": [], "O": {}}
                    out[key] = cur
                    continue
                tag, rest = line.split(" ", 1)
                if tag == "O":
                    kind, label = rest.split("|")
                    cur["O"][kind] = label
                    continue
                need = None
                if tag.startswith("S["):
                    need, rest = line[2:].split("] ", 1)
                    tag, need = "S", compile(need, cur["key"], "eval")
                head, text = rest.split(" :: ")
                cur[tag].append({"id": f"{tag}{len(cur[tag])}", "head": head, "text": text, "need": need,
                                 "skater": bool(_SKATER_ONLY.search(head + " " + text)) and cur["kind"] != "goalie",
                                 "pair": "{o}" in head + text})
    return out


def count_storylines() -> Dict[str, int]:
    lib = library()
    starts = sum(len(t["S"]) for t in lib.values())
    turns = sum(len(t["T+"]) + len(t["T-"]) for t in lib.values())
    ends = sum(len(t[e]) for t in lib.values() for e in ("E4", "E3", "E2", "E1"))
    ways = sum(len(t["S"]) * (len(t["T+"]) + len(t["T-"])) * sum(len(t[e]) for e in ("E4", "E3", "E2", "E1")) for t in lib.values())
    return {"stories": len(lib), "starts": starts, "turns": turns, "endings": ends, "storylines": ways}


# ------------------------------------------------------------------------- reading the player
def _d():
    from services import drama_events
    return drama_events


def _num(row: Any, key: str, default: float = 0.0) -> float:
    try:
        return float((row or {}).get(key, default) or 0)
    except (TypeError, ValueError, AttributeError):
        return default


def _entity(session: Any, pid: str) -> Dict[str, Any]:
    e = (getattr(session, "universe_players", None) or {}).get(pid)
    return e if isinstance(e, dict) else {}


def _potential(p: Any, ovr: float) -> float:
    try:
        from app.sim_engine.progression.potential import read_player_potential99
        return float(read_player_potential99(p))
    except Exception:
        return ovr


def form_of(session: Any, p: Any, ovr: float, age: int, goalie: bool) -> int:
    """1 hot, -1 cold, 0 neither (or too early to say)."""
    from app.sim_engine.franchise.storyline_engine import _expected_points_per_game, _expected_save_pct
    d = _d()
    row = (getattr(session, "player_season_stats", None) or {}).get(d._pid(p)) or {}
    gp = _num(row, "gp")
    if goalie:
        shots = _num(row, "shots_against")
        if shots < 200:
            return 0
        gap = _num(row, "saves") / shots - _expected_save_pct(ovr)
        return 1 if gap > 0.010 else (-1 if gap < -0.012 else 0)
    if gp < 10:
        return 0
    want = _expected_points_per_game(ovr, d._pos(p), age, False)
    ppg = _num(row, "pts") / gp
    return 1 if ppg > want * 1.35 else (-1 if ppg < want * 0.55 else 0)


def facts(session: Any, team: Any, p: Any) -> Dict[str, Any]:
    from app.sim_engine.franchise.storyline_engine import _cap_hit_m, _u_contract_years
    d = _d()
    pid, age, ovr = d._pid(p), d._age(p), d._ovr(p)
    goalie = str(d._pos(p)).upper().startswith("G")
    ent = _entity(session, pid)
    life, state, soul = ent.get("life") or {}, ent.get("state") or {}, ent.get("personality") or {}
    form = form_of(session, p, ovr, age, goalie)
    married = str(life.get("relationship_status") or "").lower() == "married"
    return {
        "age": age, "ovr": ovr, "pot": _potential(p, ovr), "goalie": goalie, "form": form, "slump": form < 0, "hot": form > 0,
        "expiring": _u_contract_years(p, int(getattr(session, "season_calendar_year", 0) or 0)) <= 1,
        "big": _cap_hit_m(p) >= 7.0, "fresh": _num(life, "relocation_strain") >= 30, "married": married,
        "partnered": d._partnered(session, p), "kids": bool(int(_num(life, "dependents")) or life.get("children")),
        "confidence": _num(state, "confidence", 55), "morale": _num(state, "morale", 60), "stress": _num(state, "personal_stress", 25),
        "character": _num(soul, "character", 55), "volatility": _num(soul, "volatility", 40), "coachability": _num(soul, "coachability", 55),
        "resilience": _num(soul, "resilience", 50), "competitiveness": _num(soul, "competitiveness", 50),
        "sociability": _num(soul, "sociability", 50), "ego": _num(soul, "ego", 40),
    }


def _fits(code: Any, f: Dict[str, Any], other: bool) -> bool:
    return bool(eval(code, {"__builtins__": {}}, {**f, "other": other}))  # noqa: S307 - our own data files


def read_of_him(f: Dict[str, Any]) -> str:
    """One honest line about the man, so your decision is a judgement and not a coin flip."""
    bits = []
    if f["volatility"] >= 60:
        bits.append("has a short temper")
    elif f["character"] >= 66:
        bits.append("is as solid as they come")
    if f["confidence"] < 42:
        bits.append("is short of confidence")
    elif f["confidence"] >= 72:
        bits.append("is full of confidence")
    if f["stress"] >= 52:
        bits.append("has a lot on his mind")
    if f["competitiveness"] >= 66:
        bits.append("loves a challenge")
    if f["coachability"] < 42:
        bits.append("does not like being told")
    if not bits:
        bits.append("is easy to talk to" if f["sociability"] >= 55 else "keeps to himself")
    who = "He is young. He" if f["age"] <= 22 else ("He has seen it all. He" if f["age"] >= 32 else "He")
    return f"{who} {' and '.join(bits[:2])}."


def choice_value(kind: str, f: Dict[str, Any]) -> float:
    """How well this way of handling it suits this man."""
    if kind == "support":
        v = 0.15 + 0.35 * (f["confidence"] < 45) + 0.35 * (f["stress"] >= 50) + 0.25 * (f["age"] <= 22)
        return v - 0.45 * (f["competitiveness"] >= 66 and f["confidence"] >= 60) - 0.3 * (f["coachability"] < 42)
    if kind == "push":
        v = 0.05 + 0.4 * (f["competitiveness"] >= 60) + 0.3 * (f["confidence"] >= 62) + 0.2 * (f["character"] >= 62)
        return v - 0.6 * (f["volatility"] >= 60) - 0.6 * (f["confidence"] < 42) - 0.3 * (f["stress"] >= 52)
    v = 0.05 + 0.35 * (f["age"] >= 29) + 0.35 * (f["coachability"] < 42) + 0.25 * (f["character"] >= 64)
    return v - 0.4 * (f["age"] <= 22) - 0.35 * (f["stress"] >= 52)


# ------------------------------------------------------------------------- state
def _state(session: Any) -> Dict[str, Any]:
    st = getattr(session, "life_stories", None)
    if not isinstance(st, dict):
        st = {}
        session.life_stories = st
    for key in ("active", "used", "moved", "rest", "told", "wants"):
        st.setdefault(key, {})
    st.setdefault("done", [])
    st.setdefault("paths", [])
    return st


def _ordinal(iso: str) -> int:
    return date.fromisoformat(str(iso)[:10]).toordinal()


def _season(session: Any) -> int:
    return int(getattr(session, "season_calendar_year", 0) or 0)


def _where(session: Any) -> Dict[str, Tuple[Any, Any]]:
    d, out = _d(), {}
    for t in list(getattr(d._league(session), "teams", None) or []):
        for attr in ("roster", "ahl_roster"):
            for p in list(getattr(t, attr, None) or []):
                if not getattr(p, "retired", False):
                    out.setdefault(d._pid(p), (p, t))
    return out


def _fill(text: str, story: Dict[str, Any]) -> str:
    return text.replace("{n}", story["last"]).replace("{o}", story.get("other_last") or "a teammate")


def _open_to(line: Dict[str, Any], story: Dict[str, Any], f: Dict[str, Any]) -> bool:
    if (f["goalie"] and line["skater"]) or (line["pair"] and not story.get("other_last")):
        return False
    return line["need"] is None or _fits(line["need"], f, True)


def _freshest(lines: List[Dict[str, Any]], st: Dict[str, Any], key: str, rng: random.Random) -> Optional[Dict[str, Any]]:
    """The line of this kind that has gone unheard the longest."""
    if not lines:
        return None
    oldest = min(int(st["used"].get(f"{key}|{x['id']}", 0)) for x in lines)
    return rng.choice([x for x in lines if int(st["used"].get(f"{key}|{x['id']}", 0)) == oldest])


def _use(st: Dict[str, Any], key: str, line: Dict[str, Any], day: int) -> None:
    st["used"][f"{key}|{line['id']}"] = day


# ------------------------------------------------------------------------- telling it
def _publish(session: Any, story: Dict[str, Any], line: Dict[str, Any], chapter: str, iso: str, *, note: str = "",
             effects: str = "", tone: str = "neutral", choices: Optional[Dict[str, str]] = None, loud: bool = True) -> None:
    user = story["team_id"] == str(getattr(session, "user_team_id", "") or "")
    row = {"chapter": chapter, "iso": iso, "head": _fill(line["head"], story), "text": _fill(line["text"], story), "note": note, "effect": effects}
    story["chapters"].append(row)
    if not (user or loud):
        return
    sid = f"life_{story['id']}_{chapter}"
    ev = {
        "id": sid, "storyline_id": sid, "stable_key": sid, "type": f"drama_life_{story['key']}", "category": "life_story",
        "headline": row["head"], "summary": " ".join(x for x in (row["text"], note) if x), "team_id": story["team_id"],
        "team_abbrev": story["team"], "team_name": story["team_name"], "player_id": story["pid"], "player_name": story["name"],
        "players": [story["name"]], "related_player_ids": [x for x in (story["pid"], story.get("other")) if x], "tone": tone,
        "priority": "MEDIUM", "severity": "medium", "source_label": story["title"], "life_story": True,
        "effect_summary": effects, "date": iso, "calendar_iso": iso, "cause_type": "LIFE_STORY",
    }
    if choices:
        ev["requires_action"] = True
        # Your five best players interrupt you. The rest wait on the Player lives page.
        d = _d()
        club = (getattr(session, "team_by_id", None) or {}).get(story["team_id"])
        best = sorted((d._ovr(x) for x in list(getattr(club, "roster", None) or [])), reverse=True)[:5]
        if best and story["ovr_from"] >= round(best[-1]):
            ev["category"] = "life_story_star"
        ev["action_options"] = [{"id": k, "label": v, "effects": {}, "effect_summary": ""} for k, v in choices.items()]
    _d()._record(session, ev, user=user, notable=True)


def _pick_other(session: Any, team: Any, p: Any, pair: str, rng: random.Random) -> Optional[Any]:
    d = _d()
    pool = [x for x in list(getattr(team, "roster", None) or []) if x is not p and not getattr(x, "retired", False)]
    mine = d._last(p)
    pool = [x for x in pool if d._last(x) != mine]
    if pair and d._age(p) <= 23:   # a young man learns from an older one
        pool = [x for x in pool if d._age(x) >= 27] or pool
    elif pair == "bond" and d._age(p) >= 29:
        pool = [x for x in pool if d._age(x) <= 24] or pool
    return rng.choice(pool) if pool else None


def _begin(session: Any, st: Dict[str, Any], team: Any, p: Any, day: int, rng: random.Random) -> bool:
    d = _d()
    pid = d._pid(p)
    f = facts(session, team, p)
    other = _pick_other(session, team, p, "bond", rng)
    past = st["told"].get(pid) or []
    lib = library()
    options, weights = [], []
    for key, t in lib.items():
        if key in past or not _fits(t["cond"], f, other is not None):
            continue
        seen = int(st["used"].get(f"{key}|{st['season']}", 0))
        options.append(t)
        weights.append((1.0 if t["wide"] else 2.2) * (0.45 ** seen))
    if not options:
        return False
    t = rng.choices(options, weights=weights)[0]
    last, other_last = d._last(p), (d._last(other) if other is not None else "")
    story = {"id": f"{day}_{pid}", "key": t["key"], "title": t["title"], "kind": t["kind"], "pid": pid, "name": d._name(p), "last": last,
             "other": d._pid(other) if other is not None else "", "other_last": other_last, "team_id": d._tid(team),
             "team": str(getattr(team, "abbreviation", "") or getattr(team, "abbr", "") or ""), "team_name": d._team_name(team),
             "season": _season(session), "stage": "start", "began": day, "due": day + rng.randint(*TURN_DAYS), "chapters": [],
             "age": f["age"], "pos": str(d._pos(p)), "ovr_from": round(f["ovr"]), "good": None, "choice": "", "moved": 0.0}
    line = _freshest([x for x in t["S"] if _open_to(x, story, f)], st, t["key"], rng)
    if line is None:
        return False
    _use(st, t["key"], line, day)
    used = f"{t['key']}|{st['season']}"
    st["used"][used] = int(st["used"].get(used, 0)) + 1
    story["path"] = f"{t['key']}|{line['id']}"
    st["active"][pid] = story
    st["told"].setdefault(pid, []).append(t["key"])
    if t["key"] == "baby":
        life = _entity(session, pid).get("life")
        if isinstance(life, dict):
            life["dependents"] = int(_num(life, "dependents")) + 1
    _publish(session, story, line, "start", _iso(day), note=_callback(session, pid), loud=f["ovr"] >= NEWS_OVR)
    return True


def _callback(session: Any, pid: str) -> str:
    """People remember what happened to him before."""
    rec = (((getattr(session, "legacy", None) or {}).get("life_stories") or {}).get(pid) or {}).get("chapters") or []
    if not rec:
        return ""
    old = rec[-1]
    years = _season(session) - int(old.get("season") or 0)
    when = "Earlier this season" if years <= 0 else ("Last season" if years == 1 else f"{years} years ago")
    return f"{when}: {old['ending']}."


def _iso(day: int) -> str:
    return date.fromordinal(day).isoformat()


def _turn(session: Any, st: Dict[str, Any], story: Dict[str, Any], p: Any, team: Any, day: int, rng: random.Random) -> None:
    d, t = _d(), library()[story["key"]]
    f = facts(session, team, p)
    lean = 0.5 + (f["confidence"] - 55) / 220 + (f["resilience"] - 50) / 300 + 0.08 * f["form"]
    story["good"] = rng.random() < max(0.25, min(0.75, lean))
    tag = "T+" if story["good"] else "T-"
    line = _freshest([x for x in t[tag] if _open_to(x, story, f)], st, t["key"], rng)
    if line is None:
        story["stage"], story["due"] = "turn", day + rng.randint(*END_DAYS)
        return
    _use(st, t["key"], line, day)
    story["path"] += f"|{line['id']}"
    story["stage"], story["due"] = "turn", day + rng.randint(*END_DAYS)
    amount, games = (rng.choice((1, 1, 2)) if story["good"] else -rng.choice((1, 1, 2))), rng.randint(6, 12)
    d._temp_ovr(p, amount, games, f"life_{story['id']}", _fill(line["head"], story))
    user = story["team_id"] == str(getattr(session, "user_team_id", "") or "")
    story["ask"] = day + DECIDE_DAYS if user else 0
    _publish(session, story, line, "turn", _iso(day), note=read_of_him(f) if user else "", effects=f"Overall {amount:+d} for {games} games",
             tone="positive" if story["good"] else "negative", choices=t["O"] if user else None, loud=f["ovr"] >= NEWS_OVR + 4)


def choose(session: Any, event: Dict[str, Any], choice: str) -> Dict[str, Any]:
    """Your decision at the turning point. It shifts the odds; it never settles them."""
    st = _state(session)
    story = next((s for s in st["active"].values() if f"life_{s['id']}_turn" == str(event.get("storyline_id") or event.get("id") or "")), None)
    if story is None or story.get("choice"):
        return {}
    story["choice"] = choice
    story["ask"] = 0
    return {"life_story": story["id"], "choice": choice}


def _grade(session: Any, story: Dict[str, Any], f: Dict[str, Any], rng: random.Random) -> int:
    score = -0.34 + (0.42 if story["good"] else -0.42) + 0.22 * f["form"]
    score += (f["confidence"] - 55) / 130 + (f["character"] - 55) / 160 + (f["resilience"] - 50) / 200
    kind = story.get("choice") or ("" if story["team_id"] == str(getattr(session, "user_team_id", "") or "") else "space")
    score += choice_value(kind, f) if kind and kind != "space" or story.get("choice") else 0.0
    past = (((getattr(session, "legacy", None) or {}).get("life_stories") or {}).get(story["pid"]) or {}).get("chapters") or []
    if past and int(past[-1].get("grade") or 0) == 1:
        score += 0.3    # a man with something to put right
    roll = rng.gauss(max(-0.9, min(0.9, score)), 1.0)
    return 4 if roll > 1.2 else (3 if roll > 0 else (2 if roll > -1.2 else 1))


def _move(session: Any, st: Dict[str, Any], story: Dict[str, Any], p: Any, f: Dict[str, Any], grade: int, rng: random.Random) -> str:
    """Move his overall for real. Returns what to tell people."""
    from app.sim_engine.progression.development import player_is_transcendent
    from app.sim_engine.progression.league_level import shift_overall
    d = _d()
    want = rng.uniform(*MOVE[grade])
    key = f"{_season(session)}|{story['pid']}"
    so_far = float(st["moved"].get(key, 0.0))
    before = round(d._ovr(p))
    if want > 0:
        want = min(want, SEASON_CAP - so_far, max(0.0, f["pot"] - f["ovr"]))
    else:
        want = max(want, -SEASON_CAP - so_far)
        if player_is_transcendent(p):
            want = 0.0
    got = 0.0
    if abs(want) >= 0.4:
        try:
            got = float(shift_overall(p, want, seed=f"life{story['id']}"))
        except Exception:
            _log.debug("story could not move his overall", exc_info=True)
    st["moved"][key] = round(so_far + got, 2)
    story["moved"] = round(got, 2)
    after = round(d._ovr(p))
    if after != before:
        return f"Overall {before} to {after} for good"
    # He is already at his ceiling (or it was a hair's breadth): it shows for a stretch instead.
    amount, games = {4: (3, 20), 3: (1, 14), 2: (-1, 14), 1: (-3, 20)}[grade]
    d._temp_ovr(p, amount, games, f"life_{story['id']}e", story["title"])
    story["spell"] = amount
    return f"Overall {amount:+d} for {games} games"


def _finish(session: Any, st: Dict[str, Any], story: Dict[str, Any], p: Any, team: Any, day: int, rng: random.Random) -> None:
    d, t = _d(), library()[story["key"]]
    f = facts(session, team, p)
    grade = _grade(session, story, f, rng)
    lines = [x for x in t[f"E{grade}"] if _open_to(x, story, f)]
    if not lines:
        grade = 3 if grade >= 3 else 2
        lines = [x for x in t[f"E{grade}"] if _open_to(x, story, f)] or t[f"E{grade}"]
    unheard = [x for x in lines if f"{story['path']}|{x['id']}" not in st["paths"]]
    line = _freshest(unheard or lines, st, t["key"], rng)
    _use(st, t["key"], line, day)
    story["path"] += f"|{line['id']}"
    st["paths"] = (st["paths"] + [story["path"]])[-4000:]
    d._clear_temp(p, f"life_{story['id']}:")
    story["grade"], story["ended"], story["stage"] = grade, day, "end"
    text = _move(session, st, story, p, f, grade, rng)
    d._psych(session, story["team_id"], story["pid"], MOOD[grade])
    if t["pair"] and story.get("other"):
        mate = next((x for x in list(getattr(team, "roster", None) or []) if d._pid(x) == story["other"]), None)
        if mate is not None:
            d._chem(team, p, mate, {4: 12.0, 3: 6.0, 2: -5.0, 1: -12.0}[grade])
    if t["key"] == "breakup" and grade <= 2:
        life = _entity(session, story["pid"]).get("life")
        if isinstance(life, dict):
            life["relationship_status"] = "single"
    story["ovr_to"] = round(d._ovr(p))
    ovr = max(story["ovr_from"], story["ovr_to"])
    _publish(session, story, line, "end", _iso(day), note=_choice_result(story, f, grade), effects=text,
             tone="positive" if grade >= 3 else "negative", loud=ovr >= NEWS_OVR or (grade in (1, 4) and ovr >= NEWS_OVR - 4))
    _remember(session, story, grade, line, text)
    st["active"].pop(story["pid"], None)
    st["rest"][story["pid"]] = day + REST_DAYS
    slim = {k: v for k, v in story.items() if k not in ("due", "ask", "path")}
    st["done"] = (st["done"] + [slim])[-300:]


def _choice_result(story: Dict[str, Any], f: Dict[str, Any], grade: int) -> str:
    kind = story.get("choice")
    if not kind:
        return ""
    v = choice_value(kind, f)
    if v >= 0.35:
        return "The way you handled it suited him." if grade >= 3 else "You handled it well. It was not enough."
    if v <= -0.2:
        return "The way you handled it did not suit him." if grade <= 2 else "He managed it in spite of how you handled it."
    return ""


def _remember(session: Any, story: Dict[str, Any], grade: int, line: Dict[str, Any], effect: str) -> None:
    """Endings that shape a career are kept in the Legacy Hall."""
    user = story["team_id"] == str(getattr(session, "user_team_id", "") or "")
    top = max(story["ovr_from"], story["ovr_to"])
    if not (grade in (1, 4) and top >= 74 or user or top >= NEWS_OVR + 2):
        return
    from services.legacy_hall import ensure_legacy
    lg = ensure_legacy(session)
    book = lg.setdefault("life_stories", {})
    rec = book.setdefault(story["pid"], {"player_id": story["pid"], "chapters": []})
    rec.update(name=story["name"], pos=story["pos"], team_id=story["team_id"], team=story["team"], ovr=story["ovr_to"])
    rec["peak"] = max(int(rec.get("peak") or 0), top)
    said = {c["chapter"]: c for c in story["chapters"]}
    rec["chapters"].append({
        "season": story["season"], "iso": _iso(story["ended"]), "key": story["key"], "title": story["title"], "grade": grade,
        "start": (said.get("start") or {}).get("head", ""), "start_text": (said.get("start") or {}).get("text", ""),
        "turn": (said.get("turn") or {}).get("head", ""), "turn_text": (said.get("turn") or {}).get("text", ""),
        "ending": _fill(line["head"], story), "ending_text": _fill(line["text"], story), "effect": effect,
        "from": story["ovr_from"], "to": story["ovr_to"], "team": story["team"], "team_id": story["team_id"], "age": story["age"],
        "handled": library()[story["key"]]["O"].get(story.get("choice") or "", ""),
    })
    if len(rec["chapters"]) > KEEP_CHAPTERS:   # let the smallest one go
        rec["chapters"].remove(min(rec["chapters"][:-1], key=lambda c: (c["grade"] in (1, 4), abs(c["to"] - c["from"]))))


# ------------------------------------------------------------------------- the day
def tick(session: Any) -> Dict[str, int]:
    """Called after every game day; catches up on its own after a long sim."""
    d = _d()
    out = {"started": 0, "turned": 0, "ended": 0}
    league = d._league(session)
    iso = d._today_iso(session)
    if league is None or not iso:
        return out
    today = _ordinal(iso)
    st = _state(session)
    st["season"] = _season(session)
    last = int(st.get("day") or today - 1)
    st["day"] = today
    if today <= last:
        return out
    where = _where(session)
    user_tid = str(getattr(session, "user_team_id", "") or "")
    teams = list(getattr(league, "teams", None) or [])
    seed = getattr(session, "session_id", "") or getattr(session, "seed", "")
    for day in range(max(last + 1, today - MAX_CATCH_UP), today + 1):
        rng = random.Random(zlib.crc32(f"life|{seed}|{day}".encode()))
        for pid, story in list(st["active"].items()):
            if day < int(story["due"]):
                continue
            p, team = where.get(pid) or (None, None)
            if p is None:
                if day - int(story["due"]) > 40:
                    _close_question(session, story)
                    st["active"].pop(pid, None)
                continue
            try:
                story["team_id"], story["team"], story["team_name"] = d._tid(team), str(getattr(team, "abbreviation", "") or getattr(team, "abbr", "") or story["team"]), d._team_name(team)
                if story["stage"] == "start":
                    _turn(session, st, story, p, team, day, rng)
                    out["turned"] += 1
                else:
                    _close_question(session, story)
                    _finish(session, st, story, p, team, day, rng)
                    out["ended"] += 1
            except Exception:
                _log.warning("life story %s failed", story.get("key"), exc_info=True)
                st["active"].pop(pid, None)
        for story in st["active"].values():
            if story.get("ask") and day >= int(story["ask"]):
                _close_question(session, story)
        if date.fromordinal(day).month in (7, 8):
            continue
        for team in teams:
            tid = d._tid(team)
            mine = tid == user_tid
            running = sum(1 for s in st["active"].values() if s["team_id"] == tid)
            if running >= (USER_ACTIVE if mine else CPU_ACTIVE) or rng.random() >= (USER_DAILY_P if mine else CPU_DAILY_P):
                continue
            pool = [(p, 1.0) for p in list(getattr(team, "roster", None) or [])]
            pool += [(p, 0.25) for p in list(getattr(team, "ahl_roster", None) or [])] if mine else []
            pool = [(p, w) for p, w in pool if not getattr(p, "retired", False) and d._pid(p) not in st["active"] and int(st["rest"].get(d._pid(p), 0)) <= day]
            if not pool:
                continue
            ws = [w * (0.5 + max(0.0, d._ovr(p) - 66) / 10) * (1.6 if d._age(p) <= 23 else 1.0) for p, w in pool]
            try:
                out["started"] += bool(_begin(session, st, team, rng.choices([p for p, _w in pool], weights=ws)[0], day, rng))
            except Exception:
                _log.warning("life story could not start", exc_info=True)
    try:
        from services.life_wants import tick_wants
        tick_wants(session, st, today, where)
    except Exception:
        _log.warning("player wants failed", exc_info=True)
    return out


def _close_question(session: Any, story: Dict[str, Any]) -> None:
    """The time to answer is over: the question goes away everywhere."""
    if story["team_id"] != str(getattr(session, "user_team_id", "") or "") and not story.get("ask"):
        return
    story["ask"] = 0
    sid = f"life_{story['id']}_turn"
    for ev in reversed(list(getattr(session, "storyline_events", None) or [])):
        if str(ev.get("storyline_id") or "") == sid:
            ev["requires_action"], ev["action_options"], ev["status"] = False, [], "resolved"
            break
