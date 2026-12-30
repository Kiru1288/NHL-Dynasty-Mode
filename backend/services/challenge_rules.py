"""The depth of the challenges mode: every house rule, goal, starting mess, yearly job, dare and prize.

``challenges.py`` runs a challenge from start to medal. This file says what a challenge can be made of:

* RULES: what the GM may not do. Each knows its own sentence, its limits and how much harder it makes things.
* jobs: three small targets a season. Each pays points.
* dares: at the start of a season the GM may take one extra rule on for that season, for more points.
* prizes: what points buy (one free pass past the house rules, a season more, the end of a dare).
* roll: a new challenge out of a level and a seed, so "today's challenge" is the same for everybody.
"""
from __future__ import annotations

import random
import re
import zlib
from typing import Any, Callable, Dict, List, Optional, Tuple

from services.fantasy_draft import _abbr, _name, _teams, _uid

COUNTRIES = ("Canada", "United States", "Sweden", "Finland", "Czechia", "Russia", "Slovakia", "Switzerland", "Germany")
FROM = {"Canada": "Canadian", "United States": "American", "Sweden": "Swedish", "Finland": "Finnish", "Czechia": "Czech", "Russia": "Russian", "Slovakia": "Slovak",
        "Switzerland": "Swiss", "Germany": "German"}

# key: (lowest, highest, sentence, extra difficulty). A flag has no limits.
RULES: Dict[str, Tuple[Any, Any, Callable[[Any], str], Callable[[Any], float]]] = {
    "no_trades": (None, None, lambda v: "No trades", lambda v: 0.5),
    "no_signings": (None, None, lambda v: "No free agents, offer sheets or waiver claims", lambda v: 0.5),
    "no_picks": (None, None, lambda v: "Draft picks and prospects cannot be traded away", lambda v: 0.3),
    "no_division": (None, None, lambda v: "No trades with your own division", lambda v: 0.15),
    "max_trades": (1, 9, lambda v: f"{v} trade{'' if v == 1 else 's'} a season", lambda v: 0.45 - 0.05 * v),
    "max_new": (1, 9, lambda v: f"{v} new signing{'' if v == 1 else 's'} or claim{'' if v == 1 else 's'} a season", lambda v: 0.45 - 0.05 * v),
    "max_age": (20, 40, lambda v: f"New players must be {v} or younger", lambda v: 0.5 if v <= 25 else 0.2),
    "min_age": (21, 36, lambda v: f"New players must be {v} or older", lambda v: 0.6 if v >= 30 else 0.25),
    "max_ovr": (70, 95, lambda v: f"No new player over {v} overall", lambda v: max(0.1, (92 - v) * 0.07)),
    "country": (None, None, lambda v: f"New players must be {FROM.get(v, v)}", lambda v: 0.4 if v in ("Canada", "United States") else 0.9),
    "max_years": (1, 7, lambda v: f"No contract longer than {v} year{'' if v == 1 else 's'}", lambda v: max(0.1, 0.8 - 0.15 * v)),
    "max_aav": (2, 14, lambda v: f"Nobody gets a deal over ${v:g}M a year", lambda v: max(0.1, (12 - v) * 0.09)),
    "budget": (70, 100, lambda v: f"Payroll stays under {v * 100:.0f}% of the cap", lambda v: 3.0 * (1.0 - v)),
}
FLAGS = tuple(k for k, r in RULES.items() if r[0] is None and k != "country")
NUMBERS = tuple(k for k, r in RULES.items() if r[0] is not None and k != "budget")

# key: (sentence for one season, sentence for n seasons, difficulty)
GOALS: Dict[str, Tuple[str, str, float]] = {
    "playoffs": ("Make the playoffs in the first season", "Make the playoffs within {n} seasons", 0.3),
    "final4": ("Reach the conference final in the first season", "Reach the conference final within {n} seasons", 1.3),
    "first": ("Finish first in the whole league in the first season", "Finish first in the whole league within {n} seasons", 1.9),
    "points115": ("Get 115 points in the first season", "Get 115 points in one season, within {n} seasons", 2.1),
    "cup": ("Win the Stanley Cup in the first season", "Win the Stanley Cup within {n} seasons", 2.2),
    "youngcup": ("Win the Cup with a team that averages under 26, in the first season", "Win the Cup with a team that averages under 26, within {n} seasons", 3.0),
    "repeat": ("", "Win the Cup two years in a row, within {n} seasons", 3.4),
    "cups3": ("", "Win three Stanley Cups within {n} seasons", 4.0),
    "streak": ("Make the playoffs in the first season", "Make the playoffs {n} seasons in a row", 0.8),
}
LEAST = {"repeat": 2, "cups3": 3}


def rule_text(rules: Dict[str, Any]) -> List[str]:
    return [RULES[k][2](rules[k]) for k in RULES if rules.get(k)]


def hardness(rules: Dict[str, Any]) -> float:
    return sum(RULES[k][3](rules[k]) for k in RULES if rules.get(k))


def clean_rules(raw: Any) -> Dict[str, Any]:
    """House rules rebuilt from what we understand of them."""
    r = raw if isinstance(raw, dict) else {}
    out: Dict[str, Any] = {k: True for k in FLAGS if r.get(k) is True}
    for k in NUMBERS:
        try:
            v = int(float(r.get(k) or 0))
        except (TypeError, ValueError, OverflowError):
            v = 0
        if v:
            out[k] = max(RULES[k][0], min(RULES[k][1], v))
    if r.get("country") in COUNTRIES:
        out["country"] = r["country"]
    if r.get("budget"):
        b = r["budget"]
        try:
            b = int(float(b) * 100 + 0.5) if isinstance(b, (int, float)) else 85
        except (ValueError, OverflowError):
            b = 85
        out["budget"] = max(70, min(100, b)) / 100.0
    if out.get("no_trades"):
        for k in ("max_trades", "no_picks", "no_division"):
            out.pop(k, None)
    if out.get("no_signings"):
        out.pop("max_new", None)
    return out


def clash(rules: Dict[str, Any]) -> str:
    if rules.get("min_age") and rules.get("max_age") and rules["min_age"] > rules["max_age"]:
        return "Nobody can be older than the youngest age and younger than the oldest one at the same time."
    return ""


# ------------------------------------------------------------------ the rules at work
def blocked_man(rules: Dict[str, Any], age: int, ovr: float, land: str, who: str = "This one") -> str:
    """Why a new player may not come in, by any road."""
    if rules.get("max_age") and age > int(rules["max_age"]):
        return f"new players must be {rules['max_age']} or younger. {who} is {age}."
    if rules.get("min_age") and age < int(rules["min_age"]):
        return f"new players must be {rules['min_age']} or older. {who} is {age}."
    if rules.get("max_ovr") and ovr >= int(rules["max_ovr"]) + 0.5:
        return f"no new player over {rules['max_ovr']} overall. {who} is {ovr:.0f}."
    if rules.get("country") and land != rules["country"]:
        return f"new players must be {FROM.get(rules['country'], rules['country'])}. {who} is from {land or 'somewhere else'}."
    return ""


def tighter(rules: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """Two sets of rules at once: the stricter one counts."""
    out = dict(rules)
    for k, v in extra.items():
        if k not in out or not out[k]:
            out[k] = v
        elif k in ("min_age",):
            out[k] = max(out[k], v)
        elif k not in FLAGS and k != "country":
            out[k] = min(out[k], v)
    return out


# ------------------------------------------------------------------ three jobs a season
def _rows(s: Any) -> List[Tuple[Any, Dict[str, Any]]]:
    ps = getattr(s, "player_season_stats", None) or {}
    return [(p, ps.get(str(p.id)) or {}) for p in _teams(s)[_uid(s)].roster]


def _n(line: Dict[str, Any], k: str) -> int:
    return int(float(line.get(k) or 0))


def _age(p: Any) -> int:
    return int(getattr(p, "age", 0) or getattr(getattr(p, "identity", None), "age", 0) or 0)


def _top(s: Any, k: str, n: int = 1, young: int = 99, blue: bool = False) -> int:
    from services import contract_economy as ce

    v = sorted((_n(l, k) for p, l in _rows(s) if ce._player_pos(p) != "G" and _age(p) <= young and (not blue or ce._player_pos(p) in ("D", "LD", "RD"))), reverse=True)
    return v[n - 1] if len(v) >= n else 0


def _goalie(s: Any, k: str) -> int:
    from services import contract_economy as ce

    return max((_n(l, k) for p, l in _rows(s) if ce._player_pos(p) == "G"), default=0)


def _table(s: Any) -> Dict[str, Dict[str, Any]]:
    from services.franchise_sim import _build_standings_rows

    return {str(r["team_id"]): r for r in _build_standings_rows(s)}


def _club(s: Any, k: str) -> int:
    r = _table(s).get(_uid(s)) or {}
    return int(r.get(k) or 0)


def _against(s: Any, foe: str) -> int:
    me, n = _uid(s), 0
    for g in getattr(s, "game_results", None) or []:
        h, a = str(g.get("home_id")), str(g.get("away_id"))
        if {h, a} == {me, foe} and not g.get("is_playoff"):
            n += (int(g.get("home_goals") or 0) > int(g.get("away_goals") or 0)) == (h == me)
    return n


def _run(s: Any) -> int:
    """Longest winning run of the season."""
    me, best, now = _uid(s), 0, 0
    for g in getattr(s, "game_results", None) or []:
        h, a = str(g.get("home_id")), str(g.get("away_id"))
        if me in (h, a) and not g.get("is_playoff"):
            now = now + 1 if (int(g.get("home_goals") or 0) > int(g.get("away_goals") or 0)) == (h == me) else 0
            best = max(best, now)
    return best


def _expected(s: Any) -> int:
    """Points this roster should get, by its place in the league. Read from the men who are here now: a challenge may just have taken half of them."""
    from services import contract_economy as ce

    def power(t: Any) -> float:
        by: Dict[str, List[float]] = {"F": [], "D": [], "G": []}
        for p in getattr(t, "roster", None) or []:
            x = ce._player_pos(p)
            by["G" if x == "G" else "D" if x in ("D", "LD", "RD") else "F"].append(float(ce._player_ovr(p) or 0))
        top = lambda g, n: sum(sorted(by[g], reverse=True)[:n]) / n  # noqa: E731
        return 0.52 * top("F", 12) + 0.30 * top("D", 6) + 0.18 * top("G", 1)

    teams = _teams(s)
    mine = power(teams[_uid(s)])
    above = sum(power(t) > mine for k, t in teams.items() if k != _uid(s))
    return int(round(110 - 1.4 * above))


def _foe(s: Any) -> str:
    """The strongest club in the division: the one to beat."""
    t = _teams(s)
    mine = str(getattr(t[_uid(s)], "division", "") or "")
    near = [k for k, x in t.items() if k != _uid(s) and str(getattr(x, "division", "") or "") == mine] or [k for k in t if k != _uid(s)]
    return max(near, key=lambda k: (float(getattr(t[k], "expected_points", 0) or 0), k))


# key: (points, what it needs, the sentence, how far it is, is it a promise that can break at the end)
def _jobs(s: Any, up: int) -> Dict[str, Tuple[int, int, Callable[[int, Any], str], Callable[[Any, Any], int]]]:
    return {
        "points": (2, min(118, up + 6), lambda n, f: f"Get {n} points", lambda x, f: _club(x, "pts")),
        "goals": (1, 235 + (up - 80), lambda n, f: f"Score {n} goals as a team", lambda x, f: _club(x, "gf")),
        "sniper": (1, 35 if up >= 95 else 28, lambda n, f: f"Have a {n}-goal scorer", lambda x, f: _top(x, "g")),
        "three20": (1, 20, lambda n, f: f"Have four players with {n} goals", lambda x, f: _top(x, "g", 4)),
        "pair": (1, 65 if up >= 95 else 55, lambda n, f: f"Have two players with {n} points", lambda x, f: _top(x, "pts", 2)),
        "star": (2, 95 if up >= 95 else 80, lambda n, f: f"Have a{'n' if str(n)[0] == '8' else ''} {n}-point player", lambda x, f: _top(x, "pts")),
        "blue": (1, 50 if up >= 90 else 42, lambda n, f: f"Have a defenseman with {n} points", lambda x, f: _top(x, "pts", 1, 99, True)),
        "kid": (2, 40, lambda n, f: f"Get {n} points out of a player who is 22 or younger", lambda x, f: _top(x, "pts", 1, 22)),
        "kids": (1, 60, lambda n, f: f"Play two players of 23 or younger in {n} games each", lambda x, f: _top(x, "gp", 2, 23)),
        "wall": (1, 30 if up >= 95 else 25, lambda n, f: f"Have a goalie win {n} games", lambda x, f: _goalie(x, "w")),
        "shutout": (1, 4, lambda n, f: f"Have a goalie with {n} shutouts", lambda x, f: _goalie(x, "so")),
        "streak": (1, 6 if up >= 90 else 5, lambda n, f: f"Win {n} games in a row", lambda x, f: _run(x)),
        "rival": (1, 2, lambda n, f: f"Beat {f[1]} twice", lambda x, f: _against(x, f[0])),
    }


def deal_jobs(s: Any, seed: str) -> List[Dict[str, Any]]:
    book, rng = _jobs(s, _expected(s)), random.Random(zlib.crc32(f"{seed}|{int(s.season_calendar_year)}|jobs".encode()))
    f = _foe(s)
    foe = (f, _name(_teams(s)[f]))
    big = [k for k, v in book.items() if v[0] == 2]
    small = [k for k, v in book.items() if v[0] == 1]
    picks = rng.sample(small, 2) + [rng.choice(big)]
    return [{"key": k, "need": book[k][1], "pays": book[k][0], "foe": foe, "text": book[k][2](book[k][1], foe)} for k in picks]


def look(s: Any, job: Dict[str, Any]) -> int:
    row = _jobs(s, 90).get(job["key"])      # what it needs is in the job already; only the reading is wanted here
    return int(row[3](s, job.get("foe"))) if row else 0


# ------------------------------------------------------------------ dares
DARES: Tuple[Tuple[str, str, int, Dict[str, Any]], ...] = (
    ("quiet", "Quiet phone", 3, {"max_trades": 1}),
    ("locked", "Locked door", 3, {"max_new": 1}),
    ("silent", "Radio silence", 5, {"no_trades": True}),
    ("shut", "Closed shop", 5, {"no_signings": True}),
    ("kids", "Youth year", 3, {"max_age": 25}),
    ("vets", "Veteran year", 3, {"min_age": 30}),
    ("short", "One year at a time", 2, {"max_years": 1}),
    ("cheap", "Pocket change", 3, {"max_aav": 3}),
    ("tight", "Tight wallet", 4, {"budget": 0.92}),
    ("plain", "No big names", 3, {"max_ovr": 82}),
    ("future", "Hands off the future", 2, {"no_picks": True}),
)


def deal_dares(s: Any, seed: str, rules: Dict[str, Any]) -> List[Dict[str, Any]]:
    rng = random.Random(zlib.crc32(f"{seed}|{int(s.season_calendar_year)}|dares".encode()))
    fit = [d for d in DARES if clean_rules(tighter(rules, d[3])) != clean_rules(rules) and not clash(tighter(rules, d[3]))]
    if rules.get("no_trades"):
        fit = [d for d in fit if "max_trades" not in d[3] and "no_picks" not in d[3]]
    if rules.get("no_signings"):
        fit = [d for d in fit if "max_new" not in d[3]]
    return [{"key": d[0], "title": d[1], "pays": d[2], "rules": dict(d[3]), "text": ". ".join(rule_text(d[3])).replace(" a season", " this season")} for d in rng.sample(fit, min(3, len(fit)))]


PRIZES = {
    "pass": (4, "One free pass", "Your next trade or signing may break any house rule."),
    "season": (6, "One more season", "The last medal can be won a season later. Once per challenge."),
    "quit": (2, "Call off the dare", "This season's dare ends now. It will not pay."),
}


# ------------------------------------------------------------------ made on the spot
LEVELS = ("", "Easy", "Fair", "Hard", "Very hard", "Brutal")
_SETUPS = {"strip": ("Your six best players are gone", 1.2), "jail": ("Eight veterans are overpaid for five years", 1.0), "old": ("The team is old and three years of top picks are gone", 0.4),
           "no_net": ("Both goalies are gone", 0.8), "no_blue": ("Your four best defensemen are gone", 0.8), "scrubs": ("One superstar, and nobody else worth naming", 1.0),
           "nursery": ("Twelve veterans became kids", 1.1)}
_FIRST = ("Frozen", "Broken", "Midnight", "Iron", "Hollow", "Borrowed", "Paper", "Thin", "Silent", "Crooked", "Rusty", "Last", "Cold", "Bitter", "Stubborn", "Empty", "Long", "Backwards", "Heavy", "Lonely")
_SECOND = ("Budget", "Winter", "Bench", "Blueprint", "Road", "Contract", "Dressing room", "Handshake", "Rebuild", "Ladder", "Bargain", "Whistle", "Shift", "Suitcase", "Draft board", "Phone", "Chairlift", "Empire", "Season", "Bet")


def roll(level: int, seed: str) -> Dict[str, Any]:
    """A challenge nobody has seen: the same for the same level and seed, on every computer."""
    level = max(1, min(5, int(level)))
    r = random.Random(zlib.crc32(f"roll2|{level}|{seed}".encode()))
    best = None
    for _ in range(60):
        goal = r.choice({1: ("playoffs", "final4", "streak"), 2: ("playoffs", "final4", "first", "cup"), 3: ("final4", "first", "points115", "cup"),
                         4: ("cup", "youngcup", "points115", "first"), 5: ("repeat", "cups3", "youngcup", "cup")}[level])
        n = max(LEAST.get(goal, 1), r.choice({1: (3, 4), 2: (2, 3, 4), 3: (2, 3, 4, 5), 4: (2, 3, 4, 5), 5: (3, 4, 5, 6)}[level]))
        rules: Dict[str, Any] = {}
        for k in r.sample(list(RULES), r.choice({1: (0, 1), 2: (1, 1, 2), 3: (1, 2, 2), 4: (2, 3), 5: (3, 3, 4)}[level])):
            rules[k] = (True if k in FLAGS else r.choice(COUNTRIES) if k == "country" else r.choice((0.95, 0.9, 0.85, 0.8)) if k == "budget"
                        else r.randint(*{"max_trades": (2, 6), "max_new": (2, 6), "max_age": (22, 28), "min_age": (26, 32), "max_ovr": (78, 88), "max_years": (1, 4), "max_aav": (4, 9)}[k]))
        rules = clean_rules(rules)
        setup = r.choice(list(_SETUPS)) if r.random() < (0.15, 0.25, 0.45, 0.6, 0.75)[level - 1] else None
        if clash(rules) or setup is None and not rules or rules.get("country") and any(rules.get(k) for k in ("min_age", "max_age", "max_ovr")) or goal == "youngcup" and rules.get("min_age"):
            continue
        hard = GOALS[goal][2] + (0.25 * n if goal == "streak" else -0.22 * (n - {"cups3": 5, "repeat": 4}.get(goal, 2))) + hardness(rules) + (_SETUPS[setup][1] if setup else 0.0)
        miss = abs(hard - (0.8, 1.8, 2.8, 3.8, 5.0)[level - 1])
        if best is None or miss < best[0]:
            best = (miss, goal, n, rules, setup)
    _miss, goal, n, rules, setup = best
    title = f"{r.choice(_FIRST)} {r.choice(_SECOND).lower()}"
    bits = ([_SETUPS[setup][0]] if setup else []) + rule_text(rules)[:2]
    return {"id": f"r_{level}_{seed}", "title": title, "stars": level, "goal": goal, "by": tuple(windows(n)), "seasons": n, "setup": setup, "rules": rules, "group": "rolled",
            "pitch": ". ".join(bits[:2]) + "." if bits else "Nothing is wrong. That is the problem."}


def windows(n: int) -> List[int]:
    return [1, 1, 1] if n == 1 else [max(1, (n + 1) // 2), max(1, (3 * n + 3) // 4), n]


def unroll(cid: str) -> Optional[Dict[str, Any]]:
    m = re.fullmatch(r"r_([1-5])_([0-9A-Za-z-]{1,24})", str(cid or ""))
    return roll(int(m.group(1)), m.group(2)) if m else None


def score(stars: int, log: List[Dict[str, Any]], medal: str, points: int) -> int:
    """One number for the run, so two GMs can compare the same challenge."""
    base = sum(700 * bool(x.get("cup")) + 60 * int(x.get("rounds") or 0) + 50 * bool(x.get("made")) + 2 * int(x.get("pts") or 0) for x in log)
    won = {"gold": 3000, "silver": 2000, "bronze": 1200}.get(medal, 0)
    return int(round((base / max(1, len(log)) + won + 100 * points) * (0.7 + 0.15 * stars)))


__all__ = ["RULES", "GOALS", "LEVELS", "PRIZES", "blocked_man", "clash", "clean_rules", "deal_dares", "deal_jobs", "hardness", "look", "roll", "rule_text", "score", "tighter", "unroll", "windows", "_abbr"]
