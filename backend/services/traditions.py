"""Traditions: what the fans of a club do at every home game, and what it does to the visitors.

A tradition is born from something that really happened at home (a hat trick, a shutout, a comeback, a streak), or the GM
starts one himself. It has a grip on the building from 0 to 100. Home wins feed it, home losses and quiet summers wear it
down. At 100 it is worth 0.10 goals a home game, about two wins in a hundred games; three of them is the most a club has.
Some clubs start with the one they are known for. What a building gives is measured against the league's average building,
so home ice as a whole never drifts. In a live game you hear the chants and see what lands on the ice.

State: ``session.traditions`` = {"clubs": {team: [row]}, "season", "seen", "ideas", "wrote", "for"}.
row = {"key", "name", "text", "cue", "chant", "grip", "since", "back", "fine"}.
"""
from __future__ import annotations

import logging
import random
import re
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

MOST, FULL = 3, 0.10
WIN, LOSS = 1.6, -0.9
BACK_COST, FINE, WRITE_COST = 0.4, 0.2, 0.5          # $M a season before the cap index; writing one costs once
KNOWN = {
    "DET": ("The octopus", "An octopus lands on the ice after the first goal.", "prop:many-octopus", "", 85),
    "FLA": ("The rubber rats", "Rubber rats rain down after the first goal.", "prop:many-rat", "", 75),
    "NSH": ("The catfish", "A catfish lands on the ice after the first goal.", "prop:many-fish", "", 80),
    "WPG": ("The whiteout", "The whole building wears white.", "crowd:towels", "", 75),
    "VAN": ("Towel power", "Everybody waves a white towel.", "crowd:towels", "", 70),
    "CAR": ("The storm", "The fans clap in one rhythm until the glass shakes.", "crowd:wave", "", 70),
    "CGY": ("The C of Red", "Nobody wears another colour.", "crowd:signs", "", 70),
    "CHI": ("The anthem roar", "They cheer all the way through the anthem.", "crowd:signs", "", 70),
    "NYI": ("Yes! Yes! Yes!", "Thousands of arms go up after a goal.", "crowd:wave", "Yes! Yes! Yes!", 65),
    "CBJ": ("The cannon", "The cannon goes off and the seats go wild.", "crowd:lights", "", 60),
}
THROWN = {"duck": ("Rubber ducks", "rubber duck"), "bear": ("Teddy bears", "teddy bear"), "fish": ("Toy fish", "toy fish"), "plane": ("Paper planes", "paper plane")}


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "tradition", *salt))))


def _abbr(s: Any, tid: str) -> str:
    r = (getattr(getattr(s, "standings", None), "records", None) or {}).get(tid)
    return str(getattr(r, "abbr", "") or getattr(_teams(s).get(tid), "abbreviation", "") or "").upper()


def _row(key: str, name: str, text: str, cue: str, chant: str, grip: float, since: Any, *, fine: bool = False) -> Dict[str, Any]:
    return {"key": key, "name": name, "text": text, "cue": cue, "chant": chant, "grip": float(grip), "since": since, "back": False, "fine": fine}


def ensure(s: Any) -> Dict[str, Any]:
    st = getattr(s, "traditions", None)
    if not isinstance(st, dict):
        st = s.traditions = {"clubs": {}, "season": _season(s), "seen": [], "ideas": [], "wrote": None, "for": _uid(s)}
    for tid in _teams(s):
        if tid not in st["clubs"]:
            k = KNOWN.get(_abbr(s, tid))
            rng = _rng(s, "start", tid)
            st["clubs"][tid] = [_row("known", k[0], k[1], k[2], k[3], k[4], "Always", fine=k[2].startswith("prop:"))] if k else []
            if not k and rng.random() < 0.6:         # every building has some habit; for a computer club its strength is enough
                st["clubs"][tid] = [_row("song", "The third period song", "The whole building sings before the third period.", "crowd:lights", "", rng.randint(15, 55), "Always")]
    if st["for"] != _uid(s):
        st.update({"for": _uid(s), "ideas": [], "wrote": None})
    return st


def _load(rows: List[Dict[str, Any]]) -> float:
    return sum(FULL * r["grip"] / 100.0 for r in rows)


def home_edge(s: Any, home_id: Any) -> float:
    """Extra home goals tonight, against the league's average building."""
    st = getattr(s, "traditions", None)
    if not isinstance(st, dict) or not st["clubs"]:
        return 0.0
    mean = sum(_load(r) for r in st["clubs"].values()) / len(st["clubs"])
    return _load(st["clubs"].get(str(home_id)) or []) - mean


def _fans(s: Any, by: float) -> None:
    try:
        from services.gm_powers import _effects

        _effects(s, _uid(s), "", {"fan_confidence": by})
    except Exception:
        _log.debug("fan mood not moved", exc_info=True)


def _pay(s: Any, cost: float, *, must: bool = True) -> bool:
    from services.club_building import _index, ensure as building

    c = building(s)["clubs"].get(_uid(s))
    cost = round(cost * _index(s), 2)
    if c is None or c["fund"] < cost:
        if must:
            raise ValueError(f"The building fund has ${(c or {}).get('fund', 0):.1f}M, and this costs ${cost:.1f}M.")
        return False
    c["fund"] = round(c["fund"] - cost, 2)
    return True


# ------------------------------------------------------------------ how one is born
def _idea(s: Any, g: Dict[str, Any], streak: int) -> Optional[Dict[str, Any]]:
    """What the fans could make of tonight's home win."""
    me, home = _uid(s), str(g.get("home_id")) == _uid(s)
    if not home:
        return None
    ce, team = _ce(), _teams(s)[me]
    names = {str(p.id): ce._player_name(p) for p in getattr(team, "roster", None) or []}
    foe = str(g.get("away_name") or "the visitors")
    goals: Dict[str, int] = {}
    for e in g.get("scoring_events") or []:
        if str(e.get("for_team_id")) == me:
            goals[str(e.get("scorer_id"))] = goals.get(str(e.get("scorer_id")), 0) + 1
    hs, as_ = int(g.get("home_score") or 0), int(g.get("away_score") or 0)
    rng = _rng(s, _season(s), g.get("day"))
    out = []
    star = max(goals, key=goals.get, default="")
    if goals.get(star, 0) >= 3 and star in names:
        item = rng.choice(sorted(THROWN))
        many, one = THROWN[item]
        out.append(_row(f"throw-{item}", many, f"A fan threw a {one} when {names[star]} got his third goal against the {foe}. Now they do it after your first goal of every game.", f"prop:many-{item}", "", 14, _season(s), fine=True))
    if as_ == 0:
        gid = str((g.get("home_goalie") or {}).get("player_id") or "")
        last = names.get(gid, "").split(" ")[-1]
        if last:
            out.append(_row(f"goalie-{gid}", f"The {last} chant", f"It started during {names[gid]}'s shutout against the {foe}. The whole building shouts his name.", "crowd:signs", f"{last}! {last}! {last}!", 14, _season(s)))
    if sum(int(g.get(f"home_p{i}") or 0) for i in (1, 2)) < sum(int(g.get(f"away_p{i}") or 0) for i in (1, 2)):
        out.append(_row("lights", "Lights up", f"Somebody held up a phone when you were losing to the {foe} after two periods. You came back and won. Now every phone is on in the third.", "crowd:lights", "", 14, _season(s)))
    if g.get("overtime") and not g.get("shootout"):
        out.append(_row("stand", "Nobody sits", f"It started when you beat the {foe} in overtime. In the last ten minutes the whole building stands.", "crowd:wave", "", 14, _season(s)))
    if streak >= 5:
        out.append(_row("house", "Our house", f"It started with your {streak}th home win in a row, against the {foe}.", "crowd:towels", "This is our house!", 14, _season(s)))
    if hs - as_ >= 5:
        out.append(_row("count", "The count", f"You beat the {foe} {hs}-{as_} and the fans counted every goal out loud.", "crowd:signs", "One! Two! Three! More!", 14, _season(s)))
    have = {r["key"] for r in ensure(s)["clubs"][me]} | {r["key"] for r in ensure(s).get("no", [])}
    out = [r for r in out if r["key"] not in have]
    return rng.choice(out) if out and rng.random() < 0.5 else None


def tick(s: Any) -> None:
    T, me = _teams(s), _uid(s)
    if me not in T:
        return
    st, y = ensure(s), _season(s)
    if st["season"] != y:
        _summer(s, st)
        st.update({"season": y, "seen": []})
    if str(getattr(s, "phase", "")) in ("preseason", "offseason"):
        return
    seen = set(st["seen"])
    for g in _new_games(s, seen):
        st["seen"].append(str(g.get("game_id")))
        home = str(g.get("home_id"))
        won, po = str(g.get("winner_id")) == home, g.get("stat_scope") not in (None, "regular_season")
        for r in st["clubs"].get(home) or []:
            by = (WIN if won else LOSS) * (2.0 if po else 1.0)
            by *= (1.5 if r["back"] else 1.0) if won else 1.0
            room = (100.0 - r["grip"]) / 60.0 if won else r["grip"] / 60.0      # hard to fill the last corner, hard to kill the last fan
            r["grip"] = max(0.0, min(100.0, r["grip"] + by * min(1.0, room)))
        if home == me:
            st["streak"] = int(st.get("streak") or 0) + 1 if won else 0
            if won and not po and not st["ideas"] and len(st["clubs"][me]) < MOST and st.get("born") != y:
                x = _idea(s, g, st["streak"])
                if x:
                    st["ideas"], st["born"] = [x], y
                    _pop(s, f"born:{y}", f"The fans started something: {x['name']}", x["text"], True)
    st["seen"] = st["seen"][-1500:]


def _new_games(s: Any, seen: set) -> List[Dict[str, Any]]:
    out = []
    for g in reversed(getattr(s, "game_results", None) or []):
        if str(g.get("game_id")) in seen:
            break
        if int(g.get("season_calendar_year") or _season(s)) == _season(s) and g.get("winner_id"):
            out.append(g)
    return out[::-1]


def _summer(s: Any, st: Dict[str, Any]) -> None:
    me = _uid(s)
    for tid, rows in st["clubs"].items():
        for r in rows:
            r["grip"] = round(r["grip"] * (0.97 if r["back"] else 0.92), 1)
        if tid != me:
            continue
        for r in rows:
            if r["back"] and not _pay(s, BACK_COST, must=False):
                r["back"] = False
            if r["fine"]:
                _pay(s, FINE, must=False)
        for r in [r for r in rows if r["grip"] < 6.0]:
            rows.remove(r)
            _pop(s, f"gone:{r['key']}:{_season(s)}", f"The fans forgot it: {r['name']}", "Too few home wins kept it alive.", False)
    st["ideas"] = []


def _pop(s: Any, key: str, headline: str, body: str, good: bool) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"tradition:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Traditions", "theme": "success" if good else "warning", "event_type": "tradition",
                                       "actions": [{"id": "open_tradition", "label": "Open Traditions"}]})
    except Exception:
        _log.debug("tradition popup failed", exc_info=True)


# ------------------------------------------------------------------ the live game
def for_live(s: Any, home_id: Any) -> List[Dict[str, Any]]:
    st = getattr(s, "traditions", None)
    rows = (st["clubs"].get(str(home_id)) or []) if isinstance(st, dict) else []
    return [{"name": r["name"], "cue": r["cue"], "chant": r["chant"], "grip": r["grip"]} for r in rows if r["grip"] >= 10]


# ------------------------------------------------------------------ the desk
def payload(s: Any) -> Dict[str, Any]:
    from services.club_building import _index, ensure as building

    st, T, me = ensure(s), _teams(s), _uid(s)
    ci = _index(s)
    ranks = sorted(st["clubs"], key=lambda t: -_load(st["clubs"][t]))

    def view(r: Dict[str, Any]) -> Dict[str, Any]:
        return {k: r[k] for k in ("key", "name", "text", "chant", "since", "back", "fine")} | {"grip": round(r["grip"])}

    return {
        "mine": [view(r) for r in st["clubs"].get(me) or []], "idea": view(st["ideas"][0]) if st["ideas"] else None,
        "wins": round(home_edge(s, me) * 41 / 6.0, 1), "best": round((MOST * FULL - (sum(_load(r) for r in st["clubs"].values()) / max(1, len(st["clubs"])))) * 41 / 6.0, 1),
        "rank": ranks.index(me) + 1 if me in ranks else None, "clubs": len(ranks), "most": MOST, "fund": round(float((building(s)["clubs"].get(me) or {}).get("fund") or 0.0), 1),
        "cost": {"back": round(BACK_COST * ci, 1), "fine": round(FINE * ci, 1), "write": round(WRITE_COST * ci, 1)}, "can_write": st["wrote"] != _season(s) and len(st["clubs"].get(me) or []) < MOST,
        "top": [{"club": getattr(T[t], "name", ""), "name": st["clubs"][t][0]["name"], "text": st["clubs"][t][0]["text"], "grip": round(max(r["grip"] for r in st["clubs"][t])), "me": t == me} for t in ranks[:6] if st["clubs"][t]],
    }


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, me, do = ensure(s), _uid(s), str(body.get("do") or "")
    rows = st["clubs"].setdefault(me, [])
    if do in ("keep", "refuse"):
        if not st["ideas"]:
            raise ValueError("The fans have no new idea now.")
        x = st["ideas"][0]
        if do == "refuse":
            st["ideas"], st["no"] = [], [*st.get("no", []), {"key": x["key"]}][-20:]
            _fans(s, -2.0)
            return {"ok": True, "message": f"You stopped it. The fans are a bit angry."}
        if len(rows) >= MOST:
            raise ValueError(f"A club keeps {MOST} traditions. Stop one first.")
        st["ideas"] = []
        rows.append(x)
        _fans(s, 1.5)
        return {"ok": True, "message": f"{x['name']} is now a tradition. Home wins make it grow."}
    if do == "write":
        words = re.sub(r"\s+", " ", re.sub(r"[^\w !?'.,-]", "", str(body.get("words") or ""))).strip()
        if not 3 <= len(words) <= 28:
            raise ValueError("Write a chant of 3 to 28 letters.")
        if len(rows) >= MOST:
            raise ValueError(f"A club keeps {MOST} traditions. Stop one first.")
        if st["wrote"] == _season(s):
            raise ValueError("One new chant a season is enough.")
        _pay(s, WRITE_COST)
        st["wrote"] = _season(s)
        chant = words if words[-1] in "!?." else words + "!"
        rows.append(_row(f"mine-{_season(s)}", chant, "You wrote this chant. The fans sing it as long as you win at home.", "crowd:signs", chant, 8, _season(s)))
        return {"ok": True, "message": f"The announcer will teach the building: {chant}"}
    r = next((r for r in rows if r["key"] == str(body.get("key") or "")), None)
    if r is None:
        raise ValueError("That tradition is gone.")
    if do == "back":
        if not r["back"]:
            _pay(s, BACK_COST)
            r["back"] = True
            return {"ok": True, "message": f"You back it. {r['name']} now grows faster."}
        r["back"] = False
        return {"ok": True, "message": "You pay nothing for it next season."}
    if do == "stop":
        rows.remove(r)
        st["no"] = [*st.get("no", []), {"key": r["key"]}][-20:]
        _fans(s, -round(1.0 + r["grip"] / 12.0, 1))
        return {"ok": True, "message": f"You stopped it. The more they loved it, the angrier they are."}
    raise ValueError("Unknown action.")
