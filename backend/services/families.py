"""Hockey families: brothers who want to play together.

Real players only have their real brothers (the list below). Made-up players can have made-up ones: every season a few
draft prospects turn out to be the younger brother of a pro with the same name and country.

What it does: a man asks for less money where his brother plays, both play a little better on the same club, and
splitting them up hurts. State: ``session.families`` {"for", "pairs": [[older id, younger id]], "year", "with", "met"}.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

ASK = 0.93
REAL = (("Quinn Hughes", "Jack Hughes"), ("Quinn Hughes", "Luke Hughes"), ("Jack Hughes", "Luke Hughes"), ("Matthew Tkachuk", "Brady Tkachuk"), ("Ryan Strome", "Dylan Strome"), ("Jason Robertson", "Nick Robertson"),
        ("Nick Suzuki", "Ryan Suzuki"), ("William Nylander", "Alexander Nylander"), ("Cale Makar", "Taylor Makar"), ("Evgeny Svechnikov", "Andrei Svechnikov"), ("Luke Schenn", "Brayden Schenn"), ("Nick Foligno", "Marcus Foligno"),
        ("Tage Thompson", "Tyce Thompson"), ("Kirby Dach", "Colton Dach"), ("Aiden Celebrini", "Macklin Celebrini"), ("Tij Iginla", "Joe Iginla"), ("Jesper Boqvist", "Adam Boqvist"), ("William Eklund", "Victor Eklund"),
        ("John Leonard", "Ryan Leonard"), ("Carter Savoie", "Matt Savoie"), ("Seth Jones", "Caleb Jones"), ("Mikey Anderson", "Joey Anderson"), ("Kiefer Sherwood", "Kole Sherwood"), ("Michael McLeod", "Ryan McLeod"))
NEW_PER_YEAR = 6
LISTS = (("roster", "NHL"), ("ahl_roster", "AHL"), ("echl_roster", "ECHL"), ("prospect_pool", "Prospect"))


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "families", None)
    if not isinstance(st, dict):
        st = s.families = {"for": _uid(s), "pairs": [], "year": 0, "with": None, "met": []}
    if st["for"] != _uid(s):
        st.update({"for": _uid(s), "with": None, "met": []})
    return st


# ------------------------------------------------------------------ who is who
def _real(p: Any) -> bool:
    return str(getattr(p, "id", "")).startswith("NHL_") or bool(getattr(p, "real_nhl_rating_note", None)) or str(getattr(getattr(p, "identity", None), "birth_city", "") or "Unknown") == "Unknown"


def _last(name: str) -> str:
    return name.split(" ", 1)[-1]


def _home(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "birth_country", "") or "")


def _where(s: Any) -> Dict[str, Tuple[Any, str, str]]:
    """Every player we can reach: id -> (player, club id, level)."""
    out: Dict[str, Tuple[Any, str, str]] = {}
    for tid, t in _teams(s).items():
        for attr, level in LISTS:
            for p in getattr(t, attr, None) or []:
                out.setdefault(str(p.id), (p, tid, level))
    league = getattr(getattr(s, "sim", None), "league", None)
    for p in getattr(league, "free_agents", None) or []:
        out.setdefault(str(p.id), (p, "", "Free agent"))
    return out


def _class(s: Any) -> List[Any]:
    league = getattr(getattr(s, "sim", None), "league", None)
    out, seen = [], set()
    for lg in getattr(league, "development_leagues", None) or []:
        for t in (lg.get("teams") if isinstance(lg, dict) else None) or []:
            for p in t.get("players") or []:
                if str(p.id) not in seen:
                    seen.add(str(p.id))
                    out.append(p)
    return out


def _find(s: Any) -> None:
    """Once a season: real brothers who are in the league by now, and a few new made-up ones in the draft class."""
    st, ce = state(s), _ce()
    if st["year"] == _season(s):
        return
    st["year"] = _season(s)
    at = _where(s)
    have = {tuple(x) for x in st["pairs"]}
    by_name: Dict[str, str] = {}
    for pid, (p, _, _) in at.items():
        if _real(p):
            by_name.setdefault(ce._player_name(p), pid)
    for a, b in REAL:
        if a in by_name and b in by_name:
            have.add((by_name[a], by_name[b]))
    young = _class(s)
    known = set(at) | {str(p.id) for p in young}
    taken = {x for pair in have for x in pair}
    rng = random.Random(f"{getattr(s, 'session_id', '')}|fam|{_season(s)}")
    pros: Dict[Tuple[str, str], List[Any]] = {}
    for pid, (p, _, level) in at.items():
        if pid not in taken and level != "Free agent" and not _real(p):
            pros.setdefault((_last(ce._player_name(p)), _home(p)), []).append(p)
    found = []
    for p in young:
        age = ce._player_age(p)
        if not 17 <= age <= 19 or _real(p) or str(p.id) in taken:
            continue
        for q in pros.get((_last(ce._player_name(p)), _home(p)), []):
            gap = ce._player_age(q) - age
            if 1 <= gap <= 9:
                same = getattr(q.identity, "birth_city", "") == getattr(p.identity, "birth_city", " ")
                found.append((ce._player_ovr(q) + ce._player_ovr(p) + 25 * same + rng.random() * 12, q, p))
    found.sort(key=lambda x: -x[0])
    n = 0
    for _, q, p in found:
        a, b = str(q.id), str(p.id)
        if n >= NEW_PER_YEAR:
            break
        if a not in taken and b not in taken:
            taken |= {a, b}
            have.add((a, b))
            n += 1
    st["pairs"] = sorted([a, b] for a, b in have if a in known and b in known)
    _stamp(s, at, {str(p.id): p for p in young})


def _stamp(s: Any, at: Dict[str, Any], young: Dict[str, Any]) -> None:
    kin: Dict[str, List[str]] = {}
    for a, b in state(s)["pairs"]:
        kin.setdefault(a, []).append(b)
        kin.setdefault(b, []).append(a)
    for pid, others in kin.items():
        p = at[pid][0] if pid in at else young.get(pid)
        if p is not None:
            p._brothers = others


def ask_multiplier(player: Any, team: Any) -> float:
    """He asks for less where his brother plays (read by negotiation_meetings.demand_multiplier)."""
    kin = getattr(player, "_brothers", None)
    if not kin:
        return 1.0
    return ASK if any(str(getattr(p, "id", "")) in kin for attr in ("roster", "ahl_roster") for p in getattr(team, attr, None) or []) else 1.0


def draft_notes(s: Any) -> Dict[str, str]:
    """Prospect id -> one line for the draft screens."""
    st = state(s)
    if not st["pairs"]:
        return {}
    at, T, out = _where(s), _teams(s), {}
    for a, b in st["pairs"]:
        if a in at and (b not in at or at[b][2] == "Prospect"):
            p, tid, _ = at[a]
            out[b] = f"{_ce()._player_name(p)}, {getattr(T.get(tid), 'name', '') or 'free agent'}"
    return out


# ------------------------------------------------------------------ once a day
def _feel(p: Any, d: float) -> None:
    ps = getattr(p, "psych", None)
    if ps is not None:
        ps.morale = max(0.05, min(1.0, float(getattr(ps, "morale", 0.6) or 0.6) + d))


def _popup(s: Any, key: str, headline: str, body: str, tone: str = "info") -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"family:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Hockey families", "theme": tone, "event_type": "family",
                                  "summer": str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs"), "actions": [{"id": "open_family", "label": "Open Families"}]})
    except Exception:
        _log.debug("family popup failed", exc_info=True)


def tick(s: Any) -> None:
    me = _uid(s)
    if me not in _teams(s):
        return
    _find(s)
    st, ce = state(s), _ce()
    if not st["pairs"]:
        return
    at = _where(s)
    now, side = [], set()
    for a, b in st["pairs"]:
        if a in at and b in at and at[a][1] and at[a][1:] == at[b][1:] and at[a][2] == "NHL":
            side |= {a, b}
    for x in {y for pair in st["pairs"] for y in pair} & set(at):
        at[x][0]._family_edge = 1.0 if x in side else 0.0
    for a, b in st["pairs"]:
        pa, pb = at.get(a), at.get(b)
        if pa and pb and pa[1] == pb[1] == me and "Prospect" not in (pa[2], pb[2]):
            now.append([a, b])
    old = st["with"]
    st["with"] = now
    if old is None:
        return
    for a, b in old:
        if [a, b] in now:
            continue
        left = [at[x] for x in (a, b) if x in at and at[x][1] == me and at[x][2] != "Prospect"]
        gone = [at[x] for x in (a, b) if x in at and at[x][1] != me]
        if len(left) == 1 and len(gone) == 1 and gone[0][1]:
            p, q = left[0][0], gone[0][0]
            _feel(p, -0.14)
            _agent(s, p, -4.0, f"You split up {ce._player_name(p)} and his brother")
            _popup(s, f"split:{a}:{b}:{_season(s)}", f"{ce._player_name(p)} lost his brother", f"{ce._player_name(q)} plays for the {_teams(s)[gone[0][1]].name} now. {ce._player_name(p)} is unhappy about it.", "warning")
    for a, b in now:
        if [a, b] in old:
            continue
        p, q = at[a][0], at[b][0]
        _feel(p, 0.10)
        _feel(q, 0.10)
        _popup(s, f"join:{a}:{b}:{_season(s)}", f"The {_last(ce._player_name(p))} brothers are together", f"{ce._player_name(p)} and {ce._player_name(q)} play for the same club. Both are happier, and both ask for less money here.", "success")
    _tonight(s, st, at, me)


def _agent(s: Any, p: Any, d: float, text: str) -> None:
    try:
        from services import agent_desk

        agent_desk.move(s, agent_desk._agent(p, s), d, text)
    except Exception:
        _log.debug("agent trust not moved", exc_info=True)


def _tonight(s: Any, st: Dict[str, Any], at: Dict[str, Any], me: str) -> None:
    """Once a season, the night brothers face each other in your building or theirs."""
    if str(getattr(s, "phase", "")) != "regular":
        return
    cur = int(getattr(s, "calendar_cursor", 0) or 0)
    game = next((g for g in getattr(s, "schedule", None) or [] if int(g.day) == cur and me in (str(g.home_id), str(g.away_id)) and not g.is_playoff), None)
    if game is None:
        return
    foe = str(game.away_id) if str(game.home_id) == me else str(game.home_id)
    ce = _ce()
    for a, b in st["pairs"]:
        pa, pb = at.get(a), at.get(b)
        if not pa or not pb or {pa[1], pb[1]} != {me, foe} or pa[2] != "NHL" or pb[2] != "NHL" or min(ce._player_ovr(pa[0]), ce._player_ovr(pb[0])) < 78:
            continue
        key = f"{_last(ce._player_name(pa[0]))}:{me}:{foe}:{_season(s)}"      # three brothers, one card
        if key in st["met"]:
            continue
        st["met"] = (st["met"] + [key])[-40:]
        mine, his = (pa, pb) if pa[1] == me else (pb, pa)
        first = "" if any(int(g.day) < cur and {str(g.home_id), str(g.away_id)} == {me, foe} for g in s.schedule) else " Their first meeting this season."
        _popup(s, f"meet:{key}", f"{ce._player_name(mine[0])} against his brother", f"{ce._player_name(mine[0])} plays his brother {ce._player_name(his[0])} and the {_teams(s)[foe].name} tonight.{first}", "info")


# ------------------------------------------------------------------ the desk
def _row(s: Any, pid: str, got: Tuple[Any, str, str]) -> Dict[str, Any]:
    from services.trade_trees import _face

    ce = _ce()
    p, tid, level = got
    yrs = 0
    try:
        yrs = int(ce._contract_years_remaining(p) or 0)
    except Exception:
        _log.debug("no contract years", exc_info=True)
    return {"id": pid, "name": ce._player_name(p), "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)) if level != "Draft" else None, "club": str(getattr(_teams(s).get(tid), "name", "") or ""), "club_id": tid,
            "level": level, "mine": bool(tid) and tid == _uid(s), "years": yrs, "face": _face(p)}


def payload(s: Any) -> Dict[str, Any]:
    _find(s)
    st, ce = state(s), _ce()
    at = _where(s)
    ids = {x for pair in st["pairs"] for x in pair}
    if ids - set(at):
        for p in _class(s):
            if str(p.id) in ids:
                at.setdefault(str(p.id), (p, "", "Draft"))
    groups: List[set] = []
    for a, b in st["pairs"]:
        if a not in at or b not in at:
            continue
        hit = [g for g in groups if a in g or b in g]
        new = {a, b}.union(*hit) if hit else {a, b}
        groups = [g for g in groups if g not in hit] + [new]
    out = []
    for g in groups:
        rows = sorted((_row(s, x, at[x]) for x in g), key=lambda r: -r["age"])
        mine = [r for r in rows if r["mine"]]
        away = [r for r in rows if not r["mine"]]
        if mine and not away:
            kind, line = "with", "They all play for you. Trade one away and the other will not forgive you soon."
        elif mine:
            x = away[0]
            kind = "could"
            if x["level"] == "Draft":
                line = f"{x['name']} is in this year's draft."
            elif x["level"] == "Free agent":
                line = f"{x['name']} is a free agent. He asks you for 7% less."
            else:
                line = f"{x['name']} has {x['years']} {'year' if x['years'] == 1 else 'years'} left with the {x['club']}. He asks you for 7% less after that." if x["years"] else f"{x['name']} plays for the {x['club']}."
        else:
            clubs = {r["club_id"] for r in rows}
            kind = "draft" if any(r["level"] == "Draft" for r in rows) else "rest"
            line = "They play together." if len(clubs) == 1 and "" not in clubs else "One of them is in this year's draft." if kind == "draft" else ""
        out.append({"name": _last(rows[0]["name"]), "kind": kind, "line": line, "men": rows, "best": max((r["ovr"] or 0) for r in rows)})
    order = {"with": 0, "could": 1, "draft": 2, "rest": 3}
    out.sort(key=lambda f: (order[f["kind"]], -f["best"]))
    return {"families": out, "cut": round(100 * (1 - ASK))}
