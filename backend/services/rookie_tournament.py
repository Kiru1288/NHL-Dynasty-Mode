"""The rookie tournament: every September four clubs bring their kids together before camp opens. Real NHL clubs do it every year.

Four clubs from your division, three games each, men of 22 and under who are not NHL regulars yet. Before every game you give one kid
the big job (first line, first power play). A good night with the big job makes him a little better, a bad one costs him confidence.
Two undrafted college players get a try-out with you: if one surprises you, you can sign him before he goes back to school.
If you do nothing your staff play the games and pick by rating.

State: ``session.rookie_cup`` = {"for", "season", "day", "clubs": [...], "squads": {team: [ids]}, "guests": [ids], "round": 0-3, "job": id,
"goalie": id, "games": [{"round", "home", "away", "score", "goals", "job"}], "stats": {id: {...}}, "signed": id | None, "done", "past": [...]}.
"""
from __future__ import annotations

import logging
import math
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)
FIRST_DAY, LAST_DAY, OLDEST = 2, 9, 22
PAIRS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
MEN = {"F": 12, "D": 6, "G": 2}


def _ce():
    from services import contract_economy

    return contract_economy


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "rookies", _season(s), *salt))))


def _bucket(p: Any) -> str:
    b = str(_ce()._player_pos(p))
    return "G" if b == "G" else "D" if b.endswith("D") else "F"


def _hurt(p: Any) -> bool:
    from services.lineup_integrity import is_injured

    return bool(is_injured(p))


def _kids(t: Any) -> List[Any]:
    """The club's squad: its best men of 22 and under outside the NHL roster."""
    ce, rows = _ce(), {}
    for level in ("prospect_pool", "ahl_roster"):
        for p in getattr(t, level, None) or []:
            if ce._player_age(p) <= OLDEST and not _hurt(p):
                rows[str(p.id)] = p
    out: List[Any] = []
    for b, n in MEN.items():
        men = sorted((p for p in rows.values() if _bucket(p) == b), key=lambda p: -ce._player_ovr(p))
        out += men[:n]
    return out


def _guests(s: Any) -> List[Any]:
    """Two undrafted college players nobody talks about."""
    from services.junior_age_rule import _owner_index, _pot

    ce, league, rows = _ce(), s.sim.league, []
    own = _owner_index(league)
    for b in getattr(league, "development_leagues", None) or []:
        if str(b.get("league_code")) != "NCAA":
            continue
        for tm in b.get("teams") or []:
            for p in tm.get("players") or []:
                if id(p) in own or getattr(p, "nhl_rights_team_id", None) or getattr(p, "rights_team_id", None) or getattr(p, "drafted", False):
                    continue
                if 20 <= ce._player_age(p) <= 23 and ce.is_elc_eligible(p) and _bucket(p) != "G":
                    rows.append((ce._player_ovr(p), str(p.id), p, _pot(p)))
    rows.sort(key=lambda r: (-r[0], r[1]))
    rng, pool = _rng(s, "guests"), [r for r in rows if r[0] <= 74]
    gems, pool = [r for r in pool if r[3] >= 76], pool[:60]
    out = [rng.choice(gems)] if gems and rng.random() < 0.55 else []
    rest = [r for r in pool if r[3] < 76 and _bucket(r[2]) == "F"]
    out += rng.sample(rest, min(2 - len(out), len(rest)))
    rng.shuffle(out)
    return [r[2] for r in out]


def _everyone(s: Any, st: Dict[str, Any]) -> Dict[str, Any]:
    out = {str(p.id): p for tid in st["clubs"] for level in ("roster", "ahl_roster", "prospect_pool", "echl_roster") for p in getattr(_teams(s).get(tid), level, None) or []}
    if st["guests"]:
        want = set(st["guests"])
        for b in getattr(s.sim.league, "development_leagues", None) or []:
            for tm in b.get("teams") or []:
                out.update({str(p.id): p for p in tm.get("players") or [] if str(p.id) in want})
    return out


def _open(s: Any) -> bool:
    return str(getattr(s, "phase", "")) in ("preseason", "regular") and _day(s) <= LAST_DAY


def state(s: Any) -> Optional[Dict[str, Any]]:
    st = getattr(s, "rookie_cup", None)
    if isinstance(st, dict) and st["season"] == _season(s) and st["for"] == _uid(s):
        return st
    if not _open(s):
        return st if isinstance(st, dict) and st["for"] == _uid(s) else None
    past = [p for p in (st or {}).get("past", []) if (st or {}).get("for") == _uid(s)]
    teams, uid = _teams(s), _uid(s)
    div = lambda t: str(getattr(t, "division", "") or "")
    rng = _rng(s, "clubs")
    near = sorted(k for k, t in teams.items() if k != uid and div(t) == div(teams[uid]) and len(_kids(t)) >= 12)
    far = sorted(k for k, t in teams.items() if k != uid and k not in near and len(_kids(t)) >= 12)
    rng.shuffle(near)
    rng.shuffle(far)
    clubs = [uid, *(near + far)[:3]]
    if len(clubs) < 4 or len(_kids(teams[uid])) < 8:
        return None
    guests = _guests(s)
    st = s.rookie_cup = {"for": uid, "season": _season(s), "day": FIRST_DAY, "clubs": clubs, "squads": {c: [str(p.id) for p in _kids(teams[c])] for c in clubs}, "guests": [str(p.id) for p in guests],
                         "round": 0, "job": None, "goalie": None, "games": [], "stats": {}, "signed": None, "done": False, "past": past}
    st["squads"][uid] += st["guests"]
    return st


# ------------------------------------------------------------------ the games
def _poisson(x: float, rng: random.Random) -> int:
    limit, k, p = math.exp(-x), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return min(k, 9)
        k += 1


def _level(st: Dict[str, Any], p: Any) -> float:
    """What a kid shows these three days. A try-out plays for his life: his talent counts, not only what he is today."""
    ovr = _ce()._player_ovr(p)
    if str(p.id) not in st["guests"]:
        return ovr
    from services.junior_age_rule import _pot

    return 0.15 * ovr + 0.85 * _pot(p) + 2.0


def _strength(men: List[Any]) -> float:
    ce = _ce()
    val = lambda b, n: (lambda r: sum(r) / len(r) if r else 60.0)(sorted((ce._player_ovr(p) for p in men if _bucket(p) == b), reverse=True)[:n])
    return 0.5 * val("F", 9) + 0.3 * val("D", 6) + 0.2 * val("G", 1)


def _row(st: Dict[str, Any], p: Any, tid: str) -> Dict[str, Any]:
    return st["stats"].setdefault(str(p.id), {"team": tid, "gp": 0, "g": 0, "a": 0, "sa": 0, "ga": 0})


def _play_game(s: Any, st: Dict[str, Any], who: Dict[str, Any], home: str, away: str, rng: random.Random) -> None:
    ce, uid, sides = _ce(), _uid(s), {}
    for tid in (home, away):
        men = [who[i] for i in st["squads"][tid] if i in who]
        nets = sorted((p for p in men if _bucket(p) == "G"), key=lambda p: (str(p.id) == str(st["goalie"]) if tid == uid else False, ce._player_ovr(p)), reverse=True)
        sk = [p for p in men if _bucket(p) != "G"]
        job = str(st["job"]) if tid == uid and st["job"] else str(max(sk, key=ce._player_ovr).id)
        sides[tid] = {"men": sk, "net": nets[0] if nets else None, "job": job, "power": _strength(sk + nets[:1])}
    gap, goals, score = sides[home]["power"] - sides[away]["power"], [], {}
    for tid, sign in ((home, 1), (away, -1)):
        side = sides[tid]
        n = score[tid] = _poisson(3.2 * math.exp(max(-0.6, min(0.6, 0.055 * sign * gap))), rng)
        weight = [(1.3 if _bucket(p) == "F" else 0.4 if str(p.id) not in st["guests"] else 0.9) * math.exp((_level(st, p) - 72.0) / 9.0) * (1.8 if str(p.id) == side["job"] else 1.0) for p in side["men"]]
        for _ in range(n):
            by = rng.choices(side["men"], weight)[0]
            helpers = [(p, w) for p, w in zip(side["men"], weight) if p is not by]
            aid = []
            for _k in range(rng.choices((0, 1, 2), (0.12, 0.3, 0.58))[0] if helpers else 0):
                p = rng.choices([h[0] for h in helpers], [h[1] + 0.25 for h in helpers])[0]
                if p not in aid:
                    aid.append(p)
            goals.append({"at": rng.randint(20, 3590), "team": tid, "by": by, "aid": aid})
            _row(st, by, tid)["g"] += 1
            for p in aid:
                _row(st, p, tid)["a"] += 1
        for p in side["men"]:
            _row(st, p, tid)["gp"] += 1
    so = None
    if score[home] == score[away]:
        so = home if rng.random() < 0.5 + max(-0.2, min(0.2, gap * 0.02)) else away
    for tid, other in ((home, away), (away, home)):
        net = sides[tid]["net"]
        if net is not None:
            r = _row(st, net, tid)
            r["gp"] += 1
            r["ga"] += score[other]
            r["sa"] += score[other] + rng.randint(19, 31)
    nm = lambda p: p.identity.name
    st["games"].append({"round": st["round"], "home": home, "away": away, "score": [score[home], score[away]], "so": so, "job": sides[uid]["job"] if uid in sides else None,
                        "goals": [{"at": g["at"], "team": g["team"], "by": nm(g["by"]), "id": str(g["by"].id), "aid": [nm(p) for p in g["aid"]]} for g in sorted(goals, key=lambda g: g["at"])]})


def _grow(p: Any, by: float) -> None:
    from services.ice_time_development import _ovr99, _pot99, _raise_ovr

    now = _ovr99(p)
    room = _pot99(p, now) - now
    if room > 0.3:
        _raise_ovr(p, min(by, room))


def _feel(p: Any, d: float) -> None:
    ps = getattr(p, "psych", None)
    if ps is not None:
        ps.morale = max(0.05, min(1.0, float(getattr(ps, "morale", 0.6) or 0.6) + d))


def _points(st: Dict[str, Any], pid: str) -> int:
    r = st["stats"].get(pid) or {}
    return int(r.get("g") or 0) + int(r.get("a") or 0)


def _round(s: Any, st: Dict[str, Any], who: Optional[Dict[str, Any]] = None) -> None:
    who = who or _everyone(s, st)
    uid, rng = _uid(s), _rng(s, "round", st["round"])
    squad = [who[i] for i in st["squads"][uid] if i in who and i not in st["guests"]]
    if st["job"] not in {str(p.id) for p in squad}:
        st["job"] = str(max((p for p in squad if _bucket(p) != "G"), key=_ce()._player_ovr).id)
    job, before = who[st["job"]], _points(st, st["job"])
    for a, b in PAIRS[st["round"]]:
        _play_game(s, st, who, st["clubs"][a], st["clubs"][b], rng)
    got = _points(st, st["job"]) - before
    if got >= 2:
        _grow(job, 0.35)
        _feel(job, 0.05)
    elif got == 1:
        _grow(job, 0.15)
        _feel(job, 0.02)
    else:
        _feel(job, -0.04)
    st["games"][-2 if st["games"][-2]["job"] else -1]["got"] = got
    st["round"] += 1
    st["job"] = None
    if st["round"] >= 3:
        _finish(s, st, who)


def _table(st: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = {c: {"id": c, "gp": 0, "w": 0, "l": 0, "sol": 0, "gf": 0, "ga": 0, "pts": 0} for c in st["clubs"]}
    for g in st["games"]:
        for tid, other, i in ((g["home"], g["away"], 0), (g["away"], g["home"], 1)):
            r, f, a = rows[tid], g["score"][i], g["score"][1 - i]
            won = f > a or g["so"] == tid
            r["gp"] += 1
            r["gf"] += f
            r["ga"] += a
            r["w"] += won
            r["sol"] += (not won) and bool(g["so"])
            r["l"] += (not won) and not g["so"]
            r["pts"] += 2 if won else 1 if g["so"] else 0
    return sorted(rows.values(), key=lambda r: (-r["pts"], -(r["gf"] - r["ga"]), -r["gf"], r["id"]))


def _best(st: Dict[str, Any]) -> str:
    return max((i for i, r in st["stats"].items() if not r["sa"]), key=lambda i: (_points(st, i), st["stats"][i]["g"], i))


def _finish(s: Any, st: Dict[str, Any], who: Dict[str, Any]) -> None:
    from services.gm_career import _abbr, _name

    st["done"], uid = True, _uid(s)
    table, mvp = _table(st), _best(st)
    place = [r["id"] for r in table].index(uid) + 1
    if place == 1:
        for i in st["squads"][uid]:
            if i in who:
                _feel(who[i], 0.03)
    man = who.get(mvp)
    st["past"] = ([{"season": st["season"], "place": place, "won": _name(_teams(s)[table[0]["id"]]), "mvp": man.identity.name if man else "", "mvp_abbr": _abbr(_teams(s)[st["stats"][mvp]["team"]]), "pts": _points(st, mvp)}] + st["past"])[:12]


# ------------------------------------------------------------------ every day
def _pop(s: Any, key: str, headline: str, body: str, label: str, good: bool = True) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"rookies:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Rookie tournament", "theme": "success" if good else "info", "interrupt_sim": key == "soon", "event_type": "rookies",
                                                  "actions": [{"id": "open_rookies", "label": label}]})
    except Exception:
        _log.debug("rookie popup failed", exc_info=True)


def tick(s: Any) -> None:
    st = state(s)
    if st is None or st["season"] != _season(s) or st["done"]:
        return
    if _open(s) and _day(s) < st["day"]:
        _pop(s, "soon", "Your kids play the rookie tournament", "Three games against the kids of three rivals. You choose who gets the big job.", "Run the bench")
    elif not _open(s):
        while not st["done"]:  # the GM was not there: the staff did it
            _round(s, st)
        r = st["past"][0]
        _pop(s, "over", "Your kids won the rookie tournament" if r["place"] == 1 else f"Your kids came {('first', 'second', 'third', 'last')[r['place'] - 1]} at the rookie tournament", "Your staff ran the bench. See who played well.", "See the results", r["place"] == 1)


# ------------------------------------------------------------------ the desk
def _face(p: Any) -> Dict[str, Any]:
    from services.trade_trees import _face as f

    return f(p)


def _man(st: Dict[str, Any], p: Any) -> Dict[str, Any]:
    ce, r = _ce(), st["stats"].get(str(p.id)) or {}
    sa = int(r.get("sa") or 0)
    return {"id": str(p.id), "name": p.identity.name, "pos": str(ce._player_pos(p)), "age": ce._player_age(p), "ovr": None if str(p.id) in st["guests"] and st["signed"] != str(p.id) else round(ce._player_ovr(p)), "guest": str(p.id) in st["guests"], "gp": int(r.get("gp") or 0),
            "g": int(r.get("g") or 0), "a": int(r.get("a") or 0), "pts": _points(st, str(p.id)), "sv": f"{(sa - r['ga']) / sa:.3f}".lstrip("0") if sa else None, "face": _face(p)}


def payload(s: Any) -> Dict[str, Any]:
    from services.gm_career import _abbr, _name

    st = state(s)
    if st is None:
        return {"stage": "none", "past": []}
    if st["season"] == _season(s) and not st["done"] and not _open(s):
        tick(s)
    teams, uid, who = _teams(s), _uid(s), _everyone(s, st)
    club = lambda c: {"id": c, "team_id": c, "abbr": _abbr(teams[c]), "name": _name(teams[c]), "mine": c == uid}
    men = [_man(st, who[i]) for i in st["squads"][uid] if i in who]
    lead = sorted((i for i, r in st["stats"].items() if i in who and not r["sa"]), key=lambda i: (-_points(st, i), -st["stats"][i]["g"], i))[:6]
    guests = []
    for m in men:
        if m["guest"]:
            guests.append({**m, "want": st["done"] and m["pts"] >= 2, "signed": st["signed"] == m["id"]})
    foe = None
    if not st["done"]:
        a, b = PAIRS[st["round"]][0]
        foe = club(st["clubs"][b])
        foe["men"] = [{k: m[k] for k in ("id", "name", "pos", "age", "ovr", "face")} for m in sorted((_man(st, who[i]) for i in st["squads"][st["clubs"][b]] if i in who), key=lambda m: -m["ovr"])[:3]]
    now = st["season"] == _season(s)
    return {"stage": "done" if st["done"] else "live", "round": st["round"], "foe": foe, "clubs": {c: club(c) for c in st["clubs"]}, "table": _table(st),
            "games": [{**g, "mine": uid in (g["home"], g["away"]), "job": who[g["job"]].identity.name if g["job"] in who else None} for g in st["games"]], "men": sorted(men, key=lambda m: (-m["pts"], -(m["ovr"] or 0))),
            "leaders": [{**_man(st, who[i]), "abbr": _abbr(teams[st["stats"][i]["team"]]), "mine": st["stats"][i]["team"] == uid} for i in lead], "guests": guests, "can_sign": now and st["done"] and not st["signed"] and _open(s), "past": st["past"]}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = state(s), str(body.get("do") or "")
    if st is None or st["season"] != _season(s):
        return {"ok": False, "message": "There is no tournament right now."}
    if do == "play" and not st["done"] and _open(s):
        st["job"], st["goalie"] = str(body.get("job") or ""), str(body.get("goalie") or "")
        _round(s, st)
        g = next(g for g in reversed(st["games"]) if g["job"])
        return {"ok": True, "game": len(st["games"]) - 1, "message": f"Final: {g['score'][0]}-{g['score'][1]}{' after a shootout' if g['so'] else ''}."}
    if do == "sign" and st["done"] and not st["signed"] and _open(s):
        pid = str(body.get("player_id") or "")
        p = _everyone(s, st).get(pid)
        if pid not in st["guests"] or p is None or _points(st, pid) < 2:
            return {"ok": False, "message": "He goes back to school."}
        from services.college_race import _sign

        if not _sign(s, p, _teams(s)[_uid(s)]):
            return {"ok": False, "message": "You have no room for another contract."}
        st["signed"] = pid
        return {"ok": True, "message": f"{p.identity.name} leaves school and signs with you. He starts in the AHL."}
    return {"ok": False, "message": "The tournament is over."}
