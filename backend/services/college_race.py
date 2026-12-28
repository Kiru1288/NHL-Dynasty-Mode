"""The spring race: the best college players nobody drafted choose a club, and every club wants them.

A first contract pays everybody the same, so money cannot win this. A player picks the club that fits what he cares
about. You have a few phone calls for all of them together: find out what he wants, or make your case, and hope you
made it to the right player. A promise of NHL games must be kept.

State: ``session.college_race`` {"for", "season", "status": open|done, "until", "calls", "men": [...], "news": [...]}.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

OPENS, DAYS, LAST_START = 187, 10, 199     # March 20 to March 30
MEN, RIVALS, CALLS, PER_MAN = 6, 5, 6, 3
GAMES = 5
WISHES = ("play", "spot", "win", "grow")
NAMES = {"play": "NHL games right now", "spot": "An open spot in the lineup", "win": "A winning club", "grow": "A club that makes young players better"}
SAYS = {"play": "wants to play in the NHL this spring", "spot": "wants a club with room for him", "win": "wants to win", "grow": "wants a club that makes young players better"}
PITCH = {"play": f"Promise {GAMES} NHL games", "spot": "Show him the open spot", "win": "Talk about winning", "grow": "Show him how you build players"}


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _cur(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *k: Any) -> random.Random:
    return random.Random("|".join([str(getattr(s, "session_id", "")), "race", str(_season(s)), *map(str, k)]))


def _bucket(p: Any) -> str:
    b = str(_ce()._player_pos(p))
    return "G" if b == "G" else "D" if b.endswith("D") else "F"


def _popup(s: Any, key: str, headline: str, body: str, tone: str = "info", live: bool = True) -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"race:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "College players", "theme": tone, "event_type": "college_race",
                                             "actions": [{"id": "open_race", "label": "Open the race" if live else "See who signed where"}]})
    except Exception:
        _log.debug("race popup failed", exc_info=True)


# ------------------------------------------------------------------ what every club has to offer
def _rank(v: Dict[str, float]) -> Dict[str, float]:
    order = sorted(v, key=lambda k: v[k])
    return {k: i / max(1, len(order) - 1) for i, k in enumerate(order)}


def _offers(s: Any) -> Dict[str, Dict[str, float]]:
    """0 (worst club in the league) to 1 (best) for each wish."""
    from services.club_building import fx
    from services.gm_powers import _standing_rows

    ce, rows = _ce(), _standing_rows(s)
    win = _rank({t: float((rows.get(t) or {}).get("pct") or 0) for t in _teams(s)})
    grow = _rank({t: 12 * (fx(x, "skills") - 1) + sum(0.10 for p in x.roster if ce._player_age(p) <= 23) for t, x in _teams(s).items()})
    out = {t: {"win": win[t], "grow": grow[t], "play": 1.0 - 0.8 * win[t]} for t in _teams(s)}
    for b in ("F", "D", "G"):
        top = {"F": 9, "D": 5, "G": 2}[b]                 # the last regular he has to beat
        spot = _rank({t: -(sorted((ce._player_ovr(p) for p in x.roster if _bucket(p) == b), reverse=True) + [0] * 14)[top - 1] for t, x in _teams(s).items()})
        for t in out:
            out[t]["spot" + b] = spot[t]
    return out


def _fit(offers: Dict[str, float], wish: str, bucket: str) -> float:
    return offers["spot" + bucket] if wish == "spot" else offers[wish]


def _facts(s: Any, m: Dict[str, Any]) -> Dict[str, str]:
    from services.gm_powers import _standing_rows

    ce, t = _ce(), _teams(s)[_uid(s)]
    better = sum(1 for p in t.roster if _bucket(p) == m["bucket"] and ce._player_ovr(p) > m["ovr"])
    word = {"F": "forwards", "D": "defenders", "G": "goalies"}[m["bucket"]]
    young = sum(1 for p in t.roster if ce._player_age(p) <= 23)
    r = _standing_rows(s).get(_uid(s)) or {}
    return {"play": "You must keep this promise", "spot": f"You have {better} better {word}", "win": f"You have {r.get('points', 0)} points in {r.get('gp', 0)} games", "grow": f"{young} of your players are 23 or younger"}


# ------------------------------------------------------------------ the class
def _free_men(s: Any) -> List[Any]:
    from services.junior_age_rule import _owner_index, _pot

    ce, L = _ce(), s.sim.league
    own, out = _owner_index(L), []
    for b in getattr(L, "development_leagues", None) or []:
        if str(b.get("league_code")) != "NCAA":
            continue
        for tm in b.get("teams") or []:
            for p in tm.get("players") or []:
                if id(p) in own or getattr(p, "nhl_rights_team_id", None) or getattr(p, "rights_team_id", None) or getattr(p, "drafted", False):
                    continue
                if 20 <= ce._player_age(p) <= 24 and ce.is_elc_eligible(p):
                    out.append((0.7 * ce._player_ovr(p) + 0.3 * _pot(p), str(tm.get("name") or "College"), p, _pot(p)))
    out.sort(key=lambda x: -x[0])
    return out[:MEN]


def _open(s: Any) -> None:
    from services.front_office import sharp

    ce, rng, uid = _ce(), _rng(s, "open"), _uid(s)
    offers = _offers(s)
    blur = 1.0 + 6.0 * (1.0 - sharp(s, "kids"))
    men = []
    for _, club, p, pot in _free_men(s):
        b = _bucket(p)
        big, small, never = rng.sample(WISHES, 3)
        bars: Dict[str, float] = {}
        for t, o in offers.items():
            if t != uid and ce.validate_contract_slots(_teams(s)[t], s.sim.league).get("ok"):
                bars[t] = 26 + 22 * _fit(o, big, b) + 9 * _fit(o, small, b) + rng.uniform(-9, 9)
        best = sorted(bars, key=lambda t: -bars[t])[:RIVALS]
        st = dict(getattr(p, "_prospect_season_stats", None) or {})
        say = pot + rng.gauss(0, blur / 2)
        men.append({"id": str(p.id), "name": ce._player_name(p), "pos": ce._player_pos(p), "bucket": b, "age": ce._player_age(p), "school": club, "ovr": round(ce._player_ovr(p)),
                    "low": round(max(ce._player_ovr(p), say - blur)), "high": round(min(99, say + blur)), "gp": int(st.get("gp") or 0), "g": int(st.get("goals") or 0), "a": int(st.get("assists") or 0),
                    "sv": float(st.get("save_pct") or st.get("sv_pct") or 0) or None,
                    "wants": [big, small, never], "known": 0, "tried": {}, "bars": {uid: 26 + 22 * _fit(offers[uid], big, b) + 9 * _fit(offers[uid], small, b), **{t: bars[t] for t in best}},
                    "to": None, "why": ""})
    s.college_race = {"for": uid, "season": _season(s), "status": "open" if men else "none", "until": _cur(s) + DAYS, "calls": CALLS, "men": men, "news": [], "promise": None}
    if men:
        m = men[0]
        _popup(s, "open", f"{m['name']} is choosing a club", f"{m['name']} of {m['school']} and {len(men) - 1} more college players were never drafted. They choose a club in {DAYS} days. All clubs pay the same, so you must talk to them. You have {CALLS} calls.")


# ------------------------------------------------------------------ day by day
def _abbr(s: Any, t: str) -> str:
    return _ce()._team_abbrev(_teams(s)[t])


def tick(s: Any) -> None:
    if str(getattr(s, "phase", "") or "") not in ("regular", "playoff_ready", "playoffs", "post_cup", "offseason"):
        return
    st = getattr(s, "college_race", None)
    if not isinstance(st, dict) or st["season"] != _season(s) or st["for"] != _uid(s):
        if str(getattr(s, "phase", "")) == "regular" and OPENS <= _cur(s) <= LAST_START and _uid(s) in _teams(s):
            _open(s)
        return
    if st["status"] == "done":
        _check_promise(s, st)
        return
    if st["status"] != "open":
        return
    rng, offers = _rng(s, "day", _cur(s)), _offers(s)
    for m in st["men"]:
        rivals = [t for t in m["bars"] if t != _uid(s)]
        for t in rivals:
            m["bars"][t] += rng.uniform(0, 2.4)
        if rivals and rng.random() < 0.20:
            t, w = rng.choice(rivals), rng.choice(m["wants"][:2] + [rng.choice(WISHES)])
            gain = (12 if w == m["wants"][0] else 6 if w == m["wants"][1] else 1) * (0.5 + 0.5 * _fit(offers[t], w, m["bucket"]))
            m["bars"][t] += gain
            how = {"play": "promised him NHL games", "spot": "showed him an open spot", "win": "took him to a game", "grow": "showed him their coaches"}[w]
            st["news"].insert(0, {"day": _cur(s), "id": m["id"], "text": f"The {_teams(s)[t].name} {how}."})
    st["news"] = st["news"][:24]
    if _cur(s) >= st["until"] or str(getattr(s, "phase", "")) != "regular":
        _decide(s, st)


def _sign(s: Any, p: Any, t: Any) -> bool:
    from services.junior_age_rule import _sign_minor_level_keep_contract

    ce = _ce()
    r = ce.assign_elc_contract(p, t, s.sim.league, _season(s))
    if not r.get("ok"):
        return False
    ce._remove_from_unsigned_pools(s.sim.league, p)
    p.undrafted, p.signed_status, p.rights_status = True, "signed", "signed"
    p.nhl_rights_team_id = p.rights_team_id = str(getattr(t, "team_id", "") or "")
    _sign_minor_level_keep_contract(p, t, "ahl")
    ce.sync_team_cap_fields(t, s.sim.league)
    return True


def _decide(s: Any, st: Dict[str, Any]) -> None:
    ce, rng, uid = _ce(), _rng(s, "decide"), _uid(s)
    men = {str(p.id): p for b in s.sim.league.development_leagues for tm in b.get("teams") or [] for p in tm.get("players") or []}
    mine, lost = [], []
    for m in st["men"]:
        p = men.get(m["id"])
        if p is None or not ce.is_elc_eligible(p):
            m["why"] = "He changed his mind and stays in school"
            continue
        order = sorted(m["bars"], key=lambda t: -(m["bars"][t] + rng.gauss(0, 4)))
        for t in order:
            if not _sign(s, p, _teams(s)[t]):
                if t == uid:
                    m["full"] = True
                continue
            m["to"] = t
            break
        m["wants_was"], m["known"] = m["wants"][:2], 2
        if m["to"] == uid:
            m["why"] = f"He {SAYS[m['wants'][0]]}, and he believed you"
            mine.append(m)
            if "play" in m["tried"]:
                st["promise"] = (st["promise"] or []) + [{"id": m["id"], "name": m["name"], "gp": 0}]
        elif m["to"]:
            m["why"] = "You had no contract left to give him" if m.get("full") else f"He {SAYS[m['wants'][0]]}"
            if m["tried"] or m["known"]:
                lost.append(m)
    st["status"] = "done"
    if mine:
        names = " and ".join(m["name"] for m in mine)
        more = f" You promised {GAMES} NHL games this season, so call him up soon." if st["promise"] else ""
        _popup(s, "done", f"{names} chose you", f"{'He is' if len(mine) == 1 else 'They are'} with your AHL club.{more}", "good", False)
    else:
        m = st["men"][0]
        if m["to"]:
            _popup(s, "done", f"{m['name']} chose the {_teams(s)[m['to']].name}", f"{m['why']}. None of the college players chose you.", "warning", False)


def _check_promise(s: Any, st: Dict[str, Any]) -> None:
    if not st.get("promise"):
        return
    stats = getattr(s, "player_season_stats", None) or {}
    over = str(getattr(s, "phase", "")) != "regular"
    org = {str(p.id): p for a in ("roster", "ahl_roster", "injured_reserve") for p in getattr(_teams(s)[_uid(s)], a, None) or []}
    left = []
    for x in st["promise"]:
        x["gp"] = int((stats.get(x["id"]) or {}).get("gp") or 0)
        p = org.get(x["id"])
        if p is None or x["gp"] >= GAMES:
            if p is not None:
                _feel(p, 0.10)
            continue
        if not over:
            left.append(x)
            continue
        _feel(p, -0.25)
        try:
            from services import agent_desk

            agent_desk.move(s, agent_desk._agent(p, s), -7.0, f"You broke your promise to {x['name']}")
        except Exception:
            _log.debug("agent trust not moved", exc_info=True)
        st["broken"] = True
        _popup(s, f"broken:{x['id']}", f"You broke your promise to {x['name']}", f"You promised {GAMES} NHL games and gave him {x['gp']}. He is unhappy, and his agent trusts you less.", "danger", False)
    st["promise"] = left or None


def _feel(p: Any, d: float) -> None:
    ps = getattr(p, "psych", None)
    if ps is not None:
        ps.morale = max(0.05, min(1.0, float(getattr(ps, "morale", 0.6) or 0.6) + d))


# ------------------------------------------------------------------ the desk
def live(s: Any) -> bool:
    st = getattr(s, "college_race", None)
    return isinstance(st, dict) and st["for"] == _uid(s) and st["season"] == _season(s) and st["status"] in ("open", "done")


def payload(s: Any) -> Optional[Dict[str, Any]]:
    if not live(s):
        return None
    from services.trade_trees import _face

    st, uid, ce = s.college_race, _uid(s), _ce()
    pros = {str(p.id): p for t in _teams(s).values() for a in ("roster", "ahl_roster") for p in getattr(t, a, None) or []}
    if st["status"] == "open":
        pros = {str(p.id): p for b in s.sim.league.development_leagues for tm in b.get("teams") or [] for p in tm.get("players") or []}
    men = []
    for m in st["men"]:
        order = sorted(m["bars"], key=lambda t: -m["bars"][t])
        out = {k: m[k] for k in ("id", "name", "pos", "age", "school", "ovr", "low", "high", "gp", "g", "a", "sv", "known", "tried", "why")}
        out.update(face=_face(pros.get(m["id"])), place=order.index(uid) + 1, wants=[NAMES[w] for w in m["wants"][:m["known"]]], to=_abbr(s, m["to"]) if m["to"] else None, to_name=_teams(s)[m["to"]].name if m["to"] else None, mine=m["to"] == uid,
                   clubs=[{"abbr": _abbr(s, t), "team_id": t, "mine": t == uid, "bar": round(min(100, max(4, m["bars"][t])))} for t in order], facts=_facts(s, m), left=PER_MAN - m["known"] - len(m["tried"]),
                   news=[n["text"] for n in st["news"] if n["id"] == m["id"]][:2])
        men.append(out)
    slots = ce.validate_contract_slots(_teams(s)[uid], s.sim.league)
    return {"status": st["status"], "days": max(0, st["until"] - _cur(s)), "calls": st["calls"], "of": CALLS, "men": men, "pitch": PITCH, "games": GAMES,
            "promise": st["promise"], "slots": [slots["contract_slots_used"], slots["contract_slots_limit"]]}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = getattr(s, "college_race", None)
    if not live(s) or st["status"] != "open":
        return {"ok": False, "message": "The race is over."}
    m = next((x for x in st["men"] if x["id"] == str(body.get("player_id") or "")), None)
    do = str(body.get("do") or "")
    if m is None:
        return {"ok": False, "message": "He is not in the race."}
    if st["calls"] < 1:
        return {"ok": False, "message": "You have no calls left."}
    if m["known"] + len(m["tried"]) >= PER_MAN:
        return {"ok": False, "message": f"{m['name']} has heard enough from you."}
    uid = _uid(s)
    if do == "ask":
        if m["known"]:
            return {"ok": False, "message": "You already know what he wants."}
        m["known"] = 1
        m["bars"][uid] += 2
        st["calls"] -= 1
        return {"ok": True, "message": f"{m['name']} {SAYS[m['wants'][0]]}."}
    if do not in WISHES or do in m["tried"]:
        return {"ok": False, "message": "You already told him that."}
    fit = 1.0 if do == "play" else _fit(_offers(s)[uid], do, m["bucket"])
    i = m["wants"].index(do) if do in m["wants"] else 3
    gain = {0: 13 + 16 * fit, 1: 6 + 8 * fit, 2: -6.0, 3: 1.0 + 2 * fit}[i]
    st["calls"] -= 1
    m["bars"][uid] += gain
    m["tried"][do] = "good" if gain >= 11 else "bad" if gain < 0 else "even"
    text = {"good": "He liked that a lot.", "even": "He listened.", "bad": "He did not like that at all."}[m["tried"][do]]
    return {"ok": True, "message": f"{m['name']}: {text}"}
