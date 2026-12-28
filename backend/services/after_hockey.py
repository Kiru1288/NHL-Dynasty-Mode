"""Life after hockey: a career ends, the man does not.

Everyone who retires remembers how you treated him: the games he played for you, the Cups, the day you traded him.
Men who liked it with you ask to stay: as the teacher of one young player, or as one of your scouts. Others go behind
a bench (services/coaching_staff.py) or run a rival club, and a rival GM you once traded away wants more in every deal.

State: ``session.after_hockey`` {"met": [ids], "asks": [{"id", "season"}], "tutors": {id: {"kid", "start", "since"}}, "scouts": {id: role}, "no": [ids], "gms": {team id: player id}}.
What a man thinks of you is never stored: it is worked out from the record.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

ASKS, TUTORS, KID_AGE = 2, 3, 23
UNTIL = 60                      # an offer runs out this many days into the next season
LOW, HIGH = 0.8, 2.2            # overall points a year for a taught kid, on top of his own growth
YEAR = 190                      # days in a regular season
SCOUT_ROLES = {"pros": "Pro scout", "kids": "Prospect scout"}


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
    st = getattr(s, "after_hockey", None)
    if not isinstance(st, dict):
        st = s.after_hockey = {"met": [], "asks": [], "tutors": {}, "scouts": {}, "no": [], "gms": {}, "for": _uid(s)}
    return st


def _retired(s: Any) -> Dict[str, Dict[str, Any]]:
    return {str(a.get("player_id")): a for a in getattr(s, "retired_players_archive", None) or [] if isinstance(a, dict) and a.get("player_id")}


def _careers(s: Any) -> Dict[str, Any]:
    try:
        from services.legacy_hall import ensure_legacy

        return ensure_legacy(s).get("players") or {}
    except Exception:
        _log.debug("careers not read", exc_info=True)
        return {}


def _club_in(s: Any) -> Any:
    """season -> the club you ran in it."""
    stints = [(int(x.get("from") or 0), int(x.get("to") or 9999), str(x.get("team_id"))) for x in (getattr(s, "gm_career", None) or {}).get("stints") or []]
    return lambda y: next((t for a, z, t in reversed(stints) if a <= y <= z), _uid(s) if not stints else "")


# ------------------------------------------------------------------ what he thinks of you
def bond(s: Any, pid: str, careers: Dict[str, Any], *, end: bool = True) -> Dict[str, Any]:
    """From -100 to 100, with the one reason that counts most."""
    mine = _club_in(s)
    rows = [r for r in (careers.get(pid) or {}).get("seasons") or [] if r.get("scope") in (None, "regular") and not r.get("aggregate")]
    live = (getattr(s, "player_season_stats", None) or {}).get(pid) or {}
    if live.get("gp") and not any(int(r.get("season") or 0) == _season(s) for r in rows):
        rows = rows + [{"season": _season(s), "team_id": live.get("team_id"), "gp": live["gp"]}]
    with_you = [r for r in rows if str(r.get("team_id")) == mine(int(r.get("season") or 0))]
    gp = sum(int(r.get("gp") or 0) for r in with_you)
    cups = len(set((careers.get(pid) or {}).get("championships") or []) & {int(r["season"]) for r in with_you})
    sold = [int(t.get("season_year") or 0) for t in getattr(s.sim.league, "trade_history", None) or [] if isinstance(t, dict)
            for m in t.get("moved_players") or [] if str(m.get("asset_id") or m.get("id")) == pid and str(m.get("source_team_id")) == mine(int(t.get("season_year") or 0))]
    last = max(rows, key=lambda r: int(r.get("season") or 0), default=None)
    stayed = bool(last and str(last.get("team_id")) == mine(int(last.get("season") or 0))) and gp > 0
    left = gp > 0 and not stayed and not sold
    parts: List[Tuple[float, str]] = [(min(40.0, gp / 6.0), f"Played {gp} games for you"), (20.0 * min(3, cups), "Won the Cup with you" if cups == 1 else f"Won {cups} Cups with you"),
                                      (15.0 if stayed and end else 0.0, "Finished his career with you"), (-35.0 if sold else 0.0, f"You traded him in {max(sold)}" if sold else ""), (-12.0 if left else 0.0, "You let him leave")]
    v = max(-100.0, min(100.0, sum(p for p, _ in parts)))
    side = [p for p in parts if p[0] and (p[0] > 0) == (v >= 0)]
    return {"v": round(v), "gp": gp, "why": max(side, key=lambda p: abs(p[0]))[1] if side else "Never played for you"}


def _teach(s: Any, a: Dict[str, Any]) -> float:
    """0 to 1: old hands and captains explain the game better, and some men are simply born to it."""
    r = random.Random(f"{getattr(s, 'session_id', '')}|teach|{a['player_id']}").random()
    return round(min(1.0, 0.15 + min(0.35, int(a.get("games_played") or 0) / 3400) + (0.15 if a.get("captaincy_status") == "captain" else 0.0) + 0.4 * r), 2)


def _group(pos: str) -> str:
    p = str(pos or "").upper()
    return "G" if p == "G" else "D" if p in ("D", "LD", "RD") else "F"


def _popup(s: Any, key: str, headline: str, body: str, tone: str = "info") -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"after:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Former players", "theme": tone, "event_type": "after_hockey",
                                 "summer": str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs"), "actions": [{"id": "open_after", "label": "Former players"}]})
    except Exception:
        _log.debug("former player popup failed", exc_info=True)


# ------------------------------------------------------------------ once a day
def _kids(s: Any) -> Dict[str, Any]:
    t = _teams(s).get(_uid(s))
    ce, out = _ce(), {}
    for a in ("roster", "ahl_roster", "echl_roster", "prospect_pool"):
        for p in getattr(t, a, None) or []:
            if ce._player_age(p) <= KID_AGE and not getattr(p, "retired", False):
                out.setdefault(str(p.id), p)
    return out


def _ceiling(p: Any) -> float:
    from app.sim_engine.progression.development import _potential

    return round(float(_potential(p)) * 99.0)


def _gain(v: float) -> float:
    """Overall points a year that come from the teacher alone."""
    return LOW + (HIGH - LOW) * v


def _can_learn(p: Any) -> bool:
    from services.prospect_in_season_growth import _has_ratings

    return _has_ratings(p) and _ce()._player_ovr(p) >= 58 and _ceiling(p) - _ce()._player_ovr(p) >= 1


def _lift(s: Any, p: Any) -> bool:
    """One full overall point, spread over his real ratings, and never past his ceiling."""
    from app.sim_engine.entities.player import persist_recomputed_ovr, player_current_ovr_01
    from services.real_nhl_roster_importer import align_attribute_ovr_to_target

    was = float(player_current_ovr_01(p))
    if was * 99.0 + 1.0 > _ceiling(p) + 0.5:
        return False
    align_attribute_ovr_to_target(p, was + 1.0 / 99.0, rounds=12)
    persist_recomputed_ovr(p)
    got = float(player_current_ovr_01(p)) - was
    plan = getattr(p, "_prospect_season_plan", None)
    if isinstance(plan, dict) and "start_ovr01" in plan:      # his own growth plan must not count this as its work
        plan["start_ovr01"] = float(plan["start_ovr01"]) + got
    try:
        from services.franchise_sim import _record_rating_history

        _record_rating_history(s, p)
    except Exception:
        _log.debug("rating history not written", exc_info=True)
    return True


def _lessons(s: Any, st: Dict[str, Any]) -> None:
    """Paid for the days that passed since the last look, so long jumps through the calendar cost nothing."""
    kids, old = _kids(s), _retired(s)
    day, on = int(getattr(s, "calendar_cursor", 0) or 0), str(getattr(s, "phase", "")) == "regular"
    for pid, x in st["tutors"].items():
        if x.get("kid") and x["kid"] not in kids:
            x["last"], x["kid"] = x.get("name") or "", ""
        season, last = x.get("at") or (_season(s), day)
        x["at"] = (_season(s), day)
        if not x.get("kid") or pid not in old or not on:
            continue
        days = day - last if season == _season(s) else day
        x["bank"] = float(x.get("bank") or 0.0) + _gain(_teach(s, old[pid])) * max(0, min(YEAR, days)) / YEAR
        while x["bank"] >= 1.0:
            x["bank"] -= 1.0
            if _lift(s, kids[x["kid"]]):
                x["given"] = int(x.get("given") or 0) + 1


def tick(s: Any) -> None:
    if _uid(s) not in _teams(s):
        return
    st, old = state(s), _retired(s)
    if st.get("for") != _uid(s):            # you changed clubs: your old teachers stay where they are
        st.update(asks=[], tutors={}, scouts={})
        st["for"] = _uid(s)
    cur = int(getattr(s, "calendar_cursor", 0) or 0)
    phase = str(getattr(s, "phase", ""))
    st["asks"] = [a for a in st["asks"] if a["season"] == _season(s) or (a["season"] == _season(s) - 1 and (phase == "preseason" or phase == "regular" and cur <= UNTIL))]
    fresh = [k for k in old if k not in st["met"]]
    if fresh:
        careers = _careers(s)
        first = not st["met"] and len(fresh) > 40    # a save from before this feature: only the last class may still ask
        newest = max((int((careers.get(k) or {}).get("retired_season") or 0) for k in fresh), default=0)
        rows = []
        for k in fresh:
            st["met"].append(k)
            if first and int((careers.get(k) or {}).get("retired_season") or 0) < newest:
                continue
            b = bond(s, k, careers)
            if b["gp"] >= 40 and b["v"] >= 8:
                rows.append((b["v"], k))
        for _, k in sorted(rows, reverse=True)[:max(0, ASKS - len(st["asks"]))]:
            st["asks"].append({"id": k, "season": _season(s)})
            _popup(s, f"ask:{k}", f"{old[k]['name']} wants to stay", f"{old[k]['name']} has just retired and does not want to leave hockey, or you. He could teach one of your young players, or scout for you.", "good")
    _lessons(s, st)


# ------------------------------------------------------------------ rival GMs (called by gm_career._new_gm)
def new_gm(s: Any, tid: str, rng: random.Random) -> Optional[str]:
    """A club that needs a GM sometimes hires a man who played. Returns his name."""
    st = state(s)
    t = _teams(s).get(tid)
    st["gms"].pop(tid, None)
    if t is not None:
        t._gm_bond = 0.0
    if rng.random() > 0.45:
        return None
    careers, old = _careers(s), _retired(s)
    busy = set(st["gms"].values()) | set(st["tutors"]) | set(st["scouts"]) | {a["id"] for a in st["asks"]} | set(_benches(s))
    pool = sorted(k for k, a in old.items() if k not in busy and int(a.get("games_played") or 0) >= 600 and 0 < int((careers.get(k) or {}).get("retired_season") or 0) < _season(s))
    if not pool:
        return None
    pid = rng.choices(pool, [1.0 + _teach(s, old[k]) * 2 + (2.0 if old[k].get("final_team") == getattr(t, "name", None) else 0.0) for k in pool])[0]
    b = bond(s, pid, careers)
    st["gms"][tid] = pid
    t._gm_bond = float(b["v"])
    name, club = str(old[pid]["name"]), str(getattr(t, "name", "") or "")
    if b["gp"] >= 20:
        _popup(s, f"gm:{tid}:{_season(s)}", f"{name} now runs the {club}", f"{b['why']}. " + ("He likes you, so deals with him are a little easier." if b["v"] >= 15 else "He has not forgotten, so he will want more from you in a trade." if b["v"] <= -15 else "He will treat you like anyone else."),
               "good" if b["v"] >= 15 else "warning")
    return name


def _benches(s: Any) -> Dict[str, Tuple[str, str]]:
    """Former players behind a bench: id -> (job, team id)."""
    out: Dict[str, Tuple[str, str]] = {}
    label = {"head": "Head coach", "pp": "Assistant coach", "pk": "Assistant coach", "gk": "Goalie coach"}
    for tid, club in ((getattr(s, "coaching", None) or {}).get("clubs") or {}).items():
        for seat, c in club.items():
            if seat in label and isinstance(c, dict) and c.get("former_player"):
                out[str(c["former_player"])] = (label[seat], str(tid))
    return out


# ------------------------------------------------------------------ the desk
def _face(pid: str, a: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": pid, "name": str(a.get("name") or ""), "pos": str(a.get("position") or ""), "age": int(a.get("age") or 0),
            "face": {k: a[k] for k in ("headshot_id", "face_variant", "avatar_seed", "nhl_player_id", "nhl_headshot_url", "portrait_url") if a.get(k)}}


def _teach_word(v: float) -> str:
    return "Great teacher" if v >= 0.75 else "Good teacher" if v >= 0.5 else "Has to learn to teach"


def payload(s: Any) -> Dict[str, Any]:
    from services.trade_trees import _face as photo

    st, old, careers, ce, T = state(s), _retired(s), _careers(s), _ce(), _teams(s)
    kids = _kids(s)
    taken = {x["kid"] for x in st["tutors"].values()}

    def card(pid: str) -> Dict[str, Any]:
        a, t = old[pid], _teach(s, old[pid])
        gp = int(a.get("games_played") or 0)
        b = bond(s, pid, careers)
        return {**_face(pid, a), "line": f"{int(a.get('goalie_wins') or 0)} wins in {gp} games" if _group(a.get("position")) == "G" else f"{int(a.get('points') or 0)} points in {gp} games",
                "bond": b["v"], "why": b["why"], "you": b["gp"], "teach": _teach_word(t), "gain": f"{round(2 * _gain(t)) / 2:g}", "group": _group(a.get("position")), "retired": int((careers.get(pid) or {}).get("retired_season") or 0) + 1}

    pupils = sorted(({"id": k, "name": ce._player_name(p), "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)), "group": _group(ce._player_pos(p))} for k, p in kids.items() if k not in taken and _can_learn(p)), key=lambda x: -x["ovr"])
    tutors = []
    for pid, x in st["tutors"].items():
        if pid not in old:
            continue
        p = kids.get(x.get("kid") or "")
        tutors.append({**card(pid), "kid": {"id": x["kid"], "name": ce._player_name(p), "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)), "start": x["start"], "given": int(x.get("given") or 0), "done": not _can_learn(p), "face": photo(p)} if p is not None else None, "last": x.get("last") or ""})
    jobs = {pid: ("General manager", tid) for tid, pid in st["gms"].items()} | _benches(s)
    world = [{**card(pid), "job": job, "club": str(getattr(T.get(tid), "name", "")), "mine": tid == _uid(s)} for pid, (job, tid) in jobs.items() if pid in old]
    world.sort(key=lambda r: (r["job"] != "General manager", -abs(r["bond"])))
    me = T.get(_uid(s))
    soon = []
    for p in getattr(me, "roster", None) or []:
        if ce._player_age(p) >= 33:
            b = bond(s, str(p.id), careers, end=False)
            soon.append({"id": str(p.id), "name": ce._player_name(p), "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)), "face": photo(p), "bond": b["v"], "why": b["why"], "you": b["gp"]})
    try:
        from services.front_office import state as office

        staff = {r: office(s)["staff"][r]["name"] for r in SCOUT_ROLES}
    except Exception:
        staff = {}
    return {"asks": [card(a["id"]) for a in st["asks"] if a["id"] in old], "tutors": tutors, "scouts": [{**card(k), "job": SCOUT_ROLES[r]} for k, r in st["scouts"].items() if k in old and staff.get(r) == old[k]["name"]],
            "world": world, "soon": sorted(soon, key=lambda x: (-x["age"], x["name"]))[:6], "kids": pupils, "full": len(st["tutors"]) >= TUTORS, "staff": staff}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, old, do, pid = state(s), _retired(s), str(body.get("do") or ""), str(body.get("id") or "")
    if pid not in old:
        raise ValueError("He is not available any more.")
    name, asked = str(old[pid]["name"]), any(a["id"] == pid for a in st["asks"])
    done = lambda: st.__setitem__("asks", [a for a in st["asks"] if a["id"] != pid])  # noqa: E731
    if do == "teach":
        if not asked and pid not in st["tutors"]:
            raise ValueError(f"{name} is not looking for a job with you.")
        if pid not in st["tutors"] and len(st["tutors"]) >= TUTORS:
            raise ValueError(f"You already have {TUTORS} teachers. Let one go first.")
        kid = _kids(s).get(str(body.get("kid") or ""))
        if kid is None or _group(_ce()._player_pos(kid)) != _group(old[pid].get("position")):
            raise ValueError("Pick a young player who plays the same position.")
        if not _can_learn(kid):
            raise ValueError(f"{_ce()._player_name(kid)} has nothing left to learn.")
        if any(x.get("kid") == str(kid.id) for k, x in st["tutors"].items() if k != pid):
            raise ValueError(f"{_ce()._player_name(kid)} already has a teacher.")
        st["tutors"][pid] = {"kid": str(kid.id), "name": _ce()._player_name(kid), "start": round(_ce()._player_ovr(kid)), "since": _season(s), "at": (_season(s), int(getattr(s, "calendar_cursor", 0) or 0))}
        done()
        return {"ok": True, "message": f"{name} now teaches {_ce()._player_name(kid)}."}
    if do == "scout":
        role = str(body.get("role") or "")
        if not asked or role not in SCOUT_ROLES:
            raise ValueError(f"{name} is not looking for that job.")
        from services.front_office import state as office

        o = office(s)
        gone = o["staff"][role]["name"]
        eye = random.Random(f"{getattr(s, 'session_id', '')}|eye|{pid}").random()
        o["staff"][role] = {"name": name, "role": role, "sharp": round(0.45 + 0.4 * eye, 2), "style": f"Played {int(old[pid].get('games_played') or 0)} NHL games", "before": [0, 0], "right": 0, "wrong": 0, "since": _season(s)}
        if (o.get("offer") or {}).get("role") == role:
            o["offer"] = None
        st["scouts"][pid] = role
        done()
        return {"ok": True, "message": f"{name} takes over from {gone}."}
    if do in ("no", "stop"):
        if do == "stop":
            st["tutors"].pop(pid, None)
        else:
            done()
        st["no"].append(pid)
        return {"ok": True, "message": f"You thanked {name} and said goodbye."}
    raise ValueError("Unknown choice.")
