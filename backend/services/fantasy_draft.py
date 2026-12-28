"""Fantasy draft: every player under contract goes into one pool and the 32 clubs draft from nothing.

An optional way to start a franchise (``fantasy_draft`` on the start request). Contracts travel with the
players and the cap is real, so a star on a rookie deal is worth more than the same star at $13M. Draft
picks, prospects' rights and the ECHL stay where they are.

23 rounds, snake order, drawn by lot. Rosters are not touched until the last pick: the picks live in
``session.fantasy_draft`` and ``_finish`` hands the clubs their players in one go, shares out the
minor-leaguers, and rebuilds everything that was worked out from the old rosters.
"""
from __future__ import annotations

import logging
import random
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

ROUNDS = 23
LIMIT = {"F": 13, "D": 8, "G": 2}
MIN_C, MAX_C = 4, 6
CHEAP = 0.95                                        # $M kept back for every seat still empty
REPLACE = {"C": 81.0, "W": 79.3, "D": 81.5, "G": 79.5}   # the last regular at the position
PLANS = {"now": "Win now", "balanced": "Balanced", "young": "Build with youth"}


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _abbr(t: Any) -> str:
    return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or "")


def _name(t: Any) -> str:
    return str(getattr(t, "full_name", None) or f"{getattr(t, 'city', '')} {getattr(t, 'name', '')}").strip()


def _pid(p: Any) -> str:
    return str(getattr(p, "id", None) or getattr(p, "player_id", "") or "")


def _group(pos: str) -> str:
    return "G" if pos == "G" else "D" if pos in ("D", "LD", "RD") else "F"


def _seat(pos: str) -> str:
    return "C" if pos == "C" else "G" if pos == "G" else "D" if _group(pos) == "D" else "W"


# ------------------------------------------------------------------ open
def pending(s: Any) -> bool:
    st = getattr(s, "fantasy_draft", None)
    return isinstance(st, dict) and st.get("status") in ("open", "results")


def begin(s: Any) -> Dict[str, Any]:
    from services import contract_economy as ce
    from services.franchise_sim import _pos_str

    league = getattr(s.sim, "league", None)
    pool: Dict[str, Dict[str, Any]] = {}
    farm: Dict[str, int] = {}
    for tid, t in _teams(s).items():
        farm[tid] = len(list(getattr(t, "ahl_roster", None) or []))
        for attr in ("roster", "ahl_roster"):
            for p in list(getattr(t, attr, None) or []):
                if getattr(p, "retired", False) or not _pid(p):
                    continue
                left = ce.contract_years_left(p, t, league)
                pool[_pid(p)] = {
                    "id": _pid(p), "name": str(getattr(p, "name", "") or ""), "pos": _pos_str(p), "age": int(ce._player_age(p) or 0),
                    "ovr": round(float(ce._player_ovr(p) or 0.0), 1), "pot": round(float(ce._player_potential99(p) or 0.0), 1),
                    "hit": round(float(ce.player_cap_hit_millions(p) or 0.0), 2), "years": int((left or (0,))[0] or 0) if isinstance(left, tuple) else int(left or 0),
                    "was": _abbr(t)}
    rng = random.Random(f"{getattr(s, 'session_id', '')}|fantasy")
    order = list(_teams(s))
    rng.shuffle(order)
    snap = ce.get_team_cap_snapshot_full(_teams(s)[_uid(s)], league, s.sim, season_year=int(s.season_calendar_year))
    plans = {tid: rng.choices(list(PLANS), weights=(35, 40, 25))[0] for tid in order}
    s.fantasy_draft = {
        "status": "open", "started": False, "order": order, "at": 0, "pool": pool, "farm": farm, "cap": float(snap["upper_limit_m"]),
        "clubs": {tid: [] for tid in order}, "plans": plans, "log": [], "salt": rng.randrange(1 << 30), "seen": 0}
    return s.fantasy_draft


# ------------------------------------------------------------------ whose turn, and what a club may take
def _on_clock(st: Dict[str, Any]) -> Optional[str]:
    n = len(st["order"])
    if st["at"] >= n * ROUNDS:
        return None
    rnd, i = divmod(st["at"], n)
    return st["order"][i if rnd % 2 == 0 else n - 1 - i]


def _next_turn(st: Dict[str, Any], tid: str) -> int:
    """Picks until this club is up again (0 = now)."""
    n = len(st["order"])
    slot = st["order"].index(tid)
    for k in range(st["at"], n * ROUNDS):
        rnd, i = divmod(k, n)
        if (i if rnd % 2 == 0 else n - 1 - i) == slot:
            return k - st["at"]
    return -1


def _books(st: Dict[str, Any], tid: str) -> Dict[str, Any]:
    rows = [st["log"][i] for i in st["clubs"][tid]]
    c = {"F": 0, "D": 0, "G": 0, "C": 0}
    for r in rows:
        c[_group(r["pos"])] += 1
        c["C"] += r["pos"] == "C"
    return {**c, "n": len(rows), "pay": round(sum(r["hit"] for r in rows), 2), "left": ROUNDS - len(rows)}


def _refuse(st: Dict[str, Any], b: Dict[str, Any], r: Dict[str, Any]) -> str:
    """Why this club cannot take this player, or ''."""
    g = _group(r["pos"])
    room = st["cap"] - b["pay"] - (b["left"] - 1) * CHEAP
    if r["hit"] > room + 1e-6:
        return f"He costs ${r['hit']:.1f}M and you can spend ${max(0.0, room):.1f}M on this pick."
    if b[g] >= LIMIT[g] + 1:
        return {"F": "You have enough forwards.", "D": "You have enough defencemen.", "G": "You have three goalies already."}[g]
    need = max(0, 2 - b["G"]) + max(0, 6 - b["D"]) + max(0, 12 - b["F"])
    fills = (g == "G" and b["G"] < 2) or (g == "D" and b["D"] < 6) or (g == "F" and b["F"] < 12)
    if not fills and need >= b["left"]:
        want = [w for w, short in (("a goalie", b["G"] < 2), ("defencemen", b["D"] < 6), ("forwards", b["F"] < 12)) if short]
        return f"Your last picks must fill the lineup: you still need {' and '.join(want)}."
    return ""


def _score(st: Dict[str, Any], tid: str, b: Dict[str, Any], r: Dict[str, Any], plan: str) -> float:
    """How much a sensible club wants him with this pick."""
    seat = _seat(r["pos"])
    over = r["ovr"] - REPLACE[seat]
    v = (over ** 1.36 if over > 0 else over * 1.3) + 20.0
    room = max(0.0, r["pot"] - r["ovr"])
    if r["age"] <= 24:
        v += room * {"now": 0.2, "balanced": 0.4, "young": 0.52}[plan]
    if r["age"] >= 31:
        v -= (r["age"] - 30) * {"now": 0.3, "balanced": 0.6, "young": 1.1}[plan]
    elif r["age"] <= 26:
        v += {"now": 0.0, "balanced": 0.8, "young": 2.0}[plan]
    # A dollar costs more when the seats left are many and the money is short.
    per_seat = (st["cap"] - b["pay"]) / max(1, b["left"])
    v -= max(0.0, r["hit"] - 1.0) * min(1.9, 0.55 * (4.5 / max(1.5, per_seat)))
    if per_seat > 4.7 and b["n"] >= 4:               # money that is not spent buys nothing (and there is a salary floor)
        v += min(r["hit"], per_seat) * min(1.6, 0.3 * (per_seat - 4.5))
    if seat == "G":
        v = v * 0.8 if b["G"] == 0 else v - 11.0 + 0.5 * b["n"]
    elif seat == "C" and b["C"] >= 3:
        v -= 2.5 * (b["C"] - 2)
    elif seat == "D" and b["D"] >= 4:
        v -= 1.6 * (b["D"] - 3)
    elif seat == "W" and b["F"] - b["C"] >= 6:
        v -= 1.4 * (b["F"] - b["C"] - 5)
    return v + _taste(st["salt"], tid, r["id"])


@lru_cache(maxsize=65536)
def _taste(salt: int, tid: str, pid: str) -> float:
    return random.Random(f"{salt}|{tid}|{pid}").gauss(0.0, 1.6)


def _choose(st: Dict[str, Any], tid: str, plan: Optional[str] = None) -> Dict[str, Any]:
    b = _books(st, tid)
    plan = plan or st["plans"][tid]
    wings_full = b["F"] - b["C"] >= LIMIT["F"] - MIN_C
    best: Tuple[float, Optional[Dict[str, Any]]] = (-1e9, None)
    spare: Tuple[float, Optional[Dict[str, Any]]] = (-1e9, None)
    for r in st["pool"].values():
        g = _group(r["pos"])
        if _refuse(st, b, r):
            continue
        v = _score(st, tid, b, r, plan)
        if b[g] >= LIMIT[g] or (r["pos"] == "C" and b["C"] >= MAX_C) or (g == "F" and r["pos"] != "C" and wings_full):
            if v > spare[0]:
                spare = (v, r)
        elif v > best[0]:
            best = (v, r)
    row = best[1] or spare[1]
    if row is None:                                  # nobody affordable is left: the cheapest body
        row = min(st["pool"].values(), key=lambda r: (r["hit"], -r["ovr"]))
    return row


def _take(st: Dict[str, Any], tid: str, r: Dict[str, Any]) -> None:
    st["pool"].pop(r["id"])
    st["clubs"][tid].append(len(st["log"]))
    st["log"].append({**r, "team_id": tid, "pick": st["at"] + 1, "round": st["at"] // len(st["order"]) + 1})
    st["at"] += 1


def _run(s: Any, st: Dict[str, Any], *, everyone: bool = False) -> None:
    """CPU clubs pick until the user is up (or to the end)."""
    uid = _uid(s)
    while True:
        tid = _on_clock(st)
        if tid is None:
            _finish(s, st)
            return
        if tid == uid and not everyone:
            return
        _take(st, tid, _choose(st, tid, "balanced" if tid == uid else None))


# ------------------------------------------------------------------ the last pick is in
def _finish(s: Any, st: Dict[str, Any]) -> None:
    from services import contract_economy as ce, franchise_sim as fs

    teams = _teams(s)
    league = s.sim.league
    men = {_pid(p): p for t in teams.values() for a in ("roster", "ahl_roster") for p in list(getattr(t, a, None) or [])}
    clubs = {tid: [men[st["log"][i]["id"]] for i in st["clubs"][tid]] for tid in teams}
    # Minor-leaguers: best man left to the club with the emptiest farm at his position.
    farms: Dict[str, List[Any]] = {tid: [] for tid in teams}
    count = {tid: {"F": 0, "D": 0, "G": 0} for tid in teams}
    rest = sorted(st["pool"].values(), key=lambda r: -(r["ovr"] + 0.35 * max(0.0, r["pot"] - r["ovr"]) * (r["age"] <= 24)))
    order = list(reversed(st["order"]))
    for r in rest:
        g = _group(r["pos"])
        tid = min(order, key=lambda t: (count[t][g], len(farms[t])))
        farms[tid].append(men[r["id"]])
        count[tid][g] += 1
        order.remove(tid)
        order.append(tid)
    moved = 0
    for tid, t in teams.items():
        retired = [p for p in list(getattr(t, "roster", None) or []) if getattr(p, "retired", False)]
        t.roster, t.ahl_roster = clubs[tid] + retired, farms[tid]
        for p in clubs[tid] + farms[tid]:
            ctx = getattr(p, "context", None)
            old = str(getattr(ctx, "current_team_id", "") or "")
            moved += old != tid
            if ctx is not None:
                ctx.current_team_id = type(ctx.current_team_id)(tid) if isinstance(getattr(ctx, "current_team_id", None), (int, str)) else tid
            for a in ("team_id", "current_team_id"):
                if hasattr(p, a):
                    setattr(p, a, tid)
            for a in ("captaincy", "is_captain", "is_alternate"):
                if getattr(p, a, None):
                    setattr(p, a, None if a == "captaincy" else False)
    st["pool"] = {}
    st["status"], st["moved"] = "results", moved
    _rebuild(s, st, ce, fs, league)


def _rebuild(s: Any, st: Dict[str, Any], ce: Any, fs: Any, league: Any) -> None:
    """Everything the start of a franchise worked out from the old rosters."""
    sy = int(s.season_calendar_year)
    uid = _uid(s)
    teams = list(_teams(s).values())

    def step(name: str, fn: Any) -> None:
        try:
            fn()
        except Exception:
            _log.exception("fantasy draft: %s failed", name)

    def caps() -> None:
        from services.real_nhl_roster_importer import enforce_opening_night_cap_compliance

        for t in teams:
            if getattr(t, "ltir_pool_m", None):      # allowances the real opening-day rosters needed
                t.ltir_pool_m = 0.0
        enforce_opening_night_cap_compliance(league, sy)
        for t in teams:
            ce.sync_team_cap_fields(t, league)

    def strengths() -> None:
        for t in teams:
            t.expected_points = None
        s.sim._preseason_line_synergy_refresh(teams, s.sim.rng)
        fs._cpu_choose_deployment_styles(s.sim, teams, uid)
        s.strength_map = s.sim._build_strength_map(teams)
        from app.sim_engine.league.awards import assign_team_season_expectations

        assign_team_season_expectations(teams, s.strength_map, games=int(getattr(s, "games_per_team_schedule", 84) or 84))

    def letters() -> None:
        from services.legacy_hall import ensure_legacy, reconcile_captaincy

        ensure_legacy(s)["captaincy"] = {}
        reconcile_captaincy(s, season=sy, appoint_cpu=True)

    def sweaters() -> None:
        from services import sweater_numbers as sn

        for t in teams:
            sn.ensure_team_numbers(s, t)

    def chemistry() -> None:
        from app.sim_engine.systems.chemistry import materialize_roster_chemistry_profiles

        for t in teams:
            materialize_roster_chemistry_profiles(t)

    step("cap", caps)
    step("goalies", lambda: fs._open_with_two_goalies(s, league))
    step("strength", strengths)
    step("captains", letters)
    step("numbers", sweaters)
    step("chemistry", chemistry)
    if hasattr(s, "gm_job"):
        del s.gm_job                                 # the owner's goal was set for another roster
    for a in ("_org_watch", "_org_watch_names"):
        if hasattr(s, a):
            delattr(s, a)
    s.lines = {} if isinstance(getattr(s, "lines", None), dict) else getattr(s, "lines", None)
    s._roster_revision = int(getattr(s, "_roster_revision", 0) or 0) + 1
    step("caches", lambda: fs.invalidate_session_payload_caches(s, "fantasy_draft"))


# ------------------------------------------------------------------ requests
def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = getattr(s, "fantasy_draft", None)
    if not pending(s):
        raise ValueError("There is no draft running.")
    do = str(body.get("do") or "")
    if do == "close":
        if st["status"] != "results":
            raise ValueError("Finish the draft first.")
        st["status"] = "done"
        st["log"] = [{k: r[k] for k in ("id", "name", "pos", "team_id", "pick", "round", "was")} for r in st["log"]]
        return payload(s)
    if st["status"] != "open":
        raise ValueError("The draft is over.")
    st["seen"] = st["at"]
    if do == "start":
        st["started"] = True
        _run(s, st)
    elif do in ("pick", "auto"):
        if _on_clock(st) != _uid(s):
            raise ValueError("It is not your turn.")
        if do == "auto":
            row = _choose(st, _uid(s), "balanced")
        else:
            row = st["pool"].get(str(body.get("player_id") or ""))
            if row is None:
                raise ValueError("He is already gone.")
            no = _refuse(st, _books(st, _uid(s)), row)
            if no:
                raise ValueError(no)
        _take(st, _uid(s), row)
        _run(s, st)
    elif do == "auto_all":
        st["started"] = True
        _run(s, st, everyone=True)
    else:
        raise ValueError("Unknown request.")
    return payload(s)


def _grade(st: Dict[str, Any], tid: str) -> float:
    rows = [st["log"][i] for i in st["clubs"][tid]]
    f = sorted((r["ovr"] for r in rows if _group(r["pos"]) == "F"), reverse=True)[:12]
    d = sorted((r["ovr"] for r in rows if _group(r["pos"]) == "D"), reverse=True)[:6]
    g = max([r["ovr"] for r in rows if r["pos"] == "G"] or [60.0])
    return round((sum(f) / max(1, len(f))) * 0.5 + (sum(d) / max(1, len(d))) * 0.3 + g * 0.2, 1)


def payload(s: Any) -> Dict[str, Any]:
    st = getattr(s, "fantasy_draft", None)
    if not pending(s):
        return {"open": False}
    uid = _uid(s)
    teams = _teams(s)
    n = len(st["order"])
    b = _books(st, uid)
    tag = lambda tid: {"team_id": tid, "abbr": _abbr(teams[tid]), "club": _name(teams[tid]), "mine": tid == uid}  # noqa: E731
    mine = [st["log"][i] for i in st["clubs"][uid]]
    men = {_pid(p): p for t in teams.values() for a in ("roster", "ahl_roster") for p in list(getattr(t, a, None) or [])}
    from services.trade_trees import _face
    out: Dict[str, Any] = {
        "open": True, "status": st["status"], "started": st["started"], "rounds": ROUNDS, "clubs": n, "slot": st["order"].index(uid) + 1,
        "pick": st["at"] + 1, "round": min(ROUNDS, st["at"] // n + 1), "me": {**tag(uid), **b, "cap": st["cap"], "picks": mine, "limit": LIMIT}}
    if st["status"] == "results":
        rows = sorted(({**tag(tid), "score": _grade(st, tid), "plan": PLANS[st["plans"][tid]] if tid != uid else "You",
                        "pay": _books(st, tid)["pay"],
                        "best": [{**{k: r[k] for k in ("id", "name", "pos", "ovr", "age")}, "face": _face(men.get(r["id"]))} for r in sorted((st["log"][i] for i in st["clubs"][tid]), key=lambda r: -r["ovr"])[:3]]}
                       for tid in st["order"]), key=lambda r: -r["score"])
        for i, r in enumerate(rows):
            r["rank"] = i + 1
        out.update({"table": rows, "first": [{**r, "abbr": _abbr(teams[r["team_id"]])} for r in st["log"][:5]]})
        return out
    board = sorted(st["pool"].values(), key=lambda r: -r["ovr"])
    keep: List[Dict[str, Any]] = []
    seen = {"F": 0, "D": 0, "G": 0}
    for r in board:                                  # deep enough at every position to finish a roster
        g = _group(r["pos"])
        if seen[g] < {"F": 220, "D": 130, "G": 50}[g]:
            seen[g] += 1
            keep.append(r)
    cheap = [r for r in board if r["hit"] <= 1.2][:60]
    have = {r["id"] for r in keep}
    keep += [r for r in cheap if r["id"] not in have]
    turn = _on_clock(st) == uid
    tips: List[str] = []
    if st["started"] and turn:
        trial = dict(st, pool=dict(st["pool"]))
        for _ in range(3):
            r = _choose(trial, uid, "balanced")
            tips.append(r["id"])
            trial["pool"].pop(r["id"], None)
    out.update({
        "turn": turn and st["started"], "wait": _next_turn(st, uid), "tips": tips,
        "room": round(max(0.0, st["cap"] - b["pay"] - (b["left"] - 1) * CHEAP), 1),
        "board": [{**r, "face": _face(men.get(r["id"])), "no": _refuse(st, b, r) if st["started"] else ""} for r in keep],
        "since": [{**r, "abbr": _abbr(teams[r["team_id"]]), "mine": r["team_id"] == uid} for r in st["log"][st["seen"]:]][-(2 * n):],
        "next": [tag(tid) for tid in (_peek(st, k) for k in range(8)) if tid]})
    return out


def _peek(st: Dict[str, Any], k: int) -> Optional[str]:
    return _on_clock({**st, "at": st["at"] + k})
