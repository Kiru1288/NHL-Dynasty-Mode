"""Run a brand-new club: the 33rd team, built by you from the players the others leave open.

Two ways in, one draft room:
  start    a new franchise as an expansion team (FranchiseStartBody.new_club)
  summer   the Board of Governors adds a club during your career and its owner calls you

league_governance.run_pending_expansion always fills a new club by itself, so every later step
works on a normal league. When you are that club's GM, this file hands the picks back and
lets you make them: one player from every club, from the lists they really left open.

State: ``session.expansion_club`` {"status": open|results|done, "team_id", "clubs": [...], "cap", "floor", ...}.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from services.fantasy_draft import _abbr, _group, _name, _pid, _teams, _uid

_log = logging.getLogger(__name__)

NEED = {"F": 14, "D": 9, "G": 3}
FLOOR_SHARE = 0.60
LOOKS = [
    {"id": "gold", "name": "Black and gold", "colors": {"primary": "#14141A", "secondary": "#F2B632", "accent": "#C9D1D9", "neutral": "#FFFFFF"}},
    {"id": "ice", "name": "Navy and ice", "colors": {"primary": "#0B2240", "secondary": "#8FD6F2", "accent": "#D7263D", "neutral": "#FFFFFF"}},
    {"id": "red", "name": "Red and white", "colors": {"primary": "#B5121B", "secondary": "#FFFFFF", "accent": "#15112B", "neutral": "#FFFFFF"}},
    {"id": "green", "name": "Green and cream", "colors": {"primary": "#0E4D35", "secondary": "#F3E9CF", "accent": "#C99A2E", "neutral": "#FFFFFF"}},
    {"id": "purple", "name": "Purple and silver", "colors": {"primary": "#3D1F78", "secondary": "#C8CDD6", "accent": "#F2B632", "neutral": "#FFFFFF"}},
    {"id": "orange", "name": "Orange and navy", "colors": {"primary": "#E8590C", "secondary": "#0B2240", "accent": "#FFFFFF", "neutral": "#FFFFFF"}},
    {"id": "teal", "name": "Teal and black", "colors": {"primary": "#007C89", "secondary": "#111318", "accent": "#F28C28", "neutral": "#FFFFFF"}},
    {"id": "blue", "name": "Blue and yellow", "colors": {"primary": "#1642B8", "secondary": "#FFD23F", "accent": "#FFFFFF", "neutral": "#FFFFFF"}},
]
SYMBOLS = {"Aviators": "wings", "Outlaws": "star", "Comets": "stars3", "Mammoths": "peak", "Wolves": "wolf", "Ironmen": "anchor", "Thunder": "bolt", "Blizzard": "peak",
           "Mustangs": "flame", "Nordiques": "maple", "Whalers": "wave", "Monarchs": "crown", "Pioneers": "peak", "Express": "bolt", "Storm": "bolt", "Huskies": "wolf"}


def options() -> Dict[str, Any]:
    from services.league_governance import CANDIDATE_MARKETS, EXPANSION_NICKNAMES

    size = {"large": "Big market", "medium": "Medium market", "small": "Small market"}
    return {"cities": [{"abbr": m["abbr"], "city": m["city"], "conference": m["conference"], "size": size[m["tier"]]} for m in CANDIDATE_MARKETS],
            "nicknames": [{"name": n, "symbol": SYMBOLS.get(n, "star")} for n in EXPANSION_NICKNAMES], "looks": LOOKS}


# ------------------------------------------------------------------ the club joins
def add_at_start(sim: Any, season_year: int, want: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Called while a new franchise is built, before the schedule exists. Returns (team id, governance)."""
    from services import league_governance as gov

    market = next((m for m in gov.CANDIDATE_MARKETS if m["abbr"] == str(want.get("abbr") or "").upper()), None)
    if market is None:
        raise ValueError("Pick a city for the new club.")
    nick = " ".join(str(want.get("nickname") or "").split())[:20]
    if not nick or not all(c.isalnum() or c in " .'&-" for c in nick):
        raise ValueError("Give the club a name: letters, numbers and spaces.")
    league = sim.league
    ids = [str(getattr(t, "team_id", "")) for t in league.teams]
    if any(_abbr(t).upper() == market["abbr"] for t in league.teams):
        raise ValueError(f"{market['city']} already has a club.")
    shim = SimpleNamespace(sim=sim, user_team_id="", season_calendar_year=int(season_year) - 1, session_id="new", team_by_id=dict(zip(ids, league.teams)),
                           storylines=[], notifications=[], timeline=[], player_season_stats={})
    g = gov.ensure_governance(shim)
    g["used_markets"].append(market["abbr"])
    g["expansion"]["pending"] = [{"cities": [{**market, "nickname": nick}], "fee_b": 0.0, "start_season": int(season_year), "approved_season": int(season_year) - 1}]
    joined = gov.run_pending_expansion(shim, int(season_year))
    if not joined:
        raise ValueError("The new club could not be created.")
    return joined[0]["team_id"], g


def offer_desk(s: Any, joined: List[Dict[str, Any]]) -> None:
    """A club that just joined needs a GM, and its owner calls you."""
    from services import gm_career as gc

    if not joined:
        return
    st = gc.ensure(s)
    row = max(joined, key=lambda j: int(j.get("players") or 0))
    tid = str(row["team_id"])
    rep = gc.reputation(s)
    card = {**gc._club_card(s, tid), "years": 4, "start_trust": 65, "ask": "Win over a new city. The first goal fits the team you pick", "expansion": True}
    if st["status"] == "fired":
        st["offers"] = [card] + st["offers"]
    elif rep >= 20:
        st["call"] = {"season": gc._season(s), "offer": card, "stage": ["board_of_governors", "salary_cap", "development_report", "draft_lottery"]}
    else:
        return
    club = f"{row.get('city')} {row.get('name')}"
    gc._popup(s, f"expansion{tid}", f"{club} want you as their first GM",
              "You would pick the whole team yourself: one player from every other club. The offer stands until the draft lottery is over.", "See the offer", "success")


# ------------------------------------------------------------------ open the room
def pending(s: Any) -> bool:
    st = getattr(s, "expansion_club", None)
    return isinstance(st, dict) and st.get("status") in ("open", "results")


def _row(p: Any, t: Any, league: Any) -> Dict[str, Any]:
    from services import contract_economy as ce
    from services.franchise_sim import _pos_str

    left = ce.contract_years_left(p, t, league)
    left = left[0] if isinstance(left, tuple) else left
    return {"id": _pid(p), "name": str(getattr(p, "name", "") or ce._player_name(p)), "pos": _pos_str(p), "age": int(ce._player_age(p) or 0),
            "ovr": round(float(ce._player_ovr(p) or 0.0), 1), "pot": round(float(ce._player_potential99(p) or 0.0), 1),
            "hit": round(float(ce.player_cap_hit_millions(p) or 0.0), 2), "years": int(left or 0)}


def _value(r: Dict[str, Any]) -> float:
    """What a sensible new club thinks of him."""
    v = r["ovr"] - max(0, r["age"] - 30) * 1.4
    if r["age"] <= 25:
        v += 0.35 * max(0.0, r["pot"] - r["ovr"]) + 1.0
    return v - max(0.0, r["hit"] - max(0.9, (r["ovr"] - 72.0) * 0.42)) * 1.3


def _history(s: Any, tid: str) -> Optional[Dict[str, Any]]:
    from services import league_governance as gov

    ab = _abbr(_teams(s)[tid])
    return next((d for d in reversed((gov.ensure_governance(s)["expansion"].get("drafts") or [])) if any(p["team"] == ab for p in d["picks"])), None)


def begin(s: Any, *, start: bool, look: str = "") -> Dict[str, Any]:
    """The club's automatic picks become open choices again. Nobody moves until you finish."""
    from services import contract_economy as ce, league_governance as gov

    tid = _uid(s)
    teams = _teams(s)
    me = teams[tid]
    league = s.sim.league
    if start:
        _dress(s, tid, look)
        try:                                                  # clubs name their captains first: nobody leaves his captain open
            from services.legacy_hall import reconcile_captaincy

            reconcile_captaincy(s, season=int(s.season_calendar_year), appoint_cpu=True)
        except Exception:
            _log.exception("captains were not named")
    past = _history(s, tid) or {"picks": [], "side_deals": []}
    auto = {p["player_id"]: p["from_team_id"] for p in past["picks"] if p["team"] == _abbr(me)}
    others = {p["player_id"] for p in past["picks"] if p["team"] != _abbr(me)}
    mine = {_pid(p): p for a in ("roster", "ahl_roster") for p in list(getattr(me, a, None) or [])}
    joined = {str(j.get("team_id")) for j in gov.ensure_governance(s)["expansion"].get("joined") or [] if int(j.get("season") or 0) == int(gov.ensure_governance(s)["expansion"]["joined"][-1]["season"])}
    clubs: List[Dict[str, Any]] = []
    used_picks: set = set()
    for cid, t in teams.items():
        if cid == tid or cid in joined:
            continue
        back = [mine[pid] for pid, src in auto.items() if src == cid and pid in mine]
        org = SimpleNamespace(roster=list(getattr(t, "roster", None) or []) + back, ahl_roster=list(getattr(t, "ahl_roster", None) or []), team_id=cid)
        scheme, keep = gov.cpu_protection(org, s)
        men = [p for p in org.roster + org.ahl_roster if gov._has_contract(p) and not getattr(p, "retired", False) and _pid(p) not in others]
        rows = sorted((_row(p, t, league) for p in men if _pid(p) not in keep), key=lambda r: -_value(r))
        if not rows:
            continue
        stars = sorted((_row(p, t, league) for p in men if _pid(p) in keep and not gov._exempt_young_pro(p)), key=lambda r: -r["ovr"])
        clubs.append({"team_id": cid, "abbr": _abbr(t), "club": _name(t), "rows": rows[:14], "safe": [{k: r[k] for k in ("id", "name", "pos", "ovr")} for r in stars],
                      "offer": _offer(s, league, cid, t, rows, used_picks), "took": None, "deal": False})
    snap = ce.get_team_cap_snapshot_full(me, league, s.sim, season_year=int(s.season_calendar_year))
    cap = float(snap["upper_limit_m"])
    # Picks other clubs already paid the computer GM go back: you make your own deals.
    from app.sim_engine.trades.trade_pick_registry import transfer_pick

    for d in [d for d in past["side_deals"] if d["to_team_id"] == tid]:
        try:
            transfer_pick(league, d["pick_id"], d["from_team_id"])
            past["side_deals"].remove(d)
        except Exception:
            _log.debug("side deal could not be undone", exc_info=True)
    clubs.sort(key=lambda c: c["club"])
    s.expansion_club = {"status": "open", "mode": "start" if start else "summer", "team_id": tid, "clubs": clubs, "auto": auto, "cap": cap, "floor": round(cap * FLOOR_SHARE, 1)}
    return s.expansion_club


def _dress(s: Any, tid: str, look: str) -> None:
    """Colours and a crest, so the club has a face from the first screen."""
    try:
        from services import legacy_hall as lh

        lg = lh.ensure_legacy(s)
        fr = lg["franchises"][tid]
        ident = fr["identity_versions"][-1]["identity"]
        colors = next((x["colors"] for x in LOOKS if x["id"] == look), LOOKS[0]["colors"])
        fresh = {**ident, "colors": dict(colors), "use_custom_crest": True, "crest": crest(colors, SYMBOLS.get(ident["nickname"], "star")),
                 "uniforms": {"home": lh.default_uniform("home", colors), "away": lh.default_uniform("away", colors), "alternate": None},
                 "arena": lh.default_arena(colors, f"{ident['city'] or ident['nickname']} Arena")}
        clean, errs = lh.validate_identity(fresh)
        if errs:
            raise ValueError("; ".join(errs))
        fr["identity_versions"][-1]["identity"] = clean
        lg.pop("_cache", None)
        lh.stamp_club_look(s, tid, clean)
    except Exception:
        _log.exception("new club colours failed")


def crest(colors: Dict[str, str], symbol: str) -> Dict[str, Any]:
    p, a, n = colors["primary"], colors["secondary"], colors["neutral"]
    return {"shape": "circle", "layers": [
        {"id": "base", "kind": "shape", "shape": "circle", "fill": p, "stroke": a, "stroke_width": 8, "x": 0, "y": 0, "scale": 1.0, "rotation": 0, "visible": True},
        {"id": "mark", "kind": "symbol", "symbol": symbol, "fill": a, "stroke": n, "stroke_width": 2, "x": 0, "y": 0, "scale": 1.0, "rotation": 0, "visible": True}]}


def _offer(s: Any, league: Any, cid: str, t: Any, rows: List[Dict[str, Any]], used: set) -> Optional[Dict[str, Any]]:
    """What this club would pay: to keep a man you would want, or to be rid of a bad contract."""
    from services import league_governance as gov

    def pick(first: int) -> Tuple[int, Optional[str]]:
        for rnd in range(first, 5):
            got = gov._side_deal_pick(league, cid, rnd, int(s.season_calendar_year) + 1, used)
            if got:
                return rnd, got
        return 0, None

    best = rows[0]
    gap = _value(best) - (_value(rows[1]) if len(rows) > 1 else 60.0)
    leave = (4.0 <= gap and best["ovr"] >= 77.0) and (1 if gap >= 11.0 else 2 if gap >= 6.5 else 3)
    bad = max(rows, key=lambda r: (r["hit"] - max(0.9, (r["ovr"] - 72.0) * 0.42)) * min(4, r["years"]))
    waste = (bad["hit"] - max(0.9, (bad["ovr"] - 72.0) * 0.42)) * min(4, bad["years"])
    take = waste >= 8.0 and bad["id"] != best["id"] and (1 if waste >= 17.0 else 2 if waste >= 11.0 else 3)
    kind, man, first = ("take", bad, take) if take and (not leave or take < leave) else ("leave", best, leave)
    if not first:
        return None
    rnd, pid = pick(int(first))
    if not pid:
        return None
    used.add(pid)
    return {"kind": kind, "player_id": man["id"], "name": man["name"], "round": rnd, "pick_id": pid, "year": int(str(pid).split("-")[0]) if str(pid)[:4].isdigit() else None}


# ------------------------------------------------------------------ choosing
def _taken(st: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [next(r for r in c["rows"] if r["id"] == c["took"]) for c in st["clubs"] if c["took"]]


def _books(st: Dict[str, Any]) -> Dict[str, Any]:
    got = _taken(st)
    c = {g: sum(_group(r["pos"]) == g for r in got) for g in NEED}
    n = len(st["clubs"])
    return {**c, "n": len(got), "of": n, "pay": round(sum(r["hit"] for r in got), 1), "need": _need(n)}


def _need(n: int) -> Dict[str, int]:
    """14 forwards, 9 defencemen and 3 goalies, as in 2017 and 2021. Fewer clubs, fewer of each."""
    return NEED if n >= 28 else {"F": n // 2, "D": n // 4, "G": min(2, n // 6)}


def _free(c: Dict[str, Any]) -> List[Dict[str, Any]]:
    o = c["offer"] if c["deal"] else None
    if o and o["kind"] == "take":
        return [r for r in c["rows"] if r["id"] == o["player_id"]]
    return [r for r in c["rows"] if not (o and r["id"] == o["player_id"])]


def _problem(st: Dict[str, Any]) -> str:
    b = _books(st)
    left = b["of"] - b["n"]
    if left:
        return f"{left} {'club' if left == 1 else 'clubs'} to go."
    short = [f"{b['need'][g] - b[g]} more {w}" for g, w in (("F", "forwards"), ("D", "defencemen"), ("G", "goalies")) if b[g] < b["need"][g]]
    if short:
        return f"You need {' and '.join(short)}."
    if b["pay"] > st["cap"]:
        return f"You are ${b['pay'] - st['cap']:.1f}M over the cap."
    if b["pay"] < st["floor"]:
        return f"The league wants at least ${st['floor']:.0f}M in contracts. You are ${st['floor'] - b['pay']:.1f}M short."
    return ""


def _fill(st: Dict[str, Any]) -> None:
    """Staff pick for every club you left open: scarce positions first, then the best man, inside the cap."""
    open_ = [c for c in st["clubs"] if not c["took"]]
    while open_:
        b = _books(st)
        short = {g: b["need"][g] - b[g] for g in NEED}
        tight = sum(max(0, v) for v in short.values()) >= len(open_)
        room = (st["cap"] - b["pay"]) / len(open_)
        best: Tuple[float, Any, Any] = (-1e9, None, None)
        for c in open_:
            rows = _free(c)
            top = max(_value(r) for r in rows)
            for r in rows:
                g = _group(r["pos"])
                v = _value(r) - top                          # what this club costs us if we take him
                if short[g] > 0:
                    v += {"G": 9.0, "D": 4.0, "F": 2.0}[g] if not tight else 60.0
                elif g == "G":
                    v -= 30.0
                v -= max(0.0, r["hit"] - max(1.0, room * 1.8)) * 6.0
                if v > best[0]:
                    best = (v, c, r)
        best[1]["took"] = best[2]["id"]
        open_.remove(best[1])
    # The league wants 60% of the cap in contracts: take real salaries where they cost the least talent.
    while _books(st)["pay"] < st["floor"]:
        b = _books(st)
        swaps = []
        for c in st["clubs"]:
            now = next(r for r in c["rows"] if r["id"] == c["took"])
            for r in _free(c):
                more = r["hit"] - now["hit"]
                g, h = _group(r["pos"]), _group(now["pos"])
                if more >= 0.8 and b["pay"] + more <= st["cap"] and (g == h or (b[h] > b["need"][h] and g != "G")):
                    swaps.append(((_value(now) - _value(r)) / more, r["id"], c))
        if not swaps:
            break
        _loss, pid, c = min(swaps, key=lambda x: x[0])
        c["took"] = pid


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = getattr(s, "expansion_club", None)
    if not pending(s):
        raise ValueError("There is no expansion draft running.")
    do = str(body.get("do") or "")
    if do == "close":
        if st["status"] != "results":
            raise ValueError("Finish the draft first.")
        s.expansion_club = {"status": "done", "team_id": st["team_id"], "mode": st["mode"], "picks": st["picks"]}
        return payload(s)
    if st["status"] != "open":
        raise ValueError("The draft is over.")
    c = next((c for c in st["clubs"] if c["team_id"] == str(body.get("team_id") or "")), None)
    if do in ("pick", "undo", "deal", "no_deal") and c is None:
        raise ValueError("Pick a club first.")
    if do == "pick":
        r = next((r for r in _free(c) if r["id"] == str(body.get("player_id") or "")), None)
        if r is None:
            raise ValueError("You cannot take him.")
        c["took"] = r["id"]
    elif do == "undo":
        c["took"] = None
        c["deal"] = False if (c["offer"] or {}).get("kind") == "take" else c["deal"]
    elif do == "deal":
        if not c["offer"]:
            raise ValueError("They have no offer for you.")
        c["deal"] = True
        if c["offer"]["kind"] == "take":
            c["took"] = c["offer"]["player_id"]
        elif c["took"] == c["offer"]["player_id"]:
            c["took"] = None
    elif do == "no_deal":
        if c["deal"] and c["offer"]["kind"] == "take":
            c["took"] = None
        c["deal"] = False
    elif do == "fill":
        _fill(st)
    elif do == "clear":
        for x in st["clubs"]:
            x["took"], x["deal"] = None, False
    elif do == "finish":
        no = _problem(st)
        if no:
            raise ValueError(no)
        _finish(s, st)
    else:
        raise ValueError("Unknown request.")
    return payload(s)


# ------------------------------------------------------------------ the picks are read out
def _finish(s: Any, st: Dict[str, Any]) -> None:
    from app.sim_engine.trades.trade_executor import _purge_player_id_from_team_lists, _sync_assignment_flags
    from app.sim_engine.trades.trade_pick_registry import transfer_pick
    from services import contract_economy as ce, franchise_sim as fs

    teams = _teams(s)
    tid = st["team_id"]
    me = teams[tid]
    league = s.sim.league

    def move(pid: str, a: Any, b: Any) -> Any:
        p = next((p for x in ("roster", "ahl_roster", "injured_reserve") for p in list(getattr(a, x, None) or []) if _pid(p) == pid), None)
        if p is None:
            return None
        _purge_player_id_from_team_lists(a, pid)
        for k in ("team_id", "current_team_id"):
            if hasattr(p, k):
                setattr(p, k, b.team_id)
        ctx = getattr(p, "context", None)
        if ctx is not None and hasattr(ctx, "current_team_id"):
            ctx.current_team_id = b.team_id
        for k in ("captaincy", "is_captain", "is_alternate"):
            if getattr(p, k, None):
                setattr(p, k, None if k == "captaincy" else False)
        return p

    chosen = {c["took"]: c["team_id"] for c in st["clubs"]}
    for pid, src in st["auto"].items():                       # the computer's picks go home
        if pid in chosen:
            continue
        p = move(pid, me, teams[src])
        if p is not None:
            slot = "roster" if len(teams[src].roster) < 23 and ce._player_ovr(p) >= 74 else "ahl_roster"
            getattr(teams[src], slot).append(p)
            _sync_assignment_flags(p, slot)
    new: List[Any] = []
    for pid, src in chosen.items():
        p = next((p for x in ("roster", "ahl_roster") for p in list(getattr(me, x, None) or []) if _pid(p) == pid), None) or move(pid, teams[src], me)
        if p is not None:
            new.append(p)
    ids = {_pid(p) for p in new}
    farm = [p for x in ("roster", "ahl_roster") for p in list(getattr(me, x, None) or []) if _pid(p) not in ids]
    nhl: List[Any] = []
    count = {"F": 0, "D": 0, "G": 0}
    for p in sorted(new, key=ce._player_ovr, reverse=True):
        g = _group(fs._pos_str(p))
        if count[g] < {"F": 13, "D": 8, "G": 2}[g]:
            nhl.append(p)
            count[g] += 1
    me.roster = nhl
    me.ahl_roster = [p for p in new if p not in nhl] + farm
    for slot in ("roster", "ahl_roster"):
        for p in getattr(me, slot):
            _sync_assignment_flags(p, slot)
    deals = []
    for c in st["clubs"]:
        if c["deal"]:
            try:
                transfer_pick(league, c["offer"]["pick_id"], tid)
                deals.append({"from_team_id": c["team_id"], "to_team_id": tid, "pick_id": c["offer"]["pick_id"], "round": c["offer"]["round"], "kept": c["offer"]["name"], "from": c["abbr"], "team": _abbr(me)})
            except Exception:
                _log.exception("side deal pick could not move")
    st["picks"] = [{**r, "from": c["abbr"], "from_team_id": c["team_id"]} for c in st["clubs"] for r in c["rows"] if r["id"] == c["took"]]
    st["picks"].sort(key=lambda r: -r["ovr"])
    past = _history(s, tid)
    if past is not None:
        past["picks"] = [p for p in past["picks"] if p["team"] != _abbr(me)] + [
            {"team": _abbr(me), "player": r["name"], "player_id": r["id"], "from": r["from"], "from_team_id": r["from_team_id"], "ovr": r["ovr"], "pos": _group(r["pos"])} for r in st["picks"]]
        past["side_deals"] += deals
    st["deals"], st["status"] = deals, "results"
    _settle(s, st, ce, fs, league)


def _settle(s: Any, st: Dict[str, Any], ce: Any, fs: Any, league: Any) -> None:
    from services.fantasy_draft import _rebuild

    try:
        ce.run_roster_fill_pass(s)
    except Exception:
        _log.exception("clubs could not fill their empty seat")
    if st["mode"] == "start":
        _rebuild(s, st, ce, fs, league)
        return
    for t in _teams(s).values():
        try:
            ce.sync_team_cap_fields(t, league)
        except Exception:
            _log.debug("cap sync failed", exc_info=True)
    try:
        from services import sweater_numbers as sn

        sn.ensure_team_numbers(s, _teams(s)[st["team_id"]])
    except Exception:
        _log.exception("numbers failed")
    s._roster_revision = int(getattr(s, "_roster_revision", 0) or 0) + 1
    s._roster_epoch = int(getattr(s, "_roster_epoch", 0) or 0) + 1
    fs.invalidate_session_payload_caches(s, "expansion_draft")


# ------------------------------------------------------------------ the room
def payload(s: Any) -> Dict[str, Any]:
    st = getattr(s, "expansion_club", None)
    if not pending(s):
        return {"open": False}
    teams = _teams(s)
    from services.trade_trees import _face

    men = {_pid(p): p for t in teams.values() for a in ("roster", "ahl_roster") for p in list(getattr(t, a, None) or [])}
    face = lambda r: {**r, "face": _face(men.get(r["id"]))}  # noqa: E731
    out: Dict[str, Any] = {"open": True, "status": st["status"], "mode": st["mode"], "club": _name(teams[st["team_id"]]), "abbr": _abbr(teams[st["team_id"]]),
                           "cap": round(st["cap"], 1), "floor": st["floor"]}
    if st["status"] == "results":
        out["picks"] = [face(r) for r in st["picks"]]
        out["pay"] = round(sum(r["hit"] for r in st["picks"]), 1)
        out["deals"] = [{"from": d["from"], "round": d["round"]} for d in st["deals"]]
        out.update(_rank(s, st))
        return out
    b = _books(st)
    clubs = []
    for c in st["clubs"]:
        free = {r["id"] for r in _free(c)}
        want = sorted(_free(c), key=lambda r: -(_value(r) + (5.0 if b[_group(r["pos"])] < b["need"][_group(r["pos"])] else -3.0)))
        clubs.append({"team_id": c["team_id"], "abbr": c["abbr"], "club": c["club"], "took": c["took"], "deal": c["deal"],
                      "offer": {k: c["offer"][k] for k in ("kind", "player_id", "name", "round", "year")} if c["offer"] else None,
                      "tip": want[0]["id"] if want else None, "safe": c["safe"][:6], "rows": [{**face(r), "ok": r["id"] in free} for r in c["rows"]]})
    out.update({"clubs": clubs, "books": b, "problem": _problem(st)})
    return out


def _rank(s: Any, st: Dict[str, Any]) -> Dict[str, Any]:
    """Where this lineup stands against the others tonight."""
    from services.contract_economy import _player_ovr
    from services.franchise_sim import _pos_str

    def score(t: Any) -> float:
        by: Dict[str, List[float]] = {"F": [], "D": [], "G": []}
        for p in getattr(t, "roster", None) or []:
            by[_group(_pos_str(p))].append(float(_player_ovr(p)))
        top = lambda g, n: sum(sorted(by[g], reverse=True)[:n]) / n  # noqa: E731
        return top("F", 12) * 0.5 + top("D", 6) * 0.3 + (max(by["G"]) if by["G"] else 60.0) * 0.2

    table = sorted(((score(t), tid) for tid, t in _teams(s).items()), reverse=True)
    return {"rank": next(i for i, (_v, tid) in enumerate(table) if tid == st["team_id"]) + 1, "teams": len(table)}
