"""Challenge starts: a hard situation, house rules, a goal and a deadline, with a medal at the end.

What a challenge can be made of (rules, goals, yearly jobs, dares, prizes) is in ``challenge_rules.py``. Picked when a franchise is created. ``begin`` changes the club (or nothing), the rules are checked where
trades, signings and waiver claims already go through, and the season review judges the goal. The best medal
for each challenge is kept outside the save, so it stays when the save is gone.
"""
from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from services import challenge_rules as cr
from services.fantasy_draft import _abbr, _name, _pid, _seat, _teams, _uid

_log = logging.getLogger(__name__)
MEDALS = ("bronze", "silver", "gold")

# by: last season (counted from the first) that still earns gold, silver, bronze.
CHALLENGES: List[Dict[str, Any]] = [
    {"id": "worst_to_first", "title": "Worst to first", "stars": 4, "goal": "cup", "by": (3, 4, 6), "setup": "strip",
     "pitch": "Your six best players are gone. Depth players on bad contracts came back.", "rules": {}},
    {"id": "cap_jail", "title": "Cap jail", "stars": 4, "goal": "final4", "by": (2, 3, 4), "setup": "jail",
     "pitch": "Eight veterans are overpaid for five years, and none can be traded without saying yes.", "rules": {}},
    {"id": "last_dance", "title": "The last dance", "stars": 3, "goal": "cup", "by": (1, 2, 3), "setup": "old",
     "pitch": "An old, stacked team. Your best kids and three years of top picks are gone.", "rules": {}},
    {"id": "small_budget", "title": "Small budget", "stars": 3, "goal": "cup", "by": (3, 4, 6), "setup": "cheap",
     "pitch": "The owner pays 85% of the cap and not a dollar more.", "rules": {"budget": 0.85}},
    {"id": "dead_phone", "title": "Dead phone", "stars": 3, "goal": "cup", "by": (3, 4, 6), "setup": None,
     "pitch": "Nobody picks up when you call. Build with the draft and free agents.", "rules": {"no_trades": True}},
    {"id": "home_grown", "title": "Home grown", "stars": 4, "goal": "cup", "by": (3, 5, 7), "setup": None,
     "pitch": "No free agents and no waiver claims. Draft them, raise them, trade for the rest.", "rules": {"no_signings": True}},
    {"id": "kids_only", "title": "Kids only", "stars": 4, "goal": "cup", "by": (4, 5, 7), "setup": None,
     "pitch": "Everyone you bring in must be 24 or younger.", "rules": {"max_age": 24}},
    {"id": "never_miss", "title": "Never miss", "stars": 3, "goal": "streak", "by": (2, 1, 0), "setup": None, "seasons": 6,
     "pitch": "One missed playoffs and it is over.", "rules": {}},
    {"id": "dynasty", "title": "Dynasty", "stars": 5, "goal": "cups3", "by": (4, 5, 7), "setup": None,
     "pitch": "One Cup can be luck. Three cannot.", "rules": {}},
    {"id": "nightmare", "title": "The nightmare", "stars": 5, "goal": "cup", "by": (5, 7, 9), "setup": "strip",
     "pitch": "Your six best players are gone, the budget is small and nobody new will sign.", "rules": {"budget": 0.85, "no_signings": True}},
    # Broken rosters
    {"id": "empty_net", "title": "Empty net", "stars": 2, "goal": "playoffs", "by": (1, 2, 3), "setup": "no_net", "group": "roster",
     "pitch": "Both goalies walked. The two who came back could not stop a beach ball.", "rules": {}},
    {"id": "no_blue_line", "title": "No blue line", "stars": 3, "goal": "final4", "by": (2, 3, 4), "setup": "no_blue", "group": "roster",
     "pitch": "Your four best defensemen are gone. Score six or lose.", "rules": {}},
    {"id": "one_star", "title": "One star", "stars": 4, "goal": "final4", "by": (2, 3, 4), "setup": "scrubs", "group": "roster",
     "pitch": "You have one of the best players alive. You have nobody to play with him.", "rules": {}},
    {"id": "nursery", "title": "The nursery", "stars": 3, "goal": "cup", "by": (4, 5, 7), "setup": "nursery", "group": "roster",
     "pitch": "Twelve veterans became twelve kids. Wait for them, or lose patience.", "rules": {"max_age": 26}},
    # House rules
    {"id": "three_calls", "title": "Three calls", "stars": 3, "goal": "cup", "by": (3, 4, 6), "setup": None, "group": "rules",
     "pitch": "Three trades and three signings a year. Make every one count.", "rules": {"max_trades": 3, "max_new": 3}},
    {"id": "one_year_deals", "title": "One year at a time", "stars": 3, "goal": "cup", "by": (3, 4, 6), "setup": None, "group": "rules",
     "pitch": "Nobody signs for longer than a year. Every summer everybody is a free agent.", "rules": {"max_years": 1}},
    {"id": "no_big_deals", "title": "Nobody over $7M", "stars": 3, "goal": "cup", "by": (3, 4, 6), "setup": None, "group": "rules",
     "pitch": "Stars want more than you may pay. Convince them, or find the ones nobody else rates.", "rules": {"max_aav": 7}},
    {"id": "bargain_bin", "title": "Bargain bin", "stars": 4, "goal": "cup", "by": (3, 5, 6), "setup": "strip", "group": "rules",
     "pitch": "Your best six are gone and you may not bring in anybody rated over 82.", "rules": {"max_ovr": 82}},
    {"id": "old_boys", "title": "The old boys", "stars": 3, "goal": "cup", "by": (2, 3, 4), "setup": None, "group": "rules",
     "pitch": "Everyone you bring in must be 31 or older. They know how to win. They do not know how to last.", "rules": {"min_age": 31}},
    {"id": "tre_kronor", "title": "Three crowns", "stars": 4, "goal": "cup", "by": (3, 5, 7), "setup": None, "group": "rules",
     "pitch": "Every new player has to be Swedish.", "rules": {"country": "Sweden"}},
    {"id": "suomi", "title": "The Finnish club", "stars": 5, "goal": "cup", "by": (4, 6, 8), "setup": None, "group": "rules",
     "pitch": "Every new player has to be Finnish. There are about forty in the league.", "rules": {"country": "Finland"}},
    {"id": "hands_off", "title": "Hands off the future", "stars": 2, "goal": "final4", "by": (2, 3, 4), "setup": None, "group": "rules",
     "pitch": "No pick and no prospect may ever be traded away.", "rules": {"no_picks": True, "no_division": True}},
    # Big goals
    {"id": "best_record", "title": "Best in the league", "stars": 3, "goal": "first", "by": (1, 2, 4), "setup": None, "group": "goals",
     "pitch": "Thirty-one other clubs want it too. Finish above every one of them.", "rules": {}},
    {"id": "one_fifteen", "title": "One hundred and fifteen", "stars": 3, "goal": "points115", "by": (1, 2, 4), "setup": None, "group": "goals",
     "pitch": "115 points in one season. There is no way to do that by accident.", "rules": {}},
    {"id": "young_guns", "title": "Young guns", "stars": 4, "goal": "youngcup", "by": (3, 4, 6), "setup": None, "group": "goals",
     "pitch": "Win it all with a team that still gets asked for ID.", "rules": {}},
    {"id": "back_to_back", "title": "Back to back", "stars": 5, "goal": "repeat", "by": (3, 5, 7), "setup": None, "group": "goals",
     "pitch": "Winning once makes everybody want to beat you. Win again anyway.", "rules": {}},
    # Nightmares
    {"id": "desert_island", "title": "Desert island", "stars": 5, "goal": "cup", "by": (5, 7, 9), "setup": None, "group": "nightmare",
     "pitch": "No trades. No signings. You have the draft, and you have time.", "rules": {"no_trades": True, "no_signings": True}},
    {"id": "everything_off", "title": "Everything off", "stars": 5, "goal": "cup", "by": (4, 6, 8), "setup": "strip", "group": "nightmare",
     "pitch": "No stars left, two trades, two signings, two years at most and a thin wallet.", "rules": {"max_trades": 2, "max_new": 2, "max_years": 2, "budget": 0.9}},
    {"id": "three_with_kids", "title": "Kids and three Cups", "stars": 5, "goal": "cups3", "by": (6, 8, 10), "setup": "nursery", "group": "nightmare",
     "pitch": "A nursery, and three Cups to win with it.", "rules": {"max_age": 23}},
]
_GROUP = {"worst_to_first": "roster", "cap_jail": "roster", "last_dance": "roster", "never_miss": "goals", "dynasty": "goals", "nightmare": "nightmare"}
for _c in CHALLENGES:
    _c.setdefault("group", _GROUP.get(_c["id"], "rules"))
BY_ID = {c["id"]: c for c in CHALLENGES}
ORD = ("", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh")


def spec(st: Dict[str, Any]) -> Dict[str, Any]:
    """The challenge a run is about. A community one travels inside the save, so deleting it from the list changes nothing."""
    return st.get("def") or BY_ID[st["id"]]


def last_season(c: Dict[str, Any]) -> int:
    return int(c.get("seasons") or max(c["by"]))


def goal_line(c: Dict[str, Any]) -> str:
    n = last_season(c)
    one, more, _ = cr.GOALS[c["goal"]]
    return one if n == 1 and one else more.format(n=n)


def span(st: Dict[str, Any]) -> int:
    """How many seasons this run has: one more than the challenge says once that prize is bought."""
    return last_season(spec(st)) + int(st.get("extra") or 0)


def medal_lines(c: Dict[str, Any]) -> List[Dict[str, str]]:
    if c["goal"] == "streak":
        texts = ("Win 2 Cups on the way", "Win 1 Cup on the way", "Just keep making it")
    else:
        texts = tuple("In the first season" if n == 1 else f"By the {ORD[n]} season" for n in c["by"])      # noqa: E501
    rows = [{"medal": m, "text": t} for m, t in zip(("gold", "silver", "bronze"), texts)]
    return [r for i, r in enumerate(rows) if r["text"] not in [x["text"] for x in rows[:i]]]     # one season: only gold


def rule_lines(c: Dict[str, Any], limit_m: float = 0.0) -> List[str]:
    r = c["rules"]
    out = cr.rule_text({k: v for k, v in r.items() if k != "budget"})
    if r.get("budget"):
        out.append(f"Payroll stays under ${limit_m:.1f}M this season" if limit_m else cr.RULES["budget"][2](r["budget"]))
    return out + ["Changing clubs or getting fired ends it"]


# ------------------------------------------------------------------ medals kept outside the save
def _file() -> Path:
    base = os.environ.get("CHALLENGE_MEDALS_FILE")
    return Path(base) if base else Path(__file__).resolve().parent.parent / "saves" / "challenge_medals.json"


def medals() -> Dict[str, Dict[str, Any]]:
    try:
        d = json.loads(_file().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _keep(cid: str, row: Dict[str, Any]) -> None:
    all_ = medals()
    old = all_.get(cid) or {}
    if old and (MEDALS.index(old["medal"]), -int(old["seasons"])) >= (MEDALS.index(row["medal"]), -int(row["seasons"])):
        return
    all_[cid] = row
    try:
        f = _file()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_), encoding="utf-8")
        tmp.replace(f)
    except OSError:
        _log.exception("challenge medal could not be saved")


def _runs_file() -> Path:
    return _file().with_name("challenge_runs.json")


def runs() -> List[Dict[str, Any]]:
    """Every challenge that ended, newest first. Kept outside the saves, like the medals."""
    try:
        d = json.loads(_runs_file().read_text(encoding="utf-8"))
        return [x for x in d if isinstance(x, dict)][:80] if isinstance(d, list) else []
    except (OSError, ValueError):
        return []


def _note_run(s: Any, st: Dict[str, Any]) -> None:
    c = spec(st)
    stars = int(c.get("stars") or st.get("stars") or 3)
    row = {"id": c["id"], "title": c["title"], "stars": stars, "club": _abbr(_teams(s).get(st["team_id"])) if _teams(s).get(st["team_id"]) else "", "medal": st.get("medal") or "",
           "seasons": len(st["log"]), "cups": sum(bool(x.get("cup")) for x in st["log"]), "jobs": sum(x["done"] for x in st.get("done") or []), "points": int(st.get("earned") or 0),
           "score": cr.score(stars, st["log"], st.get("medal") or "", int(st.get("earned") or 0)), "why": st.get("why") or "", "when": time.strftime("%Y-%m-%d")}
    st["score"] = row["score"]
    try:
        f = _runs_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps([row] + runs()[:79]), encoding="utf-8")
        tmp.replace(f)
    except OSError:
        _log.exception("challenge run could not be saved")


def house_card(c: Dict[str, Any], won: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    won = medals() if won is None else won
    return {"id": c["id"], "title": c["title"], "stars": c["stars"], "pitch": c["pitch"], "goal": goal_line(c), "medals": medal_lines(c), "rules": rule_lines(c), "group": c.get("group", "rules"),
            "best": won.get(c["id"])}


def catalogue() -> Dict[str, Any]:
    from services.challenge_maker import cards

    won, day = medals(), time.strftime("%Y-%m-%d")
    level = 2 + int(time.strftime("%j")) % 4
    return {**cards(), "challenges": [house_card(c, won) for c in CHALLENGES], "today": {**house_card(cr.roll(level, day), won), "day": day}, "runs": runs()[:30],
            "countries": list(cr.COUNTRIES), "limits": {k: [v[0], v[1]] for k, v in cr.RULES.items() if v[0] is not None}}


# ------------------------------------------------------------------ the start
def _ovr(p: Any) -> float:
    from services import contract_economy as ce

    return float(ce._player_ovr(p) or 0.0)


def _age(p: Any) -> int:
    from services import contract_economy as ce

    return int(ce._player_age(p) or 0)


def _hit(p: Any) -> float:
    from services import contract_economy as ce

    return float(ce.player_cap_hit_millions(p) or 0.0)


def _pos(p: Any) -> str:
    from services.franchise_sim import _pos_str

    return _seat(_pos_str(p))


def _move(p: Any, a: Any, b: Any, tid: str) -> None:
    a.roster.remove(p)
    b.roster.append(p)
    ctx = getattr(p, "context", None)
    if ctx is not None and getattr(ctx, "current_team_id", None) is not None:
        ctx.current_team_id = type(ctx.current_team_id)(tid)
    for k in ("team_id", "current_team_id"):
        if hasattr(p, k):
            setattr(p, k, tid)


def _swap(s: Any, mine: Any, want: Any, used: set) -> Optional[Any]:
    """Trade one of my players for the best fit of ``want(player)`` (a score, None = no) at his position."""
    teams, uid = _teams(s), _uid(s)
    best = None
    for tid, t in teams.items():
        if tid == uid or tid in used:
            continue
        for p in list(t.roster):
            if _pos(p) == _pos(mine) and not getattr(p, "retired", False):
                v = want(p)
                if v is not None and (best is None or v > best[0]):
                    best = (v, tid, p)
    if not best:
        return None
    _, tid, p = best
    used.add(tid)
    _move(mine, teams[uid], teams[tid], tid)
    _move(p, teams[tid], teams[uid], uid)
    return p


def lose_picks(s: Any, years: int, rng: random.Random) -> List[str]:
    """First and second round picks of the next drafts go to other clubs."""
    league, year = s.sim.league, int(s.season_calendar_year)
    clubs = [t for t in _teams(s) if t != _uid(s)]
    rng.shuffle(clubs)
    try:
        from app.sim_engine.trades.trade_pick_registry import ensure_draft_pick_registry, transfer_pick

        ensure_draft_pick_registry(league, start_year=year + 1)
        reg = league.draft_pick_registry
        gone = [r for r in reg.values() if str(r.get("current_owner_team_id")) == _uid(s) and int(r.get("round") or 9) <= 2 and int(r.get("year") or 0) <= year + years]
        for i, r in enumerate(gone):
            transfer_pick(league, str(r["pick_id"]), clubs[i % len(clubs)])
        return [f"{len(gone)} first and second round picks are gone"]
    except Exception:
        _log.exception("challenge picks could not be moved")
        return []


def _setup(s: Any, kind: str, c: Dict[str, Any]) -> List[str]:
    from services import contract_economy as ce

    team, league, year = _teams(s)[_uid(s)], s.sim.league, int(s.season_calendar_year)
    cap = float(ce.get_team_cap_snapshot_full(team, league, s.sim, season_year=year)["upper_limit_m"])
    def pay() -> float:
        return float(ce.get_team_cap_snapshot_full(team, league, s.sim, season_year=year)["total_cap_hit_m"])

    rng = random.Random(f"{getattr(s, 'session_id', '')}|challenge")
    used: set = set()
    notes: List[str] = []
    ranked = sorted(team.roster, key=lambda p: -_ovr(p))
    if kind == "strip":
        for p in ranked[:6]:
            got = _swap(s, p, lambda q: 1.2 * min(_hit(q), _hit(p)) - abs(_ovr(q) - 79.0) if _hit(q) <= _hit(p) + 1.0 else None, used)
            if got:
                notes.append(f"{p.name} left. {got.name} came back")
    elif kind == "old":
        kids = sorted((p for p in team.roster if _age(p) <= 26 and _pos(p) != "G"), key=lambda p: -(_ovr(p) + ce._player_potential99(p)))[:7]
        room = cap - pay() - 0.5
        for p in kids:
            got = _swap(s, p, lambda q: _ovr(q) + rng.random() if _age(q) >= 33 and _ovr(q) >= _ovr(p) - 1 and _hit(q) - _hit(p) <= room else None, used)
            if got:
                room -= _hit(got) - _hit(p)
                notes.append(f"{got.name}, {_age(got)}, came in for {p.name}")
        notes += lose_picks(s, 3, rng)
    elif kind == "jail":
        vets = [p for p in ranked[3:] if _age(p) >= 26 and _pos(p) != "G"][:8]
        room = cap - 0.4 - pay()
        base = sum(max(1.0, _hit(p)) for p in vets) or 1.0
        for p in vets:
            hit = max(1.0, _hit(p))
            ce._set_contract_aav(p, round(hit + max(0.0, room) * hit / base, 3))
            k = p.contract
            if isinstance(k, dict):
                k.update(years_remaining=max(5, int(k.get("years_remaining") or 1)), years=max(5, int(k.get("years") or 1)), expiry_year=year + 5, nmc=True, no_move_clause=True, ntc=False, ntc_mode="NONE")
            notes.append(f"{p.name}: ${_hit(p):.1f}M for 5 years, with a no-move clause")
    elif kind == "no_net":
        for p in [p for p in ranked if _pos(p) == "G"][:2]:
            got = _swap(s, p, lambda q: -_ovr(q) if _hit(q) <= _hit(p) + 1.0 else None, used)
            if got:
                notes.append(f"{p.name} left. {got.name}, {_ovr(got):.0f} overall, is your goalie now")
    elif kind == "no_blue":
        for p in [p for p in ranked if _pos(p) in ("D", "LD", "RD")][:4]:
            got = _swap(s, p, lambda q: -_ovr(q) if _hit(q) <= max(1.5, _hit(p)) else None, used)
            if got:
                notes.append(f"{p.name} left. {got.name} came back")
    elif kind == "scrubs":
        one = next((p for p in ranked if _pos(p) != "G"), None)
        star = _swap(s, one, lambda q: _ovr(q) if _ovr(q) >= _ovr(one) else None, used) if one else None
        star = star or one
        notes.append(f"{star.name} is yours")
        for p in [p for p in ranked if p is not one][:12]:
            got = _swap(s, p, lambda q: -abs(_ovr(q) - 74.0) if _hit(q) <= max(1.2, _hit(p)) else None, used)
            if got:
                notes.append(f"{p.name} left. {got.name} came back")
    elif kind == "nursery":
        for p in [p for p in ranked if _age(p) >= 25 and _pos(p) != "G"][:12]:
            got = _swap(s, p, lambda q: ce._player_potential99(q) if _age(q) <= 22 and _ovr(q) <= 80 and _hit(q) <= max(1.5, _hit(p)) else None, used)
            if got:
                notes.append(f"{p.name} left. {got.name}, {_age(got)}, came in")
    limit = float(c["rules"].get("budget") or 0) * cap
    if kind == "cheap" or limit or kind == "jail":
        top = limit - 1.0 if limit else cap - 0.2
        for p in sorted(team.roster, key=lambda p: -_hit(p)):
            if pay() <= top:
                break
            if kind == "jail" and any(p.name in n for n in notes):
                continue
            want = _hit(p)
            _swap(s, p, lambda q: _ovr(q) - 3.0 * _hit(q) if _hit(q) < want - 1.0 and _hit(q) >= 0 and _ovr(q) <= _ovr(p) else None, used)
    return notes


def begin(s: Any, cid: str) -> None:
    made = str(cid or "").startswith("c_")
    if made:
        from services import challenge_maker as maker

        c = maker.find(cid)
    else:
        c = BY_ID.get(str(cid or "")) or cr.unroll(str(cid or ""))
    if c is None:
        raise ValueError("That challenge does not exist.")
    s.challenge = {"id": c["id"], "team_id": _uid(s), "start": int(s.season_calendar_year), "status": "on", "log": [], "notes": [], **({"def": c} if made or c["id"] not in BY_ID else {})}
    if made:
        from services import contract_economy as ce
        from services import franchise_sim as fs
        from services.fantasy_draft import _rebuild

        s.challenge["stars"] = maker.check(c)["stars"]
        s.challenge["notes"] = maker.set_up(s, c)
        _rebuild(s, {}, ce, fs, s.sim.league)
        maker.note_result(c["id"])
    elif c["setup"] or c["rules"].get("budget"):
        from services import contract_economy as ce
        from services import franchise_sim as fs
        from services.fantasy_draft import _rebuild

        s.challenge["notes"] = _setup(s, str(c["setup"] or "cheap"), c)
        _rebuild(s, {}, ce, fs, s.sim.league)
    _stamp(s)
    new_year(s)
    _tell(s, "start", f"Challenge: {c['title']}", f"{c['pitch']} {goal_line(c)}.", "See the rules")


def _stamp(s: Any) -> None:
    """The signing code only sees the league, so the rules travel with it."""
    st = getattr(s, "challenge", None)
    on = bool(st) and st["status"] == "on"
    s.sim.league._challenge = {"team": st["team_id"], "rules": rules_now(st), "used": _used(s, st), "pass": bool(st.get("pass"))} if on else None


def rules_now(st: Dict[str, Any]) -> Dict[str, Any]:
    """The house rules, and this season's dare on top of them."""
    r, dare = dict(spec(st)["rules"]), st.get("dare") or {}
    on = next((d for d in dare.get("options") or [] if d["key"] == dare.get("on")), None)
    return cr.tighter(r, on["rules"]) if on else r


def _traded(league: Any, tid: str) -> int:
    return sum(str(tid) in [str(x) for x in t.get("participating_teams") or []] for t in getattr(league, "trade_history", None) or [] if isinstance(t, dict))


def _used(s: Any, st: Dict[str, Any]) -> Dict[str, Any]:
    """What this season's trades and signings have used up. One object, shared with the league so the signing code can add to it."""
    y, u = int(s.season_calendar_year), st.get("used")
    if not isinstance(u, dict) or u.get("season") != y:
        st["used"] = u = {"season": y, "in": [], "trades0": _traded(s.sim.league, st["team_id"])}
    return u


def note_in(league: Any, team: Any, player: Any) -> None:
    """A new player signed or was claimed: it counts, and it uses the free pass."""
    ch = getattr(league, "_challenge", None)
    if not ch or str(getattr(team, "team_id", "") or getattr(team, "id", "")) != str(ch["team"]) or not isinstance(ch.get("used"), dict):
        return
    pid = _pid(player)
    if pid not in ch["used"]["in"]:
        ch["used"]["in"].append(pid)
    ch["pass"] = False
    ch["used"]["passed"] = True


def ours(team: Any, player: Any) -> bool:
    return any(player is q for a in ("roster", "ahl_roster", "echl_roster", "prospect_pool") for q in (getattr(team, a, None) or []))


def _land(p: Any) -> str:
    from services.games_abroad import country

    c = country(p)
    return {"USA": "United States", "US": "United States", "CAN": "Canada", "RUS": "Russia"}.get(c, c)


def _sync(s: Any, st: Dict[str, Any]) -> int:
    """Trades made this season. A trade also uses the free pass."""
    u = _used(s, st)
    n = max(0, _traded(s.sim.league, st["team_id"]) - int(u.get("trades0") or 0))
    if st.get("pass") and (u.pop("passed", None) or n > int(st.get("pass_at") or 0)):
        st["pass"] = False
    elif not st.get("pass"):
        u.pop("passed", None)
    return n


def _tell(s: Any, key: str, title: str, text: str, button: str, tone: str = "info") -> None:
    from services.gm_career import _popup

    _popup(s, f"ch:{key}", title, text, button, tone, "open_challenge")


# ------------------------------------------------------------------ the rules
def _limit(league: Any, team: Any, share: float) -> float:
    from services import contract_economy as ce

    return share * float(ce.get_team_cap_snapshot_full(team, league)["upper_limit_m"])


def _pay(league: Any, team: Any) -> float:
    from services import contract_economy as ce

    return float(ce.get_team_cap_snapshot_full(team, league)["total_cap_hit_m"])


def block_signing(league: Any, team: Any, player: Any, aav_m: float = 0.0, years: int = 0) -> str:
    """Why the challenge forbids this deal ("" = allowed). Own players may always be kept."""
    ch = getattr(league, "_challenge", None)
    if not ch or str(getattr(team, "team_id", "")) != str(ch["team"]):
        return ""
    r = ch["rules"]
    own = ours(team, player)
    if not own and ch.get("pass"):
        return ""
    if not own and r.get("no_signings"):
        return "Challenge rule: no free agents, offer sheets or waiver claims."
    if not own and r.get("max_new") and len((ch.get("used") or {}).get("in") or []) >= int(r["max_new"]):
        return f"Challenge rule: {cr.RULES['max_new'][2](r['max_new'])}. They are used up."
    if not own and any(r.get(k) for k in ("max_age", "min_age", "max_ovr", "country")):
        why = cr.blocked_man(r, _age(player), _ovr(player) if r.get("max_ovr") else 0.0, _land(player) if r.get("country") else "")
        if why:
            return f"Challenge rule: {why}"
    first_deal = own and _age(player) <= 22 and aav_m <= 1.2      # an entry-level deal is three years by the league's own rule
    if r.get("max_years") and years > int(r["max_years"]) and not first_deal:
        return f"Challenge rule: {cr.RULES['max_years'][2](r['max_years'])[0].lower()}{cr.RULES['max_years'][2](r['max_years'])[1:]}."
    if r.get("max_aav") and years and aav_m > float(r["max_aav"]) + 0.001:
        return f"Challenge rule: nobody gets a deal over ${float(r['max_aav']):g}M a year."
    if r.get("budget") and aav_m > 1.0:
        top = _limit(league, team, float(r["budget"]))
        pay = _pay(league, team) - (_hit(player) if any(player is q for q in team.roster) else 0.0)
        if pay + aav_m > top + 0.01:
            return f"Challenge rule: payroll must stay under ${top:.1f}M. This deal takes it to ${pay + aav_m:.1f}M."
    return ""


def block_trade(s: Any, assets_by_team: Dict[str, Sequence[Dict[str, Any]]]) -> str:
    st = getattr(s, "challenge", None)
    if not st or st["status"] != "on" or st["team_id"] != _uid(s):
        return ""
    r, made = rules_now(st), _sync(s, st)
    if st.get("pass"):
        return ""
    if r.get("no_trades"):
        return "Challenge rule: no trades."
    if r.get("max_trades") and made >= int(r["max_trades"]):
        return f"Challenge rule: {cr.RULES['max_trades'][2](r['max_trades'])}. They are used up."
    uid, teams = _uid(s), _teams(s)
    if r.get("no_picks"):
        pool = {_pid(p) for p in getattr(teams[uid], "prospect_pool", None) or []}
        gone = [a for key, assets in (assets_by_team or {}).items() for a in assets or [] if isinstance(a, dict)
                and (str(a.get("type") or "") == "pick" and str(a.get("team") or a.get("source_team_id") or ("" if key == uid else uid)) == uid or str(a.get("id") or a.get("player_id") or "") in pool)]
        if gone or not assets_by_team:
            return "Challenge rule: draft picks and prospects cannot be traded away."
    if r.get("no_division"):
        div = str(getattr(teams[uid], "division", "") or "")
        near = next((t for k, t in teams.items() if k != uid and k in {str(x) for x in assets_by_team or {}} and div and str(getattr(t, "division", "") or "") == div), None)
        if near is not None:
            return f"Challenge rule: no trades with your own division. That includes the {_name(near)}."
    if not any(r.get(k) for k in ("max_age", "min_age", "max_ovr", "country", "budget")):
        return ""
    men = {_pid(p): p for t in teams.values() for a in ("roster", "ahl_roster", "echl_roster", "prospect_pool") for p in (getattr(t, a, None) or [])}
    mine = {_pid(p) for a in ("roster", "ahl_roster", "echl_roster", "prospect_pool") for p in (getattr(teams[uid], a, None) or [])}
    delta = 0.0
    for key, assets in (assets_by_team or {}).items():
        for a in assets or []:
            pid = str((a or {}).get("player_id") or (a or {}).get("id") or "")
            p = men.get(pid)
            if p is None:
                continue
            keep = 1.0 - min(0.5, float(a.get("retention_pct") or a.get("retained_pct") or 0) / (100.0 if float(a.get("retention_pct") or a.get("retained_pct") or 0) > 1 else 1.0))
            if pid in mine:
                delta -= _hit(p) * keep
                continue
            to = str(a.get("destination_team_id") or a.get("to_team_id") or a.get("to") or (uid if len(assets_by_team) == 2 else ""))
            if to and to != uid:
                continue
            delta += _hit(p) * keep
            why = cr.blocked_man(r, _age(p), _ovr(p) if r.get("max_ovr") else 0.0, _land(p) if r.get("country") else "", p.name)
            if why:
                return f"Challenge rule: {why}"
    if r.get("budget") and delta > 0.01:
        top = _limit(s.sim.league, teams[uid], float(r["budget"]))
        pay = _pay(s.sim.league, teams[uid]) + delta
        if pay > top + 0.01:
            return f"Challenge rule: payroll must stay under ${top:.1f}M. This trade takes it to ${pay:.1f}M."
    return ""


# ------------------------------------------------------------------ judging
def _verdict(c: Dict[str, Any], log: List[Dict[str, Any]], extra: int = 0) -> Optional[str]:
    """A medal, "lost", or None while it is still open."""
    n, cups, end_ = len(log), sum(x["cup"] for x in log), last_season(c) + extra
    if c["goal"] == "streak":
        if not log[-1]["made"]:
            return "lost"
        return None if n < end_ else "gold" if cups >= 2 else "silver" if cups else "bronze"
    won = [bool(x["cup"]) for x in log]
    done = {"cups3": cups >= 3, "cup": bool(cups), "playoffs": any(x["made"] for x in log), "final4": any(x["rounds"] >= 2 for x in log), "first": any(x.get("first") for x in log),
            "points115": any(int(x.get("pts") or 0) >= 115 for x in log), "youngcup": any(x["cup"] and float(x.get("age") or 99) < 26.0 for x in log),
            "repeat": any(a and b for a, b in zip(won, won[1:]))}[c["goal"]]
    if done:
        return next((m for m, by in zip(("gold", "silver", "bronze"), c["by"]) if n <= by), "bronze")
    left = end_ - n
    if left <= 0 or c["goal"] == "cups3" and 3 - cups > left or c["goal"] == "repeat" and left < (1 if won[-1] else 2):
        return "lost"
    return None


def season_over(s: Any) -> None:
    """After the Cup is handed out."""
    st = getattr(s, "challenge", None)
    if not st or st["status"] != "on" or st["team_id"] != _uid(s) or any(x["season"] == int(s.season_calendar_year) for x in st["log"]):
        return
    from services.gm_career import _label, achieved

    a = achieved(s, _uid(s))
    st["log"].append({"season": int(s.season_calendar_year), "label": _label(int(s.season_calendar_year)), "text": a["text"], "cup": bool(a["cup"]),
                      "made": bool(a["made"] or a["cup"]), "rounds": int(a["rounds"]), "pts": a["pts"], **_year_end(s, st)})
    c = spec(st)
    v = _verdict(c, st["log"], int(st.get("extra") or 0))
    left = span(st) - len(st["log"])
    if v is None:
        _tell(s, "year", f"{c['title']}: {left} season{'' if left == 1 else 's'} left", f"{a['text']}. {goal_line(c)}.", "See where you stand")
        return
    if v == "lost":
        end(s, "lost", f"{a['text']}.")
        return
    st.update(status="won", medal=v)
    _keep(c["id"], {"medal": v, "club": _abbr(_teams(s)[_uid(s)]), "seasons": len(st["log"])})
    if st.get("def"):
        from services.challenge_maker import note_result

        note_result(c["id"], v, len(st["log"]))
    _note_run(s, st)
    _stamp(s)
    n = len(st["log"])
    _tell(s, "won", f"{v.capitalize()} medal: {c['title']}", f"Done in {n} season{'' if n == 1 else 's'}. The house rules are off. Keep playing.", "See your medal", "success")


def end(s: Any, status: str, why: str) -> None:
    st = getattr(s, "challenge", None)
    if not st or st["status"] != "on":
        return
    st.update(status=status, why=why)
    _note_run(s, st)
    _stamp(s)
    _tell(s, "lost", f"Challenge over: {spec(st)['title']}", f"{why} The house rules are off. You can keep playing this franchise.", "See how far you got", "warning")


def check_club(s: Any) -> None:
    """Daily: a new club or an empty office ends it."""
    st = getattr(s, "challenge", None)
    if not st or st["status"] != "on":
        return
    if st["team_id"] != _uid(s):
        end(s, "lost", "You left the club.")
    elif (getattr(s, "gm_job", None) or {}).get("status") == "fired":
        end(s, "lost", "The owner let you go.")
    else:
        new_year(s)
        _stamp(s)
        if int(getattr(s, "calendar_cursor", 0) or 0) % 3 == 0:
            _pay_jobs(s, st)


# ------------------------------------------------------------------ the season inside the challenge: jobs, dares, prizes
def _seed(s: Any, st: Dict[str, Any]) -> str:
    return f"{getattr(s, 'session_id', '')}|{st['id']}|{st['team_id']}"


def new_year(s: Any) -> None:
    """Deals this season's three jobs and three dares, once."""
    st, y = getattr(s, "challenge", None), int(s.season_calendar_year)
    if not st or st["status"] != "on" or st["team_id"] != _uid(s) or (st.get("jobs") or {}).get("season") == y or any(x["season"] == y for x in st["log"]):
        return
    if str(getattr(s, "phase", "regular") or "regular") not in ("preseason", "regular"):
        return
    try:
        st["jobs"] = {"season": y, "rows": cr.deal_jobs(s, _seed(s, st))}
        st["dare"] = {"season": y, "on": "", "options": cr.deal_dares(s, _seed(s, st), spec(st)["rules"])}
    except Exception:
        _log.exception("challenge jobs could not be dealt")


def _earn(st: Dict[str, Any], n: int) -> None:
    st["points"] = int(st.get("points") or 0) + n
    st["earned"] = int(st.get("earned") or 0) + n


def _pay_jobs(s: Any, st: Dict[str, Any], quiet: bool = False) -> int:
    n = 0
    for j in (st.get("jobs") or {}).get("rows") or []:
        if j.get("done"):
            continue
        try:
            have = cr.look(s, j)
        except Exception:
            _log.debug("challenge job could not be read", exc_info=True)
            continue
        j["have"] = have
        if have >= j["need"]:
            j["done"] = True
            _earn(st, j["pays"])
            n += 1
            if not quiet:
                _tell(s, f"job:{j['key']}", f"Challenge job done: {j['text']}", f"It pays {j['pays']} point{'' if j['pays'] == 1 else 's'}. You have {st['points']}.", "Spend points", "success")
    return n


def _year_end(s: Any, st: Dict[str, Any]) -> Dict[str, Any]:
    """What the log remembers about a season, and the last payments for it."""
    out: Dict[str, Any] = {}
    try:
        _pay_jobs(s, st, quiet=True)
        rows = (st.get("jobs") or {}).get("rows") or []
        dare = st.get("dare") or {}
        took = next((d for d in dare.get("options") or [] if d["key"] == dare.get("on")), None)
        if took:
            _earn(st, took["pays"])
        st.setdefault("done", []).append({"season": int(s.season_calendar_year), "done": sum(bool(j.get("done")) for j in rows), "of": len(rows), "dare": took["title"] if took else ""})
        out["jobs"], out["dare"] = st["done"][-1]["done"], st["done"][-1]["dare"]
        st["dare"] = {**dare, "on": "", "options": []}
        team = _teams(s)[_uid(s)]
        men = [_age(p) for p in getattr(team, "roster", None) or [] if _age(p)]
        out["age"] = round(sum(men) / max(1, len(men)), 1)
        table = cr._table(s)
        mine = table.get(_uid(s)) or {}
        out["first"] = bool(mine) and all((int(mine.get("pts") or 0), int(mine.get("w") or 0)) >= (int(r.get("pts") or 0), int(r.get("w") or 0)) for r in table.values())
    except Exception:
        _log.debug("challenge season could not be read in full", exc_info=True)
    return out


def _dare_open(s: Any, st: Dict[str, Any]) -> bool:
    d = st.get("dare") or {}
    return bool(d.get("options")) and not d.get("on") and d.get("season") == int(s.season_calendar_year) and _games(s) <= 10


def _games(s: Any) -> int:
    me = _uid(s)
    return sum(me in (str(g.get("home_id")), str(g.get("away_id"))) and not g.get("is_playoff") for g in getattr(s, "game_results", None) or [])


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    """The run's own buttons: take a dare, buy a prize."""
    st = getattr(s, "challenge", None)
    if not st or st["status"] != "on" or st["team_id"] != _uid(s):
        raise ValueError("There is no challenge running.")
    do, key = str(body.get("do") or ""), str(body.get("key") or "")
    if do == "dare":
        row = next((d for d in (st.get("dare") or {}).get("options") or [] if d["key"] == key), None)
        if row is None or not _dare_open(s, st):
            raise ValueError("It is too late for a dare this season.")
        r = cr.tighter(spec(st)["rules"], row["rules"])
        if r.get("budget") and _pay(s.sim.league, _teams(s)[_uid(s)]) > _limit(s.sim.league, _teams(s)[_uid(s)], float(r["budget"])) + 0.01:
            raise ValueError("Your payroll is already over that line. Get under it first, then take the dare.")
        st["dare"]["on"] = key
        say = f"{row['title']} is on. Hold it to the end of the season for {row['pays']} points."
    elif do == "buy":
        if key not in cr.PRIZES:
            raise ValueError("That is not for sale.")
        cost = cr.PRIZES[key][0]
        why = _cannot(st, key)
        if why:
            raise ValueError(why)
        st["points"] = int(st.get("points") or 0) - cost
        if key == "pass":
            st["pass"], st["pass_at"] = True, _sync(s, st)
            _used(s, st).pop("passed", None)
            say = "The free pass is ready. Your next trade or new signing uses it."
        elif key == "season":
            st["extra"] = 1
            say = f"You have until the {ORD[min(11, span(st))]} season now."
        else:
            st["dare"].update(on="", options=[])
            say = "The dare is off."
    else:
        raise ValueError("Unknown request.")
    _stamp(s)
    return {"message": say, "challenge": payload(s)}


def _cannot(st: Dict[str, Any], key: str) -> str:
    if key == "season" and (st.get("extra") or spec(st)["goal"] == "streak"):
        return "This challenge cannot be made longer." if spec(st)["goal"] == "streak" else "You already have the extra season."
    if key == "pass" and st.get("pass"):
        return "You already hold a free pass."
    if key == "pass" and not spec(st)["rules"] and not (st.get("dare") or {}).get("on"):
        return "There is no house rule to break."
    if key == "quit" and not (st.get("dare") or {}).get("on"):
        return "No dare is on."
    if int(st.get("points") or 0) < cr.PRIZES[key][0]:
        return f"You need {cr.PRIZES[key][0]} points."
    return ""


def payload(s: Any) -> Optional[Dict[str, Any]]:
    st = getattr(s, "challenge", None)
    if not st:
        return None
    c = spec(st)
    team = _teams(s).get(_uid(s))
    on = st["status"] == "on" and st["team_id"] == _uid(s)
    if on:
        new_year(s)
        _pay_jobs(s, st, quiet=True)
        _stamp(s)
    now = rules_now(st)
    share = float(now.get("budget") or 0)
    top = _limit(s.sim.league, team, share) if share and st["status"] == "on" else 0.0
    n = len(st["log"])
    return {**_season_card(s, st, now, on), "id": c["id"], "title": c["title"], "stars": c.get("stars") or st.get("stars") or 3, "maker": c.get("maker") or "", "pitch": c["pitch"], "goal": goal_line(c), "rules": rule_lines(c, top) if st["status"] == "on" else [],
            "medals": medal_lines(c), "status": st["status"], "medal": st.get("medal"), "why": st.get("why"), "season": min(span(st), n + 1), "of": span(st),
            "log": st["log"], "cups": sum(x["cup"] for x in st["log"]), "notes": st.get("notes") or [], "pay": round(_pay(s.sim.league, team), 1) if top else None, "limit": round(top, 1) or None}


def _season_card(s: Any, st: Dict[str, Any], rules: Dict[str, Any], on: bool) -> Dict[str, Any]:
    """This season inside the run: jobs, the dare, what is used up, what points buy."""
    dare, jobs = st.get("dare") or {}, (st.get("jobs") or {}).get("rows") or []
    took = next((d for d in dare.get("options") or [] if d["key"] == dare.get("on")), None)
    used = []
    if on and rules.get("max_trades"):
        used.append({"text": "Trades made", "have": _sync(s, st), "of": int(rules["max_trades"])})
    if on and rules.get("max_new"):
        used.append({"text": "Signings and claims", "have": len(_used(s, st)["in"]), "of": int(rules["max_new"])})
    return {"points": int(st.get("points") or 0), "earned": int(st.get("earned") or 0), "score": st.get("score"), "pass": bool(st.get("pass")), "used": used,
            "jobs": [{"text": j["text"], "pays": j["pays"], "need": j["need"], "have": min(int(j.get("have") or 0), j["need"]), "done": bool(j.get("done"))} for j in jobs] if on else [],
            "dare": {k: took[k] for k in ("key", "title", "text", "pays")} if took and on else None,
            "dares": [{k: d[k] for k in ("key", "title", "text", "pays")} for d in dare["options"]] if on and _dare_open(s, st) else [],
            "prizes": [{"key": k, "cost": v[0], "name": v[1], "text": v[2], "no": _cannot(st, k)} for k, v in cr.PRIZES.items() if k != "quit" or took] if on else []}
