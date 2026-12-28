"""Challenge starts: a hard situation, house rules, a goal and a deadline, with a medal at the end.

Picked when a franchise is created. ``begin`` changes the club (or nothing), the rules are checked where
trades, signings and waiver claims already go through, and the season review judges the goal. The best medal
for each challenge is kept outside the save, so it stays when the save is gone.
"""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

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
]
BY_ID = {c["id"]: c for c in CHALLENGES}
ORD = ("", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")


def last_season(c: Dict[str, Any]) -> int:
    return int(c.get("seasons") or max(c["by"]))


def goal_line(c: Dict[str, Any]) -> str:
    n = last_season(c)
    return {"cup": f"Win the Stanley Cup within {n} seasons", "final4": f"Reach the conference final within {n} seasons",
            "cups3": f"Win three Stanley Cups within {n} seasons", "streak": f"Make the playoffs {n} seasons in a row"}[c["goal"]]


def medal_lines(c: Dict[str, Any]) -> List[Dict[str, str]]:
    if c["goal"] == "streak":
        texts = ("Win 2 Cups on the way", "Win 1 Cup on the way", "Just keep making it")
    else:
        texts = tuple("In the first season" if n == 1 else f"By the {ORD[n]} season" for n in c["by"])
    return [{"medal": m, "text": t} for m, t in zip(("gold", "silver", "bronze"), texts)]


def rule_lines(c: Dict[str, Any], limit_m: float = 0.0) -> List[str]:
    r, out = c["rules"], []
    if r.get("no_trades"):
        out.append("No trades")
    if r.get("no_signings"):
        out.append("No free agents, offer sheets or waiver claims")
    if r.get("max_age"):
        out.append(f"New players must be {r['max_age']} or younger")
    if r.get("budget"):
        out.append(f"Payroll stays under ${limit_m:.1f}M this season" if limit_m else f"Payroll stays under {r['budget'] * 100:.0f}% of the cap")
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


def catalogue() -> Dict[str, Any]:
    won = medals()
    return {"challenges": [{"id": c["id"], "title": c["title"], "stars": c["stars"], "pitch": c["pitch"], "goal": goal_line(c),
                            "medals": medal_lines(c), "rules": rule_lines(c), "best": won.get(c["id"])} for c in CHALLENGES]}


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
        clubs = [t for t in _teams(s) if t != _uid(s)]
        rng.shuffle(clubs)
        try:
            from app.sim_engine.trades.trade_pick_registry import ensure_draft_pick_registry, transfer_pick

            ensure_draft_pick_registry(league, start_year=year + 1)
            reg = league.draft_pick_registry
            gone = [r for r in reg.values() if str(r.get("current_owner_team_id")) == _uid(s) and int(r.get("round") or 9) <= 2 and int(r.get("year") or 0) <= year + 3]
            for i, r in enumerate(gone):
                transfer_pick(league, str(r["pick_id"]), clubs[i % len(clubs)])
            notes.append(f"{len(gone)} first and second round picks are gone")
        except Exception:
            _log.exception("challenge picks could not be moved")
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
    limit = float(c["rules"].get("budget") or 0) * cap
    if kind == "cheap" or limit or kind == "jail":
        top = limit - 1.0 if limit else cap - 0.2
        for p in sorted(team.roster, key=lambda p: -_hit(p)):
            if pay() <= top:
                break
            if kind == "jail" and any(p.name in n for n in notes):
                continue
            want = _hit(p)
            _swap(s, p, lambda q: _ovr(q) - 3.0 * _hit(q) if _hit(q) < want - 1.0 and _hit(q) >= 0 else None, used)
    return notes


def begin(s: Any, cid: str) -> None:
    c = BY_ID.get(str(cid or ""))
    if c is None:
        raise ValueError("That challenge does not exist.")
    s.challenge = {"id": c["id"], "team_id": _uid(s), "start": int(s.season_calendar_year), "status": "on", "log": [], "notes": []}
    if c["setup"] or c["rules"].get("budget"):
        from services import contract_economy as ce
        from services import franchise_sim as fs
        from services.fantasy_draft import _rebuild

        s.challenge["notes"] = _setup(s, str(c["setup"] or "cheap"), c)
        _rebuild(s, {}, ce, fs, s.sim.league)
    _stamp(s)
    _tell(s, "start", f"Challenge: {c['title']}", f"{c['pitch']} {goal_line(c)}.", "See the rules")


def _stamp(s: Any) -> None:
    """The signing code only sees the league, so the rules travel with it."""
    st = getattr(s, "challenge", None)
    on = bool(st) and st["status"] == "on"
    s.sim.league._challenge = {"team": st["team_id"], "rules": dict(BY_ID[st["id"]]["rules"])} if on else None


def _tell(s: Any, key: str, title: str, text: str, button: str, tone: str = "info") -> None:
    from services.gm_career import _popup

    _popup(s, f"ch:{key}", title, text, button, tone)


# ------------------------------------------------------------------ the rules
def _limit(league: Any, team: Any, share: float) -> float:
    from services import contract_economy as ce

    return share * float(ce.get_team_cap_snapshot_full(team, league)["upper_limit_m"])


def _pay(league: Any, team: Any) -> float:
    from services import contract_economy as ce

    return float(ce.get_team_cap_snapshot_full(team, league)["total_cap_hit_m"])


def block_signing(league: Any, team: Any, player: Any, aav_m: float = 0.0) -> str:
    """Why the challenge forbids this deal ("" = allowed). Own players may always be kept."""
    ch = getattr(league, "_challenge", None)
    if not ch or str(getattr(team, "team_id", "")) != str(ch["team"]):
        return ""
    r = ch["rules"]
    own = any(player is q for a in ("roster", "ahl_roster", "echl_roster", "prospect_pool") for q in (getattr(team, a, None) or []))
    if not own and r.get("no_signings"):
        return "Challenge rule: no free agents, offer sheets or waiver claims."
    if not own and r.get("max_age") and _age(player) > int(r["max_age"]):
        return f"Challenge rule: new players must be {r['max_age']} or younger. This one is {_age(player)}."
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
    r = BY_ID[st["id"]]["rules"]
    if r.get("no_trades"):
        return "Challenge rule: no trades."
    if not (r.get("max_age") or r.get("budget")):
        return ""
    uid, teams = _uid(s), _teams(s)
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
            if r.get("max_age") and _age(p) > int(r["max_age"]):
                return f"Challenge rule: new players must be {r['max_age']} or younger. {p.name} is {_age(p)}."
    if r.get("budget") and delta > 0.01:
        top = _limit(s.sim.league, teams[uid], float(r["budget"]))
        pay = _pay(s.sim.league, teams[uid]) + delta
        if pay > top + 0.01:
            return f"Challenge rule: payroll must stay under ${top:.1f}M. This trade takes it to ${pay:.1f}M."
    return ""


# ------------------------------------------------------------------ judging
def _verdict(c: Dict[str, Any], log: List[Dict[str, Any]]) -> Optional[str]:
    """A medal, "lost", or None while it is still open."""
    n, cups = len(log), sum(x["cup"] for x in log)
    if c["goal"] == "streak":
        if not log[-1]["made"]:
            return "lost"
        return None if n < last_season(c) else "gold" if cups >= 2 else "silver" if cups else "bronze"
    done = cups >= 3 if c["goal"] == "cups3" else bool(cups) if c["goal"] == "cup" else any(x["rounds"] >= 2 for x in log)
    if done:
        return next(m for m, by in zip(("gold", "silver", "bronze"), c["by"]) if n <= by)
    if n >= last_season(c) or (c["goal"] == "cups3" and 3 - cups > last_season(c) - n):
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
                      "made": bool(a["made"] or a["cup"]), "rounds": int(a["rounds"]), "pts": a["pts"]})
    c = BY_ID[st["id"]]
    v = _verdict(c, st["log"])
    left = last_season(c) - len(st["log"])
    if v is None:
        _tell(s, "year", f"{c['title']}: {left} season{'' if left == 1 else 's'} left", f"{a['text']}. {goal_line(c)}.", "See where you stand")
        return
    if v == "lost":
        end(s, "lost", f"{a['text']}.")
        return
    st.update(status="won", medal=v)
    _keep(c["id"], {"medal": v, "club": _abbr(_teams(s)[_uid(s)]), "seasons": len(st["log"])})
    _stamp(s)
    n = len(st["log"])
    _tell(s, "won", f"{v.capitalize()} medal: {c['title']}", f"Done in {n} season{'' if n == 1 else 's'}. The house rules are off. Keep playing.", "See your medal", "success")


def end(s: Any, status: str, why: str) -> None:
    st = getattr(s, "challenge", None)
    if not st or st["status"] != "on":
        return
    st.update(status=status, why=why)
    _stamp(s)
    _tell(s, "lost", f"Challenge over: {BY_ID[st['id']]['title']}", f"{why} The house rules are off. You can keep playing this franchise.", "See how far you got", "warning")


def check_club(s: Any) -> None:
    """Daily: a new club or an empty office ends it."""
    st = getattr(s, "challenge", None)
    if not st or st["status"] != "on":
        return
    if st["team_id"] != _uid(s):
        end(s, "lost", "You left the club.")
    elif (getattr(s, "gm_job", None) or {}).get("status") == "fired":
        end(s, "lost", "The owner let you go.")
    elif not getattr(s.sim.league, "_challenge", None):
        _stamp(s)


def payload(s: Any) -> Optional[Dict[str, Any]]:
    st = getattr(s, "challenge", None)
    if not st:
        return None
    c = BY_ID[st["id"]]
    team = _teams(s).get(_uid(s))
    share = float(c["rules"].get("budget") or 0)
    top = _limit(s.sim.league, team, share) if share and st["status"] == "on" else 0.0
    n = len(st["log"])
    return {"id": c["id"], "title": c["title"], "stars": c["stars"], "pitch": c["pitch"], "goal": goal_line(c), "rules": rule_lines(c, top) if st["status"] == "on" else [],
            "medals": medal_lines(c), "status": st["status"], "medal": st.get("medal"), "why": st.get("why"), "season": min(last_season(c), n + 1), "of": last_season(c),
            "log": st["log"], "cups": sum(x["cup"] for x in st["log"]), "notes": st.get("notes") or [], "pay": round(_pay(s.sim.league, team), 1) if top else None, "limit": round(top, 1) or None}
