"""Agents: five people who represent every player, and what they think of you.

Who represents whom, and the trust number, live in app.sim_engine.franchise.player_agent_engine.
Trust already moves an agent's clients when they weigh your offers (negotiation_meetings).
This file makes trust move with what you really do, and gives it a use:

  favours   an agent asks you to help a client; you earn a favour if you do it in time
  calling   spend a favour: a cheaper ask, or an unhappy client who takes back his trade demand
  word      an agent who trusts you tells you what his clients on other clubs would want
  pairs     two free agents with the same agent who would like to sign together

State: ``session.agent_desk`` {"log", "owed", "ask", "jobs", "seen", "pairs", "next"}.
"""
from __future__ import annotations

import logging
import random
import zlib
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

START = 0.55          # where every agent starts; trust drifts back here
TALKS = 0.68          # from here an agent tells you things
ASK_EVERY = 34        # days between favours asked
JOB_DAYS = 30         # days you get to do one
PAIR_POINTS = 10.0    # interest from signing a free agent's friend first

LOOKS = {
    "carter": "Pushes hard on money. Talks to the press when he is not happy.",
    "walsh": "Patient and private. Wants long, safe contracts.",
    "kim": "Plays clubs against each other. Fair once a deal is close.",
    "rossi": "Calm. Wants a fair deal and a good story.",
    "blake": "Demands a lot and loses patience fast. Always asks for trade protection.",
}


def _ce():
    from services import contract_economy as ce

    return ce


def _pa():
    from app.sim_engine.franchise import player_agent_engine as pa

    return pa


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _day(s: Any) -> int:
    """Days on one long count, so a summer or a new season never confuses a deadline."""
    return int(getattr(s, "season_calendar_year", 0) or 0) * 400 + int(getattr(s, "calendar_cursor", 0) or 0)


def _league(s: Any) -> Any:
    return getattr(getattr(s, "sim", None), "league", None)


def _team(s: Any) -> Any:
    return (getattr(s, "team_by_id", None) or {}).get(_uid(s))


def _org(t: Any) -> List[Any]:
    return [p for a in ("roster", "ahl_roster", "injured_reserve") for p in (getattr(t, a, None) or [])]


def _agent(p: Any, s: Any = None) -> str:
    return str((_pa().ensure_player_agent(p, s) or {}).get("id") or "")


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "agent_desk", None)
    if not isinstance(st, dict):
        st = {}
        s.agent_desk = st
    for k, v in (("log", []), ("owed", {}), ("ask", None), ("jobs", []), ("pairs", []), ("next", 0), ("trades", None)):
        st.setdefault(k, v)
    return st


def trust(s: Any, aid: str) -> float:
    return float(_pa().get_agent_gm_relationship(s, aid).get("agent_gm_trust", START))


def move(s: Any, aid: str, delta: float, text: str) -> None:
    rel = _pa().get_agent_gm_relationship(s, aid)
    before = float(rel.get("agent_gm_trust", START))
    rel["agent_gm_trust"] = max(0.05, min(0.95, before + delta))
    pts = round((rel["agent_gm_trust"] - before) * 100)
    if pts:
        st = state(s)
        st["log"] = ([{"agent": aid, "text": text, "points": pts, "season": int(getattr(s, "season_calendar_year", 0) or 0)}] + st["log"])[:80]


def _popup(s: Any, key: str, headline: str, body: str, button: str = "Open agents", tone: str = "info") -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"agent:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Agents", "theme": tone, "event_type": "agent_desk",
                                 "summer": str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs"),
                                 "actions": [{"id": "open_agents", "label": button}]})
    except Exception:
        _log.debug("agent popup failed", exc_info=True)


# ------------------------------------------------------------------ what you do, as they see it
def after_contract(s: Any, action: str, body: Dict[str, Any], result: Dict[str, Any], player: Any) -> None:
    """Called after every contract action you take."""
    if player is None or not isinstance(result, dict):
        return
    name = _ce()._player_name(player)
    aid = _agent(player, s)
    status = str(result.get("status") or "")
    ovr = _ce()._player_ovr(player)
    if action in ("offer", "re-sign", "sign-free-agent"):
        aav = float(body.get("aav_m") or 0.0)
        ev = result.get("evaluation") if isinstance(result.get("evaluation"), dict) else {}
        want = float(ev.get("want_aav_m") or result.get("want_aav_m") or 0.0)
        if status == "accepted" or (result.get("ok") and status == "signed"):
            if ovr < 74 and aav <= 1.0:
                move(s, aid, 0.01, f"You gave {name} a contract")
            elif want and aav < want * 0.88:
                move(s, aid, -0.03, f"You squeezed {name} down to ${aav:.1f}M")
            elif want and aav > want * 1.08:
                move(s, aid, 0.05, f"You paid {name} more than he asked for")
            else:
                move(s, aid, 0.04, f"You signed {name} to a fair deal")
            _pair_signed(s, player)
        elif want and aav and aav < want * 0.72 and status in ("rejected", "countered", "counter", ""):
            st = state(s)
            key = f"{_ce()._player_id(player)}:{_day(s) // 14}"
            if key not in st.setdefault("low", []):  # one insult per player every two weeks
                st["low"] = (st["low"] + [key])[-40:]
                move(s, aid, -0.03, f"You offered {name} far less than he asked for")
    elif action == "buyout" and result.get("ok"):
        move(s, aid, -0.08, f"You bought out {name}")
    elif action == "waive" and result.get("ok") and ovr >= 76:
        move(s, aid, -0.03, f"You put {name} on waivers")


def _scan_trades(s: Any, st: Dict[str, Any]) -> None:
    hist = list(getattr(_league(s), "trade_history", None) or [])
    ids = [str(r.get("trade_id")) for r in hist if isinstance(r, dict)]
    last = st["trades"]
    st["trades"] = ids[-1] if ids else ""
    if last is None or not ids or last == ids[-1]:
        return
    fresh = hist[ids.index(last) + 1:] if last in ids else hist[-3:]
    lg = _league(s)
    for r in fresh:
        for m in r.get("moved_players") or []:
            if str(m.get("source_team_id")) != _uid(s):
                continue
            p, _t = _ce()._find_player_in_league(lg, str(m.get("asset_id") or ""))
            if p is None:
                continue
            name = _ce()._player_name(p)
            log = [x for x in getattr(p, "transactions", None) or [] if isinstance(x, dict)]
            sea = int(getattr(s, "season_calendar_year", 0) or 0)
            signed = next((x for x in reversed(log) if x.get("type") == "signing"), None)
            wanted = str((st.get("wanted_out") or {}).get(str(m.get("asset_id")))) == "1" or any(j["kind"] == "move" and j["player_id"] == str(m.get("asset_id")) for j in st["jobs"])
            if wanted:
                move(s, _agent(p, s), 0.05, f"{name} wanted out and you found him a club")
            elif signed and str(signed.get("team_id") or "") == _uid(s) and int(signed.get("season") or 0) >= sea - 1 and _ce()._player_ovr(p) >= 78:
                move(s, _agent(p, s), -0.06, f"You traded {name} soon after signing him")
            else:
                move(s, _agent(p, s), -0.01, f"You traded {name}")


def _wants_out(s: Any) -> Dict[str, str]:
    from services.trade_demand_engine import ensure_trade_demands

    rows = ensure_trade_demands(s) or {}
    return {str(k): "1" for k, v in rows.items() if isinstance(v, dict) and str(v.get("status") or "active") in ("open", "summer_pending", "crisis_expired")}


# ------------------------------------------------------------------ favours
def _gp(s: Any, pid: str) -> int:
    return int(((getattr(s, "player_season_stats", None) or {}).get(pid) or {}).get("gp") or 0)


def _find_ask(s: Any, st: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One real problem one of their clients has today."""
    ce, t, lg = _ce(), _team(s), _league(s)
    if t is None:
        return None
    rng = random.Random(zlib.crc32(f"{getattr(s, 'session_id', '')}|{_day(s)}|agents".encode()))
    busy = {j["player_id"] for j in st["jobs"]}
    out: List[Tuple[float, Dict[str, Any]]] = []
    roster = [p for p in getattr(t, "roster", None) or []]
    worst: Dict[str, float] = {}
    for p in roster:
        b = _group(p)
        worst[b] = min(worst.get(b, 99.0), ce._player_ovr(p))

    def add(p: Any, kind: str, text: str, need: str, weight: float) -> None:
        pid = str(ce._player_id(p))
        if pid and pid not in busy:
            out.append((weight * rng.uniform(0.5, 1.0), {"kind": kind, "player_id": pid, "player": ce._player_name(p), "agent": _agent(p, s), "text": text, "need": need,
                                                         "ovr": round(ce._player_ovr(p)), "gp0": _gp(s, pid)}))

    for p in getattr(t, "ahl_roster", None) or []:
        if ce._player_age(p) <= 25 and _group(p) != "G" and ce._player_ovr(p) >= worst.get(_group(p), 99.0) - 4 and not _hurt(p):
            add(p, "callup", f"{ce._player_name(p)} is ready. He needs to show it in the NHL.", f"Play {ce._player_name(p)} in 3 NHL games", 1.0)
    skaters = sorted((p for p in roster if _group(p) != "G"), key=ce._player_ovr)
    for p in skaters[:5]:
        if ce._player_age(p) >= 26 and ce._player_ovr(p) >= 76:
            add(p, "move", f"{ce._player_name(p)} hardly matters on your club. He wants a team that needs him.", f"Find {ce._player_name(p)} a new club", 0.7)
    for p in list(getattr(lg, "free_agents", None) or [])[:400]:
        if 72 <= ce._player_ovr(p) <= 79 and ce._player_age(p) <= 34 and not _hurt(p):
            add(p, "sign", f"{ce._player_name(p)} is still without a club. Any contract would do.", f"Sign {ce._player_name(p)}", 0.55)
    if not out:
        return None
    return max(out, key=lambda x: x[0])[1]


def _group(p: Any) -> str:
    b = str(_ce()._position_bucket(p) or "").upper()
    return "G" if b.startswith("G") else "D" if "D" in b else "F"


def _hurt(p: Any) -> bool:
    from services.international_tournaments import hurt_games

    return hurt_games(p) > 0


def _done(s: Any, j: Dict[str, Any]) -> Optional[bool]:
    """True: kept. False: can no longer be kept. None: still open."""
    t = _team(s)
    mine = {str(_ce()._player_id(p)) for p in _org(t)}
    if j["kind"] == "callup":
        if j["player_id"] not in mine:
            return False
        return True if _gp(s, j["player_id"]) >= int(j["gp0"]) + 3 else None
    if j["kind"] == "move":
        return True if j["player_id"] not in mine else None
    if j["player_id"] in mine:
        return True
    p, owner = _ce()._find_player_in_league(_league(s), j["player_id"])
    return False if owner is not None else None  # another club signed him: nobody's fault


def tick(s: Any) -> None:
    """Once a league day."""
    st = state(s)
    if _team(s) is None:
        return
    _scan_trades(s, st)
    st["wanted_out"] = _wants_out(s)
    now = _day(s)
    left = []
    for j in st["jobs"]:
        r = _done(s, j)
        if r is True:
            st["owed"][j["agent"]] = min(3, int(st["owed"].get(j["agent"]) or 0) + 1)
            move(s, j["agent"], 0.06, f"You kept your word about {j['player']}")
            _popup(s, f"kept:{j['player_id']}:{j['due']}", f"{agent_name(j['agent'])} owes you one", f"You did what you promised for {j['player']}. Use the favour when you need it.", tone="good")
        elif r is False:
            if j["kind"] == "callup":
                move(s, j["agent"], -0.06, f"You sent {j['player']} away after promising him games")
        elif now >= j["due"]:
            move(s, j["agent"], -0.10, f"You broke your word about {j['player']}")
            _popup(s, f"broke:{j['player_id']}:{j['due']}", f"{agent_name(j['agent'])} will remember this", f"You promised to help {j['player']} and did not. The other clients will hear about it.", tone="danger")
        else:
            left.append(j)
    st["jobs"] = left
    ask = st["ask"]
    if ask and now >= ask["until"]:
        st["ask"] = None
    if str(getattr(s, "phase", "")) == "regular" and not st["ask"] and now >= st["next"]:
        cur = int(getattr(s, "calendar_cursor", 0) or 0)
        st["next"] = now + (ASK_EVERY if st["next"] else 12)
        if 40 < cur < 170 and len(st["jobs"]) < 2:  # a promise must be keepable before the season ends
            a = _find_ask(s, st)
            if a:
                st["ask"] = {**a, "until": now + 10}
                _popup(s, f"ask:{a['player_id']}:{now}", f"{agent_name(a['agent'])} asks for a favour", f"{a['text']} {a['need']} within {JOB_DAYS} days and {_he(a['agent'])['he']} owes you one.", "Answer")
    if now % 30 == 0:
        for aid in _pa().AGENT_IDS:  # old grudges and old kindness both fade
            rel = _pa().get_agent_gm_relationship(s, aid)
            v = float(rel.get("agent_gm_trust", START))
            rel["agent_gm_trust"] = v + (START - v) * 0.03


def agent_name(aid: str) -> str:
    return str((_pa()._AGENT_BY_ID.get(aid) or {}).get("name") or "His agent")


# ------------------------------------------------------------------ friends in free agency
def on_free_agency(s: Any) -> None:
    """Pairs of good free agents with one agent who played together, or come from one country."""
    ce, lg, st = _ce(), _league(s), state(s)
    st["pairs"] = []
    pool = sorted((p for p in getattr(lg, "free_agents", None) or [] if ce._player_ovr(p) >= 78), key=lambda p: -ce._player_ovr(p))[:70]
    for p in list(getattr(lg, "free_agents", None) or []):
        if getattr(p, "_agent_pair", None):
            p._agent_pair = None
    used = set()
    for i, a in enumerate(pool):
        if id(a) in used or len(st["pairs"]) >= 4:
            continue
        for b in pool[i + 1:]:
            if id(b) in used or _agent(a, s) != _agent(b, s):
                continue
            old = [str(getattr(p, "ufa_from_team_id", "") or "") for p in (a, b)]
            why = "They played together last season" if old[0] and old[0] == old[1] else ""
            if not why and _country(a) and _country(a) == _country(b) and _country(a) not in ("Canada", "United States", "USA"):
                why = f"Both are from {_country(a)}"
            if not why:
                continue
            ids = [str(ce._player_id(p)) for p in (a, b)]
            a._agent_pair, b._agent_pair = {"id": ids[1], "name": ce._player_name(b)}, {"id": ids[0], "name": ce._player_name(a)}
            st["pairs"].append({"agent": _agent(a, s), "why": why, "players": [{"id": x, "name": ce._player_name(p), "ovr": round(ce._player_ovr(p))} for x, p in zip(ids, (a, b))]})
            used |= {id(a), id(b)}
            break


def _country(p: Any) -> str:
    return str(getattr(getattr(p, "identity", None), "birth_country", "") or "").strip()


def pair_factor(player: Any, team: Any) -> Tuple[str, float]:
    """(words, interest points) when his friend has just signed with this club."""
    pr = getattr(player, "_agent_pair", None)
    if not isinstance(pr, dict):
        return "", 0.0
    if any(str(getattr(p, "id", "")) == pr["id"] for a in ("roster", "ahl_roster") for p in getattr(team, a, None) or []):
        return f"His friend {pr['name']} just signed there", PAIR_POINTS
    return "", 0.0


def _pair_signed(s: Any, p: Any) -> None:
    pr = getattr(p, "_agent_pair", None)
    if isinstance(pr, dict):
        _popup(s, f"pair:{pr['id']}:{getattr(s, 'season_calendar_year', 0)}", f"{pr['name']} wants to join him",
               f"{_ce()._player_name(p)} signed with you, and his friend {pr['name']} is much keener now. They share an agent, {agent_name(_agent(p, s))}.", "Open agents", "good")


# ------------------------------------------------------------------ the desk
def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = state(s)
    do = str(body.get("do") or "")
    ce = _ce()
    if do in ("promise", "refuse"):
        a = st["ask"]
        if not a:
            return {"ok": False, "message": "Nobody is asking for a favour right now."}
        st["ask"] = None
        if do == "refuse":
            move(s, a["agent"], -0.02, f"You would not help {a['player']}")
            return {"ok": True, "message": f"{agent_name(a['agent'])} understands, but will remember."}
        st["jobs"].append({**{k: v for k, v in a.items() if k != "until"}, "due": _day(s) + JOB_DAYS})
        return {"ok": True, "message": f"You gave your word. You have {JOB_DAYS} days."}
    aid = str(body.get("agent") or "")
    if do in ("discount", "calm"):
        if int(st["owed"].get(aid) or 0) <= 0:
            return {"ok": False, "message": "This agent does not owe you a favour."}
        p, _owner = ce._find_player_in_league(_league(s), str(body.get("player_id") or ""))
        if p is None or _agent(p, s) != aid:
            return {"ok": False, "message": "This agent does not represent that player."}
        name = ce._player_name(p)
        if do == "calm":
            from services.trade_demand_engine import clear_trade_demand

            pid = str(ce._player_id(p))
            if pid not in _wants_out(s) or pid not in {str(ce._player_id(x)) for x in _org(_team(s))}:
                return {"ok": False, "message": f"{name} is not asking to leave your club."}
            clear_trade_demand(s, pid, resolution="agent_favour")
            msg = f"{agent_name(aid)} talked to {name}. He takes back his trade demand."
        else:
            from services.negotiation_meetings import _contract_expiry

            p._agent_favour_shift = {"team_id": _uid(s), "pct": -10.0, "expiry": _contract_expiry(p)}
            msg = f"{name} will now ask your club for 10% less."
        st["owed"][aid] -= 1
        st["log"] = ([{"agent": aid, "text": f"You used a favour on {name}", "points": 0, "season": int(getattr(s, "season_calendar_year", 0) or 0)}] + st["log"])[:80]
        return {"ok": True, "message": msg}
    return {"ok": False, "message": "Unknown request."}


def _he(aid: str) -> Dict[str, str]:
    return {"he": "she", "his": "her", "him": "her"} if aid == "walsh" else {"he": "he", "his": "his", "him": "him"}


def _word(v: float) -> str:
    return "Trusts you completely" if v >= 0.8 else "Likes you" if v >= TALKS else "Neutral" if v >= 0.45 else "Does not trust you" if v >= 0.3 else "Cannot stand you"


def _left(p: Any) -> int:
    return int(_ce()._get(_ce()._get(p, "contract", None), "years_remaining", 0) or 0)


def _tips(s: Any, aid: str, clients: List[Tuple[Any, Any]]) -> List[Dict[str, Any]]:
    """What his clients on other clubs would really want from you. Same numbers the talks use."""
    ce, t = _ce(), _team(s)
    rows = [(p, o) for p, o in clients if o is not t and _left(p) == 1 and ce._player_ovr(p) >= 82 and ce._player_age(p) >= 26]
    rows.sort(key=lambda x: -ce._player_ovr(x[0]))
    out = []
    for p, o in rows[:4]:
        try:
            d = ce.compute_player_demand(p, t, _league(s), context="ufa")
            f = ce.player_destination_factors(p, t, _league(s), own_club=False)
        except Exception:
            _log.debug("agent tip failed", exc_info=True)
            continue
        fs = sorted(f.get("factors") or [], key=lambda r: -r["effect"])
        good = next((r["label"] for r in fs if r["effect"] > 0), "")
        bad = next((r["label"] for r in reversed(fs) if r["effect"] < 0), "")
        out.append({"id": str(ce._player_id(p)), "name": ce._player_name(p), "ovr": round(ce._player_ovr(p)), "club": str(getattr(o, "abbreviation", "") or getattr(o, "abbr", "") or getattr(o, "name", "")),
                    "want": round(float(d["want_aav_m"]), 1), "years": int(d["want_years"]), "good": good, "bad": bad, "no": bool(f.get("dealbreaker"))})
    return out


def payload(s: Any) -> Dict[str, Any]:
    ce, st, lg, t = _ce(), state(s), _league(s), _team(s)
    now = _day(s)
    by: Dict[str, List[Tuple[Any, Any]]] = {a: [] for a in _pa().AGENT_IDS}
    for tm in getattr(lg, "teams", None) or []:
        for p in getattr(tm, "roster", None) or []:
            by.setdefault(_agent(p, s), []).append((p, tm))
    out_ids = _wants_out(s)
    agents = []
    for aid, clients in by.items():
        base = _pa()._AGENT_BY_ID.get(aid) or {}
        v = trust(s, aid)
        rel = _pa().get_agent_gm_relationship(s, aid)
        mine = sorted((p for p, o in clients if o is t), key=lambda p: -ce._player_ovr(p))
        stars = sorted((c for c in clients if c[1] is not t), key=lambda c: -ce._player_ovr(c[0]))[:5]
        agents.append({
            "id": aid, "name": base.get("name"), "agency": base.get("agency"), "w": _he(aid), "look": LOOKS.get(aid, ""), "trust": round(v * 100), "word": _word(v), "clients": len(clients),
            "effect": round((v - START) * 25), "owed": int(st["owed"].get(aid) or 0),
            "yours": [{"id": str(ce._player_id(p)), "name": ce._player_name(p), "ovr": round(ce._player_ovr(p)), "years": _left(p), "out": str(ce._player_id(p)) in out_ids} for p in mine],
            "stars": [{"name": ce._player_name(p), "ovr": round(ce._player_ovr(p)), "club": str(getattr(o, "abbreviation", "") or getattr(o, "abbr", "") or getattr(o, "name", ""))} for p, o in stars],
            "talks": v >= TALKS, "tips": _tips(s, aid, clients) if v >= TALKS else [], "need": round(TALKS * 100),
            "log": [r for r in st["log"] if r["agent"] == aid][:6]})
        rel.setdefault("contracts_completed", 0)
    agents.sort(key=lambda a: (-a["trust"], a["name"]))
    fa = []
    if str(getattr(s, "offseason_stage", "") or "") == "free_agency":
        free = {str(ce._player_id(p)) for p in getattr(lg, "free_agents", None) or []}
        mine_ids = {str(ce._player_id(p)) for p in _org(t)}
        for pr in st["pairs"]:
            rows = [{**p, "state": "free" if p["id"] in free else "yours" if p["id"] in mine_ids else "gone"} for p in pr["players"]]
            if any(r["state"] == "free" for r in rows) and not any(r["state"] == "gone" for r in rows):
                fa.append({**pr, "agent_name": agent_name(pr["agent"]), "players": rows})
    ask = st["ask"]
    return {"agents": agents, "pairs": fa, "ask": {**ask, "agent_name": agent_name(ask["agent"]), "w": _he(ask["agent"]), "days": max(0, ask["until"] - now)} if ask else None, "job_days": JOB_DAYS,
            "jobs": [{**j, "agent_name": agent_name(j["agent"]), "days": max(0, j["due"] - now), "played": max(0, _gp(s, j["player_id"]) - int(j["gp0"])) if j["kind"] == "callup" else None} for j in st["jobs"]]}
