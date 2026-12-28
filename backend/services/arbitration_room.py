"""The arbitration hearing: you argue that your own player is worth less, and he is in the room.

You bring a number, two comparable players and up to two points about him. His agent does the same.
The arbitrator lands between the two numbers. The old one-click award is the middle of the road:
a good case moves it your way, a bad one moves it to him. What you say about him is remembered.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

NUMBERS = {"low": ("Go low", 0.80), "fair": ("A fair number", 0.92), "close": ("Close to his", 1.0)}
SCAR_YEARS = 3


def _ce():
    from services import contract_economy as ce

    return ce


def _clamp(v: float, a: float, b: float) -> float:
    return max(a, min(b, v))


def _team(s: Any) -> Any:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}.get(str(getattr(s, "user_team_id", "") or ""))


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _file(s: Any, pid: str) -> Tuple[Any, Dict[str, Any], Any]:
    ce = _ce()
    team = _team(s)
    entry = ce.find_rfa_rights(team, pid) if team is not None else None
    if not entry or not entry.get("arbitration_filed"):
        raise ValueError("There is no hearing for this player.")
    p = ce.resolve_rfa_player(entry, s.sim.league)
    if p is None:
        raise ValueError("That player is gone.")
    return team, entry, p


def _stat(s: Any, p: Any) -> Dict[str, Any]:
    return dict((getattr(s, "player_season_stats", None) or {}).get(str(getattr(p, "id", ""))) or {})


def _sv(r: Dict[str, Any]) -> Optional[float]:
    sa = int(r.get("goalie_shots_against") or r.get("shots_against") or 0)
    return 1.0 - int(r.get("goalie_ga") or r.get("ga") or 0) / sa if sa >= 250 else None


def _peers(s: Any, p: Any, pay: float) -> List[Any]:
    """Players at his position who already earn about what he asks for."""
    ce = _ce()
    b = ce._position_bucket(p)
    men = [(abs(float(ce.player_cap_hit_millions(q) or 0) - pay), q) for t in s.sim.league.teams for q in t.roster if q is not p and ce._position_bucket(q) == b]
    return [q for d, q in sorted(men, key=lambda x: x[0])[:20] if d <= max(1.2, pay * 0.3)]


def _points(s: Any, p: Any, ask: float) -> List[Dict[str, Any]]:
    """Everything that can be said about him. ``s`` 0-1 is how true it is, ``hurt`` what it costs you."""
    ce = _ce()
    r = _stat(s, p)
    gp = int(r.get("gp") or 0)
    out: List[Dict[str, Any]] = []

    def add(key: str, title: str, fact: str, power: float, hurt: int) -> None:
        out.append({"key": key, "title": title, "fact": fact, "s": round(_clamp(power, -0.6, 1.0), 2), "hurt": hurt})

    peers = _peers(s, p, ask)
    if ce._position_bucket(p) == "G":
        mine = _sv(r)
        others = [x for x in (_sv(_stat(s, q)) for q in peers) if x]
        if mine and others:
            avg = sum(others) / len(others)
            add("numbers", "He stops too few shots", f"{mine:.3f} save percentage. Goalies who earn ${ask:.1f}M average {avg:.3f}".replace("0.", "."), (avg - mine) * 70, 3)
        add("games", "He does not play enough", f"{gp} NHL games in goal", (45 - gp) / 30, 2)
    else:
        pts = int(r.get("pts") or 0)
        rate = [82.0 * int(x.get("pts") or 0) / int(x["gp"]) for x in (_stat(s, q) for q in peers) if int(x.get("gp") or 0) >= 30]
        if gp >= 15 and rate:
            avg, me = sum(rate) / len(rate), 82.0 * pts / gp
            add("numbers", "He does not score like that", f"{pts} points in {gp} games. Players who earn ${ask:.1f}M score {avg:.0f} in a full season", (avg - me) / 22, 3)
        add("games", "He misses games", f"He played {gp} of 84", (76 - gp) / 32, 2)
        pm = int(r.get("plus_minus") or 0)
        add("defence", "He costs you goals", f"{'+' if pm > 0 else ''}{pm} plus/minus", (-pm - 4) / 18, 4)
        pp = int(r.get("ppg") or 0) + int(r.get("ppa") or 0)
        if pts >= 20:
            add("pp", "The power play makes him look good", f"{pp} of his {pts} points came with a man more", (pp / pts - 0.27) / 0.18, 3)
        sog, g = int(r.get("sog") or 0), int(r.get("g") or 0)
        if sog >= 70 and g >= 8:
            add("luck", "He got lucky", f"{100 * g / sog:.0f}% of his shots went in. Most players score on 11%", (g / sog - 0.125) / 0.06, 2)
        pim = int(r.get("pim") or 0)
        if pim >= 30:
            add("box", "He takes bad penalties", f"{pim} penalty minutes", (pim - 45) / 50, 4)
    try:
        snap = ce.get_team_cap_snapshot_full(_team(s), s.sim.league, s.sim, season_year=_season(s))
        room = float(snap.get("usable_cap_space_m") or 0)
        add("cap", "We have no room", f"${room:.1f}M left under the cap" if room >= 0 else f"${-room:.1f}M over the cap already", 0.30 - room / 60, 0)
    except Exception:
        _log.debug("cap point skipped", exc_info=True)
    add("kind", "Praise him, talk about the pay scale", "Nothing bad about him. It moves the number a little", 0.22, 0)
    return out


def _worth_showing(pts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A point that is plainly false only wastes your time. One or two stay in as a trap."""
    out = sorted(pts, key=lambda x: -x["s"])
    keep = [x for x in out if x["s"] > -0.25]
    return sorted(keep if len(keep) >= 4 else out[:4], key=lambda x: x["title"])


def _comps(s: Any, p: Any, ask: float) -> List[Dict[str, Any]]:
    """Six names to choose two from. Two of them look good on paper and do not hold up."""
    ce = _ce()
    rows = []
    b, age, ovr = ce._position_bucket(p), ce._player_age(p), ce._player_ovr(p)
    for t in s.sim.league.teams:
        for q in t.roster:
            if q is p or ce._position_bucket(q) != b:
                continue
            pay = float(ce.player_cap_hit_millions(q) or 0)
            da, dv = abs(ce._player_age(q) - age), abs(ce._player_ovr(q) - ovr)
            c = getattr(q, "contract", None)
            src = str(ce._get(c, "source", "") or "").lower() if c is not None else ""
            if pay <= 1.0 or da > 6 or dv > 8:
                continue
            free = src in ("ufa", "free_agent", "fa")
            fit = _clamp(1.0 - dv * 0.13 - max(0, da - 1) * 0.09 - (0.5 if free else 0), 0.0, 1.0)
            r = _stat(s, q)
            line = (f"{_sv(r):.3f}".lstrip("0") + " save percentage" if _sv(r) else "Barely played") if b == "G" else f"{int(r.get('pts') or 0)} points in {int(r.get('gp') or 0)} games"
            why = "Signed as a free agent, so it does not count" if free else f"{da} years {'older' if ce._player_age(q) > age else 'younger'}" if da >= 4 else "Not the same level of player" if dv > 4.5 else ""
            rows.append({"id": str(q.id), "name": q.identity.name, "team": ce._team_abbrev(t), "age": ce._player_age(q), "ovr": round(ce._player_ovr(q)), "pay": round(pay, 2), "line": line, "fit": round(fit, 2), "why": why, "free": free})
    good = sorted((r for r in rows if r["fit"] >= 0.55), key=lambda r: (-r["fit"], r["name"]))[:8]
    cheap = sorted((r for r in rows if r["fit"] < 0.45), key=lambda r: (r["pay"] - 3 * r["fit"], r["name"]))[:2]
    good.sort(key=lambda r: r["pay"])
    if len(good) > 4:  # cheap ones, dear ones and nothing said about which is which
        good = good[:2] + good[-2:]
    return sorted(good + cheap, key=lambda r: r["pay"])


def _case(s: Any, pid: str) -> Dict[str, Any]:
    ce = _ce()
    team, e, p = _file(s, pid)
    ask = float(e.get("player_ask_m") or 1.0)
    market = float(ce.compute_market_value(p, s.sim.league))
    qo = float(e.get("team_offer_m") or 1.0)
    plain, years = ce.compute_arbitration_award(p, team, s.sim.league, team_offer_m=min(qo, market * 0.9), player_ask_m=ask, season_year=_season(s))
    floor = max(ce.LEAGUE_MINIMUM_AAV_M, float(e.get("previous_aav_m") or 0) * ce.CLUB_ELECTED_FLOOR_PCT if e.get("arbitration_elected_by") == "club" else 0)
    nums = {k: round(_clamp(market * m, floor, ask), 2) for k, (_n, m) in NUMBERS.items()}
    return {"team": team, "e": e, "p": p, "ask": ask, "market": market, "plain": _clamp(float(plain), nums["fair"] + 0.35 * (ask - nums["fair"]), ask), "years": int(e.get("arbitration_term_years") or years), "nums": nums,
            "points": _points(s, p, ask), "comps": _comps(s, p, ask)}


def _agent_case(s: Any, c: Dict[str, Any]) -> Tuple[float, List[str]]:
    """The two best things his agent can say."""
    best = sorted((x for x in c["points"] if x["s"] <= -0.25 and x["key"] in ("numbers", "games", "defence", "box")), key=lambda x: x["s"])[:2]
    say = {"numbers": "He produces more than players on that money", "games": "He never misses a night", "defence": "Your team wins when he is on the ice", "box": "He stays out of trouble"}
    comps = sorted((r for r in c["comps"] if r["fit"] >= 0.55), key=lambda r: -r["pay"])[:1]
    lines = [f"{say[x['key']]}: {x['fact'][0].lower() + x['fact'][1:] if not x['fact'][0].isdigit() else x['fact']}" for x in best]
    if comps:
        lines.append(f"{comps[0]['name']} earns ${comps[0]['pay']:.1f}M, and he is no better")
    return sum(min(0.6, -x["s"]) * 0.13 for x in best) + (0.06 if comps else 0), lines


def rule(s: Any, pid: str, number: str, comps: List[str], points: List[str]) -> Dict[str, Any]:
    c = _case(s, pid)
    club, ask = c["nums"][number], c["ask"]
    width = max(0.25, ask - min(c["nums"].values()))
    value = c["plain"]
    heard: List[Dict[str, Any]] = []
    shift = 0.0
    if number == "low":
        shift += 0.07
        heard.append({"text": f"${club:.1f}M for him", "take": "The arbitrator thinks that number is not serious.", "good": False})
    elif number == "close":
        shift += 0.03
        heard.append({"text": f"${club:.1f}M for him", "take": "Fair. It leaves little to win.", "good": True})
    else:
        shift -= 0.03
        heard.append({"text": f"${club:.1f}M for him", "take": "A serious number.", "good": True})
    by = {r["id"]: r for r in c["comps"]}
    for i in list(dict.fromkeys(comps))[:2]:
        r = by.get(str(i))
        if not r:
            continue
        if r["fit"] < 0.55:
            shift += 0.05
            heard.append({"text": f"{r['name']}, ${r['pay']:.1f}M", "take": f"Thrown out. {r['why'] or 'Not the same level of player'}.", "good": False})
        else:
            pull = _clamp((r["pay"] - value) / width, -0.8, 0.8) * 0.13 * r["fit"]
            shift += pull
            heard.append({"text": f"{r['name']}, ${r['pay']:.1f}M", "take": "A good match. It helps you." if pull < -0.015 else "A good match, but he earns as much. No help." if pull < 0.03 else "A good match, and it helps him, not you.", "good": pull < -0.015})
    pts = {x["key"]: x for x in c["points"]}
    hurt = 0
    for k in list(dict.fromkeys(points))[:2]:
        x = pts.get(str(k))
        if not x:
            continue
        hurt += x["hurt"]
        if x["s"] >= 0.12:
            shift -= 0.12 * x["s"]
            take = "The arbitrator writes that down." if x["s"] >= 0.5 else "It counts a little."
        else:
            shift += 0.05
            take = "The facts say otherwise. It hurts your case."
        heard.append({"text": f"{x['title']}. {x['fact']}", "take": take, "good": x["s"] >= 0.12})
    push, lines = _agent_case(s, c)
    shift += push + 0.02
    rng = random.Random(f"{getattr(s, 'session_id', '')}|arb|{pid}|{_season(s)}")
    shift += rng.uniform(-0.05, 0.05)
    award = round(_clamp(value + shift * width, club, ask), 2)
    return {"award": award, "years": c["years"], "club": club, "ask": ask, "plain": round(value, 2), "heard": heard, "agent": lines, "hurt": hurt}


def _hurt(s: Any, p: Any, hurt: int) -> None:
    from services import agent_desk, player_mourning

    pid = str(p.id)
    if hurt:
        p.arb_scar = {"season": _season(s), "hurt": int(hurt), "team_id": str(getattr(s, "user_team_id", "") or "")}
        player_mourning._morale(s, pid, -1.6 * hurt)
        agent_desk.move(s, agent_desk._agent(p, s), -0.008 * hurt, f"You spoke badly of {p.identity.name} in arbitration")
    else:
        agent_desk.move(s, agent_desk._agent(p, s), 0.01, f"You were decent to {p.identity.name} in arbitration")


def scar(p: Any, season: int) -> int:
    """What is left of it: full at first, gone after three years."""
    x = getattr(p, "arb_scar", None)
    if not isinstance(x, dict):
        return 0
    left = 1.0 - (int(season) - int(x.get("season") or 0)) / SCAR_YEARS
    return int(round(int(x.get("hurt") or 0) * _clamp(left, 0.0, 1.0)))


def payload(s: Any, pid: str) -> Dict[str, Any]:
    ce = _ce()
    c = _case(s, pid)
    e, p = c["e"], c["p"]
    from services.trade_trees import _face as face

    limit = ce.arbitration_walk_away_threshold_m(s.sim.league)
    res = e.get("arb_room") if isinstance(e.get("arb_room"), dict) else None
    settle = round((c["plain"] * 0.8 + c["ask"] * 0.2), 2)
    return {
        "player": {"id": str(p.id), "name": p.identity.name, "pos": ce._player_pos(p), "age": ce._player_age(p), "ovr": round(ce._player_ovr(p)), "face": face(p)},
        "ask": round(c["ask"], 2), "last_pay": round(float(e.get("previous_aav_m") or 0), 2), "years": c["years"],
        "numbers": [{"key": k, "name": NUMBERS[k][0], "m": v} for k, v in c["nums"].items()],
        "comps": [{k: r[k] for k in ("id", "name", "team", "age", "ovr", "pay", "line", "free")} for r in c["comps"]],
        "points": [{"key": x["key"], "title": x["title"], "fact": x["fact"], "hurt": x["hurt"]} for x in _worth_showing(c["points"])],
        "settle": None if res else settle, "result": {**res, "can_walk": e.get("arbitration_elected_by") == "player" and res["award"] >= limit, "limit": round(limit, 2)} if res else None,
    }


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    ce = _ce()
    b = body or {}
    pid, do = str(b.get("player_id") or ""), str(b.get("do") or "")
    team, e, p = _file(s, pid)
    name = p.identity.name
    if do == "argue":
        if e.get("arb_room"):
            raise ValueError("The hearing is over.")
        num = str(b.get("number") or "")
        if num not in NUMBERS:
            raise ValueError("Pick your number first.")
        res = rule(s, pid, num, [str(x) for x in b.get("comps") or []], [str(x) for x in b.get("points") or []])
        e["arb_room"] = res
        e["team_offer_m"] = res["club"]
        _ruling(s, team, e, pid, res["award"], res["years"])
        _hurt(s, p, res["hurt"])
        return payload(s, pid)
    if do == "settle":
        if e.get("arb_room"):
            raise ValueError("The hearing is over.")
        m = payload(s, pid)["settle"]
        _ruling(s, team, e, pid, m, 1 if ce._player_age(p) >= 28 else 2)
        r = ce.execute_arbitration_settle(team, pid, s.sim.league, _season(s), session=s)
        text = f"{name} signs for ${m:.1f}M before the hearing."
    elif do in ("pay", "walk"):
        if not e.get("arb_room"):
            raise ValueError("The hearing comes first.")
        r = ce.execute_arbitration_settle(team, pid, s.sim.league, _season(s), walk_away=do == "walk", session=s)
        text = f"{name} is a free agent." if do == "walk" else f"{name} plays for ${e['arb_room']['award']:.1f}M."
    else:
        raise ValueError("Unknown step.")
    if not r.get("ok"):
        raise ValueError(str(r.get("reason") or "That did not work."))
    if do != "walk":
        ce.append_player_transaction(p, kind="signing", summary=f"{'Settled before' if do == 'settle' else 'Awarded in'} arbitration: ${r['award_aav_m']:.2f}M for {r['award_years']} year{'' if r['award_years'] == 1 else 's'}",
                                     season=_season(s), team_id=str(getattr(s, "user_team_id", "")))
    from services.franchise_offseason import invalidate_offseason_decision_payloads

    invalidate_offseason_decision_payloads(s, reason="arbitration")
    return {"done": True, "message": text}


def _ruling(s: Any, team: Any, e: Dict[str, Any], pid: str, award: float, years: int) -> None:
    """Write the award where the contract code looks for it."""
    ce = _ce()
    limit = ce.arbitration_walk_away_threshold_m(s.sim.league)
    e["arbitration_hearing"] = {
        "player_id": pid, "name": e.get("name"), "elected_by": e.get("arbitration_elected_by"), "team_offer_m": e.get("team_offer_m"), "player_ask_m": e.get("player_ask_m"), "award_aav_m": award,
        "award_years": years, "comparables": [], "comparable_avg_m": None, "walk_away_threshold_m": limit, "walk_away_allowed": e.get("arbitration_elected_by") == "player" and award >= limit, "season_year": _season(s)}
    e["award_aav_m"], e["award_years"] = award, years


def close_open_cases(s: Any) -> List[str]:
    """The summer is over: hearings you never went to are decided without you."""
    ce = _ce()
    team = _team(s)
    out = []
    for e in list(getattr(team, "rfa_rights", None) or []):
        if not isinstance(e, dict) or not e.get("arbitration_filed"):
            continue
        p = ce.resolve_rfa_player(e, s.sim.league)
        r = ce.execute_arbitration_settle(team, str(e.get("player_id")), s.sim.league, _season(s), session=s)
        if r.get("ok") and p is not None:
            line = f"{p.identity.name}: ${r['award_aav_m']:.1f}M for {r['award_years']} year{'' if r['award_years'] == 1 else 's'}"
            ce.append_player_transaction(p, kind="signing", summary=f"Awarded in arbitration: {line.split(': ')[1]}", season=_season(s), team_id=str(getattr(s, "user_team_id", "")))
            out.append(line)
    return out
