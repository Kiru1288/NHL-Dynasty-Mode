"""Nine everyday GM jobs, each living on the screen where it belongs.

plan     Calendar           read the next opponent and pick how to play them
nets     Strategy Board     say who starts which date
stint    Roster Board       three games in the AHL to get a man's legs back
planner  Contracts          four years of cap, before you change anything
mock     Draft Class        run the lottery as it stands today
chase    Stats              who is closing in on a round number
appeal   League Operations  fight a suspension
watch    Free Agency        name your price and be told when he gets there
letter   Storylines         promise the fans one thing, and be held to it

State: ``session.gm_desks`` (plain dict). ``tick`` runs once a day beside the other desks; ``plan_edge`` is asked once per game.
"""
from __future__ import annotations

import datetime as _dt
import logging
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

EDGE_RIGHT, EDGE_WRONG = 0.14, -0.06      # goals: a right read is worth about two wins in a hundred games
PLANS = {
    "slow": {"name": "Slow it down", "text": "Clog the middle and give them nothing off the rush.", "beats": "Best against clubs that score a lot."},
    "press": {"name": "Chase their defence", "text": "Two men deep, finish every hit, live on turnovers.", "beats": "Best against a weak defence."},
    "shoot": {"name": "Shoot from everywhere", "text": "Pucks and bodies to the net all night.", "beats": "Best against a goalie who is leaking."},
    "draw": {"name": "Draw penalties", "text": "Attack wide, make them grab you, win it on the power play.", "beats": "Best against a poor penalty kill."},
    "shadow": {"name": "Shut down the star", "text": "Your best defenders follow one man everywhere.", "beats": "Best against a one-man attack."},
}
STINT_GAMES = 3
LETTERS = {
    "playoffs": {"name": "We will make the playoffs", "now": 4, "kept": 6, "broken": -10},
    "better": {"name": "We will finish with more points than last season", "now": 3, "kept": 5, "broken": -7},
    "kids": {"name": "Three players under 23 will play 40 games", "now": 2, "kept": 5, "broken": -5},
    "star": {"name": "Our best player is not going anywhere", "now": 3, "kept": 4, "broken": -12},
    "patience": {"name": "This will take time. Stay with us", "now": 1, "kept": 0, "broken": 0},
}
ARGUMENTS = {
    "clean": ("He has a clean record", "Works when this is his first ban."),
    "play": ("It was a hockey play", "Works on hits and sticks that came from playing the puck."),
    "long": ("The ban is too long", "Works when it is five games or more."),
}


# ------------------------------------------------------------------ small helpers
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


def _me(s: Any) -> Any:
    return _teams(s).get(_uid(s))


def _phase(s: Any) -> str:
    return str(getattr(s, "phase", "") or "")


def _st(s: Any) -> Dict[str, Any]:
    st = getattr(s, "gm_desks", None)
    if not isinstance(st, dict):
        st = s.gm_desks = {}
    if st.get("season") != _season(s) or st.get("for") != _uid(s):
        keep = {"watch": st.get("watch") or {}} if st.get("for") == _uid(s) else {}
        st.clear()
        st.update({"season": _season(s), "for": _uid(s), "plans": {}, "stints": {}, "appeals": {}, "watch": {}, "letter": None, "plan_log": [], "mock": {"runs": 0, "first": 0, "best": None}, **keep})
    return st


def _iso(s: Any, day: int) -> str:
    cal = getattr(s, "nhl_calendar", None) or []
    row = cal[int(day)] if 0 <= int(day) < len(cal) else None
    return str(row.get("iso") or "") if isinstance(row, dict) else ""


def _nice(s: Any, day: int) -> str:
    try:
        d = _dt.date.fromisoformat(_iso(s, day))
        return f"{d:%a}, {d.day} {d:%b}"
    except ValueError:
        return f"Day {day}"


def _name(p: Any) -> str:
    return _ce()._player_name(p)


def _row(p: Any, **kw: Any) -> Dict[str, Any]:
    from services.trade_trees import _face

    ce = _ce()
    return {"id": str(p.id), "name": ce._player_name(p), "ovr": round(ce._player_ovr(p)), "pos": ce._player_pos(p), "age": int(getattr(p, "age", 0) or getattr(getattr(p, "identity", None), "age", 0) or 0), "face": _face(p), **kw}


def _mine(s: Any, pid: Any) -> Any:
    p = next((p for p in getattr(_me(s), "roster", None) or [] if str(p.id) == str(pid)), None)
    if p is None:
        raise ValueError("Not on your NHL roster.")
    return p


def _fans(s: Any, by: float) -> None:
    from services.gm_powers import _effects

    _effects(s, _uid(s), "", {"fan_confidence": round(by, 2)})


def _tell(s: Any, key: str, headline: str, body: str, tone: str = "info", label: str = "Front office") -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"desk:{key}", {"headline": headline, "summary": body, "body": body, "source_label": label, "theme": tone, "event_type": "gm_desk"})
    except Exception:
        _log.debug("desk popup failed", exc_info=True)


def _table(s: Any) -> Dict[str, Dict[str, Any]]:
    from services.franchise_sim import _build_standings_rows

    return {str(r["team_id"]): r for r in _build_standings_rows(s)}


def _stats(s: Any) -> Dict[str, Dict[str, Any]]:
    return getattr(s, "player_season_stats", None) or {}


def _ahead(s: Any) -> List[Any]:
    """Your unplayed regular-season games, soonest first."""
    me, played = _uid(s), getattr(s, "_completed_game_keys", None) or ()
    rows = [g for g in getattr(s, "schedule", None) or [] if me in (str(g.home_id), str(g.away_id)) and not getattr(g, "is_playoff", False) and int(g.day) >= _cur(s)]
    return sorted((g for g in rows if (int(g.day), str(g.home_id), str(g.away_id)) not in played), key=lambda g: int(g.day))


# ------------------------------------------------------------------ plan: read the opponent
def _read(s: Any, foe: str) -> Dict[str, Any]:
    """What is true about a club, and which plans that makes right."""
    T, tab, ps, ce = _teams(s), _table(s), _stats(s), _ce()
    rows = [r for r in tab.values() if int(r.get("gp") or 0) >= 3]
    me = tab.get(foe) or {}
    gp = max(1, int(me.get("gp") or 0))

    def place(value, best_high=True):
        """1 = the league's highest value (or lowest)."""
        mine = value(me)
        return 1 + sum((value(r) > mine) if best_high else (value(r) < mine) for r in rows)

    gf = lambda r: float(r.get("gf") or 0) / max(1, int(r.get("gp") or 1))  # noqa: E731
    dmen = {tid: sum(sorted((ce._player_ovr(p) for p in t.roster if ce._player_pos(p) in ("D", "LD", "RD")), reverse=True)[:6]) / 6 for tid, t in T.items()}
    d_place = 1 + sum(v > dmen.get(foe, 0) for v in dmen.values())
    sk = [(ps.get(str(p.id)) or {}, p) for p in T[foe].roster]
    skaters = sorted(((int(l.get("pts") or 0), int(l.get("g") or 0), p) for l, p in sk if l and ce._player_pos(p) != "G"), key=lambda x: (-x[0], -x[1]))
    total = sum(int(l.get("g") or 0) for l, p in sk if ce._player_pos(p) != "G") or 1
    goalies = []
    for l, p in sk:
        shots = float((l or {}).get("goalie_shots_against") or 0)
        if ce._player_pos(p) == "G" and shots >= 60:
            goalies.append((int(l.get("gp") or 0), 1 - float(l.get("goalie_ga") or 0) / shots, p))
    goalies.sort(key=lambda x: -x[0])
    ready = len(rows) >= 24 and gp >= 5
    n = len(T)
    score = {k: 0.0 for k in PLANS}
    pk = lambda r: float(r.get("pk_pct") or 0)  # noqa: E731
    facts: List[Dict[str, Any]] = []
    if ready:
        a, k = place(gf), place(pk)
        score["slow"] = (n + 1 - a) / n
        score["draw"] = k / n
        score["press"] = d_place / n
        facts += [{"k": "attack", "label": "Goals a game", "value": f"{gf(me):.2f}", "place": a, "of": n},
                  {"k": "defence", "label": "Defence corps", "value": f"{dmen[foe]:.0f} overall", "place": d_place, "of": n},
                  {"k": "pk", "label": "Penalty kill", "value": f"{100 * pk(me):.1f}%", "place": k, "of": n}]
    if goalies and ready:
        sv = goalies[0][1]
        score["shoot"] = max(0.0, min(1.0, (0.915 - sv) / 0.03))
        facts.append({"k": "goalie", "label": "In net", "value": f"{sv:.3f}".lstrip("0"), "who": _name(goalies[0][2]), "face": _row(goalies[0][2])["face"]})
    if skaters and ready:
        pts, g, p = skaters[0]
        gap = pts - (skaters[1][0] if len(skaters) > 1 else 0)
        share = g / total
        score["shadow"] = max(0.0, min(1.0, 0.35 * (gap / max(6.0, gp * 0.25)) + (share - 0.08) / 0.12))
        facts.append({"k": "star", "label": "Top scorer", "value": f"{pts} points", "who": _name(p), "face": _row(p)["face"], "note": f"{gap} more than anyone else on the club" if gap else "Level with a team-mate"})
    ranked = sorted(score, key=lambda x: -score[x])
    right = [k for k in ranked if score[k] >= max(0.72, score[ranked[0]] - 0.06)] if ready else []
    wrong = [k for k in ranked if score[k] <= 0.3 and k not in right] if ready else []
    return {"ready": ready, "facts": facts, "right": right, "wrong": wrong, "record": f"{me.get('w', 0)}-{me.get('l', 0)}-{me.get('otl', 0)}", "form": me.get("streak") or ""}


def plan_edge(s: Any, home_id: Any, away_id: Any, day: Any) -> float:
    """Extra home goals tonight from the plan you picked (asked once per game by the simulation)."""
    st = getattr(s, "gm_desks", None)
    if not isinstance(st, dict) or st.get("for") not in (str(home_id), str(away_id)):
        return 0.0
    pick = (st.get("plans") or {}).get(int(day))
    if not pick:
        return 0.0
    return pick["edge"] if str(home_id) == st["for"] else -pick["edge"]


def _plan(s: Any) -> Dict[str, Any]:
    if _phase(s) != "regular":
        return {"open": False, "why": "Game plans open with the regular season."}
    st, games, T = _st(s), _ahead(s), _teams(s)
    out = []
    for g in games[:4]:
        home = str(g.home_id) == _uid(s)
        foe = str(g.away_id if home else g.home_id)
        r = _read(s, foe)
        pick = st["plans"].get(int(g.day))
        out.append({"day": int(g.day), "date": _nice(s, g.day), "home": home, "foe_id": foe, "foe": T[foe].name, "abbr": getattr(T[foe], "abbreviation", ""), "record": r["record"], "facts": r["facts"], "ready": r["ready"], "pick": pick["key"] if pick else ""})
    log = st["plan_log"]
    return {"open": True, "games": out, "plans": [{"key": k, **v} for k, v in PLANS.items()], "log": log[:8],
            "record": {"right": sum(x["read"] == "right" for x in log), "wrong": sum(x["read"] == "wrong" for x in log), "all": len(log)}}


def _plan_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    st, day, key = _st(s), int(b.get("day") or -1), str(b.get("plan") or "")
    g = next((g for g in _ahead(s)[:4] if int(g.day) == day), None)
    if g is None:
        raise ValueError("That game has been played.")
    if not key:
        st["plans"].pop(day, None)
        return {"message": "Plan cleared. The coach will run the usual game."}
    if key not in PLANS:
        raise ValueError("Pick a plan.")
    foe = str(g.away_id) if str(g.home_id) == _uid(s) else str(g.home_id)
    r = _read(s, foe)
    if not r["ready"]:
        raise ValueError("Too early to read them. Wait until they have played five games.")
    read = "right" if key in r["right"] else "wrong" if key in r["wrong"] else "fair"
    st["plans"][day] = {"key": key, "read": read, "edge": {"right": EDGE_RIGHT, "wrong": EDGE_WRONG}.get(read, 0.0), "foe": foe, "why": PLANS[(r["right"] or [key])[0]]["name"]}
    return {"message": f"Plan set for the {_teams(s)[foe].name}: {PLANS[key]['name'].lower()}."}


def _plan_tick(s: Any, st: Dict[str, Any]) -> None:
    due = [d for d in st["plans"] if d < _cur(s)]
    if not due:
        return
    me = _uid(s)
    for d in sorted(due):
        p = st["plans"].pop(d)
        g = next((g for g in reversed(getattr(s, "game_results", None) or []) if int(g.get("day", g.get("calendar_day", -1)) or -1) == d and me in (str(g.get("home_id") or g.get("home_team_id")), str(g.get("away_id") or g.get("away_team_id")))), None)
        score = ""
        if g:
            home = str(g.get("home_id") or g.get("home_team_id")) == me
            a, c = int(g.get("home_goals") or 0), int(g.get("away_goals") or 0)
            a, c = (a, c) if home else (c, a)
            score = f"{'Won' if a > c else 'Lost'} {a}-{c}"
        t = _teams(s).get(p["foe"])
        st["plan_log"].insert(0, {"date": _nice(s, d), "foe": getattr(t, "name", ""), "plan": PLANS[p["key"]]["name"], "read": p["read"], "better": p["why"] if p["read"] != "right" else "", "score": score})
    del st["plan_log"][60:]


# ------------------------------------------------------------------ nets: who starts when
def _goalies(s: Any) -> List[Any]:
    return sorted((p for p in getattr(_me(s), "roster", None) or [] if _ce()._player_pos(p) == "G"), key=_ce()._player_ovr, reverse=True)


def _nets(s: Any) -> Dict[str, Any]:
    if _phase(s) != "regular":
        return {"open": False, "why": "Goalie dates open with the regular season."}
    days = getattr(_me(s), "_gm_goalie_days", None) or {}
    G, T, ps = _goalies(s), _teams(s), _stats(s)
    tab = _table(s)
    out, last = [], None
    for g in _ahead(s)[:12]:
        d, home = int(g.day), str(g.home_id) == _uid(s)
        foe = str(g.away_id if home else g.home_id)
        out.append({"day": d, "date": _nice(s, d), "home": home, "foe": T[foe].name, "abbr": getattr(T[foe], "abbreviation", ""), "rank": (tab.get(foe) or {}).get("rank"), "b2b": last is not None and d - last == 1, "pick": days.get(d, "")})
        last = d
    rows = []
    for p in G:
        l = ps.get(str(p.id)) or {}
        shots = float(l.get("goalie_shots_against") or 0)
        rows.append(_row(p, gp=int(l.get("gp") or 0), sv=f"{1 - float(l.get('goalie_ga') or 0) / shots:.3f}".lstrip("0") if shots else "", hurt=_hurt(s, p)))
    return {"open": True, "games": out, "goalies": rows}


def _hurt(s: Any, p: Any) -> bool:
    try:
        return bool(s.sim._injury_sidelined(p))
    except Exception:
        return False


def _nets_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    _st(s)                                   # the daily tick clears old dates once this exists
    t, day, pid = _me(s), int(b.get("day") or -1), str(b.get("player_id") or "")
    days = getattr(t, "_gm_goalie_days", None)
    if not isinstance(days, dict):
        days = t._gm_goalie_days = {}
    if not any(int(g.day) == day for g in _ahead(s)):
        raise ValueError("That game has been played.")
    if not pid:
        days.pop(day, None)
        return {"message": "Back to the coach's call."}
    p = _mine(s, pid)
    if _ce()._player_pos(p) != "G":
        raise ValueError("Pick a goalie.")
    days[day] = str(p.id)
    return {"message": f"{_name(p)} starts on {_nice(s, day)}."}


# ------------------------------------------------------------------ stint: conditioning loan
def _stint_why(s: Any, p: Any, club_gp: int) -> str:
    """Why he could use it, or "" when he does not qualify."""
    if _hurt(s, p) or getattr(p, "_conduct_incident_id", None) or int(getattr(p, "_world_conduct_games_remaining", 0) or 0) > 0:
        return ""
    gp = int((_stats(s).get(str(p.id)) or {}).get("gp") or 0)
    back = [x for x in getattr(s, "injury_log_all", None) or [] if str(x.get("player_id")) == str(p.id) and int(x.get("games_initial") or x.get("games") or 0) >= 8 and int(x.get("season_year") or 0) == _season(s)]
    if back and _cur(s) - int(back[-1].get("calendar_day") or 0) <= 100:
        return f"Missed {int(back[-1].get('games_initial') or back[-1].get('games'))} games hurt ({str(back[-1].get('type') or 'injury').lower()})"
    if club_gp >= 10 and gp < club_gp * 0.5:
        return f"Has played {gp} of your {club_gp} games"
    return ""


def _stint(s: Any) -> Dict[str, Any]:
    if _phase(s) != "regular":
        return {"open": False, "why": "Conditioning loans open with the regular season."}
    st, t = _st(s), _me(s)
    gp = int((_table(s).get(_uid(s)) or {}).get("gp") or 0)
    can, away = [], []
    for p in sorted(t.roster, key=_ce()._player_ovr, reverse=True):
        x = st["stints"].get(str(p.id))
        if x and not x.get("done"):
            away.append(_row(p, left=int(getattr(p, "_world_conduct_games_remaining", 0) or 0)))
        elif not x:
            why = _stint_why(s, p, gp)
            if why:
                can.append(_row(p, why=why))
    done = [{"name": x["name"], "line": x.get("line", "")} for x in st["stints"].values() if x.get("done")]
    return {"open": True, "can": can[:12], "away": away, "done": done, "games": STINT_GAMES, "gain": 2, "lasts": 10}


def _stint_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    st, p = _st(s), _mine(s, b.get("player_id"))
    pid = str(p.id)
    if pid in st["stints"]:
        raise ValueError("One loan a season for each player.")
    if sum(not x.get("done") for x in st["stints"].values()) >= 2:
        raise ValueError("Two players at a time at most.")
    if not _stint_why(s, p, int((_table(s).get(_uid(s)) or {}).get("gp") or 0)):
        raise ValueError("He does not need it.")
    pos = _ce()._player_pos(p)
    group = lambda q: "G" if q == "G" else "D" if q in ("D", "LD", "RD") else "F"  # noqa: E731
    left = sum(group(_ce()._player_pos(q)) == group(pos) and q is not p and not _hurt(s, q) and not int(getattr(q, "_world_conduct_games_remaining", 0) or 0) for q in _me(s).roster)
    if left < {"G": 1, "D": 6, "F": 12}[group(pos)]:
        raise ValueError("You would be short a man at his position. Call someone up first.")
    from services.drama_events import _scratch

    _scratch(p, STINT_GAMES)
    st["stints"][pid] = {"name": _name(p), "pos": pos, "from": _cur(s)}
    return {"message": f"{_name(p)} goes down for {STINT_GAMES} games. He comes back by himself.", "roster": True}


def _stint_tick(s: Any, st: Dict[str, Any]) -> None:
    for pid, x in st["stints"].items():
        if x.get("done"):
            continue
        p = next((p for t in _teams(s).values() for p in t.roster if str(p.id) == pid), None)
        if p is not None and int(getattr(p, "_world_conduct_games_remaining", 0) or 0) > 0:
            continue
        x["done"] = True
        if p is None:
            x["line"] = "Moved on before he came back"
            continue
        r = random.Random(f"{getattr(s, 'session_id', '')}|stint|{pid}|{_season(s)}")
        good = _ce()._player_ovr(p) / 100
        if x["pos"] == "G":
            x["line"] = f"{r.choice([1, 2, 2, 3])}-{r.choice([0, 1])}, {r.uniform(.905, .945):.3f}".replace("0.", ".") + " in the AHL"
        else:
            g = sum(r.random() < good * 0.55 for _ in range(4))
            x["line"] = f"{g} goals, {sum(r.random() < good * 0.6 for _ in range(5))} assists in {STINT_GAMES} AHL games"
        from app.sim_engine.franchise.storyline_conduct import apply_temporary_ovr_modifier

        apply_temporary_ovr_modifier(p, source="desk", amount=2, reason="Sharp after his AHL loan", duration_games=10, storyline_id=f"stint:{_season(s)}:{pid}")
        _tell(s, f"stint:{_season(s)}:{pid}", f"{x['name']} is back", f"{x['line']}. He is up 2 overall for his next 10 games.", "good", "Conditioning loan")


# ------------------------------------------------------------------ planner: four years of cap
def _planner(s: Any) -> Dict[str, Any]:
    ce, t = _ce(), _me(s)
    lg = s.sim.league
    ceiling = float(getattr(lg, "salary_cap_m", 0) or ce._league_salary_cap_upper_limit(lg))
    y0 = _season(s)
    from services.league_operations import _known_cap

    caps, told = [ceiling], 1
    for i in range(1, 4):
        known = _known_cap(s, y0 + i)
        told += bool(known) and told == i
        caps.append(float(known) if known else caps[-1] * 1.045)
    rows = []
    for p in sorted(t.roster, key=ce._player_ovr, reverse=True):
        c = getattr(p, "contract", None)
        get = (lambda k, d=None: c.get(k, d)) if isinstance(c, dict) else (lambda k, d=None: getattr(c, k, d))
        hit = float(get("cap_hit_m", 0) or get("aav_m", 0) or 0)
        yrs = int(get("years_remaining", 0) or 0)
        try:
            ask = float(ce.compute_player_demand(p, t, lg, context="re_sign").get("want_aav_m") or hit)
        except Exception:
            ask = hit
        rows.append(_row(p, hit=round(hit, 3), years=max(1, yrs), rights=str(get("expiry_status", "") or ""), ask=round(max(0.85, ask), 2)))
    now = sum(r["hit"] for r in rows)
    try:
        now = float(ce.get_team_cap_snapshot_full(t, lg, s.sim, season_year=y0).get("total_cap_hit_m") or now)
    except Exception:
        _log.debug("cap snapshot failed", exc_info=True)
    gap = now - sum(r["hit"] for r in rows)      # this season: minor-league and dead money on top, injured reserve off
    return {"open": True, "years": [f"{y0 + i}-{str(y0 + i + 1)[2:]}" for i in range(4)], "caps": [round(c, 2) for c in caps], "known": told, "players": rows, "gap": round(gap, 2)}


# ------------------------------------------------------------------ mock: the lottery today
def _mock_order(s: Any) -> List[Dict[str, Any]]:
    info = s.standings.playoff_status_map() if hasattr(s.standings, "playoff_status_map") else {}
    rows = sorted(_table(s).values(), key=lambda r: (int(r.get("pts") or 0) / max(1, int(r.get("gp") or 1)), -int(r.get("w") or 0)))
    out = [r for r in rows if not (info.get(str(r["team_id"])) or {}).get("is_playoff_team")]
    return (out if len(out) >= 16 else rows)[:16]


def _mock(s: Any, seed: Optional[int] = None) -> Dict[str, Any]:
    from app.sim_engine.draft.draft_lottery import ODDS_PCT, LotteryTeam, run_draft_lottery
    from services.draft_pick_ownership import annotate_lottery_picks_with_ownership

    if _phase(s) not in ("regular", "playoffs") or getattr(s, "draft_lottery_done", False):
        return {"open": False, "why": "The mock lottery runs during the season, before the real one."}
    if sum(int(r.get("gp") or 0) for r in _table(s).values()) < 160:
        return {"open": False, "why": "Too early. It opens once clubs have played about ten games."}
    order, T, st = _mock_order(s), _teams(s), _st(s)
    base = [{"rank": i + 1, "team_id": str(r["team_id"]), "team_name": r["name"], "abbr": r.get("abbr", ""), "record": f"{r['w']}-{r['l']}-{r['otl']}", "odds": round(float(ODDS_PCT[i]), 1), "mine": str(r["team_id"]) == _uid(s)} for i, r in enumerate(order)]
    out: Dict[str, Any] = {"open": True, "order": base, "tally": st["mock"], "result": None}
    if seed is None:
        return out
    res = run_draft_lottery(teams=[LotteryTeam(team_id=b["team_id"], points=0) if "points" in getattr(LotteryTeam, "__dataclass_fields__", {}) else LotteryTeam(team_id=b["team_id"]) for b in base], seed=seed)
    rank = {b["team_id"]: b for b in base}
    from services.draft_lottery_presentation import _top_prospects

    kids = _top_prospects(s, 16)
    picks = [{**rank[str(tid)], "pick": i + 1, "overall": i + 1, "moved": rank[str(tid)]["rank"] - i - 1} for i, tid in enumerate(res.pick_order)]
    try:
        picks = annotate_lottery_picks_with_ownership(s, picks)
    except Exception:
        _log.debug("pick owners missing", exc_info=True)
    for i, p in enumerate(picks):
        own = str(p.get("owner_team_id") or p.get("current_owner_id") or p["team_id"])
        p["owner"] = getattr(T.get(own), "abbreviation", "") if own != p["team_id"] else ""
        p["mine"] = own == _uid(s)
        k = kids[i] if i < len(kids) else {}
        p["prospect"] = {"name": k.get("name") or "", "pos": k.get("position") or k.get("pos") or ""}
    mine = [p["pick"] for p in picks if p["mine"]]
    m = st["mock"]
    m["runs"] += 1
    if mine:
        m["first"] += min(mine) == 1
        m["best"] = min(mine) if m["best"] is None else min(m["best"], min(mine))
    out["result"] = picks
    return out


# ------------------------------------------------------------------ chase: round numbers
_MARKS = {"g": (20, 30, 40, 50, 60, 70), "a": (40, 50, 60, 70, 80), "pts": (50, 60, 70, 80, 90, 100, 120, 140), "w": (20, 30, 40, 50), "so": (5, 8, 10)}
_CAREER = {"g": (100, 200, 300, 400, 500, 600, 700), "a": (250, 500, 750, 1000), "pts": (250, 500, 750, 1000, 1250, 1500), "gp": (500, 750, 1000, 1250, 1500), "w": (100, 200, 300, 400, 500), "so": (25, 50, 75)}
_WORD = {"g": "goals", "a": "assists", "pts": "points", "gp": "games", "w": "wins", "so": "shutouts"}


def _before(p: Any, season: int) -> Dict[str, float]:
    """NHL totals from the seasons before this one."""
    cs = getattr(p, "career_stats", None)
    tot: Dict[str, float] = {}
    for x in (cs.get("seasons") or []) if isinstance(cs, dict) else []:
        if isinstance(x, dict) and str(x.get("league") or "NHL").upper() == "NHL" and str(x.get("season") or x.get("year") or "")[:4] != str(season):
            for k in _WORD:
                tot[k] = tot.get(k, 0.0) + float(x.get(k) or (x.get("shutouts") if k == "so" else 0) or 0)
    return tot


def _chase(s: Any) -> Dict[str, Any]:
    if _phase(s) != "regular":
        return {"open": False, "why": "The chase starts with the regular season."}
    T, tab, ps, ce = _teams(s), _table(s), _stats(s), _ce()
    out, done = [], []
    for tid, t in T.items():
        left = max(0, 84 - int((tab.get(tid) or {}).get("gp") or 0))
        for p in t.roster:
            l = ps.get(str(p.id)) or {}
            gp = int(l.get("gp") or 0)
            if gp < 10:
                continue
            goalie, old = ce._player_pos(p) == "G", _before(p, _season(s))
            best = None
            for k in ("w", "so") if goalie else ("g", "a", "pts"):
                have = int(l.get(k) or 0)
                pace = have / gp
                for career, marks in ((False, _MARKS[k]), (True, _CAREER[k] if old else ())):
                    total = have + int(old.get(k, 0)) if career else have
                    mark = next((m for m in marks if m > total), None)
                    hit = next((m for m in reversed(marks) if total - have < m <= total), None)
                    if hit and (career or hit >= {"g": 40, "a": 60, "pts": 90, "w": 35, "so": 8}[k]):
                        done.append({**_row(p), "team": getattr(t, "abbreviation", ""), "mine": tid == _uid(s), "mark": hit, "what": _WORD[k], "career": career})
                    if not mark or not pace:
                        continue
                    need = mark - total
                    games = need / pace
                    big = career or mark >= {"g": 30, "a": 50, "pts": 70, "w": 30, "so": 5}[k]
                    if games <= min(left, 30) and (big or tid == _uid(s)):
                        w = (mark / marks[-1]) * (2 if career else 1) - games * 0.01
                        if best is None or w > best[0]:
                            best = (w, {"mark": mark, "what": _WORD[k], "have": total, "need": need, "games": max(1, round(games)), "career": career, "share": round(100 * total / mark)})
            if best:
                out.append({**_row(p), "team": getattr(t, "abbreviation", ""), "mine": tid == _uid(s), "w": best[0], **best[1]})
    out.sort(key=lambda r: -r["w"])
    done.sort(key=lambda r: (-r["career"], -r["mark"]))
    return {"open": True, "mine": [r for r in out if r["mine"]][:12], "league": [r for r in out if not r["mine"]][:24], "done": done[:12]}


# ------------------------------------------------------------------ appeal: fight the ban
def _bans(s: Any) -> List[Dict[str, Any]]:
    from app.sim_engine.franchise import conduct_incidents as ci

    return [r for r in ci.list_league_suspensions(s, team_by_id=_teams(s)) if str(r["team_id"]) == _uid(s) and r["games_remaining"] > 0]


def _odds(s: Any, inc: Dict[str, Any], key: str) -> float:
    n, first = int(inc.get("games_initial") or 1), not int(inc.get("repeat_count") or 0)
    rid = str(inc.get("reason_id") or "")
    if key == "clean":
        return 0.5 if first else 0.08
    if key == "play":
        return 0.45 if any(w in rid for w in ("board", "charg", "high_stick", "interfer", "trip", "hit")) else 0.12
    return 0.55 if n >= 5 else 0.1


def _incident(s: Any, iid: str) -> Dict[str, Any]:
    from app.sim_engine.franchise import conduct_incidents as ci

    inc = ci.get_incident(s, iid)
    if not inc or str(inc.get("team_id")) != _uid(s):
        raise ValueError("That ban is over.")
    return inc


def _appeal(s: Any) -> Dict[str, Any]:
    st = _st(s)
    out = []
    for r in _bans(s):
        inc = _incident(s, r["incident_id"])
        p = next((p for p in _me(s).roster if str(p.id) == r["player_id"]), None)
        out.append({**(_row(p) if p else {"id": r["player_id"], "name": r["player_name"]}), "incident": r["incident_id"], "reason": r["reason"], "detail": r["detail"], "ban": r["games_initial"], "left": r["games_remaining"],
                    "first": not int(inc.get("repeat_count") or 0), "league": str(inc.get("league_status") or "") == "suspended", "verdict": st["appeals"].get(r["incident_id"])})
    return {"open": True, "bans": out, "arguments": [{"key": k, "name": a, "text": b} for k, (a, b) in ARGUMENTS.items()], "past": [v for v in st["appeals"].values()][-6:][::-1]}


def _appeal_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    from app.sim_engine.franchise import conduct_incidents as ci

    st, iid, key = _st(s), str(b.get("incident") or ""), str(b.get("argument") or "")
    inc = _incident(s, iid)
    if iid in st["appeals"]:
        raise ValueError("The league has already ruled. There is one hearing for each ban.")
    if key not in ARGUMENTS:
        raise ValueError("Pick what you will argue.")
    left = int(inc.get("games_remaining") or 0)
    if left < 1 or str(inc.get("league_status") or "") != "suspended":
        raise ValueError("Only a league ban can be appealed.")
    who = next((p for p in _me(s).roster if str(p.id) == str(inc.get("player_id"))), None)
    name = _name(who) if who else "Your player"
    r = random.Random(f"{getattr(s, 'session_id', '')}|appeal|{iid}")
    won = r.random() < _odds(s, inc, key)
    cut = max(1, round(int(inc.get("games_initial") or left) * (0.5 if r.random() < 0.5 else 0.34))) if won else 0
    cut = min(cut, left)
    if won:
        inc["games_remaining"] = left - cut
        if inc["games_remaining"] <= 0:
            ci.resolve_incident_availability(s, incident=inc, player=who)
        ci._append_history(inc, f"Appeal heard: {cut} game{'s' if cut != 1 else ''} taken off.")
        ci._sync_player_flags(who, inc)
        line = f"The ban is cut by {cut} game{'s' if cut != 1 else ''}. " + (f"{left - cut} left to serve." if left > cut else "He can play tonight.")
    else:
        line = "The ban stands."
    st["appeals"][iid] = {"name": name, "won": won, "line": line, "argument": ARGUMENTS[key][0]}
    return {"message": f"{name}: {line}", "roster": won}


# ------------------------------------------------------------------ watch: name your price
def _pool(s: Any) -> List[Any]:
    return list(getattr(s.sim.league, "free_agents", None) or [])


def _ask(s: Any, p: Any) -> float:
    entry = ((getattr(s, "fa_market_book", None) or {}).get("entries") or {}).get(str(p.id)) or {}
    if entry.get("ask_aav_m"):          # the same number the free agent board shows
        try:
            t = _ce().fa_board_terms(p, _me(s), s.sim.league, board_ask_m=float(entry["ask_aav_m"]), days_on_market=int(entry.get("days_on_market") or 0))
            return float(t["ask_aav_m"])
        except Exception:
            _log.debug("board ask failed", exc_info=True)
    from services.franchise_sim import _build_free_agent_row

    row = _build_free_agent_row(p, _season(s), s)
    for k in ("asking_aav", "asking_aav_m", "ask_aav_m", "asking_price_m", "market_ask_m", "want_aav_m"):
        if row.get(k):
            return float(row[k])
    from services.fa_market_engine import _ask_for_player

    return float(_ask_for_player(p, s.sim.league))


def _watch(s: Any) -> Dict[str, Any]:
    st, ce = _st(s), _ce()
    pool = {str(p.id): p for p in _pool(s)}
    rows = []
    for pid, w in list(st["watch"].items()):
        p = pool.get(pid)
        if p is None:
            rows.append({"id": pid, "name": w["name"], "price": w["price"], "gone": True})
        else:
            rows.append(_row(p, price=w["price"], ask=round(_ask(s, p), 2), first=w["first"], low=w["low"], hit=bool(w.get("hit"))))
    top = sorted(pool.values(), key=ce._player_ovr, reverse=True)[:40]
    return {"open": True, "watching": rows, "pool": [_row(p, ask=round(_ask(s, p), 2)) for p in top if str(p.id) not in st["watch"]][:24], "max": 8}


def _watch_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    st, pid = _st(s), str(b.get("player_id") or "")
    if b.get("do") == "drop":
        gone = st["watch"].pop(pid, None)
        return {"message": f"Stopped watching {gone['name']}." if gone else "Removed."}
    p = next((p for p in _pool(s) if str(p.id) == pid), None)
    if p is None:
        raise ValueError("He is no longer on the market.")
    if pid not in st["watch"] and len(st["watch"]) >= 8:
        raise ValueError("Eight players at a time.")
    price = round(float(b.get("price") or 0), 2)
    if price < 0.5:
        raise ValueError("Name a price.")
    ask = round(_ask(s, p), 2)
    old = st["watch"].get(pid) or {}
    st["watch"][pid] = {"name": _name(p), "price": price, "first": old.get("first", ask), "low": min(old.get("low", ask), ask), "hit": ask <= price}
    return {"message": f"{_name(p)} already asks for ${ask:.2f}M. Go and sign him." if ask <= price else f"You will be told when {_name(p)} asks for ${price:.2f}M or less."}


def _watch_tick(s: Any, st: Dict[str, Any]) -> None:
    if not st["watch"]:
        return
    pool = {str(p.id): p for p in _pool(s)}
    for pid, w in list(st["watch"].items()):
        p = pool.get(pid)
        if p is None:
            if not w.get("gone"):
                w["gone"] = True
                club = next((t for t in _teams(s).values() if any(str(q.id) == pid for q in t.roster)), None)
                if club is not None and club is not _me(s):
                    _tell(s, f"watch:gone:{_season(s)}:{pid}", f"{w['name']} is off the market", f"He signed with the {club.name}. You were waiting for ${w['price']:.2f}M.", "bad", "Price watch")
            continue
        ask = round(_ask(s, p), 2)
        w["low"] = min(w["low"], ask)
        if ask <= w["price"] and not w.get("hit"):
            w["hit"] = True
            _tell(s, f"watch:hit:{_season(s)}:{pid}", f"{w['name']} has come down to your price", f"He now asks for ${ask:.2f}M a year. You said ${w['price']:.2f}M. He is on the free agent board.", "good", "Price watch")


# ------------------------------------------------------------------ letter: a promise to the fans
def _last_points(s: Any) -> int:
    from services.legacy_hall import ensure_legacy

    best = 0
    for y, row in (ensure_legacy(s).get("seasons") or {}).items():
        if str(y)[:4] == str(_season(s) - 1) and isinstance(row, dict):
            for r in row.get("standings") or []:
                if str(r.get("team_id")) == _uid(s):
                    best = int(r.get("pts") or r.get("points") or 0)
    return best


def _letter(s: Any) -> Dict[str, Any]:
    st = _st(s)
    gp = int((_table(s).get(_uid(s)) or {}).get("gp") or 0)
    star = max(_me(s).roster, key=_ce()._player_ovr, default=None)
    can = _phase(s) in ("preseason", "regular") and gp <= 41 and not st["letter"]
    rows = []
    for k, v in LETTERS.items():
        if k == "better" and not _last_points(s):
            continue
        rows.append({"key": k, **v, "name": f"{_name(star)} is not going anywhere" if k == "star" and star else v["name"]})
    now = st["letter"]
    return {"open": True, "can": can, "why": "" if can or now else "Letters go out before the halfway point of the season.", "choices": rows, "letter": {**now, "progress": _progress(s, now)} if now else None,
            "past": (getattr(s, "gm_letters", None) or [])[:6]}


def _progress(s: Any, x: Dict[str, Any]) -> str:
    row = _table(s).get(_uid(s)) or {}
    if x["key"] == "playoffs":
        ok = ((s.standings.playoff_status_map() or {}).get(_uid(s)) or {}).get("is_playoff_team")
        return "In a playoff spot today" if ok else "Outside the playoffs today"
    if x["key"] == "better":
        return f"{row.get('pts', 0)} points. Last season: {x['aim']}"
    if x["key"] == "kids":
        return f"{_kids(s)} of 3 so far"
    if x["key"] == "star":
        return "Still here" if any(str(p.id) == x["pid"] for p in _org(s)) else "He is gone"
    return "Nothing to prove"


def _org(s: Any) -> List[Any]:
    t = _me(s)
    return list(getattr(t, "roster", None) or []) + list(getattr(t, "ahl_roster", None) or [])


def _kids(s: Any) -> int:
    ps = _stats(s)
    return sum(int(getattr(p, "age", 99) or 99) < 23 and int((ps.get(str(p.id)) or {}).get("gp") or 0) >= 40 for p in _me(s).roster)


def _letter_do(s: Any, b: Dict[str, Any]) -> Dict[str, Any]:
    st, key = _st(s), str(b.get("key") or "")
    if not _letter(s)["can"]:
        raise ValueError("One letter a season, before the halfway point.")
    if key not in LETTERS:
        raise ValueError("Pick what to promise.")
    star = max(_me(s).roster, key=_ce()._player_ovr)
    name = f"{_name(star)} is not going anywhere" if key == "star" else LETTERS[key]["name"]
    st["letter"] = {"key": key, "name": name, "season": _season(s), "date": _nice(s, _cur(s)), "pid": str(star.id) if key == "star" else "", "aim": _last_points(s)}
    _fans(s, LETTERS[key]["now"])
    return {"message": f"The letter is out. The fans like it: +{LETTERS[key]['now']}."}


def _letter_tick(s: Any, st: Dict[str, Any]) -> None:
    x = st.get("letter")
    if not x or x.get("result"):
        return
    end = _phase(s) not in ("preseason", "regular") or bool(getattr(s, "regular_season_complete", False))
    kept: Optional[bool] = None
    if x["key"] == "star" and not any(str(p.id) == x["pid"] for p in _org(s)):
        kept = False
    elif end:
        row = _table(s).get(_uid(s)) or {}
        kept = {"playoffs": lambda: bool(((s.standings.playoff_status_map() or {}).get(_uid(s)) or {}).get("is_playoff_team")), "better": lambda: int(row.get("pts") or 0) > int(x["aim"] or 0),
                "kids": lambda: _kids(s) >= 3, "star": lambda: True, "patience": lambda: True}[x["key"]]()
    if kept is None:
        return
    x["result"] = "kept" if kept else "broken"
    by = LETTERS[x["key"]]["kept" if kept else "broken"]
    book = getattr(s, "gm_letters", None)
    if not isinstance(book, list):
        book = s.gm_letters = []
    book.insert(0, {"season": x["season"], "name": x["name"], "result": x["result"], "by": by})
    if by:
        _fans(s, by)
        _tell(s, f"letter:{x['season']}", "You kept your word" if kept else "The fans remember your letter", f"You wrote: \"{x['name']}\". " + (f"You did it. Fan mood +{by}." if kept else f"It did not happen. Fan mood {by}."), "good" if kept else "bad", "Letter to the fans")


def _thirds_tick(s: Any, st: Dict[str, Any]) -> None:
    _more()._thirds_tick(s)


# ------------------------------------------------------------------ doors
_READ = {"plan": _plan, "nets": _nets, "stint": _stint, "planner": _planner, "mock": _mock, "chase": _chase, "appeal": _appeal, "watch": _watch, "letter": _letter}
_DO = {"plan": _plan_do, "nets": _nets_do, "stint": _stint_do, "appeal": _appeal_do, "watch": _watch_do, "letter": _letter_do}


def _pairs_tick(s: Any, st: Dict[str, Any]) -> None:
    _more().pairs_tick(s, st)


def _more() -> Any:
    from services import gm_desks_more

    return gm_desks_more


def desk(s: Any, name: str) -> Dict[str, Any]:
    read = _READ.get(name) or _more().READ.get(name)
    if read is None:
        raise ValueError("No such desk.")
    if _me(s) is None:
        return {"open": False, "why": "Start a franchise first."}
    return read(s)


def act(s: Any, name: str, body: Dict[str, Any]) -> Dict[str, Any]:
    if name == "mock":
        return {"desk": _mock(s, random.randrange(1 << 30))}
    do = _DO.get(name) or _more().DO.get(name)
    if do is None:
        raise ValueError("Nothing to do here.")
    out = do(s, body or {})
    return out if "desk" in out else {**out, "desk": desk(s, name)}


def tick(s: Any) -> None:
    if _me(s) is None or not isinstance(getattr(s, "gm_desks", None), dict):
        return
    old = s.gm_desks.get("letter")
    if old and not old.get("result") and s.gm_desks.get("season") != _season(s):
        _letter_tick(s, {"letter": old})
    st = _st(s)
    for job in (_plan_tick, _stint_tick, _watch_tick, _letter_tick, _thirds_tick, _pairs_tick):
        try:
            job(s, st)
        except Exception:
            _log.exception("%s failed", job.__name__)
    days = getattr(_me(s), "_gm_goalie_days", None)
    if days:
        for d in [d for d in days if d < _cur(s)]:
            days.pop(d)
