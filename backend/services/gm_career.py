"""Your job: the owner who hired you, what they expect, and what happens when you miss.

One number runs it: the owner's trust, 0 to 100. Every season the owner sets a goal that fits the club. You
may promise less or more. Points pace moves trust a little each week; the season's result moves it a lot. Lose
the trust and you get a last warning, then the sack, and other clubs in the same league offer you a job.
Computer GMs live by the same results, so desks open up around the league every summer.
"""
from __future__ import annotations

import logging
import random
from dataclasses import MISSING, fields
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

VERSION = 1
LADDER = (
    ("grow", "Show progress"),
    ("race", "Stay in the playoff race"),
    ("playoffs", "Make the playoffs"),
    ("round", "Win a playoff round"),
    ("semi", "Reach the conference final"),
    ("final", "Reach the Stanley Cup Final"),
    ("cup", "Win the Stanley Cup"),
)
PACE = (0.0, 86.0, 95.0, 99.0, 104.0, 107.0, 110.0)     # points over 84 games that keep each goal on track
MISS, MISS2, MISS3 = -13.0, -23.0, -31.0
ULTIMATUM = (10, 5)                                       # games, wins needed
HOT, SACK, RENEW = 22, 20, 40
_SURNAMES = ("Hale", "Whitlock", "Castellan", "Marchetti", "Osterman", "Brannigan", "Delacroix", "Fairweather", "Kovac", "Lindgren", "Monroe",
             "Pemberton", "Rosales", "Sinclair", "Thorburn", "Vandermeer", "Whitaker", "Abernathy", "Beaumont", "Callahan", "Drummond", "Ellery",
             "Fontaine", "Granger", "Holloway", "Ives", "Jorgensen", "Kingsley", "Lockhart", "Merriweather", "Norwood", "Oakes", "Prescott", "Quimby")
_GM_FIRST = ("Alan", "Brett", "Carl", "Dean", "Erik", "Frank", "Glen", "Henrik", "Ian", "Jeff", "Kris", "Lars", "Martin", "Nate", "Owen", "Paul", "Ray",
             "Sean", "Tom", "Vince", "Wade")
_GM_LAST = ("Aldridge", "Bouchette", "Carmody", "Dressler", "Eklof", "Farrow", "Gauvin", "Hartnell-Moss", "Isaksson", "Jessup", "Kerrigan", "Lafrance",
            "Mulvey", "Nyland", "Orser", "Pruitt", "Rademaker", "Stavros", "Tillman", "Ulrich", "Verhoef", "Wexler", "Yarrow", "Zubrin")


# ------------------------------------------------------------------ small tools
def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _abbr(t: Any) -> str:
    return str(getattr(t, "abbreviation", None) or getattr(t, "abbr", None) or "NHL")


def _name(t: Any) -> str:
    return str(getattr(t, "full_name", None) or f"{getattr(t, 'city', '')} {getattr(t, 'name', '')}").strip()


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(str(x) for x in (getattr(s, "session_id", ""), "job", *salt)))


def _own(t: Any, key: str, default: float = 0.5) -> float:
    try:
        return float(getattr(getattr(t, "ownership", None), key, default) or default)
    except (TypeError, ValueError):
        return default


def _label(year: int) -> str:
    return f"{year}-{(year + 1) % 100:02d}"


def _wire(s: Any, title: str, text: str, tid: str = "") -> None:
    try:
        from services import gm_powers

        gm_powers._wire(s, title, text, tid)
    except Exception:
        _log.debug("job wire failed", exc_info=True)


def _popup(s: Any, key: str, headline: str, body: str, button: str, tone: str = "info", go: str = "open_job") -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"gmjob:{_season(s)}:{_uid(s)}:{key}", {
            "headline": headline, "summary": body, "body": body, "source_label": "Your job", "theme": tone, "event_type": "gm_job",
            "summer": str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs"),
            "actions": [{"id": go, "label": button}]})
    except Exception:
        _log.debug("job popup failed", exc_info=True)


def _records(s: Any) -> Dict[str, Dict[str, Any]]:
    from services import bench_buzz_features as bb

    return bb._team_records(s, bb._regular_games(s))


# ------------------------------------------------------------------ owners and goals
def owner(s: Any, tid: str) -> Dict[str, Any]:
    t = _teams(s).get(tid)
    nm = _rng(s, "owner", tid).choice(_SURNAMES)
    bought = getattr(t, "_owner_name", None)
    pat, amb, bud, med = (_own(t, k) for k in ("patience", "ambition", "budget_willingness", "meddling"))
    traits = [
        ("Gives you time" if pat >= 0.6 else "Runs out of patience fast" if pat <= 0.4 else "Normal patience"),
        ("Wants the Cup now" if amb >= 0.66 else "Happy to build slowly" if amb <= 0.4 else "Wants steady progress"),
        ("Spends freely" if bud >= 0.6 else "Watches every dollar" if bud <= 0.4 else "Pays a fair payroll"),
        ("Gets involved in big deals" if med >= 0.6 else "Leaves the hockey to you" if med <= 0.35 else "Asks questions"),
    ]
    return {"name": bought or f"The {nm} family", "traits": traits, "patience": round(pat * 100), "ambition": round(amb * 100)}


def _projected(s: Any) -> List[Tuple[float, str]]:
    return sorted(((float(getattr(t, "expected_points", 0) or 0), tid) for tid, t in _teams(s).items()), reverse=True)


def fair_goal(s: Any, tid: str) -> int:
    """What an owner can ask of this roster: its projected place in the league, bent by the owner's nature."""
    order = [x[1] for x in _projected(s)]
    rank = order.index(tid) + 1 if tid in order else 16
    idx = 4 if rank <= 3 else 3 if rank <= 8 else 2 if rank <= 15 else 1 if rank <= 23 else 0
    t = _teams(s).get(tid)
    if _own(t, "ambition") >= 0.74 and idx <= 3:
        idx += 1
    elif _own(t, "patience") >= 0.72 and idx >= 1:
        idx -= 1
    return idx


def _target_points(s: Any, tid: str) -> int:
    """For a club that is building: a little better than anyone expects of it."""
    return int(_clamp(round(float(getattr(_teams(s).get(tid), "expected_points", 74) or 74) - 6), 58, 82))


def goal_text(idx: int, target: int) -> str:
    return f"{LADDER[idx][1]}: at least {target} points" if idx == 0 else LADDER[idx][1]


def _new_goal(s: Any, st: Dict[str, Any]) -> None:
    tid = _uid(s)
    idx = fair_goal(s, tid)
    st["goal"] = {"season": _season(s), "idx": idx, "fair": idx, "target": _target_points(s, tid), "promise": None, "wish": _pick_wish(s, tid)}
    st["drift"], st["week"], st["ultimatum"] = 0.0, _day(s) // 7, None


def _pick_wish(s: Any, tid: str) -> Optional[Dict[str, Any]]:
    """One smaller thing the owner cares about this year."""
    t = _teams(s).get(tid)
    rng = _rng(s, "wish", tid, _season(s))
    options: List[Dict[str, Any]] = []
    roster = [p for p in getattr(t, "roster", None) or []]
    if roster:
        from services.contract_economy import _player_age, _player_ovr

        star = max(roster, key=_player_ovr)
        if _player_ovr(star) >= 86:
            options.append({"kind": "keep", "player_id": str(star.id), "name": star.identity.name, "text": f"Do not trade {star.identity.name}"})
        if sum(1 for p in roster if _player_age(p) <= 22) <= 4:
            options.append({"kind": "kids", "text": "Give two players aged 22 or younger 40 games each"})
    options.append({"kind": "home", "text": "Win more than half of the home games"})
    options.append({"kind": "goals", "text": "Finish in the top half of the league in goals"})
    if _own(t, "budget_willingness") <= 0.45:
        options.append({"kind": "payroll", "text": "Stay under the payroll budget all season"})
    return rng.choice(options)


def _wish_state(s: Any, tid: str, wish: Dict[str, Any]) -> Tuple[bool, str]:
    """(met so far, plain progress)."""
    kind = wish.get("kind")
    if kind == "keep":
        t = _teams(s).get(tid)
        here = any(str(getattr(p, "id", "")) == wish["player_id"] for a in ("roster", "ahl_roster", "injured_reserve") for p in getattr(t, a, None) or [])
        return here, "Still on your team" if here else "Gone"
    if kind == "kids":
        from services.contract_economy import _player_age

        stats = getattr(s, "player_season_stats", None) or {}
        t = _teams(s).get(tid)
        gps = sorted((int((stats.get(str(p.id)) or {}).get("gp") or 0) for p in getattr(t, "roster", None) or [] if _player_age(p) <= 22), reverse=True)
        n = sum(1 for g in gps if g >= 40)
        best = gps[:2] + [0] * (2 - len(gps[:2]))
        return n >= 2, f"{best[0]} and {best[1]} games so far"
    if kind == "payroll":
        from services import gm_powers

        me = _teams(s).get(tid)
        pay, bud = gm_powers.payroll_dollars(s, me), gm_powers.owner_budget(s, me)
        return pay <= bud, f"${pay:.0f}M of ${bud:.0f}M"
    from services import bench_buzz_features as bb

    games = bb._regular_games(s)
    if kind == "home":
        won = lost = 0
        for g in games:
            if str(g.get("home") or "") == tid:
                w = bb._winner_loser(g)[0] == tid
                won, lost = won + w, lost + (not w)
        return won > lost, f"{won} wins, {lost} losses at home"
    recs = bb._team_records(s, games)
    order = sorted(recs, key=lambda k: -(recs[k]["gf"] / max(1, recs[k]["gp"])))
    rank = order.index(tid) + 1 if tid in order else 0
    return bool(rank) and rank <= len(order) // 2, f"No. {rank} in goals" if rank else "No games yet"


# ------------------------------------------------------------------ the desk itself
def ensure(s: Any) -> Dict[str, Any]:
    st = getattr(s, "gm_job", None)
    if isinstance(st, dict) and st.get("v") == VERSION:
        if st.get("team_id") == _uid(s) and (st.get("goal") or {}).get("season") != _season(s) and st["status"] == "ok" and str(getattr(s, "phase", "")) in ("preseason", "regular"):
            _new_goal(s, st)
        return st
    first = int(getattr(s, "_franchise_first_season_year", 0) or _season(s))
    st = {"v": VERSION, "team_id": _uid(s), "status": "ok", "trust": 55.0, "years": 3, "since": first, "why": [], "offers": [], "log": [],
          "safe": False, "plea_used": False, "review": None, "goal": None, "drift": 0.0, "week": -1, "ultimatum": None, "call": None}
    s.gm_job = st
    s.gm_career = {"stints": [_stint(s, _uid(s), first)], "goals_met": 0, "goals_missed": 0, "fired": 0}
    _new_goal(s, st)
    return st


def _stint(s: Any, tid: str, since: int) -> Dict[str, Any]:
    t = _teams(s).get(tid)
    return {"team_id": tid, "abbr": _abbr(t), "club": _name(t), "from": since, "to": None, "w": 0, "l": 0, "otl": 0, "playoffs": 0, "rounds": 0, "cups": 0, "seasons": [], "left": ""}


def reputation(s: Any) -> int:
    ca = getattr(s, "gm_career", None) or {}
    v = 42.0
    for x in ca.get("stints") or []:
        v += 2.5 * x["playoffs"] + 2.0 * x["rounds"] + 14.0 * x["cups"] + 0.8 * len(x["seasons"])
    v += 3.0 * int(ca.get("goals_met") or 0) - 2.5 * int(ca.get("goals_missed") or 0) - 11.0 * int(ca.get("fired") or 0)
    from services.national_team import rep_points

    v += rep_points(s)
    return int(_clamp(v, 5, 99))


def _move(st: Dict[str, Any], delta: float, text: str, s: Any) -> None:
    before = st["trust"]
    st["trust"] = _clamp(before + delta, 0.0, 100.0)
    st["why"] = ([{"text": text, "delta": round(st["trust"] - before, 1), "season": _season(s), "day": _day(s)}] + st["why"])[:24]


def trust(s: Any) -> float:
    return float(ensure(s)["trust"])


def budget_mult(s: Any, tid: str) -> float:
    """A trusted GM gets a bit more money to spend, a doubted one a bit less."""
    st = getattr(s, "gm_job", None)
    if not isinstance(st, dict) or tid != st.get("team_id") or tid != _uid(s):
        return 1.0
    extra = 0.02 if (st.get("goal") or {}).get("promise") == "more" else 0.0
    return 1.0 + _clamp((float(st["trust"]) - 55.0) / 45.0, -1.0, 1.0) * 0.03 + extra


def free_hand(s: Any) -> bool:
    """High trust: the owner no longer asks to sign off on big trades."""
    st = getattr(s, "gm_job", None)
    return isinstance(st, dict) and st.get("team_id") == _uid(s) and float(st["trust"]) >= 75.0


def must_choose(s: Any) -> str:
    """Plain reason the game cannot go on, or an empty string."""
    st = getattr(s, "gm_job", None)
    if isinstance(st, dict) and st.get("status") == "fired":
        return "You have been let go. Open GM Office, Your job, and pick your next club."
    if isinstance(st, dict) and st.get("status") == "renew":
        return "Your contract is up. Open GM Office, Your job, and answer the owner."
    return ""


# ------------------------------------------------------------------ during the season
def tick(s: Any) -> None:
    """Once a league day."""
    st = ensure(s)
    from services.challenges import check_club

    check_club(s)
    if st["status"] != "ok":
        return
    phase = str(getattr(s, "phase", "") or "")
    g = st.get("goal") or {}
    if phase in ("preseason", "regular") and st.get("met_for") != (g.get("season"), _uid(s)):
        st["met_for"] = (g.get("season"), _uid(s))
        o = owner(s, _uid(s))
        _popup(s, "open", "The owner wants a word",
               f"{o['name']} set this season's goal: {goal_text(g['idx'], g['target'])[0].lower() + goal_text(g['idx'], g['target'])[1:]}. You can promise less or more until game 10.", "Meet the owner")
    if phase != "regular":
        return
    week = _day(s) // 7
    ult = st.get("ultimatum")
    if week == st.get("week") and not (ult and ult.get("open")):
        return
    recs = _records(s)
    me = recs.get(_uid(s)) or {}
    gp = int(me.get("gp") or 0)
    if ult and ult.get("open"):
        _judge_ultimatum(s, st, ult, me)
        if st["status"] != "ok":
            return
    if week == st.get("week") or gp < 8:
        return
    st["week"] = week
    pace = float(me["pts"]) / gp * 84.0
    need = PACE[g["idx"]] if g["idx"] else float(g["target"])
    step = _clamp((pace - need) * 0.09, -2.2, 1.8) * (1.0 if pace >= need else 1.35 - 0.7 * _own(_teams(s).get(_uid(s)), "patience"))
    room = _clamp(st["drift"] + step, -24.0, 20.0) - st["drift"]
    if abs(room) >= 0.05:
        st["drift"] += room
        st["trust"] = _clamp(st["trust"] + room, 0.0, 100.0)
    if st["trust"] < HOT and gp >= 30 and not ult and not st["safe"] and _days_to_deadline(s) > 24:
        games, wins = ULTIMATUM
        st["ultimatum"] = {"open": True, "gp": gp, "w": int(me["w"]), "games": games, "wins": wins}
        _popup(s, "ultimatum", "Last warning from the owner",
               f"{owner(s, _uid(s))['name']} has nearly lost faith. Win {wins} of the next {games} games or you are out.", "See where you stand", "danger")
        _wire(s, f"{_abbr(_teams(s)[_uid(s)])} GM on the hot seat", f"The {_name(_teams(s)[_uid(s)])} owner has given the general manager {games} games to turn it around.", _uid(s))


def _days_to_deadline(s: Any) -> int:
    try:
        from services.franchise_sim import _calendar_trade_deadline_index

        d = _calendar_trade_deadline_index(s)
        return 999 if d is None else int(d) - _day(s)
    except Exception:
        return 999


def _judge_ultimatum(s: Any, st: Dict[str, Any], ult: Dict[str, Any], me: Dict[str, Any]) -> None:
    played, won = int(me.get("gp") or 0) - ult["gp"], int(me.get("w") or 0) - ult["w"]
    if won >= ult["wins"]:
        ult["open"] = False
        ult["passed"] = True
        st["drift"] = max(st["drift"], -10.0)
        _move(st, 12.0, f"You won {won} of {played} when it mattered", s)
        _popup(s, "saved", "You saved your job", f"You won {won} of the last {played} games. The owner backs you for the rest of the season.", "See where you stand", "success")
    elif won + (ult["games"] - played) < ult["wins"]:
        ult["open"] = False
        _sack(s, st, f"You won {won} of {played} after the last warning.")


# ------------------------------------------------------------------ the end of a season
def achieved(s: Any, tid: str) -> Dict[str, Any]:
    """How far the club got this season, on the owner's ladder."""
    row = (((getattr(s, "legacy", None) or {}).get("seasons") or {}).get(str(_season(s))) or {}).get("standings", {}).get(tid) or {}
    recs = _records(s)
    me = recs.get(tid) or {"pts": 0, "w": 0, "l": 0, "otl": 0}
    pts = int(row.get("pts") if row.get("pts") is not None else me["pts"])
    made, rnd = _playoff_run(s, tid)
    won_cup = str(getattr(s, "champion_id", "") or "") == tid
    if won_cup:
        idx, text = 6, "Won the Stanley Cup"
    elif made:
        idx = 1 + max(1, rnd)
        text = {1: "Lost in the first round", 2: "Lost in the second round", 3: "Lost in the conference final", 4: "Lost in the Stanley Cup Final"}.get(rnd, "Made the playoffs")
    else:
        teams = _teams(s)
        conf = str(getattr(teams.get(tid), "conference", "") or "")
        ins = [int((recs.get(k) or {}).get("pts") or 0) for k, t in teams.items() if str(getattr(t, "conference", "") or "") == conf and _playoff_run(s, k)[0]]
        gap = (min(ins) - pts) if ins else 0
        idx = 1 if gap <= 6 else 0
        text = f"Missed the playoffs by {max(1, gap)} point{'' if gap == 1 else 's'}" if gap > 0 else "Missed the playoffs on a tiebreak"
    return {"idx": idx, "text": text, "pts": pts, "made": made, "rounds": 4 if won_cup else max(0, rnd - 1), "cup": won_cup,
            "record": f"{me['w']}-{me['l']}-{me['otl']}", "w": me["w"], "l": me["l"], "otl": me["otl"]}


def _playoff_run(s: Any, tid: str) -> Tuple[bool, int]:
    """(made it, last round played 1-4)."""
    p = getattr(s, "playoff_payload", None) or {}
    if str(p.get("season_year") or "") not in ("", str(_season(s))):
        return False, 0
    best = 0
    for x in p.get("series_list") or p.get("series") or []:
        if tid in (str(x.get("team_high_id")), str(x.get("team_low_id"))):
            best = max(best, int(x.get("round_index") or 0))
    return best > 0, best


def season_review(s: Any) -> None:
    """The Cup is handed out: the owner sits you down, and computer GMs answer for their year too."""
    st = ensure(s)
    if (st.get("review") or {}).get("season") == _season(s) or st["status"] != "ok":
        return
    tid = _uid(s)
    if st["team_id"] != tid:
        return
    g = st.get("goal") or {}
    if g.get("season") != _season(s):
        return
    a = achieved(s, tid)
    if a["w"] + a["l"] + a["otl"] < 20:
        return
    diff = a["idx"] - g["idx"]
    if g["idx"] == 0:
        diff = a["idx"] if a["idx"] else (0 if a["pts"] >= g["target"] else -1)
    hard = 1.35 - 0.7 * _own(_teams(s).get(tid), "patience")
    d = 25.0 if diff >= 2 else 17.0 if diff == 1 else 11.0 if diff == 0 else (MISS if diff == -1 else MISS2 if diff == -2 else MISS3) * hard
    if g.get("promise") == "more" and diff < 0:
        d *= 1.3
    if a["cup"]:
        d = 40.0
    before = st["trust"]
    rows = []
    goal = goal_text(g["idx"], g["target"])
    _move(st, d, f"{'Goal met' if diff >= 0 else 'Goal missed'}: {goal}", s)
    rows.append({"text": goal, "met": diff >= 0, "note": a["text"], "delta": st["why"][0]["delta"]})
    wish = g.get("wish")
    if wish:
        try:
            ok, note = _wish_state(s, tid, wish)
            _move(st, 6.0 if ok else -4.0, wish["text"], s)
            rows.append({"text": wish["text"], "met": ok, "note": note, "delta": st["why"][0]["delta"]})
        except Exception:
            _log.exception("owner's wish could not be judged")
    try:
        from services.club_sale import judge

        judge(s, a["idx"])
    except Exception:
        _log.exception("the new owner's plan could not be judged")
    ca = s.gm_career
    ca["goals_met" if diff >= 0 else "goals_missed"] += 1
    stint = ca["stints"][-1]
    stint["w"] += a["w"]
    stint["l"] += a["l"]
    stint["otl"] += a["otl"]
    stint["playoffs"] += int(a["made"])
    stint["rounds"] += a["rounds"]
    stint["cups"] += int(a["cup"])
    stint["seasons"].append({"season": _season(s), "label": _label(_season(s)), "record": a["record"], "pts": a["pts"], "result": a["text"], "goal": goal, "met": diff >= 0,
                             "trust": round(st["trust"])})
    st["years"] = max(0, int(st["years"]) - 1)
    st["review"] = {"season": _season(s), "label": _label(_season(s)), "rows": rows, "before": round(before), "after": round(st["trust"]), "record": a["record"], "result": a["text"], "cup": a["cup"]}
    try:
        _gm_carousel(s)
    except Exception:
        _log.exception("GM changes around the league failed")
    if st["trust"] < SACK and not st["safe"]:
        _sack(s, st, a["text"] + ".")
        return
    if st["years"] <= 0:
        if st["trust"] < RENEW and not st["safe"]:
            _sack(s, st, "Your contract ran out and the owner did not offer a new one.", contract=True)
            return
        st["status"] = "renew"
        st["deal"] = 2 + int(st["trust"] >= 55) + int(st["trust"] >= 70) + int(st["trust"] >= 85)
        _popup(s, "renew", "The owner offers you a new deal", f"Your contract is up. {owner(s, tid)['name']} offers {st['deal']} more years.", "Read the offer", "success")
        return
    _outside_call(s, st)
    _popup(s, "review", "Your season review is in", f"{a['text']}. The owner's trust went from {st['review']['before']} to {st['review']['after']}.", "Read the review",
           "success" if diff >= 0 else "warning")


def _outside_call(s: Any, st: Dict[str, Any]) -> None:
    st["call"] = None
    rep = reputation(s)
    if rep < 60 or _rng(s, "call", _season(s)).random() > 0.25 + (rep - 60) * 0.01:
        return
    offers = _make_offers(s, 1, want_good=True)
    if offers:
        st["call"] = {"season": _season(s), "offer": offers[0]}


def _sack(s: Any, st: Dict[str, Any], why: str, *, contract: bool = False) -> None:
    tid = _uid(s)
    t = _teams(s)[tid]
    st["status"] = "fired"
    st["fired"] = {"why": why, "contract": contract, "season": _season(s), "phase": str(getattr(s, "phase", ""))}
    n = 4 if reputation(s) >= 60 else 3 if reputation(s) >= 25 else 2
    st["offers"] = _make_offers(s, n)
    _wire(s, f"{_abbr(t)} part ways with their GM", f"The {_name(t)} are looking for a new general manager. {why}", tid)
    _popup(s, f"fired{_day(s)}", "You have been let go", f"{why} {len(st['offers'])} clubs want to talk to you.", "See your offers", "danger")


# ------------------------------------------------------------------ other clubs
def _heat(s: Any) -> Dict[str, float]:
    try:
        from services import bench_buzz_features as bb

        return {r["team_id"]: float(r["heat"]) for r in bb._hot_seat(s, _records(s))["gms"]}
    except Exception:
        _log.debug("GM heat failed", exc_info=True)
        return {}


def _club_card(s: Any, tid: str, *, recs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from services.contract_economy import _player_age, _player_ovr, _player_potential99

    t = _teams(s)[tid]
    recs = recs if recs is not None else _records(s)
    roster = sorted(getattr(t, "roster", None) or [], key=_player_ovr, reverse=True)
    kids = [p for a in ("roster", "ahl_roster", "prospect_pool") for p in getattr(t, a, None) or [] if _player_age(p) <= 22]
    kid = max(kids, key=_player_potential99, default=None)
    good = sum(1 for p in kids if _player_potential99(p) >= 85)
    space = 0.0
    try:
        from app.sim_engine.economy.cap_engine import calculate_team_cap_snapshot

        space = float(calculate_team_cap_snapshot(t, s.sim.league).get("usableCapSpace") or 0.0)
    except Exception:
        _log.debug("cap room failed", exc_info=True)
    r = recs.get(tid) or {}
    ranked = sorted(recs, key=lambda k: -recs[k]["pts"])
    return {"team_id": tid, "abbr": _abbr(t), "club": _name(t), "record": r.get("record") or "0-0-0", "pts": int(r.get("pts") or 0), "rank": ranked.index(tid) + 1 if tid in ranked else None,
            "result": achieved_text(s, tid), "star": {"name": roster[0].identity.name, "ovr": round(_player_ovr(roster[0]))} if roster else None,
            "kid": {"name": kid.identity.name, "pot": round(_player_potential99(kid))} if kid is not None else None, "kids_good": good,
            "space": round(space, 1), "owner": owner(s, tid)}


def achieved_text(s: Any, tid: str) -> str:
    if str(getattr(s, "phase", "")) in ("regular", "preseason", "playoffs", "playoff_ready"):
        return ""
    return achieved(s, tid)["text"]


def _make_offers(s: Any, n: int, want_good: bool = False) -> List[Dict[str, Any]]:
    """Desks that are open: the clubs whose own GM is in the most trouble. A bigger name draws a better club."""
    recs = _records(s)
    heat = _heat(s)
    rng = _rng(s, "offers", _season(s), _day(s), want_good)
    mine = {x["team_id"] for x in (getattr(s, "gm_career", None) or {}).get("stints") or []}
    left = [k for k in _teams(s) if k != _uid(s) and k not in mine]
    order = sorted(left, key=lambda k: -(heat.get(k, 30.0) + rng.uniform(0, 14)))
    rep = reputation(s)
    picks = order[: max(1, n - 1)] if n > 1 else []
    good = sorted((k for k in left if k not in picks), key=lambda k: -((recs.get(k) or {}).get("pts") or 0) + rng.uniform(0, 12))
    if good:
        start = 3 if want_good or rep >= 60 else 10 if rep >= 35 else 18
        picks.append(good[min(start, len(good) - 1)])
    out = []
    for k in picks[:n]:
        c = _club_card(s, k, recs=recs)
        c["years"] = 4 if rep >= 60 else 3 if rep >= 30 else 2
        c["start_trust"] = 60 if rep >= 60 else 55 if rep >= 30 else 48
        c["ask"] = goal_text(fair_goal(s, k), _target_points(s, k))
        out.append(c)
    return sorted(out, key=lambda c: -(c["pts"]))


def _new_gm(s: Any, tid: str, salt: Any) -> str:
    rng = _rng(s, "newgm", tid, salt)
    used = {str(getattr(t, "gm_name", "") or "") for t in _teams(s).values()}
    for _ in range(40):
        nm = f"{rng.choice(_GM_FIRST)} {rng.choice(_GM_LAST)}"
        if nm not in used:
            break
    try:
        from services.after_hockey import new_gm

        nm = new_gm(s, tid, rng) or nm
    except Exception:
        _log.exception("former player not hired as GM")
    t = _teams(s)[tid]
    t.gm_name = nm
    t._gm_generation = int(getattr(t, "_gm_generation", 0) or 0) + 1
    prof = (getattr(s, "cpu_franchise_profiles", None) or {}).get(tid)
    if isinstance(prof, dict) and isinstance(prof.get("ideology"), dict):
        for k in ("aggression", "patience", "future_asset_preference", "risk_tolerance", "trade_frequency_preference"):  # a new boss trades his own way
            prof["ideology"][k] = round(rng.uniform(0.3, 0.8), 3)
    rel = (getattr(s, "gm_powers", None) or {}).get("relations")
    if isinstance(rel, dict):
        rel.pop(tid, None)
    return nm


def _gm_carousel(s: Any) -> None:
    heat = _heat(s)
    rng = _rng(s, "carousel", _season(s))
    champ = str(getattr(s, "champion_id", "") or "")
    out = [k for k in sorted(heat, key=lambda k: -heat[k]) if k not in (_uid(s), champ) and heat[k] >= 48 and not _playoff_run(s, k)[0]][:5]
    for k in out:
        if rng.random() > 0.35 + (heat[k] - 48) * 0.02:
            continue
        t = _teams(s)[k]
        old = str(getattr(t, "gm_name", "") or "their GM")
        new = _new_gm(s, k, _season(s))
        _wire(s, f"{_abbr(t)} change GMs", f"The {_name(t)} fired general manager {old} and hired {new}. {achieved(s, k)['text']}.", k)


# ------------------------------------------------------------------ taking over another club
_FRESH = (  # things that belonged to the old desk
    "pending_decisions", "pending_ui_popups", "press_conference_queue", "gm_active_meetings", "cpu_inbound_trade_offers", "cpu_inbound_call_log", "_agreed_trade_packages", "ntc_waivers",
    "resign_negotiations", "resign_payload", "resign_phase_outcomes", "farm_desk", "ahl_dev_plan", "ahl_lines", "echl_lines", "lines", "_lineup_roster_snapshot",
    "_org_watch", "_org_watch_names", "_gm_morale_watch", "_gm_league_wire", "_user_suspension_watch", "trade_stability_roster_flags", "universe_promises",
    "universe_trade_demands", "universe_interaction_queue", "cpu_meeting_last", "meeting_team_talks", "hub_warnings", "_callup_declined", "_waiver_paused_for",
    "user_unqualified_rfa_report", "deadline_day", "active_cause_storylines", "_concern_story_last_day", "_decision_player_cooldown", "trade_demands",
    "own_fa_window_signings", "_team_identity_cache", "_captain_season", "_strength_roster_rev", "_trade_eval_cache", "_meeting_club_id", "_lpl_synced_rev",
)


def _reset_attr(s: Any, name: str) -> None:
    if not hasattr(s, name):
        return
    for f in fields(s) if hasattr(s, "__dataclass_fields__") else ():
        if f.name == name:
            setattr(s, name, f.default_factory() if f.default_factory is not MISSING else f.default)
            return
    delattr(s, name)


def switch_club(s: Any, new: str) -> None:
    """Move the user to another club's desk. The old club keeps its people and goes back to a computer GM."""
    old = _uid(s)
    teams = _teams(s)
    new = str(new)
    if new == old or new not in teams:
        raise ValueError("Pick another club.")
    told, tnew = teams[old], teams[new]
    for t in (told, tnew):
        for k in list(vars(t)):
            if k.startswith(("_user_", "_franchise_saved_", "_franchise_deployed", "_franchise_lineup")):
                try:
                    delattr(t, k)
                except AttributeError:
                    pass
        for k in ("_unit_on_ice", "_tac_cache", "_tactic_profile_cache", "_chemistry_cache", "_unit_chem_cache", "_gm_st_raw_cache", "_gm_st_profile_cache", "_gm_goalie_start_state"):
            if hasattr(t, k):
                try:
                    setattr(t, k, None)
                except Exception:
                    _log.debug("cache reset failed", exc_info=True)
    for name in _FRESH:
        _reset_attr(s, name)
    for k in list(vars(s)):
        if k.startswith("_cached_"):
            setattr(s, k, None)
    s.user_team_id = new
    s.sim.team = tnew
    s.sim.coach = getattr(tnew, "coach", None)
    lg = s.sim.league
    for k in ("_franchise_user_team_id", "_user_team_id"):
        if hasattr(lg, k):
            setattr(lg, k, new)
    prof = getattr(s, "cpu_franchise_profiles", None)
    if isinstance(prof, dict):
        prof.pop(new, None)
    _new_gm(s, old, ("after", _season(s), _day(s)))
    tnew.gm_name = ""
    gp = getattr(s, "gm_powers", None)
    if isinstance(gp, dict):
        gp["owner"] = {"approvals": {}, "asks": []}
        for k, empty in (("fc_ledger", []), ("favors", {}), ("scheduled", []), ("auctions", {}), ("permissions", {}), ("holds", {}), ("loans", []), ("shopping", {}), ("leverage", {}),
                         ("rivals", {}), ("coach", {"requests": [], "history": []}), ("acquired", {}), ("expansion", {"protected": [], "side_deals": []}),
                         ("frenzy", {"day": -1, "hour": 9, "calls": []}), ("ahl_playoff", {"season": 0, "eligible": [], "paper": []})):
            gp[k] = empty
        (gp.get("relations") or {}).pop(new, None)
        gp["rev"] = int(gp.get("rev") or 0) + 1
    sp = getattr(s, "espionage", None)
    if isinstance(sp, dict):
        sp["active_op"] = None
    gf = getattr(s, "goofy_front_office", None)
    if isinstance(gf, dict):
        gf["owner_wish"], gf["roster_ids"] = None, []
    pr = getattr(s, "practice", None)
    if isinstance(pr, dict):
        pr["plan"], pr["rest"] = {}, {}
    try:
        from app.sim_engine.systems.tactics import refresh_cpu_systems

        refresh_cpu_systems(told)
    except Exception:
        _log.debug("old club systems refresh failed", exc_info=True)
    try:
        from services import coaching_staff as cs

        cst = cs.ensure(s)
        cst["requests"] = []
        s.head_coach_name = cst["clubs"][new]["head"]["name"]
        s.coach_archetype = str(cst["clubs"][new]["head"].get("style") or getattr(s, "coach_archetype", "balanced"))
        cs.sync_team(s, new)
        cs.sync_team(s, old)
    except Exception:
        _log.exception("bench handover failed")
    try:
        from app.sim_engine.trades.trade_market_adaptive import compute_user_dominance

        compute_user_dominance(lg, dict(getattr(s, "strength_map", None) or {}), new)
    except Exception:
        _log.debug("dominance refresh failed", exc_info=True)
    try:
        from services.national_team import mark_friends

        mark_friends(s)
    except Exception:
        _log.exception("national team bonds failed")
    s._roster_revision = int(getattr(s, "_roster_revision", 0) or 0) + 1
    s._roster_epoch = int(getattr(s, "_roster_epoch", 0) or 0) + 1
    s._lines_revision = int(getattr(s, "_lines_revision", 0) or 0) + 1
    try:
        from services.franchise_sim import invalidate_session_payload_caches

        invalidate_session_payload_caches(s, "gm_moved")
    except Exception:
        _log.exception("cache reset after a move failed")


def _take(s: Any, st: Dict[str, Any], card: Dict[str, Any], left: str) -> Dict[str, Any]:
    old_t = _teams(s)[_uid(s)]
    ca = s.gm_career
    ca["stints"][-1].update(to=_season(s), left=left)
    if left == "Fired":
        ca["fired"] += 1
    mid = str(getattr(s, "phase", "")) == "regular"
    was = str(getattr(_teams(s)[card["team_id"]], "gm_name", "") or "")
    switch_club(s, card["team_id"])
    t = _teams(s)[card["team_id"]]
    since = _season(s) if mid or str(getattr(s, "phase", "")) == "preseason" else _season(s) + 1
    ca["stints"].append(_stint(s, card["team_id"], since))
    keep = {"safe": st["safe"], "log": st["log"], "v": VERSION}
    st.clear()
    st.update(keep, team_id=card["team_id"], status="ok", trust=float(card["start_trust"]), years=int(card["years"]), since=since, why=[], offers=[], plea_used=False,
              review=None, goal=None, drift=0.0, week=_day(s) // 7, ultimatum=None, call=None)
    if mid or str(getattr(s, "phase", "")) == "preseason":
        _new_goal(s, st)                                      # in summer the new owner sets it when camp opens
    if mid:                                                   # a club you join halfway is judged on what it still can do
        st["goal"]["idx"] = min(st["goal"]["idx"], 1)
        st["goal"]["fair"] = st["goal"]["idx"]
        st["goal"]["target"] = max(50, int(card["pts"] + (84 - _gp(s, card["team_id"])) * 1.0))
        st["met_for"] = (st["goal"]["season"], card["team_id"])
    st["log"] = ([{"season": _season(s), "text": f"Took over the {_name(t)}"}] + st["log"])[:30]
    _wire(s, f"{_abbr(t)} hire a new GM", f"The {_name(t)} picked the former {_name(old_t)} GM to build their first team." if card.get("expansion") else
          f"The {_name(t)} let {was or 'their general manager'} go and hired the former {_name(old_t)} GM.", card["team_id"])
    if card.get("expansion"):
        from services.expansion_club import begin

        begin(s, start=False)
    return {"ok": True, "message": f"You are the new GM of the {_name(t)}.", "moved": True, "team_id": card["team_id"]}


def _gp(s: Any, tid: str) -> int:
    return int((_records(s).get(tid) or {}).get("gp") or 0)


# ------------------------------------------------------------------ what the user can do
def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = ensure(s)
    do = str(body.get("do") or "")
    if do == "safe":
        st["safe"] = bool(body.get("on"))
        return {"ok": True, "message": "The owner can no longer fire you." if st["safe"] else "The owner can fire you again."}
    if do == "promise":
        g = st["goal"]
        if st["status"] != "ok" or g.get("promise") or _gp(s, _uid(s)) > 10 or str(getattr(s, "phase", "")) not in ("preseason", "regular"):
            raise ValueError("The goal is set for this season.")
        kind = str(body.get("kind") or "agree")
        step = {"less": -1, "agree": 0, "more": 1}[kind]
        if not 0 <= g["fair"] + step < len(LADDER):
            raise ValueError("The owner will not move the goal that way.")
        g["idx"], g["promise"] = g["fair"] + step, kind
        if step:
            _move(st, 6.0 * step, "You promised more" if step > 0 else "You talked the goal down", s)
        return {"ok": True, "message": f"Goal set: {goal_text(g['idx'], g['target'])}."}
    if do == "plea":
        if st["status"] != "fired" or st["plea_used"]:
            raise ValueError("The owner has already heard you out.")
        st.update(status="ok", plea_used=True, trust=32.0, years=1, offers=[], fired=None, ultimatum={"open": False})
        st["why"] = ([{"text": "You talked the owner into one more year", "delta": 0, "season": _season(s), "day": _day(s)}] + st["why"])[:24]
        return {"ok": True, "message": "You keep your job for one more year. This is the last chance."}
    if do == "renew":
        if st["status"] != "renew":
            raise ValueError("There is no contract offer on your desk.")
        if body.get("yes"):
            st.update(status="ok", years=int(st["deal"]))
            st["log"] = ([{"season": _season(s), "text": f"Signed for {st['deal']} more years"}] + st["log"])[:30]
            return {"ok": True, "message": f"Signed. You have {st['deal']} more years."}
        st["status"], st["fired"] = "fired", {"why": "You turned down a new contract.", "contract": True, "own_choice": True, "season": _season(s), "phase": str(getattr(s, "phase", ""))}
        st["plea_used"] = True
        st["offers"] = _make_offers(s, 4 if reputation(s) >= 45 else 3)
        return {"ok": True, "message": "You are free to talk to other clubs."}
    if do == "take":
        tid = str(body.get("team_id") or "")
        call = st.get("call") or {}
        if st["status"] == "fired":
            card = next((c for c in st["offers"] if c["team_id"] == tid), None)
            left = "Left" if (st.get("fired") or {}).get("own_choice") else "Contract ended" if (st.get("fired") or {}).get("contract") else "Fired"
        else:
            card = call.get("offer") if (call.get("offer") or {}).get("team_id") == tid and _call_open(s, st) else None
            left = "Left"
        if not card:
            raise ValueError("That club is not offering you a job.")
        return _take(s, st, card, left)
    if do == "decline_call":
        st["call"] = None
        return {"ok": True, "message": "You told them you are staying."}
    raise ValueError("Unknown choice.")


def _call_open(s: Any, st: Dict[str, Any]) -> bool:
    if not st.get("call") or st["call"]["season"] != _season(s):
        return False
    stage = st["call"].get("stage", "awards")
    return str(getattr(s, "offseason_stage", "") or "") in ([stage] if isinstance(stage, str) else stage)


# ------------------------------------------------------------------ hooks
def on_offseason_stage(s: Any, stage: str) -> None:
    if stage == "awards":
        from services.challenges import season_over

        try:
            season_over(s)
        except Exception:
            _log.exception("challenge could not be judged")
        season_review(s)
    elif stage == "retirements":
        st = ensure(s)
        st["call"] = None


# ------------------------------------------------------------------ the page
def _mood(v: float) -> Tuple[str, str]:
    return (("Safe", "green") if v >= 60 else ("Steady", "green") if v >= 42 else ("Under pressure", "yellow") if v >= HOT else ("In danger", "red"))


def payload(s: Any) -> Dict[str, Any]:
    st = ensure(s)
    tid = _uid(s)
    t = _teams(s)[tid]
    g = st.get("goal") or {}
    recs = _records(s)
    me = recs.get(tid) or {}
    gp = int(me.get("gp") or 0)
    word, tone = _mood(st["trust"])
    phase = str(getattr(s, "phase", "") or "")
    live = phase in ("preseason", "regular")
    need = PACE[g["idx"]] if g.get("idx") else float(g.get("target") or 0)
    pace = round(float(me["pts"]) / gp * 84) if gp else None
    wish = None
    if g.get("wish"):
        try:
            ok, note = _wish_state(s, tid, g["wish"])
            wish = {"text": g["wish"]["text"], "met": ok, "note": note}
        except Exception:
            _log.debug("wish progress failed", exc_info=True)
    can = bool(g) and live and st["status"] == "ok" and not g.get("promise") and gp <= 10
    choices = []
    if can:
        for kind, step, note in (("less", -1, "Trust drops by 6 now"), ("agree", 0, "The goal the owner asked for"), ("more", 1, "Trust rises by 6 and the budget grows 2%. Missing costs more")):
            i = g["fair"] + step
            if 0 <= i < len(LADDER):
                choices.append({"kind": kind, "text": goal_text(i, g["target"]), "note": note})
    why = list(st["why"])
    if live and gp >= 8 and abs(st["drift"]) >= 0.5:
        why.insert(0, {"text": "Results so far this season", "delta": round(st["drift"], 1), "season": _season(s), "day": -1})
    mult = (budget_mult(s, tid) - 1) * 100
    ult = st.get("ultimatum") if (st.get("ultimatum") or {}).get("open") else None
    job = {
        "status": st["status"], "club": _name(t), "abbr": _abbr(t), "team_id": tid, "trust": round(st["trust"]), "word": word, "tone": tone, "years": st["years"], "since": _label(st["since"]),
        "owner": owner(s, tid), "goal": {"text": goal_text(g["idx"], g["target"]), "season": _label(g["season"]), "promise": g.get("promise"), "pace": pace, "need": round(need), "gp": gp,
                                         "on_track": None if pace is None or gp < 8 else pace >= need} if g else None,
        "wish": wish, "choices": choices, "why": why[:6], "review": st.get("review"), "safe": st["safe"], "fired": st.get("fired") if st["status"] == "fired" else None,
        "offers": st["offers"] if st["status"] == "fired" else [], "can_plead": st["status"] == "fired" and not st["plea_used"], "deal": st.get("deal") if st["status"] == "renew" else None,
        "call": st["call"]["offer"] if _call_open(s, st) and st["status"] == "ok" else None,
        "ultimatum": {"games": ult["games"], "wins": ult["wins"], "played": gp - ult["gp"], "won": int(me.get("w") or 0) - ult["w"]} if ult else None,
        "perks": [{"text": "Big trades need no owner approval", "at": 75, "on": st["trust"] >= 75},
                  {"text": "Normal payroll budget" if abs(mult) < 0.05 else f"Payroll budget {'up' if mult > 0 else 'down'} {abs(mult):.1f}%", "at": None, "on": mult > 0.05}],
    }
    ca = s.gm_career
    from services.challenges import payload as challenge

    return {"job": job, "challenge": challenge(s), "career": {"reputation": reputation(s), "goals_met": ca["goals_met"], "goals_missed": ca["goals_missed"], "stints": list(reversed(ca["stints"]))}}
