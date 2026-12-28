"""National team job: a country asks you to run its team at a big tournament.

Best-on-best years (World Cup of Hockey, Olympics) ask in the autumn. The spring World
Championship asks when your club misses the playoffs. You name the roster, then pick the
starting goalie and the way of playing before each game. The tournament itself is the same
one everybody sees in the International hub (services.international_tournaments); this file
only puts your choices into it and remembers how you did.

State lives on ``session.national_team``:
  offers  {"id", "event", "expires", "rows": [...]}  or None
  job     {"id", "code", "stage": pick|live|done, "picks": [...], "plans": {iso: {...}}, ...} or None
  history [...], friends {player_id: country}, rep (points added to the GM's name)
"""
from __future__ import annotations

import logging
import random
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from services import international_tournaments as it

_log = logging.getLogger(__name__)

ASK_DAYS = 85          # days before the first game that the calls come
ANSWER_DAYS = 21       # how long an offer stays open
DUE_DAYS = 6           # the roster is named this many days before the first game
STYLES = {
    "press": {"name": "Chase the puck", "beats": "puck", "text": "More goals at both ends. Beats teams that hold the puck."},
    "puck": {"name": "Hold the puck", "beats": "trap", "text": "A normal, patient game. Beats teams that sit back."},
    "trap": {"name": "Sit back", "beats": "press", "text": "Few goals at both ends. Beats teams that chase. Good when you are the weaker team."},
}
STYLE_ODDS = {"CAN": "press", "USA": "press", "SWE": "puck", "FIN": "trap", "CZE": "puck", "SUI": "trap", "SVK": "trap", "GER": "press"}


def _d(iso: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(iso)[:10])
    except ValueError:
        return None


def _day_text(iso: Any) -> str:
    d = _d(iso)
    return f"{d.strftime('%B')} {d.day}" if d else ""


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "national_team", None)
    if not isinstance(st, dict):
        st = {}
        s.national_team = st
    for k, v in (("offers", None), ("job", None), ("history", []), ("friends", {}), ("rep", 0.0), ("asked", [])):
        st.setdefault(k, v)
    return st


def _name(code: str) -> str:
    return it.NATIONS.get(code, (code, ""))[0]


def _nation(code: str) -> Dict[str, Any]:
    return it._nation(code)


def _popup(s: Any, key: str, headline: str, body: str, button: str = "Open national team", tone: str = "info", stop: bool = True) -> None:
    try:
        from services.user_season_alerts import _popup as show

        show(s, f"natl:{key}", {
            "headline": headline, "summary": body, "body": body, "source_label": "National team", "theme": tone, "event_type": "national_team",
            "interrupt_sim": stop, "summer": str(getattr(s, "phase", "")) not in ("regular", "preseason", "playoffs"),
            "actions": [{"id": "open_country", "label": button}]})
    except Exception:
        _log.debug("national team popup failed", exc_info=True)


def _meta(s: Any, mid: str) -> Optional[Dict[str, Any]]:
    sy = int(getattr(s, "season_calendar_year", 0) or 0)
    return next((m for k in (0, -1) for m in it.season_metas(s, sy + k) if m["id"] == mid), None)


def rep_points(s: Any) -> float:
    st = getattr(s, "national_team", None)
    return float(st.get("rep") or 0.0) if isinstance(st, dict) else 0.0


def mark_friends(s: Any) -> None:
    """Players you took to a tournament would like to work with you again: their file carries your
    club, and services.contract_economy reads it when they weigh an offer. Run again when you change clubs."""
    friends = state(s)["friends"]
    if not friends:
        return
    tid = str(getattr(s, "user_team_id", "") or "")
    league = getattr(getattr(s, "sim", None), "league", None)
    pools = [getattr(t, a, None) or [] for t in getattr(league, "teams", None) or [] for a in ("roster", "ahl_roster", "injured_reserve")]
    pools += [getattr(league, a, None) or [] for a in ("free_agents", "overseas_free_agents")]
    for pool in pools:
        for p in pool:
            code = friends.get(str(it._ce()._player_id(p)))
            if code:
                p.national_gm_bond = {"team_id": tid, "country": _name(code)}
            elif getattr(p, "national_gm_bond", None):
                p.national_gm_bond = None


# ------------------------------------------------------------------ who can play
def _busy_clubs(s: Any, meta: Dict[str, Any]) -> Optional[set]:
    return it._season_alive_playoff_teams(s) if meta["kind"] == "worlds" else None


def _candidates(s: Any, meta: Dict[str, Any], code: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(players who would come, best first; players who said no)."""
    kind = meta["kind"]
    nhl_only = kind in it.NO_MEDALS
    rows = [r for _p, r in it._pool_by_nation(s, alive_team_ids=_busy_clubs(s, meta), include_minors=not nhl_only, skip_hurt=True).get(code, [])]
    no: List[Dict[str, Any]] = []
    if kind == "worlds":
        keep = []
        for r in rows:
            (keep if it._will_go(s, meta["id"], r) else no).append(r)
        rows = keep
    key = lambda r: (-r["ovr"], r["age"], r["id"])  # noqa: E731
    return sorted(rows, key=key), sorted(no, key=key)[:6]


def _staff_pick(rows: List[Dict[str, Any]], kind: str, keep: Tuple[str, ...] = ()) -> List[str]:
    """Best available at each spot, around the players already named."""
    out: List[str] = []
    for grp, n in zip("FDG", it.ROSTER_SIZE[kind]):
        g = [r["id"] for r in rows if r["pos"] == grp]
        mine = [x for x in keep if x in g][:n]
        out += mine + [x for x in g if x not in mine][: n - len(mine)]
    return out


def apply_picks(s: Any, meta: Dict[str, Any], rosters: Dict[str, List[Dict[str, Any]]]) -> None:
    """Swap the federation's automatic roster for yours. Called while the tournament is built."""
    job = state(s).get("job")
    if not job or job.get("id") != meta["id"] or job.get("code") not in rosters:
        return
    code = job["code"]
    rows, _no = _candidates(s, meta, code)
    ids = _staff_pick(rows, meta["kind"], tuple(job.get("picks") or ()))
    by_id = {r["id"]: r for r in rows}
    mine = [dict(by_id[i]) for i in ids if i in by_id]
    fill = [r for r in rosters[code] if r.get("npc")]
    for grp, n in zip("FDG", it.ROSTER_SIZE[meta["kind"]]):
        short = n - sum(1 for r in mine if r["pos"] == grp)
        mine += [r for r in fill if r["pos"] == grp][: max(0, short)]
    rosters[code] = mine
    job["picks"] = [r["id"] for r in mine if not r.get("npc")]


def ratings(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    def top(grp: str, n: int) -> float:
        v = sorted((r["ovr"] for r in rows if r["pos"] == grp), reverse=True)[:n]
        return round(sum(v) / len(v), 1) if v else 0.0

    return {"attack": top("F", 12), "defence": top("D", 6), "goal": top("G", 1)}


def _pairs(rows: List[Dict[str, Any]]) -> int:
    """Pairs of skaters who already play together for the same club."""
    n: Dict[str, int] = {}
    for r in rows:
        if r["pos"] != "G" and r.get("team_id"):
            n[r["team_id"]] = n.get(r["team_id"], 0) + 1
    return sum(k * (k - 1) // 2 for k in n.values())


# ------------------------------------------------------------------ the bench
def usual_style(s: Any, mid: str, code: str) -> str:
    r = it._rng(it._salt(s), mid, code, "style")
    fav = STYLE_ODDS.get(code)
    return fav if fav and r.random() < 0.65 else r.choice(list(STYLES))


def _style_today(s: Any, mid: str, code: str, iso: str) -> str:
    """Three games in four a team plays its usual way."""
    r = it._rng(it._salt(s), mid, code, iso, "today")
    usual = usual_style(s, mid, code)
    return usual if r.random() < 0.75 else r.choice([k for k in STYLES if k != usual])


def goalie_form(s: Any, mid: str, pid: str, iso: str) -> str:
    x = it._rng(it._salt(s), mid, pid, iso, "form").random()
    return "sharp" if x < 0.28 else "off" if x > 0.75 else "normal"


def _plan(job: Dict[str, Any], iso: str) -> Dict[str, Any]:
    plans = job.get("plans") or {}
    if iso in plans:
        return plans[iso]
    past = [k for k in plans if k < iso]
    return {"style": plans[max(past)]["style"]} if past else {}


def bench(s: Any, mid: str, a: str, b: str, iso: str) -> Optional[Dict[str, Any]]:
    """What your choices do to one game: goal rates for and against, and who starts in net."""
    job = state(s).get("job")
    if not job or job.get("id") != mid or job.get("stage") == "pick" or job["code"] not in (a, b):
        return None
    code = job["code"]
    opp = b if code == a else a
    plan = _plan(job, iso)
    mine = plan.get("style") if plan.get("style") in STYLES else "puck"
    theirs = _style_today(s, mid, opp, iso)
    up, down = {"press": (1.12, 1.10), "puck": (1.0, 1.0), "trap": (0.84, 0.82)}[mine]
    if STYLES[mine]["beats"] == theirs:
        up, down = up * 1.10, down * 0.91
    elif STYLES[theirs]["beats"] == mine:
        up, down = up * 0.92, down * 1.09
    up *= 1.0 + 0.008 * min(int(job.get("pairs") or 0), 10)
    up *= 1.0 - 0.03 * max(0, 4 - int(job.get("centres") if job.get("centres") is not None else 4))
    gs = job.get("goalies") or []
    pick = next((g for g in gs if g["id"] == plan.get("goalie")), gs[0] if gs else None)
    if pick:
        down *= 1.0 - 0.015 * (pick["ovr"] - gs[0]["ovr"])
        down *= {"sharp": 0.89, "off": 1.13}.get(goalie_form(s, mid, pick["id"], iso), 1.0)
    return {"team": code, "for": up, "against": down, "goalie": pick["id"] if pick else ""}


# ------------------------------------------------------------------ the calls
def _goal(rank: int, n: int) -> Tuple[int, str]:
    """(worst finishing place that still counts, in words). Places start at 0."""
    if rank <= 2:
        return 1, "Reach the final"
    if rank <= 4:
        return 3, "Reach the semifinals"
    if rank <= 8 and n > 8:
        return 7, "Reach the quarterfinals"
    if rank <= 8:
        return 5, "Get out of the group"
    return n - 3, "Do not finish in the bottom two"


def _make_offers(s: Any, meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    from services.gm_career import reputation

    _groups, rosters, strengths = it.build_rosters(s, meta, _busy_clubs(s, meta))
    order = sorted(strengths, key=lambda c: -strengths[c])
    rep = reputation(s)
    lo = 0 if rep >= 70 else 1 if rep >= 55 else 2 if rep >= 45 else 3
    rng = it._rng(it._salt(s), meta["id"], "calls")
    near = order[lo: lo + 5]
    codes = rng.sample(near, min(3, len(near)))
    hist = state(s)["history"]
    if hist and hist[-1].get("met") and hist[-1]["code"] in order and hist[-1]["code"] not in codes:
        codes = [hist[-1]["code"]] + codes[:2]
    out = []
    for c in sorted(codes, key=order.index):
        rank = order.index(c) + 1
        worst, text = _goal(rank, len(order))
        rows = sorted((r for r in rosters[c] if not r["npc"]), key=lambda r: -r["ovr"])
        out.append({**_nation(c), "rank": rank, "of": len(order), "goal": text, "worst": worst,
                    "stars": [{"name": r["name"], "ovr": round(r["ovr"]), "club": r["club"]} for r in rows[:3]],
                    "yours": sum(1 for r in rows if r["is_user"]), "again": bool(hist and hist[-1].get("met") and hist[-1]["code"] == c)})
    return out


def _call(s: Any, st: Dict[str, Any], meta: Dict[str, Any], expires: str) -> None:
    st["asked"] = (st["asked"] + [meta["id"]])[-12:]
    rows = _make_offers(s, meta)
    if not rows:
        return
    st["offers"] = {"id": meta["id"], "event": meta["name"], "start": meta["start"], "expires": expires, "rows": rows}
    names = [r["name"] for r in rows]
    who = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    until = f"Answer by {_day_text(expires)}." if expires else "Answer before the second round starts."
    _popup(s, f"{meta['id']}:call", "A country wants you", f"{who} want{'s' if len(names) == 1 else ''} you to run the team at the {meta['name']}. You keep your club. {until}", "See the offers")


def on_day(s: Any, iso: str) -> None:
    """Once a league day, after the tournaments have moved."""
    today = _d(iso)
    if today is None:
        return
    st = state(s)
    sy = int(getattr(s, "season_calendar_year", 0) or 0)
    off = st.get("offers")
    if off and off.get("expires") and iso >= off["expires"]:
        st["offers"] = None
    job = st.get("job")
    if str(getattr(s, "phase", "")) == "regular" and not st.get("offers") and not (job and job["stage"] != "done"):
        for meta in it.season_metas(s, sy):
            if meta["kind"] not in ("world_cup", "olympics") or meta["id"] in st["asked"]:
                continue
            left = (_d(meta["start"]) - today).days
            if DUE_DAYS + 7 < left <= ASK_DAYS:
                _call(s, st, meta, (min(today + timedelta(days=ANSWER_DAYS), _d(meta["start"]) - timedelta(days=DUE_DAYS + 5))).isoformat())
    if not job or job["stage"] == "done":
        return
    job["through"] = iso
    meta = _meta(s, job["id"])
    if meta is None or meta["kind"] == "worlds":
        return
    if job["stage"] == "pick":
        left = (_d(job["due"]) - today).days
        if left <= 0:
            _name_team(s, st, job, meta)
        elif left <= 7 and len(job["picks"]) < sum(it.ROSTER_SIZE[meta["kind"]]):
            _popup(s, f"{job['id']}:due", f"Name your {_name(job['code'])} team",
                   f"The roster is due on {_day_text(job['due'])}. Your staff fills any spot you leave open.", "Pick the team")
    if job["stage"] == "live":
        _game_news(s, st, job, iso)


def on_playoffs(s: Any, current_round: int) -> None:
    """The Worlds call: only a GM whose club is out can take it."""
    st = state(s)
    sy = int(getattr(s, "season_calendar_year", 0) or 0)
    meta = next((m for m in it.season_metas(s, sy) if m["kind"] == "worlds"), None)
    if meta is None:
        return
    job = st.get("job")
    if current_round >= 2:
        if (st.get("offers") or {}).get("id") == meta["id"]:
            st["offers"] = None
        if job and job["id"] == meta["id"] and job["stage"] == "pick":
            _name_team(s, st, job, meta)
        return
    if meta["id"] in st["asked"] or (job and job["stage"] != "done"):
        return
    alive = it._season_alive_playoff_teams(s)
    if alive and str(getattr(s, "user_team_id", "")) not in alive:
        st["offers"] = None
        _call(s, st, meta, "")


def _take(s: Any, st: Dict[str, Any], code: str) -> Dict[str, Any]:
    off = st.get("offers")
    row = next((r for r in (off or {}).get("rows") or [] if r["code"] == code), None)
    if row is None:
        return {"ok": False, "message": "That offer is gone."}
    meta = _meta(s, off["id"])
    due = (_d(meta["start"]) - timedelta(days=DUE_DAYS)).isoformat() if meta["kind"] != "worlds" else ""
    st["job"] = {"id": meta["id"], "event": meta["name"], "kind": meta["kind"], "code": code, "stage": "pick", "picks": [], "plans": {},
                 "due": due, "goal": row["goal"], "worst": row["worst"], "rank": row["rank"], "through": "", "seen": []}
    st["offers"] = None
    it._storyline(s, f"{_name(code)} names its general manager", f"{_name(code)} picked a club GM to build its team for the {meta['name']}.", heat=60)
    return {"ok": True, "message": f"You are {_name(code)}'s GM. Now pick the team."}


def _name_team(s: Any, st: Dict[str, Any], job: Dict[str, Any], meta: Dict[str, Any]) -> None:
    """The roster goes in. The players you took and the players you left out both notice."""
    rows, _no = _candidates(s, meta, job["code"])
    by_id = {r["id"]: r for r in rows}
    staff = set(_staff_pick(rows, meta["kind"]))
    job["picks"] = _staff_pick(rows, meta["kind"], tuple(job["picks"]))
    mine = [by_id[i] for i in job["picks"]]
    job["pairs"] = _pairs(mine)
    job["centres"] = sum(1 for r in mine if r["position"] == "C")
    job["goalies"] = sorted(({"id": r["id"], "name": r["name"], "ovr": r["ovr"]} for r in mine if r["pos"] == "G"), key=lambda g: -g["ovr"])
    job["stage"] = "live"
    cut, bonus = [], []
    for r in rows:
        if r["id"] in job["picks"]:
            st["friends"][r["id"]] = job["code"]
            if r["id"] not in staff:
                it._bump_morale(s, r["id"], 5.0)
                bonus.append(r)
        elif r["id"] in staff:
            it._bump_morale(s, r["id"], -5.0 if r["is_user"] else -2.0)
            st["friends"].pop(r["id"], None)
            cut.append(r)
    mark_friends(s)
    job["cut"] = [{"name": r["name"], "ovr": round(r["ovr"]), "yours": r["is_user"]} for r in cut[:5]]
    job["surprise"] = [{"name": r["name"], "ovr": round(r["ovr"]), "yours": r["is_user"]} for r in bonus[:5]]
    if cut:
        it._storyline(s, f"{cut[0]['name']} left off {_name(job['code'])}'s team",
                      f"{_name(job['code'])} named its team for the {job['event']} without {cut[0]['name']}." + (f" {bonus[0]['name']} is the surprise pick." if bonus else ""), heat=65)


def _my_games(b: Dict[str, Any], code: str) -> List[Dict[str, Any]]:
    return sorted((g for g in b.get("games") or [] if code in (g["home"], g["away"])), key=lambda g: g["date"])


def _score(g: Dict[str, Any], code: str) -> Tuple[int, int, str]:
    home = g["home"] == code
    return (g["home_score"], g["away_score"], g["away"]) if home else (g["away_score"], g["home_score"], g["home"])


def _game_news(s: Any, st: Dict[str, Any], job: Dict[str, Any], iso: str) -> None:
    b = it._state(s)["tournaments"].get(job["id"])
    if not b or b.get("completed"):
        return
    games = _my_games(b, job["code"])
    if games and "start" not in job["seen"]:
        job["seen"].append("start")
        opp = _score(games[0], job["code"])[2]
        _popup(s, f"{job['id']}:start", f"{_name(job['code'])} plays {_name(opp)} first",
               f"{_day_text(games[0]['date'])}. Pick your goalie and how you want to play.", "Set up the first game")
    for i, g in enumerate(games):
        if g["date"] != iso or g["id"] in job["seen"]:
            continue
        job["seen"].append(g["id"])
        us, them, opp = _score(g, job["code"])
        extra = {"OT": " in overtime", "SO": " in a shootout"}.get(g["decided"], "")
        nxt = games[i + 1] if i + 1 < len(games) else None
        tail = f"Next: {_name(_score(nxt, job['code'])[2])} on {_day_text(nxt['date'])}, {nxt['label'].lower()}." if nxt else "That is your last game here."
        _popup(s, f"{job['id']}:{g['id']}", f"{_name(job['code'])} {'beats' if us > them else 'loses to'} {_name(opp)}, {max(us, them)}-{min(us, them)}{extra}",
               tail, "Set up the next game" if nxt else "Open national team", "good" if us > them else "danger")


def on_complete(s: Any, b: Dict[str, Any]) -> None:
    st = state(s)
    job = st.get("job")
    if not job or job["id"] != b["id"] or job["stage"] == "done":
        return
    if job["stage"] == "pick":  # simmed straight past the deadline
        job["stage"] = "live"
    place = b["placements"].index(job["code"]) if job["code"] in b["placements"] else len(b["placements"])
    met = place <= int(job["worst"])
    job.update(stage="done", place=place, met=met)
    games = _my_games(b, job["code"])
    won = sum(1 for g in games if g["winner"] == job["code"])
    pts = (6.0 if place == 0 else 3.0 if place <= 2 else 0.0) + (2.0 if met else -3.0)
    st["rep"] = max(-15.0, min(25.0, st["rep"] + pts))
    word = _place_word(b["kind"], place)
    st["history"].append({"id": job["id"], "event": job["event"], "code": job["code"], "name": _name(job["code"]), "flag": _nation(job["code"])["flag"],
                          "place": place, "text": word, "goal": job["goal"], "met": met, "w": won, "l": len(games) - won})
    if place <= 2:
        try:
            from services.gm_career import _move, ensure

            _move(ensure(s), 4.0 if place == 0 else 2.0, f"{word} with {_name(job['code'])} at the {job['event']}", s)
        except Exception:
            _log.debug("national team trust failed", exc_info=True)
    _popup(s, f"{job['id']}:end", f"{_name(job['code'])}: {word.lower() if place > 2 else word}",
           f"{won} wins in {len(games)} games. The goal was: {job['goal'].lower()}. " + ("They want you back next time." if met else "They will look for someone else next time."),
           "See how it went", "good" if met else "danger")


def _place_word(kind: str, place: int) -> str:
    if place == 0:
        return "Champions" if kind in it.NO_MEDALS else "Gold"
    if place == 1:
        return "Lost the final" if kind in it.NO_MEDALS else "Silver"
    if place == 2 and kind not in it.NO_MEDALS:
        return "Bronze"
    if place <= 3:
        return "Out in the semifinals" if kind in it.NO_MEDALS else "Fourth"
    return f"Finished {it._nth(place + 1)}"


# ------------------------------------------------------------------ the desk
def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = state(s)
    do = str(body.get("do") or "")
    if do == "take":
        return _take(s, st, str(body.get("code") or ""))
    if do == "decline":
        st["offers"] = None
        return {"ok": True, "message": "You said no. Your club comes first."}
    job = st.get("job")
    if not job:
        return {"ok": False, "message": "You are not running a national team."}
    meta = _meta(s, job["id"])
    if do == "picks":
        if job["stage"] != "pick":
            return {"ok": False, "message": "The roster is already in."}
        rows, _no = _candidates(s, meta, job["code"])
        pos = {r["id"]: r["pos"] for r in rows}
        ids = [i for i in dict.fromkeys(str(x) for x in body.get("ids") or []) if i in pos]
        for grp, n, word in zip("FDG", it.ROSTER_SIZE[meta["kind"]], ("forwards", "defencemen", "goalies")):
            if sum(1 for i in ids if pos[i] == grp) > n:
                return {"ok": False, "message": f"You can only take {n} {word}."}
        job["picks"] = ids
        return {"ok": True, "message": "Team saved. You can change it until the deadline."}
    if do == "plan":
        b = it._state(s)["tournaments"].get(job["id"])
        nxt = _next_game(job, b)
        if job["stage"] != "live" or not nxt:
            return {"ok": False, "message": "There is no game to plan."}
        now = _plan(job, nxt["date"])
        style = body.get("style") if body.get("style") in STYLES else now.get("style") or "puck"
        goalie = str(body.get("goalie") or now.get("goalie") or "")
        if goalie and goalie not in {g["id"] for g in job.get("goalies") or []}:
            return {"ok": False, "message": "That goalie is not on the team."}
        job["plans"][nxt["date"]] = {"style": style, "goalie": goalie}
        # The games after today are played again with the new plan; the ones already played stay.
        b.update(it._simulate(s, b, b["groups"], b["rosters"], b["strengths"]))
        b["stats"] = it._player_stats(b["games"], b["rosters"])
        return {"ok": True, "message": "Plan set for the next game."}
    return {"ok": False, "message": "Unknown request."}


def _next_game(job: Dict[str, Any], b: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not b or b.get("completed"):
        return None
    return next((g for g in _my_games(b, job["code"]) if g["date"] > str(job.get("through") or "")), None)


def _season_line(s: Any, pid: str) -> Dict[str, Any]:
    r = (getattr(s, "player_season_stats", None) or {}).get(pid) or {}
    gp = int(r.get("gp") or 0)
    if not gp:
        return {"gp": 0}
    if r.get("position") == "G":
        sa = float(r.get("goalie_shots_against") or 0)
        return {"gp": gp, "w": int(r.get("w") or 0), "sv": round(1 - float(r.get("goalie_ga") or 0) / sa, 3) if sa else None}
    return {"gp": gp, "g": int(r.get("g") or 0), "a": int(r.get("a") or 0), "pts": int(r.get("pts") or 0)}


def _pick_view(s: Any, job: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    rows, no = _candidates(s, meta, job["code"])
    size = it.ROSTER_SIZE[meta["kind"]]
    pool: List[Dict[str, Any]] = []
    for grp, n in zip("FDG", size):
        g = [r for r in rows if r["pos"] == grp]
        want = [r for r in g[: n * 2 + 6]] + [r for r in g[n * 2 + 6:] if r["id"] in job["picks"]]
        pool += [{**{k: r[k] for k in ("id", "name", "pos", "position", "age", "club", "team_id")}, "ovr": round(r["ovr"]), "yours": r["is_user"], **_season_line(s, r["id"])} for r in want]
    _g, rosters, strengths = it.build_rosters(s, {**meta, "id": meta["id"]}, _busy_clubs(s, meta))
    field = [{**_nation(c), **ratings(rosters[c])} for c in sorted(strengths, key=lambda c: -strengths[c]) if c != job["code"]]
    return {"need": dict(zip("FDG", size)), "pool": pool, "staff": _staff_pick(rows, meta["kind"]), "said_no": [{"name": r["name"], "ovr": round(r["ovr"]), "club": r["club"]} for r in no],
            "field": field, "due": job["due"], "due_text": _day_text(job["due"])}


def _live_view(s: Any, job: Dict[str, Any], b: Optional[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    code = job["code"]
    out: Dict[str, Any] = {"pairs": job.get("pairs", 0), "cut": job.get("cut") or [], "surprise": job.get("surprise") or [], "start_text": _day_text(meta["start"]), "games": [], "next": None}
    if not b:
        return out
    done = b.get("completed")
    played = [g for g in b["games"] if done or g["date"] <= str(job.get("through") or "")]
    names = {r["id"]: r for r in b["rosters"][code]}
    for g in _my_games({"games": played}, code):
        us, them, opp = _score(g, code)
        out["games"].append({"id": g["id"], "date": _day_text(g["date"]), "label": g["label"], "opp": _nation(opp), "us": us, "them": them, "decided": g["decided"],
                             "goals": [names.get(x["scorer"], {}).get("name", "") for x in g["goals"] if x["team"] == code]})
    grp = next((k for k, v in b["groups"].items() if code in v), None)
    if grp:
        stage = "round_robin" if grp == "RR" else f"group_{grp}"
        out["group"] = {"name": grp, "rows": [{**r, **_nation(r["code"])} for r in it._table(b["groups"][grp], [g for g in played if g["stage"] == stage])]}
    st = it._player_stats(played, {code: b["rosters"][code]})
    out["team"] = [{"id": r["id"], "name": r["name"], "pos": r["pos"], "position": r["position"], "ovr": round(r["ovr"]), "club": r["club"], "yours": r["is_user"],
                    **{k: st[r["id"]].get(k) for k in ("gp", "g", "a", "pts", "w", "sv_pct")}} for r in b["rosters"][code]]
    nxt = _next_game(job, b)
    if nxt:
        opp = _score(nxt, code)[2]
        plan = _plan(job, nxt["date"])
        out["next"] = {"date": _day_text(nxt["date"]), "label": nxt["label"], "opp": _nation(opp), "opp_ratings": ratings(b["rosters"][opp]), "ratings": ratings(b["rosters"][code]),
                       "usual": usual_style(s, job["id"], opp), "style": plan.get("style") or "puck", "goalie": plan.get("goalie") or (job["goalies"][0]["id"] if job.get("goalies") else ""),
                       "goalies": [{**g, "ovr": round(g["ovr"]), "form": goalie_form(s, job["id"], g["id"], nxt["date"]), **{k: st.get(g["id"], {}).get(k) for k in ("gp", "w", "sv_pct")}} for g in job.get("goalies") or []]}
    return out


def payload(s: Any) -> Dict[str, Any]:
    st = state(s)
    sy = int(getattr(s, "season_calendar_year", 0) or 0)
    today = it._today(s)
    nxt = next((m for k in range(0, 5) for m in it.season_metas(s, sy + k) if m["kind"] in ("world_cup", "olympics") and (not today or m["start"] > today)), None)
    out: Dict[str, Any] = {"offers": None, "job": None, "history": list(reversed(st["history"])), "friends": len(st["friends"]),
                           "styles": [{"key": k, **v} for k, v in STYLES.items()], "next_event": {"name": nxt["name"], "start": nxt["start"]} if nxt else None}
    if st.get("offers"):
        out["offers"] = {**st["offers"], "expires_text": _day_text(st["offers"].get("expires"))}
    job = st.get("job")
    if job:
        meta = _meta(s, job["id"])
        b = it._state(s)["tournaments"].get(job["id"])
        old = meta is None or (job["stage"] == "done" and int(meta["year"]) != sy + 1)
        if not old:
            v = {k: job.get(k) for k in ("id", "event", "kind", "stage", "goal", "picks", "place", "met", "rank")}
            v.update(_nation(job["code"]))
            if job["stage"] == "done":
                v["result"] = _place_word(job["kind"], int(job["place"]))
            v.update(_pick_view(s, job, meta) if job["stage"] == "pick" else _live_view(s, job, b, meta))
            out["job"] = v
    return out
