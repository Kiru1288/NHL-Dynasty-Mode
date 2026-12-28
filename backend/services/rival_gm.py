"""One rival GM for your career: a running score, bets with draft picks, and an owner who watches.

He runs a club in your division. Points for either of you: 1 for a win against each other, 2 for a won bet, 3 for
finishing higher, 3 for the longer playoff run, 5 for the Cup. When he is fired, you outlasted him and get a new one.

A bet: each side puts up a pick of the coming draft. The odds are honest and the same for both; he says yes when the
bet is fair in his eyes. You can only bet on yourself.
  game    your next game against him        rounds 4 to 7
  season  who has more points at the end    rounds 1 to 4, until half-time of the season
  scorer  your best scorer against his      rounds 3 to 6, until half-time; points count from the day of the bet

State: ``session.rival`` = {"team", "gm", "since", "me", "you", "him", "log", "bets", "offer", "seen", "season", "past"}.
"""
from __future__ import annotations

import logging
import math
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

VALUE = {1: 100.0, 2: 45.0, 3: 22.0, 4: 12.0, 5: 8.0, 6: 5.0, 7: 3.0}
ROUNDS = {"game": (4, 5, 6, 7), "season": (1, 2, 3, 4), "scorer": (3, 4, 5, 6)}
NTH = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th", 7: "7th"}
WIN, BET, HIGHER, DEEPER, CUP = 1, 2, 3, 3, 5
TRUST = 3.0


def _ce():
    from services import contract_economy as ce

    return ce


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "rival", *salt))))


def _gm(s: Any, team: Any) -> str:
    from services.espionage import gm_name

    return gm_name(s, team)


def _rec(s: Any, tid: str) -> Any:
    return (getattr(getattr(s, "standings", None), "records", None) or {}).get(tid)


def _pts(s: Any, tid: str) -> tuple:
    r = _rec(s, tid)
    return (int(getattr(r, "points", 0) or 0), int(getattr(r, "gp", 0) or 0)) if r else (0, 0)


def _strength(t: Any) -> float:
    ce = _ce()
    v = sorted((float(ce._player_ovr(p)) for p in getattr(t, "roster", None) or []), reverse=True)[:18]
    return sum(v) / len(v) if v else 75.0


def _rate(s: Any, tid: str) -> float:
    """Share of the points a club will take from here on: its record so far, held back by what its roster says."""
    T = _teams(s)
    mean = sum(_strength(t) for t in T.values()) / max(1, len(T))
    prior = max(0.38, min(0.74, 0.555 + 0.03 * (_strength(T[tid]) - mean)))
    pts, gp = _pts(s, tid)
    return (pts / 2.0 + 25.0 * prior) / (gp + 25.0)


# ------------------------------------------------------------------ who he is
def _choose(s: Any) -> Optional[str]:
    T, me = _teams(s), _uid(s)
    mine = T.get(me)
    if mine is None or len(T) < 2:
        return None
    div = getattr(mine, "division", None)
    near = [t for t in T if t != me and getattr(T[t], "division", None) == div] or [t for t in T if t != me]
    rng, my = _rng(s, "who", _season(s)), _strength(mine)
    return max(sorted(near), key=lambda t: rng.random() * 3.0 - abs(_strength(T[t]) - my - 0.5))


def ensure(s: Any) -> Optional[Dict[str, Any]]:
    st, T, me = getattr(s, "rival", None), _teams(s), _uid(s)
    if isinstance(st, dict) and st["me"] == me and st["team"] in T and _gm(s, T[st["team"]]) == st["gm"]:
        return st
    past, why = [], None
    if isinstance(st, dict):
        why = "moved" if st["me"] != me or st["team"] not in T else "fired"
        past = [*st["past"], {"gm": st["gm"], "club": st["club"], "you": st["you"], "him": st["him"], "from": st["since"], "to": _season(s), "why": why}][-12:]
    tid = _choose(s)
    if tid is None:
        return None
    old = st if isinstance(st, dict) else None
    st = s.rival = {"team": tid, "club": getattr(T[tid], "name", ""), "gm": _gm(s, T[tid]), "since": _season(s), "me": me, "you": 0, "him": 0, "log": [], "bets": [],
                    "offer": None, "seen": [], "season": None, "part": [0, 0], "past": past, "met": False}
    if old and why == "fired":
        _pop(s, f"out:{old['gm']}", f"{old['gm']} was fired", f"You outlasted your rival. Final score: you {old['you']}, {old['gm']} {old['him']}. Open bets are off.", old["you"] >= old["him"])
    return st


def _pop(s: Any, key: str, headline: str, body: str, good: bool) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"rival:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Your rival", "theme": "success" if good else "warning", "event_type": "rival",
                                                "actions": [{"id": "open_rival", "label": "Open Your rival"}]})
    except Exception:
        _log.debug("rival popup failed", exc_info=True)


def _score(s: Any, st: Dict[str, Any], me: bool, n: int, text: str) -> None:
    st["you" if me else "him"] += n
    st["part"][0 if me else 1] += n
    st["log"] = [{"season": _season(s), "me": me, "n": n, "text": text}, *st["log"]][:30]


# ------------------------------------------------------------------ picks
def _reg(s: Any) -> Dict[str, Any]:
    from app.sim_engine.trades.trade_pick_registry import ensure_draft_pick_registry

    lg = s.sim.league
    ensure_draft_pick_registry(lg)
    return getattr(lg, "draft_pick_registry", None) or {}


def _pick(s: Any, st: Dict[str, Any], tid: str, rnd: int, *, any_year: bool = False) -> Optional[str]:
    """A free pick of this round in the coming draft; his own one first."""
    used = {b[k] for b in st["bets"] if b["state"] == "open" for k in ("mine", "his")}
    got = []
    for pid, r in _reg(s).items():
        if r.get("resolved") or r.get("conditions") or r.get("protection") or str(r.get("current_owner_team_id")) != tid or int(r.get("round") or 0) != rnd or pid in used:
            continue
        y = int(r.get("year") or 0)
        if y == _season(s) + 1 or (any_year and y > _season(s) + 1):
            got.append((y, str(r.get("original_team_id")) != tid, pid))
    return min(got)[2] if got else None


def _pay(s: Any, st: Dict[str, Any], b: Dict[str, Any], won: bool) -> str:
    """Hand the pick over. If the loser traded it away, he gives the same round or a better one instead."""
    from app.sim_engine.trades.trade_pick_registry import transfer_pick

    loser, winner = (st["team"], st["me"]) if won else (st["me"], st["team"])
    pid, rnd = (b["his"], b["his_round"]) if won else (b["mine"], b["my_round"])
    row = _reg(s).get(pid) or {}
    b_open, b["state"] = b["state"], "paying"            # its own picks are free again for the search
    if row.get("resolved") or str(row.get("current_owner_team_id")) != loser:
        pid = next((p for r in range(rnd, 0, -1) for p in [_pick(s, st, loser, r, any_year=True)] if p), None)
    b["state"] = b_open
    if not pid:
        return "no pick was left to pay with"
    transfer_pick(s.sim.league, pid, winner)
    row = _reg(s).get(pid) or {}
    return f"{row.get('year')} {NTH.get(int(row.get('round') or 0), '')} round pick"


# ------------------------------------------------------------------ bets
def _next_game(s: Any, st: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    pair, done = {st["me"], st["team"]}, set(st["seen"])
    for g in sorted(getattr(s, "schedule", None) or [], key=lambda g: int(g.day)):
        if int(g.day) >= _day(s) and {str(g.home_id), str(g.away_id)} == pair and not getattr(g, "is_playoff", False) and f"{_season(s)}:{int(g.day)}" not in done:
            return {"day": int(g.day), "home": str(g.home_id) == st["me"], "in": int(g.day) - _day(s)}
    return None


def _half(s: Any) -> bool:
    games = int(getattr(s, "games_per_team_schedule", 0) or 82)
    return _pts(s, _uid(s))[1] <= games / 2


def _points(s: Any, pid: str) -> int:
    r = (getattr(s, "player_season_stats", None) or {}).get(pid) or {}
    return int(r.get("g") or 0) + int(r.get("a") or 0)


def _star(s: Any, tid: str) -> Any:
    ce = _ce()
    sk = [p for p in getattr(_teams(s)[tid], "roster", None) or [] if ce._player_pos(p) != "G"]
    gp = max(1, _pts(s, tid)[1])
    return max(sk, key=lambda p: (_points(s, str(p.id)) + 0.055 * 20 * _pace(p)) / (gp + 20) + (0 if ce._player_pos(p) != "D" else -0.15), default=None)


def _pace(p: Any) -> float:
    return max(0.0, float(_ce()._player_ovr(p)) - 78.0)


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def odds(s: Any, st: Dict[str, Any], kind: str) -> Optional[Dict[str, Any]]:
    """Your real chance in this bet, or None when it is closed."""
    if str(getattr(s, "phase", "")) not in ("preseason", "regular") or any(b["kind"] == kind and b["state"] == "open" for b in st["bets"]):
        return None
    me, him, ce = st["me"], st["team"], _ce()
    a, b = _rate(s, me), _rate(s, him)
    if kind == "game":
        g = _next_game(s, st)
        if not g:
            return None
        return {"p": max(0.25, min(0.75, 0.5 + 0.9 * (a - b) + (0.03 if g["home"] else -0.03))), "day": g["day"], "text": f"You win {'at home' if g['home'] else 'at his place'}, {'today' if not g['in'] else 'tomorrow' if g['in'] == 1 else 'in %d days' % g['in']}"}
    if not _half(s) or any(b2["kind"] == kind and b2["season"] == _season(s) for b2 in st["bets"]):
        return None
    games = int(getattr(s, "games_per_team_schedule", 0) or 82)
    if kind == "season":
        (pa, ga), (pb, gb) = _pts(s, me), _pts(s, him)
        la, lb = max(0, games - ga), max(0, games - gb)
        gap = pa + 2 * a * la - pb - 2 * b * lb
        return {"p": max(0.05, min(0.95, _cdf(gap / (3.0 + 13.0 * math.sqrt(max(la, lb) / games))))), "text": f"You finish with more points than the {st['club']}"}
    x, y = _star(s, me), _star(s, him)
    if x is None or y is None:
        return None
    left = max(1, games - _pts(s, me)[1])
    ra, rb = ((_points(s, str(p.id)) + 0.055 * 25 * _pace(p)) / (_pts(s, t)[1] + 25) for p, t in ((x, me), (y, him)))
    p = _cdf((ra - rb) * left / (4.0 + 17.0 * math.sqrt(left / games)))
    return {"p": max(0.1, min(0.9, p)), "a": str(x.id), "b": str(y.id), "a_name": ce._player_name(x), "b_name": ce._player_name(y),
            "text": f"From today, {ce._player_name(x)} scores more points than {ce._player_name(y)}"}


def _ego(s: Any, st: Dict[str, Any]) -> float:
    return 0.05 + 0.15 * _rng(s, "ego", st["gm"]).random()


def deals(s: Any, st: Dict[str, Any], kind: str, p: float) -> List[Dict[str, Any]]:
    """For each pick of his: the cheapest pick of yours he accepts."""
    out = []
    for his in ROUNDS[kind]:
        hp = _pick(s, st, st["team"], his)
        if not hp:
            continue
        need = p * VALUE[his] * (1.0 - _ego(s, st))
        for mine in range(7, 0, -1):
            have = (1.0 - p) * VALUE[mine]
            if have > 2.6 * need:
                break                                  # you hold nothing near the right size: do not offer him a gift
            if have >= need:
                mp = _pick(s, st, st["me"], mine)
                if mp:
                    out.append({"his_round": his, "my_round": mine, "his": hp, "mine": mp})
                    break
    return out


def _place(s: Any, st: Dict[str, Any], kind: str, o: Dict[str, Any], d: Dict[str, Any]) -> Dict[str, Any]:
    b = {"kind": kind, "season": _season(s), "state": "open", "p": round(o["p"], 3), "text": o["text"].split(", ")[0] if kind == "game" else o["text"], **d}
    if kind == "game":
        b["day"] = o["day"]
    if kind == "scorer":
        b.update({"a": o["a"], "b": o["b"], "a_name": o["a_name"], "b_name": o["b_name"], "a0": _points(s, o["a"]), "b0": _points(s, o["b"])})
    st["bets"] = [*st["bets"], b][-30:]
    return b


def _settle(s: Any, st: Dict[str, Any], b: Dict[str, Any], won: Optional[bool], how: str) -> None:
    if won is None:
        b.update({"state": "off", "how": how})
        _pop(s, f"bet:{b['kind']}:{_day(s)}", "Your bet is off", f"{how} Nobody pays.", True)
        return
    got = _pay(s, st, b, won)
    b.update({"state": "won" if won else "lost", "how": how, "paid": got})
    _score(s, st, won, BET, f"{'You' if won else st['gm']} won the bet: {how}")
    line = f"{how} {'You get' if won else st['gm'] + ' gets'} a pick: {got}." if "no pick" not in got else f"{how} But {got}."
    _pop(s, f"bet:{b['kind']}:{_day(s)}", f"You {'won' if won else 'lost'} the bet with {st['gm']}", line, won)


# ------------------------------------------------------------------ the calendar
def tick(s: Any) -> None:
    st = ensure(s)
    if st is None:
        return
    phase, y = str(getattr(s, "phase", "")), _season(s)
    if st["season"] != y:
        if st["season"] is not None:
            _year_end(s, st, st["season"])
        st.update({"season": y, "part": [0, 0], "seen": [], "offer": None})
    if phase == "regular":
        _games(s, st)
        if not st["met"] and _day(s) >= 1:
            st["met"] = True
            _pop(s, "meet", f"{st['gm']} is your rival", f"He runs the {st['club']}. Beat him, bet draft picks against him, and finish above him. Your owner is watching.", True)
        _make_offer(s, st)
    elif phase != "preseason":
        _season_bets(s, st)


def _games(s: Any, st: Dict[str, Any]) -> None:
    pair = {st["me"], st["team"]}
    for g in reversed(getattr(s, "game_results", None) or []):
        if int(g.get("season_calendar_year") or 0) != _season(s) or g.get("stat_scope") not in (None, "regular_season"):
            continue
        d = int(g.get("day") or 0)
        if d < _day(s) - 20:
            break
        key = f"{_season(s)}:{d}"
        if {str(g.get("home_id")), str(g.get("away_id"))} != pair or key in st["seen"]:
            continue
        st["seen"].append(key)
        won = str(g.get("winner_id")) == st["me"]
        hi, lo = sorted((int(g.get("home_score") or 0), int(g.get("away_score") or 0)), reverse=True)
        _score(s, st, won, WIN, f"{'You beat the ' + st['club'] if won else 'The ' + st['club'] + ' beat you'} {hi}-{lo}")
        for b in st["bets"]:
            if b["state"] == "open" and b["kind"] == "game" and b["season"] == _season(s) and b["day"] == d:
                _settle(s, st, b, won, f"{'You won' if won else 'You lost'} {hi}-{lo}.")
    for b in st["bets"]:
        if b["state"] == "open" and b["kind"] == "game" and (b["season"] != _season(s) or b["day"] < _day(s) - 2):
            _settle(s, st, b, None, "The game was not played.")


def _season_bets(s: Any, st: Dict[str, Any]) -> None:
    for b in st["bets"]:
        if b["state"] != "open" or b["season"] != _season(s):
            continue
        if b["kind"] == "season":
            x, y = _pts(s, st["me"])[0], _pts(s, st["team"])[0]
            _settle(s, st, b, None if x == y else x > y, f"The season ended {x} points to {y}.")
        elif b["kind"] == "scorer":
            x, y = _points(s, b["a"]) - b["a0"], _points(s, b["b"]) - b["b0"]
            _settle(s, st, b, None if x == y else x > y, f"{b['a_name']} scored {x} points, {b['b_name']} {y}.")


def _year_end(s: Any, st: Dict[str, Any], y: int) -> None:
    """Counted once, when the next season begins."""
    from services.legacy_hall import ensure_legacy

    book = (ensure_legacy(s).get("seasons") or {}).get(str(y)) or (ensure_legacy(s).get("seasons") or {}).get(y) or {}
    rows = book.get("standings") or {}
    a, b = rows.get(st["me"]), rows.get(st["team"])
    for bet in st["bets"]:
        if bet["state"] == "open":
            _settle(s, st, bet, None, "The season is over.")
    if not a or not b:
        return
    if a.get("pts") != b.get("pts"):
        up = a["pts"] > b["pts"]
        _score(s, st, up, HIGHER, f"{'You' if up else st['gm']} finished higher in {y}: {max(a['pts'], b['pts'])} points to {min(a['pts'], b['pts'])}")
    ra, rb = (int(r.get("playoff_round_reached") or 0) for r in (a, b))
    if ra != rb:
        _score(s, st, ra > rb, DEEPER, f"{'You' if ra > rb else st['gm']} went further in the playoffs in {y}")
    ch = str(book.get("champion_id") or "")
    if ch in (st["me"], st["team"]):
        _score(s, st, ch == st["me"], CUP, f"{'You' if ch == st['me'] else st['gm']} won the Cup in {y}")
    p, q = st["part"]
    if p == q:
        return
    job = getattr(s, "gm_job", None)
    if isinstance(job, dict) and "trust" in job:
        job["trust"] = max(0.0, min(100.0, float(job["trust"]) + (TRUST if p > q else -TRUST)))
    _pop(s, f"year:{y}", f"You {'beat' if p > q else 'lost to'} {st['gm']} this season", f"Season score: you {p}, {st['gm']} {q}. All time: you {st['you']}, {st['gm']} {st['him']}. Your owner trusts you {'more' if p > q else 'less'} (3 points).", p > q)


def _make_offer(s: Any, st: Dict[str, Any]) -> None:
    """Twice a season he wants a bet himself, on terms a bit better than fair: he believes in his team."""
    if st["offer"] and (st["offer"]["until"] < _day(s) or odds(s, st, st["offer"]["kind"]) is None):
        st["offer"] = None
    marks = st.setdefault("asked", [])
    n = 1 if _day(s) >= 3 else 0
    n += _day(s) >= 90
    if not n or f"{_season(s)}:{n}" in marks or st["offer"]:
        return
    st["asked"] = [*marks, f"{_season(s)}:{n}"][-6:]
    kind = _rng(s, "offer", _season(s), n).choice(("season", "scorer") if n == 1 else ("game", "scorer"))
    for k in (kind, "game"):
        o = odds(s, st, k)
        d = deals(s, st, k, max(0.05, o["p"] - 0.07)) if o else []
        if d:
            x = d[len(d) // 2]
            st["offer"] = {"kind": k, "until": _day(s) + 14, **x}
            _pop(s, f"ask:{n}", f"{st['gm']} wants a bet", f"{o['text']}: you get his {NTH[x['his_round']]} round pick. If not, he gets your {NTH[x['my_round']]} round pick.", True)
            return


# ------------------------------------------------------------------ the desk
NAMES = {"game": "The next game", "season": "The season", "scorer": "Best scorer"}


def payload(s: Any) -> Dict[str, Any]:
    st = ensure(s)
    if st is None:
        return {"none": True}
    T = _teams(s)
    (pa, ga), (pb, gb) = _pts(s, st["me"]), _pts(s, st["team"])
    bets = []
    for k in ("game", "season", "scorer"):
        o = odds(s, st, k)
        d = deals(s, st, k, o["p"]) if o else []
        why = "" if d else "Your bet is running." if any(b["kind"] == k and b["state"] == "open" for b in st["bets"]) else "Not possible now." if not o else "He does not want this bet."
        bets.append({"kind": k, "name": NAMES[k], "text": o["text"] if o else "", "p": round(100 * o["p"]) if o else None, "deals": [{"his_round": x["his_round"], "my_round": x["my_round"]} for x in d], "why": why})
    offer = None
    if st["offer"]:
        o = odds(s, st, st["offer"]["kind"])
        if o:
            offer = {**{k: st["offer"][k] for k in ("kind", "his_round", "my_round")}, "text": o["text"], "p": round(100 * o["p"]), "days": st["offer"]["until"] - _day(s)}

    def club(t: str) -> Dict[str, Any]:
        r = _rec(s, t)
        return {"id": t, "name": getattr(T[t], "name", ""), "abbr": getattr(r, "abbr", ""), "w": getattr(r, "wins", 0), "l": getattr(r, "losses", 0), "otl": getattr(r, "otl", 0)}

    def running(b: Dict[str, Any]) -> str:
        if b["kind"] == "season":
            return f"{pa} points to {pb} so far"
        if b["kind"] == "scorer":
            return f"{_points(s, b['a']) - b['a0']} points to {_points(s, b['b']) - b['b0']} so far"
        return ""

    return {"gm": st["gm"], "since": st["since"], "you": st["you"], "him": st["him"], "part": st["part"], "mine": club(st["me"]), "his": club(st["team"]), "points": [pa, pb], "games": [ga, gb], "bets": bets, "offer": offer,
            "open": [{"name": NAMES[b["kind"]], "text": b["text"], "his_round": b["his_round"], "my_round": b["my_round"], "p": round(100 * b["p"]), "now": running(b)} for b in st["bets"] if b["state"] == "open"],
            "done": [{"name": NAMES[b["kind"]], "season": b["season"], "state": b["state"], "how": b.get("how", ""), "paid": b.get("paid", "")} for b in reversed(st["bets"]) if b["state"] != "open"][:8],
            "log": st["log"][:10], "past": list(reversed(st["past"])), "worth": {"win": WIN, "bet": BET, "higher": HIGHER, "deeper": DEEPER, "cup": CUP}}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = ensure(s)
    if st is None:
        raise ValueError("You have no rival yet.")
    do = str(body.get("do") or "")
    if do == "no":
        st["offer"] = None
        return {"ok": True, "message": f"You said no to {st['gm']}."}
    if do == "yes":
        x = st["offer"]
        if not x:
            raise ValueError("That offer is gone.")
        kind, st["offer"] = x["kind"], None
        o = odds(s, st, kind)
        d = {k: x[k] for k in ("his_round", "my_round")}
        d.update({"his": _pick(s, st, st["team"], x["his_round"]), "mine": _pick(s, st, st["me"], x["my_round"])})
        if not o or not d["his"] or not d["mine"]:
            raise ValueError("One of the picks is gone, so the bet is off.")
    elif do == "bet":
        kind = str(body.get("kind") or "")
        o = odds(s, st, kind) if kind in ROUNDS else None
        if not o:
            raise ValueError("This bet is closed.")
        d = next((x for x in deals(s, st, kind, o["p"]) if x["his_round"] == int(body.get("round") or 0)), None)
        if not d:
            raise ValueError(f"{st['gm']} does not want this bet.")
    else:
        raise ValueError("Unknown action.")
    _place(s, st, kind, o, d)
    if st["offer"] and st["offer"]["kind"] == kind:
        st["offer"] = None
    return {"ok": True, "message": f"The bet is on: his {NTH[d['his_round']]} round pick against your {NTH[d['my_round']]}."}
