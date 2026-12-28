"""Was I right? Your decisions, judged later by what really happened.

Four kinds: a trade you turned down, a trade you made, a draft pick you spent, a player you let walk away.
Each one is written down on the day. After that the players' real games decide.

State: ``session.hindsight`` {"for", "season", "items", "open", "roster", "trades", "shown"}.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)

KEEP = 90
WAIT = 60                # days before a deal can be judged
PICK_WORTH = {1: 26.0, 2: 12.0, 3: 6.0}


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return _season(s) * 400 + int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _ce():
    from services import contract_economy as ce

    return ce


def _iso(s: Any) -> str:
    try:
        from services.gm_powers import _iso as iso

        return str(iso(s))
    except Exception:
        return ""


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "hindsight", None)
    if not isinstance(st, dict) or st.get("for") != _uid(s):
        old = st if isinstance(st, dict) else {}          # a new club, the same GM: what you decided stays yours
        st = s.hindsight = {"for": _uid(s), "season": _season(s), "items": list(old.get("items") or []), "open": {}, "roster": {}, "trades": len(getattr(s.sim.league, "trade_history", None) or []), "shown": list(old.get("shown") or [])}
    return st


def _line(s: Any, pid: str) -> List[int]:
    r = (getattr(s, "player_season_stats", None) or {}).get(pid) or {}
    return [int(r.get(k) or 0) for k in ("gp", "g", "a", "w")]


def _asset(s: Any, a: Dict[str, Any]) -> Dict[str, Any]:
    """What we remember about one player or pick on the day."""
    aid = str(a.get("id") or a.get("asset_id") or "")
    if str(a.get("type") or a.get("asset_type")) == "pick":
        return {"pick": True, "id": aid, "year": int(a.get("year") or 0), "round": int(a.get("round") or 0)}
    return {"id": aid, "name": str(a.get("name") or a.get("player_name") or ""), "pos": str(a.get("pos") or a.get("position") or ""), "ovr": round(float(a.get("ovr") or 0)), "base": _line(s, aid)}


def _big(items: List[Dict[str, Any]]) -> bool:
    return any((x.get("ovr") or 0) >= 78 or (x.get("pick") and x["round"] == 1) for x in items)


def _add(s: Any, st: Dict[str, Any], **k: Any) -> None:
    st["items"].insert(0, {"key": f"{k['kind']}:{_day(s)}:{len(st['items'])}", "day": _day(s), "season": _season(s), "iso": _iso(s), **k})
    del st["items"][KEEP:]


# ------------------------------------------------------------------ writing decisions down
def tick(s: Any) -> None:
    if _uid(s) not in _teams(s):
        return
    fresh = not isinstance(getattr(s, "hindsight", None), dict) or s.hindsight.get("for") != _uid(s)
    st = state(s)
    me = _teams(s)[_uid(s)]
    _watch_offers(s, st)
    _watch_trades(s, st)
    _watch_roster(s, st, me, fresh)
    if st["season"] != _season(s):
        st["season"] = _season(s)
        _yearly(s, st)


def _where(s: Any) -> Dict[str, str]:
    out = {}
    for tid, t in _teams(s).items():
        for a in ("roster", "ahl_roster", "injured_reserve", "echl_roster", "prospect_pool"):
            for p in getattr(t, a, None) or []:
                out.setdefault(str(p.id), tid)
    return out


def _watch_offers(s: Any, st: Dict[str, Any]) -> None:
    now: Dict[str, Dict[str, Any]] = {}
    for o in getattr(s, "cpu_inbound_trade_offers", None) or []:
        if isinstance(o, dict) and o.get("offer_id"):
            now[str(o["offer_id"])] = o
    where: Optional[Dict[str, str]] = None
    for oid, o in list(st["open"].items()):
        cur = now.get(oid)
        if cur is not None and str(cur.get("status") or "open") == "open":
            continue
        del st["open"][oid]
        if cur is not None and cur.get("status") == "accepted":
            continue
        where = where if where is not None else _where(s)
        moved = any(not a.get("pick") and where.get(a["id"]) != tid for tid, side in ((_uid(s), o["gave"]), (o["club"], o["got"])) for a in side)
        if moved or not (_big(o["gave"]) or _big(o["got"])):
            continue
        last = next((x for x in st["items"] if x["kind"] == "refused" and x["club"] == o["club"] and {a["id"] for a in x["got"]} == {a["id"] for a in o["got"]}), None)
        if last:                      # the same club asking again is one decision, not two
            continue
        _add(s, st, kind="refused", club=o["club"], gave=o["gave"], got=o["got"])
    for oid, o in now.items():
        if str(o.get("status") or "open") == "open" and oid not in st["open"]:
            st["open"][oid] = {"club": str(o.get("partner_team_id") or ""), "gave": [_asset(s, a) for a in o.get("user_gives") or []], "got": [_asset(s, a) for a in o.get("user_gets") or []]}


def _watch_trades(s: Any, st: Dict[str, Any]) -> None:
    hist = getattr(s.sim.league, "trade_history", None) or []
    if len(hist) < st["trades"]:
        st["trades"] = 0 if not st["items"] else len(hist)
    new, st["trades"] = hist[st["trades"]:], len(hist)
    u = _uid(s)
    for t in new:
        teams = [str(x) for x in t.get("participating_teams") or []]
        if u not in teams or len(teams) != 2:
            continue
        rows = list(t.get("moved_players") or []) + list(t.get("moved_picks") or [])
        got = [_asset(s, m) for m in rows if str(m.get("acquiring_team_id")) == u]
        gave = [_asset(s, m) for m in rows if str(m.get("source_team_id")) == u]
        if got and gave and (_big(got) or _big(gave)):
            _add(s, st, kind="trade", club=next(x for x in teams if x != u), gave=gave, got=got)


def _watch_roster(s: Any, st: Dict[str, Any], me: Any, fresh: bool) -> None:
    ce = _ce()
    now = {str(p.id): [ce._player_name(p), ce._player_pos(p), round(ce._player_ovr(p))] for p in me.roster}
    gone = {} if fresh else {k: v for k, v in st["roster"].items() if k not in now and v[2] >= 80}
    st["roster"] = {**{k: v for k, v in st["roster"].items() if k in st.get("away", {})}, **now}
    away = st.setdefault("away", {})
    away.update(gone)
    if not away:
        return
    where = _where(s)
    traded = {a["id"] for x in st["items"] if x["kind"] == "trade" and x["season"] >= _season(s) - 1 for a in x["gave"]}
    for pid, (name, pos, ovr) in list(away.items()):
        tid = where.get(pid)
        if tid == _uid(s) or pid in traded:
            away.pop(pid)
        elif tid:                     # he plays for somebody else now, and you got nothing
            away.pop(pid)
            p = next((q for q in _teams(s)[tid].roster if str(q.id) == pid), None)
            if p is None:
                continue
            c = getattr(p, "contract", None)
            pay = float(ce._get(c, "aav_m", 0) or ce._get(c, "cap_hit_m", 0) or 0) if c is not None else 0.0
            _add(s, st, kind="gone", club=tid, gave=[{"id": pid, "name": name, "pos": pos, "ovr": ovr, "base": _line(s, pid)}], got=[], pay=round(pay, 2))
            st["roster"].pop(pid, None)


# ------------------------------------------------------------------ judging them
class _Book:
    def __init__(self, s: Any) -> None:
        from services.trade_trees import _League

        self.s, self.L = s, _League(s)

    def since(self, pid: str, season: int, base: Optional[List[int]]) -> Dict[str, int]:
        tot = [0, 0, 0, 0]
        for r in (self.L.careers.get(pid) or {}).get("seasons") or []:
            y = int(r.get("season") or 0)
            if r.get("scope") in (None, "regular") and season <= y < self.L.season:
                tot = [a + int(r.get(k) or 0) for a, k in zip(tot, ("gp", "g", "a", "w"))]
        tot = [a + b for a, b in zip(tot, _line(self.s, pid))]
        tot = [max(0, a - b) for a, b in zip(tot, base or [0, 0, 0, 0])]
        return {"gp": tot[0], "g": tot[1], "a": tot[2], "pts": tot[1] + tot[2], "w": tot[3]}

    def show(self, a: Dict[str, Any], season: int) -> Dict[str, Any]:
        from services.trade_trees import _face, _ratings, _value

        out: Dict[str, Any] = {"id": a["id"], "worth": 0.0}
        if a.get("pick"):
            row = self.L.registry.get(a["id"]) or {}
            pid = str(row.get("selected_prospect_id") or "")
            out["label"] = f"{a['year']} round {a['round']} pick"
            if not pid:
                out["worth"] = PICK_WORTH.get(a["round"], 2.0)
                return out
            a = {"id": pid, "name": "", "pos": "", "ovr": None, "base": None}
        pid = a["id"]
        p, tid, _ = self.L.where.get(pid, (None, "", ""))
        career = self.L.careers.get(pid) or {}
        ovr, pot = _ratings(p)
        ce = _ce()
        pos = ce._player_pos(p) if p is not None else a.get("pos") or str(career.get("position") or "")
        line = self.since(pid, season, a.get("base"))
        age = ce._player_age(p) if p is not None else 40
        future = max(0.0, (ovr or 60) - 70) * 2.6 + (min(14, max(0, (pot or 0) - (ovr or 0))) * 1.4 if age <= 24 else 0.0)
        out.update(id=pid, name=(ce._player_name(p) if p is not None else "") or a.get("name") or str(career.get("name") or "Unknown player"), pos=pos, then=a.get("ovr"), now=ovr, age=age if p is not None else None,
                   club=self.L.abbr(tid) if tid else None, face=_face(p), line=line, worth=_value(line, pos) * 0.6 + future * (0.6 if age >= 34 else 1.0))
        return out


def _verdict(mine: float, other: float) -> str:
    top = max(mine, other, 1.0)
    d = mine - other
    return "even" if abs(d) < 14 or abs(d) / top < 0.18 else "right" if d > 0 else "wrong"


def _judge_deal(b: _Book, x: Dict[str, Any]) -> Dict[str, Any]:
    s = b.s
    gave, got = ([b.show(a, x["season"]) for a in x[k]] for k in ("gave", "got"))
    club = _teams(s).get(x["club"])
    name = str(getattr(club, "name", "") or "another club")
    young = x["season"] == _season(s) and _day(s) - x["day"] < WAIT
    out = {"key": x["key"], "kind": x["kind"], "iso": x["iso"], "season": x["season"], "club": name}
    if x["kind"] == "gone":
        p = gave[0]
        q = b.L.where.get(p["id"], (None, "", ""))[0]
        price = float(_ce().compute_market_value(q, s.sim.league)) if q is not None else 0.0
        pay = x.get("pay") or 0.0
        v = "soon" if young else "even"
        if not young and pay:
            v = "right" if price < pay * 0.88 else "wrong" if price > pay * 1.12 else "even"
        elif not young:
            v = "right" if q is None else "even"
        out.update(title=f"You let {p['name']} leave", sides=[{"head": "He left for nothing", "rows": gave}], verdict=v,
                   line=(f"The {name} pay him ${pay:.1f}M a year. He is worth ${price:.1f}M today." if q is not None and pay else "He is out of the league now." if q is None else f"He plays for the {name}."), gap=abs(price - pay) * 8)
        return out
    a, g = sum(r["worth"] for r in gave), sum(r["worth"] for r in got)
    refused = x["kind"] == "refused"
    v = "soon" if young else _verdict(a, g) if refused else _verdict(g, a)
    star = max(gave + got, key=lambda r: r["worth"])
    who = star.get("name") or star.get("label")
    out.update(title=f"You said no to the {name}" if refused else f"You traded with the {name}", verdict=v, gap=abs(a - g),
               sides=[{"head": "You kept" if refused else "You got", "rows": gave if refused else got}, {"head": "You could have had" if refused else "You gave", "rows": got if refused else gave}],
               line="It is too early to tell." if v == "soon" else "Both sides are worth about the same." if v == "even" else f"{who} makes the difference.")
    return out


def _drafts(b: _Book) -> List[Dict[str, Any]]:
    s, out = b.s, []
    by: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for r in getattr(s, "draft_results_archive", None) or []:
        by[(int(r.get("draft_year") or 0), int(r.get("overall_pick") or 0))] = r
    # Which club you ran in each draft: every job you have had, not only this one.
    stints = [(int(x.get("from") or 0), int(x.get("to") or 9999), str(x.get("team_id"))) for x in (getattr(s, "gm_career", None) or {}).get("stints") or []] or [(0, 9999, _uid(s))]
    for (y, n), r in sorted(by.items(), reverse=True):
        me = {t for a, z, t in stints if a <= y <= z}
        if str(r.get("team_id")) not in me or n > 64:
            continue
        mine = b.show({"id": str(r["prospect_id"]), "base": None}, y)
        rest = [b.show({"id": str(by[(y, k)]["prospect_id"]), "base": None}, y) for k in range(n + 1, n + 6) if (y, k) in by and str(by[(y, k)].get("team_id")) not in me]
        rest = [x for x in rest if x.get("now")]
        if not mine.get("name") or not rest:
            continue
        best = max(rest, key=lambda x: x["worth"])
        v = "soon" if y >= _season(s) else _verdict(mine["worth"], best["worth"])
        out.append({"key": f"draft:{y}:{n}", "kind": "draft", "iso": f"{y}-06-27", "season": y, "club": "", "title": f"You drafted {mine['name']}", "verdict": v, "gap": abs(mine["worth"] - best["worth"]),
                    "sides": [{"head": f"You took, pick {n}", "rows": [mine]}, {"head": "Best of the next five picks", "rows": [best]}],
                    "line": "It is too early to tell." if v == "soon" else "They are about as good as each other." if v == "even" else f"{(mine if v == 'right' else best)['name']} is the better player so far."})
    return out


def judged(s: Any) -> List[Dict[str, Any]]:
    b, out = _Book(s), []
    for x in state(s)["items"]:
        try:
            out.append(_judge_deal(b, x))
        except Exception:
            _log.exception("decision not judged")
    out += _drafts(b)
    out.sort(key=lambda x: x["iso"], reverse=True)
    return out


def _yearly(s: Any, st: Dict[str, Any]) -> None:
    """New season: one look back at the decision that mattered most and was not shown before."""
    rows = [x for x in judged(s) if x["verdict"] in ("right", "wrong") and x["key"] not in st["shown"] and x["gap"] >= 30]
    if not rows:
        return
    x = max(rows, key=lambda r: r["gap"])
    st["shown"] = (st["shown"] + [x["key"]])[-40:]
    try:
        from services.user_season_alerts import _popup

        good = x["verdict"] == "right"
        _popup(s, f"hindsight:{_season(s)}", {"headline": "You were right" if good else "The one that got away", "summary": f"{x['title']}. {x['line']}", "body": f"{x['title']}. {x['line']}", "source_label": "Was I right?",
                                              "theme": "good" if good else "warning", "event_type": "hindsight", "actions": [{"id": "open_hindsight", "label": "Look back"}]})
    except Exception:
        _log.debug("hindsight popup failed", exc_info=True)


def payload(s: Any) -> Dict[str, Any]:
    rows = judged(s)
    for x in rows:
        x["gap"] = round(x["gap"], 1)
        for side in x["sides"]:
            side["worth"] = round(sum(r["worth"] for r in side["rows"]))
            for r in side["rows"]:
                r["worth"] = round(r["worth"], 1)
    return {"items": rows, "right": sum(x["verdict"] == "right" for x in rows), "wrong": sum(x["verdict"] == "wrong" for x in rows)}
