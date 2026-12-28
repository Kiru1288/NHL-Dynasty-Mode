"""The TV panel: four people on television predict the season, and you pick against them.

Before the season they answer nine questions (division winners, the Cup, top scorer, last place, first coach to go, where
your club finishes). You answer the same ones until day ``CLOSE``. Right answers are points; the best picker of the year
is remembered. They also say where they think your club ends up. Prove them wrong by enough and your fans love it.

Nobody on the panel knows more than you can see: they judge rosters, each with a habit of his own.

State: ``session.tv_panel`` = {"season", "qs", "panel": {who: {q: option}}, "you": {q: option}, "place", "lead", "fired", "told", "done", "past"}.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)

CLOSE = 20                  # last day to pick
PEOPLE = {
    "numbers": {"name": "Dana Whitlock", "is": "Trusts numbers", "wild": 0.25},
    "coach": {"name": "Gus Marchetti", "is": "Old coach, likes veterans", "wild": 0.45},
    "loud": {"name": "Rico Valdez", "is": "Loud, likes surprises", "wild": 1.3},
    "local": {"name": "Pat Boone-Lacroix", "is": "Your local radio, loves your club", "wild": 0.45},
}
WORTH = {"cup": 3, "last": 2, "scorer": 2, "fired": 2, "you": 2}
SPOTS = (("top", "First to third in the division"), ("mid", "Fourth or fifth"), ("low", "Sixth or lower"))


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
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "panel", *salt))))


def _div(t: Any) -> str:
    return str(getattr(t, "division", "") or "")


# ------------------------------------------------------------------ before the season
def _judge(s: Any) -> Dict[str, Dict[str, float]]:
    """How good every club looks to each of them, in steps of one ordinary difference between clubs."""
    from services.rival_gm import _strength

    ce, T = _ce(), _teams(s)
    raw = {t: _strength(T[t]) for t in T}
    age = {t: sum(ce._player_age(p) for p in T[t].roster) / max(1, len(T[t].roster)) if getattr(T[t], "roster", None) else 27.0 for t in T}

    def z(d: Dict[str, float]) -> Dict[str, float]:
        m = sum(d.values()) / len(d)
        sd = (sum((v - m) ** 2 for v in d.values()) / len(d)) ** 0.5 or 1.0
        return {k: (v - m) / sd for k, v in d.items()}

    base, old = z(raw), z(age)
    out = {}
    for w, p in PEOPLE.items():
        r = _rng(s, _season(s), w)
        out[w] = {t: base[t] + (0.35 * old[t] if w == "coach" else 0.0) + (0.9 if w == "local" and t == _uid(s) else 0.0) + r.gauss(0.0, p["wild"]) for t in sorted(T)}
    out["all"] = base
    return out


def _open(s: Any, past: List[Dict[str, Any]]) -> Dict[str, Any]:
    ce, T, me = _ce(), _teams(s), _uid(s)
    J = _judge(s)
    base = J["all"]
    best = lambda ids, n: sorted(ids, key=lambda t: -base[t])[:n]  # noqa: E731
    row = lambda t: {"id": t, "name": getattr(T[t], "name", ""), "team": t}  # noqa: E731
    qs: List[Dict[str, Any]] = []
    for d in sorted({_div(t) for t in T.values()} - {""}):
        ids = [t for t in T if _div(T[t]) == d]
        qs.append({"id": f"div:{d}", "title": f"Who wins the {d} Division?", "pts": 1, "options": [row(t) for t in best(ids, 5)]})
    qs.append({"id": "cup", "title": "Who wins the Stanley Cup?", "pts": WORTH["cup"], "options": [row(t) for t in best(T, 8)]})
    sk = sorted(((float(ce._player_ovr(p)) + (2.0 if ce._player_pos(p) != "D" else -6.0), str(p.id), p, t) for t in T for p in getattr(T[t], "roster", None) or [] if ce._player_pos(p) != "G"), key=lambda x: (-x[0], x[1]))[:8]
    qs.append({"id": "scorer", "title": "Who scores the most points?", "pts": WORTH["scorer"], "options": [{"id": i, "name": ce._player_name(p), "team": t} for _, i, p, t in sk]})
    qs.append({"id": "last", "title": "Who finishes last?", "pts": WORTH["last"], "options": [row(t) for t in sorted(T, key=lambda t: base[t])[:6]]})
    weak = [t for t in sorted(T, key=lambda t: base[t]) if t != me]
    qs.append({"id": "fired", "title": "Which club fires its coach first?", "pts": WORTH["fired"], "options": [row(t) for t in weak[:5]] + [{"id": "other", "name": "Another club", "team": ""}]})
    if me in T:
        qs.append({"id": "you", "title": f"Where do the {getattr(T[me], 'name', '')} finish?", "pts": WORTH["you"], "options": [{"id": k, "name": n, "team": ""} for k, n in SPOTS]})
    panel, place = {}, {}
    for w in PEOPLE:
        j, r, got = J[w], _rng(s, _season(s), w, "x"), {}
        for q in qs:
            k = q["id"]
            if k == "you":
                ids = sorted((t for t in T if _div(T[t]) == _div(T[me])), key=lambda t: -j[t])
                place[w] = ids.index(me) + 1
                got[k] = "top" if place[w] <= 3 else "mid" if place[w] <= 5 else "low"
            elif k == "scorer":
                got[k] = max(enumerate(q["options"]), key=lambda x: -x[0] * 0.55 + r.gauss(0, 0.6 + PEOPLE[w]["wild"]))[1]["id"]
            elif k == "fired":
                got[k] = r.choices([o["id"] for o in q["options"]], weights=(5, 4, 3, 3, 2, 3))[0]
            else:
                got[k] = (min if k == "last" else max)((o["id"] for o in q["options"]), key=lambda t: j[t])
        panel[w] = got
    return {"season": _season(s), "me": me, "qs": qs, "panel": panel, "you": {}, "place": place, "lead": None, "fired": None, "told": False, "done": False, "past": past}


def state(s: Any) -> Optional[Dict[str, Any]]:
    st = getattr(s, "tv_panel", None)
    if isinstance(st, dict) and st["season"] == _season(s):
        return st
    past = st["past"] if isinstance(st, dict) else []
    if len(_teams(s)) < 8 or str(getattr(s, "phase", "")) not in ("preseason", "regular") or _day(s) > CLOSE:
        return None
    if min(len(getattr(t, "roster", None) or []) for t in _teams(s).values()) < 12:
        return None                                            # camps are not open yet
    st = s.tv_panel = _open(s, past)
    return st


def is_open(s: Any, st: Dict[str, Any]) -> bool:
    return not st["done"] and st["season"] == _season(s) and str(getattr(s, "phase", "")) in ("preseason", "regular") and _day(s) <= CLOSE


# ------------------------------------------------------------------ during and after
def _points(s: Any, tid: str) -> tuple:
    r = (getattr(getattr(s, "standings", None), "records", None) or {}).get(tid)
    return (int(getattr(r, "points", 0) or 0), int(getattr(r, "wins", 0) or 0), int(getattr(r, "gp", 0) or 0)) if r else (0, 0, 0)


def _now(s: Any, st: Dict[str, Any], table: Dict[str, tuple], champion: str = "") -> Dict[str, str]:
    """What is true at this moment for every question. ``table``: club -> (points, wins)."""
    T, out = _teams(s), {}
    known = [t for t in table if t in T]
    if not known or max(table[t][0] for t in known) == 0:
        return {}
    for q in st["qs"]:
        k = q["id"]
        if k.startswith("div:"):
            ids = [t for t in known if _div(T[t]) == k[4:]]
            if ids:
                out[k] = max(ids, key=lambda t: (table[t], t))
        elif k == "last":
            out[k] = min(known, key=lambda t: (table[t], t))
        elif k == "cup" and champion:
            out[k] = champion
        elif k == "scorer" and st["lead"]:
            out[k] = st["lead"]["id"]
        elif k == "fired" and st["fired"]:
            out[k] = st["fired"] if any(o["id"] == st["fired"] for o in q["options"]) else "other"
        elif k == "you" and st["me"] in known:
            n = _place(T, table, st["me"])
            out[k] = "top" if n <= 3 else "mid" if n <= 5 else "low"
    return out


def _place(T: Dict[str, Any], table: Dict[str, tuple], me: str) -> int:
    ids = [t for t in table if t in T and _div(T[t]) == _div(T[me])]
    return sorted(ids, key=lambda t: (table[t], t), reverse=True).index(me) + 1


def _watch(s: Any, st: Dict[str, Any]) -> None:
    """Keep who leads the scoring and which coach went first; both are wiped before the season is judged."""
    stats = getattr(s, "player_season_stats", None) or {}
    top = max(((int(r.get("g") or 0) + int(r.get("a") or 0), int(r.get("g") or 0), str(p)) for p, r in stats.items() if isinstance(r, dict)), default=None)
    if top and top[0] > 0 and (st["lead"] is None or top[0] >= st["lead"]["pts"]):
        if st["lead"] is None or st["lead"]["id"] != top[2]:
            st["lead"] = {"id": top[2], "name": _name(s, top[2]), "pts": top[0]}
        st["lead"]["pts"] = top[0]
    if st["fired"] is None:
        log = (getattr(s, "coaching", None) or {}).get("log") or []
        hit = [r for r in log if r.get("season") == st["season"] and " fire " in str(r.get("title")) and r.get("team_id")]
        if hit:
            st["fired"] = str(min(hit, key=lambda r: int(r.get("day") or 0))["team_id"])


def _name(s: Any, pid: str) -> str:
    ce = _ce()
    return next((ce._player_name(p) for t in _teams(s).values() for p in getattr(t, "roster", None) or [] if str(p.id) == pid), "")


def tick(s: Any) -> None:
    old = getattr(s, "tv_panel", None)
    if isinstance(old, dict) and not old["done"]:
        if old["season"] == _season(s) and str(getattr(s, "phase", "")) == "regular":
            _watch(s, old)
        else:
            _judge_season(s, old)
    st = state(s)
    if st and not st["told"] and is_open(s, st):
        st["told"] = True
        n = round(sum(st["place"].values()) / max(1, len(st["place"]))) if st["place"] else 0
        _pop(s, "open", "The TV panel picked the season", (f"They have your club {_nth(n)} in the division. " if n else "") + "Now it is your turn: nine questions, and see who knows more.", True)


def _judge_season(s: Any, st: Dict[str, Any]) -> None:
    from services.legacy_hall import ensure_legacy

    y = st["season"]
    seasons = ensure_legacy(s).get("seasons") or {}
    book = seasons.get(str(y)) or seasons.get(y) or {}
    ch = str(book.get("champion_id") or "")
    if not ch:
        if _season(s) > y + 1 or (_season(s) == y + 1 and str(getattr(s, "phase", "")) == "regular"):
            st["done"] = True                                  # it was never written down: nobody gets a point
        return
    table = {str(t): (int(r.get("pts") or 0), int(r.get("w") or 0)) for t, r in (book.get("standings") or {}).items()}
    truth = _now(s, st, table, ch)
    pts = {q["id"]: q["pts"] for q in st["qs"]}
    score = {w: sum(pts[q] for q, o in p.items() if truth.get(q) == o) for w, p in {**st["panel"], "me": st["you"]}.items()}
    st["done"], st["truth"], st["score"] = True, truth, score
    top = max(v for w, v in score.items() if w != "me")
    won = bool(st["you"]) and score["me"] > top
    names = {q["id"]: next((o["name"] for o in q["options"] if o["id"] == truth.get(q["id"])), None) or _any_name(s, truth.get(q["id"]), st) for q in st["qs"]}
    entry = {"season": y, "me": score["me"], "played": bool(st["you"]), "best": max(PEOPLE, key=lambda w: score[w]), "top": top, "won": won, "wrong": 0,
             "rows": [{"title": q["title"], "pts": q["pts"], "truth": names[q["id"]], "you": truth.get(q["id"]) is not None and st["you"].get(q["id"]) == truth.get(q["id"]), "right": [w for w in PEOPLE if st["panel"][w].get(q["id"]) == truth.get(q["id"])]} for q in st["qs"]]}
    text = ""
    if st["me"] == _uid(s) and st["me"] in table and st["me"] in _teams(s) and st["place"]:
        said = sum(st["place"].values()) / len(st["place"])
        real = _place(_teams(s), table, st["me"])
        entry["said"], entry["real"] = round(said), real
        if said - real >= 1.75:
            entry["wrong"] = 1
            text = f" They had you {_nth(round(said))} in the division and you finished {_nth(real)}. Your fans play that clip every day."
            _cheer(s, 2.0)
    if won:
        _cheer(s, 1.0)
    st["past"] = [entry, *st["past"]][:20]
    if st["you"] or text:
        head = "You know hockey better than television" if won else "You proved the panel wrong" if text else f"{PEOPLE[entry['best']]['name']} picked best this year"
        body = (f"Your picks: {score['me']} points. Best on the panel: {PEOPLE[entry['best']]['name']}, {top}." if st["you"] else "") + text
        _pop(s, "result", head, body.strip(), won or bool(text))


def _any_name(s: Any, oid: Any, st: Dict[str, Any]) -> str:
    if oid is None:
        return "Nobody"
    t = _teams(s).get(str(oid))
    if t is not None:
        return str(getattr(t, "name", ""))
    return st["lead"]["name"] if st["lead"] and st["lead"]["id"] == oid else _name(s, str(oid))


def _nth(n: int) -> str:
    return {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth"}.get(int(n), f"{n}th")


def _cheer(s: Any, by: float) -> None:
    try:
        from services.gm_powers import _effects

        _effects(s, _uid(s), "", {"fan_confidence": by})
    except Exception:
        _log.debug("panel fans failed", exc_info=True)


def _pop(s: Any, key: str, headline: str, body: str, good: bool) -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"panel:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "The TV panel", "theme": "success" if good else "warning", "event_type": "tv_panel",
                                                "actions": [{"id": "open_panel", "label": "Open the TV panel"}]})
    except Exception:
        _log.debug("panel popup failed", exc_info=True)


# ------------------------------------------------------------------ the desk
def payload(s: Any) -> Dict[str, Any]:
    st = state(s) or getattr(s, "tv_panel", None)
    if not isinstance(st, dict):
        return {"none": True}
    T = _teams(s)
    live = st["season"] == _season(s) and not st["done"]
    if live and str(getattr(s, "phase", "")) == "regular":
        _watch(s, st)
    truth = st.get("truth") or (_now(s, st, {t: _points(s, t)[:2] for t in T}) if live else {})
    ab = lambda t: str(getattr(T.get(t), "abbreviation", "") or getattr(T.get(t), "abbr", "") or "") if t else ""  # noqa: E731
    qs = []
    for q in st["qs"]:
        k = q["id"]
        t = truth.get(k)
        qs.append({**{x: q[x] for x in ("id", "title", "pts")}, "you": st["you"].get(k), "now": t,
                   "now_name": (next((o["name"] for o in q["options"] if o["id"] == t), None) or _any_name(s, t, st)) if t else "",
                   "options": [{**o, "abbr": ab(o["team"]), "by": [w for w in PEOPLE if st["panel"][w].get(k) == o["id"]]} for o in q["options"]]})
    past = st["past"]
    said = round(sum(st["place"].values()) / len(st["place"])) if st["place"] else None
    return {
        "season": st["season"], "open": is_open(s, st), "days": max(0, CLOSE - _day(s)) if str(getattr(s, "phase", "")) == "regular" else CLOSE, "done": st["done"], "score": st.get("score"),
        "people": [{"key": w, "name": p["name"], "is": p["is"], "place": _nth(st["place"][w]) if w in st["place"] else ""} for w, p in PEOPLE.items()],
        "club": getattr(T.get(st["me"]), "name", ""), "said": _nth(said) if said else "", "qs": qs, "past": past, "wins": sum(p["won"] for p in past), "wrong": sum(p["wrong"] for p in past),
        "most": sum(q["pts"] for q in st["qs"]),
    }


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st = state(s)
    if st is None or not is_open(s, st):
        raise ValueError("Picks are closed until next season.")
    q = next((q for q in st["qs"] if q["id"] == str(body.get("q") or "")), None)
    o = next((o for o in q["options"] if o["id"] == str(body.get("option") or "")), None) if q else None
    if o is None:
        raise ValueError("Pick one of the answers.")
    st["you"][q["id"]] = o["id"]
    left = len(st["qs"]) - len(st["you"])
    return {"ok": True, "left": left, "message": "" if left else "All your picks are in. Good luck."}
