"""Hockey cards: your own album. One free pack a week, a shop, and cards that rise and fall with the real careers in your league.

It is a hobby, not club business: nothing here helps you win. But you know hockey. Buy the rookie card of a kid you believe in for a few
dollars, and it is worth hundreds when he is a star. A card is priced on what the man is now (or was at his best), how far the market
thinks a kid can go, whether it is his rookie card, and how rare the print is.

State: ``session.cards`` = {"money", "packs", "week": [season, week], "next", "own": [card], "shop": [card], "peak": {pid: rating}, "pts": {pid: points}, "star": {...} | None,
"goals": {"season", "done": [...]}, "sold": n}. A card is {"id", "p", "n", "pos", "t", "y", "k": base | rookie | week, "x": "" | foil | signed, "o", "paid", "r": last rating seen, "f": face, "txt"}.
"""
from __future__ import annotations

import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger(__name__)
START, WEEKLY, PACK, SIZE, MAX_PACKS, MAX_OWN = 60, 12, 90, 5, 8, 700
PRINT = {"": 1.0, "foil": 4.0, "signed": 12.0}
KIND = {"base": 1.0, "rookie": 3.0, "week": 2.0}
BUY, SELL = 1.25, 0.8
GOALS = (("own", 12, "players of your own club"), ("rookie", 10, "rookie cards"), ("clubs", 32, "clubs with a card"), ("rare", 5, "foil or signed cards"))


def _ce():
    from services import contract_economy

    return contract_economy


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _week(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0) // 7


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "cards", *salt))))


def _abbr(t: Any) -> str:
    from services.gm_career import _abbr as f

    return f(t)


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "cards", None)
    if not isinstance(st, dict):
        st = s.cards = {"money": float(START), "packs": 1, "week": [_season(s), _week(s)], "next": 1, "own": [], "shop": [], "peak": {}, "pts": {}, "star": None, "goals": {"season": _season(s), "done": []}, "sold": 0}
        _restock(s, st)
    return st


# ------------------------------------------------------------------ what a card is worth
def _pot(p: Any) -> float:
    from services.junior_age_rule import _pot as f

    return f(p)


def rating(s: Any, p: Any) -> float:
    """What the market thinks of him today: his play, plus some of the promise when he is young. The market is a little wrong about everybody."""
    ce = _ce()
    ovr, age = ce._player_ovr(p), ce._player_age(p)
    hope = 0.55 if age <= 20 else 0.4 if age <= 22 else 0.2 if age <= 24 else 0.0
    wrong = _rng(s, "market", p.id).uniform(-3.0, 3.0) * (1.0 if hope else 0.3)
    return ovr + hope * max(0.0, _pot(p) - ovr) + wrong


def worth(s: Any, c: Dict[str, Any], st: Optional[Dict[str, Any]] = None) -> float:
    st = st or state(s)
    r = max(float(c["r"]), float(st["peak"].get(c["p"], 0.0)) - 3.0)
    v = 1.6 * math.exp((r - 78.0) / 4.6) * KIND[c["k"]] * PRINT[c["x"]] * (1.0 + 0.05 * max(0, _season(s) - int(c["y"])))
    return round(max(0.25, v), 2)


# ------------------------------------------------------------------ printing them
def _players(s: Any) -> List[Tuple[Any, Any]]:
    return [(t, p) for t in _teams(s).values() for p in getattr(t, "roster", None) or []]


def _is_rookie(s: Any, p: Any) -> bool:
    if _ce()._player_age(p) > 24:
        return False
    cs = getattr(p, "career_stats", None)
    prior = 0
    for x in (cs.get("seasons") or []) if isinstance(cs, dict) else []:
        yr = str(x.get("season") or x.get("year") or "")[:4]
        if "NHL" in str(x.get("league") or x.get("league_abbrev") or "NHL").upper() and yr.isdigit() and int(yr) < _season(s):
            prior += int(float(x.get("gp") or x.get("games_played") or 0))
    return prior < 25


def _print(s: Any, st: Dict[str, Any], t: Any, p: Any, rng: random.Random, *, kind: str = "", rare: float = 1.0, txt: str = "") -> Dict[str, Any]:
    from services.trade_trees import _face

    roll = rng.random()
    st["next"] += 1
    return {"id": st["next"], "p": str(p.id), "n": p.identity.name, "pos": str(_ce()._player_pos(p)), "t": _abbr(t), "y": _season(s), "k": kind or ("rookie" if _is_rookie(s, p) else "base"),
            "x": "signed" if roll < 0.012 * rare else "foil" if roll < 0.09 * rare else "", "o": round(_ce()._player_ovr(p)), "paid": 0.0, "r": round(rating(s, p), 1), "f": _face(p), "txt": txt}


def _pack(s: Any, st: Dict[str, Any], rng: random.Random) -> List[Dict[str, Any]]:
    men = _players(s)
    kids = [(t, p) for t, p in men if _is_rookie(s, p)]
    out: List[Dict[str, Any]] = []
    star = st.get("star")
    if star and rng.random() < 0.3:
        hit = next(((t, p) for t, p in men if str(p.id) == star["p"]), None)
        if hit:
            out.append(_print(s, st, *hit, rng, kind="week", txt=star["txt"]))
    if kids and rng.random() < 0.45:
        out.append(_print(s, st, *rng.choice(kids), rng))
    mine = [(t, p) for t, p in men if str(getattr(t, "team_id", "")) == _uid(s)]
    if mine and rng.random() < 0.6:  # they sell your own club in your town
        out.append(_print(s, st, *rng.choice(mine), rng))
    seen = {c["p"] for c in out}
    for t, p in rng.sample(men, min(len(men), SIZE * 3)):
        if len(out) >= SIZE:
            break
        if str(p.id) not in seen:
            out.append(_print(s, st, t, p, rng))
    return sorted(out, key=lambda c: worth(s, c, st))  # the best one last


def _restock(s: Any, st: Dict[str, Any]) -> None:
    """Six singles in the shop window: two kids, two stars, two of anything."""
    rng, men = _rng(s, "shop", _season(s), _week(s)), _players(s)
    if len(men) < 20:
        return
    kids = [x for x in men if _is_rookie(s, x[1])]
    stars = sorted(men, key=lambda x: -_ce()._player_ovr(x[1]))[:60]
    picks = rng.sample(kids, min(2, len(kids))) + rng.sample(stars, 2)
    picks += rng.sample([x for x in men if x not in picks], 6 - len(picks))
    st["shop"] = [_print(s, st, t, p, rng, rare=1.6) for t, p in picks]


# ------------------------------------------------------------------ every week
def _refresh(s: Any, st: Dict[str, Any]) -> None:
    """Prices follow the careers. A man who left the league keeps the last price he had."""
    want = {c["p"] for c in st["own"]}
    if not want:
        return
    for t in _teams(s).values():
        for level in ("roster", "ahl_roster", "prospect_pool", "echl_roster"):
            for p in getattr(t, level, None) or []:
                pid = str(p.id)
                if pid in want:
                    r = round(rating(s, p), 1)
                    st["peak"][pid] = max(r, st["peak"].get(pid, 0.0))
                    for c in st["own"]:
                        if c["p"] == pid:
                            c["r"] = r
    st["peak"] = {k: v for k, v in st["peak"].items() if k in want}


def _star_of_the_week(s: Any, st: Dict[str, Any]) -> None:
    now = {str(k): int(v.get("pts") or (v.get("g") or 0) + (v.get("a") or 0)) for k, v in (getattr(s, "player_season_stats", None) or {}).items() if isinstance(v, dict)}
    was = st["pts"] if st.get("pts_season") == _season(s) else {}
    gain = {k: v - was.get(k, 0) for k, v in now.items()} if was else {}
    best = max(gain, key=lambda k: (gain[k], k), default=None)
    st["star"] = {"p": best, "txt": f"{gain[best]} points in one week"} if best and gain[best] >= 5 else None
    st["pts"], st["pts_season"] = {k: v for k, v in now.items() if v}, _season(s)


def tick(s: Any) -> None:
    st, key = state(s), [_season(s), _week(s)]
    if st["goals"]["season"] != _season(s):
        st["goals"] = {"season": _season(s), "done": []}
    if st["week"] == key or str(getattr(s, "phase", "")) not in ("preseason", "regular", "playoffs"):
        return
    weeks = min(4, key[1] - st["week"][1]) if key[0] == st["week"][0] else 1
    st["week"] = key
    st["packs"] = min(MAX_PACKS, st["packs"] + max(1, weeks))
    st["money"] = round(st["money"] + WEEKLY * max(1, weeks), 2)
    if key[1] % 2 == 0 or weeks > 1:
        _refresh(s, st)
    _star_of_the_week(s, st)
    _restock(s, st)


# ------------------------------------------------------------------ the desk
def _have(s: Any, st: Dict[str, Any]) -> Dict[str, int]:
    now = [c for c in st["own"] if c["y"] == _season(s)]
    mine = _abbr(_teams(s)[_uid(s)]) if _uid(s) in _teams(s) else ""
    return {"own": len({c["p"] for c in now if c["t"] == mine}), "rookie": len({c["p"] for c in now if c["k"] == "rookie"}), "clubs": len({c["t"] for c in now}), "rare": sum(1 for c in now if c["x"])}


def _check_goals(s: Any, st: Dict[str, Any]) -> List[str]:
    have, new = _have(s, st), []
    for k, need, _t in GOALS:
        if have[k] >= need and k not in st["goals"]["done"]:
            st["goals"]["done"].append(k)
            st["packs"] += 2
            new.append(k)
    return new


def _show(s: Any, st: Dict[str, Any], c: Dict[str, Any]) -> Dict[str, Any]:
    v = worth(s, c, st)
    return {"id": c["id"], "pid": c["p"], "name": c["n"], "pos": c["pos"], "team": c["t"], "season": c["y"], "kind": c["k"], "print": c["x"], "ovr": c["o"], "worth": v, "paid": c["paid"], "txt": c["txt"], "face": c["f"]}


def payload(s: Any) -> Dict[str, Any]:
    st = state(s)
    own = sorted((_show(s, st, c) for c in st["own"]), key=lambda c: (-c["worth"], -c["id"]))
    count: Dict[Any, int] = {}
    for c in own:
        count[(c["pid"], c["season"], c["print"], c["kind"])] = count.get((c["pid"], c["season"], c["print"], c["kind"]), 0) + 1
    for c in own:
        c["copies"] = count[(c["pid"], c["season"], c["print"], c["kind"])]
    have = _have(s, st)
    movers = sorted((c for c in own if c["paid"] and c["worth"] - c["paid"] > 2), key=lambda c: c["paid"] - c["worth"])[:3]
    return {"money": round(st["money"], 2), "packs": st["packs"], "pack_price": PACK, "total": round(sum(c["worth"] for c in own), 2), "count": len(own), "cards": own, "movers": [c["id"] for c in movers],
            "shop": [{**_show(s, st, c), "price": round(worth(s, c, st) * BUY, 2)} for c in st["shop"]], "sell": SELL, "mine": _abbr(_teams(s)[_uid(s)]) if _uid(s) in _teams(s) else "",
            "goals": [{"key": k, "have": min(have[k], n), "need": n, "text": t, "done": k in st["goals"]["done"]} for k, n, t in GOALS], "extra": sum(v - 1 for v in count.values())}


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = state(s), str(body.get("do") or "")
    if do in ("open", "buy_pack"):
        if len(st["own"]) >= MAX_OWN:
            return {"ok": False, "message": "Your album is full. Sell some cards first."}
        if do == "buy_pack":
            if st["money"] < PACK:
                return {"ok": False, "message": f"A pack costs ${PACK}."}
            st["money"] = round(st["money"] - PACK, 2)
        elif st["packs"] < 1:
            return {"ok": False, "message": "No packs left. The next one comes next week."}
        else:
            st["packs"] -= 1
        had = {c["p"] for c in st["own"]}
        new = _pack(s, st, _rng(s, "pack", st["next"]))
        st["own"] += new
        for c in new:
            st["peak"][c["p"]] = max(c["r"], st["peak"].get(c["p"], 0.0))
        done = _check_goals(s, st)
        return {"ok": True, "cards": [{**_show(s, st, c), "new": c["p"] not in had} for c in new], "goals": done, "message": "Goal reached: two free packs." if done else ""}
    try:
        cid = int(body.get("id") or 0)
    except (TypeError, ValueError):
        cid = 0
    if do == "buy":
        c = next((c for c in st["shop"] if c["id"] == cid), None)
        if c is None:
            return {"ok": False, "message": "That card is gone."}
        price = round(worth(s, c, st) * BUY, 2)
        if st["money"] < price:
            return {"ok": False, "message": f"You have ${st['money']:.2f}. That card costs ${price:.2f}."}
        st["money"] = round(st["money"] - price, 2)
        st["shop"] = [x for x in st["shop"] if x is not c]
        c["paid"] = price
        st["own"].append(c)
        st["peak"][c["p"]] = max(c["r"], st["peak"].get(c["p"], 0.0))
        done = _check_goals(s, st)
        return {"ok": True, "message": f"{c['n']} is in your album." + (" Goal reached: two free packs." if done else "")}
    if do == "sell":
        c = next((c for c in st["own"] if c["id"] == cid), None)
        if c is None:
            return {"ok": False, "message": "You do not have that card."}
        got = round(worth(s, c, st) * SELL, 2)
        st["own"] = [x for x in st["own"] if x is not c]
        st["money"], st["sold"] = round(st["money"] + got, 2), st["sold"] + 1
        return {"ok": True, "message": f"Sold {c['n']} for ${got:.2f}."}
    if do == "sell_extra":
        seen, keep, got, n = set(), [], 0.0, 0
        for c in sorted(st["own"], key=lambda c: c["id"]):
            k = (c["p"], c["y"], c["x"], c["k"])
            if k in seen:
                got, n = got + round(worth(s, c, st) * SELL, 2), n + 1
            else:
                seen.add(k)
                keep.append(c)
        st["own"], st["money"], st["sold"] = keep, round(st["money"] + got, 2), st["sold"] + n
        return {"ok": bool(n), "message": f"Sold {n} double cards for ${got:.2f}." if n else "You have no doubles."}
    return {"ok": False, "message": "Nothing to do."}
