"""The club's local TV rights: bidders, offers, counters and a deadline.

One table per renewal. It opens by itself when no deal covers the season, and early (in the last covered
season) if the GM wants to get ahead of it. The money lands in the same market ledger as before.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

DEADLINE_DAYS = 45
_NETWORKS = ["Sportsnet North", "Bally Regional", "Coastline Sports", "Prairie TV", "Metro Sports Network"]
_TIER = {"small": 0.72, "medium": 1.0, "large": 1.45, "mega": 1.7}


def _de():
    from services import drama_events

    return drama_events


def _team(session: Any) -> Any:
    return (getattr(session, "team_by_id", None) or {}).get(str(getattr(session, "user_team_id", "") or ""))


def _book(session: Any) -> Dict[str, Any]:
    return _de()._state(session)


def covered_until(session: Any) -> int:
    """First season no local deal covers."""
    return int((_book(session).get("tv") or {}).get(str(session.user_team_id), 0) or 0)


def _phase(session: Any) -> str:
    return str(getattr(session, "phase", "") or "").lower()


def needs_deal(session: Any) -> bool:
    return covered_until(session) <= _de()._season(session)


def table(session: Any) -> Optional[Dict[str, Any]]:
    t = _book(session).get("tv_table")
    return t if isinstance(t, dict) and t.get("status") == "open" else None


def base_fee(session: Any) -> float:
    """$M a season an ordinary broadcaster would pay this club."""
    de, team = _de(), _team(session)
    tid = str(session.user_team_id)
    pct = de._point_pct(session, tid)
    fans = float(de._fan_conf(session, tid))
    return round(3.3 * _TIER.get(de._market_tier(team), 1.0) * (0.75 + fans / 200.0) * (1.0 + ((pct if pct is not None else 0.5) - 0.5) * 0.8), 2)


def open_table(session: Any) -> Dict[str, Any]:
    if table(session):
        return table(session)
    de = _de()
    sy, until = de._season(session), covered_until(session)
    if until > sy + 1:
        raise ValueError(f"Your local deal runs through {until - 1}-{str(until)[-2:]}. Talks open in its last season.")
    start = max(0, until - sy)
    rng = random.Random(f"tvtable|{getattr(session, 'session_id', '')}|{sy}|{start}")
    base = base_fee(session)
    prev = (_book(session).get("tv_partner") or {}).get(str(session.user_team_id))
    nets = [n for n in _NETWORKS if n != prev]
    rng.shuffle(nets)
    home = prev or nets.pop()
    rows = [
        {"id": "home", "name": home, "kind": "Current partner" if prev else "Regional network", "fee": .88, "limit": 1.12, "term": 3, "fans": 0, "patience": 4,
         "note": "Knows the club and wants a long deal."},
        {"id": "stream", "name": rng.choice(["Streamline+", "IceBox TV", "Puckflix"]), "kind": "Streaming service", "fee": 1.3, "limit": 1.62, "term": 2, "fans": -3, "patience": 3,
         "note": "Pays the most, but older fans lose the games."},
        {"id": "free", "name": rng.choice(["Channel 9", "CityTV Local", "Antenna 5"]), "kind": "Free local station", "fee": .6, "limit": .84, "term": 2, "fans": 4, "patience": 4,
         "note": "Less money. Every home in town gets the games."},
    ]
    if start == 0 and _phase(session) in ("preseason", "regular", "regular_season"):
        rows.append({"id": "ratings", "name": nets.pop(), "kind": "Ratings deal", "fee": .2, "limit": .34, "term": 1, "fans": 0, "patience": 3, "bonus": True,
                     "note": "Small guarantee. The rest depends on how much you win."})
    for r in rows:
        r["fee"] = round(base * r["fee"] * rng.uniform(.95, 1.05), 2)
        r["limit"] = round(max(r["fee"] * 1.05, base * r["limit"] * rng.uniform(.93, 1.08)), 2)
        r.update(want_term=r["term"], status="open", squeezed=False, said=r["note"])
    t = {"status": "open", "opened": de._cursor(session), "season": sy, "start": start, "base": base, "bidders": rows, "log": []}
    _book(session)["tv_table"] = t
    return t


def days_left(session: Any) -> int:
    t = table(session)
    if not t:
        return 0
    # A new season restarts the calendar, so a table carried over is due at once.
    if int(t["season"]) != _de()._season(session):
        return 0
    return max(0, DEADLINE_DAYS - (_de()._cursor(session) - int(t["opened"])))


def _bidder(t: Dict[str, Any], bid: str) -> Dict[str, Any]:
    r = next((x for x in t["bidders"] if x["id"] == bid), None)
    if r is None:
        raise ValueError("Unknown broadcaster.")
    if r["status"] != "open":
        raise ValueError(f"{r['name']} left the table.")
    return r


def _limit(r: Dict[str, Any], term: int) -> float:
    """Longer or shorter than they want costs you."""
    return round(float(r["limit"]) * (1.0 - 0.06 * abs(int(term) - int(r["want_term"]))), 2)


def _say(t: Dict[str, Any], r: Dict[str, Any], text: str) -> None:
    r["said"] = text
    t["log"] = (t["log"] + [{"who": r["name"], "text": text}])[-14:]


def _lose_patience(t: Dict[str, Any], r: Dict[str, Any], text: str) -> None:
    r["patience"] = int(r["patience"]) - 1
    if r["patience"] <= 0:
        r["status"] = "gone"
        text = "We're done here. Good luck with the others."
    _say(t, r, text)


def counter(session: Any, bid: str, fee: float, term: int) -> None:
    t = table(session)
    if not t:
        raise ValueError("No local TV talks are open.")
    r = _bidder(t, bid)
    term = 1 if r.get("bonus") else max(1, min(5, int(term)))
    fee = round(float(fee), 2)
    if not 0 < fee < 100:
        raise ValueError("Ask for a fee above zero.")
    cap = _limit(r, term)
    if fee <= cap:
        r.update(fee=fee, term=term)
        _say(t, r, f"Done at ${fee:.2f}M a season for {term} season{'s' if term > 1 else ''}. It's yours to sign.")
        return
    step = round(float(r["fee"]) + max(0.0, cap - float(r["fee"])) * 0.55, 2)
    if step > float(r["fee"]) + 0.01:
        r.update(fee=step, term=term)
    over = fee / max(0.1, cap)
    _lose_patience(t, r, f"That's far too much. ${float(r['fee']):.2f}M is where we are." if over > 1.35 else f"We can't reach ${fee:.2f}M. We can do ${float(r['fee']):.2f}M.")


def squeeze(session: Any, bid: str) -> None:
    """Show them the best rival bid."""
    t = table(session)
    if not t:
        raise ValueError("No local TV talks are open.")
    r = _bidder(t, bid)
    if r["squeezed"]:
        raise ValueError("You already tried that on them.")
    rivals = [x for x in t["bidders"] if x is not r and x["status"] == "open" and float(x["fee"]) > float(r["fee"])]
    if not rivals:
        raise ValueError("Nobody at the table is offering more than they are.")
    top = max(rivals, key=lambda x: float(x["fee"]))
    r["squeezed"] = True
    if random.Random(f"tvsq|{getattr(session, 'session_id', '')}|{t['season']}|{bid}").random() < 0.6:
        r["limit"] = round(float(r["limit"]) * 1.1, 2)
        r["fee"] = round(min(_limit(r, r["term"]), float(r["fee"]) * 1.08), 2)
        _say(t, r, f"{top['name']} is at ${float(top['fee']):.2f}M? Fine. ${float(r['fee']):.2f}M, and we may have a little more.")
    else:
        _lose_patience(t, r, f"If you like {top['name']} so much, sign with them.")


def sign(session: Any, bid: str, *, auto: bool = False) -> Dict[str, Any]:
    t = table(session)
    if not t:
        raise ValueError("No local TV talks are open.")
    de, team = _de(), _team(session)
    r = _bidder(t, bid)
    fee, term, start = float(r["fee"]), int(r["term"]), int(t["start"])
    if int(t["season"]) != de._season(session):
        start = max(0, covered_until(session) - de._season(session))
    de._market_rev(session, team, fee, f"{r['name']}: local TV rights", seasons=term, start=start, tag="TV Deal")
    if r.get("bonus"):
        de._followup(session, f"tvtable{t['season']}", due_days=110, kind="tv_perf", team_id=str(session.user_team_id), network=r["name"], scale=round(float(t["base"]) / 3.6, 2))
    if r["fans"]:
        de._psych(session, str(session.user_team_id), "", {"fan_confidence": r["fans"]})
    de._tv_mark(session, team, start + term)
    _book(session).setdefault("tv_partner", {})[str(session.user_team_id)] = r["name"]
    t["status"] = "signed"
    deal = {"name": r["name"], "kind": r["kind"], "fee": fee, "term": term, "from": de._season(session) + start, "auto": auto, "bonus": bool(r.get("bonus")), "fans": r["fans"]}
    _book(session)["tv_deals"] = (list(_book(session).get("tv_deals") or []) + [deal])[-8:]
    de._say(session, team, f"{r['name']} gets the local TV rights", f"${fee:.1f}M a season for {term} season{'s' if term > 1 else ''}." + (" Nobody signed by the deadline, so the club took a short stopgap." if auto else ""), typ="drama_tv_signed")
    return deal


def settle(session: Any) -> None:
    """Deadline passed with nothing signed: a cheap one-season stopgap."""
    t = table(session)
    if not t:
        return
    if int(t["start"]) > 0 and int(t["season"]) == _de()._season(session):
        t["status"] = "closed"   # early talks that led nowhere: they reopen when the deal runs out
        return
    r = next(x for x in t["bidders"] if x["id"] == "home")
    r.update(status="open", fee=round(float(t["base"]) * 0.65, 2), term=1)
    sign(session, "home", auto=True)


def tick(session: Any) -> None:
    """Daily, user club only."""
    from services.cap_growth_model import tv_negotiation_open
    from services.league_governance import _gov_popup

    if _team(session) is None:
        return
    sy = _de()._season(session)
    t = table(session)
    if t and needs_deal(session) is False and int(t["start"]) == 0:
        t["status"] = "closed"   # settled another way (an old story choice)
        t = None
    if t and days_left(session) <= 0:
        settle(session)
        t = None
    action = [{"id": "negotiations", "label": "Go to the table", "primary": True}]
    if t is None and needs_deal(session) and _phase(session) in ("preseason", "regular", "regular_season"):
        open_table(session)
        _gov_popup(session, f"tvtable:{sy}", {
            "source_label": "Front office", "theme": "info", "headline": "Your local TV deal is up",
            "body": f"No broadcaster covers your games past this month. Several want in. Sign one within {DEADLINE_DAYS} days or you get a cheap stopgap.", "actions": action})
    if tv_negotiation_open(session):
        _gov_popup(session, f"tvnational:{sy}", {
            "source_label": "League office", "theme": "info", "headline": "The national TV deal is up",
            "body": "Your vote decides the league's next ten years of TV money, and how fast the salary cap grows. Vote before the season ends.", "actions": action})


def payload(session: Any) -> Dict[str, Any]:
    de = _de()
    sy, until, t = de._season(session), covered_until(session), table(session)
    deals = list(_book(session).get("tv_deals") or [])
    cur = next((d for d in reversed(deals) if d["from"] <= sy < d["from"] + d["term"]), None)
    out: Dict[str, Any] = {"open": bool(t), "covered_until": until if until > sy else None, "current": cur, "history": deals[-6:],
                           "can_open": not t and until <= sy + 1, "season": sy}
    if t:
        out.update(days_left=days_left(session), starts=sy + int(t["start"]), fair=round(float(t["base"]), 2), log=list(reversed(t["log"])),
                   bidders=[{k: r.get(k) for k in ("id", "name", "kind", "fee", "term", "fans", "patience", "status", "squeezed", "said", "note", "bonus")} for r in t["bidders"]])
        if any(r.get("bonus") for r in t["bidders"]):
            k = float(t["base"]) / 3.6
            out["bonus_table"] = [["Strong season (.575 or better)", round(7 * k, 1)], ["Average season (.500)", round(3.5 * k, 1)], ["Losing season", round(.5 * k, 1)]]
    return out


def lean_flags(session: Any) -> Dict[str, Any]:
    """What is waiting at the negotiation table, for the lean state."""
    from services.cap_growth_model import tv_negotiation_open

    cba = str((((getattr(session, "league_governance", None) or {}) if isinstance(getattr(session, "league_governance", None), dict) else {}).get("cba") or {}).get("status") or "")
    return {"local": bool(table(session)), "national": bool(tv_negotiation_open(session)), "cba": cba if cba in ("talks", "lockout") else ""}
