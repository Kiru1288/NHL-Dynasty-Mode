"""Today: one page that says what waits for the GM in his own office, most urgent first, and what he could do next.

Nothing is stored. Every desk answers for itself; a desk that fails is left out. ``must`` = somebody waits for an answer,
``could`` = a good use of a quiet day (never more than ``IDEAS``).
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

_log = logging.getLogger(__name__)
IDEAS = 4


def _one(n: int, one: str, many: str) -> str:
    return f"{'One' if n == 1 else n} {one if n == 1 else many}"


def _job(s: Any) -> List[Dict[str, Any]]:
    from services.gm_career import payload

    P, out = payload(s), []
    if P.get("offers"):
        out.append(_must("job", _one(len(P["offers"]), "club wants you as GM", "clubs want you as GM"), "Pick your next job.", "See the offers", 0 if P.get("status") != "ok" else None))
    u = P.get("ultimatum")
    if isinstance(u, dict) and u.get("open"):
        out.append(_must("job", "The owner gave you a last warning", f"Win {u.get('wins')} of the next {u.get('games')} games.", "See your job", None))
    return out


def _agents(s: Any) -> List[Dict[str, Any]]:
    from services.agent_desk import payload

    a = payload(s).get("ask")
    return [_must("agents", f"{a['agent_name']} wants an answer", a["text"], "Answer the agent", a.get("days"))] if a else []


def _country(s: Any) -> List[Dict[str, Any]]:
    from services.national_team import payload

    P = payload(s)
    if P.get("offers"):
        n = len(P["offers"].get("rows") or [])
        return [_must("country", _one(n, "country wants you to run its team", "countries want you to run their team"), P["offers"]["event"], "Choose a country", _until(s, P["offers"].get("expires")))]
    return []


def _rival(s: Any) -> List[Dict[str, Any]]:
    from services import rival_gm as r

    P = r.payload(s)
    if not P or not P.get("offer"):
        return []
    until = s.rival["offer"].get("until")
    return [_must("rival", f"{P['gm']} offers you a bet", "Your rival put draft picks on the table.", "See the bet", max(0, int(until) - _day(s)) if until is not None else None)]


def _people(s: Any) -> List[Dict[str, Any]]:
    from services.front_office import payload

    o = payload(s).get("offer")
    return [_must("people", f"The {o['club']} want {o['name']}", f"He is your {o['title'].lower()}. Pay to keep him, or let him go.", "Decide", o.get("days"))] if o else []


def _coaches(s: Any) -> List[Dict[str, Any]]:
    from services.coaching_staff import payload

    P = payload(s).get("coaches") or {}
    n = len(P.get("requests") or [])
    out = [_must("coaches", _one(n, "club wants to talk to your coach", "clubs want to talk to your coaches"), "Say yes or no.", "Answer", None)] if n else []
    if P.get("staff") and not any(c.get("seat") == "head" for c in P["staff"]):
        out.append(_must("coaches", "You have no head coach", "Your team needs somebody behind the bench.", "Hire a coach", None))
    return out


def _medical(s: Any) -> List[Dict[str, Any]]:
    from services.medical_room import payload

    P = payload(s)
    wait = [r for r in P.get("hurt") or [] if r.get("wish") and r.get("plan") == "rest" and not r.get("locked") and sum(bool(o.get("ok")) for o in r.get("options") or []) > 1]
    if not wait:
        return []
    who = wait[0]["name"] if len(wait) == 1 else f"{wait[0]['name']} and {len(wait) - 1} more"
    return [_could("medical", f"{who} {'wants' if len(wait) == 1 else 'want'} to play hurt", "Let him, or keep him resting.", "Medical room", 9)]


def _race(s: Any) -> List[Dict[str, Any]]:
    from services.college_race import payload

    P = payload(s) or {}
    if P.get("status") == "open" and int(P.get("calls") or 0) > 0:
        return [_must("race", "College players choose a club soon", f"You have {_one(int(P['calls']), 'call', 'calls').lower()} left.", "Call a player", P.get("days"))]
    return []


def _allstar(s: Any) -> List[Dict[str, Any]]:
    from services.allstar import payload

    P, out = payload(s), []
    if P["step"] == "vote" and P["days"] <= 45 and not any(c["push"] for c in P.get("cands", ())):
        out.append(_could("allstar", "Push a man for the All-Star vote", f"The teams are named in {P['days']} days.", "Choose him", 8))
    if P["step"] == "named" and P.get("mine"):
        out.append(_could("allstar", "Set up your All-Stars' night", f"The weekend is in {P['days']} days.", "Choose events", 8))
    if P["step"] == "over" and not P["seen"]:
        out.append(_could("allstar", "Watch the All-Star weekend", "Six events and the 3-on-3 final.", "Watch", 9))
    h = P["hosting"]
    if h["open"] and not h["bid"] and h["days"] <= 60 and h["fund"] >= h["costs"]["small"]:
        out.append(_could("allstar", f"Bid for the {h['year']} All-Star weekend", f"The league decides in {h['days']} days.", "Make an offer", 5))
    return out


def _panel(s: Any) -> List[Dict[str, Any]]:
    from services import tv_panel as t

    P = t.payload(s)
    if not P or not P.get("open"):
        return []
    n = sum(not q["you"] for q in P["qs"])
    days = max(0, t.CLOSE - _day(s)) if str(getattr(s, "phase", "")) == "regular" else None
    return [_could("panel", _one(n, "season pick left to make", "season picks left to make"), "Beat the four people on television." + (f" Picks close in {days} days." if days is not None else ""), "Make your picks", 7)] if n else []


def _naming(s: Any) -> List[Dict[str, Any]]:
    from services.naming_rights import payload

    P = payload(s)
    best = max((o["money"] for o in P["offers"]), default=0)
    return [_could("naming", "Sell the name of your arena", f"The best offer is ${best}M a year for your building fund.", "See the offers", 6)] if P["offers"] and not P["deal"] else []


def _plays(s: Any) -> List[Dict[str, Any]]:
    st = getattr(s, "own_plays", None) or {}
    return [] if st.get("plays") else [_could("plays", "Draw your own play", "Your team learns it and runs it in live games.", "Open the board", 4)]


def _tradition(s: Any) -> List[Dict[str, Any]]:
    from services.traditions import payload

    i = payload(s).get("idea")
    return [_could("tradition", "Your fans have started something new", f"{i['name']}. Back it or stop it.", "Decide", 7)] if i else []


def _building(s: Any) -> List[Dict[str, Any]]:
    from services.club_building import payload

    P = payload(s)
    can = [r for r in P.get("rooms") or [] if r["up"].get("can")] if not P.get("project") and not P.get("auto") else []
    return [_could("building", "You can afford to build", f"The {can[0]['name'].lower()} is next for ${can[0]['up']['cost']}M.", "Facilities", 6)] if can else []


def _box(s: Any) -> List[Dict[str, Any]]:
    from services import box_office as b

    if str(getattr(s, "phase", "")) != "regular" or b.state(s)["nights"]:
        return []
    return [_could("box", "Book a special night", "A loud night, a bobblehead or cheap tickets fill the building.", "Box office", 3)]


def _ebug(s: Any) -> List[Dict[str, Any]]:
    from services.emergency_goalie import payload

    P = payload(s)
    t = P["tonight"]
    if t and t["us"] and not t["set"]:
        return [_must("ebug", "Both your goalies are hurt", f"{P['man']['name']}, {P['man']['job'].lower()}, plays for you tonight.", "Talk to him", 0)]
    return [_could("ebug", "Choose your emergency goalie", "A local with a normal job sits in your building in case every goalie gets hurt.", "Meet them", 6)] if P["open"] else []


def _book(s: Any) -> List[Dict[str, Any]]:
    from services.the_book import payload

    if str(getattr(s, "phase", "")) != "regular":
        return []
    P = payload(s)
    worst = max(P["looks"], key=lambda r: r["read"] - r["avg"])
    if worst["bad"] and worst["read"] >= 45 and worst["alt"]:
        return [_could("book", f"They know your {worst['name'].lower()}", f"It costs you {worst['effect']}. Switch to {worst['alt']['name']}?", "Look at it", 7)]
    return []


def _rookies(s: Any) -> List[Dict[str, Any]]:
    from services import rookie_tournament as r

    st = r.state(s)
    if st is None or st["season"] != r._season(s) or not r._open(s) or st["done"]:
        return []
    left = max(0, r.LAST_DAY - r._day(s))
    return [_must("rookies", "The rookie tournament", "Your kids play three games against rival kids. You choose who gets the big job." if not st["round"] else f"Game {st['round'] + 1} of 3 is next.", "Run the bench", left)]


def _sale(s: Any) -> List[Dict[str, Any]]:
    from services import club_sale as c

    st = c.state(s)
    if not c.is_open(s) or st["backed"] is not None:
        return []
    return [_must("sale", "Your club is for sale", "Three bidders, and one of them is not honest. Back the one you want as your boss.", "See the bidders", c.left(s))]


def _cards(s: Any) -> List[Dict[str, Any]]:
    from services import hockey_cards as h

    n = h.state(s)["packs"]
    return [_could("cards", _one(n, "pack of hockey cards to open", "packs of hockey cards to open"), "A rookie card of the next star may be in it.", "Open them", 1)] if n else []


def _house(s: Any) -> List[Dict[str, Any]]:
    from services import house_rules as h

    o = h.state(s)["open"]
    return [_must("house", f"{o['name']} broke a house rule", "Sit him, fine him or let it go. The room is watching.", "Decide", max(0, h.ANSWER - (_day(s) - o["day"])))] if o else []


def _abroad(s: Any) -> List[Dict[str, Any]]:
    from services import games_abroad as g

    return [_must("abroad", "The league wants you in Europe", "Play one home game in another country, or stay home.", "Pick a city", g.left(s))] if g.state(s)["offer"] else []


def _blood(s: Any) -> List[Dict[str, Any]]:
    from services import bad_blood as b

    out = []
    for f in b.waiting(s):
        left = max(0, f["meet"] - b._day(s))
        head = f"{f['villain_name']} hurt {f['victim_name']}" if f["side"] == "them" else f"The {f['club']} want {f['villain_name']}"
        out.append(_must("blood", head, f"You play the {f['club']} again. Your men want to know what you will do.", "Decide", left))
    return out


def _poll(s: Any) -> List[Dict[str, Any]]:
    from services import player_poll as d

    todo = d.waiting(s)
    if not todo:
        return []
    st = d.state(s)
    head = f"The league calls {st['over']['name']} overrated" if "over" in todo else "The players' poll is out"
    return [_must("poll", head, "Your room has read it. Decide what you do with it.", "Decide", max(0, st["day"] + d.ANSWER - d._day(s)))]


def _last(s: Any) -> List[Dict[str, Any]]:
    from services import last_dance as d

    out = []
    for m in d.waiting(s):
        if m["mine"]:
            out.append(_must("last", f"{m['name']} plays his last season", "Decide with him how he goes.", "Decide", max(0, d.SAYS + d.ANSWER - d._day(s))))
        else:
            out.append(_must("last", f"{m['name']} is in your rink for the last time", "Your building can stand up for him.", "Decide", max(0, d._last_visit(s, m["tid"]) - d._day(s))))
    return out


def _exit(s: Any) -> List[Dict[str, Any]]:
    from services import exit_meetings as e

    n = e.waiting(s)
    return [_must("exit", _one(n, "man wants to talk before he goes home", "men want to talk before they go home"), "They tell you the truth today. What you promise is checked next season.", "Sit down with them", None)] if n else []


DESKS: List[Callable[[Any], List[Dict[str, Any]]]] = [_job, _agents, _country, _rival, _people, _coaches, _race, _medical, _allstar, _panel, _naming, _ebug, _book, _rookies, _sale, _blood, _last, _poll, _exit, _house, _abroad, _cards, _plays, _tradition, _building, _box]


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _until(s: Any, iso: Any) -> Optional[int]:
    import datetime as dt

    try:
        cal = s.nhl_calendar
        now = dt.date.fromisoformat(str(cal[min(_day(s), len(cal) - 1)]["iso"])[:10])
        return max(0, (dt.date.fromisoformat(str(iso)[:10]) - now).days)
    except Exception:
        return None


def _must(tab: str, title: str, text: str, button: str, days: Optional[int]) -> Dict[str, Any]:
    return {"must": True, "tab": tab, "title": title, "text": text, "button": button, "days": days, "rank": 0}


def _could(tab: str, title: str, text: str, button: str, rank: int) -> Dict[str, Any]:
    return {"must": False, "tab": tab, "title": title, "text": text, "button": button, "days": None, "rank": rank}


def payload(s: Any) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for desk in DESKS:
        try:
            rows += desk(s)
        except Exception:
            _log.debug("today: %s has nothing to say", desk.__name__, exc_info=True)
    must = sorted((r for r in rows if r["must"]), key=lambda r: 999 if r["days"] is None else r["days"])
    could = sorted((r for r in rows if not r["must"]), key=lambda r: -r["rank"])
    return {"must": must, "could": could[:IDEAS], "more": max(0, len(could) - IDEAS)}
