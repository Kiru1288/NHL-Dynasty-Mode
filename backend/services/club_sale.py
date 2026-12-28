"""Your club is for sale: three bidders, one of them bluffing, and the winner is your new boss.

A club changes hands now and then, around the league and once in a while your own. The sale of your club runs four weeks. Each bidder says
how much he will spend, how long he will wait and how much he will meddle; one of the three does not tell the truth about one of those.
You have time to meet one of them (two if the old owner trusts you) and hear what he is really like. Then you may back one in public:
that helps him win. If he does, he owes you two extra contract years. If somebody else wins, he remembers that, and you get one year.
The new owner also brings a plan: how far he wants to be, and by when.

State: ``session.club_sale`` = {"team", "season", "day", "bidders": [...], "met": [i], "backed": i | None, "winner": i | None, "plan": {...} | None, "news": [...]}.
"""
from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional

_log = logging.getLogger(__name__)
WEEKS4, YOURS, THEIRS, REST = 28, 0.15, 0.03, 6
#        key       who they are                         spends patience wants meddles   plan (ladder step, years)   what they say
KINDS = (("tech", "Software billionaire", 0.94, 0.22, 0.90, 0.72, (5, 3), "Money is not the problem. Losing is."),
         ("family", "Local family of car dealers", 0.46, 0.84, 0.40, 0.18, (2, 3), "We have had seats here for forty years. We are not in a hurry."),
         ("fund", "Investment fund", 0.16, 0.52, 0.34, 0.34, (2, 3), "First the club has to make money. Then we talk about winning."),
         ("player", "Former player with rich friends", 0.52, 0.62, 0.70, 0.90, (3, 3), "I know this game. We will talk every morning, you and I."),
         ("concert", "Arena and concert company", 0.62, 0.48, 0.52, 0.28, (2, 2), "A full building is a happy building. Playoff nights pay best."),
         ("fans", "Forty thousand fans, one share each", 0.30, 0.90, 0.50, 0.42, (2, 4), "We only ask that the team plays with heart, and that kids can afford a ticket."),
         ("heir", "Heir to a shipping fortune", 0.84, 0.30, 0.66, 0.92, (4, 3), "I want stars. I want people to talk about us in Paris."),
         ("shark", "Property developer", 0.70, 0.26, 0.84, 0.46, (4, 2), "I buy things to win with them. Show me you are worth keeping."))
FIRST = ("Marcus", "Helen", "Viktor", "Diane", "Tom", "Priya", "George", "Carla", "Henrik", "Yvonne", "Samuel", "Rosa", "Walter", "Mei", "Patrick", "Nadia")
FIELDS = {"spend": "budget_willingness", "patience": "patience", "wants": "ambition", "meddle": "meddling"}
WORDS = {"spend": ("Watches every dollar", "Pays a fair payroll", "Spends freely"), "patience": ("Wants results at once", "Normal patience", "Gives you time"), "meddle": ("Leaves the hockey to you", "Asks questions", "Wants a say in big deals")}


def _gc():
    from services import gm_career

    return gm_career


def _uid(s: Any) -> str:
    return str(getattr(s, "user_team_id", "") or "")


def _season(s: Any) -> int:
    return int(getattr(s, "season_calendar_year", 0) or 0)


def _day(s: Any) -> int:
    return int(getattr(s, "calendar_cursor", 0) or 0)


def _teams(s: Any) -> Dict[str, Any]:
    return {str(k): v for k, v in (getattr(s, "team_by_id", None) or {}).items()}


def _rng(s: Any, *salt: Any) -> random.Random:
    return random.Random("|".join(map(str, (getattr(s, "session_id", ""), "sale", _season(s), *salt))))


def state(s: Any) -> Dict[str, Any]:
    st = getattr(s, "club_sale", None)
    if not isinstance(st, dict):
        st = s.club_sale = {"team": None, "season": 0, "day": 0, "bidders": [], "met": [], "backed": None, "winner": None, "plan": None, "news": [], "looked": 0, "last": 0}
    if st["team"] and st["team"] != _uid(s):  # the GM took another job: the sale is not his business any more
        st.update(team=None, bidders=[], met=[], backed=None, winner=None, plan=None)
    return st


def _say(v: float) -> int:
    return 2 if v >= 0.6 else 0 if v <= 0.4 else 1


def _bidder(kind: Any, rng: random.Random, value: float) -> Dict[str, Any]:
    from services.gm_career import _SURNAMES

    key, who, spend, patience, wants, meddle, plan, line = kind
    truth = {"spend": spend, "patience": patience, "wants": wants, "meddle": meddle}
    name = "The Fan Trust" if key == "fans" else f"{rng.choice(FIRST)} {rng.choice(_SURNAMES)}"
    return {"key": key, "who": who, "name": name, "truth": truth, "says": {k: _say(truth[k]) for k in WORDS}, "lie": None, "line": line, "plan": list(plan),
            "bid": round(value * rng.uniform(0.86, 1.06) * (1.0 + 0.22 * (spend - 0.5)), 2)}


def _worth(s: Any, tid: str) -> float:
    """Billions: a big market costs more."""
    from services.gm_powers import _market

    return {"large": 2.6, "medium": 1.7, "small": 1.15}.get(_market(_teams(s)[tid]), 1.7)


def start(s: Any) -> Dict[str, Any]:
    st, tid, rng = state(s), _uid(s), _rng(s, "bidders", _uid(s))
    men = [_bidder(k, rng, _worth(s, tid)) for k in rng.sample(KINDS, 3)]
    liar = rng.choice(men)
    what = rng.choice([k for k in ("spend", "patience", "meddle") if liar["says"][k] != 1] or ["patience"])
    liar["lie"] = what
    good = 0 if what == "meddle" else 2
    if liar["says"][what] == good:  # what he says is the nice version, what he is is the other one
        liar["truth"][what] = 0.18 if good == 2 else 0.88
    liar["says"][what] = good
    st.update(team=tid, season=_season(s), day=_day(s), bidders=men, met=[], backed=None, winner=None, plan=None, last=_season(s))
    return st




def is_open(s: Any) -> bool:
    st = state(s)
    return bool(st["bidders"]) and st["winner"] is None and st["season"] == _season(s)


def left(s: Any) -> int:
    return max(0, state(s)["day"] + WEEKS4 - _day(s))


def meetings(s: Any) -> int:
    return 2 if _gc().trust(s) >= 70 else 1


def chances(s: Any) -> List[float]:
    st = state(s)
    w = [b["bid"] ** 4 for b in st["bidders"]]
    if st["backed"] is not None:
        w[st["backed"]] *= 1.4 + _gc().trust(s) / 50.0
    return [x / sum(w) for x in w]


# ------------------------------------------------------------------ a new owner walks in
def _hand_over(t: Any, b: Dict[str, Any]) -> None:
    own = getattr(t, "ownership", None)
    if own is not None:
        for k, attr in FIELDS.items():
            setattr(own, attr, float(b["truth"][k]))
    t._owner_name = b["name"]


def _pop(s: Any, key: str, headline: str, body: str, label: str, theme: str = "info") -> None:
    try:
        from services.user_season_alerts import _popup

        _popup(s, f"sale:{_season(s)}:{key}", {"headline": headline, "summary": body, "body": body, "source_label": "Club sale", "theme": theme, "event_type": "club_sale", "interrupt_sim": key in ("open", "week", "done"), "actions": [{"id": "open_sale", "label": label}]})
    except Exception:
        _log.debug("sale popup failed", exc_info=True)


def close(s: Any) -> Dict[str, Any]:
    st, gc = state(s), _gc()
    rng, ch = _rng(s, "winner", st["team"]), chances(s)
    i = st["winner"] = rng.choices(range(len(ch)), ch)[0]
    b, t, job = st["bidders"][i], _teams(s)[st["team"]], gc.ensure(s)
    old = gc.owner(s, st["team"])["name"]
    _hand_over(t, b)
    st["plan"] = {"idx": b["plan"][0], "by": _season(s) + b["plan"][1] - 1, "best": -1, "over": None, "from": _season(s)}
    mine = st["backed"] == i
    if mine:
        job["trust"], job["years"] = max(68.0, min(85.0, job["trust"] + 8.0)), max(1, int(job["years"])) + 2
        why = "Your man bought the club"
        text = f"{b['name']} is the new owner. You backed the right one: two extra years on your contract."
    elif st["backed"] is not None:
        job["trust"], job["years"] = min(45.0, job["trust"]), 1
        why = "You backed another buyer"
        text = f"{b['name']} is the new owner, and knows you backed somebody else. Your contract now ends after this season: earn a new one."
    else:
        job["trust"] = 0.4 * job["trust"] + 0.6 * 54.0
        why = "A new owner, a new start"
        text = f"{b['name']} is the new owner. You stayed out of it, so you start with a clean sheet."
    gc._move(job, 0.0, why, s)
    st["news"] = ([{"season": _season(s), "team_id": st["team"], "name": b["name"], "who": b["who"], "bid": b["bid"], "old": old}] + st["news"])[:20]
    gc._wire(s, f"{gc._abbr(t)} sold for ${b['bid']:.2f} billion", f"{b['name']} ({b['who'].lower()}) buys the {gc._name(t)} from {old[0].lower() + old[1:]}.", st["team"])
    _pop(s, "done", "Your club has a new owner", text, "Meet the new owner", "success" if mine else "warning" if st["backed"] is not None else "info")
    return b


def _others(s: Any) -> None:
    """Now and then a computer club is sold too: it spends and waits differently from then on."""
    st, gc = state(s), _gc()
    for tid, t in sorted(_teams(s).items()):
        rng = _rng(s, "other", tid)
        if tid == _uid(s) or rng.random() >= THEIRS or getattr(t, "_sold_in", -99) > _season(s) - REST:
            continue
        old, b = gc.owner(s, tid)["name"], _bidder(rng.choice(KINDS), rng, _worth(s, tid))
        _hand_over(t, b)
        t._sold_in = _season(s)
        st["news"] = ([{"season": _season(s), "team_id": tid, "name": b["name"], "who": b["who"], "bid": b["bid"], "old": old}] + st["news"])[:20]
        gc._wire(s, f"{gc._abbr(t)} sold for ${b['bid']:.2f} billion", f"{b['name']} ({b['who'].lower()}) buys the {gc._name(t)}. {WORDS['spend'][_say(b['truth']['spend'])]}. {WORDS['patience'][_say(b['truth']['patience'])]}.", tid)


def tick(s: Any) -> None:
    st, phase = state(s), str(getattr(s, "phase", "") or "")
    if st["bidders"] and st["winner"] is None:
        if phase != "regular" or st["season"] != _season(s) or left(s) <= 0:
            close(s)
        elif left(s) == 7 and st["backed"] is None:
            _pop(s, "week", "The club is sold in a week", "You have not backed anybody. The one you back is more likely to win, and will owe you.", "See the bidders")
        return
    if phase != "regular":
        return
    if st["looked"] != _season(s):
        st["looked"] = _season(s)
        _others(s)
        rng, first = _rng(s, "yours"), int(getattr(s, "_franchise_first_season_year", 0) or _season(s))
        st["on"] = rng.randint(30, 100) if _season(s) > first and _season(s) - st["last"] >= REST and rng.random() < YOURS else None
    if st.get("on") is not None and _day(s) >= st["on"] and _gc().ensure(s)["status"] == "ok":
        st["on"] = None
        start(s)
        _pop(s, "open", "Your club is for sale", "Three people want to buy it. One of them will be your boss in four weeks. Find out who tells the truth, and back the one you want.", "See the bidders", "warning")
        gc = _gc()
        gc._wire(s, f"{gc._abbr(_teams(s)[_uid(s)])} up for sale", f"The {gc._name(_teams(s)[_uid(s)])} are for sale. Three serious offers are on the table.", _uid(s))


def judge(s: Any, got: int) -> None:
    """Season over: how does the new owner's plan stand? ``got`` is the rung of the ladder the club reached."""
    st = state(s)
    p = st["plan"]
    if not p or p["over"] is not None or p.get("seen") == _season(s):
        return
    p["seen"], p["best"] = _season(s), max(p["best"], got)
    gc = _gc()
    text = gc.LADDER[p["idx"]][1].lower()
    if p["best"] >= p["idx"]:
        p["over"] = True
        gc._move(gc.ensure(s), 14.0, f"The owner's plan worked: {text}", s)
    elif _season(s) >= p["by"]:
        p["over"] = False
        gc._move(gc.ensure(s), -12.0, f"The owner's plan failed: {text}", s)


# ------------------------------------------------------------------ the desk
def _words(says: Dict[str, int]) -> Dict[str, str]:
    return {k: WORDS[k][says[k]] for k in WORDS}


def payload(s: Any) -> Dict[str, Any]:
    st, gc, teams = state(s), _gc(), _teams(s)
    out: Dict[str, Any] = {"open": is_open(s), "news": [{**n, "abbr": gc._abbr(teams[n["team_id"]]), "club": gc._name(teams[n["team_id"]]), "season": gc._label(n["season"])} for n in st["news"] if n["team_id"] in teams], "owner": gc.owner(s, _uid(s)), "trust": round(gc.trust(s))}
    p = st["plan"]
    if p:
        out["plan"] = {"text": gc.LADDER[p["idx"]][1], "by": gc._label(p["by"]), "over": p["over"], "best": gc.LADDER[p["best"]][1] if p["best"] >= 0 else None}
    if st["bidders"]:
        ch, men = chances(s), []
        for i, b in enumerate(st["bidders"]):
            met = i in st["met"] or st["winner"] is not None
            true = {k: _say(b["truth"][k]) for k in WORDS}
            men.append({"i": i, "name": b["name"], "who": b["who"], "line": b["line"], "bid": b["bid"], "says": _words(b["says"]), "chance": round(ch[i] * 100), "met": met,
                        "truth": _words(true) if met else None, "lied": [k for k in WORDS if met and true[k] != b["says"][k]], "plan": f"{gc.LADDER[b['plan'][0]][1]} within {b['plan'][1]} seasons"})
        out.update(bidders=men, backed=st["backed"], winner=st["winner"], left=left(s), meetings=max(0, meetings(s) - len(st["met"])))
    return out


def act(s: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    st, do = state(s), str(body.get("do") or "")
    if not is_open(s):
        return {"ok": False, "message": "The club is not for sale."}
    try:
        i = int(body.get("i"))
        b = st["bidders"][i]
        assert i >= 0
    except (TypeError, ValueError, IndexError, AssertionError):
        return {"ok": False, "message": "That bidder is gone."}
    if do == "meet":
        if i in st["met"] or len(st["met"]) >= meetings(s):
            return {"ok": False, "message": "There is no time for another meeting."}
        st["met"].append(i)
        lied = b["lie"] is not None and _say(b["truth"][b["lie"]]) != b["says"][b["lie"]]
        return {"ok": True, "message": f"You had dinner with {b['name'][0].lower() + b['name'][1:] if b['key'] == 'fans' else b['name']}. {'Something does not add up.' if lied else 'Every word was true.'}"}
    if do == "back":
        if st["backed"] is not None:
            return {"ok": False, "message": "You already spoke up. You cannot take it back."}
        st["backed"] = i
        gc = _gc()
        gc._wire(s, f"{gc._abbr(_teams(s)[_uid(s)])} GM picks a side", f"The general manager wants {b['name']} to buy the club.", _uid(s))
        return {"ok": True, "message": f"Everybody knows it now: you want {b['name']}."}
    return {"ok": False, "message": "Nothing to do."}
